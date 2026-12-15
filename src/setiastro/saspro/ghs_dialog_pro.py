# saspro/ghs_dialog_pro.py
#
# Copyright (C) Franklin Marek / SetiAstro
#
# This file is part of SetiAstro Suite Pro (SASpro).
#
# SASpro is free software: you can redistribute it and/or modify it under the
# terms of the GNU General Public License as published by the Free Software
# Foundation, version 3 of the License.
#
# This program is distributed in the hope that it will be useful, but WITHOUT
# ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS
# FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License along with
# this program. If not, see <https://www.gnu.org/licenses/>.

from setiastro.saspro.widgets.preview_zoom import PreviewZoomBar, preview_ratio
from PyQt6.QtCore import (Qt, QEvent, QPointF, QTimer, QSettings, QByteArray,
                          QSize, pyqtSignal)
from PyQt6.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
                             QScrollArea, QComboBox, QSlider, QToolButton, QWidget,
                             QMessageBox, QDoubleSpinBox, QCheckBox, QScrollBar, QSplitter,
                             QSizePolicy)
from PyQt6.QtGui import (QPixmap, QImage, QPen, QColor, QIcon,
                         QPainter, QPainterPath)
import numpy as np



# Reuse the engine from curves_editor_pro
from .curve_editor_pro import (
    _CurvesWorker, _apply_mode_any, build_curve_lut,
    _float_to_qimage_rgb8, _downsample_for_preview, ImageLabel,
    StretchCurveView,
)
from setiastro.saspro.widgets.hold_preview import CachedComparison, compare_hint
from setiastro.saspro.widgets.factory_reset import snapshot_controls, restore_controls
from setiastro.saspro.widgets.theme_colors import soft_text

# ---------------------------------------------------------------------------
# Stretch function implementations
# ---------------------------------------------------------------------------

def _build_uhs_lut(a, b, g, lp, hp, sym_u, N=65536):
    """
    Universal Hyperbolic Stretch (SASpro) → float32 LUT of length N,
    indexed 0..N-1 → output 0..1.

    Distinct from Cranfield/Payne GHS below: here alpha is the slope exponent
    acting directly at the symmetry point (with b = 1 the slope at SP is a),
    and beta pushes both halves away from the diagonal (b > 1: below SP
    darker, above SP brighter, slope at SP up: 1.33 at a=1, b=2), a broad
    contrast term, so the user has a direct handle on local slope AT SP.
    GHS instead sets a global stretch amount D plus a concentration parameter
    b and renormalises through the protection points. Neither is a
    reparameterisation of the other.
    """
    eps = 1e-9
    SP  = float(np.clip(sym_u, 1e-6, 1.0 - 1e-6))
    a   = float(a)
    b   = max(float(b), eps)

    # xs is the LUT INPUT axis: entry i corresponds to input i/(N-1).
    xs = np.linspace(0.0, 1.0, int(N), dtype=np.float64)
    left  = xs <= SP
    right = ~left

    # The curve is parametric: parameter u maps to input position
    #   up(u) = 2*SP*u                      for u <= 0.5   (covers input [0, SP])
    #   up(u) = SP + 2*(1-SP)*(u - 0.5)     for u >  0.5   (covers input [SP, 1])
    # A LUT is indexed by INPUT, so we invert up(u) — it is piecewise linear
    # and strictly increasing, so this is exact — and evaluate at that u.
    # Writing vp out against u instead is what put the pivot at 0.5.
    u = np.empty_like(xs)
    u[left]  = xs[left] / (2.0 * SP)
    u[right] = 0.5 + (xs[right] - SP) / (2.0 * (1.0 - SP))
    u = np.clip(u, 0.0, 1.0)

    rawL = u**a / (u**a + b * (1.0 - u)**a + eps)
    rawR = u**a / (u**a + (1.0 / b) * (1.0 - u)**a + eps)

    midL = (0.5**a) / (0.5**a + b * (0.5**a) + eps)
    midR = (0.5**a) / (0.5**a + (1.0 / b) * (0.5**a) + eps)

    vp = np.empty_like(xs)
    vp[left]  = rawL[left] * (SP / max(midL, eps))
    vp[right] = SP + (rawR[right] - midR) * ((1.0 - SP) / max(1.0 - midR, eps))

    # LP/HP blend back toward identity. Because we are now working on the input
    # axis directly, "identity" is simply xs — this is the same blend the
    # original did against up[], which is what xs now is.
    if lp > 0:
        m = xs <= SP
        vp[m] = (1.0 - lp) * vp[m] + lp * xs[m]
    if hp > 0:
        m = xs >= SP
        vp[m] = (1.0 - hp) * vp[m] + hp * xs[m]

    if abs(g - 1.0) > 1e-6:
        vp = np.clip(vp, 0.0, 1.0) ** (1.0 / max(g, 1e-6))

    vp = np.clip(vp, 0.0, 1.0)
    vp = np.maximum.accumulate(vp)
    return vp.astype(np.float32)

# ---------------------------------------------------------------------------
# Generalised Hyperbolic Stretch — Cranfield / Payne
#
# The GHS method and its equations are the work of Mike Cranfield and David
# Payne. SASpro claims authorship of neither; this is an independent numpy
# implementation written from their published formulation, offered here with
# credit and thanks.
#
# GHS project information and licence terms:
#     https://ghsastro.co.uk/information/
#
# Their reference implementation is GPLv3, as is SASpro.
# ---------------------------------------------------------------------------
#
# The family is the integral of a local stretch kernel taken outward from the
# symmetry point SP. Writing t = |x - SP|:
#
#     b > 0   g(t) = 1 - (1 + D*b*t) ** (-1/b)              hyperbolic
#     b = 0   g(t) = 1 - exp(-D*t)                          exponential
#     b = -1  g(t) = log(1 + D*t)                           logarithmic
#     b < 0   g(t) = ((1 + D*B*t)**((B-1)/B) - 1)/(B-1)     where B = -b
#
# g is monotone increasing with g(0) = 0, so the transform is the odd
# extension about SP:  G(x) = sign(x-SP) * g(|x-SP|).
#
# Shadow/highlight protection replaces G with its own tangent line outside
# [LP, HP] — that is what stops the stretch amplifying read noise below LP or
# blowing stellar cores above HP. Finally G is affinely rescaled so f(0)=0 and
# f(1)=1.
#
# D is entered as ln(D+1) in the UI so the slider behaves linearly across the
# useful range instead of doing everything in its first few percent.
# ---------------------------------------------------------------------------

def _ghs_g(t, D, b):
    """Monotone increasing, g(0) = 0, defined for t >= 0."""
    t = np.maximum(np.asarray(t, dtype=np.float64), 0.0)
    if b > 1e-9:
        return 1.0 - np.power(1.0 + D * b * t, -1.0 / b)
    if b > -1e-9:                                   # b == 0
        return 1.0 - np.exp(-D * t)
    B = -b
    if abs(B - 1.0) < 1e-9:                         # b == -1
        return np.log1p(D * t)
    return (np.power(1.0 + D * B * t, (B - 1.0) / B) - 1.0) / (B - 1.0)


def _ghs_gprime(t, D, b):
    """dg/dt — the slope used for the linear protection segments."""
    t = max(float(t), 0.0)
    if b > 1e-9:
        return D * (1.0 + D * b * t) ** (-(1.0 + b) / b)
    if b > -1e-9:
        return D * float(np.exp(-D * t))
    B = -b
    return D * (1.0 + D * B * t) ** (-1.0 / B)


def _build_cranfield_lut(D_display, b, SP, LP=0.0, HP=1.0, BP=0.0,
                         g=1.0, N=65536):
    """Generalised Hyperbolic Stretch → float32 LUT of length N, [0,1]→[0,1]."""
    D  = float(np.expm1(max(0.0, float(D_display))))
    b  = float(b)
    SP = float(np.clip(SP, 0.0, 1.0))
    LP = float(np.clip(LP, 0.0, SP))
    HP = float(np.clip(HP, SP, 1.0))
    BP = float(np.clip(BP, 0.0, 0.999999))

    xs = np.linspace(0.0, 1.0, int(N), dtype=np.float64)
    x  = np.maximum(0.0, (xs - BP) / (1.0 - BP))    # black point first

    if D <= 0.0:
        vp = x
    else:
        d = x - SP
        G = np.where(d >= 0.0,
                     _ghs_g(np.abs(d), D, b),
                     -_ghs_g(np.abs(d), D, b))

        if LP > 0.0:                                 # shadow protection
            tl = SP - LP
            G  = np.where(x < LP,
                          -_ghs_g(tl, D, b) + _ghs_gprime(tl, D, b) * (x - LP),
                          G)
        if HP < 1.0:                                 # highlight protection
            th = HP - SP
            G  = np.where(x > HP,
                          _ghs_g(th, D, b) + _ghs_gprime(th, D, b) * (x - HP),
                          G)

        lo, hi = float(G[0]), float(G[-1])
        vp = (G - lo) / (hi - lo) if (hi - lo) > 1e-12 else x

    vp = np.nan_to_num(vp, nan=0.0, posinf=1.0, neginf=0.0)
    vp = np.clip(vp, 0.0, 1.0)
    if abs(float(g) - 1.0) > 1e-6:
        vp = vp ** (1.0 / max(float(g), 1e-6))
    vp = np.clip(vp, 0.0, 1.0)
    vp = np.maximum.accumulate(vp)
    return vp.astype(np.float32)

def _build_arcsinh_lut(strength, g, lp, hp, sym_u, N=65536):
    """
    Pivot-aware ArcSinh stretch so that f(SP) == SP.
    Each half is normalised independently:
      left  [0..SP]  → output [0..SP]
      right [SP..1]  → output [SP..1]
    LP/HP and gamma applied afterward.
    """
    us  = np.linspace(0.0, 1.0, N, dtype=np.float64)
    SP  = float(sym_u)
    s   = max(float(strength), 1e-6)
    eps = 1e-15

    shifted = us - SP
    raw     = np.arcsinh(s * shifted)

    raw_at_sp_left  = np.arcsinh(s * (0.0 - SP))
    raw_at_zero     = np.arcsinh(s * 0.0)          # == 0
    span_left       = raw_at_zero - raw_at_sp_left + eps

    raw_at_sp_right = np.arcsinh(s * 0.0)          # == 0
    raw_at_one      = np.arcsinh(s * (1.0 - SP))
    span_right      = raw_at_one - raw_at_sp_right + eps

    vp    = np.empty_like(us)
    left  = us <= SP
    right = ~left
    vp[left]  = SP * (raw[left]  - raw_at_sp_left)  / span_left
    vp[right] = SP + (1.0 - SP) * (raw[right] - raw_at_sp_right) / span_right

    up = us.copy()
    if lp > 0:
        m = up <= SP
        vp[m] = (1.0 - lp)*vp[m] + lp*up[m]
    if hp > 0:
        m = up >= SP
        vp[m] = (1.0 - hp)*vp[m] + hp*up[m]

    if abs(g - 1.0) > 1e-6:
        vp = np.clip(vp, 0.0, 1.0) ** (1.0 / g)

    vp = np.clip(vp, 0.0, 1.0)
    vp = np.maximum.accumulate(vp)
    return vp.astype(np.float32)

def _build_log_lut(strength, g, lp, hp, sym_u, N=65536):
    """
    Pivot-aware Logarithmic stretch: raw(x) = log(1 + s*(x-SP)).
    Same two-half normalisation as ArcSinh so f(0)=0, f(SP)=SP, f(1)=1.
    Compresses highlights more aggressively than ArcSinh.
    """
    us  = np.linspace(0.0, 1.0, N, dtype=np.float64)
    SP  = float(sym_u)
    s   = max(float(strength), 1e-6)
    eps = 1e-15

    shifted = us - SP

    # log(1 + s*x) is only real for x >= -1/s; for the left half x-SP can be
    # negative, so we use the signed form: sign(d)*log(1 + s*|d|)
    def _signed_log(d):
        return np.sign(d) * np.log1p(s * np.abs(d))

    raw = _signed_log(shifted)

    raw_at_left  = _signed_log(0.0 - SP)       # raw at x=0
    raw_at_pivot = _signed_log(0.0)             # == 0
    raw_at_right = _signed_log(1.0 - SP)        # raw at x=1

    span_left  = raw_at_pivot - raw_at_left  + eps
    span_right = raw_at_right - raw_at_pivot + eps

    vp    = np.empty_like(us)
    left  = us <= SP
    right = ~left
    vp[left]  = SP * (raw[left]  - raw_at_left)  / span_left
    vp[right] = SP + (1.0 - SP) * (raw[right] - raw_at_pivot) / span_right

    up = us.copy()
    if lp > 0:
        m = up <= SP;  vp[m] = (1.0 - lp)*vp[m] + lp*up[m]
    if hp > 0:
        m = up >= SP;  vp[m] = (1.0 - hp)*vp[m] + hp*up[m]

    if abs(g - 1.0) > 1e-6:
        vp = np.clip(vp, 0.0, 1.0) ** (1.0 / g)

    vp = np.clip(vp, 0.0, 1.0)
    vp = np.maximum.accumulate(vp)
    return vp.astype(np.float32)


def _build_exp_lut(strength, g, lp, hp, sym_u, N=65536):
    """
    Pivot-aware Exponential stretch, two-half normalisation:
      right half [SP..1]: raw = expm1(s*(x-SP))          — convex: below the diagonal
      left  half [0..SP]: raw = -expm1(s*(SP-x))         — mirror: above the diagonal
    Net effect: the slope at SP drops below 1 (0.6 at s=2), the opposite of
    ArcSinh; tones below SP get brighter, tones above SP darker.
    Guarantees f(0)=0, f(SP)=SP, f(1)=1.
    LP/HP and gamma applied afterward.
    """
    us  = np.linspace(0.0, 1.0, N, dtype=np.float64)
    SP  = float(sym_u)
    s   = max(float(strength), 1e-6)
    eps = 1e-15

    # right half: exp(s*(x-SP))-1, zero at SP, positive going right
    raw_right_at_one  = np.expm1(s * (1.0 - SP))
    # left half: -(exp(s*(SP-x))-1), zero at SP, positive going left (toward 0)
    raw_left_at_zero  = np.expm1(s * SP)           # magnitude at x=0

    vp = np.empty_like(us)
    left  = us <= SP
    right = ~left

    # right: normalise [SP..1] → output [SP..1]
    raw_r = np.expm1(s * (us[right] - SP))
    vp[right] = SP + (1.0 - SP) * raw_r / (raw_right_at_one + eps)

    # left: flip — mirrors the right shape across the diagonal
    raw_l = np.expm1(s * (SP - us[left]))
    vp[left] = SP - SP * raw_l / (raw_left_at_zero + eps)

    up = us.copy()
    if lp > 0:
        m = up <= SP;  vp[m] = (1.0 - lp)*vp[m] + lp*up[m]
    if hp > 0:
        m = up >= SP;  vp[m] = (1.0 - hp)*vp[m] + hp*up[m]

    if abs(g - 1.0) > 1e-6:
        vp = np.clip(vp, 0.0, 1.0) ** (1.0 / g)

    vp = np.clip(vp, 0.0, 1.0)
    vp = np.maximum.accumulate(vp)
    return vp.astype(np.float32)


def _build_pip_lut(strength, g, lp, hp, sym_u, N=65536):
    """
    Power of Inverted Pixels:
      f(x) = x ^ (1 - strength*x)
    'strength' ∈ [0..2], where 1.0 is "x^(1-x)" and 0 is identity.
    LP/HP and gamma applied afterward.
    """
    us  = np.linspace(0.0, 1.0, N, dtype=np.float64)
    SP  = float(sym_u)
    s   = float(strength)

    # avoid 0^negative: clamp base above tiny eps
    base = np.clip(us, 1e-9, 1.0)
    exp  = 1.0 - s * us          # exponent varies per pixel
    vp   = base ** exp            # x^(1-s*x)

    # Apply LP/HP protection
    up = us.copy()
    if lp > 0:
        m = up <= SP
        vp[m] = (1.0 - lp)*vp[m] + lp*up[m]
    if hp > 0:
        m = up >= SP
        vp[m] = (1.0 - hp)*vp[m] + hp*up[m]

    if abs(g - 1.0) > 1e-6:
        vp = np.clip(vp, 0.0, 1.0) ** (1.0 / g)

    vp = np.clip(vp, 0.0, 1.0)
    vp = np.maximum.accumulate(vp)
    return vp.astype(np.float32)

def describe_hyperbolic_stretch(params: dict, lut01, is_mono: bool,
                                mask_name: str | None = None) -> None:
    """Process-console lines for one Apply (never called from a preview).
    `params` is the _ghs_params() / ghs_preset schema, `lut01` the LUT that was
    applied. Public so the headless runner (ghs_preset.py) can report the same."""
    try:
        from setiastro.saspro.process_console import detail
        p = dict(params or {})
        fn = GhsDialogPro.canonical_function(str(p.get("function", "")))
        g = float(p.get("gamma", 1.0))
        lp, hp = float(p.get("lp", 0.0)), float(p.get("hp", 0.0))
        SP = float(p.get("pivot", 0.5))
        lines = []
        if fn == GhsDialogPro.MODE_GHS:
            Dd, b = float(p.get("ghs_D", 0.0)), float(p.get("ghs_b", 0.0))
            D = float(np.expm1(max(0.0, Dd)))
            LP = float(np.clip(float(p.get("ghs_LP", 0.0)), 0.0, SP))
            HP = float(np.clip(float(p.get("ghs_HP", 1.0)), SP, 1.0))
            BP = float(np.clip(float(p.get("ghs_BP", 0.0)), 0.0, 0.999999))
            if b > 1e-9:
                gt = "g(t) = 1 − (1 + D·b·t)^(−1/b)   (b > 0, hyperbolic)"
            elif b > -1e-9:
                gt = "g(t) = 1 − e^(−D·t)   (b = 0, exponential)"
            elif abs(b + 1.0) < 1e-9:
                gt = "g(t) = ln(1 + D·t)   (b = −1, logarithmic)"
            else:
                gt = f"g(t) = ((1 + D·B·t)^((B − 1)/B) − 1)/(B − 1),  B = −b = {-b:.3f}"
            lines.append(f"GHS (Cranfield/Payne): t = |x − SP|,  {gt}")
            lines.append("G(x) = sign(x − SP)·g(t), its tangent line below LP and above HP;  "
                         "f(x) = (G(x) − G(0)) / (G(1) − G(0))")
            lines.append(f"D = e^{Dd:.3f} − 1 = {D:.5g}   b = {b:.3f}   SP = {SP:.5f}   "
                         f"LP = {LP:.5f}   HP = {HP:.5f}" + (f"   BP = {BP:.5f}" if BP > 0 else ""))
            if BP > 0:
                lines.append("black point first: x ← max(0, (x − BP)/(1 − BP))")
        else:
            if fn == GhsDialogPro.MODE_UHS:
                a, be = float(p.get("alpha", 1.0)), float(p.get("beta", 1.0))
                lines.append("UHS (SASpro): x ≤ SP: u = x/(2·SP),  f = SP·(1 + β)·u^α / (u^α + β·(1 − u)^α)")
                lines.append("             x > SP: u = ½ + (x − SP)/(2·(1 − SP)),  "
                             "f = SP + (1 − SP)·((1 + β)·u^α / (u^α + (1 − u)^α/β) − β)")
                lines.append(f"α = {a:.3f}   β = {be:.3f}   SP = {SP:.5f}")
            else:
                s = float(p.get("strength", 1.0))
                if fn == GhsDialogPro.MODE_PIP:
                    lines.append("Power of Inverted Pixels: f = x^(1 − s·x)")
                else:
                    core = {GhsDialogPro.MODE_ARCSINH: "asinh(s·d) / asinh(s·span)",
                            GhsDialogPro.MODE_LOG: "sign(d)·ln(1 + s·|d|) / ln(1 + s·span)",
                            GhsDialogPro.MODE_EXP: "sign(d)·(e^(s·|d|) − 1) / (e^(s·span) − 1)"}.get(fn, "?")
                    lines.append(f"{GhsDialogPro.short_label(fn)}: f = SP + span·{core},  d = x − SP,"
                                 "  span = SP below SP, 1 − SP above")
                show_sp = fn != GhsDialogPro.MODE_PIP or lp > 0 or hp > 0
                lines.append(f"s = {s:.3f}" + (f"   SP = {SP:.5f}" if show_sp else ""))
            prot = []
            if lp > 0:
                prot.append(f"f ← (1 − {lp:.2f})·f + {lp:.2f}·x for x ≤ SP")
            if hp > 0:
                prot.append(f"f ← (1 − {hp:.2f})·f + {hp:.2f}·x for x ≥ SP")
            if prot:
                lines.append("protection: " + ",  ".join(prot))
        if abs(g - 1.0) > 1e-6:
            lines.append(f"then f ← f^(1/γ),  γ = {g:.3f}")
        ch = str(p.get("channel", "K (Brightness)"))
        where = ("the mono plane" if is_mono else
                 "R, G and B" if ch.upper().startswith("K") else f"{ch} only")
        if lut01 is not None:
            lut = np.asarray(lut01, dtype=np.float32)
            n = lut.size - 1
            i = int(round(float(np.clip(SP, 0.0, 1.0)) * n))
            i0, i1 = max(i - 1, 0), min(i + 1, n)
            slope = float(lut[i1] - lut[i0]) * n / max(i1 - i0, 1)
            j = int(np.searchsorted(lut, 0.5))
            half = f"x = {j / n:.5f} → 0.5" if 0 < j <= n else ""
            if fn == GhsDialogPro.MODE_PIP and not (lp > 0 or hp > 0):   # no pivot
                at_sp = ""
            else:
                at_sp = f"f(SP) = {float(lut[i]):.5f},  slope at SP {slope:.4g}×" + (",   " if half else "")
            lines.append(f"{lut.size:,}-entry LUT on {where}:  {at_sp}{half}")
        if mask_name:
            lines.append(f"mask '{mask_name}': out = m·f(x) + (1 − m)·x")
        detail(*lines)
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Dialog
# ---------------------------------------------------------------------------

class GhsDialogPro(QDialog):
    """
    Hyperbolic Stretch dialog (multi-function):
    - Function selector: Hyperbolic Stretch | ArcSinh Stretch | Power of Inverted Pixels
    - Left: parameter sliders (context-sensitive) + LP/HP + channel selector
    - Right: same preview/zoom/pan as CurvesDialogPro
    """
    # ---- stretch-mode constants ----
    MODE_UHS     = "Universal Hyperbolic Stretch"
    MODE_GHS     = "Generalised Hyperbolic Stretch (Cranfield/Payne)"
    MODE_ARCSINH = "ArcSinh Stretch"
    MODE_LOG     = "Logarithmic Stretch"
    MODE_EXP     = "Exponential Stretch"
    MODE_PIP     = "Power of Inverted Pixels"

    # Presets, canvas shortcuts and replay commands saved before this rename
    # stored function="Hyperbolic Stretch". Map old names forward on load so
    # existing shortcuts and Workflow Assistant steps keep working.
    LEGACY_FN_ALIASES = {
        "Hyperbolic Stretch": MODE_UHS,
        "GHS":                MODE_UHS,
    }

    # Compact names for history steps and replay descriptions. The full mode
    # strings nest badly inside "Hyperbolic Stretch (...)".
    SHORT_LABELS = {
        MODE_UHS:     "UHS",
        MODE_GHS:     "GHS",
        MODE_ARCSINH: "ArcSinh",
        MODE_LOG:     "Log",
        MODE_EXP:     "Exp",
        MODE_PIP:     "PIP",
    }

    @classmethod
    def canonical_function(cls, name: str) -> str:
        """Normalise a stored preset's 'function' value to a current MODE_*."""
        return cls.LEGACY_FN_ALIASES.get(name, name)

    @classmethod
    def short_label(cls, name: str) -> str:
        """Compact display name for an undo step, e.g. MODE_GHS -> 'GHS'."""
        return cls.SHORT_LABELS.get(cls.canonical_function(name), name)

    def __init__(self, parent, document):
        super().__init__(parent)
        self.setWindowTitle(self.tr("Hyperbolic Stretch"))
        self.setWindowFlag(Qt.WindowType.Window, True)
        import platform
        if platform.system() == "Darwin":
            self.setWindowFlag(Qt.WindowType.Tool, True)  
        self.setWindowModality(Qt.WindowModality.NonModal)
        self.setModal(False)
        try:
            self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        except Exception:
            pass
        self.doc = document
        self._preview_img = None
        self._full_img    = None
        self._pix         = None
        self._zoom        = 0.25
        self._panning     = False
        self._pan_start   = QPointF()
        self._sym_u       = 0.5   # pivot in [0..1]
        self._cached_processed_pix = None
        self._cached_source01 = None   # last un-stretched processed float image
        # Display-only auto-stretch. When on, the pixmap shown is stretched for
        # visibility, but self._preview_img (used by the mouse-over readout and
        # the double-click / Ctrl-click symmetry pick) stays the REAL linear
        # image, so all reported values remain the true pixel values.
        self._display_autostretch = False

        # ---------- layout ----------
        main = QHBoxLayout(self)
        main.setContentsMargins(0, 0, 0, 0)
        self.splitter = QSplitter(Qt.Orientation.Horizontal, self)
        self.splitter.setChildrenCollapsible(False)
        self.splitter.setHandleWidth(6)
        main.addWidget(self.splitter)
        self.splitter.splitterMoved.connect(lambda *_: self._fit())

        # ── Left controls ────────────────────────────────────────────────
        self._left_panel = QWidget(self)
        left = QVBoxLayout(self._left_panel)
        left.setContentsMargins(6, 6, 6, 6)
        self.editor = StretchCurveView(self)
        left.addWidget(self.editor, 1)

        hint = QLabel(self.tr("Set the pivot (SP): double-click, or Ctrl+click, a spot on the "
                              "preview image or on the histogram above. Drag the preview to pan "
                              "and scroll to zoom it; scrolling over the histogram zooms its "
                              "horizontal axis."))
        hint.setWordWrap(True)          # without this the label alone sets the panel width
        soft_text(hint, "font-size: 11px;")
        left.addWidget(hint)

        # ── Stretch function selector ────────────────────────────────────
        fn_row = QHBoxLayout()
        fn_tip = self.tr(
            "Shape of the stretch. Universal Hyperbolic Stretch is SASpro's own; "
            "hover each entry in the list for what it does. Only the sliders the chosen function uses are shown."
        )
        lbl_fn = QLabel(self.tr("Function:"))
        lbl_fn.setToolTip(fn_tip)
        fn_row.addWidget(lbl_fn)
        self.cmb_fn = QComboBox(self)
        self.cmb_fn.setToolTip(fn_tip)
        self.cmb_fn.addItems([self.MODE_UHS, self.MODE_GHS, self.MODE_ARCSINH,
                              self.MODE_LOG, self.MODE_EXP, self.MODE_PIP])
        self.cmb_fn.setItemData(
            0, self.tr("SASpro's own hyperbolic stretch — alpha sets the slope "
                       "directly at the symmetry point, beta adds a broader, "
                       "gentler contrast around it."),
            Qt.ItemDataRole.ToolTipRole)
        self.cmb_fn.setItemData(
            1, self.tr("Generalised Hyperbolic Stretch — mathematics by Mike "
                       "Cranfield and David Payne. D is the overall stretch "
                       "factor, b controls how tightly it concentrates around SP."),
            Qt.ItemDataRole.ToolTipRole)
        self.cmb_fn.setItemData(
            2, self.tr("Gentle lift around SP that keeps highlights from blowing out."),
            Qt.ItemDataRole.ToolTipRole)
        self.cmb_fn.setItemData(
            3, self.tr("Like ArcSinh but compresses the highlights harder."),
            Qt.ItemDataRole.ToolTipRole)
        self.cmb_fn.setItemData(
            4, self.tr("The opposite bend to ArcSinh: lowers contrast around SP (tones below SP "
                       "get brighter, tones above it darker) and steepens the curve toward black "
                       "and white."),
            Qt.ItemDataRole.ToolTipRole)
        self.cmb_fn.setItemData(
            5, self.tr("Fixed-shape curve x^(1 − strength·x) that brightens the midtones most. "
                       "It has no pivot, so SP is disabled."),
            Qt.ItemDataRole.ToolTipRole)
        fn_row.addWidget(self.cmb_fn)
        left.addLayout(fn_row)

        # ── Channel selector ─────────────────────────────────────────────
        ch_row = QHBoxLayout()
        ch_tip = self.tr(
            "Which channel to stretch. K (Brightness) applies the same curve to R, G and B; "
            "R, G or B stretches only that channel."
        )
        lbl_ch = QLabel(self.tr("Channel:"))
        lbl_ch.setToolTip(ch_tip)
        ch_row.addWidget(lbl_ch)
        self.cmb_ch = QComboBox(self)
        self.cmb_ch.addItems(["K (Brightness)", "R", "G", "B"])
        self.cmb_ch.setToolTip(ch_tip)
        ch_row.addWidget(self.cmb_ch)
        left.addLayout(ch_row)

        # By default a combo sizes to its longest item, which the GHS entry
        # would otherwise widen the whole panel to fit. The popup still shows
        # the full text; only the closed state elides.
        for _cmb in (self.cmb_fn, self.cmb_ch):
            _cmb.setSizeAdjustPolicy(
                QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            _cmb.setMinimumContentsLength(16)
            _cmb.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

        # ── Parameter sliders ────────────────────────────────────────────
        # We build ALL sliders up front and show/hide the relevant ones.

        def _mk_row(name, lo, hi, val, divisor, fmt="{:.2f}", vw=40):
            row   = QHBoxLayout()
            lab   = QLabel(name); lab.setFixedWidth(28); row.addWidget(lab)
            s     = QSlider(Qt.Orientation.Horizontal)
            s.setRange(lo, hi); s.setValue(val)
            row.addWidget(s)
            disp_val = val / divisor
            v     = QLabel(fmt.format(disp_val)); v.setFixedWidth(vw)
            row.addWidget(v)
            # store divisor on the slider for convenience
            s._divisor = divisor
            s._fmt     = fmt
            return row, s, v

        # UHS (SASpro): α, β
        self._row_A, self.sA, self.labA = _mk_row("α", 1, 500, 50,  50.0)
        self._row_B, self.sB, self.labB = _mk_row("β", 1, 500, 50,  50.0)

        # GHS (Cranfield/Payne): D is the stretch factor entered as ln(D+1),
        # b is local stretch intensity, and LP/HP/BP here are protection
        # *points* in [0,1] — not the 0..1 blend weights the other modes use.
        self._row_D,   self.sD,   self.labD   = _mk_row("D",  0,    1000,  0,     100.0,   "{:.2f}")
        self._row_Bb,  self.sBb,  self.labBb  = _mk_row("b",  -500, 1500,  0,     100.0,   "{:.2f}")
        self._row_gLP, self.sgLP, self.labgLP = _mk_row("LP", 0,    10000, 0,     10000.0, "{:.4f}", 56)
        self._row_gHP, self.sgHP, self.labgHP = _mk_row("HP", 0,    10000, 10000, 10000.0, "{:.4f}", 56)
        self._row_BP,  self.sBP,  self.labBP  = _mk_row("BP", 0,    10000, 0,     10000.0, "{:.4f}", 56)
        # ArcSinh: Strength (1..1000 → /10 → 0.1..100)
        self._row_S, self.sS, self.labS = _mk_row("Str", 1, 1000, 50, 10.0)
        # PIP: Strength (0..200 → /100 → 0.0..2.0)
        self._row_P, self.sP, self.labP = _mk_row("Str", 0, 200,  100, 100.0)
        # Shared: γ
        self._row_G, self.sG, self.labG = _mk_row("γ",  1, 500, 100, 100.0)

        # Fine-control sliders (collapsible) for the parameters users most often
        # want to nudge: alpha/beta (UHS) and D/b (GHS); gamma is shared by both
        # and gets a single one. A down-arrow toggle on each row reveals a nested
        # high-resolution slider -- see _make_fine_control / _pval.
        self._fine_specs = []
        _fine_after = {
            id(self._row_A):  self._make_fine_control(self._row_A,  self.sA,  "A",  0.30),
            id(self._row_B):  self._make_fine_control(self._row_B,  self.sB,  "B",  0.30),
            id(self._row_D):  self._make_fine_control(self._row_D,  self.sD,  "D",  0.30),
            id(self._row_Bb): self._make_fine_control(self._row_Bb, self.sBb, "Bb", 0.50),
            id(self._row_G):  self._make_fine_control(self._row_G,  self.sG,  "G",  0.20),
        }
        for _lab in (self.labA, self.labB, self.labD, self.labBb, self.labG):
            _lab.setFixedWidth(50)

        def _tip_row(row, tip):
            # name label, slider and value readout; the fine toggle keeps its own tip
            for i in range(row.count()):
                w = row.itemAt(i).widget()
                if w is not None and not w.toolTip():
                    w.setToolTip(tip)

        _tip_row(self._row_A, self.tr(
            "Contrast concentrated right at the pivot (SP): with β at 1.00, α is the curve's slope "
            "at SP. 1.00 = no change; higher = steeper through SP, pushing the shadows down hard "
            "and the highlights up; lower = flatter."))
        _tip_row(self._row_B, self.tr(
            "Broad contrast around the pivot (SP). 1.00 = no change; higher darkens every tone "
            "below SP and brightens every tone above it, a gentler, wider effect than α "
            "(β 2.00 alone raises the slope at SP to about 1.33); lower flattens instead."))
        _tip_row(self._row_D, self.tr(
            "Stretch amount, shown as ln(D+1). 0 = no change; higher = stronger stretch."))
        _tip_row(self._row_Bb, self.tr(
            "How tightly the stretch concentrates around SP. Higher = more contrast right at SP; "
            "0 = exponential, −1 = logarithmic, lower spreads it wider."))
        _tip_row(self._row_gLP, self.tr(
            "Shadow protection point (0–1, at most SP). Below it the curve turns into a straight line, "
            "so noise in the darkest tones is not boosted. 0 = off."))
        _tip_row(self._row_gHP, self.tr(
            "Highlight protection point (0–1, at least SP). Above it the curve turns into a straight line, "
            "so star cores are not blown out. 1 = off."))
        _tip_row(self._row_BP, self.tr(
            "Black point (0–1). Input at or below this level turns black before the stretch. 0 = off."))
        _tip_row(self._row_S, self.tr(
            "Strength of the curve around SP (0.1–100). Higher = stronger effect."))
        _tip_row(self._row_P, self.tr(
            "Strength (0–2). 0 = no change; higher brightens more, mostly in the midtones."))
        _tip_row(self._row_G, self.tr(
            "Gamma applied after the stretch. 1.00 = no change; higher brightens the midtones, "
            "lower darkens them."))

        for row in (self._row_A, self._row_B,
                    self._row_D, self._row_Bb,
                    self._row_gLP, self._row_gHP, self._row_BP,
                    self._row_S, self._row_P, self._row_G):
            left.addLayout(row)
            _fr = _fine_after.get(id(row))
            if _fr is not None:
                left.addWidget(_fr)

        # LP / HP
        rowLP = QHBoxLayout()
        rowLP.addWidget(QLabel("LP"))
        self.sLP = QSlider(Qt.Orientation.Horizontal); self.sLP.setRange(0, 360)
        rowLP.addWidget(self.sLP)
        self.labLP = QLabel("0.00"); rowLP.addWidget(self.labLP)

        rowHP = QHBoxLayout()
        rowHP.addWidget(QLabel("HP"))
        self.sHP = QSlider(Qt.Orientation.Horizontal); self.sHP.setRange(0, 360)
        rowHP.addWidget(self.sHP)
        self.labHP = QLabel("0.00"); rowHP.addWidget(self.labHP)

        _tip_row(rowLP, self.tr(
            "Shadow protection (0–1): blends tones below SP back toward their original values. "
            "0 = full stretch, 1 = shadows untouched."))
        _tip_row(rowHP, self.tr(
            "Highlight protection (0–1): blends tones above SP back toward their original values. "
            "0 = full stretch, 1 = highlights untouched."))
        left.addLayout(rowLP)
        left.addLayout(rowHP)
        # kept so _update_slider_visibility can hide the whole row, name label
        # included — GHS uses its own LP/HP protection points instead
        self._row_LPw = rowLP
        self._row_HPw = rowHP
        # SP (Symmetry Point) — slider + editable spinbox, both synced
        rowSP = QHBoxLayout()
        rowSP.addWidget(QLabel("SP"))
        self.sSP = QSlider(Qt.Orientation.Horizontal)
        self.sSP.setRange(0, 1000)        # 0..1000 → 0.000..1.000
        self.sSP.setValue(500)
        rowSP.addWidget(self.sSP)
        self.spSP = QDoubleSpinBox()
        self.spSP.setRange(0.0, 1.0)
        self.spSP.setDecimals(3)
        self.spSP.setSingleStep(0.001)
        self.spSP.setValue(0.5)
        self.spSP.setFixedWidth(68)
        rowSP.addWidget(self.spSP)
        _tip_row(rowSP, self.tr(
            "Symmetry point (pivot, 0–1): the brightness the stretch is centered on. That level stays put "
            "while tones below and above it move. Double-click the preview or histogram to use a pixel's level."))
        left.addLayout(rowSP)
        self._sp_syncing = False          # guard against feedback loops


        # ── Toggle Preview button ────────────────────────────────────────
        toggle_row = QHBoxLayout()
        self.btn_toggle_preview = QPushButton(self.tr("Preview: ON"))
        self.btn_toggle_preview.setCheckable(True)
        self.btn_toggle_preview.setChecked(True)
        self.btn_toggle_preview.setFixedWidth(140)
        self.btn_toggle_preview.setToolTip(self.tr(
            "Switches the preview between the stretched result (ON) and the original image (OFF) for comparison."))
        toggle_row.addWidget(self.btn_toggle_preview)

        self.chk_display_stretch = QCheckBox(self.tr("Auto-stretch (display only)"))
        self.chk_display_stretch.setChecked(False)
        self.chk_display_stretch.setToolTip(self.tr(
            "Stretch the preview for visibility only. Mouse-over readouts and "
            "the double-click symmetry pick still use the real, unstretched "
            "image values."))
        self.chk_display_stretch.toggled.connect(self._on_toggle_display_stretch)
        toggle_row.addWidget(self.chk_display_stretch)
        toggle_row.addStretch(1)
        left.addLayout(toggle_row)

        # ── Buttons ──────────────────────────────────────────────────────
        rowb = QHBoxLayout()
        self.btn_apply = QPushButton(self.tr("Apply"))
        self.btn_reset = QToolButton(); self.btn_reset.setText(self.tr("Reset"))
        self.btn_hist  = QToolButton(); self.btn_hist.setText(self.tr("Histogram"))
        self.btn_hist.setToolTip(self.tr("Open a Histogram for this image.\n"
                                         "Ctrl+Click on the histogram to set the pivot."))
        self.btn_apply.setToolTip(self.tr(
            "Applies the stretch to the image (only the masked area if it has an active mask). "
            "The window stays open with the sliders reset, ready for another pass."))
        rowb.addWidget(self.btn_apply)
        rowb.addWidget(self.btn_reset)
        rowb.addWidget(self.btn_hist)
        left.addLayout(rowb)
        left.addStretch(1)

        # ── Drag-to-canvas grip (PI-style "new instance") ─────────────────
        # After the stretch → pins to the lower-left corner.
        # Deferred import avoids any shortcuts.py <-> ghs_dialog_pro cycle.
        from setiastro.saspro.shortcuts import PresetDragHandle
        from setiastro.saspro.help_support import make_help_button
        try:
            from setiastro.saspro.resources import uhs_path
            _ghs_icon = QIcon(uhs_path)
        except Exception:
            _ghs_icon = QIcon()

        drag_row = QHBoxLayout()
        drag_row.setContentsMargins(0, 0, 0, 0)
        self.preset_drag_handle = PresetDragHandle(
            "ghs",
            self._ghs_params,
            icon=_ghs_icon,
            tooltip=self.tr(
                "Drag to the canvas to create a Hyperbolic Stretch shortcut with these settings "
                "(function, channel, all sliders). Drop it on an image instead to apply them there "
                "without opening this window."
            ),
            parent=self,
        )
        drag_row.addWidget(self.preset_drag_handle)
        drag_row.addStretch(1)
        self.btn_help = make_help_button("ghs", self)
        drag_row.addWidget(self.btn_help)
        left.addLayout(drag_row)

        self._left_panel.setMinimumWidth(300)
        self._left_panel.setMaximumWidth(620)
        self.splitter.addWidget(self._left_panel)

        # ── Right preview panel ──────────────────────────────────────────
        self._right_panel = QWidget(self)
        right = QVBoxLayout(self._right_panel)
        right.setContentsMargins(6, 6, 6, 6)
        zoombar = QHBoxLayout()
        zoombar.addStretch(1)


        zoom_position = zoombar, zoombar.count()
        right.addLayout(zoombar)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.label = ImageLabel(self)
        self.label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.label.mouseMoved.connect(self._on_preview_mouse_moved)
        self.label.installEventFilter(self)
        self.label.setToolTip(compare_hint(self.tr(
            "Double-click or Ctrl+click a pixel to set the pivot (SP) to its brightness. "
            "Drag to pan; scroll to zoom (hold Ctrl for bigger steps). Hovering marks the pixel's level on the histogram.")))
        self.editor.canvas.setToolTip(self.tr(
            "Histogram before (faint) and after (bright) the stretch, with the curve drawn over it. "
            "Double-click or Ctrl+click to set the pivot (SP) there; scroll to zoom the horizontal axis."))

        self.scroll.setWidget(self.label)
        self._comparison = CachedComparison(
            self, self.scroll,
            lambda: _float_to_qimage_rgb8(self._display_stretch_for_view(self._preview_img)),
            self._apply_zoom,
            source_key=lambda: (self._preview_img, self._display_autostretch),
            can_compare=lambda: (self._preview_img is not None
                                 and self.btn_toggle_preview.isChecked()),
            surfaces=(self.label,))
        self.scroll.viewport().installEventFilter(self)

        right.addWidget(self.scroll, 1)
        self.splitter.addWidget(self._right_panel)
        self.splitter.setStretchFactor(0, 0)   # left keeps its width on resize
        self.splitter.setStretchFactor(1, 1)   # preview absorbs the change
        self.splitter.setSizes([360, 900])

        # ---------- wiring ----------
        self._suppress_editor_preview = False
        self.editor.setPreviewCallback(lambda _lut8: self._on_editor_preview())
        self.editor.setSymmetryCallback(self._on_symmetry_pick)

        # All value-bearing sliders (sSP drives _sym_u via its own handler)
        self._all_sliders = (self.sA, self.sB, self.sD, self.sBb,
                             self.sgLP, self.sgHP, self.sBP,
                             self.sS, self.sP, self.sG,
                             self.sLP, self.sHP, self.sSP)
        for s in self._all_sliders:
            s.sliderPressed.connect(self._on_any_slider_pressed)
            s.sliderReleased.connect(self._on_any_slider_released)
        # non-SP sliders drive rebuild directly
        # sliders WITHOUT a fine control drive the rebuild directly ...
        for s in (self.sgLP, self.sgHP, self.sBP,
                  self.sS, self.sP, self.sLP, self.sHP):
            s.valueChanged.connect(self._schedule_rebuild_from_params)
        # ... while the five fine-enabled ones route through a slot that keeps
        # the sub-step override (._fine_val) coherent, then rebuilds.
        for s in (self.sA, self.sB, self.sD, self.sBb, self.sG):
            s.valueChanged.connect(lambda _v, s=s: self._on_coarse_param_changed(s))

        # histogram double-click / Ctrl+click also sets the pivot
        self.editor.pivotPicked.connect(self._on_hist_pivot)

        # SP slider <-> spinbox bidirectional sync (each also triggers rebuild)
        self.sSP.valueChanged.connect(self._on_sp_slider_changed)
        self.spSP.valueChanged.connect(self._on_sp_spin_changed)

        self.cmb_ch.currentTextChanged.connect(self._recolor_curve)
        self.cmb_fn.currentTextChanged.connect(self._on_function_changed)

        self.btn_apply.clicked.connect(self._apply)
        self.btn_reset.clicked.connect(self._reset)
        self._hist_dlg = None
        self.btn_hist.clicked.connect(self._open_histogram)


        # debounce timer
        self._rebuild_debounce = QTimer(self)
        self._rebuild_debounce.setSingleShot(True)
        self._rebuild_debounce.setInterval(75)
        self._rebuild_debounce.timeout.connect(self._rebuild_from_params_now)

        self._slider_dragging = False
        self._fine_syncing = False

        # seed image data
        self._load_from_doc()

        # show/hide sliders for initial mode, then draw first curve
        self._update_slider_visibility()
        self._rebuild_from_params()

        # Factory defaults for Reset. Left alone: the histogram's Log scale,
        # Preview ON/OFF, display auto-stretch and which fine rows are open
        # (view state); the fine sliders are re-centred by _reset itself.
        self._factory = snapshot_controls(self, exclude=(
            self.editor, self.btn_toggle_preview, self.chk_display_stretch,
            *(sp[k] for sp in self._fine_specs for k in ("toggle", "fine"))))

        self.btn_toggle_preview.toggled.connect(self._on_toggle_preview)

        QTimer.singleShot(0, self._fit)

        def ratio():
            return preview_ratio(
                getattr(self, '_pix', None),
                getattr(self.doc, 'image', None),
            )

        self.zoom_bar = PreviewZoomBar.insert(
            self,
            self.scroll.viewport(),
            position=zoom_position,
            actual=lambda: self._set_zoom(1.0 / ratio()),
            zoom_out=lambda: self._set_zoom(self._zoom / 1.25),
            zoom_in=lambda: self._set_zoom(self._zoom * 1.25),
            fit=self._fit,
            scale=lambda: self._zoom * ratio(),
            reduced=lambda: ratio() < 0.999,
        )

    # -----------------------------------------------------------------------
    # Function-mode helpers
    # -----------------------------------------------------------------------
    def _on_toggle_preview(self, checked: bool):
        self.btn_toggle_preview.setText(self.tr("Preview: ON") if checked else self.tr("Preview: OFF"))
        if self._pix is None:
            return
        if checked:
            # show processed
            if self._cached_processed_pix is not None:
                self._pix = self._cached_processed_pix
                self._apply_zoom()
        else:
            # show original (display-stretched for view only; self._preview_img
            # itself stays linear so readouts read real values)
            if self._preview_img is not None:
                disp = self._display_stretch_for_view(self._preview_img)
                orig = _float_to_qimage_rgb8(disp)
                self._pix = QPixmap.fromImage(orig)
                self._apply_zoom()

    def _display_stretch_for_view(self, img01):
        """Return a display-stretched copy of img01 for the pixmap ONLY.
        Never mutates or replaces self._preview_img — this output is purely
        what gets rasterized to the screen. Falls back to the input unchanged
        if the stretch is unavailable so the preview always renders."""
        if img01 is None or not self._display_autostretch:
            return img01
        try:
            from setiastro.saspro.imageops.stretch import (
                stretch_color_image, stretch_mono_image)
            arr = np.asarray(img01, dtype=np.float32)
            if arr.ndim == 2 or (arr.ndim == 3 and arr.shape[2] == 1):
                out = stretch_mono_image(arr, target_median=0.25,
                                         normalize=True, no_black_clip=True)
            else:
                out = stretch_color_image(arr, target_median=0.25, linked=False,
                                          normalize=True, no_black_clip=True)
            return np.clip(np.asarray(out, dtype=np.float32), 0.0, 1.0)
        except Exception:
            # If anything goes wrong, show the un-stretched image rather than
            # breaking the preview. The readouts are unaffected regardless.
            return img01

    def _on_toggle_display_stretch(self, checked: bool):
        self._display_autostretch = bool(checked)
        # Rebuild whichever pixmap is currently showing (processed or original),
        # applying or removing the display stretch. self._preview_img is not
        # touched, so readouts and the symmetry pick keep reading real values.
        if self._preview_img is None:
            return
        preview_on = (getattr(self, "btn_toggle_preview", None) is None
                      or self.btn_toggle_preview.isChecked())
        if preview_on and self._cached_source01 is not None:
            self._update_preview_pix(self._cached_source01)
        else:
            base = self._preview_img
            disp = self._display_stretch_for_view(base)
            self._pix = QPixmap.fromImage(_float_to_qimage_rgb8(disp))
            self._apply_zoom()

    def _update_preview_pix(self, img01):
        if img01 is None:
            self.label.clear(); self._pix = None
            self._cached_source01 = None
            return
        # Keep the un-stretched processed float image so we can rebuild the
        # pixmap when the display-stretch toggle flips, without reprocessing.
        self._cached_source01 = img01
        disp = self._display_stretch_for_view(img01)   # display-only
        qimg = _float_to_qimage_rgb8(disp)
        pm = QPixmap.fromImage(qimg)
        self._cached_processed_pix = pm
        # only update display if preview is ON
        if getattr(self, "btn_toggle_preview", None) is None or self.btn_toggle_preview.isChecked():
            self._pix = pm
            self._apply_zoom()

    def _current_mode(self) -> str:
        return self.cmb_fn.currentText()

    def _on_function_changed(self, _text: str):
        self._update_slider_visibility()
        self._rebuild_from_params()

    def _update_slider_visibility(self):
        """Show/hide parameter rows based on the active stretch function."""
        mode = self._current_mode()

        uhs_only  = mode == self.MODE_UHS
        ghs_only  = mode == self.MODE_GHS
        asi_only  = mode in (self.MODE_ARCSINH, self.MODE_LOG, self.MODE_EXP)
        pip_only  = mode == self.MODE_PIP

        def _set_row_visible(layout, visible: bool):
            for i in range(layout.count()):
                item = layout.itemAt(i)
                w = item.widget() if item else None
                if w is not None:
                    w.setVisible(visible)

        _set_row_visible(self._row_A,   uhs_only)
        _set_row_visible(self._row_B,   uhs_only)
        _set_row_visible(self._row_D,   ghs_only)
        _set_row_visible(self._row_Bb,  ghs_only)
        _set_row_visible(self._row_gLP, ghs_only)
        _set_row_visible(self._row_gHP, ghs_only)
        _set_row_visible(self._row_BP,  ghs_only)
        _set_row_visible(self._row_S,   asi_only)
        _set_row_visible(self._row_P,   pip_only)

        # GHS carries its own LP/HP protection points, so the generic 0..1
        # LP/HP blend weights are hidden for that mode.
        _set_row_visible(self._row_LPw, not ghs_only)
        _set_row_visible(self._row_HPw, not ghs_only)

        # SP is meaningless for PIP — disable and grey it out
        sp_active = not pip_only
        self.sSP.setEnabled(sp_active)
        self.spSP.setEnabled(sp_active)

        # Fine rows track their parent parameter's visibility (gamma always on).
        self._fine_mode_visible = {
            "A": uhs_only, "B": uhs_only,
            "D": ghs_only, "Bb": ghs_only,
            "G": True,
        }
        self._apply_fine_row_visibility()

    # -----------------------------------------------------------------------
    # Histogram support
    # -----------------------------------------------------------------------

    def _open_histogram(self):
        try:
            from .histogram import HistogramDialog
        except Exception as e:
            QMessageBox.warning(self, self.tr("Histogram"),
                                self.tr("Could not import histogram module:\n{0}").format(e))
            return

        if self._hist_dlg is not None:
            try:
                if self._hist_dlg.isVisible():
                    self._hist_dlg.raise_()
                    self._hist_dlg.activateWindow()
                    return
            except RuntimeError:
                self._hist_dlg = None

        dlg = HistogramDialog(self, self.doc)
        self._hist_dlg = dlg
        try:
            dlg.pivotPicked.connect(self._on_hist_pivot)
        except Exception:
            pass
        dlg.show()

    def _on_hist_pivot(self, u: float):
        self._set_sym_u(float(u))
        self.editor.setSymmetryPoint(self._sym_u * 360.0, 0.0)
        self._rebuild_from_params()

    # -----------------------------------------------------------------------
    # Slider housekeeping
    # -----------------------------------------------------------------------

    def _on_editor_preview(self):
        if getattr(self, "_suppress_editor_preview", False):
            return
        self._quick_preview()

    def _on_any_slider_pressed(self):
        self._slider_dragging = True

    def _on_any_slider_released(self):
        self._slider_dragging = False
        if self._rebuild_debounce.isActive():
            self._rebuild_debounce.stop()
        self._rebuild_from_params_now()

    def _set_sym_u(self, u: float):
        """Single source of truth for updating _sym_u + syncing SP widgets."""
        u = float(np.clip(u, 0.0, 1.0))
        self._sym_u = u
        if self._sp_syncing:
            return
        self._sp_syncing = True
        try:
            self.sSP.setValue(int(round(u * 1000)))
            self.spSP.setValue(u)
        finally:
            self._sp_syncing = False

    def _on_sp_slider_changed(self, int_val: int):
        if self._sp_syncing:
            return
        u = int_val / 1000.0
        self._sp_syncing = True
        try:
            self.spSP.setValue(u)
        finally:
            self._sp_syncing = False
        self._sym_u = u
        self.editor.setSymmetryPoint(u * 360.0, 0.0)
        self._schedule_rebuild_from_params()

    def _on_sp_spin_changed(self, val: float):
        if self._sp_syncing:
            return
        u = float(np.clip(val, 0.0, 1.0))
        self._sp_syncing = True
        try:
            self.sSP.setValue(int(round(u * 1000)))
        finally:
            self._sp_syncing = False
        self._sym_u = u
        self.editor.setSymmetryPoint(u * 360.0, 0.0)
        self._rebuild_from_params()

    def _schedule_rebuild_from_params(self):
        """Lightweight label update then debounced heavy rebuild."""
        self._update_labels_fast()
        self._rebuild_debounce.start()

    def _update_labels_fast(self):
        self.labA.setText(self._fmt_param(self.sA))
        self.labB.setText(self._fmt_param(self.sB))
        self.labD.setText(self._fmt_param(self.sD))
        self.labBb.setText(self._fmt_param(self.sBb))
        self.labgLP.setText(f"{self.sgLP.value()/10000.0:.4f}")
        self.labgHP.setText(f"{self.sgHP.value()/10000.0:.4f}")
        self.labBP.setText(f"{self.sBP.value()/10000.0:.4f}")
        self.labS.setText(f"{self.sS.value()/10.0:.1f}")
        self.labP.setText(f"{self.sP.value()/100.0:.2f}")
        self.labG.setText(self._fmt_param(self.sG))
        self.labLP.setText(f"{self.sLP.value()/360.0:.2f}")
        self.labHP.setText(f"{self.sHP.value()/360.0:.2f}")

    # -- Fine-control helpers ------------------------------------------------
    def _pval(self, s):
        """Precise value for a parameter slider, honouring a live fine override."""
        fv = getattr(s, "_fine_val", None)
        return fv if fv is not None else s.value() / s._divisor

    def _fmt_param(self, s):
        """Label text: 2 decimals normally, 3 while a sub-step override is live."""
        dec = 3 if getattr(s, "_fine_val", None) is not None else 2
        return f"{self._pval(s):.{dec}f}"

    def _make_fine_control(self, coarse_row, coarse_slider, key, hw):
        """Attach a collapsible fine-adjustment slider to a coarse parameter row.

        A small down-arrow toggle is appended to *coarse_row*; toggling it
        reveals a nested slider whose full travel spans +/-*hw* (real units)
        around the coarse slider's current value, giving sub-step precision. The
        coarse slider stays the visible source of truth; the precise value lives
        in coarse_slider._fine_val and is read back through _pval().
        """
        coarse_slider._fine_val = None

        tgl = QToolButton(self)
        tgl.setCheckable(True)
        tgl.setArrowType(Qt.ArrowType.DownArrow)
        tgl.setAutoRaise(True)
        tgl.setFixedSize(QSize(18, 18))
        tgl.setToolTip(self.tr("Show a fine slider under this row for small, precise changes."))
        coarse_row.addWidget(tgl)

        fine_container = QWidget(self)
        fine_row = QHBoxLayout(fine_container)
        fine_row.setContentsMargins(0, 0, 0, 0)
        fine_row.addSpacing(30)
        fine = QSlider(Qt.Orientation.Horizontal, self)
        fine.setRange(0, 1000)
        fine.setValue(500)
        fine.setToolTip(self.tr(
            "Fine adjustment: its full travel covers a small range around the current value, "
            "and it re-centers each time you grab it."))
        fine_row.addWidget(fine)

        fine._coarse = coarse_slider
        fine._hw = float(hw)
        fine._center = self._pval(coarse_slider)
        coarse_slider._fine_slider = fine

        fine.sliderPressed.connect(lambda f=fine: self._on_fine_pressed(f))
        fine.sliderReleased.connect(self._on_any_slider_released)
        fine.valueChanged.connect(lambda _v, f=fine: self._on_fine_changed(f))
        tgl.toggled.connect(lambda c, t=tgl: self._on_fine_toggle(t, c))

        self._fine_specs.append({
            "key": key, "coarse": coarse_slider,
            "fine": fine, "container": fine_container, "toggle": tgl,
        })
        fine_container.setVisible(False)
        return fine_container

    def _recenter_fine(self, fine):
        """Centre a fine slider's window on its coarse slider's current value."""
        fine._center = self._pval(fine._coarse)
        fine.blockSignals(True)
        fine.setValue(500)
        fine.blockSignals(False)

    def _on_fine_pressed(self, fine):
        self._recenter_fine(fine)
        self._slider_dragging = True

    def _on_fine_changed(self, fine):
        s = fine._coarse
        lo = s.minimum() / s._divisor
        hi = s.maximum() / s._divisor
        real = fine._center - fine._hw + (fine.value() / 1000.0) * (2.0 * fine._hw)
        real = min(max(real, lo), hi)
        s._fine_val = real
        self._fine_syncing = True
        try:
            s.setValue(int(round(real * s._divisor)))
        finally:
            self._fine_syncing = False
        self._schedule_rebuild_from_params()

    def _on_coarse_param_changed(self, s):
        """A coarse slider moved. Unless the move came from its own fine slider,
        drop the sub-step override so the coarse handle wins and let the fine
        slider follow. Always rebuilds afterwards."""
        if not getattr(self, "_fine_syncing", False):
            s._fine_val = None
            fine = getattr(s, "_fine_slider", None)
            if fine is not None:
                self._recenter_fine(fine)
        self._schedule_rebuild_from_params()

    def _on_fine_toggle(self, tgl, checked):
        tgl.setArrowType(Qt.ArrowType.UpArrow if checked else Qt.ArrowType.DownArrow)
        self._apply_fine_row_visibility()

    def _apply_fine_row_visibility(self):
        """Show a fine row only when its parameter is visible in the current mode
        AND its toggle is checked; recentre any row being shown."""
        mode_vis = getattr(self, "_fine_mode_visible", {})
        for spec in getattr(self, "_fine_specs", []):
            show = bool(mode_vis.get(spec["key"], True)) and spec["toggle"].isChecked()
            spec["container"].setVisible(show)
            if show:
                self._recenter_fine(spec["fine"])

    def _clear_fine_overrides(self):
        """Forget every sub-step override (used on reset and after apply)."""
        for spec in getattr(self, "_fine_specs", []):
            spec["coarse"]._fine_val = None
        self._apply_fine_row_visibility()

    def _rebuild_from_params(self):
        """Immediate rebuild (for non-slider callers)."""
        if self._rebuild_debounce.isActive():
            self._rebuild_debounce.stop()
        self._rebuild_from_params_now()

    def _on_symmetry_pick(self, u, v):
        self._set_sym_u(float(u))
        self._rebuild_from_params()

    # -----------------------------------------------------------------------
    # Core rebuild dispatcher
    # -----------------------------------------------------------------------

    def _rebuild_from_params_now(self):
        """
        Single source of truth: build the LUT once, hand the SAME float32 array
        to the curve view and to the preview. No spline in between, so what the
        curve shows is exactly what lands on the pixels.
        """
        self._update_labels_fast()
        lut = self._build_lut01()
        if lut is None:
            return
        self.editor.set_lut(lut, markers=self._current_markers())
        self._quick_preview_with(lut)

    def _current_markers(self) -> dict:
        """Vertical reference lines drawn over the histogram."""
        mode = self._current_mode()
        if mode == self.MODE_GHS:
            return {
                "SP": float(self._sym_u),
                "LP": self.sgLP.value() / 10000.0,
                "HP": self.sgHP.value() / 10000.0,
                "BP": self.sBP.value() / 10000.0,
            }
        if mode == self.MODE_PIP:
            return {}
        return {"SP": float(self._sym_u)}

    # -----------------------------------------------------------------------
    # LUT building (used by preview & apply)
    # -----------------------------------------------------------------------

    def _build_lut01(self) -> np.ndarray | None:
        """Build a float32 LUT[0..65535] → [0..1] for the active function."""
        mode = self._current_mode()
        g    = self._pval(self.sG)
        lp   = self.sLP.value() / 360.0
        hp   = self.sHP.value() / 360.0
        SP   = float(self._sym_u)

        try:
            if mode == self.MODE_UHS:
                a = self._pval(self.sA)
                b = self._pval(self.sB)
                return _build_uhs_lut(a, b, g, lp, hp, SP)
            elif mode == self.MODE_GHS:
                return _build_cranfield_lut(
                    D_display=self._pval(self.sD),
                    b=self._pval(self.sBb),
                    SP=SP,
                    LP=self.sgLP.value() / 10000.0,
                    HP=self.sgHP.value() / 10000.0,
                    BP=self.sBP.value() / 10000.0,
                    g=g,
                )
            elif mode == self.MODE_ARCSINH:
                s = max(self.sS.value() / 10.0, 1e-6)
                return _build_arcsinh_lut(s, g, lp, hp, SP)
            elif mode == self.MODE_LOG:
                s = max(self.sS.value() / 10.0, 1e-6)
                return _build_log_lut(s, g, lp, hp, SP)
            elif mode == self.MODE_EXP:
                s = max(self.sS.value() / 10.0, 1e-6)
                return _build_exp_lut(s, g, lp, hp, SP)
            elif mode == self.MODE_PIP:
                s = self.sP.value() / 100.0
                return _build_pip_lut(s, g, lp, hp, SP)
        except Exception:
            pass
        return None

    # -----------------------------------------------------------------------
    # Curve colour
    # -----------------------------------------------------------------------

    def _recolor_curve(self):
        # The view colours the curve and histograms from the active channel,
        # and only re-maps the channel(s) the LUT actually touches.
        self.editor.set_channel(self.cmb_ch.currentText())
        self._quick_preview()

    # -----------------------------------------------------------------------
    # Preview / Apply
    # -----------------------------------------------------------------------

    def _quick_preview(self):
        lut01 = self._build_lut01()
        if lut01 is None:
            return
        self._quick_preview_with(lut01)

    def _quick_preview_with(self, lut01):
        """Preview from an already-built LUT — avoids building it twice per tick."""
        if self._preview_img is None or lut01 is None:
            return
        mode = self.cmb_ch.currentText()
        out  = _apply_mode_any(self._preview_img, mode, lut01)
        out  = self._blend_with_mask(out)
        self._update_preview_pix(out)

    def _apply(self):
        if self._full_img is None:
            return

        luts = self._build_all_active_luts()
        try:     # what this Apply runs, for the process console
            self._apply_desc = (self._ghs_params(), luts)
        except Exception:
            self._apply_desc = None
        self.btn_apply.setEnabled(False)
        self._thr = _CurvesWorker(self._full_img, luts, self)
        self._thr.done.connect(self._on_apply_ready)
        self._thr.finished.connect(lambda: self.btn_apply.setEnabled(True))
        self._thr.start()

    def _build_all_active_luts(self) -> dict[str, np.ndarray]:
        lut = self._build_lut01()
        if lut is None:
            return {}
        ch = self.cmb_ch.currentText()
        ui2key = {"K (Brightness)": "K", "R": "R", "G": "G", "B": "B"}
        key = ui2key.get(ch, "K")
        return {key: lut}

    def _apply_all_curves_once(self, img: np.ndarray, luts: dict[str, np.ndarray]) -> np.ndarray:
        """Called by _CurvesWorker on the background thread."""
        if not luts:
            return img
        (key, lut), = luts.items()
        key2mode = {"K": "K (Brightness)", "R": "R", "G": "G", "B": "B"}
        mode = key2mode.get(key, "K (Brightness)")
        out = _apply_mode_any(img, mode, lut)
        return out.astype(np.float32, copy=False)

    def _ghs_params(self) -> dict:
        """
        Canonical preset for the drag handle — identical construction to the
        ghs_params dict built in _on_apply_ready (and consumed by
        _lut_from_ghs_preset). Function-dependent: GHS adds alpha/beta,
        ArcSinh/Log/Exp add strength (/10), PIP adds strength (/100).
        Keep this in lockstep with _on_apply_ready.
        """
        mode = self._current_mode()
        params = {
            "function": mode,
            "gamma":    self._pval(self.sG),
            "lp":       self.sLP.value() / 360.0,
            "hp":       self.sHP.value() / 360.0,
            "pivot":    float(self._sym_u),
            "channel":  self.cmb_ch.currentText(),
        }
        if mode == self.MODE_UHS:
            params["alpha"] = self._pval(self.sA)
            params["beta"]  = self._pval(self.sB)
        elif mode == self.MODE_GHS:
            params["ghs_D"]  = self._pval(self.sD)
            params["ghs_b"]  = self._pval(self.sBb)
            params["ghs_LP"] = self.sgLP.value() / 10000.0
            params["ghs_HP"] = self.sgHP.value() / 10000.0
            params["ghs_BP"] = self.sBP.value() / 10000.0
        elif mode in (self.MODE_ARCSINH, self.MODE_LOG, self.MODE_EXP):
            params["strength"] = self.sS.value() / 10.0
        elif mode == self.MODE_PIP:
            params["strength"] = self.sP.value() / 100.0
        return params

    def _on_apply_ready(self, out01: np.ndarray):
        try:
            out_masked = self._blend_with_mask(out01)

            mode = self._current_mode()

            # Single construction point — see _ghs_params().
            ghs_params = self._ghs_params()

            step = f"Hyperbolic Stretch ({self.short_label(mode)})"

            _marr, mid, mname = self._active_mask_layer()
            meta = {
                "step_name":  step,
                "command_id": "ghs",
                "preset":     dict(ghs_params),
                "ghs":        ghs_params,
                "masked":     bool(mid),
                "mask_id":    mid,
                "mask_name":  mname,
                "mask_blend": "m*out + (1-m)*src",
            }

            #saspropagate to replay system
            mw = self.parent()
            while mw is not None and not (
                hasattr(mw, "_remember_last_action_from_dialog")
                or hasattr(mw, "_remember_last_headless_command")
            ):
                mw = mw.parent()

            if mw is not None:
                if hasattr(mw, "_remember_last_action_from_dialog"):
                    try:
                        mw._remember_last_action_from_dialog("ghs", ghs_params)
                    except Exception:
                        pass
                if hasattr(mw, "_remember_last_headless_command"):
                    try:
                        mw._remember_last_headless_command(
                            "ghs", ghs_params,
                            description=step,
                        )
                        try:
                            mw._log(f"[Replay] GHS stored: fn={mode}, "
                                    f"keys={list(ghs_params.keys())}")
                        except Exception:
                            print("[Replay] GHS stored, keys=", list(ghs_params.keys()))
                    except Exception as e:
                        print("[Replay] GHS remember_last_headless_command failed:", e)

            self.doc.apply_edit(out_masked.copy(),
                                metadata=meta,
                                step_name=step)
            try:
                _p, _luts = getattr(self, "_apply_desc", None) or (ghs_params, {})
                describe_hyperbolic_stretch(
                    _p, next(iter((_luts or {}).values()), None),
                    out_masked.ndim == 2 or (out_masked.ndim == 3 and out_masked.shape[2] == 1),
                    mname if mid else None)
            except Exception:
                pass

            self._load_from_doc()

            # Reset to defaults for next pass
            self._set_sym_u(0.5)
            self.editor.clearSymmetryLine()
            self.sA.setValue(50);  self.sB.setValue(50);  self.sG.setValue(100)
            self.sS.setValue(50);  self.sP.setValue(100)
            self.sLP.setValue(0);  self.sHP.setValue(0)
            self.sD.setValue(0);   self.sBb.setValue(0)
            self.sgLP.setValue(0); self.sgHP.setValue(10000); self.sBP.setValue(0)
            self._clear_fine_overrides()
            self._rebuild_from_params()

        except Exception as e:
            QMessageBox.critical(self, self.tr("Apply failed"), str(e))

    # -----------------------------------------------------------------------
    # Image plumbing / zoom / pan
    # -----------------------------------------------------------------------

    def _load_from_doc(self):
        img = self.doc.image
        if img is None:
            from setiastro.saspro.widgets.action_prompt import offer_open_image
            offer_open_image(self, self.tr("No image"))
            return
        arr = np.asarray(img).astype(np.float32)
        if arr.dtype.kind in "ui":
            arr = arr / np.iinfo(img.dtype).max
        self._comparison.invalidate()
        self._full_img    = arr
        self._preview_img = _downsample_for_preview(arr, 1200)
        self.editor.set_reference_image(self._preview_img)
        self._update_preview_pix(self._preview_img)

    def _apply_zoom(self):
        if self._pix is None: return
        scaled = self._comparison.image(self._pix).scaled(
            self._pix.size() * self._zoom,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation)
        self.label.setPixmap(scaled)
        self.label.resize(scaled.size())

    def _set_zoom(self, z):
        ratio = preview_ratio(
            getattr(self, '_pix', None),
            getattr(self.doc, 'image', None),
        )
        self._zoom = float(max(1e-6, min(z, 8.0 / ratio)))
        self._apply_zoom()

    def _fit(self):
        if self._pix is None: return
        vp = self.scroll.viewport().size()
        if self._pix.width() == 0 or self._pix.height() == 0: return
        s = min(vp.width() / self._pix.width(), vp.height() / self._pix.height())
        self._set_zoom(max(1e-6, s))

    def _k_from_label_point(self, lbl_pt):
        if self._preview_img is None or self.label.pixmap() is None:
            return None
        pix = self.label.pixmap()
        pw, ph = pix.width(), pix.height()
        x, y   = int(lbl_pt.x()), int(lbl_pt.y())
        if not (0 <= x < pw and 0 <= y < ph):
            return None
        ih, iw = self._preview_img.shape[:2]
        ix = int(x * iw / pw); iy = int(y * ih / ph)
        ix = max(0, min(iw - 1, ix)); iy = max(0, min(ih - 1, iy))
        px = self._preview_img[iy, ix]
        k  = float(np.mean(px)) if self._preview_img.ndim == 3 else float(px)
        return max(0.0, min(1.0, k))

    def eventFilter(self, obj, ev):
        lbl = getattr(self, "label", None)
        if lbl is None:
            return False

        if obj is self.label or obj is self.scroll.viewport():
            # Double-click → set pivot
            if (ev.type() == QEvent.Type.MouseButtonDblClick
                    and ev.button() == Qt.MouseButton.LeftButton):
                lbl_pt = (ev.position().toPoint() if obj is self.label
                          else self.label.mapFrom(self.scroll.viewport(),
                                                  ev.position().toPoint()))
                k = self._k_from_label_point(lbl_pt)
                if k is not None:
                    self._set_sym_u(k)
                    self.editor.setSymmetryPoint(self._sym_u * 360.0, 0)
                    self._rebuild_from_params()
                    ev.accept(); return True

            # Ctrl+click → set pivot
            if (ev.type() == QEvent.Type.MouseButtonPress
                    and ev.button() == Qt.MouseButton.LeftButton
                    and (ev.modifiers() & Qt.KeyboardModifier.ControlModifier)):
                lbl_pt = (ev.position().toPoint() if obj is self.label
                          else self.label.mapFrom(self.scroll.viewport(),
                                                  ev.position().toPoint()))
                k = self._k_from_label_point(lbl_pt)
                if k is not None:
                    self._set_sym_u(k)
                    self.editor.setSymmetryPoint(self._sym_u * 360.0, 0)
                    self._rebuild_from_params()
                    ev.accept(); return True

        if obj is self.scroll.viewport():
            if ev.type() == QEvent.Type.Wheel:
                dy = ev.pixelDelta().y()
                if dy != 0:
                    abs_dy   = abs(dy)
                    ctrl_dn  = bool(ev.modifiers() & Qt.KeyboardModifier.ControlModifier)
                    if abs_dy <= 3:
                        base = 1.012 if ctrl_dn else 1.010
                    elif abs_dy <= 10:
                        base = 1.025 if ctrl_dn else 1.020
                    else:
                        base = 1.040 if ctrl_dn else 1.030
                    factor = base if dy > 0 else 1.0 / base
                else:
                    dy = ev.angleDelta().y()
                    if dy == 0:
                        ev.accept(); return True
                    ctrl_dn = bool(ev.modifiers() & Qt.KeyboardModifier.ControlModifier)
                    step    = 1.25 if ctrl_dn else 1.15
                    factor  = step if dy > 0 else 1.0 / step
                self._set_zoom(self._zoom * factor)
                ev.accept(); return True

            if (ev.type() == QEvent.Type.MouseButtonPress
                    and ev.button() == Qt.MouseButton.LeftButton):
                self._panning  = True; self._pan_start = ev.position()
                self.scroll.viewport().setCursor(Qt.CursorShape.ClosedHandCursor)
                ev.accept(); return True

            if ev.type() == QEvent.Type.MouseMove and self._panning:
                d = ev.position() - self._pan_start
                h = self.scroll.horizontalScrollBar()
                v = self.scroll.verticalScrollBar()
                h.setValue(h.value() - int(d.x()))
                v.setValue(v.value() - int(d.y()))
                self._pan_start = ev.position()
                ev.accept(); return True

            if (ev.type() == QEvent.Type.MouseButtonRelease
                    and ev.button() == Qt.MouseButton.LeftButton):
                self._panning = False
                self.scroll.viewport().setCursor(Qt.CursorShape.ArrowCursor)
                ev.accept(); return True

        return super().eventFilter(obj, ev)

    def _on_preview_mouse_moved(self, x: float, y: float):
        if self._panning or self._preview_img is None or self._pix is None:
            return
        ix = int(x / max(self._zoom, 1e-6))
        iy = int(y / max(self._zoom, 1e-6))
        ix = max(0, min(self._pix.width()  - 1, ix))
        iy = max(0, min(self._pix.height() - 1, iy))

        img = self._preview_img
        if img.ndim == 2 or (img.ndim == 3 and img.shape[2] == 1):
            v = float(img[iy, ix] if img.ndim == 2 else img[iy, ix, 0])
            v = float(np.clip(v, 0.0, 1.0))
            self.editor.updateValueLines(v, 0.0, 0.0, grayscale=True)
        else:
            r, g, b = img[iy, ix, 0], img[iy, ix, 1], img[iy, ix, 2]
            r = float(np.clip(r, 0.0, 1.0))
            g = float(np.clip(g, 0.0, 1.0))
            b = float(np.clip(b, 0.0, 1.0))
            self.editor.updateValueLines(r, g, b, grayscale=False)

    # -----------------------------------------------------------------------
    # Mask helpers
    # -----------------------------------------------------------------------

    def _active_mask_layer(self):
        mid = getattr(self.doc, "active_mask_id", None)
        if not mid: return None, None, None
        layer = getattr(self.doc, "masks", {}).get(mid)
        if layer is None: return None, None, None
        m = np.asarray(getattr(layer, "data", None))
        if m is None or m.size == 0: return None, None, None
        m = m.astype(np.float32, copy=False)
        if m.dtype.kind in "ui":
            m /= float(np.iinfo(m.dtype).max)
        else:
            mx = float(m.max()) if m.size else 1.0
            if mx > 1.0: m /= mx
        return np.clip(m, 0.0, 1.0), mid, getattr(layer, "name", "Mask")

    def _resample_mask_if_needed(self, mask: np.ndarray,
                                  out_hw: tuple[int, int]) -> np.ndarray:
        mh, mw = mask.shape[:2]
        th, tw = out_hw
        if (mh, mw) == (th, tw): return mask
        yi = np.linspace(0, mh - 1, th).astype(np.int32)
        xi = np.linspace(0, mw - 1, tw).astype(np.int32)
        return mask[yi][:, xi]

    def _blend_with_mask(self, processed: np.ndarray) -> np.ndarray:
        mask, _mid, _mname = self._active_mask_layer()
        if mask is None:
            return processed

        out = processed.astype(np.float32, copy=False)
        if (hasattr(self, "_full_img") and self._full_img is not None
                and out.shape[:2] == self._full_img.shape[:2]):
            src = self._full_img
        else:
            src = self._preview_img

        m = self._resample_mask_if_needed(mask, out.shape[:2])
        if out.ndim == 3 and out.shape[2] == 3:
            m = m[..., None]

        if src.ndim == 2 and out.ndim == 3:
            src = np.stack([src]*3, axis=-1)
        elif src.ndim == 3 and out.ndim == 2:
            src = src[..., 0]

        return (m * out + (1.0 - m) * src).astype(np.float32, copy=False)

    # -----------------------------------------------------------------------
    # Window geometry persistence
    # -----------------------------------------------------------------------

    def _restore_window_geometry(self):
        try:
            s = QSettings()
            g = s.value("ghs/window_geometry", None)
            if g is not None:
                self.restoreGeometry(g)
            st = s.value("ghs/splitter_state", None)
            if st is not None and getattr(self, "splitter", None) is not None:
                self.splitter.restoreState(st)
        except Exception:
            pass

    def _save_window_geometry(self):
        try:
            s = QSettings()
            s.setValue("ghs/window_geometry", self.saveGeometry())
            if getattr(self, "splitter", None) is not None:
                s.setValue("ghs/splitter_state", self.splitter.saveState())
        except Exception:
            pass

    def showEvent(self, ev):
        super().showEvent(ev)
        if not getattr(self, "_geom_restored", False):
            self._geom_restored = True

            def _after_restore_refit():
                self._restore_window_geometry()
                self._fit()

            QTimer.singleShot(0, _after_restore_refit)
            return
        QTimer.singleShot(0, self._fit)

    # -----------------------------------------------------------------------
    # Reset / Close
    # -----------------------------------------------------------------------

    def _reset(self):
        # function, channel, every slider and SP back to factory
        restore_controls(self._factory)

        self._clear_fine_overrides()
        for spec in self._fine_specs:
            self._recenter_fine(spec["fine"])     # hidden rows too
        self._set_sym_u(0.5)
        self.editor.clearSymmetryLine()
        self._rebuild_from_params()

    def closeEvent(self, ev):
        self._save_window_geometry()
        try:
            self._release_memory()
        except Exception:
            pass
        super().closeEvent(ev)

    def _release_memory(self):
        """Drop full/preview image buffers and pixmap so RAM can be reclaimed."""
        if getattr(self, "_memory_released", False):
            return
        self._memory_released = True

        self._full_img = None
        self._preview_img = None
        self._pix = None
        self._cached_processed_pix = None
        self._cached_source01 = None
        try:
            self.label.clear()
        except Exception:
            pass

        try:
            from setiastro.saspro.free_torch_memory import trim_process_memory
            trim_process_memory()
        except Exception:
            pass