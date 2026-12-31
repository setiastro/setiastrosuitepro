# src/setiastro/saspro/wimi_hr_gaia.py
# SetiAstro Suite Pro  ·  Franklin Marek  ·  www.setiastro.com
"""
The Gaia background for What's In My Image's H-R diagram, and its
publication figure.

The background is every Gaia DR4 star within 100 pc with a parallax better
than 10 sigma, binned into a density map in (BP-RP, M_G) once, offline, by
gaia/build_hr_backdrop.py, and shipped as data/gaia/hr_backdrop_100pc.npz.
The image's own stars go on top in Gaia's terms (absolute G against BP-RP).

Colour conversions for stars that have no Gaia colour of their own:
  * BP-RP from B-V, and back, fitted on 18,000 real stars at |b| > 20 deg:
    Landolt-calibrated Gaia XP synthetic B and V (gaia_xp_photometry) against
    Gaia DR4 G and BP-RP, matched by position (G 6-15, MAD scatter 0.02-0.06
    mag up to B-V 1.4). Past B-V 1.4 the M dwarfs' B-V flattens while BP-RP
    keeps rising, so no conversion is given there.
  * G-V from BP-RP: Riello et al. 2021 (A&A 649, A3), Table C.2. The same fit
    on our own pairs agrees within 0.05 mag over its range.
"""
from __future__ import annotations

import math
from functools import lru_cache
from typing import Optional

import numpy as np
from PyQt6.QtCore import QCoreApplication

BACKDROP_FILE = "data/gaia/hr_backdrop_100pc.npz"

# Pecaut & Mamajek (2013), table version 2022.04.16: dwarf BP-RP by type
SPECTRAL_TICKS = (("A0", -0.037), ("F0", 0.377), ("G0", 0.784), ("K0", 0.983),
                  ("M0", 1.84), ("M5", 3.35))
# The Sun in Gaia's bands (Casagrande & VandenBerg 2018)
SUN_BP_RP, SUN_M_G = 0.82, 4.67
# Extinction for A_V = 1 mag (Wang & Chen 2019): E(BP-RP), A_G
AV1_E_BP_RP, AV1_A_G = 1.002 - 0.589, 0.789

_BPRP_FROM_BV = (0.3451, -0.58874, 0.00789, 1.44418, 0.01539)      # np.polyval order
_BV_FROM_BPRP = (-0.07991, 0.13482, 0.10862, 0.62637, -0.00461)


def _tr(text: str) -> str:
    return QCoreApplication.translate("WIMIHRGaia", text)


# ═══════════════════════════ dust correction ═══════════════════════════

# Pecaut & Mamajek's dwarfs redder than the relations below reach: (BP-RP, value)
_RED_BV = ((1.8, 1.42), (1.97, 1.445), (2.09, 1.485), (2.23, 1.505), (2.5, 1.53), (2.78, 1.60),
           (2.94, 1.65), (3.16, 1.69), (3.35, 1.83), (3.71, 1.94), (4.16, 2.01), (4.65, 2.12),
           (5.1, 2.16))
_RED_GV = ((2.75, -1.32), (2.94, -1.40), (3.16, -1.54), (3.35, -1.70), (3.71, -1.95),
           (4.16, -2.37), (4.65, -2.98), (5.1, -3.09))


def without_dust(est, dm, gaia_axes):
    """Where a star would sit without its dust: est is gaia_dust.fetch's
    (A_G, E(BP-RP), release, G, BP-RP), dm its distance modulus. -> (x, y,
    BP-RP, B-V). B-V and M_V are converted from the dust-free Gaia colour, not
    measured and then corrected: behind 5 mag of dust an XP spectrum has next
    to no blue light left, and its B is worth nothing."""
    c = float(est[4]) - float(est[1])
    m_g = float(est[3]) - dm - float(est[0])
    bv = bv_from_bp_rp(max(c, -0.3))
    if bv is None:
        bv = float(np.interp(c, *zip(*_RED_BV)))
    if gaia_axes:
        return c, m_g, c, bv
    gv = g_minus_v(max(c, -0.5))
    if gv is None:
        gv = float(np.interp(c, *zip(*_RED_GV)))
    return bv, m_g - gv, c, bv


def dust_estimates(parent, stars):
    """gaia_dust.fetch(stars) on a worker thread, behind a progress window.
    -> (estimates, "") when it worked, (None, "") when skipped, (None, reason)
    when the archive didn't answer. The thread is a daemon and touches no Qt: a
    skipped one runs out its last request on its own."""
    import threading
    from PyQt6.QtCore import Qt, QTimer
    from PyQt6.QtWidgets import QProgressDialog
    from setiastro.saspro import gaia_dust

    stop = threading.Event()
    state = {"done": 0, "total": max(1, len(stars)), "out": None, "err": ""}

    def _progress(done, total):
        state["done"], state["total"] = done, max(1, total)

    def _work():
        try:
            state["out"] = gaia_dust.fetch(stars, cancelled=stop.is_set, progress=_progress)
        except Exception as e:                   # noqa: BLE001
            state["err"] = str(e) or type(e).__name__

    th = threading.Thread(target=_work, name="hr-dust", daemon=True)
    th.start()
    th.join(0.15)                                # all known from earlier: no window
    if th.is_alive():
        dlg = QProgressDialog(_tr("Looking up Gaia's dust estimates…"), _tr("Skip"),
                              0, 0, parent)      # one query: a busy bar, no steps
        dlg.setWindowTitle(_tr("Correct for Dust"))
        dlg.setWindowModality(Qt.WindowModality.ApplicationModal)
        dlg.setAutoClose(False)
        dlg.setAutoReset(False)
        dlg.setMinimumWidth(380)
        tick = QTimer(dlg)

        def _poll():
            if not th.is_alive():
                tick.stop()
                dlg.accept()
                return
            if state["total"] > gaia_dust.CHUNK:
                dlg.setMaximum(state["total"])
                dlg.setValue(state["done"])

        tick.timeout.connect(_poll)
        tick.start(100)
        dlg.exec()
        tick.stop()
        skipped = th.is_alive()
        dlg.deleteLater()
        if skipped:
            stop.set()
            return None, ""
    return (None, state["err"]) if state["err"] else (state["out"], "")


def _finite(v) -> Optional[float]:
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def bp_rp_from_bv(bv) -> Optional[float]:
    """Gaia BP-RP for a Johnson B-V, or None outside -0.3..1.4."""
    bv = _finite(bv)
    if bv is None or not (-0.3 <= bv <= 1.4):
        return None
    return float(np.polyval(_BPRP_FROM_BV, bv))


def bv_from_bp_rp(c) -> Optional[float]:
    """Johnson B-V for a Gaia BP-RP, or None outside -0.3..1.8."""
    c = _finite(c)
    if c is None or not (-0.3 <= c <= 1.8):
        return None
    return float(np.polyval(_BV_FROM_BPRP, c))


# Pecaut & Mamajek (2013), table version 2022.04.16: dwarf (BP-RP, Teff), B9V..M9.5V
_MAMAJEK_TEFF = (
    (-0.12, 10700), (-0.087, 10400), (-0.037, 9700), (0.005, 9300), (0.068, 8800),
    (0.11, 8600), (0.166, 8250), (0.194, 8100), (0.222, 7910), (0.263, 7760), (0.32, 7590),
    (0.327, 7400), (0.377, 7220), (0.434, 7020), (0.49, 6820), (0.518, 6750), (0.546, 6670),
    (0.587, 6550), (0.64, 6350), (0.67, 6280), (0.694, 6180), (0.719, 6050), (0.767, 5990),
    (0.784, 5930), (0.803, 5860), (0.823, 5770), (0.832, 5720), (0.841, 5680), (0.85, 5660),
    (0.869, 5600), (0.88, 5550), (0.9, 5480), (0.95, 5380), (0.983, 5270), (1.01, 5170),
    (1.1, 5100), (1.21, 4830), (1.34, 4600), (1.43, 4440), (1.53, 4300), (1.7, 4100),
    (1.73, 3990), (1.79, 3930), (1.84, 3850), (1.97, 3770), (2.09, 3660), (2.13, 3620),
    (2.23, 3560), (2.39, 3470), (2.5, 3430), (2.78, 3270), (2.94, 3210), (3.16, 3110),
    (3.35, 3060), (3.71, 2930), (4.16, 2810), (4.5, 2740), (4.65, 2680), (4.72, 2630),
    (4.86, 2570), (5.1, 2420))


def teff_from_bp_rp_table(c) -> Optional[float]:
    """Dwarf Teff for a Gaia BP-RP from Pecaut & Mamajek's table, or None
    outside its -0.12..5.1 span. For the colours Curtis 2020 does not cover
    (bluer than 0.55, redder than 3.2)."""
    c = _finite(c)
    if c is None or not (_MAMAJEK_TEFF[0][0] <= c <= _MAMAJEK_TEFF[-1][0]):
        return None
    return float(np.interp(c, [p[0] for p in _MAMAJEK_TEFF], [p[1] for p in _MAMAJEK_TEFF]))


def g_minus_v(c) -> Optional[float]:
    """G - V for a Gaia BP-RP (Riello et al. 2021), or None outside -0.5..2.75."""
    c = _finite(c)
    if c is None or not (-0.5 <= c <= 2.75):
        return None
    return -0.02704 + 0.01424 * c - 0.2156 * c * c + 0.01426 * c ** 3


# ── XP "blackbody" temperature ──────────────────────────────────────────────
# A Planck curve with a free scale, fitted in log flux to the XP spectrum over
# 450-950 nm, gives a colour temperature T_c. Real stars are not blackbodies
# (the Paschen slope and Balmer lines of A stars, the TiO bands of M dwarfs), so
# T_c runs about 20 % below Teff for M dwarfs and 50 % above it for A0 stars;
# the table below maps it onto Pecaut & Mamajek's dwarf Teff scale. Built
# from 15,926 main-sequence stars within 100 pc (Gaia DR3, G < 15, parallax
# better than 10 sigma, RUWE < 1.4; DR3 XP spectra), each star's reference
# Teff from its BP-RP. On the half not used to build it: bias under 0.4 %,
# scatter 0.15-0.3 % below 6,000 K and under 0.9 % up to 11,000 K; giants
# land within 1-2 % of Gaia's GSP-Phot Teff.
_BB_WINDOW_NM = (450.0, 950.0)
_BB_C2 = 1.438777e7                                    # hc/k in nm K
_BB_T_GRID = np.exp(np.linspace(math.log(1500.0), math.log(80000.0), 1200))
_BB_LOG_TC = (3.3048, 3.3160, 3.3325, 3.3476, 3.3617, 3.3764, 3.3900, 3.4046, 3.4197, 3.4349,
              3.4503, 3.4647, 3.4801, 3.4953, 3.5102, 3.5251, 3.5403, 3.5547, 3.5691, 3.5838,
              3.6005, 3.6157, 3.6299, 3.6453, 3.6597, 3.6754, 3.6904, 3.7051, 3.7205, 3.7351,
              3.7508, 3.7649, 3.7800, 3.7951, 3.8095, 3.8252, 3.8398, 3.8579, 3.8696, 3.8836,
              3.8989, 3.9151, 3.9298, 3.9446, 3.9596, 3.9750, 3.9890, 4.0043, 4.0211, 4.0348,
              4.0497, 4.0646, 4.0794, 4.0941, 4.1096, 4.1269, 4.1432, 4.1550, 4.1665)
_BB_LOG_TEFF = (3.4530, 3.4597, 3.4669, 3.4763, 3.4844, 3.4905, 3.4975, 3.5062, 3.5130, 3.5223,
                3.5320, 3.5387, 3.5463, 3.5541, 3.5635, 3.5741, 3.5813, 3.5899, 3.5999, 3.6169,
                3.6268, 3.6352, 3.6441, 3.6546, 3.6649, 3.6753, 3.6855, 3.6983, 3.7087, 3.7124,
                3.7266, 3.7365, 3.7517, 3.7699, 3.7793, 3.7912, 3.8017, 3.8148, 3.8210, 3.8280,
                3.8350, 3.8439, 3.8516, 3.8584, 3.8658, 3.8815, 3.8866, 3.8912, 3.8979, 3.9085,
                3.9163, 3.9236, 3.9338, 3.9383, 3.9442, 3.9541, 3.9630, 3.9699, 3.9756)


@lru_cache(maxsize=4)
def _bb_design(wl_key: tuple):
    """log Planck (up to a constant) on the fit window, one row per grid T."""
    wl = np.asarray(wl_key, dtype=np.float64)
    win = (wl >= _BB_WINDOW_NM[0]) & (wl <= _BB_WINDOW_NM[1])
    lam = wl[win]
    X = -5.0 * np.log(lam)[None, :] - np.log(np.expm1(_BB_C2 / (lam[None, :] * _BB_T_GRID[:, None])))
    return win, X


def bb_colour_temperature(flux, wl_nm) -> Optional[float]:
    """The temperature of the Planck curve that best matches the spectrum's shape
    over 450-950 nm (free scale, least squares in log flux), or None when too
    little of the window has positive flux or the best fit sits on the grid's
    edge (1,500 or 80,000 K)."""
    try:
        f = np.asarray(flux, dtype=np.float64)
        wl = np.asarray(wl_nm, dtype=np.float64)
        if f.shape != wl.shape or f.size < 10:
            return None
        win, X = _bb_design(tuple(wl.tolist()))
        y = f[win]
        ok = np.isfinite(y) & (y > 0)
        n = int(ok.sum())
        if n < 0.8 * y.size or n < 10:
            return None
        D = np.log(y[ok])[None, :] - X[:, ok]
        loss = (D * D).sum(axis=1) - D.sum(axis=1) ** 2 / n
        k = int(np.argmin(loss))
        if k == 0 or k == loss.size - 1:
            return None
        a, b, c = loss[k - 1], loss[k], loss[k + 1]        # parabola through the minimum
        den = a - 2.0 * b + c
        off = 0.5 * (a - c) / den if den > 0 else 0.0
        lt = math.log(_BB_T_GRID[k]) + off * (math.log(_BB_T_GRID[k + 1]) - math.log(_BB_T_GRID[k]))
        return float(math.exp(lt))
    except Exception:
        return None


def blackbody_teff(flux, wl_nm) -> Optional[float]:
    """Teff from an XP spectrum: bb_colour_temperature mapped onto the dwarf Teff
    scale. None when the fit fails or its colour temperature is outside the
    calibrated range (about 2,000-14,700 K, Teff 2,840-9,450 K); callers then
    use the star's colour Teff."""
    tc = bb_colour_temperature(flux, wl_nm)
    if tc is None:
        return None
    u = math.log10(tc)
    if not (_BB_LOG_TC[0] <= u <= _BB_LOG_TC[-1]):
        return None
    return float(10.0 ** np.interp(u, _BB_LOG_TC, _BB_LOG_TEFF))


@lru_cache(maxsize=1)
def load_backdrop() -> Optional[dict]:
    """The shipped density map, or None when the file is missing or unreadable.
    counts[row, col]: row = M_G from y_range[0] (bright) down, col = BP-RP."""
    try:
        from setiastro.saspro.resources import _resource_path
        with np.load(_resource_path(BACKDROP_FILE)) as d:
            return {
                "counts": np.asarray(d["counts"]),
                "x_range": tuple(float(v) for v in d["x_range"]),
                "y_range": tuple(float(v) for v in d["y_range"]),
                "n_stars": int(d["n_stars"]),
                "release": str(d["release"]),
            }
    except Exception as e:                       # noqa: BLE001
        print(f"[HR] Gaia background not loaded: {e}")
        return None


def display_density(bd: dict) -> np.ndarray:
    """The map as drawn: one bin is 0.0125 mag wide and 0.025 mag tall, several
    times wider than tall on screen, so a lone star drew as a dash. A small
    Gaussian rounds it into a soft dot; the result is in stars, a lone star
    peaking near 1."""
    from scipy.ndimage import gaussian_filter
    sy, sx = 1.6, 0.6
    n = gaussian_filter(bd["counts"].astype(np.float64), sigma=(sy, sx), mode="constant")
    return n * (2.0 * math.pi * sy * sx)


# BP-RP -> the colour the background is drawn in on a dark page (blue-white
# through cream to orange, roughly the stars' own colours)
_DARK_STOPS = ((-0.4, (160, 190, 255)), (0.3, (222, 230, 255)), (0.8, (255, 238, 214)),
               (1.6, (255, 196, 132)), (2.6, (255, 150, 64)), (4.0, (255, 122, 40)))


def backdrop_image(bd: dict):
    """The background as an RGBA PIL image for the dark interactive page,
    one pixel per bin, top row = brightest M_G."""
    from PIL import Image
    counts = display_density(bd)
    ny, nx = counts.shape
    x0, x1 = bd["x_range"]
    xc = x0 + (np.arange(nx) + 0.5) * (x1 - x0) / nx
    xs = np.array([s[0] for s in _DARK_STOPS])
    rgb = np.stack([np.interp(xc, xs, [s[1][k] for s in _DARK_STOPS]) for k in range(3)], -1)
    occupied = counts > 0.08
    top = np.percentile(counts[occupied], 99.5) if occupied.any() else 1.0
    a = np.clip(np.log1p(counts) / np.log1p(max(top, 2.0)), 0.0, 1.0)
    alpha = np.where(occupied, np.clip(0.15 + 1.4 * a, 0.0, 1.0), 0.0)
    img = np.empty((ny, nx, 4), dtype=np.uint8)
    img[..., :3] = np.clip(rgb[None, :, :] * (0.55 + 0.45 * a[..., None]), 0, 255)
    img[..., 3] = np.round(alpha * 255.0)
    return Image.fromarray(img, "RGBA")


def backdrop_caption(bd: dict) -> str:
    return _tr("Background: Gaia {0}, {1:,} stars within 100 pc (parallax better than 10σ)").format(
        bd.get("release", "DR4"), int(bd.get("n_stars", 0)))


# Where the sequences are labelled on the background (BP-RP, M_G). The main
# sequence from just under its band: dust and youth put field stars above it,
# so a label up there reads as naming them.
SEQUENCE_LABELS = (("Main sequence", 1.5, 9.9), ("Giants", 1.55, -0.4), ("White dwarfs", 0.05, 15.2))


# ═══════════════════════════ publication figure ═══════════════════════════

def _mpl_color(c):
    """A plotly colour ('rgb(r,g,b)', '#rrggbb', a name) as matplotlib takes it."""
    if isinstance(c, str) and c.startswith("rgb"):
        try:
            vals = [float(v) for v in c[c.index("(") + 1:c.index(")")].split(",")[:3]]
            return tuple(min(1.0, max(0.0, v / 255.0)) for v in vals)
        except ValueError:
            return "#888888"
    return c


def draw_publication(fig, d: dict):
    """The diagram in the publication style (exoplanet_sciplot.STYLE) on a
    matplotlib Figure. d: axes ('gaia' | 'bv'), x, y, names, colors, outlier,
    backdrop (dict or None), show_sun, x_range, y_range, label_stars, dust (an
    estimate or None per star; None when the stars are drawn as observed)."""
    import matplotlib as mpl
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import Patch
    from setiastro.saspro.exoplanet_sciplot import STYLE, INK, INK_2

    gaia = d["axes"] == "gaia"
    x = np.asarray(d["x"], dtype=float)
    y = np.asarray(d["y"], dtype=float)
    out = np.asarray(d.get("outlier") or [False] * x.size, dtype=bool)
    colors = [_mpl_color(c) for c in d["colors"]]
    (x_lo, x_hi), (y_lo, y_hi) = d["x_range"], d["y_range"]
    handles = []
    with mpl.rc_context(STYLE):
        fig.clear()
        ax = fig.add_subplot(111)
        bd = d.get("backdrop")
        if bd is not None:
            # the raw bins: at print resolution they read as a crisp scatter,
            # where display_density's soft edges turn into grey blotches
            c = bd["counts"].astype(np.float64)
            (bx0, bx1), (by0, by1) = bd["x_range"], bd["y_range"]
            occupied = c > 0
            top = np.percentile(c[occupied], 99.5) if occupied.any() else 1.0
            img = np.ma.masked_where(~occupied, np.log10(np.maximum(c, 1.0)))
            cmap = LinearSegmentedColormap.from_list("hr_bg", ["#cfcfcf", "#7a7a7a", "#1f1f1f"])
            ax.imshow(img, extent=(bx0, bx1, by1, by0), origin="upper", aspect="auto",
                      cmap=cmap, vmin=0.0, vmax=max(math.log10(max(top, 2.0)), 0.3),
                      interpolation="nearest", zorder=0, rasterized=True)
            handles.append(Patch(facecolor="#9a9a9a", edgecolor="none",
                                 label=f"Gaia {bd.get('release', 'DR4')}, d < 100 pc "
                                       f"(N = {int(bd.get('n_stars', 0)):,})"))
            for text, lx, ly in SEQUENCE_LABELS:
                if x_lo < lx < x_hi and min(y_lo, y_hi) < ly < max(y_lo, y_hi):
                    ax.text(lx, ly, text, color=INK_2, fontsize=9, style="italic",
                            ha="center", va="center", zorder=1)
        size = max(9.0, min(40.0, 400.0 / math.sqrt(max(1, x.size))))
        norm = ~out
        dust = d.get("dust")                     # None: not asked for
        fixed = norm if dust is None else norm & np.array([e is not None for e in dust], dtype=bool)
        as_is = norm & ~fixed
        if fixed.any():
            handles.append(ax.scatter(
                x[fixed], y[fixed], s=size, c=[colors[i] for i in np.nonzero(fixed)[0]],
                edgecolors=INK, linewidths=0.45, zorder=3,
                label=("Field stars" if dust is None else "Corrected for dust")
                      + f" (N = {int(fixed.sum())})"))
        if as_is.any():
            handles.append(ax.scatter(x[as_is], y[as_is], s=size, facecolors="none",
                                      edgecolors=INK, linewidths=0.7, zorder=3,
                                      label=f"No dust estimate (N = {int(as_is.sum())})"))
        if out.any():
            handles.append(ax.scatter(x[out], y[out], s=size * 1.6, marker="^", facecolors="none",
                                      edgecolors="#d62f2f", linewidths=0.9, zorder=3,
                                      label=f"Spectral outliers (N = {int(out.sum())})"))
        if d.get("show_sun"):
            sx, sy = (SUN_BP_RP, SUN_M_G) if gaia else (0.65, 4.83)
            handles.append(ax.scatter([sx], [sy], s=110, marker=r"$\odot$", color="#b88a00",
                                      zorder=4, label="Sun"))
        if d.get("label_stars") and 0 < x.size <= 15:
            for xi, yi, nm in zip(x, y, d["names"]):
                ax.annotate(nm, (xi, yi), xytext=(4, 3), textcoords="offset points",
                            fontsize=7, color=INK, zorder=5)
        if gaia:
            ax.set_xlabel(r"$G_{\mathrm{BP}}-G_{\mathrm{RP}}$ (mag)")
            ax.set_ylabel(r"$M_G$ (mag)")
            # reddening vector for A_V = 1 mag, in the empty upper right
            ax0 = x_lo + 0.70 * (x_hi - x_lo)
            ay0 = y_lo + 0.30 * (y_hi - y_lo)
            ax.annotate("", xy=(ax0 + AV1_E_BP_RP, ay0 + AV1_A_G), xytext=(ax0, ay0),
                        arrowprops=dict(arrowstyle="-|>", color=INK_2, lw=1.0), zorder=2)
            ax.text(ax0 + AV1_E_BP_RP + 0.06, ay0 + AV1_A_G, r"$A_V = 1$", color=INK_2,
                    fontsize=8.5, va="center", zorder=2)
            ax.tick_params(axis="x", which="both", top=False)
            sec = ax.secondary_xaxis("top")
            ticks = [(t, v) for t, v in SPECTRAL_TICKS if x_lo <= v <= x_hi]
            sec.set_xticks([v for _t, v in ticks], labels=[t for t, _v in ticks])
            sec.tick_params(axis="x", which="minor", top=False)
        else:
            ax.set_xlabel(r"$B-V$ (mag)")
            ax.set_ylabel(r"$M_V$ (mag)")
        ax.set_xlim(x_lo, x_hi)
        ax.set_ylim(max(y_lo, y_hi), min(y_lo, y_hi))       # bright at the top
        if handles:
            leg = ax.legend(handles=handles, loc="upper right", markerscale=1.0)
            # A star behind the legend: raise the top of the axis until it clears.
            box = leg.get_window_extent(fig.canvas.get_renderer()).transformed(
                ax.transAxes.inverted())
            low, top = ax.get_ylim()                        # faint, bright
            tall = 1.0 - box.y0                             # the legend, in axis heights
            under = y[(x >= x_lo + box.x0 * (x_hi - x_lo)) & (y < top + tall * (low - top))]
            if under.size and 0.0 < tall < 0.5:
                ax.set_ylim(low, (float(under.min()) - 0.4 - tall * low) / (1.0 - tall))


def show_publication_dialog(parent, d: dict):
    """Open the figure in a window with Save Figure (300 dpi PNG, PDF, SVG).
    The caller sets WA_DeleteOnClose."""
    from PyQt6.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, QPushButton,
                                 QFileDialog, QMessageBox)
    from setiastro.saspro.exoplanet_sciplot import SciPlotWidget

    dlg = QDialog(parent)
    dlg.setWindowTitle(_tr("H-R Diagram: Publication Figure"))
    lay = QVBoxLayout(dlg)
    plot = SciPlotWidget(dlg, figsize=(7.0, 6.2))
    draw_publication(plot.figure, d)
    plot.refresh()
    lay.addWidget(plot, 1)
    row = QHBoxLayout()
    row.addStretch(1)
    save_btn = QPushButton(_tr("Save Figure…"))
    save_btn.setToolTip(_tr("Save the figure as a 300 dpi PNG, or as a vector PDF or SVG."))
    close_btn = QPushButton(_tr("Close"))
    row.addWidget(save_btn)
    row.addWidget(close_btn)
    lay.addLayout(row)

    def _save():
        path, filt = QFileDialog.getSaveFileName(
            dlg, _tr("Save Figure"), "hr_diagram.png",
            "PNG image, 300 dpi (*.png);;PDF (*.pdf);;SVG (*.svg)")
        if not path:
            return
        if not path.lower().endswith((".png", ".pdf", ".svg")):
            path += ".pdf" if "PDF" in filt else ".svg" if "SVG" in filt else ".png"
        try:
            plot.save(path)
        except Exception as e:                   # noqa: BLE001
            QMessageBox.warning(dlg, _tr("Save Figure"),
                                _tr("Could not save the figure:\n{0}").format(e))

    save_btn.clicked.connect(_save)
    close_btn.clicked.connect(dlg.close)
    dlg.resize(820, 760)
    dlg.show()
    return dlg
