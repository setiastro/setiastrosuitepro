#src/setiastro/saspro/imageops/continuum_calibration.py
"""Spectrophotometric calibration for Continuum Subtraction.

The continuum that a narrowband (NB) frame shares with a broadband (BB) frame
is removed as  line = NB - k * BB.  This module measures k instead of asking
for it.

* Every star is measured with aperture photometry and a local annulus
  background, in both frames, after the BB frame has been aligned to the NB
  frame to a fraction of a pixel and the sharper frame blurred to the other's
  PSF. k for the diffuse continuum is the robust star ratio.
* For OIII, when a blue frame is available, the continuum is a fitted blend
  of B and G (OIII at 500.7 nm sits on the B/G filter boundary). On 212 M33
  stars that cut the star-to-star spread from 4.1% (G alone) to 1.6%.
* Gaia XP spectra (DR4, or DR3 in an older library), when the frame is
  plate-solved and the library is installed, predict each star's own NB/BB
  continuum ratio through the user's sensor and filter curves. The prediction
    - referees each star: one brighter in NB than its continuum predicts
      carries line emission, and that excess is kept;
    - predicts k for galaxy light, which differs from field stars (the old
      star-based white balance assumed they were the same);
    - gives the fraction of the line the broadband itself carries, and an
      absolute surface-brightness scale.
  XP resolution (8.5 nm at Ha, ~14 nm at OIII) is coarser than most NB
  filters, so it smears each star's own Balmer absorption. Resolved stellar
  templates correct for that before the fit.
* Each star is then cancelled at its own measured ratio (red and blue stars
  differ by up to 40% through an Ha filter), unless the referee says the
  excess is emission.

Nothing here touches Qt. Logs are English print() lines.
"""
from __future__ import annotations

import math
import os
import threading
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None
try:
    import sep
except Exception:  # pragma: no cover
    sep = None

# numpy 1.x has only trapz; 2.x renames it.
_trapz = getattr(np, "trapezoid", None) or np.trapz

# Line centres (nm, rest frame) and the XP line-spread FWHM there
# (Montegriffo et al. 2023, A&A 674, A3: 8.5 nm at 660 nm, 12.9 at 490, 14.6
# at 510). The SII filter centre sits between the 671.6/673.1 doublet.
LINE_CENTRE_NM = {"Ha": 656.28, "SII": 672.4, "OIII": 500.7}
WL_FINE = np.arange(336.0, 1020.0001, 0.1)

# Gaia lookups are serialised: the tool calibrates Ha, SII and OIII on
# parallel threads and the library shares its sqlite connections.
_GAIA_LOCK = threading.Lock()


def xp_lsf_fwhm_nm(wl_nm: float) -> float:
    if wl_nm >= 640.0:                      # RP
        return 8.5
    # BP: 12.9 nm at 490 rising to 14.6 at 510; held flat outside
    return float(np.clip(12.9 + (wl_nm - 490.0) * (14.6 - 12.9) / 20.0, 11.0, 16.0))


# ── small robust helpers ─────────────────────────────────────────────────────

def _mad_sigma(v: np.ndarray) -> float:
    v = np.asarray(v, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return float("nan")
    return float(1.4826 * np.median(np.abs(v - np.median(v))))


def robust_background(img: np.ndarray, sample: int = 400_000) -> tuple[float, float]:
    """(level, sigma) of the background: an iterated 3-sigma clipped median
    on a strided sample. On a frame filled by a galaxy this is the typical
    floor, not the sky -- only used to keep the output background where the
    NB frame had it."""
    a = np.asarray(img, dtype=np.float32).reshape(-1)
    step = max(1, a.size // sample)
    s = a[::step]
    s = s[np.isfinite(s)]
    if s.size == 0:
        return 0.0, 0.0
    for _ in range(6):
        med = float(np.median(s))
        sig = _mad_sigma(s)
        if not np.isfinite(sig) or sig <= 0:
            break
        keep = np.abs(s - med) < 3.0 * sig
        if keep.all():
            break
        s = s[keep]
    return float(np.median(s)), float(_mad_sigma(s))


def _native(img: np.ndarray) -> np.ndarray:
    a = np.asarray(img, dtype=np.float32)
    if not a.flags["C_CONTIGUOUS"] or a.dtype.byteorder not in ("=", "|"):
        a = np.ascontiguousarray(a.astype(np.float32))
    return a


# ── stars ────────────────────────────────────────────────────────────────────

def detect_stars(img: np.ndarray, *, min_stars: int = 300,
                 ladder: Sequence[float] = (100.0, 50.0, 20.0, 10.0, 5.0)):
    """SEP detections on a mesh-background-subtracted copy, strictest
    threshold first: low thresholds on nebula or galaxy frames make SEP
    deblend structure for minutes."""
    if sep is None:
        raise RuntimeError("sep is not available")
    data = _native(img)
    bkg = sep.Background(data, bw=64, bh=64, fw=3, fh=3)
    sub = data - bkg.back()
    rms = float(bkg.globalrms) or float(_mad_sigma(sub[::17, ::17]))
    try:
        sep.set_extract_pixstack(max(3_000_000, sub.size // 4))
        sep.set_sub_object_limit(4096)
    except Exception:
        pass
    objs = None
    for thr in ladder:
        try:
            o = sep.extract(sub, thr, err=rms, minarea=9, deblend_cont=0.005)
        except Exception:
            continue
        objs = o
        if len(o) >= min_stars:
            break
    return objs, sub, rms


def half_light_radius(img_sub: np.ndarray, x, y) -> float:
    if x.size == 0:
        return float("nan")
    r, fl = sep.flux_radius(_native(img_sub), x, y, np.full(x.size, 30.0), 0.5,
                            subpix=5)
    r = r[(fl == 0) & np.isfinite(r) & (r > 0.5)]
    return float(np.median(r)) if r.size else float("nan")


def _isolated(x, y, flux, radius):
    """True where no other detection brighter than 5% of the star sits
    within `radius`."""
    from scipy.spatial import cKDTree
    pts = np.column_stack([x, y])
    t = cKDTree(pts)
    out = np.ones(x.size, bool)
    for i, nb in enumerate(t.query_ball_point(pts, radius)):
        for j in nb:
            if j != i and flux[j] > 0.05 * flux[i]:
                out[i] = False
                break
    return out


def micro_align(nb_sub, bb_sub, x, y, r50: float):
    """Affine taking BB pixel positions onto NB ones, from star centroids.
    Returns (M 2x3 or None, info). None when the frames already agree to
    0.03 px or the fit is not a near-identity (a real registration problem,
    which is not ours to fix silently)."""
    info = {"n": 0, "shift_px": 0.0, "rms_px": float("nan")}
    if cv2 is None or x.size < 12:
        return None, info
    sig = max(1.0, r50 / 1.1774)
    xh, yh, fh = sep.winpos(_native(nb_sub), x, y, np.full(x.size, sig))
    xb, yb, fb = sep.winpos(_native(bb_sub), x, y, np.full(x.size, sig))
    ok = (fh == 0) & (fb == 0) & np.isfinite(xh) & np.isfinite(xb)
    ok &= (np.hypot(xh - x, yh - y) < 3) & (np.hypot(xb - x, yb - y) < 3)
    if ok.sum() < 12:
        return None, info
    src = np.column_stack([xb[ok], yb[ok]]).astype(np.float32)
    dst = np.column_stack([xh[ok], yh[ok]]).astype(np.float32)
    M, inl = cv2.estimateAffine2D(src, dst, method=cv2.RANSAC,
                                  ransacReprojThreshold=0.5, maxIters=4000)
    if M is None:
        return None, info
    inl = inl.reshape(-1).astype(bool)
    info["n"] = int(inl.sum())
    h, w = nb_sub.shape[:2]
    corners = np.array([[0, 0], [w, 0], [0, h], [w, h], [w / 2, h / 2]], np.float64)
    moved = corners @ M[:, :2].T + M[:, 2]
    disp = np.hypot(*(moved - corners).T)
    info["shift_px"] = float(disp.max())
    res = dst[inl] - (src[inl] @ M[:, :2].T + M[:, 2])
    info["rms_px"] = float(np.sqrt(np.mean(np.sum(res ** 2, axis=1)))) if inl.any() else float("nan")
    lin = M[:, :2]
    near_identity = (np.abs(lin - np.eye(2)).max() < 2e-3) and disp.max() < 4.0
    if info["n"] < 12 or not near_identity or disp.max() < 0.03:
        return None, info
    return M.astype(np.float64), info


def aperture_flux(img, x, y, r, ann):
    f, _, flag = sep.sum_circle(_native(img), x, y, r, bkgann=ann, subpix=5)
    return f, flag


def nnls_blend(y: np.ndarray, X: np.ndarray, clip: float = 2.5, iters: int = 10):
    """Non-negative weights w with y ~ X w, minimising RELATIVE residuals,
    with iterative MAD clipping in log space. Returns (w, scatter, keep)."""
    from scipy.optimize import nnls
    m = np.isfinite(y) & np.all(np.isfinite(X), axis=1) & (y > 0)
    w = np.zeros(X.shape[1])
    s = float("nan")
    for _ in range(iters):
        if m.sum() < max(6, X.shape[1] * 3):
            break
        wt = 1.0 / y[m]
        w, _ = nnls(X[m] * wt[:, None], y[m] * wt)
        model = X @ w
        good = model > 0
        r = np.full(y.size, np.inf)
        r[good] = np.log(y[good] / model[good])
        rm = r[m & good]
        med = float(np.median(rm))
        s = _mad_sigma(rm)
        new = m & good & (np.abs(r - med) < clip * max(s, 1e-4))
        if new.sum() == m.sum():
            m = new
            break
        m = new
    return w, s, m


# ── curves and Gaia ──────────────────────────────────────────────────────────

def _on_fine(curve):
    if curve is None:
        return np.ones_like(WL_FINE)
    wl_a, v = curve
    wl = np.asarray(wl_a, float) / 10.0                       # Å -> nm
    v = np.asarray(v, float)
    o = np.argsort(wl)
    t = np.interp(WL_FINE, wl[o], v[o], left=0.0, right=0.0)
    if np.nanmax(t) > 1.5:                                    # percent
        t = t / 100.0
    return np.clip(t, 0.0, None)


def tophat(centre_nm: float, fwhm_nm: float) -> np.ndarray:
    return ((WL_FINE >= centre_nm - fwhm_nm / 2) & (WL_FINE <= centre_nm + fwhm_nm / 2)).astype(float)


def _smooth_fine(f: np.ndarray, fwhm_nm: float) -> np.ndarray:
    s = fwhm_nm / 2.3548 / 0.1
    n = int(4 * s)
    k = np.exp(-0.5 * (np.arange(-n, n + 1) / s) ** 2)
    k /= k.sum()
    return np.convolve(np.pad(f, n, mode="edge"), k, mode="valid")


def bridge_line(spec_fine: np.ndarray, centre_nm: float, half_nm: float) -> np.ndarray:
    """The continuum under a line: replace centre +- half_nm by a straight
    line fitted to the flux in the two windows of the same width beside it.
    Works on one spectrum or a stack (last axis = wavelength).

    The NB prediction is built from this, never from the flux at the line
    itself: an XP source with its own emission (an AGN nucleus, a Be star,
    a planetary nebula) would otherwise be predicted to carry its line as
    'continuum', and the referee would cancel real emission."""
    f = np.array(spec_fine, dtype=np.float64, copy=True)
    flat = f.reshape(-1, f.shape[-1])
    side = ((WL_FINE >= centre_nm - 2 * half_nm) & (WL_FINE <= centre_nm - half_nm)) | \
           ((WL_FINE >= centre_nm + half_nm) & (WL_FINE <= centre_nm + 2 * half_nm))
    mid = (WL_FINE > centre_nm - half_nm) & (WL_FINE < centre_nm + half_nm)
    if side.sum() < 4 or not mid.any():
        return f
    xs = WL_FINE[side] - centre_nm
    A = np.column_stack([np.ones(xs.size), xs])
    coef, *_ = np.linalg.lstsq(A, flat[:, side].T, rcond=None)      # (2, n)
    xm = WL_FINE[mid] - centre_nm
    flat[:, mid] = (coef[0][:, None] + coef[1][:, None] * xm[None, :])
    return flat.reshape(f.shape)


def bridge_half_width(centre_nm: float, nb_fwhm_nm: float) -> float:
    return max(1.2 * xp_lsf_fwhm_nm(centre_nm), 0.75 * nb_fwhm_nm + 2.0)


def _synth(spec_fine: np.ndarray, T: np.ndarray) -> np.ndarray:
    """Photon-counting synthetic flux, integral of f * lambda * T."""
    return _trapz(spec_fine * (WL_FINE * T), WL_FINE, axis=-1)


def _colour(spec_fine: np.ndarray) -> np.ndarray:
    b = _synth(spec_fine, tophat(450.0, 80.0))
    r = _synth(spec_fine, tophat(750.0, 80.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        return -2.5 * np.log10(b / r)


@dataclass
class CurveSet:
    """System response pieces, all on WL_FINE. `bb` holds one curve per
    continuum channel, in the same order as the frames handed in."""
    qe: np.ndarray
    lp: np.ndarray
    bb: list
    nb: np.ndarray
    names: dict = field(default_factory=dict)
    templates: dict = field(default_factory=dict)      # name -> f_lambda on WL_FINE


_ABS_CACHE: dict = {}


def _absorption_model(curves: CurveSet, centre_nm: float, half_nm: float, key) -> Optional[tuple]:
    """Resolved-template flux in the NB filter over the continuum the XP
    prediction is built from (template smoothed to XP resolution, then
    bridged across the line), as a quadratic in colour. That ratio is each
    star's own Balmer absorption, which XP cannot resolve in a filter
    narrower than its line-spread."""
    hit = _ABS_CACHE.get(key)
    if hit is not None:
        return hit
    stellar = [(n, f) for n, f in curves.templates.items() if not n.upper().startswith("GALAXY")
               and n.upper() != "AVERAGEGALAXY"]
    if len(stellar) < 10:
        return None
    lsf = xp_lsf_fwhm_nm(centre_nm)
    T = curves.nb * curves.qe * curves.lp
    cs, la = [], []
    for _n, f in stellar:
        if not np.all(np.isfinite(f)) or np.nanmax(f) <= 0:
            continue
        c = float(_colour(f))
        if not (-1.0 < c < 2.2):
            continue
        a = _synth(f, T) / max(_synth(bridge_line(_smooth_fine(f, lsf), centre_nm, half_nm), T), 1e-300)
        if np.isfinite(a) and a > 0:
            cs.append(c)
            la.append(math.log(a))
    if len(cs) < 10:
        return None
    p = np.polyfit(cs, la, 2)
    out = (p, float(min(cs)), float(max(cs)))
    _ABS_CACHE[key] = out
    return out


# Typical broadband passbands (50% points, nm), for a channel whose filter
# curve is not known. The fit's colour term absorbs the shape; only the
# line-in-broadband fraction leans on the width.
GENERIC_BANDS_NM = {"R": (600.0, 700.0), "G": (490.0, 575.0), "B": (400.0, 505.0)}


def load_curves(paths: Sequence[str], sensor: str, bb_names: Sequence[str],
                lp_names: Sequence[str], line: str, nb_fwhm_nm: float,
                bb_fallback: Optional[Sequence] = None) -> Optional[CurveSet]:
    """Curves from SASP-format FITS files (user curves first).

    No sensor curve is needed, and Continuum Subtract passes none: across a
    single filter's passband the QE changes by a few percent, and the Gaia
    fit's colour term measures what is left. Measured with and without the
    IMX492 curve on NGC 4151 and M33 (Ha/R, OIII/B+G): k identical, galaxy
    factor within 0.1%, line-in-broadband fraction within 0.15 points.

    A broadband name the library lacks falls back to bb_fallback[i] -- a
    (lo, hi) top-hat in nm -- or a flat response without one."""
    try:
        from setiastro.saspro.sfcc import _read_sasp_tables, _sasp_tables
    except Exception:
        return None
    paths = [p for p in paths if p and os.path.exists(p)]
    if not paths:
        return None
    names = [n for n in [sensor, *bb_names, *lp_names] if n and n != "(None)"]
    curves = _read_sasp_tables(paths, names, "THROUGHPUT")
    templates = {}
    for p in paths:
        try:
            for key, t in _sasp_tables(p).items():
                if t.get("ctype") == "SED" and "FLUX" in t and "WAVELENGTH" in t and key not in templates:
                    wl = np.asarray(t["WAVELENGTH"], float)
                    if np.nanmax(wl) < 2000:                      # nm already
                        wl = wl * 10.0
                    templates[key] = np.interp(WL_FINE, wl / 10.0, np.asarray(t["FLUX"], float))
        except Exception:
            continue
    lp = np.ones_like(WL_FINE)
    for n in lp_names:
        if n and n != "(None)" and n in curves:
            lp = lp * _on_fine(curves[n])
    centre = LINE_CENTRE_NM.get(line, 656.28)
    return CurveSet(
        qe=_on_fine(curves.get(sensor)) if sensor in curves else np.ones_like(WL_FINE),
        lp=lp,
        bb=[_on_fine(curves.get(n)) if n in curves
            else (tophat(0.5 * (fb[0] + fb[1]), fb[1] - fb[0]) if fb else np.ones_like(WL_FINE))
            for n, fb in zip(bb_names, list(bb_fallback or []) + [None] * len(bb_names))],
        nb=tophat(centre, nb_fwhm_nm),
        names={"sensor": sensor if sensor in curves else None,
               "bb": [n if n in curves else None for n in bb_names],
               "lp": [n for n in lp_names if n in curves],
               "nb_fwhm": float(nb_fwhm_nm)},
        templates=templates,
    )


def wcs_from_header(header):
    """astropy WCS from a FITS header or a dict of cards; None if the
    header carries no celestial solution."""
    if header is None:
        return None
    try:
        from astropy.io import fits
        from astropy.wcs import WCS
        import warnings
        if isinstance(header, dict):
            h = fits.Header()
            for k, v in header.items():
                try:
                    if isinstance(v, dict) and "value" in v:
                        v = v["value"]
                    h[str(k)[:8] if len(str(k)) <= 8 else k] = v
                except Exception:
                    continue
            header = h
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            w = WCS(header, naxis=2, relax=True)
        if not w.has_celestial:
            return None
        return w
    except Exception:
        return None


def gaia_spectra_for(ra, dec, radius_arcsec: float = 2.0):
    """{index: (source_id, flux on the library grid)} for detections with an
    XP spectrum in the local library within the radius. Returns (dict, wl)
    or (None, None) when no library is installed."""
    try:
        from setiastro.saspro.gaia_database import get_library, WL_GRID
    except Exception:
        return None, None
    with _GAIA_LOCK:
        try:
            lib = get_library()
            if not lib.installed_bands():
                return None, None
            hits = lib.find_nearest_batch(list(zip(map(float, ra), map(float, dec))),
                                          radius_arcsec=radius_arcsec)
            out = {}
            for i, (sid, _sep) in hits.items():
                spec = lib.get_spectrum(int(sid))
                if spec is not None and spec.flux is not None:
                    f = np.asarray(spec.flux, dtype=np.float64)
                    if np.all(np.isfinite(f)) and f.max() > 0:
                        out[int(i)] = (int(sid), f)
            return out, np.asarray(WL_GRID, dtype=np.float64)
        except Exception as e:
            print(f"[ContSub] Gaia XP lookup failed: {e}")
            return None, None


# ── the calibration ──────────────────────────────────────────────────────────

@dataclass
class PairCalibration:
    line: str
    k: float                                # NB per unit of the continuum model
    weights: np.ndarray                     # continuum model = sum(weights * BB_c)
    nb_bg: float
    cont_bg: float
    blur_nb: float = 0.0
    blur_bb: list = field(default_factory=list)
    affines: list = field(default_factory=list)
    eps: float = 0.0                        # line fraction subtracted with the BB
    k_galaxy: float = float("nan")
    info: dict = field(default_factory=dict)
    star_terms: Optional[dict] = None       # per-star cancellation (x, y, flux, ratio)


def calibrate_pair(nb: np.ndarray, bbs: Sequence[np.ndarray], *, line: str = "Ha",
                   header=None, curves: Optional[CurveSet] = None,
                   use_gaia: bool = True, per_star: bool = True,
                   log=print) -> PairCalibration:
    """Measure everything continuum subtraction needs for one NB frame and
    its continuum frame(s). `bbs` is one frame, or two for a fitted blend
    (OIII with B and G). Frames must share one pixel grid (registered)."""
    if sep is None:
        raise RuntimeError("sep is required for photometric calibration")
    nb = np.asarray(nb, dtype=np.float32)
    bbs = [np.asarray(b, dtype=np.float32) for b in bbs]
    H, W = nb.shape[:2]
    info: dict = {"line": line, "n_bands": len(bbs)}

    nb_bg, nb_sig = robust_background(nb)
    info["nb_sigma"] = nb_sig
    bb_bg = [robust_background(b) for b in bbs]
    info["bb_sigma"] = [s for _, s in bb_bg]

    # Stars: detect on the first continuum frame (stars are brightest there).
    objs, bb0_sub, _ = detect_stars(bbs[0])
    if objs is None or len(objs) < 10:
        raise RuntimeError("too few stars detected in the continuum frame")
    info["n_detected"] = int(len(objs))
    x0, y0 = objs["x"].astype(np.float64), objs["y"].astype(np.float64)
    fl0 = objs["flux"].astype(np.float64)

    nb_data = _native(nb)
    nb_sub = nb_data - sep.Background(nb_data, bw=64, bh=64, fw=3, fh=3).back()
    bb_subs = [bb0_sub] + [_native(b) - sep.Background(_native(b), bw=64, bh=64, fw=3, fh=3).back()
                           for b in bbs[1:]]

    # Half-light radii on bright, isolated, unsaturated detections.
    peak_ok = objs["peak"] < 0.5 * max(float(np.nanmax(bb0_sub)), 1e-6)
    iso = _isolated(x0, y0, fl0, 30.0)
    cand = np.where(peak_ok & iso & (objs["flag"] == 0)
                    & (x0 > 40) & (x0 < W - 40) & (y0 > 40) & (y0 < H - 40))[0]
    cand = cand[np.argsort(-fl0[cand])][:400]
    xs, ys = x0[cand], y0[cand]
    r50_nb = half_light_radius(nb_sub, xs, ys)
    r50_bb = [half_light_radius(b, xs, ys) for b in bb_subs]
    info["r50_nb"] = r50_nb
    info["r50_bb"] = r50_bb

    # Micro-alignment of each continuum frame onto the NB frame.
    affines = []
    align_info = []
    for b in bb_subs:
        M, ai = micro_align(nb_sub, b, xs, ys, np.nanmax([r50_nb, *r50_bb]))
        affines.append(M)
        align_info.append(ai)
    info["align"] = align_info

    def _warp(img, M):
        if M is None or cv2 is None:
            return img
        return cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_CUBIC,
                              borderMode=cv2.BORDER_REPLICATE)

    # PSF match: blur everything up to the broadest frame.
    target = np.nanmax([r50_nb, *r50_bb])
    def _blur_sigma(r):
        if not np.isfinite(r) or not np.isfinite(target):
            return 0.0
        s = math.sqrt(max(target ** 2 - r ** 2, 0.0)) / 1.1774
        return s if s > 0.3 else 0.0
    blur_nb = _blur_sigma(r50_nb)
    blur_bb = [_blur_sigma(r) for r in r50_bb]
    info["blur_nb"] = blur_nb
    info["blur_bb"] = blur_bb

    def _prep_nb(img):
        img = np.asarray(img, dtype=np.float32)
        if blur_nb > 0 and cv2 is not None:
            img = cv2.GaussianBlur(img, (0, 0), blur_nb)
        return img

    def _prep_bb(img, c):
        img = _warp(np.asarray(img, dtype=np.float32), affines[c])
        if blur_bb[c] > 0 and cv2 is not None:
            img = cv2.GaussianBlur(img, (0, 0), blur_bb[c])
        return img

    nb_p = _native(_prep_nb(nb))
    bb_p = [_native(_prep_bb(b, c)) for c, b in enumerate(bbs)]

    # Photometry on the matched frames.
    F = 2.0 * float(target) / 1.1774 if np.isfinite(target) else 6.0   # ~FWHM
    r_ap, ann = 2.5 * F, (4.0 * F, 6.5 * F)
    edge = 6.5 * F + 2
    inside = (x0 > edge) & (x0 < W - edge) & (y0 > edge) & (y0 < H - edge)
    xi, yi = x0[inside], y0[inside]
    f_nb, fl_nb = aperture_flux(nb_p, xi, yi, r_ap, ann)
    f_bb, fl_bb = [], []
    for b in bb_p:
        f, fl = aperture_flux(b, xi, yi, r_ap, ann)
        f_bb.append(f)
        fl_bb.append(fl)
    f_bb = np.column_stack(f_bb)

    # Saturation: the peak within the core, in each raw frame
    def _peaks(img):
        out = np.empty(xi.size, np.float32)
        for i, (xx, yy) in enumerate(zip(xi, yi)):
            X, Y = int(round(xx)), int(round(yy))
            out[i] = float(np.max(img[max(Y - 2, 0):Y + 3, max(X - 2, 0):X + 3]))
        return out
    sat_lvl = [0.9 * float(np.nanmax(a)) for a in (nb, *bbs)]
    sat = _peaks(nb) >= sat_lvl[0]
    for c, b in enumerate(bbs):
        sat |= _peaks(b) >= sat_lvl[c + 1]
    iso_i = _isolated(xi, yi, fl0[inside], r_ap)
    # photometric noise of each aperture, from the background sigma
    n_pix = math.pi * r_ap ** 2
    sig_nb = nb_sig * math.sqrt(n_pix * 1.6)
    sig_bb = np.array([s for _, s in bb_bg]) * math.sqrt(n_pix * 1.6)
    snr_ok = (f_nb > 20 * sig_nb) & np.all(f_bb > 20 * sig_bb[None, :], axis=1)
    usable = (~sat) & iso_i & snr_ok & (fl_nb == 0) & np.all(np.column_stack(fl_bb) == 0, axis=1)
    info["n_measured"] = int(xi.size)
    info["n_saturated"] = int(sat.sum())
    info["n_usable"] = int(usable.sum())
    if usable.sum() < 8:
        raise RuntimeError(f"only {int(usable.sum())} usable stars after photometry")

    # Continuum model: one band, or a non-negative blend.
    if len(bbs) == 1:
        w = np.array([1.0])
    else:
        w, _s, _m = nnls_blend(f_nb[usable], f_bb[usable])
        if not np.all(np.isfinite(w)) or w.sum() <= 0:
            w = np.array([1.0] + [0.0] * (len(bbs) - 1))
    f_model = f_bb @ w
    ratio = np.where(f_model > 0, f_nb / np.where(f_model > 0, f_model, 1.0), np.nan)
    lr = np.log(np.where(ratio > 0, ratio, np.nan))
    m = usable & np.isfinite(lr)
    for _ in range(8):
        med = float(np.median(lr[m]))
        s = _mad_sigma(lr[m])
        new = usable & np.isfinite(lr) & (np.abs(lr - med) < 2.5 * max(s, 1e-4))
        if new.sum() == m.sum():
            m = new
            break
        m = new
    k_meas = float(np.exp(np.median(lr[m])))
    info["k_measured"] = k_meas
    info["scatter_measured"] = _mad_sigma(lr[m])
    info["n_fit"] = int(m.sum())
    # The blend's weights are normalised so that k carries the scale.
    scale = float(np.sum(w))
    w = w / scale
    k = k_meas * scale
    f_model = f_bb @ w
    ratio = ratio * scale
    if len(bbs) > 1:
        med_bb = np.median(f_bb[m], axis=0)
        share = w * med_bb / max(float(np.sum(w * med_bb)), 1e-12)
        info["blend_share"] = [float(v) for v in share]
    cont_bg = float(np.sum(w * np.array([b for b, _ in bb_bg])))

    # ── Gaia XP referee and predictions ──────────────────────────────────
    gaia = {"used": False}
    emission = np.zeros(xi.size, bool)
    pred = np.full(xi.size, np.nan)
    eps = 0.0
    k_gal = float("nan")
    wcs = wcs_from_header(header) if use_gaia else None
    if not use_gaia:
        gaia.update(why="off", code="off")
    elif wcs is None:
        gaia.update(why="no plate solution", code="no_wcs")
    elif curves is None:
        gaia.update(why="no curve library", code="no_curves")
    if use_gaia and wcs is not None and curves is not None:
        try:
            sky = wcs.pixel_to_world_values(xi, yi)
            spectra, wl_grid = gaia_spectra_for(sky[0], sky[1], radius_arcsec=2.0)
            if spectra is None:
                gaia.update(why="no Gaia XP library installed", code="no_library")
            elif len(spectra) < 8:
                gaia.update(why=f"only {len(spectra)} XP stars in the field", code="few_xp",
                            n=len(spectra))
            else:
                idx = np.array(sorted(spectra))
                spec = np.array([np.interp(WL_FINE, wl_grid, spectra[i][1]) for i in idx])
                col = _colour(spec)
                sysT = curves.qe * curves.lp
                centre = LINE_CENTRE_NM.get(line, 656.28)
                half = bridge_half_width(centre, float(curves.names.get("nb_fwhm", 7.0)))
                # continuum only: never the flux at the line itself
                syn_nb = _synth(bridge_line(spec, centre, half), curves.nb * sysT)
                syn_bb = np.column_stack([_synth(spec, Tb * sysT) for Tb in curves.bb])
                am = _absorption_model(curves, centre, half,
                                       (line, round(half, 3), float(np.sum(curves.nb)),
                                        curves.names.get("sensor")))
                A = (np.exp(np.polyval(am[0], np.clip(col, am[1], am[2]))) if am is not None
                     else np.ones_like(col))
                gains_bb = np.array([np.nanmedian(f_bb[idx, c] / syn_bb[:, c]) for c in range(len(bbs))])
                g_nb = float(np.nanmedian(f_nb[idx] / (syn_nb * A)))
                pred_model = (syn_bb * gains_bb[None, :]) @ w
                pr = syn_nb * A / np.where(pred_model > 0, pred_model, np.nan)
                y = np.log(ratio[idx] / pr)
                ok = usable[idx] & np.isfinite(y) & np.isfinite(col)
                mm = ok.copy()
                a_fit, b_fit, s_fit = 0.0, 0.0, float("nan")
                for _ in range(8):
                    if mm.sum() < 8:
                        break
                    b_fit, a_fit = np.polyfit(col[mm], y[mm], 1)
                    r = y - (a_fit + b_fit * col)
                    s_fit = _mad_sigma(r[mm])
                    new = ok & (np.abs(r) < 2.5 * max(s_fit, 1e-4))
                    if new.sum() == mm.sum():
                        mm = new
                        break
                    mm = new
                if mm.sum() >= 8:
                    cont_pred = np.exp(a_fit + b_fit * col) * pr          # continuum ratio
                    pred[idx] = cont_pred
                    phot = np.hypot(sig_nb / np.maximum(f_nb[idx], 1e-12),
                                    np.sqrt(np.sum((sig_bb[None, :] * w[None, :]) ** 2, axis=1))
                                    / np.maximum(f_model[idx], 1e-12))
                    tol = 3.0 * np.sqrt(s_fit ** 2 + phot ** 2)
                    excess = np.log(ratio[idx] / cont_pred)
                    # only where the photometry itself can be trusted
                    emission[idx] = (excess > tol) & np.isfinite(excess) & usable[idx]
                    # galaxy continuum from templates, same fit applied
                    # Normal galaxies only (elliptical to Sdm). AVERAGEGALAXY
                    # carries nebular lines, and the AGN/starburst templates
                    # are mostly line.
                    gal_names = [n for n in curves.templates
                                 if n.upper().startswith("GALAXY_") and any(
                                     t in n.upper() for t in ("ELL", "S0", "_SA", "_SB", "_SC", "_SD"))]
                    gk = {}
                    for n in gal_names:
                        f = curves.templates.get(n)
                        if f is None:
                            continue
                        cT = float(_colour(f))
                        sb = np.array([_synth(f, Tb * sysT) for Tb in curves.bb])
                        mT = float(np.sum(w * gains_bb * sb))
                        if mT > 0:
                            gk[n] = float(np.exp(a_fit + b_fit * cT) * _synth(f, curves.nb * sysT) / mT)
                    k_field = float(np.median(cont_pred[mm]))
                    # The continuum range real stars can have through this
                    # filter pair: every stellar template, through the same fit.
                    st = []
                    for n, f in curves.templates.items():
                        if n.upper().startswith("GALAXY") or n.upper() == "AVERAGEGALAXY":
                            continue
                        cT = float(_colour(f))
                        if not (-1.0 < cT < 2.6):
                            continue
                        sb = np.array([_synth(f, Tb * sysT) for Tb in curves.bb])
                        mT = float(np.sum(w * gains_bb * sb))
                        if mT > 0:
                            st.append(float(np.exp(a_fit + b_fit * cT) * _synth(f, curves.nb * sysT) / mT) / k_field)
                    if st:
                        gaia["stellar_range"] = (float(np.min(st)), float(np.max(st)))
                    if gk:
                        k_gal = float(np.median(list(gk.values()))) / k_field * k
                    # Fraction of the line the continuum model itself carries.
                    i0 = int(np.argmin(np.abs(WL_FINE - centre)))
                    t_nb = float(curves.nb[i0] * sysT[i0])
                    t_bb = float(np.sum(w * gains_bb * np.array([Tb[i0] for Tb in curves.bb])) * sysT[i0])
                    if t_nb > 0 and g_nb > 0:
                        eps = float(k * t_bb / (g_nb * t_nb))
                        # 1 NB unit of line -> W m^-2 per pixel -> erg s^-1 cm^-2
                        flux_per_unit = 1.0 / (g_nb * centre * t_nb)
                        gaia["line_flux_per_unit_W_m2"] = flux_per_unit
                    # pixel scale for surface brightness
                    try:
                        from astropy.wcs.utils import proj_plane_pixel_scales
                        ps = float(np.mean(proj_plane_pixel_scales(wcs.celestial)) * 3600.0)
                        gaia["pixel_scale_arcsec"] = ps
                        if "line_flux_per_unit_W_m2" in gaia and ps > 0:
                            sb = gaia["line_flux_per_unit_W_m2"] * 1000.0 / ps ** 2
                            gaia["sb_per_unit_cgs"] = sb
                            ephot = 6.62607015e-27 * 2.99792458e17 / centre     # erg per photon
                            rayleigh = 1e6 / (4 * math.pi) * ephot / 4.25451703e10
                            gaia["rayleigh_per_unit"] = sb / rayleigh
                    except Exception:
                        pass
                    gaia.update({
                        "used": True, "n_xp": int(len(idx)), "n_fit": int(mm.sum()),
                        "residual": float(s_fit), "colour_term": float(b_fit),
                        "k_field": k_field, "k_templates": {n: v / k_field for n, v in gk.items()},
                        "n_emission": int(emission.sum()),
                        "absorption_corrected": am is not None,
                        "curves": dict(curves.names),
                        "plot": {"col": col, "ratio": ratio[idx] / k, "pred": cont_pred / k,
                                 "fit": mm, "emission": emission[idx]},
                    })
                else:
                    gaia.update(why=f"only {int(mm.sum())} XP stars survived the fit", code="few_fit",
                                n=int(mm.sum()))
        except Exception as e:
            gaia = {"used": False, "why": f"Gaia calibration failed: {e}", "code": "error",
                    "detail": str(e)}
    info["gaia"] = gaia
    if gaia.get("used"):
        log(f"[ContSub/{line}] Gaia XP: {gaia['n_fit']}/{gaia['n_xp']} stars, residual "
            f"{100 * gaia['residual']:.1f}%, colour term {100 * gaia['colour_term']:+.1f}%/mag, "
            f"{gaia['n_emission']} with line emission; galaxy continuum k x{k_gal / k:.3f}; "
            f"line in continuum {100 * eps:.1f}%")
    else:
        log(f"[ContSub/{line}] Gaia XP not used: {gaia.get('why', 'off')}")

    # ── per-star cancellation ────────────────────────────────────────────
    star_terms = None
    if per_star:
        # A star cancels at its own measured ratio unless that ratio says
        # line emission: above its XP prediction (when there is one), or
        # above the continuum range the field's stars span.
        if gaia.get("stellar_range"):
            # the reddest real stellar continuum, with room for photometry
            hi = gaia["stellar_range"][1] * 1.05
        else:
            u = usable & np.isfinite(ratio) & (ratio > 0)
            hi = (float(np.exp(np.percentile(np.log(ratio[u]), 99.0))) / k * 1.03
                  if u.sum() > 20 else 1.4)
        hi = float(np.clip(hi, 1.10, 1.6))
        sig_ratio = np.hypot(sig_nb / np.maximum(f_nb, 1e-12),
                             np.sqrt(np.sum((sig_bb[None, :] * w[None, :]) ** 2, axis=1))
                             / np.maximum(f_model, 1e-12))
        cand = (~sat) & np.isfinite(ratio) & (ratio > 0) & (sig_ratio < 0.05) & (f_model > 0)
        k_use = np.where(cand, ratio, k)
        has_pred = np.isfinite(pred)
        # XP referee
        k_use = np.where(cand & has_pred & emission, pred, k_use)
        # no XP: the field's continuum range
        high = cand & ~has_pred & (ratio > hi * k)
        k_use = np.where(high, k, k_use)
        # every measurable star, even at the field ratio: with the galaxy
        # continuum chosen, k_used differs from k and they still need their own
        apply = cand
        star_terms = {"x": xi[apply], "y": yi[apply], "flux": f_model[apply],
                      "rel": (k_use[apply] / k - 1.0).astype(np.float64)}
        info["per_star"] = {"n_cancelled": int((apply & ~(emission | high)).sum()),
                            "n_emission_kept": int((cand & (emission | high)).sum()),
                            "hi": hi}
        log(f"[ContSub/{line}] per-star: {info['per_star']['n_cancelled']} stars cancelled at their own "
            f"ratio, {info['per_star']['n_emission_kept']} kept as line emission (continuum ceiling "
            f"x{hi:.2f})")

    info["ratio_plot"] = {"flux": f_model[m], "ratio": ratio[m] / k}
    log(f"[ContSub/{line}] k = {k:.5f} from {info['n_fit']}/{info['n_usable']} stars "
        f"(scatter {100 * info['scatter_measured']:.1f}%); PSF r50 NB {r50_nb:.2f} px, BB "
        + ", ".join(f"{r:.2f}" for r in r50_bb) + "; blur NB "
        + f"{blur_nb:.2f}, BB " + ", ".join(f"{s:.2f}" for s in blur_bb)
        + "; align " + ", ".join("-" if a is None else f"{ai['shift_px']:.2f}px" for a, ai in zip(affines, align_info)))

    cal = PairCalibration(line=line, k=k, weights=w, nb_bg=nb_bg, cont_bg=cont_bg,
                          blur_nb=blur_nb, blur_bb=blur_bb, affines=affines, eps=eps,
                          k_galaxy=k_gal, info=info, star_terms=star_terms)
    cal.info["psf_profile"] = _psf_profile(bb_p, w, xs, ys, F) if per_star else None
    return cal


def _psf_profile(bb_p, w, xs, ys, F, rmax: int = 120):
    """Median radial profile of bright isolated stars in the continuum model,
    normalised to the photometry aperture, cut where it meets its own noise."""
    model = bb_p[0] * float(w[0])
    for c in range(1, len(bb_p)):
        if w[c] != 0:
            model = model + bb_p[c] * float(w[c])
    H, W = model.shape
    r_ap, ann = 2.5 * F, (4.0 * F, 6.5 * F)
    profs = []
    for x0, y0 in zip(xs[:60], ys[:60]):
        X, Y = int(round(x0)), int(round(y0))
        if X < rmax + 2 or Y < rmax + 2 or X > W - rmax - 3 or Y > H - rmax - 3:
            continue
        cut = model[Y - rmax:Y + rmax + 1, X - rmax:X + rmax + 1].astype(np.float64)
        yy, xx = np.mgrid[-rmax:rmax + 1, -rmax:rmax + 1]
        rr = np.hypot(xx - (x0 - X), yy - (y0 - Y))
        bins = np.clip(np.round(rr).astype(int), 0, rmax)
        p = np.bincount(bins.ravel(), cut.ravel(), minlength=rmax + 1) / \
            np.maximum(np.bincount(bins.ravel(), minlength=rmax + 1), 1)
        f, _ = aperture_flux(model, np.array([x0]), np.array([y0]), r_ap, ann)
        if f[0] > 0:
            profs.append((p - np.median(p[-20:])) / f[0])
    if len(profs) < 5:
        return None
    prof = np.median(np.array(profs), axis=0)
    prof = np.maximum(prof, 0.0)
    noise = 1.4826 * np.median(np.abs(np.diff(prof[-40:]))) + 1e-15
    below = np.where(prof < 3 * noise)[0]
    cut = int(below[0]) if below.size else rmax
    cut = max(cut, int(3 * F))
    r = np.arange(rmax + 1, dtype=np.float64)
    taper = np.clip((cut - r) / max(cut * 0.25, 1.0), 0.0, 1.0)
    return prof * taper


# ── applying a calibration ──────────────────────────────────────────────────

def continuum_model(cal: PairCalibration, bbs: Sequence[np.ndarray], *,
                    with_stars: bool = True, k_used: Optional[float] = None) -> np.ndarray:
    """The continuum frame(s) brought onto the NB frame's grid and PSF,
    blended, with each star's own ratio folded in. Multiply by k_used (and
    Q) and subtract from the matched NB frame.

    k_used is the ratio the diffuse light is subtracted at (cal.k, or the
    galaxy value). Each star still cancels at its own ratio either way."""
    k_used = float(cal.k if k_used is None else k_used)
    H, W = np.asarray(bbs[0]).shape[:2]
    out = np.zeros((H, W), np.float32)
    for c, b in enumerate(bbs):
        if cal.weights[c] == 0:
            continue
        img = np.asarray(b, dtype=np.float32)
        M = cal.affines[c] if c < len(cal.affines) else None
        if M is not None and cv2 is not None:
            img = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_CUBIC,
                                 borderMode=cv2.BORDER_REPLICATE)
        s = cal.blur_bb[c] if c < len(cal.blur_bb) else 0.0
        if s > 0 and cv2 is not None:
            img = cv2.GaussianBlur(img, (0, 0), s)
        out += np.float32(cal.weights[c]) * img
    prof = cal.info.get("psf_profile")
    st = cal.star_terms
    if with_stars and st is not None and prof is not None and len(st["x"]):
        rmax = prof.size - 1
        r = np.arange(prof.size, dtype=np.float64)
        nz = np.where(prof > 0)[0]
        reach = int(nz[-1]) + 1 if nz.size else rmax
        # Render each correction only out to where it falls below a tenth of
        # the continuum noise: faint stars (most of a dense field) need a few
        # pixels, not the brightest star's whole halo.
        sig_c = float(np.sqrt(np.sum((np.asarray(cal.weights[:len(cal.info.get("bb_sigma", []))])
                                      * np.asarray(cal.info.get("bb_sigma", [0.0])[:len(cal.weights)])) ** 2)))
        below = np.maximum.accumulate(prof[::-1])[::-1]       # max of the profile at or beyond r
        # own ratio k_i = k (1 + rel); relative to k_used that is
        rels = (1.0 + np.asarray(st["rel"], dtype=np.float64)) * (cal.k / k_used) - 1.0
        for x0, y0, f, rel in zip(st["x"], st["y"], st["flux"], rels):
            if abs(rel) < 1e-4:
                continue
            R = reach
            if sig_c > 0:
                t = 0.1 * sig_c / max(abs(rel * f), 1e-30)
                hit = np.where(below < t)[0]
                if hit.size:
                    R = int(min(reach, max(hit[0] + 1, 4)))
            X, Y = int(round(x0)), int(round(y0))
            y_lo, y_hi = max(Y - R, 0), min(Y + R + 1, H)
            x_lo, x_hi = max(X - R, 0), min(X + R + 1, W)
            if y_lo >= y_hi or x_lo >= x_hi:
                continue
            yy, xx = np.mgrid[y_lo:y_hi, x_lo:x_hi]
            rr = np.hypot(xx - x0, yy - y0)
            out[y_lo:y_hi, x_lo:x_hi] += (rel * f * np.interp(rr, r, prof, right=0.0)).astype(np.float32)
    return out


def matched_nb(cal: PairCalibration, nb: np.ndarray) -> np.ndarray:
    img = np.asarray(nb, dtype=np.float32)
    if cal.blur_nb > 0 and cv2 is not None:
        img = cv2.GaussianBlur(img, (0, 0), cal.blur_nb)
    return img
