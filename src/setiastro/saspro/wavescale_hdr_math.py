# saspro/wavescale_hdr_math.py
"""Qt-free math of WaveScale HDR (moved out of wavescale_hdr.py, unchanged)."""
from __future__ import annotations
import numpy as np

from setiastro.saspro.widgets.wavelet_utils import (
    atrous_decompose as _atrous_decompose,
    atrous_reconstruct as _atrous_reconstruct,
    rgb_to_lab as _rgb_to_lab,
    lab_to_rgb as _lab_to_rgb,
    run_row_bands as _run_row_bands,
    B3_KERNEL as _B3,
    _XYZ_TO_RGB_MATRIX,
    _D65_WHITE,
)

def _mask_from_L(L: np.ndarray, gamma: float) -> np.ndarray:
    m = np.clip(L / 100.0, 0.0, 1.0).astype(np.float32)
    if gamma != 1.0:
        m = np.power(m, gamma, dtype=np.float32)
    return m

def _apply_dim_curve(rgb: np.ndarray, gamma: float) -> np.ndarray:
    return np.power(np.clip(rgb, 0.0, 1.0), gamma, dtype=np.float32)


# ── Headroom limiter ────────────────────────────────────────────────────────
# The detail boost can push a bright patch's L past what its colour can show
# (L > 100, or a linear RGB channel > 1 at the pixel's own a, b). lab_to_rgb
# then clips it flat: a blown, often hue-shifted blob among surroundings the
# tool dimmed and opened up. Where that would happen, a smooth gain map g scales
# the ADDED detail back toward the original L, L' = L0 + g * (L - L0), just far
# enough that nothing leaves the gamut, so the structure inside a limited patch
# is scaled together instead of squashed onto the ceiling. (A per-pixel gain, or
# any per-pixel soft clip, lands every overshooting pixel on or near the ceiling:
# the same flat blob, one notch darker. The base is L0, not the median-aligned
# L: that alignment alone lifts near-white star rims to white.)
# g lives on a 4 px grid: block minimum of each pixel's requirement, a 2-cell
# min-filter, a 1-cell blur, a bilinear upsample (1 cell). Blur + upsample reach
# no further than the min-filter, so g never exceeds any pixel's requirement.
# Pixels with no overshoot nearby keep g = 1 and are bit-identical.
_HEADROOM_BLOCK = 4       # px per gain-map cell
_HEADROOM_ERODE = 2       # cells: min-filter radius (the limiter reaches ~8-12 px)
_HEADROOM_SAT_EPS = 0.05  # L units: originals this close to their ceiling are
                          # already saturated (star cores) and don't steer g
_CEILING_ITERS = 12
_CEILING_CHUNK = 1 << 20


def _gamut_ceiling_L(a: np.ndarray, b: np.ndarray, lo: np.ndarray, hi: np.ndarray,
                     iters: int = _CEILING_ITERS) -> np.ndarray:
    """Largest L in [lo, hi] at which (L, a, b) is still displayable: every
    linear RGB channel <= 1 (both lab_to_rgb paths agree on that test; sRGB
    encoding maps 1 to 1). lo should be displayable (the original L). Returns
    hi where hi itself fits. float64 1-D. Bisection: (hi - lo) / 2**iters."""
    M = _XYZ_TO_RGB_MATRIX.astype(np.float64)
    wx, wy, wz = (float(v) for v in _D65_WHITE)
    d = 6.0 / 29.0

    def finv(t):
        return np.where(t > d, t * t * t, 3.0 * d * d * (t - 4.0 / 29.0))

    def fits(L, ac, bc):
        fy = (L + 16.0) / 116.0
        X = wx * finv(fy + ac / 500.0)
        Y = wy * finv(fy)
        Z = wz * finv(fy - bc / 200.0)
        ok = M[0, 0] * X + M[0, 1] * Y + M[0, 2] * Z <= 1.0
        ok &= M[1, 0] * X + M[1, 1] * Y + M[1, 2] * Z <= 1.0
        ok &= M[2, 0] * X + M[2, 1] * Y + M[2, 2] * Z <= 1.0
        return ok

    out = np.empty(a.shape, dtype=np.float64)

    def _band(sl):
        # numpy releases the GIL: bands of candidates run in parallel
        for s in range(sl.start, sl.stop, _CEILING_CHUNK):
            e = min(sl.stop, s + _CEILING_CHUNK)
            ac, bc = a[s:e], b[s:e]
            lo_c, hi_c = lo[s:e].copy(), hi[s:e].copy()
            top_ok = fits(hi_c, ac, bc)
            for _ in range(iters):
                mid = 0.5 * (lo_c + hi_c)
                ok = fits(mid, ac, bc)
                lo_c = np.where(ok, mid, lo_c)
                hi_c = np.where(ok, hi_c, mid)
            out[s:e] = np.where(top_ok, hi[s:e], lo_c)
    _run_row_bands(_band, a.size)
    return out


def _headroom_gain(H: int, W: int, ys: np.ndarray, xs: np.ndarray, gi: np.ndarray) -> np.ndarray:
    """Gain map from sparse requirements gi at (ys, xs), everything else 1.
    Returned padded to whole cells (Hc*4 x Wc*4, float32); index it with the
    image's own (y, x)."""
    import cv2
    s = _HEADROOM_BLOCK
    Hc, Wc = -(-H // s), -(-W // s)
    gc = np.ones((Hc, Wc), dtype=np.float32)
    np.minimum.at(gc, (ys // s, xs // s), gi.astype(np.float32))
    k = 2 * _HEADROOM_ERODE + 1
    gc = cv2.erode(gc, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))  # border: neutral
    gc = cv2.blur(gc, (3, 3), borderType=cv2.BORDER_REPLICATE)
    # exact x4: pixel 4B+j samples cells B-1..B+1 only
    return cv2.resize(gc, (Wc * s, Hc * s), interpolation=cv2.INTER_LINEAR)


def _limit_headroom(rgb: np.ndarray, lab: np.ndarray, L0: np.ndarray, Lb: np.ndarray) -> int:
    """In place on rgb (= lab_to_rgb(lab) with L = clip(Lb, 0, 100)): re-convert
    only the pixels the limiter changes. L0 is the original L, Lb the boosted,
    unclipped L (used as scratch). Returns how many pixels were re-converted."""
    H, W = L0.shape
    cand = np.empty((H, W), dtype=bool)

    def _cand_rows(sl):
        r, c = rgb[sl], cand[sl]
        np.greater(Lb[sl], 100.0, out=c)
        c |= r[..., 0] >= 1.0
        c |= r[..., 1] >= 1.0
        c |= r[..., 2] >= 1.0
    _run_row_bands(_cand_rows, H)
    idx = np.flatnonzero(cand)
    if idx.size == 0:
        return 0

    labf = lab.reshape(-1, 3)
    L0f, Lbf = L0.ravel(), Lb.ravel()
    L0i = L0f[idx].astype(np.float64)
    Lbi = Lbf[idx].astype(np.float64)
    ab = np.take(labf, idx, axis=0)
    # the original was displayable at this a, b: never cap below it
    cap = np.maximum(_gamut_ceiling_L(ab[:, 1].astype(np.float64), ab[:, 2].astype(np.float64),
                                      L0i, np.clip(Lbi, L0i, 100.0)), L0i)
    del ab
    need = (Lbi > cap) & (L0i < cap - _HEADROOM_SAT_EPS)
    # already-saturated originals (star cores) are simply held at their ceiling;
    # everything that needs limiting stays under it through g <= its requirement
    sat = (Lbi > cap) & ~need
    if sat.any():
        Lbf[idx[sat]] = cap[sat].astype(np.float32)   # Lb is scratch from here on

    gp = None
    sel = idx
    if need.any():
        iy, ix = np.divmod(idx[need], W)
        gi = (cap[need] - L0i[need]) / (Lbi[need] - L0i[need])
        gp = _headroom_gain(H, W, iy, ix, np.clip(gi, 0.0, 1.0))
        upd = gp[:H, :W] < 1.0
        upd.ravel()[idx] = True
        sel = np.flatnonzero(upd)
        del upd

    n = sel.size
    Ls = Lbf[sel]                        # a copy (fancy index)
    if gp is not None:
        sy, sx = np.divmod(sel, W)
        L0s = L0f[sel]
        Ls -= L0s
        Ls *= gp.ravel()[sy * gp.shape[1] + sx]
        Ls += L0s
        del L0s, gp
    np.clip(Ls, 0.0, 100.0, out=Ls)

    # convert as a (rows, 1024, 3) block so the numba kernels run rows in parallel
    cols = 1024
    rows = -(-n // cols)
    blk = np.zeros((rows * cols, 3), dtype=np.float32)
    np.take(labf, sel, axis=0, out=blk[:n])
    blk[:n, 0] = Ls
    conv = _lab_to_rgb(blk.reshape(rows, cols, 3)).reshape(-1, 3)[:n]
    if rgb.flags.c_contiguous:
        rgb.reshape(-1, 3)[sel] = conv
    else:
        ys, xs = np.divmod(sel, W)
        rgb[ys, xs] = conv
    return int(n)


def compute_wavescale_hdr(rgb_image: np.ndarray,
                          n_scales: int = 5,
                          compression_factor: float = 1.5,
                          mask_gamma: float = 1.0,
                          base_kernel: np.ndarray = _B3,
                          decay_rate: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns (transformed_rgb, luminance_mask). transformed_rgb is already
    reconstructed from modified L and gamma-dimmed.
    """
    lab = _rgb_to_lab(rgb_image)
    L0 = lab[..., 0].astype(np.float32, copy=True)
    scales = _atrous_decompose(L0, n_scales, base_kernel)

    mask = _mask_from_L(L0, mask_gamma)
    planes, residual = scales[:-1], scales[-1]

    for i, wp in enumerate(planes):
        decay = decay_rate ** i
        scale = (1.0 + (compression_factor - 1.0) * mask * decay) * 2.0
        planes[i] = wp * scale

    Lr = _atrous_reconstruct(planes + [residual])

    # midtones alignment
    med0 = float(np.median(L0))
    med1 = float(np.median(Lr)) or 1.0
    Lr = np.clip(Lr * (med0 / med1), 0.0, 100.0)

    lab[..., 0] = Lr
    rgb = _lab_to_rgb(lab)

    # gentle dimming curve to tame highlights
    rgb = _apply_dim_curve(rgb, gamma=1.0 + n_scales * 0.2)
    return rgb, mask

def compute_wavescale_hdr(rgb_image: np.ndarray,
                          n_scales: int = 5,
                          compression_factor: float = 1.5,
                          mask_gamma: float = 1.0,
                          base_kernel: np.ndarray = _B3,
                          decay_rate: float = 0.5,
                          dim_gamma: float | None = None,
                          *, lab_cache: np.ndarray | None = None,
                          stats: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns (transformed_rgb, luminance_mask).
    If dim_gamma is None, uses auto gamma = 1.0 + 0.2 * n_scales
    (SASPRO_WSHDR_DIMMING_V1: the window's Dimming control passes a value
    when its Auto box is unticked; 1.0 = no dimming).
    lab_cache: _rgb_to_lab(rgb_image) computed earlier (copied, not modified).
    Overshoot past white is limited (_limit_headroom), never clipped; pixels
    with no overshoot nearby are unchanged by that step.
    stats: a dict to receive the values the run computed anyway (medians,
    limiter count, dim gamma) for the process console; never changes the result.
    """
    lab = _rgb_to_lab(rgb_image) if lab_cache is None else lab_cache.copy()
    L0 = lab[..., 0].astype(np.float32, copy=True)
    scales = _atrous_decompose(L0, n_scales, base_kernel)
    H = L0.shape[0]

    # The elementwise steps below run on row bands in parallel (numpy releases
    # the GIL); every pixel sees exactly the same float32 operations as one
    # whole-image call.
    mask = np.empty(L0.shape, dtype=np.float32)

    def _mask_rows(sl):
        mask[sl] = _mask_from_L(L0[sl], mask_gamma)
    _run_row_bands(_mask_rows, H)

    planes, residual = scales[:-1], scales[-1]
    Lr = np.empty(residual.shape, dtype=np.float32)

    def _scale_and_rebuild_rows(sl):
        # planes[i] *= (1 + (c-1)·mask·decay^i)·2, then residual + Σ planes
        m = mask[sl]
        out = residual[sl].astype(np.float32, copy=True)
        for i, wp in enumerate(planes):
            decay = decay_rate ** i
            scale = (1.0 + (compression_factor - 1.0) * m * decay) * 2.0
            out += wp[sl] * scale
        Lr[sl] = out
    _run_row_bands(_scale_and_rebuild_rows, H)

    # midtones alignment
    med0 = float(np.median(L0))
    med1 = float(np.median(Lr)) or 1.0
    ratio = med0 / med1

    def _store_L_rows(sl):
        Lr[sl] *= ratio                  # Lr is the boosted L, unclipped, from here on
        lab[sl, :, 0] = np.clip(Lr[sl], 0.0, 100.0)
    _run_row_bands(_store_L_rows, H)
    scales.clear()                       # free the wavelet planes before the RGB passes
    planes.clear()
    residual = None
    rgb = _lab_to_rgb(lab)

    # nothing may clip: where the boost would push a patch past white (or past
    # what its colour can show), scale the added detail back (_limit_headroom)
    n_limited = _limit_headroom(rgb, lab, L0, Lr)

    # dimming curve
    g = (1.0 + n_scales * 0.2) if dim_gamma is None else float(dim_gamma)
    if stats is not None:
        try:
            stats.update(med0=med0, med1=med1, ratio=ratio, n_limited=int(n_limited),
                         n_px=int(L0.size), dim_gamma=float(g), decay=float(decay_rate),
                         dim_auto=bool(dim_gamma is None))
        except Exception:
            pass
    out_rgb = np.empty(rgb.shape, dtype=np.float32)

    def _dim_rows(sl):
        out_rgb[sl] = _apply_dim_curve(rgb[sl], gamma=g)
    _run_row_bands(_dim_rows, H)
    return out_rgb, mask


def clamp_amount(value, default: float = 1.0) -> float:
    """The Amount preset key as the slider holds it: [0, 1] in 0.01 steps.
    Missing or unreadable -> default (1.0 = full effect, the pre-Amount result)."""
    try:
        a = float(value)
    except (TypeError, ValueError):
        a = float(default)
    if not np.isfinite(a):
        a = float(default)
    return int(round(min(1.0, max(0.0, a)) * 100.0)) / 100.0


# SASPRO_WSHDR_DIMMING_V1: the Dimming value of a preset. 0 (or no key: every
# preset made before the control existed) = Auto; else the exponent on the
# window's slider grid, 1.00-4.00 in steps of 0.01.
DIM_MIN, DIM_MAX = 1.0, 4.0


def clamp_dim_gamma(value) -> float:
    """-> 0.0 for Auto, else the exponent clamped to DIM_MIN..DIM_MAX."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not (v > 0.0):                    # 0, negative, NaN
        return 0.0
    return int(max(DIM_MIN * 100, min(DIM_MAX * 100, round(v * 100)))) / 100.0


def auto_dim_gamma(n_scales: int) -> float:
    return 1.0 + 0.2 * int(n_scales)


def blend_amount(original: np.ndarray, result: np.ndarray, amount: float) -> np.ndarray:
    """The Amount slider: (1 - a)*original + a*result. a = 1 returns `result`
    itself, so a full-strength run is bit-identical to the tool before Amount
    existed. Row bands in parallel; float32."""
    a = float(amount)
    if a >= 1.0:
        return result
    out = np.empty(result.shape, dtype=np.float32)
    inv = np.float32(1.0 - a)
    af = np.float32(a)

    def _rows(sl):
        np.add(original[sl] * inv, result[sl] * af, out=out[sl])
    _run_row_bands(_rows, out.shape[0])
    return out
