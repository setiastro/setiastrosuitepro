"""Pure array math for the Curves tool (LUT application, colour-space fallbacks,
console description). No Qt.

THE Curves calculation lives here, once: `curve_lut` / `curve_luts` build the
lookup tables from normalized points, `curves_image01` reads an image the way
Curves always has, and `apply_curves` runs every curve in one pass. The dialog's
preview and Apply, Replay, presets, shortcuts, drops, scripts and the command
line all call these, so the results cannot drift apart. Do not add a second copy.
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

try:
    from setiastro.saspro.legacy.numba_utils import (
        apply_lut_gray          as _nb_apply_lut_gray,
        apply_lut_color         as _nb_apply_lut_color,
        apply_lut_mono_inplace  as _nb_apply_lut_mono_inplace,
        apply_lut_color_inplace as _nb_apply_lut_color_inplace,
        rgb_to_xyz_numba, xyz_to_rgb_numba,
        xyz_to_lab_numba, lab_to_xyz_numba,
        rgb_to_hsv_numba, hsv_to_rgb_numba,
    )
    _HAS_NUMBA = True
except Exception:
    _HAS_NUMBA = False
    _nb_apply_lut_gray = _nb_apply_lut_color = _nb_apply_lut_mono_inplace = _nb_apply_lut_color_inplace = None
    rgb_to_xyz_numba = xyz_to_rgb_numba = xyz_to_lab_numba = lab_to_xyz_numba = None
    rgb_to_hsv_numba = hsv_to_rgb_numba = None


def _apply_lut_float01_channel(ch, lut01):
    idx = np.clip((ch * (len(lut01)-1)).astype(np.int32), 0, len(lut01)-1)
    return lut01[idx]

def _apply_lut_rgb(img01, lut01):
    try:
        return _nb_apply_lut_color(img01.astype(np.float32, copy=False), lut01.astype(np.float32, copy=False))
    except Exception:
        idx = np.clip((img01 * (len(lut01)-1)).astype(np.int32), 0, len(lut01)-1)
        return lut01[idx]

def _np_apply_lut_channel(ch, lut01):
    idx = np.clip((ch * (len(lut01)-1)).astype(np.int32), 0, len(lut01)-1)
    return lut01[idx]

def _np_apply_lut_rgb(img01, lut01):
    idx = np.clip((img01 * (len(lut01)-1)).astype(np.int32), 0, len(lut01)-1)
    return lut01[idx]

# color-space fallbacks (vectorized NumPy) — identical to original
_M_rgb2xyz = np.array([[0.4124564, 0.3575761, 0.1804375],
                       [0.2126729, 0.7151522, 0.0721750],
                       [0.0193339, 0.1191920, 0.9503041]], dtype=np.float32)
_M_xyz2rgb = np.array([[ 3.2404542,-1.5371385,-0.4985314],
                       [-0.9692660, 1.8760108, 0.0415560],
                       [ 0.0556434,-0.2040259, 1.0572252]], dtype=np.float32)
_Xn, _Yn, _Zn = 0.95047, 1.00000, 1.08883
_delta  = 6.0/29.0
_delta3 = _delta**3
_kappa  = 24389.0/27.0
_eps    = 216.0/24389.0

def _np_rgb_to_xyz(rgb01):
    # Explicit element-wise formulation instead of `@` / BLAS matmul.
    # BLAS matmul is NOT reliably thread-safe on Windows with the MKL
    # backends numpy ships with — concurrent calls from the main thread
    # (preview / histogram) and the background worker (full-res) can
    # corrupt MKL's thread-local state and crash with an access violation.
    # This form uses only element-wise ops which are safe under any
    # BLAS backend and are essentially the same speed for a 3x3 matrix.
    R = rgb01[..., 0]; G = rgb01[..., 1]; B = rgb01[..., 2]
    M = _M_rgb2xyz
    X = M[0,0]*R + M[0,1]*G + M[0,2]*B
    Y = M[1,0]*R + M[1,1]*G + M[1,2]*B
    Z = M[2,0]*R + M[2,1]*G + M[2,2]*B
    return np.stack([X, Y, Z], axis=-1).astype(np.float32, copy=False)

def _np_xyz_to_rgb(xyz):
    # See _np_rgb_to_xyz for why this avoids `@` / BLAS matmul.
    X = xyz[..., 0]; Y = xyz[..., 1]; Z = xyz[..., 2]
    M = _M_xyz2rgb
    R = M[0,0]*X + M[0,1]*Y + M[0,2]*Z
    G = M[1,0]*X + M[1,1]*Y + M[1,2]*Z
    B = M[2,0]*X + M[2,1]*Y + M[2,2]*Z
    out = np.stack([R, G, B], axis=-1).astype(np.float32, copy=False)
    return np.clip(out, 0.0, 1.0)

def _f_lab_np(t):
    return np.where(t > _delta3, np.cbrt(t), (t / (3*_delta*_delta)) + (4.0/29.0))

def _f_lab_inv_np(ft):
    return np.where(ft > _delta, ft**3, 3*_delta*_delta*(ft - 4.0/29.0))

def _np_xyz_to_lab(xyz):
    fx = _f_lab_np(xyz[...,0]/_Xn)
    fy = _f_lab_np(xyz[...,1]/_Yn)
    fz = _f_lab_np(xyz[...,2]/_Zn)
    return np.stack([116*fy-16, 500*(fx-fy), 200*(fy-fz)], axis=-1).astype(np.float32)

def _np_lab_to_xyz(lab):
    L, a, b = lab[...,0], lab[...,1], lab[...,2]
    fy = (L+16)/116.0
    X = _Xn * _f_lab_inv_np(fy + a/500.0)
    Y = _Yn * _f_lab_inv_np(fy)
    Z = _Zn * _f_lab_inv_np(fy - b/200.0)
    return np.stack([X,Y,Z], axis=-1).astype(np.float32)

def _np_rgb_to_hsv(rgb01):
    r,g,b = rgb01[...,0], rgb01[...,1], rgb01[...,2]
    cmax = np.maximum.reduce([r,g,b])
    cmin = np.minimum.reduce([r,g,b])
    delta = cmax - cmin
    H = np.zeros_like(cmax, dtype=np.float32)
    mask = delta != 0
    mr = mask & (cmax==r); mg = mask & (cmax==g); mb = mask & (cmax==b)
    H[mr] = ((g[mr]-b[mr])/delta[mr]) % 6.0
    H[mg] = (b[mg]-r[mg])/delta[mg] + 2.0
    H[mb] = (r[mb]-g[mb])/delta[mb] + 4.0
    H = (H * 60.0).astype(np.float32)
    S = np.zeros_like(cmax, dtype=np.float32)
    nz = cmax != 0
    S[nz] = (delta[nz]/cmax[nz]).astype(np.float32)
    return np.stack([H, S, cmax.astype(np.float32)], axis=-1)

def _np_hsv_to_rgb(hsv):
    H,S,V = hsv[...,0], hsv[...,1], hsv[...,2]
    C = V*S; hh = (H/60.0) % 6.0; X = C*(1-np.abs(hh%2-1)); m = V-C
    z = np.zeros_like(H, dtype=np.float32)
    def _sel(a,b,c,d,e,f):
        return np.where((0<=hh)&(hh<1),a,np.where((1<=hh)&(hh<2),b,
               np.where((2<=hh)&(hh<3),c,np.where((3<=hh)&(hh<4),d,
               np.where((4<=hh)&(hh<5),e,f)))))
    r = _sel(C,X,z,z,X,C); g = _sel(X,C,C,X,z,z); b = _sel(z,z,X,C,C,X)
    return np.clip(np.stack([r+m,g+m,b+m],axis=-1), 0,1).astype(np.float32)


_CURVE_PLANES = {
    "K": "K, same curve on R, G, B", "R": "R", "G": "G", "B": "B",
    "L*": "L* (Lab), on L*/100", "a*": "a* (Lab), on (a* + 128)/255", "b*": "b* (Lab), on (b* + 128)/255",
    "Chroma": "Chroma, on C/200 with C = √(a*² + b*²); a*, b* scaled by C'/C",
    "Saturation": "Saturation (HSV S)",
}


def describe_curves(modes: dict, is_mono: bool, mask_name: str | None = None) -> None:
    """Process-console lines for one Curves Apply (never called from a preview).
    `modes` maps K/R/G/B/L*/a*/b*/Chroma/Saturation to normalized (x, y) points;
    straight-line (identity) curves are skipped, as the apply skips them."""
    try:
        from setiastro.saspro.process_console import detail

        def _ident(pts):
            return (len(pts) == 2 and tuple(map(float, pts[0])) == (0.0, 0.0)
                    and tuple(map(float, pts[1])) == (1.0, 1.0))

        order = ("K", "R", "G", "B", "L*", "a*", "b*", "Chroma", "Saturation")
        active = [(k, modes[k]) for k in order
                  if k in modes and modes[k] and len(modes[k]) >= 2 and not _ident(modes[k])]
        if is_mono:   # only K and L* apply to a mono image
            active = [(k, p) for k, p in active if k in ("K", "L*")]
        if not active:
            detail("all curves are straight lines: nothing to apply")
            return
        lines = ["x' = LUT(x): monotone cubic (PCHIP) through the points, 65,536 entries, index ⌊x·65535⌋"]
        if not is_mono and len(active) > 1:
            lines.append("order: K, then R/G/B (composed with K), then L*/a*/b*/Chroma in Lab, then Saturation")
        for k, pts in active:
            plane = "K, mono plane" if (is_mono and k == "K") else _CURVE_PLANES.get(k, k)
            pp = "  ".join(f"({float(x):.3f}, {float(y):.3f})" for x, y in pts)
            lines.append(f"{plane}: {len(pts)} points  {pp}")
        if mask_name:
            lines.append(f"mask '{mask_name}': out = m·x' + (1 − m)·x")
        detail(*lines)
    except Exception:
        pass


# ── The one Curves calculation ───────────────────────────────────────────────

CURVE_KEYS = ("K", "R", "G", "B", "L*", "a*", "b*", "Chroma", "Saturation")
LUT_SIZE = 65536
MONO_KEYS = ("K", "L*")      # the curves a mono image takes (apply_curves ignores the rest)


def single_curve_key(key: str, mono: bool) -> str:
    """The channel a single-curve preset (one mode + one curve) acts on. A mono
    image has only K and L*, so a colour-channel curve is taken as K there.
    Headless runs and the dialog opened with that preset both use this."""
    return key if (not mono or key in MONO_KEYS) else "K"


def is_identity_points(pts) -> bool:
    """A straight line from (0,0) to (1,1): the curve that changes nothing."""
    try:
        return (isinstance(pts, (list, tuple)) and len(pts) == 2
                and tuple(map(float, pts[0])) == (0.0, 0.0)
                and tuple(map(float, pts[1])) == (1.0, 1.0))
    except Exception:
        return False


def curve_lut_from_scene(pts_scene, size: int = LUT_SIZE) -> np.ndarray:
    """LUT (float32, 0..1) of the curve through scene points (x 0..360 left to right,
    y 0..360 top to bottom): monotone cubic (PCHIP), extrapolated past the end points
    and clipped, exactly as the editor draws it."""
    if len(pts_scene) < 2:
        return np.linspace(0.0, 1.0, size, dtype=np.float32)
    xs = np.array([p[0] for p in pts_scene], dtype=np.float64)
    ys = np.array([p[1] for p in pts_scene], dtype=np.float64)
    if np.any(np.diff(xs) <= 0):
        xs += np.linspace(0, 1e-3, len(xs), dtype=np.float64)
    ys = 360.0 - ys
    inp = np.linspace(0.0, 360.0, size, dtype=np.float64)
    try:
        from scipy.interpolate import PchipInterpolator
        out = PchipInterpolator(xs, ys, extrapolate=True)(inp)
    except Exception:
        out = np.interp(inp, xs, ys)
    return np.clip(out / 360.0, 0.0, 1.0).astype(np.float32)


def curve_lut(points_norm, size: int = LUT_SIZE) -> np.ndarray:
    """LUT (float32, 0..1) of a curve given as normalized (x, y) points."""
    from setiastro.saspro.curves_preset import _points_norm_to_scene
    return curve_lut_from_scene(_points_norm_to_scene(points_norm), size)


def curve_luts(modes: dict, size: int = LUT_SIZE) -> dict:
    """{channel key: LUT} for every curve that is not a straight line. Straight
    lines are left out: they change nothing, and a LUT would still floor 32-bit
    values onto its 16-bit grid."""
    return {k: curve_lut(pts, size) for k, pts in (modes or {}).items()
            if pts and len(pts) >= 2 and not is_identity_points(pts)}


def curves_image01(img) -> np.ndarray:
    """How Curves reads an image: integers divided by their type's maximum, floats
    divided by their maximum when it is above 1, float32 out (no copy when the
    image is already float32 in range)."""
    arr = np.asarray(img)
    if arr.dtype.kind in "ui":
        return arr.astype(np.float32) / np.float32(np.iinfo(arr.dtype).max)
    if arr.dtype.kind == "f":
        mx = float(arr.max()) if arr.size else 1.0
        if mx > 1.0:
            return (arr / mx).astype(np.float32)
        return arr.astype(np.float32, copy=False)
    return arr.astype(np.float32, copy=False)


_BAND_ROWS = 128


def _run_bands(height: int, fn) -> None:
    """Call fn(slice) on bands of rows covering `height`, on up to 8 threads.
    Each band only makes band-sized temporaries, so peak RAM stays close to the
    result itself instead of several full-frame copies."""
    bands = [slice(y, min(y + _BAND_ROWS, height)) for y in range(0, height, _BAND_ROWS)]
    workers = min(8, os.cpu_count() or 1, len(bands))
    if workers <= 1:
        for s in bands:
            fn(s)
        return
    with ThreadPoolExecutor(workers) as ex:
        for _ in ex.map(fn, bands):     # re-raises a band's exception
            pass


def apply_curves(img01: np.ndarray, luts: dict) -> np.ndarray:
    """Every curve in one pass: K, then R/G/B (each composed with K), then
    L*/a*/b*/Chroma in one Lab round trip, then Saturation. A mono image takes K
    and L* (L* through the Lab lightness of the value); the colour curves do not
    apply to it. Returns a new float32 array in [0, 1] with img01's layout.

    Every step is per pixel, so the image is processed in bands of rows."""
    if img01.ndim == 3 and img01.shape[2] == 1:
        return apply_curves(img01[..., 0], luts)[..., None]
    if not (img01.ndim == 2 or (img01.ndim == 3 and img01.shape[2] == 3)):
        return _apply_curves_block(img01, luts)

    out = np.empty(img01.shape, dtype=np.float32)

    def _band(s):
        out[s] = _apply_curves_block(img01[s], luts)

    _run_bands(img01.shape[0], _band)
    return out


def mask_scale(mask: np.ndarray) -> float:
    """What a mask is divided by to read as 0..1: its maximum when above 1."""
    mx = float(mask.max()) if mask.size else 1.0
    return mx if mx > 1.0 else 1.0


def blend_masked(out: np.ndarray, src: np.ndarray, mask: np.ndarray, scale: float = 1.0) -> np.ndarray:
    """m*out + (1-m)*src as a new float32 array, m being mask/scale clipped to
    [0, 1] and sampled (nearest) to out's size. Works in bands of rows and never
    makes a full-size copy of the mask."""
    th, tw = out.shape[:2]
    mh, mw = mask.shape[:2]
    yi = xi = None
    if (mh, mw) != (th, tw):
        yi = np.linspace(0, mh - 1, th).astype(np.int32)
        xi = np.linspace(0, mw - 1, tw).astype(np.int32)
    if src.ndim == 2 and out.ndim == 3:
        src = src[..., None]
    elif src.ndim == 3 and out.ndim == 2:
        src = src[..., 0]
    res = np.empty(out.shape, dtype=np.float32)

    def _band(s):
        m = mask[s] if yi is None else mask[yi[s][:, None], xi]
        m = m.astype(np.float32, copy=False)
        if scale != 1.0:
            m = m / np.float32(scale)
        m = np.clip(m, 0.0, 1.0)
        if out.ndim == 3 and m.ndim == 2:
            m = m[..., None]
        res[s] = m * out[s] + (1.0 - m) * src[s]

    _run_bands(th, _band)
    return res


def _apply_curves_block(img01: np.ndarray, luts: dict) -> np.ndarray:
    """apply_curves on one band of rows (2-D mono or H,W,3)."""
    out = img01
    if out.ndim == 2:
        lutK = luts.get("K")
        if lutK is not None:
            out = _np_apply_lut_channel(out, lutK)
        lutL = luts.get("L*")
        if lutL is not None:
            # Y is the mono value (already in [0,1]); Yn = 1, so Y/Yn == Y.
            # Convert to L*, curve on L*/100, invert.
            Y = np.clip(out.astype(np.float32, copy=False), 0.0, 1.0)
            fy = _f_lab_np(Y / _Yn)
            Ln = np.clip((116.0 * fy - 16.0) / 100.0, 0.0, 1.0)
            Ln = _np_apply_lut_channel(Ln, lutL)
            fy_new = ((Ln * 100.0) + 16.0) / 116.0
            out = np.clip(_Yn * _f_lab_inv_np(fy_new), 0.0, 1.0)
        return np.clip(out, 0.0, 1.0).astype(np.float32)

    def _compose(a, b):
        if a is None:
            return b
        if b is None:
            return a
        N = len(a)
        return b[np.clip((a * (N - 1)).astype(np.int32), 0, N - 1)]

    lutK = luts.get("K")
    lutR = _compose(lutK, luts.get("R"))
    lutG = _compose(lutK, luts.get("G"))
    lutB = _compose(lutK, luts.get("B"))

    if lutR is None and lutG is None and lutB is None and lutK is not None:
        out = _np_apply_lut_rgb(out, lutK)
    else:
        out = out.copy()
        for ci, lut in ((0, lutR), (1, lutG), (2, lutB)):
            if lut is not None:
                out[..., ci] = _np_apply_lut_channel(out[..., ci], lut)
            elif lutK is not None:
                out[..., ci] = _np_apply_lut_channel(out[..., ci], lutK)

    if any(k in luts for k in ("L*", "a*", "b*", "Chroma")):
        lab = _np_xyz_to_lab(_np_rgb_to_xyz(out))
        if "L*" in luts:
            L = np.clip(lab[..., 0] / 100.0, 0.0, 1.0)
            lab[..., 0] = _np_apply_lut_channel(L, luts["L*"]) * 100.0
        if "a*" in luts:
            an = np.clip((lab[..., 1] + 128.0) / 255.0, 0.0, 1.0)
            lab[..., 1] = _np_apply_lut_channel(an, luts["a*"]) * 255.0 - 128.0
        if "b*" in luts:
            bn = np.clip((lab[..., 2] + 128.0) / 255.0, 0.0, 1.0)
            lab[..., 2] = _np_apply_lut_channel(bn, luts["b*"]) * 255.0 - 128.0
        if "Chroma" in luts:
            a = lab[..., 1]
            b = lab[..., 2]
            C = np.sqrt(a * a + b * b)
            Cn = np.clip(C / 200.0, 0.0, 1.0)
            Cnew = _np_apply_lut_channel(Cn, luts["Chroma"]) * 200.0
            ratio = np.divide(Cnew, C, out=np.ones_like(Cnew), where=(C > 0))
            lab[..., 1] = a * ratio
            lab[..., 2] = b * ratio
        out = _np_xyz_to_rgb(_np_lab_to_xyz(lab))

    if "Saturation" in luts:
        hsv = _np_rgb_to_hsv(out)
        S = np.clip(hsv[..., 1], 0.0, 1.0)
        hsv[..., 1] = _np_apply_lut_channel(S, luts["Saturation"])
        out = _np_hsv_to_rgb(hsv)

    return np.clip(out, 0.0, 1.0).astype(np.float32)


def _apply_mode_any(img01: np.ndarray, mode: str, lut01: np.ndarray) -> np.ndarray:
    if img01.ndim == 2 or (img01.ndim == 3 and img01.shape[2] == 1):
        ch = img01 if img01.ndim == 2 else img01[...,0]
        if _HAS_NUMBA:
            out = ch.copy(); _nb_apply_lut_mono_inplace(out, lut01)
        else:
            out = _np_apply_lut_channel(ch, lut01)
        return out

    m = mode.lower()
    if m == "k (brightness)":
        if _HAS_NUMBA:
            out = img01.copy(); _nb_apply_lut_color_inplace(out, lut01); return out
        return _np_apply_lut_rgb(img01, lut01)

    if m in ("r","g","b"):
        out = img01.copy(); idx = {"r":0,"g":1,"b":2}[m]
        if _HAS_NUMBA: _nb_apply_lut_mono_inplace(out[...,idx], lut01)
        else: out[...,idx] = _np_apply_lut_channel(out[...,idx], lut01)
        return out

    if m in ("l*","a*","b*","chroma"):
        if _HAS_NUMBA:
            xyz = rgb_to_xyz_numba(img01); lab = xyz_to_lab_numba(xyz)
        else:
            xyz = _np_rgb_to_xyz(img01); lab = _np_xyz_to_lab(xyz)
        if m == "l*":
            L = np.clip(lab[...,0]/100.0, 0.0, 1.0)
            if _HAS_NUMBA: _nb_apply_lut_mono_inplace(L, lut01)
            else: L = _np_apply_lut_channel(L, lut01)
            lab[...,0] = L*100.0
        elif m == "a*":
            a = lab[...,1]; an = np.clip((a+128.0)/255.0, 0.0, 1.0)
            if _HAS_NUMBA: _nb_apply_lut_mono_inplace(an, lut01)
            else: an = _np_apply_lut_channel(an, lut01)
            lab[...,1] = an*255.0-128.0
        elif m == "b*":
            b = lab[...,2]; bn = np.clip((b+128.0)/255.0, 0.0, 1.0)
            if _HAS_NUMBA: _nb_apply_lut_mono_inplace(bn, lut01)
            else: bn = _np_apply_lut_channel(bn, lut01)
            lab[...,2] = bn*255.0-128.0
        else:
            a = lab[...,1]; b = lab[...,2]; C = np.sqrt(a*a+b*b)
            Cn = np.clip(C/200.0, 0.0, 1.0)
            if _HAS_NUMBA: _nb_apply_lut_mono_inplace(Cn, lut01)
            else: Cn = _np_apply_lut_channel(Cn, lut01)
            ratio = np.divide(Cn*200.0, C, out=np.zeros_like(Cn), where=(C>0))
            lab[...,1] = a*ratio; lab[...,2] = b*ratio
        if _HAS_NUMBA:
            return np.clip(xyz_to_rgb_numba(lab_to_xyz_numba(lab)), 0.0, 1.0).astype(np.float32)
        return np.clip(_np_xyz_to_rgb(_np_lab_to_xyz(lab)), 0.0, 1.0).astype(np.float32)

    if m == "saturation":
        if _HAS_NUMBA: hsv = rgb_to_hsv_numba(img01)
        else: hsv = _np_rgb_to_hsv(img01)
        S = np.clip(hsv[...,1], 0.0, 1.0)
        if _HAS_NUMBA: _nb_apply_lut_mono_inplace(S, lut01)
        else: S = _np_apply_lut_channel(S, lut01)
        hsv[...,1] = np.clip(S, 0.0, 1.0)
        if _HAS_NUMBA: return np.clip(hsv_to_rgb_numba(hsv), 0.0, 1.0).astype(np.float32)
        return np.clip(_np_hsv_to_rgb(hsv), 0.0, 1.0).astype(np.float32)

    if _HAS_NUMBA:
        out = img01.copy(); _nb_apply_lut_color_inplace(out, lut01); return out
    return _np_apply_lut_rgb(img01, lut01)
