#saspro/layers.py
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional, List
import numpy as np

try:
    import cv2  # optional; used for fast, low-memory resize/warp
except Exception:  # pragma: no cover
    cv2 = None

from setiastro.saspro.widgets.image_utils import run_row_blocks

BLEND_MODES = [
    "Normal",
    "Multiply",
    "Screen",
    "Star Screen",
    "Overlay",
    "Soft Light",
    "Hard Light",
    "Color Dodge",
    "Color Burn",
    "Pin Light",
    "Linear Burn", "Linear Light", "Vivid Light",
    "Add",    "Relativistic Addition",
    "Subtract", "Divide",    
    "Lighten", "Darken", "Lighter Color", "Darker Color",
    "Difference", "Difference (Squared)", "Exclusion", "Negation",
    "Grain Extract", "Grain Merge",
    "Average", "Geometric Mean",

    "Sigmoid",
    "Luminosity", "Color",
]


@dataclass
class LayerTransform:
    tx: float = 0.0
    ty: float = 0.0
    rot_deg: float = 0.0
    sx: float = 1.0
    sy: float = 1.0
    pivot_x: float | None = None
    pivot_y: float | None = None

@dataclass
class ImageLayer:
    name: str
    src_doc: Optional[object] = None
    pixels: Optional[np.ndarray] = None

    visible: bool = True
    opacity: float = 1.0
    mode: str = "Normal"
    mask_doc: Optional[object] = None
    mask_invert: bool = False
    mask_feather: float = 0.0
    mask_use_luma: bool = False
    transform: LayerTransform = field(default_factory=LayerTransform)
    selected: bool = False
    sigmoid_center: float = 0.5
    sigmoid_strength: float = 10.0
    star_brightness: float = 0.5    # Star Screen (star_screen): 0.5 = plain Screen

    # NEW: per-layer levels
    black_point: float = 0.0
    white_point: float = 1.0
    midtones: float = 0.5
    levels_enabled: bool = False
    

def _float01(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr)
    if a.dtype.kind in "ui":
        info = np.iinfo(a.dtype)
        if info.max == 0:
            return a.astype(np.float32)
        return (a.astype(np.float32) / float(info.max))
    return np.clip(a.astype(np.float32), 0.0, 1.0)

def _ensure_3c(a: np.ndarray) -> np.ndarray:
    if a.ndim == 2:
        return np.stack([a, a, a], axis=-1)
    if a.ndim == 3 and a.shape[2] == 1:
        return np.repeat(a, 3, axis=2)
    return a

def _mtf_vect(x: np.ndarray, m: float) -> np.ndarray:
    """
    Vectorized PixInsight midtones transfer function.

    Special cases:
        M(0) = 0
        M(m) = 0.5
        M(1) = 1
    """
    x = np.clip(x, 0.0, 1.0).astype(np.float32)
    m = float(np.clip(m, 1e-6, 1.0 - 1e-6))

    # One pass over the whole array: for x in [0, 1] and m in (0, 1) the
    # denominator is never zero and M(0) comes out 0. (Selecting the middle
    # values with boolean masks cost several times as much.)
    out = ((m - 1.0) * x) / (((2.0 * m - 1.0) * x) - m)
    out[x >= 1.0] = 1.0        # exactly 1, which the formula can miss by an ulp

    return np.clip(out, 0.0, 1.0).astype(np.float32, copy=False)


# ---- Star Screen ---------------------------------------------------------
# Screen, with the stars put through a midtones transfer first. The one copy:
# Layers, Image Combine and Add Stars all call it. Star brightness b is the
# midtones slider mirrored (midtones m = 1 - b): 0.5 changes nothing (plain
# Screen), higher brightens the stars as moving midtones left does, lower dims
# them. Black stays black and 1.0 stays 1.0, so the background is not lifted
# and a clipped core stays white, unlike lowering the opacity.
STAR_BRIGHTNESS_DEFAULT = 0.5


def star_screen_stars(stars: np.ndarray, brightness: float = STAR_BRIGHTNESS_DEFAULT) -> np.ndarray:
    """The stars as Star Screen puts them back: [0, 1] float32 through the
    midtones transfer at m = 1 - brightness (brightness held to 0.001..0.999)."""
    s = np.clip(np.asarray(stars, dtype=np.float32), 0.0, 1.0)   # a new array: safe to work in
    b = float(np.clip(float(brightness), 0.001, 0.999))
    if abs(b - 0.5) < 1e-9:
        return s
    # _mtf_vect's formula, worked in place (it costs 3x Screen on a big frame
    # otherwise). For s in [0, 1] the denominator is negative, never zero.
    m = 1.0 - b
    ones = s >= 1.0
    den = s * np.float32(2.0 * m - 1.0)
    den -= np.float32(m)
    s *= np.float32(m - 1.0)
    s /= den
    s[ones] = 1.0              # exactly 1, which the formula can miss by an ulp
    np.clip(s, 0.0, 1.0, out=s)
    return s


def star_screen(base: np.ndarray, stars: np.ndarray,
                brightness: float = STAR_BRIGHTNESS_DEFAULT) -> np.ndarray:
    """Star Screen of `stars` onto `base` (both [0, 1], same or broadcastable shape)."""
    s = star_screen_stars(stars, brightness)
    a = np.asarray(base, dtype=np.float32)
    if a.shape != s.shape:
        return 1.0 - (1.0 - a) * (1.0 - s)
    # 1 - (1 - a)(1 - s) = 1 - (a - 1)(s - 1), with one new array
    out = a - np.float32(1.0)
    s -= np.float32(1.0)
    out *= s
    np.subtract(np.float32(1.0), out, out=out)
    return out

def _apply_levels(img: np.ndarray, black_point: float, white_point: float, midtones: float) -> np.ndarray:
    """
    Histogram transform identical to PI behavior.

    1 normalize by black/white
    2 apply MTF(mid)

    midtones:
        0.5 = neutral
        <0.5 = brighten
        >0.5 = darken
    """

    a = np.clip(np.asarray(img, dtype=np.float32), 0.0, 1.0)

    bp = float(np.clip(black_point, 0.0, 1.0))
    wp = float(np.clip(white_point, 0.0, 1.0))
    m  = float(np.clip(midtones, 1e-6, 1.0 - 1e-6))

    if wp <= bp + 1e-8:
        wp = bp + 1e-8

    # normalize
    t = (a - bp) / (wp - bp)
    t = np.clip(t, 0.0, 1.0)

    # apply midtones transfer function (elementwise: all channels at once)
    out = _mtf_vect(t, m)

    return np.clip(out, 0.0, 1.0)

def _is_identity_transform(t: "LayerTransform | None") -> bool:
    """True if the transform is (effectively) a no-op, so we can skip warping."""
    if t is None:
        return True
    try:
        return (abs(float(t.tx)) < 1e-6 and abs(float(t.ty)) < 1e-6 and
                abs(float(t.rot_deg)) < 1e-6 and
                abs(float(t.sx) - 1.0) < 1e-6 and abs(float(t.sy) - 1.0) < 1e-6)
    except Exception:
        return False


def _scaled_transform(t: "LayerTransform", scale: float) -> "LayerTransform":
    """Return a copy of t with translation/pivot scaled for a downsized canvas."""
    if scale == 1.0:
        return t
    return LayerTransform(
        tx=float(t.tx) * scale,
        ty=float(t.ty) * scale,
        rot_deg=float(t.rot_deg),
        sx=float(t.sx),
        sy=float(t.sy),
        pivot_x=(None if t.pivot_x is None else float(t.pivot_x) * scale),
        pivot_y=(None if t.pivot_y is None else float(t.pivot_y) * scale),
    )


def _resize_like(src: np.ndarray, tgt_shape_hw: tuple[int, int]) -> np.ndarray:
    """Nearest resize. src: (H,W[,C]), target: (H,W). Uses OpenCV when available."""
    Ht, Wt = int(tgt_shape_hw[0]), int(tgt_shape_hw[1])
    Hs, Ws = src.shape[0], src.shape[1]
    if (Hs, Ws) == (Ht, Wt):
        return src
    if cv2 is not None:
        try:
            out = cv2.resize(np.ascontiguousarray(src), (Wt, Ht),
                             interpolation=cv2.INTER_NEAREST)
            # cv2 drops a trailing singleton channel; restore if needed
            if src.ndim == 3 and out.ndim == 2:
                out = out[:, :, None]
            return out
        except Exception:
            pass
    yi = (np.linspace(0, Hs - 1, Ht)).astype(np.int32)
    xi = (np.linspace(0, Ws - 1, Wt)).astype(np.int32)
    return src[yi][:, xi, ...] if src.ndim == 3 else src[yi][:, xi]

def _affine_matrix_from_transform(t: LayerTransform, H: int, W: int) -> np.ndarray:
    """
    Returns 3x3 matrix mapping source -> destination in pixel coords.
    We will invert it when sampling (dest -> src).
    """
    tx, ty = float(t.tx), float(t.ty)
    sx, sy = float(t.sx), float(t.sy)
    th = np.deg2rad(float(t.rot_deg))

    # Default pivot: image center in pixel coords
    px = (W - 1) * 0.5 if t.pivot_x is None else float(t.pivot_x)
    py = (H - 1) * 0.5 if t.pivot_y is None else float(t.pivot_y)

    c = float(np.cos(th))
    s = float(np.sin(th))

    # Build: T(tx,ty) * T(pivot) * R * S * T(-pivot)
    T1 = np.array([[1, 0, -px],
                   [0, 1, -py],
                   [0, 0,  1]], dtype=np.float32)

    S  = np.array([[sx, 0,  0],
                   [0, sy,  0],
                   [0,  0,  1]], dtype=np.float32)

    R  = np.array([[ c, -s, 0],
                   [ s,  c, 0],
                   [ 0,  0, 1]], dtype=np.float32)

    T2 = np.array([[1, 0, px],
                   [0, 1, py],
                   [0, 0,  1]], dtype=np.float32)

    Tt = np.array([[1, 0, tx],
                   [0, 1, ty],
                   [0, 0,  1]], dtype=np.float32)

    M = (Tt @ T2 @ R @ S @ T1).astype(np.float32, copy=False)
    return M


def _warp_affine_nearest(src: np.ndarray, out_hw: tuple[int, int], M_src_to_dst: np.ndarray,
                         *, fill: float = 0.0, linear: bool = False) -> np.ndarray:
    """
    Nearest-neighbor warp without deps; linear=True interpolates bilinearly
    (OpenCV path only), which a sub-pixel shift or a rotation needs.
    src: (Hs,Ws) or (Hs,Ws,C)
    out: (Ht,Wt) or (Ht,Wt,C)
    M_src_to_dst: 3x3 matrix mapping src -> dst.
    We sample by inverting: src = inv(M) * dst.
    """
    Ht, Wt = int(out_hw[0]), int(out_hw[1])
    Hs, Ws = int(src.shape[0]), int(src.shape[1])

    if src.ndim == 2:
        C = None
    else:
        C = int(src.shape[2])

    # Fast path: OpenCV warpAffine (C-optimized, low memory). M is src->dst;
    # OpenCV inverts it internally when WARP_INVERSE_MAP is not set.
    if cv2 is not None:
        try:
            M23 = np.asarray(M_src_to_dst, dtype=np.float32)[:2, :]
            out = cv2.warpAffine(
                np.ascontiguousarray(src), M23, (Wt, Ht),
                flags=cv2.INTER_LINEAR if linear else cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(float(fill),) * 4,
            )
            if C is not None and out.ndim == 2:
                out = out[:, :, None]
            return out.astype(src.dtype, copy=False)
        except Exception:
            pass

    # Compute inverse mapping
    try:
        Minv = np.linalg.inv(M_src_to_dst).astype(np.float32, copy=False)
    except np.linalg.LinAlgError:
        # Singular matrix (e.g. sx=0). Return fill.
        if C is None:
            return np.full((Ht, Wt), fill, dtype=src.dtype)
        return np.full((Ht, Wt, C), fill, dtype=src.dtype)

    # Build destination grid
    yy, xx = np.mgrid[0:Ht, 0:Wt]
    ones = np.ones_like(xx, dtype=np.float32)

    # (3, Ht*Wt)
    dst = np.stack([xx.astype(np.float32), yy.astype(np.float32), ones], axis=0).reshape(3, -1)
    src_xyw = (Minv @ dst)

    xs = np.rint(src_xyw[0]).astype(np.int32)
    ys = np.rint(src_xyw[1]).astype(np.int32)

    valid = (xs >= 0) & (xs < Ws) & (ys >= 0) & (ys < Hs)

    if C is None:
        out = np.full((Ht * Wt,), fill, dtype=src.dtype)
        out[valid] = src[ys[valid], xs[valid]]
        return out.reshape(Ht, Wt)

    out = np.full((Ht * Wt, C), fill, dtype=src.dtype)
    out[valid] = src[ys[valid], xs[valid], :]
    return out.reshape(Ht, Wt, C)


def _apply_transform_to_layer_image(img01_3c: np.ndarray, t: LayerTransform, H: int, W: int) -> np.ndarray:
    """
    img01_3c is float32 [0..1], shape (Hs,Ws,3).
    Returns float32 [0..1], shape (H,W,3) transformed into base canvas size.
    """
    M = _affine_matrix_from_transform(t, img01_3c.shape[0], img01_3c.shape[1])

    # IMPORTANT:
    # Your transform parameters (tx,ty,pivot) are in *layer pixel space*.
    # We want to composite in base space (H,W).
    #
    # Since you already resize layers to (H,W) before compositing, easiest is:
    # 1) resize to (H,W)
    # 2) build transform using H,W
    # 3) warp in that same canvas
    #
    # So caller should pass already-resized (H,W,3) and we rebuild M with H,W.
    M = _affine_matrix_from_transform(t, H, W)
    # Bilinear: nearest made rotated stars stair-stepped and ignored any shift
    # under half a pixel. Linear can't overshoot, so the result stays in [0, 1].
    warped = _warp_affine_nearest(img01_3c, (H, W), M, fill=0.0, linear=True).astype(np.float32, copy=False)
    return np.clip(warped, 0.0, 1.0, out=warped)

def _apply_transform_to_mask(mask01: np.ndarray, t: LayerTransform, H: int, W: int) -> np.ndarray:
    m = np.clip(mask01.astype(np.float32, copy=False), 0.0, 1.0)
    if m.ndim != 2:
        m = m[..., 0] if (m.ndim == 3 and m.shape[2] == 1) else m
    m = _resize_like(m, (H, W))
    M = _affine_matrix_from_transform(t, H, W)
    warped = _warp_affine_nearest(m, (H, W), M, fill=0.0, linear=True).astype(np.float32, copy=False)
    return np.clip(warped, 0.0, 1.0, out=warped)


def _luminance01(img: np.ndarray) -> np.ndarray:
    a = _float01(img)
    a = _ensure_3c(a)
    # Rec. 709 luma
    y = 0.2126 * a[..., 0] + 0.7152 * a[..., 1] + 0.0722 * a[..., 2]
    return np.clip(y.astype(np.float32, copy=False), 0.0, 1.0)

def _mask_from_doc(doc, *, use_luma: bool = False,
                   hw: "tuple[int, int] | None" = None) -> Optional[np.ndarray]:
    """hw: the size the mask is wanted at. A brightness mask is then taken
    from the image already resized there (nearest, so the same values), not
    from the full-size image (a fast preview's resize comes first)."""
    if doc is None:
        return None
    if use_luma:
        img = getattr(doc, "image", None)
        if img is None:
            return None
        if hw is not None:
            img = _resize_like(np.asarray(img), hw)
        return _luminance01(img)

    # existing active-mask path
    masks = getattr(doc, "masks", {}) or {}
    mid   = getattr(doc, "active_mask_id", None)
    layer = masks.get(mid) if mid else None
    data  = getattr(layer, "data", None) if layer is not None else None
    if data is None:
        return None
    m = np.asarray(data)
    if m.ndim == 3 and m.shape[2] == 1:
        m = m[..., 0]
    if m.ndim != 2:
        return None
    return np.clip(m.astype(np.float32, copy=False), 0.0, 1.0)

# ---- blend ops (src over base) ---------------------------------------
def _apply_mode(base: np.ndarray, src: np.ndarray, layer: ImageLayer) -> np.ndarray:
    """
    base, src: float32, [0..1], same shape.
    Uses layer.mode and optional extra params (e.g. sigmoid_center/strength).
    """
    mode = getattr(layer, "mode", "Normal") or "Normal"

    if mode == "Multiply":
        return base * src

    if mode == "Screen":
        return 1.0 - (1.0 - base) * (1.0 - src)

    if mode == "Star Screen":
        b = getattr(layer, "star_brightness", None)
        return star_screen(base, src, STAR_BRIGHTNESS_DEFAULT if b is None else float(b))

    if mode == "Overlay":
        return np.where(
            base <= 0.5,
            2.0 * base * src,
            1.0 - 2.0 * (1.0 - base) * (1.0 - src),
        )

    if mode == "Soft Light":
        # SVG / W3C-style soft light
        return (1.0 - 2.0 * src) * (base * base) + 2.0 * src * base

    if mode == "Hard Light":
        # Overlay, but conditioned on src
        return np.where(
            src <= 0.5,
            2.0 * base * src,
            1.0 - 2.0 * (1.0 - base) * (1.0 - src),
        )

    if mode == "Color Dodge":
        eps = 1e-6
        denom = np.maximum(1.0 - src, eps)
        out = base / denom
        return np.clip(out, 0.0, 1.0)

    if mode == "Color Burn":
        eps = 1e-6
        denom = np.maximum(src, eps)
        out = 1.0 - (1.0 - base) / denom
        return np.clip(out, 0.0, 1.0)

    if mode == "Pin Light":
        hi = np.maximum(base, 2.0 * src - 1.0)
        lo = np.minimum(base, 2.0 * src)
        return np.where(src > 0.5, hi, lo)

    if mode == "Add":
        return np.clip(base + src, 0.0, 1.0)

    if mode == "Lighten":
        return np.maximum(base, src)

    if mode == "Darken":
        return np.minimum(base, src)
    if mode == "Difference":
        # Classic difference blend (Photoshop-style): absolute difference
        return np.abs(base - src)
    if mode == "Difference (Squared)":
        d = base - src
        return np.clip(d * d, 0.0, 1.0)
    if mode == "Relativistic Addition":
        # (a + b) / (1 + a*b)  — like relativistic velocity addition
        # With a,b in [0..1], result stays in [0..1]; guard denom anyway.
        eps = 1e-6
        denom = np.maximum(1.0 + base * src, eps)
        out = (base + src) / denom
        return np.clip(out, 0.0, 1.0)

    if mode == "Sigmoid":
        # Per-layer sigmoid blend:
        # dark base → stay closer to base
        # bright base → move towards src
        luma = _luminance01(base)  # (H, W)

        # A Center of 0 is a real setting (the card allows 0 to 1): only a
        # missing value takes the default. `or 0.5` turned 0 into 0.5.
        center = getattr(layer, "sigmoid_center", None)
        center = 0.5 if center is None else float(center)
        strength = float(getattr(layer, "sigmoid_strength", 10.0) or 10.0)

        # weight in [0..1]
        w = 1.0 / (1.0 + np.exp(-strength * (luma - center)))
        w = w[..., None]  # broadcast over channels

        return base * (1.0 - w) + src * w
    if mode == "Luminosity":
        from setiastro.saspro.luminancerecombine import (
            compute_luminance,
            recombine_luminance_linear_scale,
            _LUMA_REC709,
        )
        src_luma = compute_luminance(src, method="rec709")
        return recombine_luminance_linear_scale(
            base,
            src_luma,
            weights=_LUMA_REC709,
            blend=1.0,
            highlight_soft_knee=0.0,
        )
    
    if mode == "Subtract":                      # gradient/pedestal/synthetic-flat removal
        return np.clip(base - src, 0.0, 1.0)

    if mode == "Divide":                         # flat-fielding / illumination correction
        eps = 1e-6
        return np.clip(base / np.maximum(src, eps), 0.0, 1.0)

    if mode == "Linear Burn":
        return np.clip(base + src - 1.0, 0.0, 1.0)

    if mode == "Linear Light":
        return np.clip(base + 2.0 * src - 1.0, 0.0, 1.0)

    if mode == "Vivid Light":
        eps = 1e-6
        burn  = 1.0 - (1.0 - base) / np.maximum(2.0 * src, eps)
        dodge = base / np.maximum(2.0 * (1.0 - src), eps)
        return np.clip(np.where(src <= 0.5, burn, dodge), 0.0, 1.0)

    if mode == "Exclusion":                      # softer Difference
        return base + src - 2.0 * base * src

    if mode == "Negation":                       # "bright difference" — equal pixels → white
        return 1.0 - np.abs(1.0 - base - src)

    if mode == "Grain Extract":                  # great for building/visualizing gradient models
        return np.clip(base - src + 0.5, 0.0, 1.0)

    if mode == "Grain Merge":                    # re-add an extracted grain/gradient layer
        return np.clip(base + src - 0.5, 0.0, 1.0)

    if mode == "Average":
        return 0.5 * (base + src)

    if mode == "Geometric Mean":                 # sits between Multiply and Average
        return np.sqrt(np.clip(base * src, 0.0, 1.0))

    if mode == "Lighter Color":                  # luminance-based whole-pixel max
        lb = _luminance01(base)[..., None]
        ls = _luminance01(src)[..., None]
        return np.where(ls >= lb, src, base)

    if mode == "Darker Color":                   # luminance-based whole-pixel min
        lb = _luminance01(base)[..., None]
        ls = _luminance01(src)[..., None]
        return np.where(ls <= lb, src, base)

    if mode == "Color":                          # chrominance of src onto luminance of base
        # Linear recombine, to mirror your existing "Luminosity". They're inverses:
        # Luminosity keeps base's color + src's luma; Color keeps base's luma + src's color.
        eps = 1e-6
        lb = _luminance01(base)[..., None]
        ls = _luminance01(src)[..., None]
        return np.clip(src * (lb / np.maximum(ls, eps)), 0.0, 1.0)

    # Normal
    return src


def _prep_cached(cache, key, refs: tuple, params, make):
    """make(), or what it made last time for the same arrays (compared with
    `is`, never by id(), which a freed array's successor can reuse) and the
    same params. cache=None: just make()."""
    if cache is None:
        return make()
    hit = cache.get(key)
    if (hit is not None and len(hit[0]) == len(refs)
            and all(a is b for a, b in zip(hit[0], refs)) and hit[1] == params):
        return hit[2]
    val = make()
    if len(cache) > 24:             # a few preview sizes' worth; each entry is an image
        cache.clear()
    cache[key] = (refs, params, val)
    return val


def canvas_size(shape, max_dim: int | None = None) -> tuple[int, int]:
    """(H, W) of what composite_stack makes from a base of this shape."""
    H0, W0 = int(shape[0]), int(shape[1])
    if max_dim and max(H0, W0) > int(max_dim):
        scale = float(max_dim) / float(max(H0, W0))
        return max(1, int(round(H0 * scale))), max(1, int(round(W0 * scale)))
    return H0, W0


def _block_rows(W: int) -> int:
    # ~32K pixels per block: the temporaries stay in cache and are reused by
    # malloc. Bigger blocks (256K) took about twice as long on a 96 MP stack.
    return max(1, (1 << 15) // max(1, int(W)))


def _to_canvas(raw: np.ndarray, levels) -> np.ndarray:
    """Any image (or rows of one) as [0, 1] float32 with 3 channels, levels applied."""
    s = _ensure_3c(_float01(raw))
    return s if levels is None else _apply_levels(s, *levels)


def _to_canvas_full(raw: np.ndarray, levels) -> np.ndarray:
    """_to_canvas on a whole image, without its whole-image temporaries. May
    be `raw` itself when there is nothing to convert: read only."""
    if (levels is None and raw.dtype == np.float32 and raw.ndim == 3 and raw.shape[2] != 1
            and raw.size and float(raw.min()) >= 0.0 and float(raw.max()) <= 1.0):
        return raw
    out = np.empty(raw.shape[:2] + (_canvas_channels(raw),), dtype=np.float32)

    def _rows(r0, r1):
        out[r0:r1] = _to_canvas(raw[r0:r1], levels)

    run_row_blocks(raw.shape[0], _rows, block=_block_rows(raw.shape[1]))
    return out


def _canvas_channels(raw: np.ndarray) -> int:
    return 3 if (raw.ndim == 2 or raw.shape[2] == 1) else int(raw.shape[2])


def _layer_rows(L: ImageLayer, src, H: int, W: int, scale: float, prep_cache):
    """fn(below, r0, r1) -> rows r0:r1 of the canvas with layer L on top of
    `below`. The layer is converted row block by row block; only a transform
    needs the whole layer converted at once."""
    levels = None
    if bool(getattr(L, "levels_enabled", False)):
        levels = (float(getattr(L, "black_point", 0.0)),
                  float(getattr(L, "white_point", 1.0)),
                  float(getattr(L, "midtones", 0.5)))

    t = getattr(L, "transform", None)
    t_eff = None if _is_identity_transform(t) else _scaled_transform(t, scale)

    # Resize the RAW source to the (possibly downscaled) canvas first, so the
    # float/3-channel conversion runs at preview resolution, not full-res.
    if prep_cache is not None:
        s = _prep_cached(prep_cache, ("src", id(L), H, W), (src,), levels,
                         lambda: _to_canvas(_resize_like(np.asarray(src), (H, W)), levels))
        ready = True
    else:
        s = _resize_like(np.asarray(src), (H, W))
        ready = False
        if t_eff is not None:
            s = _to_canvas_full(s, levels)
            ready = True

    # Skipped for identity transforms: the common case, and a full-canvas warp.
    if t_eff is not None:
        try:
            s = _apply_transform_to_layer_image(s, t_eff, H, W)
        except Exception:
            # If transform fails for any reason, fall back to untransformed
            t_eff = None

    try:
        alpha = float(getattr(L, "opacity", 1.0))
    except Exception:
        alpha = 1.0
    if not (0.0 <= alpha <= 1.0):
        alpha = 1.0

    # ----- optional mask (transformed to match the layer) -----
    m = None             # (H, W) mask, ready to use
    m_luma = None        # or the image whose brightness, block by block, is the mask
    mdoc = getattr(L, "mask_doc", None)
    if mdoc is not None:
        use_luma = bool(getattr(L, "mask_use_luma", False))
        if use_luma:
            mref = getattr(mdoc, "image", None)
        else:
            _mid = getattr(mdoc, "active_mask_id", None)
            mref = getattr((getattr(mdoc, "masks", {}) or {}).get(_mid), "data", None) if _mid else None

        if use_luma and mref is not None and prep_cache is None and t_eff is None:
            m_luma = _resize_like(np.asarray(mref), (H, W))
        else:
            def _prep_mask():
                mm = _mask_from_doc(mdoc, use_luma=use_luma, hw=(H, W))
                return None if mm is None else _resize_like(mm, (H, W))

            m = _prep_cached(prep_cache, ("mask", id(L), H, W), (mdoc, mref), use_luma, _prep_mask)
            if m is not None and t_eff is not None:
                # Same (scaled) transform, so it stays registered with the layer.
                try:
                    m = _apply_transform_to_mask(m, t_eff, H, W)
                except Exception:
                    pass
    invert = bool(getattr(L, "mask_invert", False))

    def _rows(below, r0, r1):
        top = s[r0:r1] if ready else _to_canvas(s[r0:r1], levels)
        # full-strength blend; opacity and mask applied after
        blended = _apply_mode(below, top, L)
        if m is None and m_luma is None:
            return below * (1.0 - alpha) + blended * alpha
        mm = m[r0:r1] if m is not None else _luminance01(m_luma[r0:r1])
        if invert:
            mm = 1.0 - mm
        alpha_map = np.clip(alpha * mm, 0.0, 1.0)[..., None]
        return below * (1.0 - alpha_map) + blended * alpha_map

    return _rows


def composite_stack(base_img: np.ndarray, layers: List[ImageLayer],
                    max_dim: int | None = None, *, prep_cache: dict | None = None,
                    base_levels: tuple | None = None, out_rgb32: np.ndarray | None = None,
                    cancel=None, **kwargs) -> np.ndarray:
    """
    Composite a base image with a stack of ImageLayer objects.

    Notes:
    - Works in float32 [0..1] internally.
    - Ensures 3-channel output.
    - Runs in row blocks on threads: every blend is per pixel, so the values are
      those of whole-image passes, but the temporaries are block-sized. On a
      mosaic the whole-image ones took many times the result.
    - Applies per-layer transform (translate/rotate/scale about pivot) in canvas space
      AFTER resizing the layer to the base canvas (H,W).
    - Applies the SAME transform to the layer's mask (if present) so alpha lines up.
    - max_dim: if set and the base's longest side exceeds it, the whole composite
      runs at a reduced resolution (for fast live previews). Layer translations are
      scaled accordingly so geometry stays correct. Pass None (default) for full res.
    - prep_cache: a dict the caller keeps between calls (live previews). The
      resized/converted base, each layer's resized source with its levels, and
      each mask are kept in it and reused while their arrays and settings are
      unchanged, so a transform drag only redoes the warp and the blend. The
      result is the same. Arrays edited in place are not noticed: clear it then.
    - base_levels: (black, white, midtones) applied to the base first.
    - out_rgb32: a (*canvas_size(base.shape, max_dim), 4) uint8 array to write the
      result into for display (QImage Format_RGB32: B, G, R, 255) and return. No
      full-size float result is made then, unless two layers or more are transformed.
    - cancel: a callable; once it returns true the work stops and None is returned.
    """
    if base_img is None:
        return None

    base_arr = np.asarray(base_img)
    H0, W0 = int(base_arr.shape[0]), int(base_arr.shape[1])

    # Optional preview downscale. Resize the RAW array first (cheap), then do the
    # float/3-channel conversion on the small image.
    H, W = canvas_size(base_arr.shape, max_dim)
    scale = 1.0 if (H, W) == (H0, W0) else float(max_dim) / float(max(H0, W0))
    if prep_cache is not None:
        base = _prep_cached(prep_cache, ("base", (H, W)), (base_img,), base_levels,
                            lambda: _to_canvas(_resize_like(base_arr, (H, W)), base_levels))
    else:
        base = _resize_like(base_arr, (H, W))
    base_ready = prep_cache is not None

    # bottom → top, so the top-most layer renders last. A transformed layer
    # needs a full-size warped copy: one per pass at most, so that only one
    # exists at a time.
    passes = [[]]
    warped = False
    for L in reversed(layers or []):
        if not getattr(L, "visible", True):
            continue
        src = getattr(L, "pixels", None)
        if src is None:
            src_doc = getattr(L, "src_doc", None)
            src = getattr(src_doc, "image", None) if src_doc is not None else None
        if src is None:
            continue
        if getattr(L, "mode", None) not in BLEND_MODES:
            L.mode = "Normal"
        if not _is_identity_transform(getattr(L, "transform", None)):
            if warped:
                passes.append([])
            warped = True
        passes[-1].append((L, src))

    out = None
    if out_rgb32 is None or len(passes) > 1:
        out = np.empty((H, W, _canvas_channels(base_arr)), dtype=np.float32)

    for i, todo in enumerate(passes):
        if cancel is not None and cancel():
            return None
        blends = [_layer_rows(L, src, H, W, scale, prep_cache) for L, src in todo]
        to_rgb32 = out_rgb32 is not None and i == len(passes) - 1

        def _rows(r0, r1, first=(i == 0), blends=blends, to_rgb32=to_rgb32):
            if cancel is not None and cancel():
                return
            if not first:
                cur = out[r0:r1]
            elif base_ready:
                cur = base[r0:r1]
            else:
                cur = _to_canvas(base[r0:r1], base_levels)
            for blend in blends:
                cur = blend(cur, r0, r1)
            if to_rgb32:
                rgb8 = np.clip(cur[:, :, :3] * 255.0, 0, 255).astype(np.uint8)
                out_rgb32[r0:r1, :, 2::-1] = rgb8
                out_rgb32[r0:r1, :, 3] = 255
            else:
                out[r0:r1] = cur

        run_row_blocks(H, _rows, block=_block_rows(W))
        del blends, _rows           # a warped layer goes before the next is made

    if cancel is not None and cancel():
        return None
    return out if out_rgb32 is None else out_rgb32


def collapse_mono_composite(comp: np.ndarray, base_img: np.ndarray) -> np.ndarray:
    """Collapse a 3-channel composite back to mono when the base image is mono.

    composite_stack always returns (H, W, 3) because the preview canvas renders
    RGB, and when every contributing image is mono the three channels are
    identical by construction. The merge paths used to push that array into the
    document as-is, so merging mono images produced an RGB image (and, for a
    merge into the current view, metadata that still said mono). PixelMath
    collapses the same case (eval_single, identical channels on a mono source);
    this does it for layers.

    Returns `comp` unchanged unless the base is mono ((H, W) or (H, W, 1)) and
    the composite's channels are all equal — a merged colour layer makes some
    pixel differ, and the composite then stays RGB. The collapsed plane follows
    the base's own format: (H, W) base gives (H, W), (H, W, 1) gives (H, W, 1).
    """
    if comp is None or base_img is None:
        return comp
    a = np.asarray(comp)
    if a.ndim != 3 or a.shape[-1] != 3:
        return comp
    b = np.asarray(base_img)
    if b.ndim == 3 and b.shape[-1] != 1:
        return comp                      # colour base: the merge result is colour
    # In blocks: np.allclose on a whole mosaic makes several full-size arrays,
    # and a colour composite is settled by the first block that differs.
    n = _block_rows(a.shape[1])
    for r in range(0, a.shape[0], n):
        q = a[r:r + n]
        if not (np.allclose(q[..., 0], q[..., 1], atol=1e-6)
                and np.allclose(q[..., 1], q[..., 2], atol=1e-6)):
            return comp                  # a colour layer somewhere in the stack
    plane = a[..., 0]
    if b.ndim == 3 and b.shape[-1] == 1:
        plane = a[..., :1]
    return np.ascontiguousarray(plane)
