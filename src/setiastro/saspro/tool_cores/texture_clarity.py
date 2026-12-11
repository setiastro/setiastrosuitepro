# src/setiastro/saspro/tool_cores/texture_clarity.py
"""
Texture & Clarity as a function: float image in, float image out.

Texture (band-pass), unsharp mask and clarity (local contrast) weighted to the
midtones, then dehaze over the whole image. The dialog (texture_clarity.py), the
command line, shortcuts and drops all end up here. Needs no widget and no
QApplication.
"""
from __future__ import annotations

import numpy as np

try:
    import cv2
except Exception:
    cv2 = None

from setiastro.saspro.widgets.image_utils import run_row_blocks as _run_row_blocks
from setiastro.saspro.ops.tool_registry import Param, ToolContext, ToolSpec, register

from setiastro.saspro.tool_specs.texture_clarity import DECL, PARAMS   # noqa: E402  (the declaration; no heavy imports)


# ─── processing core (moved here unchanged) ───────────────────────────────────

def _midtone_mask(image: np.ndarray, strength: float = 1.0) -> np.ndarray:
    """
    strength=1.0  → classic midtone-only mask (peaks at 0.5, zero at 0 and 1)
    strength=0.0  → flat mask of ones (apply everywhere equally)
    """
    full = np.clip(1.0 - 4.0 * (image - 0.5) ** 2, 0.0, 1.0)
    return float(strength) * full + (1.0 - float(strength)) * np.ones_like(full)


def _apply_texture(image: np.ndarray, amount: float, radius: float) -> np.ndarray:
    """Difference-of-Gaussians band-pass sharpening."""
    if abs(amount) < 0.001 or cv2 is None:
        return image
    img = np.ascontiguousarray(np.nan_to_num(image), dtype=np.float32)
    s1, s2 = radius, radius * 2.0
    k1 = int(2 * round(3 * s1) + 1) | 1
    k2 = int(2 * round(3 * s2) + 1) | 1
    try:
        b1 = cv2.GaussianBlur(img, (k1, k1), s1)
        b2 = cv2.GaussianBlur(img, (k2, k2), s2)
    except Exception:
        return image
    return np.clip(img + (b1 - b2) * 2.0 * amount, 0.0, 1.0)


def _apply_unsharp(image: np.ndarray, amount: float, radius: float,
                   threshold: float = 0.0) -> np.ndarray:
    """Classic unsharp mask: img + amount * (img - gaussian(img)).

    threshold (in 0–1 units) suppresses sharpening of low-amplitude
    differences (noise) with a soft linear ramp from t to 2t.
    """
    if abs(amount) < 0.001 or cv2 is None:
        return image
    img = np.ascontiguousarray(np.nan_to_num(image), dtype=np.float32)
    try:
        blur = cv2.GaussianBlur(img, (0, 0), radius)
    except Exception:
        return image
    diff = img - blur
    if threshold > 0.0:
        w = np.clip((np.abs(diff) - threshold) / max(threshold, 1e-6), 0.0, 1.0)
        diff = diff * w
    return np.clip(img + amount * diff, 0.0, 1.0)


def _apply_clarity(image: np.ndarray, amount: float, radius: float,
                   mask_strength: float = 1.0) -> np.ndarray:
    """Bilateral-based local contrast with midtone mask."""
    if abs(amount) < 0.001 or cv2 is None:
        return image
    img = np.ascontiguousarray(np.nan_to_num(image), dtype=np.float32)
    sigma_space = radius * 10.0
    sigma_color = 0.1
    try:
        if sigma_space > 10.0:
            scale = max(0.1, min(5.0 / sigma_space, 1.0))
            h, w = img.shape[:2]
            small = cv2.resize(img, (int(w * scale), int(h * scale)),
                               interpolation=cv2.INTER_AREA)
            small_filt = cv2.bilateralFilter(small, d=9,
                                             sigmaColor=sigma_color,
                                             sigmaSpace=sigma_space * scale)
            base = cv2.resize(small_filt, (w, h), interpolation=cv2.INTER_LINEAR)
        else:
            base = cv2.bilateralFilter(img, d=9,
                                       sigmaColor=sigma_color,
                                       sigmaSpace=sigma_space)
    except Exception:
        try:
            base = cv2.GaussianBlur(img, (0, 0), sigma_space)
        except Exception:
            return image

    mask = _midtone_mask(img, mask_strength)
    return np.clip(img + amount * (img - base) * mask, 0.0, 1.0)


# Extra colour at full dehaze, as a fraction of each pixel's chroma.
_DEHAZE_SATURATION = 0.30


def _haze_floor(lum: np.ndarray) -> float:
    """The haze pedestal of a luminance (or mono) plane.

    Its 10th percentile, from about a million samples, with 0.0 (no data)
    left out. On a frame with sky that is the sky level; on one filled with
    nebula it is the faintest nebula, the veil a dehaze lowers.
    """
    h, w = lum.shape[:2]
    step = max(1, int(np.sqrt(h * w / 1_000_000)))
    s = lum[::step, ::step]
    s = s[np.isfinite(s) & (s > 0)]
    return float(np.percentile(s, 10)) if s.size else 0.0


def _dehaze_luminance(lum: np.ndarray, amount: float, info: dict | None = None) -> np.ndarray:
    """The dehaze tone curve on a luminance (or mono) plane.

    Haze is an additive veil, so the curve subtracts a pedestal
    ``h = amount * _haze_floor(lum)`` and stretches the rest back to 1: the
    background darkens and contrast above it rises. Instead of clipping at
    h it has a softplus toe a quarter of h wide, so pixels at or below the
    pedestal are compressed toward 0, never cut to it. 0 stays 0 and 1
    stays 1. Returns ``lum`` itself when there is nothing to do.
    info: optional dict; receives the haze floor and pedestal (Apply reports them).
    """
    amount = float(amount)
    if amount < 0.001:
        return lum
    floor = _haze_floor(lum)
    h = min(1.0, amount) * floor
    if info is not None:
        info["haze_floor"], info["pedestal"] = floor, h
    if not h > 1e-6:
        return lum
    w = 0.25 * h
    s0 = w * float(np.logaddexp(0.0, -h / w))           # curve value at 0
    s1 = w * float(np.logaddexp(0.0, (1.0 - h) / w))    # and at 1
    if info is not None:
        info["toe"] = (w, s0, s1)
    gain = np.float32(w / (s1 - s0))
    offset = np.float32(s0 / (s1 - s0))
    inv_w = np.float32(1.0 / w)
    pedestal = np.float32(h)
    src = np.ascontiguousarray(lum, dtype=np.float32)
    out = np.empty_like(src)

    def _rows(r0: int, r1: int):
        x = np.clip(src[r0:r1], 0.0, 1.0)
        u = (x - pedestal) * inv_w
        t = np.exp(-np.abs(u))
        np.log1p(t, out=t)
        t += np.maximum(u, 0.0)          # softplus(u), stable for any u
        t *= gain
        t -= offset
        np.clip(t, 0.0, 1.0, out=t)
        np.copyto(t, 0.0, where=x <= 0.0)
        out[r0:r1] = t

    _run_row_blocks(src.shape[0], _rows, block=max(1, (1 << 18) // max(1, src.shape[1])))
    return out


def _recolour_dehazed(src: np.ndarray, lum: np.ndarray, lum_out: np.ndarray,
                      amount: float) -> np.ndarray:
    """RGB for a dehazed luminance.

    The same luminance ratio as the rest of the tool, so hue is kept, plus
    ``_DEHAZE_SATURATION * amount`` more chroma around ``lum_out`` (haze
    greys colour too). The added chroma sums to zero in luminance, so the
    result's luminance is still ``lum_out`` until clipping. Row blocks on
    threads: this is three full-frame passes on a large colour image.
    """
    k = np.float32(_DEHAZE_SATURATION * min(1.0, float(amount)))
    one_k = np.float32(1.0) + k
    out = np.empty(src.shape[:2] + (3,), dtype=np.float32)

    def _rows(r0: int, r1: int):
        lo = lum_out[r0:r1]
        ratio = lo / (lum[r0:r1] + 1e-7)
        o = src[r0:r1, :, :3] * ratio[..., None]
        o *= one_k
        o -= k * lo[..., None]
        np.clip(o, 0.0, 1.0, out=o)
        out[r0:r1] = o

    _run_row_blocks(src.shape[0], _rows, block=max(1, (1 << 18) // max(1, 3 * src.shape[1])))
    return out


def _compute(image: np.ndarray, t_amt: float, t_rad: float,
             u_amt: float, u_rad: float, u_thr: float,
             c_amt: float, c_rad: float, mask_strength: float) -> np.ndarray:
    out = _apply_texture(image, t_amt, t_rad)
    out = _apply_unsharp(out, u_amt, u_rad, u_thr)
    out = _apply_clarity(out, c_amt, c_rad, mask_strength)
    return out


def _process(src_float: np.ndarray, params: dict, info: dict | None = None) -> np.ndarray:
    """Apply texture+clarity, handling mono and RGB correctly.
    info: optional dict for the dehaze numbers (see _dehaze_luminance)."""
    t_amt        = float(params.get("t_amt", 0.0))
    t_rad        = float(params.get("t_rad", 1.0))
    u_amt        = float(params.get("u_amt", 0.0))
    u_rad        = float(params.get("u_rad", 2.0))
    u_thr        = float(params.get("u_thr", 0.0))
    c_amt        = float(params.get("c_amt", 0.0))
    c_rad        = float(params.get("c_rad", 1.0))
    mask_str     = float(params.get("mask_str", 1.0))
    dh_amt       = float(params.get("dh_amt", 0.0))

    if src_float.ndim == 3 and src_float.shape[2] >= 3:
        R, G, B = src_float[..., 0], src_float[..., 1], src_float[..., 2]
        L = 0.2126 * R + 0.7152 * G + 0.0722 * B
        L_new = _compute(L, t_amt, t_rad, u_amt, u_rad, u_thr,
                         c_amt, c_rad, mask_str)
        # Dehaze last, on the whole image. Carried to RGB by the same
        # luminance ratio as everything else here, so hue is kept and no
        # weak channel is crushed into the toe on its own.
        L_out = _dehaze_luminance(L_new, dh_amt, info)
        if L_out is L_new:
            ratio = L_new / (L + 1e-7)
            out = np.clip(src_float[..., :3] * ratio[..., None], 0.0, 1.0)
        else:
            out = _recolour_dehazed(src_float, L, L_out, dh_amt)
    else:
        s = src_float.squeeze() if src_float.ndim == 3 else src_float
        out = _compute(s, t_amt, t_rad, u_amt, u_rad, u_thr,
                       c_amt, c_rad, mask_str)
        out = _dehaze_luminance(out, dh_amt, info)
        if src_float.ndim == 3:
            out = out[..., None]

    return out.astype(np.float32, copy=False)


def _blend_mask(out: np.ndarray, src: np.ndarray,
                mask01: np.ndarray | None) -> np.ndarray:
    if mask01 is None:
        return out
    h, w = out.shape[:2]
    m = mask01
    if m.shape != (h, w):
        if cv2 is not None:
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
        else:
            yi = np.linspace(0, m.shape[0] - 1, h).astype(np.int32)
            xi = np.linspace(0, m.shape[1] - 1, w).astype(np.int32)
            m = m[yi][:, xi]
    if out.ndim == 3 and m.ndim == 2:
        m = m[:, :, None]
    src_f = src
    if out.ndim != src_f.ndim:
        if out.ndim == 2 and src_f.ndim == 3:
            src_f = src_f.squeeze()
        elif out.ndim == 3 and src_f.ndim == 2:
            src_f = np.repeat(src_f[:, :, None], out.shape[2], axis=2)
    return np.clip(src_f * (1.0 - m) + out * m, 0.0, 1.0).astype(np.float32)




def resolve_params(preset: dict | None) -> dict:
    """The full parameter set a preset means: missing keys take the tool defaults."""
    p = dict(preset or {})
    return {x.key: float(p.get(x.key, x.default)) for x in PARAMS}


def core(image: np.ndarray, preset: dict, tc: ToolContext) -> np.ndarray:
    p = resolve_params(preset)
    if not any(p[k] for k in ("t_amt", "u_amt", "c_amt", "dh_amt")):
        tc.warn("Texture & Clarity: --texture, --unsharp, --clarity and --dehaze are all 0, "
                "so nothing changes")
    info: dict = {}
    out = _process(np.asarray(image, dtype=np.float32), p, info)
    tc.info["dehaze"] = info
    tc.info["is_rgb"] = image.ndim == 3 and image.shape[2] >= 3
    return out


core.resolve_params = resolve_params


def step_name(p: dict, masked: bool) -> str:
    return "Texture and Clarity"


def describe(p: dict, tc: ToolContext, masked: bool) -> None:
    from setiastro.saspro.console_lines import _describe_texture_clarity
    _describe_texture_clarity(resolve_params(p), bool(tc.info.get("is_rgb")),
                              tc.info.get("dehaze"), tc.info.get("mask_name"))


def edit_metadata(p: dict, masked: bool, out, tc=None) -> dict:
    """The edit also carries the parameter dict under the tool's own key."""
    return {"texture_clarity": dict(p)}


def apply_to_document(doc, preset: dict, warn=None) -> None:
    """Shortcuts, drops, replay, the dialog's Apply and the command line."""
    from setiastro.saspro.ops.apply_result import apply_result
    from setiastro.saspro.widgets.image_utils import (
        to_float01, extract_mask_from_document)
    if doc is None or getattr(doc, "image", None) is None:
        return
    src = to_float01(np.asarray(doc.image))
    if src is None:
        return
    p = resolve_params(preset)
    tc = ToolContext(warn=warn or (lambda m: None))
    out = core(src, p, tc)
    mask01 = extract_mask_from_document(doc)
    out = _blend_mask(out, src, mask01)
    mname = None
    if mask01 is not None:
        layer = (getattr(doc, "masks", {}) or {}).get(getattr(doc, "active_mask_id", None))
        mname = getattr(layer, "name", None) or "mask"
    tc.info["mask_name"] = mname
    apply_result(doc, out, spec=SPEC, params=p, tc=tc, masked=mask01 is not None)


def run(doc, preset: dict, ctx) -> None:
    apply_to_document(doc, preset, warn=getattr(ctx, "warn", None))


SPEC = DECL.bind(core=core, step_name=step_name, describe=describe, edit_metadata=edit_metadata, run=run)
