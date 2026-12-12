# src/setiastro/saspro/tool_cores/halo_b_gon.py
"""
Halo-B-Gon as a function: float image in, float image out.

The dialog (halobgon.py), the command line, shortcuts and drops all end up
here. Needs no widget and no QApplication.
"""
from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from setiastro.saspro.ops.tool_registry import Param, ToolContext, ToolSpec, register

from setiastro.saspro.tool_specs.halo_b_gon import DECL, PARAMS   # noqa: E402  (the declaration; no heavy imports)


def resolve_params(preset: dict | None) -> dict:
    """The full parameter set a preset means (what the undo step records)."""
    p = dict(preset or {})
    return {"reduction": int(p.get("reduction", 0)), "linear": bool(p.get("linear", False))}


def compute_halo_b_gon(image: np.ndarray, reduction_level: int = 0, is_linear: bool = False) -> np.ndarray:
    """
    Exact port of SASv2 (HaloProcessingThread.applyHaloReduction):
      - operate in [0..1]
      - optional gamma-domain pre-pass for linear data (x ** 1/5)
      - lightness mask is built in 8-bit scale (divide by 255.0), then unsharp
      - enhanced_mask = (1 - unsharp) - blur(unsharp) * (level * 0.33)
      - cv2.multiply(image, enhanced_mask)
      - per-level curves (gamma): [1.2, 1.5, 1.8, 2.2], applied in 32-bit float
        (SASv2's 8-bit LUT posterised the result; the preview still uses it)
    Returns the SAME shape as input (2D stays 2D; RGB stays RGB; 1-chan stays 1-chan).
    """
    img = np.clip(np.asarray(image, dtype=np.float32), 0.0, 1.0)
    work, inv, dup = _halo_prep(img, is_linear)
    out = _halo_f32(work, inv, dup, reduction_level)

    # restore 1-channel shape if input was (H,W,1)
    if img.ndim == 3 and img.shape[2] == 1 and out.ndim == 2:
        out = out[:, :, None]

    return out

def _halo_prep(img: np.ndarray, is_linear: bool):
    """The part of compute_halo_b_gon that does not depend on the level, for an
    image already clipped to [0..1] float32: (work, inv, dup).
    A 1-channel (H,W,1) image is worked as 2-D (the mask is 2-D, and an (H,W,1)
    work never matched it); callers put the channel axis back on the result."""
    if img.ndim == 3 and img.shape[2] == 1:
        img = img[..., 0]
    # Work buffer (apply gamma-domain if linear)
    work = img
    if is_linear:
        with np.errstate(invalid='ignore'):
            work = np.power(np.clip(work, 0.0, 1.0), 1.0 / 5.0)

    # --- Lightness mask (SASv2 did /255.0 even though image is [0..1]) ---
    if work.ndim == 2 or (work.ndim == 3 and work.shape[2] == 1):
        # treat as grayscale
        light = work if work.ndim == 2 else work[..., 0]
        light = (light.astype(np.float32)) / 255.0
    else:
        # RGB → gray, then scale to 8-bit range
        light = cv2.cvtColor(work, cv2.COLOR_RGB2GRAY) / 255.0

    blurred = cv2.GaussianBlur(light, (0, 0), sigmaX=2)
    unsharp = cv2.addWeighted(light, 1.66, blurred, -0.66, 0.0)

    # --- Enhanced mask (exact SASv2 order) ---
    inv = 1.0 - unsharp
    dup = cv2.GaussianBlur(unsharp, (0, 0), sigmaX=2)
    return work, inv, dup

_HALO_GAMMAS = (1.2, 1.5, 1.8, 2.2)


def _halo_f32(work: np.ndarray, inv: np.ndarray, dup: np.ndarray, reduction_level: int) -> np.ndarray:
    """The level-dependent part, in 32-bit float: clip(work · mask, 0, 1) ** gamma.
    What Apply commits. It used to be _halo_u8 / 255: the 8-bit LUT crushed
    the shadows of a 32-bit image to a few levels (at gamma 2.2 everything
    below ~0.08 landed on 0-2 of 255)."""
    scale = float(max(0, min(3, int(reduction_level)))) * 0.33
    enhanced_mask = inv - dup * scale
    if work.ndim == 3 and work.shape[2] == 3:
        mask = cv2.merge((enhanced_mask, enhanced_mask, enhanced_mask)).astype(work.dtype, copy=False)
    else:
        mask = enhanced_mask.astype(work.dtype, copy=False)
    if work.shape != mask.shape:
        raise ValueError(f"Shape mismatch between image {work.shape} and enhanced_mask {mask.shape}")
    masked = cv2.multiply(work, mask)          # our own buffer
    np.clip(masked, 0.0, 1.0, out=masked)
    g = _HALO_GAMMAS[int(max(0, min(3, reduction_level)))]
    return cv2.pow(masked, g).astype(np.float32, copy=False)


def core(image: np.ndarray, preset: dict, tc: ToolContext) -> np.ndarray:
    p = resolve_params(preset)
    tc.info["shape"] = tuple(image.shape)
    out = compute_halo_b_gon(image, reduction_level=p["reduction"], is_linear=p["linear"])
    return np.clip(out, 0.0, 1.0).astype(np.float32, copy=False)


core.resolve_params = resolve_params


def step_name(p: dict, masked: bool) -> str:
    return "Halo-B-Gon"


def describe(p: dict, tc: ToolContext, masked: bool) -> None:
    """Process-console lines for one Apply (the console lives with the dialog module)."""
    p = resolve_params(p)
    shape = tc.info.get("shape")
    if shape is None:
        return
    from setiastro.saspro.console_lines import _describe_halo
    _describe_halo(p["reduction"], p["linear"], shape, masked)


# =============================================================================
# Helpers
# =============================================================================
def _as_rgb(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float32)
    a = np.clip(a, 0.0, 1.0)
    if a.ndim == 2:
        a = np.repeat(a[..., None], 3, axis=2)
    elif a.ndim == 3 and a.shape[2] == 1:
        a = np.repeat(a, 3, axis=2)
    else:
        a = a[:, :, :3]
    return a

def _doc_active_mask(doc, hw) -> Optional[np.ndarray]:
    """The document's active mask (doc.active_mask_id -> doc.masks[id].data,
    as the other tools read it): 2-D, resized nearest to hw, or None."""
    try:
        mid = getattr(doc, "active_mask_id", None) if doc is not None else None
        if not mid:
            return None
        layer = (getattr(doc, "masks", {}) or {}).get(mid)
        data = getattr(layer, "data", None) if layer is not None else None
        if data is None:
            return None
        a = np.asarray(data)
        if a.ndim == 3:
            a = a[..., 0] if a.shape[2] == 1 else a.mean(axis=2)
        if a.ndim != 2:
            return None
        if a.dtype.kind in "ui":
            a = a.astype(np.float32) / 255.0
        a = a.astype(np.float32, copy=False)
        h, w = int(hw[0]), int(hw[1])
        if a.shape != (h, w):
            a = cv2.resize(a, (w, h), interpolation=cv2.INTER_NEAREST)
        return a
    except Exception:
        return None

def _maybe_get_mask(parent, ref_img: np.ndarray, doc=None) -> Optional[np.ndarray]:
    """Fetch the mask to apply as float [0..1], broadcastable to ref_img: the
    document's active mask, else the legacy parent.mask_manager applied mask."""
    try:
        m = _doc_active_mask(doc, ref_img.shape[:2])
        if m is None:
            mm = None
            if hasattr(parent, "mask_manager"):
                mm = parent.mask_manager
            elif hasattr(parent, "image_manager") and getattr(parent.image_manager, "mask_manager", None):
                mm = parent.image_manager.mask_manager
            if mm is None:
                return None
            m = mm.get_applied_mask()
            if m is None:
                return None
        m = np.asarray(m)
        if m.dtype.kind in "ui":
            m = m.astype(np.float32) / 255.0
        m = np.clip(m, 0.0, 1.0)
        if ref_img.ndim == 3 and m.ndim == 2:
            m = m[..., None]
        if m.shape[:2] != ref_img.shape[:2]:
            return None
        if ref_img.ndim == 3 and m.shape[-1] == 1:
            m = np.repeat(m, ref_img.shape[2], axis=2)
        return m
    except Exception:
        return None

# =============================================================================
# Headless apply
# =============================================================================
def apply_halo_b_gon_to_doc(parent, doc, preset: dict | None):
    """
    preset keys:
      - reduction: int 0..3 (0=Extra Low, 1=Low, 2=Medium, 3=High)  [default 0]
      - linear: bool (operate in gamma domain)                       [default False]
    """
    if doc is None or getattr(doc, "image", None) is None:
        raise RuntimeError("Document has no image.")

    from setiastro.saspro.ops.apply_result import apply_result
    from setiastro.saspro.ops.tool_registry import ToolContext
    from setiastro.saspro.tool_cores.halo_b_gon import SPEC, resolve_params

    img = np.asarray(doc.image, dtype=np.float32)
    p = resolve_params(preset)
    tc = ToolContext()
    out = SPEC.core(img, p, tc)

    # Blend with the active mask through this tool's own reader (the same as the
    # dialog's Apply): no opacity, nearest resize, mean of an RGB mask, and the
    # legacy parent.mask_manager mask.
    ref = _as_rgb(img)
    m = _maybe_get_mask(parent, ref, doc)
    if m is not None:
        out_rgb = _as_rgb(out)
        blended = np.clip(out_rgb * m + ref * (1.0 - m), 0.0, 1.0)
        # restore mono if needed
        if out.ndim == 2 or (out.ndim == 3 and out.shape[2] == 1):
            blended = np.mean(blended, axis=2, dtype=np.float32)
            if out.ndim == 3 and out.shape[2] == 1:
                blended = blended[:, :, None]
        out = blended
    out = np.clip(out, 0.0, 1.0).astype(np.float32, copy=False)
    apply_result(doc, out, spec=SPEC, params=p, tc=tc, masked=m is not None)   # main=None: the caller records the replay


def _run(doc, preset, ctx):
    """Command line and scripts: the tool's own mask reading, as before (no window)."""
    apply_halo_b_gon_to_doc(None, doc, preset)


SPEC = DECL.bind(core=core, step_name=step_name, describe=describe, run=_run)
