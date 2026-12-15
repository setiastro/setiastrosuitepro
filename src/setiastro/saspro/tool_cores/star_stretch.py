# src/setiastro/saspro/tool_cores/star_stretch.py
"""
Star Stretch as a function: float image in, float image out.

The dialog (star_stretch.py), the command line, shortcuts and drops all end up
here. Needs no widget and no QApplication.

Mask: the shortcut/CLI path has never blended the active mask for this tool
(only the dialog does, in its preview), so the spec says honors_mask=False and
the dialog hands apply_result an already-blended result, as stat_stretch does.
"""
from __future__ import annotations

import numpy as np

from setiastro.saspro.ops.tool_registry import Param, ToolContext, ToolFailed, ToolSpec, register

from setiastro.saspro.tool_specs.star_stretch import DECL, PARAMS   # noqa: E402  (the declaration; no heavy imports)


def _clamp(v: float, lo: float, hi: float) -> float:
    return min(max(v, lo), hi)


def resolve_params(preset: dict | None) -> dict:
    """Full parameter set, on the grid of the dialog's sliders (hundredths)."""
    p = dict(preset or {})
    amount = p.get("stretch_factor", p.get("stretch_amount", p.get("amount", 5.0)))
    sat = p.get("color_boost", p.get("saturation", 1.0))
    scnr = p.get("scnr_green", p.get("scnr", False))
    q = lambda v, lo, hi: _clamp(round(float(v) * 100) / 100.0, lo, hi)   # noqa: E731
    return dict(stretch_factor=q(amount, 0.0, 8.0), color_boost=q(sat, 0.0, 2.0), scnr_green=bool(scnr))


def _kernels():
    try:
        from setiastro.saspro.legacy.numba_utils import applyPixelMath_numba, applySCNR_numba
        return applyPixelMath_numba, applySCNR_numba
    except Exception:
        return None, None


def _saturation_boost(rgb01: np.ndarray, amount: float) -> np.ndarray:
    """C' = mean + (C - mean) * amount, clipped."""
    if rgb01.ndim != 3 or rgb01.shape[2] != 3:
        return rgb01
    mean = rgb01.mean(axis=2, keepdims=True)
    return np.clip(mean + (rgb01 - mean) * float(amount), 0.0, 1.0)


def _scnr_average_neutral(img: np.ndarray) -> np.ndarray:
    img = img.astype(np.float32, copy=False)
    if img.ndim != 3 or img.shape[2] != 3:
        return img
    out = img.copy()
    out[..., 1] = np.minimum(img[..., 1], 0.5 * (img[..., 0] + img[..., 2]))
    return np.clip(out, 0.0, 1.0)


def star_stretch_array(img: np.ndarray, p: dict) -> np.ndarray:
    """Stretch a float [0,1] image with a fully resolved parameter dict."""
    pixel_math, scnr_kernel = _kernels()
    if pixel_math is None:
        raise ToolFailed("Star Stretch requires the Numba kernel (applyPixelMath_numba).")
    scnr_kernel = scnr_kernel or _scnr_average_neutral
    collapse = False
    if img.ndim == 2:
        img = img[..., None]
        collapse = True
    elif img.ndim == 3 and img.shape[2] == 1:
        collapse = True
    out = pixel_math(img.astype(np.float32, copy=False), p["stretch_factor"])
    if out.ndim == 3 and out.shape[2] == 3 and abs(p["color_boost"] - 1.0) > 1e-6:
        out = _saturation_boost(out, p["color_boost"])
    if p["scnr_green"] and out.ndim == 3 and out.shape[2] == 3:
        out = scnr_kernel(out.astype(np.float32, copy=False))
    if collapse:
        out = out[..., 0]
    return out.astype(np.float32, copy=False)


def core(image: np.ndarray, preset: dict, tc: ToolContext) -> np.ndarray:
    p = resolve_params(preset)
    out = star_stretch_array(image, p)
    tc.info["edit_metadata"] = {"star_stretch": dict(p, numba=True)}
    return out


core.resolve_params = resolve_params


def step_name(p: dict, masked: bool) -> str:
    return "Star Stretch"


def describe(p: dict, tc: ToolContext, masked: bool) -> None:
    """Process-console lines for one Apply."""
    from setiastro.saspro.star_stretch_math import _describe_star_stretch
    p = resolve_params(p)
    _describe_star_stretch(p["stretch_factor"], p["color_boost"], p["scnr_green"],
                           not tc.is_mono, tc.info.get("mask_name") if masked else None)


SPEC = DECL.bind(core=core, step_name=step_name, describe=describe)
