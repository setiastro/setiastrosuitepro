# src/setiastro/saspro/tool_cores/levels.py
"""
Levels (Histogram Transform Pro) as a function: float image in, float image out.

The dialog, the command line, shortcuts and drops all end up here. Needs no
widget and no QApplication.

Mask: the shortcut/CLI path has never blended the active mask for this tool
(only the dialog does), so honors_mask=False; the dialog hands apply_result an
already-blended result, as stat_stretch does.
"""
from __future__ import annotations

import numpy as np

from setiastro.saspro.ops.tool_registry import Param, ToolContext, ToolFailed, ToolSpec, register

from setiastro.saspro.tool_specs.levels import DECL, PARAMS   # noqa: E402  (the declaration; no heavy imports)


def sanitize(black: float, mid: float, white: float) -> tuple[float, float, float]:
    """The headless rules: white stays above black, mid within [0, 1]."""
    if white <= black + 1e-8:
        white = min(1.0, black + 1e-8)
    return black, float(np.clip(mid, 0.0, 1.0)), white


def resolve_params(preset: dict | None) -> dict:
    """Full parameter set; black and white on the dialog's grid (5 decimals). `mid` is
    not rounded: it is the RELATIVE midtone (m_abs - b) / (w - b), and the dialog's grid
    is on the absolute one, so rounding it would move a recorded preset off what the
    dialog applied whenever black != 0 or white != 1."""
    p = dict(preset or {})
    b = round(float(p.get("black", 0.0)), 5)
    m = float(p.get("mid", 0.5))
    w = round(float(p.get("white", 1.0)), 5)
    b, m, w = sanitize(b, m, w)
    channel = str(p.get("channel", "K") or "K").upper().strip()
    return dict(black=b, mid=m, white=w, channel=channel)


def levels_array(img: np.ndarray, p: dict) -> np.ndarray:
    """Apply a fully resolved parameter dict to a float image."""
    from setiastro.saspro.histogram_transform_math import apply_histogram_transform_channel
    a = np.clip(np.asarray(img, dtype=np.float32), 0.0, 1.0)
    out = apply_histogram_transform_channel(a, p["black"], p["mid"], p["white"], p["channel"])
    # out is a new buffer (or `a`, already our own copy): clip it in place
    out = np.asarray(out, dtype=np.float32)
    np.clip(out, 0.0, 1.0, out=out)
    return out


def core(image: np.ndarray, preset: dict, tc: ToolContext) -> np.ndarray:
    pr = dict(preset or {})
    b, w = float(pr.get("black", 0.0)), float(pr.get("white", 1.0))
    if w <= b:
        raise ToolFailed(f"Histogram Transform: the white point ({w:g}) must be above the black point ({b:g})")
    return levels_array(image, resolve_params(pr))


core.resolve_params = resolve_params


def step_name(p: dict, masked: bool) -> str:
    return "Levels"


def describe(p: dict, tc: ToolContext, masked: bool) -> None:
    """Process-console lines for one Apply."""
    from setiastro.saspro.histogram_transform_math import describe_levels
    p = resolve_params(p)
    describe_levels(p["black"], p["mid"], p["white"], p["channel"], tc.is_mono)


SPEC = DECL.bind(core=core, step_name=step_name, describe=describe)
