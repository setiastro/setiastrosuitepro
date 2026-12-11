# src/setiastro/saspro/tool_cores/curves.py
"""
Curves as a function: float image in, float image out.

This is the one curves computation: the command line, shortcuts, drops, replay
and the Curves dialog's Apply (which converts its curve set to this preset form).
The dialog's live preview keeps its own cached pipeline for speed
(curve_editor_pro._apply_all_curves_once, within ~1e-4 of this result).

Mask: this path has never blended the active mask (only the dialog does), so
honors_mask=False.

A multi-curve preset whose curves are all straight lines changes nothing: the
core returns None and no undo step is made, as before.
"""
from __future__ import annotations

import numpy as np

from setiastro.saspro.ops.tool_registry import Param, ToolContext, ToolFailed, ToolSpec, register

from setiastro.saspro.tool_specs.curves import DECL, PARAMS   # noqa: E402  (the declaration; no heavy imports)

_CURVE_MODES = {"k": "k", "r": "r", "g": "g", "b": "b", "lab-l": "lab_l", "lab-a": "lab_a",
                "lab-b": "lab_b", "chroma": "chroma", "saturation": "sat"}
# "custom" is what the Curves tool writes into the presets it saves.
_CURVE_SHAPES = {"linear", "none", "id", "s", "s_mild", "s_med", "s-curve", "s_strong", "lift_shadows",
                 "crush_shadows", "fade_blacks", "rolloff_highlights", "flatten", "custom"}


def _check_points(v, what: str, lo=(0.0, 0.0), hi=(1.0, 1.0)):
    if v is None:
        return
    ok = isinstance(v, (list, tuple)) and len(v) >= 2 and all(
        isinstance(q, (list, tuple)) and len(q) == 2
        and all(isinstance(c, (int, float)) for c in q) for q in v)
    if not ok:
        raise ToolFailed(f"{what}: expected a list of [x, y] pairs, e.g. [[0,0],[0.5,0.6],[1,1]]")
    for x, y in v:
        if not (lo[0] <= x <= hi[0] and lo[1] <= y <= hi[1]):
            raise ToolFailed(f"{what}: point [{x}, {y}] is outside "
                             f"[{lo[0]:g}..{hi[0]:g}] x [{lo[1]:g}..{hi[1]:g}]")


def resolve_params(preset: dict | None) -> dict:
    """The curve data a preset means (a saved preset may wrap it), with the mode spelled as the app does."""
    from setiastro.saspro.curves_preset import _unwrap_preset_dict
    p = dict(_unwrap_preset_dict(dict(preset or {})))
    m = p.get("mode")
    if isinstance(m, str) and m.strip().lower() in _CURVE_MODES:
        p["mode"] = _CURVE_MODES[m.strip().lower()]
    return p


def core(image: np.ndarray, preset: dict, tc: ToolContext) -> np.ndarray | None:
    from setiastro.saspro import curves_preset as cp
    from setiastro.saspro.curves_math import _apply_mode_any

    shape = (preset or {}).get("shape")
    if shape is not None and str(shape).lower() not in _CURVE_SHAPES:
        raise ToolFailed(f"Curves: unknown shape {shape!r}; one of " + ", ".join(sorted(_CURVE_SHAPES - {"custom"})))
    _check_points((preset or {}).get("points_norm"), "Curves --points")

    p = resolve_params(preset)
    arr01 = np.asarray(image, dtype=np.float32)
    mx = float(arr01.max()) if arr01.size else 1.0
    if mx > 1.0:
        arr01 = (arr01 / mx).astype(np.float32)

    # -------- MULTI --------
    if p.get("kind") == "curves_multi" or isinstance(p.get("modes"), dict):
        modes = cp._coerce_modes_dict(p.get("modes", {}))
        out01 = arr01
        used_any = False
        for mode_key in cp._APPLY_ORDER_KEYS:
            pts = modes.get(mode_key)
            if not pts or cp._is_linear_points_norm(pts):
                continue
            fn = cp._interpolator_from_scene_points(cp._points_norm_to_scene(pts))
            lut01 = cp.build_curve_lut(fn, size=65536)
            out01 = _apply_mode_any(out01, cp._MODE_KEY_TO_LABEL.get(mode_key, "K (Brightness)"), lut01)
            used_any = True
        if not used_any:
            return None
        tc.info["modes"] = modes
        tc.info["edit_metadata"] = {
            "mode": cp._MODE_KEY_TO_LABEL.get(str(p.get("active") or "K"), "K (Brightness)")}
        return np.asarray(out01, dtype=np.float32)

    # -------- LEGACY SINGLE --------
    lut01, mode = cp._lut_from_preset(p)
    out01 = _apply_mode_any(arr01, mode, lut01)
    tc.info["edit_metadata"] = {"mode": mode}
    return np.asarray(out01, dtype=np.float32)


core.resolve_params = resolve_params


def step_name(p: dict, masked: bool) -> str:
    return "Curves"


def describe(p: dict, tc: ToolContext, masked: bool) -> None:
    """Process-console lines for one Apply (multi-curve presets, as before)."""
    modes = tc.info.get("modes")
    if modes is not None:
        from setiastro.saspro.curves_math import describe_curves
        describe_curves(modes, tc.is_mono)


SPEC = DECL.bind(core=core, step_name=step_name, describe=describe)
