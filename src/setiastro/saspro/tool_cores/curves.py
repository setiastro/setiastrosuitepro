# src/setiastro/saspro/tool_cores/curves.py
"""
Curves as a function: float image in, float image out.

The command line, scripts, shortcuts and drops run this core; the Curves dialog
(preview and Apply) and Replay run the same calculation directly. All of them
build their LUTs with curves_math.curve_lut and apply them with
curves_math.apply_curves, so a curve gives the same pixels whichever way it is run.

Mask: this path has never blended the active mask (only the dialog does), so
honors_mask=False.

A preset whose curves are all straight lines (or, on a mono image, whose only
curves are colour ones) is committed as the dialog's Apply commits it: the image
clipped to [0, 1], one Curves undo step.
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
    """The curve data a preset means (a saved preset may wrap it), with the mode spelled as the app does.
    A Curves "last action" from before it carried its whole curve set has the set in "_ops"."""
    from setiastro.saspro.curves_preset import _unwrap_preset_dict
    p = dict(_unwrap_preset_dict(dict(preset or {})))
    ops = p.get("_ops")
    if (p.get("kind") != "curves_multi" and not isinstance(p.get("modes"), dict)
            and isinstance(ops, dict) and isinstance(ops.get("modes"), dict)):
        p.update(kind="curves_multi", version=2, modes=dict(ops["modes"]),
                 active=str(ops.get("active") or p.get("active") or "K"))
    m = p.get("mode")
    if isinstance(m, str) and m.strip().lower() in _CURVE_MODES:
        p["mode"] = _CURVE_MODES[m.strip().lower()]
    return p


def core(image: np.ndarray, preset: dict, tc: ToolContext) -> np.ndarray:
    from setiastro.saspro import curves_preset as cp
    from setiastro.saspro.curves_math import (MONO_KEYS, apply_curves, curve_lut_from_scene,
                                              curve_luts, curves_image01, is_identity_points,
                                              single_curve_key)

    shape = (preset or {}).get("shape")
    if shape is not None and str(shape).lower() not in _CURVE_SHAPES:
        raise ToolFailed(f"Curves: unknown shape {shape!r}; one of " + ", ".join(sorted(_CURVE_SHAPES - {"custom"})))
    _check_points((preset or {}).get("points_norm"), "Curves --points")

    p = resolve_params(preset)
    arr01 = curves_image01(image)
    mono = arr01.ndim == 2 or (arr01.ndim == 3 and arr01.shape[2] == 1)

    # -------- MULTI --------
    if p.get("kind") == "curves_multi" or isinstance(p.get("modes"), dict):
        modes = cp._coerce_modes_dict(p.get("modes", {}))
        luts = curve_luts(modes)
        if mono:      # only K and L* apply to a mono image (as in the dialog)
            luts = {k: v for k, v in luts.items() if k in MONO_KEYS}
        tc.info["modes"] = modes
        tc.info["edit_metadata"] = {
            "mode": cp._MODE_KEY_TO_LABEL.get(str(p.get("active") or "K"), "K (Brightness)")}
        return apply_curves(arr01, luts)

    # -------- SINGLE CURVE (mode + shape / points) --------
    pts_scene = cp._scene_points_from_preset(p)
    key = single_curve_key(cp._LABEL_TO_MODE_KEY.get(cp._norm_mode(p.get("mode")), "K"), mono)
    mode = cp._MODE_KEY_TO_LABEL.get(key, "K (Brightness)")
    tc.info["edit_metadata"] = {"mode": mode}
    # a straight line gives no LUT, as curve_luts skips it for the dialog
    identity = is_identity_points([(x / 360.0, 1.0 - y / 360.0) for x, y in pts_scene])
    return apply_curves(arr01, {} if identity else {key: curve_lut_from_scene(pts_scene)})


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
