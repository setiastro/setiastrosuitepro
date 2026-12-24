# src/setiastro/saspro/tool_cores/pedestal.py
"""
Remove Pedestal as a function: float image in, float image out.

The dialog, the command line, shortcuts and drops all end up here. Needs no
widget and no QApplication.

Mask: the shortcut/CLI path has never blended the active mask for this tool
(only the dialog does, in its preview), so honors_mask=False; the dialog hands
apply_result an already-blended result, as stat_stretch does.

Notes for the apply step are left in tc.info: "vals", "clipped", "total" (what
was subtracted, for the console) and "edit_metadata" (the document metadata
this tool has always written).
"""
from __future__ import annotations

import numpy as np

from setiastro.saspro.ops.tool_registry import Param, ToolContext, ToolSpec, register

from setiastro.saspro.tool_specs.pedestal import DECL, PARAMS   # noqa: E402  (the declaration; no heavy imports)


def resolve_params(preset: dict | None) -> dict:
    """Full parameter set; the percentile on the dialog's grid (3 decimals)."""
    p = dict(preset or {})
    return dict(
        mode=str(p.get("mode", "min")).lower(),
        percentile=round(float(p.get("percentile", p.get("pct", 0.1))), 3),
        per_channel=bool(p.get("per_channel", True)),
        # 16-bit ADU; only mode "fixed" reads it
        value=max(0.0, float(p.get("value", 0.0) or 0.0)),
    )


def metadata_for(p: dict, vals, is_mono: bool) -> dict:
    """The extra document metadata a Pedestal Removal edit has always carried."""
    return {
        "bit_depth": "32-bit floating point",
        "is_mono": bool(is_mono),
        "pedestal": {"mode": p["mode"], "percentile": p["percentile"],
                     "per_channel": p["per_channel"], "value": p.get("value", 0.0),
                     "subtracted": [float(v) for v in vals]},
    }


def core(image: np.ndarray, preset: dict, tc: ToolContext) -> np.ndarray:
    from setiastro.saspro.pedestal_math import ADU16, remove_pedestal_array
    p = resolve_params(preset)
    out, vals, clipped = remove_pedestal_array(
        image, mode=p["mode"], pct=p["percentile"], per_channel=p["per_channel"],
        fixed=p["value"] / ADU16)
    tc.info.update(vals=vals, clipped=clipped,
                   total=int(image.shape[0] * image.shape[1]) if image.ndim >= 2 else int(image.size),
                   edit_metadata=metadata_for(p, vals, out.ndim == 2))
    return out


core.resolve_params = resolve_params


def step_name(p: dict, masked: bool) -> str:
    return "Pedestal Removal"


def describe(p: dict, tc: ToolContext, masked: bool) -> None:
    """Process-console lines for one Apply, then the one-line log."""
    p = resolve_params(p)
    if tc.info.get("vals") is not None:
        from setiastro.saspro.pedestal_math import _describe_pedestal
        _describe_pedestal(p["mode"], p["percentile"], p["per_channel"], list(tc.info["vals"]),
                           tc.info.get("clipped"), tc.info.get("total", 0),
                           tc.info.get("mask_name") if masked else None)
    tc.log(f"Pedestal Removal ({p['mode']})")


SPEC = DECL.bind(core=core, step_name=step_name, describe=describe)
