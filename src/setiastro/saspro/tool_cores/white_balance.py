# src/setiastro/saspro/tool_cores/white_balance.py
"""
White Balance as a function: float RGB image in, float image out.

The dialog, the command line, shortcuts and drops all end up here. Needs no
widget and no QApplication. The star-based balance finds its stars afresh
(deterministic: it uses no random numbers).

What the dialog needs beyond the pixels comes back in `tc.info["desc"]` (mode,
gains, sigma, star count, star colour samples) and `tc.info["fallback"]`.
`tc.settings` may carry:
  reuse_cached_sources  star mode: reuse the dialog's open-time star detection
  no_fallback           star mode: let a detection failure raise instead of
                        falling back to gray world
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np

# Not imported at module level: starbasedwhitebalance imports backgroundneutral,
# which imports this package (see core() and resolve_params()).
DEFAULT_AUTO_SIGMA_MIN_STARS = 1200
from setiastro.saspro.ops.tool_registry import Param, ToolContext, ToolFailed, ToolSpec, register
from setiastro.saspro.widgets.image_utils import to_float01 as _to_float01

from setiastro.saspro.tool_specs.white_balance import DECL, PARAMS   # noqa: E402  (the declaration; no heavy imports)


def apply_manual_white_balance(img: np.ndarray, r_gain: float, g_gain: float, b_gain: float) -> np.ndarray:
    """Simple per-channel gain, clipped to [0,1]."""
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError("Manual WB requires RGB image.")
    out = _to_float01(img).copy()
    gains = np.array([r_gain, g_gain, b_gain], dtype=np.float32).reshape((1, 1, 3))
    out = np.clip(out * gains, 0.0, 1.0)
    return out.astype(np.float32, copy=False)


def apply_auto_white_balance(img: np.ndarray, info: Optional[Dict] = None) -> np.ndarray:
    """
    Gray-world auto WB: scale each channel so its mean equals the overall mean.
    info: optional dict filled with the channel means and gains used.
    """
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError("Auto WB requires RGB image.")
    rgb = _to_float01(img)
    means = np.mean(rgb, axis=(0, 1))
    overall = float(np.mean(means))
    means = np.where(means <= 1e-8, 1e-8, means)
    scale = (overall / means).reshape((1, 1, 3))
    if info is not None:
        info.update(means=np.array(means, dtype=np.float64), overall=overall,
                    gains=np.array(scale, dtype=np.float64).reshape(3))
    out = np.clip(rgb * scale, 0.0, 1.0)
    return out.astype(np.float32, copy=False)


def resolve_params(preset: dict | None) -> dict:
    """The full parameter set a preset means (no rounding: the headless path never did)."""
    p = dict(preset or {})
    mode = (p.get("mode") or "star").lower()
    if mode not in ("manual", "auto"):
        mode = "star"
    return dict(
        mode=mode,
        auto_sigma=bool(p.get("auto_sigma", True)),
        threshold=float(p.get("threshold", 50.0)),
        auto_sigma_min_stars=int(p.get("auto_sigma_min_stars", DEFAULT_AUTO_SIGMA_MIN_STARS)),
        use_color_matrix=bool(p.get("use_color_matrix", False)),
        matrix_strength=float(p.get("matrix_strength", 0.70)),
        r_gain=float(p.get("r_gain", 1.0)),
        g_gain=float(p.get("g_gain", 1.0)),
        b_gain=float(p.get("b_gain", 1.0)),
    )


def core(image: np.ndarray, preset: dict, tc: ToolContext) -> np.ndarray:
    from setiastro.saspro.imageops.starbasedwhitebalance import apply_star_based_white_balance
    p = resolve_params(preset)
    mode = p["mode"]

    base = np.asarray(image).astype(np.float32, copy=False)
    if base.ndim != 3 or base.shape[2] != 3:
        raise ValueError("White Balance requires an RGB image.")

    base_n = _to_float01(base)
    # What the console is told after the commit (values the run already has).
    desc: dict = {"mode": mode}
    tc.info["desc"] = desc
    tc.info["fallback"] = None

    try:
        if mode == "manual":
            r, g, b = p["r_gain"], p["g_gain"], p["b_gain"]
            out = apply_manual_white_balance(base_n, r, g, b)
            desc["gains"] = (r, g, b)

        elif mode == "auto":
            desc["auto_info"] = {}
            out = apply_auto_white_balance(base_n, desc["auto_info"])

        else:  # "star"
            def _capture_sigma(sig):
                desc["sigma"] = float(sig)

            # return_star_colors only adds the star samples the call takes
            # anyway to its return value (for the console's gain line).
            out, _count, _overlay, _raw, _after = apply_star_based_white_balance(
                base_n,
                threshold=p["threshold"],
                autostretch=False,
                with_overlay=False,
                reuse_cached_sources=bool(tc.settings.get("reuse_cached_sources", False)),
                return_star_colors=True,
                use_color_matrix=p["use_color_matrix"],
                matrix_strength=p["matrix_strength"],
                auto_sigma=p["auto_sigma"],
                auto_sigma_min_stars=p["auto_sigma_min_stars"],
                on_sigma_resolved=_capture_sigma,
            )
            desc.update(auto_sigma=p["auto_sigma"], star_count=_count, raw=_raw, after=_after)
    except Exception as e:
        # Fallback: if SEP missing or star detection fails, try Auto WB --
        # and say so, in the console and in the edit's metadata, rather than
        # hand back a gray-world balance labelled as a star-based one.
        if mode == "star" and not tc.settings.get("no_fallback", False):
            try:
                desc.clear()
                desc.update(mode="auto", auto_info={})
                out = apply_auto_white_balance(base_n, desc["auto_info"])
            except Exception:
                raise e
            note = f"star-based balance failed ({e}); gray-world auto used instead"
            print(f"[White Balance] {note}")
            tc.info["fallback"] = note
            tc.info["undo_name"] = "White Balance (gray-world fallback)"
        else:
            raise
    return out


core.resolve_params = resolve_params


def step_name(p: dict, masked: bool) -> str:
    return "White Balance"


def edit_metadata(p: dict, masked: bool, out, tc=None) -> dict:
    note = (tc.info.get("fallback") if tc is not None else None)
    if not note:
        return {}
    # the undo step carries the fallback label; the metadata keeps the plain name
    return {"white_balance_fallback": note, "step_name": "White Balance"}


def describe(p: dict, tc: ToolContext, masked: bool) -> None:
    """Process-console lines for one Apply (the console lives with the dialog module)."""
    from setiastro.saspro.console_lines import _describe_wb
    d = dict(tc.info.get("desc", {}))
    _describe_wb(d.pop("mode", p.get("mode", "star")), resolve_params(p), masked=masked,
                 fallback=tc.info.get("fallback"), **d)


def _run(doc, p, ctx) -> None:
    """Command-line entry: colour check, and the fallback reported as a warning."""
    import numpy as _np
    a = _np.asarray(doc.image)
    if not (a.ndim == 3 and a.shape[2] >= 3):
        raise ToolFailed("White Balance needs a colour image; this one is mono")
    doc.metadata.pop("white_balance_fallback", None)
    from setiastro.saspro.ops.apply_result import run_core_on_document
    from setiastro.saspro.ops.tool_registry import context_from_legacy
    run_core_on_document(SPEC, doc, p, context_from_legacy(ctx), main=getattr(ctx, "main", None))
    note = (doc.metadata or {}).pop("white_balance_fallback", None)
    if note:
        ctx.warn(f"White Balance: {note}")


SPEC = DECL.bind(core=core, step_name=step_name, describe=describe, edit_metadata=edit_metadata, run=_run)
