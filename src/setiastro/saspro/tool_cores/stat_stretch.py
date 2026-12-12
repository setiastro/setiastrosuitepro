# src/setiastro/saspro/tool_cores/stat_stretch.py
"""
Statistical Stretch as a function: float image in, float image out.

The dialog (stat_stretch.py), the command line, shortcuts and drops all end up
here; none of them carries a copy of the math. Needs no widget and no
QApplication.
"""
from __future__ import annotations

import numpy as np

from setiastro.saspro.ops.tool_registry import Param, ToolContext, ToolSpec, register

from setiastro.saspro.tool_specs.stat_stretch import DECL, PARAMS   # noqa: E402  (the declaration; no heavy imports)


def _clamp(v: float, lo: float, hi: float) -> float:
    return min(max(v, lo), hi)


def resolve_params(preset: dict | None) -> dict:
    """
    The full parameter set a preset means: missing keys take the tool defaults,
    and values land on the grid the dialog's controls use (three decimals for
    the target, hundredths for the sliders), so a shortcut gives the same result
    whichever way it is run.

    A missing hdr_knee follows the target median as the dialog's knee does
    (target + 0.10) until the user sets it. luma_mode is stored as its canonical
    profile key; an alias resolves ("rec.709" -> rec709) and an unknown name
    falls back to rec709, as the stretch has always done.
    """
    from setiastro.saspro.luminancerecombine import canonicalize_luma_key
    p = dict(preset or {})
    g = lambda k: p.get(k, next(x.default for x in PARAMS if x.key == k))   # noqa: E731
    q = lambda v, lo, hi: _clamp(round(float(v) * 100) / 100.0, lo, hi)     # noqa: E731
    target = _clamp(round(float(g("target_median")), 3), 0.001, 0.99)
    try:
        knee = float(p["hdr_knee"])
    except (KeyError, TypeError, ValueError):
        knee = _clamp(target + 0.10, 0.10, 0.95)
    return dict(
        target_median=target,
        linked=bool(g("linked")),
        normalize=bool(g("normalize")),
        apply_curves=bool(g("apply_curves")),
        curves_boost=q(g("curves_boost"), 0.0, 1.0),
        blackpoint_sigma=q(g("blackpoint_sigma"), 0.5, 10.0),
        no_black_clip=bool(g("no_black_clip")),
        hdr_compress=bool(g("hdr_compress")),
        hdr_amount=q(g("hdr_amount"), 0.0, 1.0),
        hdr_knee=q(knee, 0.10, 0.95),
        luma_only=bool(g("luma_only")),
        luma_mode=canonicalize_luma_key(g("luma_mode")),
        luma_blend=q(g("luma_blend"), 0.0, 1.0),
    )


def stat_stretch_array(img: np.ndarray, p: dict, info: dict | None = None) -> np.ndarray:
    """Stretch a float image with a fully resolved parameter dict."""
    from setiastro.saspro.imageops.stretch import stretch_color_image, stretch_mono_image
    is_mono = img.ndim == 2 or (img.ndim == 3 and img.shape[2] == 1)
    common = dict(
        target_median=p["target_median"], normalize=p["normalize"],
        apply_curves=p["apply_curves"], curves_boost=p["curves_boost"],
        blackpoint_sigma=p["blackpoint_sigma"], no_black_clip=p["no_black_clip"],
        hdr_compress=p["hdr_compress"], hdr_amount=p["hdr_amount"], hdr_knee=p["hdr_knee"],
        info=info,
    )
    if is_mono:
        return stretch_mono_image(img.squeeze(), **common)
    return stretch_color_image(
        img, linked=p["linked"], luma_only=p["luma_only"],
        luma_mode=p["luma_mode"], luma_blend=p["luma_blend"], **common)


def core(image: np.ndarray, preset: dict, tc: ToolContext) -> np.ndarray:
    p = resolve_params(preset)
    given = (preset or {}).get("luma_mode")
    if p["luma_only"] and given is not None and p["luma_mode"] == "rec709" \
            and str(given).strip().lower() not in ("rec709", "rec.709", "rec-709", "rgb", "k"):
        tc.warn(f"Statistical Stretch: unknown luma mode {given!r}; using rec709")
    info: dict = {}
    out = stat_stretch_array(image, p, info=info)
    tc.info["calls"] = info.get("calls", [])
    return out


core.resolve_params = resolve_params


def step_name(p: dict, masked: bool) -> str:
    p = resolve_params(p)
    parts = [f"target={p['target_median']:.2f}", "linked" if p["linked"] else "unlinked"]
    if p["normalize"]:
        parts.append("norm")
    if p["apply_curves"]:
        parts.append(f"curves={p['curves_boost']:.2f}")
    if masked:
        parts.append("masked")
    parts.append(f"bpσ={p['blackpoint_sigma']:.2f}")
    if p["hdr_compress"] and p["hdr_amount"] > 0:
        parts.append(f"hdr={p['hdr_amount']:.2f}@{p['hdr_knee']:.2f}")
    if p["luma_only"]:
        parts.append(f"luma={p['luma_mode']}")
        parts.append(f"blend={p['luma_blend']:.2f}")
    if p["no_black_clip"]:
        parts.append("no_black_clip")
    return f"Statistical Stretch ({', '.join(parts)})"


def describe(p: dict, tc: ToolContext, masked: bool) -> None:
    """Process-console lines for one Apply (the console lives with the dialog module)."""
    from setiastro.saspro.console_lines import _describe_stat_stretch
    _describe_stat_stretch(resolve_params(p), tc.info.get("calls", []), tc.is_mono, masked)


def log_line(p: dict, masked: bool) -> str:
    p = resolve_params(p)
    hdr = f", amt={round(p['hdr_amount'], 2)} knee={round(p['hdr_knee'], 2)}" if p["hdr_compress"] else ""
    cur = f", boost={round(p['curves_boost'], 2)}" if p["apply_curves"] else ""
    luma = f", mode={p['luma_mode']}" if p["luma_only"] else ""
    return ("Applied Statistical Stretch "
            f"(target={p['target_median']:.3f}, linked={p['linked']}, normalize={p['normalize']}, "
            f"bp_sigma={p['blackpoint_sigma']:.2f}, hdr={'ON' if p['hdr_compress'] else 'OFF'}{hdr}, "
            f"luma={'ON' if p['luma_only'] else 'OFF'}{luma}, "
            f"curves={'ON' if p['apply_curves'] else 'OFF'}{cur}, "
            f"mask={'ON' if masked else 'OFF'})")


SPEC = DECL.bind(core=core, step_name=step_name, describe=describe, log_line=log_line)
