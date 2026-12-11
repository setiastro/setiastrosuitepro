# saspro/console_lines.py
"""
The process-console lines of the migrated tools, without Qt.

Every `_describe_*` here only formats numbers a tool already computed and hands
the text to `detail`, which writes it to the process console when the GUI has
one and does nothing otherwise (headless runs, the command line, scripts).
The tool dialogs re-import these names, so the old import paths keep working.
Nothing in this module imports PyQt.

A tool's commit adds its own `_describe_*` helpers below (moved out of its dialog module).
"""
from __future__ import annotations

import sys


def detail(*lines) -> None:
    """process_console.detail when the GUI has loaded the console; otherwise a no-op."""
    pc = sys.modules.get("setiastro.saspro.process_console")
    if pc is None:
        return
    pc.detail(*lines)


def _describe_stat_stretch(p: dict, calls, is_mono: bool, masked: bool) -> None:
    """Process-console lines for one Apply (never called from a preview)."""
    try:
        T = float(p["target_median"])
        sig = float(p["blackpoint_sigma"])
        luma = (not is_mono) and bool(p["luma_only"])
        lines = ["x' = MTF(m, max((x − bp)/(1 − bp), 0)),  m puts the median on T: MTF(m, M) = T,"
                 "  M = (med − bp)/(1 − bp)"]
        if p["no_black_clip"]:
            bp_rule = "bp = min(x)  (black clipping off)"
        else:
            bp_rule = (f"bp = max(min(x), med − {sig:.2f}·σ),  σ = 1.4826·MAD of the lower half"
                       " (≤ 400k-px sample)")
        mode = ("mono" if is_mono else
                f"luminance only ({p['luma_mode']}), blend {float(p['luma_blend']):.2f}" if luma else
                "linked" if p["linked"] else "unlinked")
        lines.append(f"T = {T:.5f} · {mode} · {bp_rule}")

        def _m(M):
            den = M * (2.0 * T - 1.0) - T
            return M * (T - 1.0) / den if (0.0 < M < 1.0 and abs(den) > 1e-12) else float("nan")

        def _fmt(lbl, bp, den, M):
            med = M * den + bp
            return f"{lbl}bp = {bp:.5f}   med = {med:.5f}   M = {M:.5f}   m = {_m(M):.6f}"

        for name, bp, den, M in calls:
            if name == "numba_color_unlinked_from_img" and bp.size >= 3:
                for c, lbl in enumerate("RGB"):
                    lines.append(_fmt(f"{lbl}: ", float(bp[c]), float(den[c]), float(M[c])))
            elif name == "numba_color_linked_from_img":
                lbl = "linked RGB part (× 1 − blend): " if luma else "RGB: "
                lines.append(_fmt(lbl, float(bp[0]), float(den[0]), float(M[0])))
            else:
                lbl = "luminance part (× blend), on L: " if luma else "L: "
                lines.append(_fmt(lbl, float(bp[0]), float(den[0]), float(M[0])))
        if luma and float(p["luma_blend"]) > 0.0:
            lines.append("luminance part to colour: RGB' = RGB × L'/L, scaled down where a channel > 1;"
                         "  out = (1 − blend)·linked + blend·luminance")
        if p["apply_curves"] and float(p["curves_boost"]) > 0.0:
            from setiastro.saspro.imageops.stretch import _calculate_curve_points
            xs, ys = _calculate_curve_points(T, float(p["curves_boost"]))
            pts = "  ".join(f"({float(x):.4f}, {float(y):.4f})" for x, y in zip(xs, ys))
            lines.append(f"curves, boost {float(p['curves_boost']):.2f}: piecewise linear through {pts}"
                         + ("   (on L and again on RGB)" if luma else ""))
        if p["hdr_compress"] and float(p["hdr_amount"]) > 0.0:
            a = min(max(float(p["hdr_amount"]), 0.0), 1.0)
            k = min(max(float(p["hdr_knee"]), 0.0), 0.99)
            lines.append(f"HDR above knee {k:.2f}: y' = {k:.2f} + {1.0 - k:.2f}·H((y − {k:.2f})/{1.0 - k:.2f}),"
                         f"  H = cubic Hermite, end slopes 1 and {1.0 + 4.0 * a:.2f}"
                         + ("" if is_mono else ";  on Rec.709 luminance, RGB rescaled to it"))
        if p["normalize"]:
            lines.append("normalize: x' ÷ max(x')")
        if masked:
            lines.append("mask: out = m·x' + (1 − m)·x")
        detail(*lines)
    except Exception:
        pass


def _describe_halo(level: int, linear: bool, shape, masked: bool) -> None:
    """Process-console lines for a committed Halo-B-Gon (never the preview).
    Transcribes _halo_prep / _halo_u8; reads no pixels."""
    try:
        lvl = max(0, min(3, int(level)))
        s = float(lvl) * 0.33
        g = [1.2, 1.5, 1.8, 2.2][lvl]
        name = ["Extra Low", "Low", "Medium", "High"][lvl]
        mono = len(shape) == 2 or (len(shape) == 3 and shape[2] == 1)
        w_line = ("w = x^(1/5)   (Linear on; x clipped to [0, 1]; the result stays in this domain)"
                  if linear else "w = x   (x clipped to [0, 1])")
        luma = "L = w/255 (SASv2 scale)" if mono else "L = luma(w)/255 (Rec. 601 luma, SASv2 scale)"
        lines = [
            w_line,
            f"{luma},  U = 1.66·L − 0.66·G₂(L),  M = (1 − U) − s·G₂(U)   "
            f"(G₂: Gaussian σ = 2 px)",
            "out = clip(w·M, 0, 1)^γ   (32-bit float)",
            f"level {lvl} ({name}) → s = {s:.2f}, γ = {g:g} · Linear {'on' if linear else 'off'} · "
            + ("mono" if mono else "RGB: one luma mask M on R, G, B"),
            f"L ≤ 1/255 bounds the mask to {1.0 - (1.0 + s) * 1.66 / 255.0:.5f} ≤ M ≤ "
            f"{1.0 + (1.0 + s) * 0.66 / 255.0:.5f}: the γ curve does the darkening",
        ]
        if masked:
            lines.append("active mask m:  out = out·m + x·(1 − m)")
        detail(*lines)
    except Exception:
        pass
