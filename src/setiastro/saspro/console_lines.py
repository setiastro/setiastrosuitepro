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

import numpy as np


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


def _describe_abe(info: dict, bg, job: dict, masked: bool) -> None:
    """Write a committed ABE run to the process console: the model, the
    correction formula with its numbers, samples, fit residuals, and the
    model's range per channel. `info` is what abe_run / the multiscale stage
    filled in; `bg` the linear background model. Never raises."""
    try:
        p = job.get("abe", {})
        mono = bool(info.get("mono", False))
        names = ["L"] if mono else ["R", "G", "B"]
        deg = int(info.get("degree", p.get("degree", 0)))
        use_rbf = bool(info.get("use_rbf", p.get("use_rbf", False)))
        lines = []
        model = []
        if deg > 0:
            model.append(f"degree-{deg} polynomial ({int(info.get('poly_terms', 0))} terms)")
        if use_rbf:
            model.append(f"RBF (multiquadric, smoothing {float(info.get('rbf_smooth', 0.0)):.3f}·N)")
        fit = f"fitted on a 1/{int(info.get('downsample', 1))}-size copy"
        if info.get("prestretch"):
            fit += ", unlinked stretch to median 0.25 for the fit, then back to linear"
        lines.append("BG = " + (" + ".join(model) if model else "0 (no model stage on)") + ", " + fit)
        med = info.get("median")
        if info.get("correction_mode") == "divide":
            lines.append("x' = (x / (BG / med BG)) · k,  med BG = "
                         f"{float(info.get('bg_median', 0.0)):.5f},  k = {float(info.get('rescale', 1.0)):.5f}"
                         + (f" keeps the median at {float(med):.5f}" if med is not None else ""))
        else:
            lines.append(f"x' = x − BG + c,  c = med x − med(x − BG) = {float(info.get('offset', 0.0)):+.5f}"
                         + (f" (median kept at {float(med):.5f})" if med is not None else ""))
        tail = []
        if float(info.get("lift", 0.0)) > 0.0:
            tail.append(f"lifted +{float(info['lift']):.5f} so the minimum is 0")
        if "compress" in info:
            tail.append(f"scaled ×{float(info['compress']):.5f} about the median "
                        f"so the maximum ({float(info.get('compress_max', 0.0)):.5f}) lands on 1")
        if tail:
            lines.append("then " + "; ".join(tail))
        if deg > 0 or use_rbf:
            n_poly = info.get("poly_points")
            smp = info.get("poly_sampler") or {}
            if info.get("poly_manual"):
                s = f"samples: {int(n_poly or 0):,} manual points"
                given = info.get("manual_given")
                if given is not None and int(given) != int(n_poly or 0):
                    s += f" ({int(given) - int(n_poly or 0):,} of {int(given):,} fell in an exclusion)"
            elif n_poly is not None and smp:
                s = (f"samples: {int(n_poly):,} from {int(smp.get('cells', 0)):,} grid cells "
                     f"({int(smp.get('excluded', 0)):,} inside exclusions, "
                     f"{int(smp.get('merged', 0)):,} merged or dropped"
                     + (", coarse-grid fallback" if smp.get("fallback") else "") + ")")
            elif n_poly is not None:
                s = f"samples: {int(n_poly):,}"
            else:
                s = "samples:"
            s += f", median of a {int(info.get('patch_size', 0))} px patch each"
            if use_rbf and info.get("rbf_points") is not None:
                s += f"; RBF {int(info['rbf_points']):,} points"
            lines.append(s)
            res = []
            for key, label in (("poly_rms", "polynomial"), ("rbf_rms", "RBF")):
                v = info.get(key)
                if v:
                    vals = v[:1] if mono else v[:3]
                    res.append(label + " " + "  ".join(f"{n} {float(x):.5f}" for n, x in zip(names, vals)))
            if res:
                lines.append("fit RMS at the samples" + (" (stretched units)" if info.get("prestretch") else "")
                             + ": " + ";  ".join(res))
        if bg is not None:
            b = np.asarray(bg)
            # The model is smooth: an 8 px grid plus the last row and column
            # (where a gradient peaks) gives its range without a full pass.
            rows = np.unique(np.r_[0:b.shape[0]:8, b.shape[0] - 1])
            cols = np.unique(np.r_[0:b.shape[1]:8, b.shape[1] - 1])
            bs = b[np.ix_(rows, cols)]
            for c, nm in enumerate(names):
                plane = bs if bs.ndim == 2 else bs[..., c]
                lo, hi = float(np.nanmin(plane)), float(np.nanmax(plane))
                lines.append(f"{nm}: BG {lo:.5f} … {hi:.5f}   (gradient removed {hi - lo:.5f})")
        ms = info.get("ms")
        if info.get("ms_failed"):
            lines.append(f"multiscale stage failed ({info['ms_failed']}); the result above was kept")
        elif ms and "mean_abs_delta" in ms:
            lo_b, hi_b = ms.get("band_lo"), ms.get("band_hi")
            band = f"layer {lo_b}" if lo_b == hi_b else f"layers {lo_b}–{hi_b}"
            lines.append(f"multiscale: x' = x / g, median re-anchored per channel;  g = exp(Σ {band}"
                         + (" + residual" if ms.get("residual") else "")
                         + " of an à trous decomposition of log x, base σ "
                         f"{float(ms.get('base_sigma', 1.0)):g} px), smoothed σ {float(ms.get('smooth', 0.0)):g} px")
            k = float(ms.get("protect_k", 0.0))
            prot = ("protection off" if not np.isfinite(k) else
                    f"protection above median + {k:g}σ (σ = 1.4826·MAD), grow "
                    f"{int(ms.get('protect_grow', 0))} px, blur {float(ms.get('sig_blur', 0.0)):g} px")
            if "protected" in ms:
                prot += f" ({100.0 * float(ms['protected']):.1f} % of pixels protected)"
            lines.append(f"strength {float(ms.get('strength', 1.0)):.2f} · {prot} · estimated on the "
                         f"{ms.get('estimate', 'corrected')} image"
                         + (" (per channel)" if ms.get("per_channel") else " (luminance)"))
            gr = ms.get("grad_range") or []
            gnames = names if (ms.get("per_channel") and len(gr) == len(names)) else ["g"]
            lines.append("g range " + "   ".join(
                f"{n} {lo:.4f} … {hi:.4f}" for n, (lo, hi) in zip(gnames, gr))
                + f"   ·  mean |Δx| {float(ms['mean_abs_delta']):.5f}")
        if masked:
            lines.append("blended through the active mask: m·x' + (1 − m)·x")
        detail(*lines)
    except Exception:
        pass


def _describe_bn(info: dict, how: str, masked: bool) -> None:
    """Write what a committed neutralization computed to the process console.
    `info` is what background_neutralize_rgb(..., info=) filled; `how` says
    where the sample box came from. Never raises."""
    try:
        x, y, w, h = info["rect"]
        ped = info.get("pedestal")
        med = info["box_median"]
        g = info["gain"]
        t = float(info["target"])
        lines = []
        if info.get("pedestal_removed", True) and ped is not None:
            lines.append("x₁ = clip(x − min_c)   then   x' = clip(1 − (1 − x₁)·g_c),"
                         "   g_c = (1 − t)/(1 − m_c),  t = mean(m_R, m_G, m_B)")
        else:
            lines.append("x' = clip(1 − (1 − x)·g_c),   g_c = (1 − t)/(1 − m_c),"
                         "  t = mean(m_R, m_G, m_B)")
        lines.append(f"sample box {w:,}×{h:,} px at x={x:,}, y={y:,} ({how});"
                     f"  m_c = box median after pedestal removal")
        for c, nm in enumerate("RGB"):
            s = f"{nm}: "
            if ped is not None:
                s += f"pedestal {float(ped[c]):.5f}   "
            s += f"m = {float(med[c]):.5f}   g = {float(g[c]):.5f}"
            lines.append(s)
        after = [1.0 - (1.0 - float(med[c])) * float(g[c]) for c in range(3)]
        if all(abs(a - t) < 1e-6 for a in after):
            s = f"box sky median → t = {t:.5f} in all three channels"
        else:   # a gain hit its 0..10 cap
            s = ("box sky median → " + "  ".join(
                f"{nm} {a:.5f}" for nm, a in zip("RGB", after)) + f"  (target {t:.5f})")
        detail_tail = "; blended through the active mask" if masked else ""
        lines.append(s + detail_tail)
        detail(*lines)
    except Exception:
        pass
