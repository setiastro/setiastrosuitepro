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
from typing import Dict, Optional

import numpy as np


def detail(*lines) -> None:
    """process_console.detail when the GUI has loaded the console; otherwise a no-op."""
    pc = sys.modules.get("setiastro.saspro.process_console")
    if pc is None:
        return
    pc.detail(*lines)


def _describe_stat_stretch(p: dict, calls, is_mono: bool, masked: bool, match: dict | None = None) -> None:
    """Process-console lines for one Apply (never called from a preview). `match`: the solved
    numbers when the stretch was matched to a reference (imageops/stretch_match.py)."""
    try:
        solved = bool(match) and match["mode"] == "statistics"
        if solved:
            # what really ran: the solved black point and median, without the options it ignores
            p = dict(p, target_median=match["result_median"], normalize=False, luma_only=False,
                     apply_curves=False, hdr_compress=False, no_black_clip=False)
        T = float(p["target_median"])
        sig = float(p["blackpoint_sigma"])
        luma = (not is_mono) and bool(p["luma_only"])
        lines = ["x' = MTF(m, max((x − bp)/(1 − bp), 0)),  m puts the median on T: MTF(m, M) = T,"
                 "  M = (med − bp)/(1 − bp)"]
        if solved:
            bp_rule = "T and bp solved from the reference"
        elif p["no_black_clip"]:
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
                         + ("   (luminance part: on L)" if luma else ""))
        if p["hdr_compress"] and float(p["hdr_amount"]) > 0.0:
            a = min(max(float(p["hdr_amount"]), 0.0), 1.0)
            k = min(max(float(p["hdr_knee"]), 0.0), 0.99)
            from setiastro.saspro.imageops.stretch import hdr_end_slope
            lines.append(f"HDR above knee {k:.2f}: y' = {k:.2f} + {1.0 - k:.2f}·H((y − {k:.2f})/{1.0 - k:.2f}),"
                         f"  H = cubic Hermite, end slopes 1 and {hdr_end_slope(a):.2f}"
                         + ("" if is_mono else ";  on Rec.709 luminance, RGB rescaled to it"))
        if p["normalize"]:
            lines.append("normalize: x' ÷ max(x')")
        if solved:
            lines[:0] = _match_lines(match)
        elif match:                     # the sky is moved after the stretch
            lines.extend(_match_lines(match))
        if masked:
            lines.append("mask: out = m·x' + (1 − m)·x")
        detail(*lines)
    except Exception:
        pass


def _match_lines(match: dict) -> list:
    """The console lines about what a Statistical Stretch was matched to."""
    name = {"linked": "RGB", "mono": "L"}
    x, y, w, h = match["sky_box"]
    out = [f"match {match['mode']} to '{match.get('reference', '')}':  sky box {w} × {h} px at ({x}, {y})"
           + (", dark in both pictures" if match["same_place"] else ", each picture has its own")]
    if match["mode"] == "background":
        for i, n in enumerate(match["planes"]):
            out.append(f"{name.get(n, n)}: sky S = {match['stretched_sky'][i]:.5f} after the stretch, "
                       f"R = {match['reference_sky'][i]:.5f} in the reference, {match['result_sky'][i]:.5f} in the result")
        out.append("x'' = 1 − (1 − x')·g,  g = (1 − R)/(1 − S);  where R < S, below the sky: x'' = R·(x'/S)^(g·S/R)")
        return out
    for i, n in enumerate(match["planes"]):
        out.append(f"{name.get(n, n)}: sky {match['reference_sky'][i]:.5f} in the reference, "
                   f"{match['result_sky'][i]:.5f} in the result;  strength k = {match['strength'][i]:.4g}")
    out.append("percentiles   " + "  ".join(f"p{q:g}" for q in match["percentiles"]) + "   (of local medians)")
    for i, n in enumerate(match["planes"]):
        for lbl, v in (("reference", match["reference_values"][i]), ("result", match["result_values"][i])):
            out.append(f"{name.get(n, n)} {lbl}: " + "  ".join(f"{float(a):.4f}" for a in v))
    out.append(f"{100.0 * match['black_share']:.3f} % of the values are at or below the black point (set to 1/65535); "
               f"{100.0 * match['reference_black_share']:.3f} % of the reference are black"
               + (", copied" if match["black_copied"] >= 1 else ", copied in part" if match["black_copied"] else ""))
    return out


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


def _describe_wb(mode: str, p: Dict, *, gains=None, auto_info=None, sigma=None,
                 auto_sigma=False, star_count=None, raw=None, after=None,
                 masked=False, fallback=None) -> None:
    """Write what a committed White Balance computed to the process console.
    Never raises."""
    try:
        from setiastro.saspro.imageops.starbasedwhitebalance import DEFAULT_AUTO_SIGMA_MIN_STARS
        lines = []
        if fallback:
            lines.append(str(fallback))
        if mode == "manual":
            g = [float(v) for v in gains]
            lines.append("x' = clip(x · k_c)   (manual gains)")
            lines.append(f"R ×{g[0]:.4f}   G ×{g[1]:.4f}   B ×{g[2]:.4f}")
        elif mode == "auto":
            lines.append("x' = clip(x · k_c),   k_c = mean(all) / mean_c   (gray world)")
            if auto_info:
                mu = auto_info["means"]; k = auto_info["gains"]
                for c, nm in enumerate("RGB"):
                    lines.append(f"{nm}: mean {float(mu[c]):.5f} → k = {float(k[c]):.4f}")
                lines.append(f"mean(all) = {float(auto_info['overall']):.5f}")
        else:
            use_cm = bool(p.get("use_color_matrix", False))
            lines.append("x' = clip((x_BN − p)·k_c + p),   k_c = max(s) / s_c")
            lines.append("x_BN: per-channel pedestal removed and the darkest 50×50 sky box "
                         "neutralized; p = that box's median; s = median colour of the "
                         "unclipped stars (r = 3 px circle medians)")
            if sigma is not None:
                sg = (f"σ = {float(sigma):g} (auto, picked for ≥ "
                      f"{int(p.get('auto_sigma_min_stars', DEFAULT_AUTO_SIGMA_MIN_STARS)):,} stars)"
                      if auto_sigma else f"σ = {float(sigma):g}")
            else:
                sg = "σ auto" if auto_sigma else f"σ = {float(p.get('threshold', 50.0)):g}"
            cm = (f"then 3×3 colour matrix toward the blackbody locus, strength "
                  f"{float(p.get('matrix_strength', 0.70)) * 100:.0f} %"
                  if use_cm else "colour matrix off")
            lines.append(f"{sg} · {cm}")
            if star_count is not None:
                lines.append(f"{int(star_count):,} stars sampled")
            if not use_cm and raw is not None and after is not None:
                res = _wb_star_gains(raw, after)
                if res is not None:
                    k, n = res
                    lines.append(f"gain on star signal above the sky ({n:,} stars unclipped in "
                                 f"every channel): R ×{k[0]:.4f}   G ×{k[1]:.4f}   B ×{k[2]:.4f}")
        if masked:
            lines.append("blended through the active mask")
        detail(*lines)
    except Exception:
        pass


def _wb_star_gains(raw: np.ndarray, after: np.ndarray):
    """Gain the star-based balance put on each channel's star signal above
    the sky, read off the star samples it already returns (no image pass).

    On a star clipped in no channel, each channel's whole chain (pedestal
    removal, background neutralization, the balance gain) is one increasing
    straight line, so the spread between the 25th and 75th percentile star
    scales by exactly that line's slope. Returns (gains[3], n_stars) or None
    (too few unclipped stars)."""
    raw = np.asarray(raw, dtype=np.float64)
    after = np.asarray(after, dtype=np.float64)
    if raw.ndim != 2 or raw.shape != after.shape or raw.shape[1] != 3:
        return None
    ok = (np.all(np.isfinite(raw), axis=1) & np.all(np.isfinite(after), axis=1)
          & np.all((raw > 0.005) & (raw < 0.95), axis=1)
          & np.all((after > 0.005) & (after < 0.95), axis=1))
    n = int(ok.sum())
    if n < 8:
        return None
    r = np.sort(raw[ok], axis=0)
    a = np.sort(after[ok], axis=0)
    i25, i75 = n // 4, (3 * n) // 4
    dr = r[i75] - r[i25]
    if np.any(dr <= 1e-9):
        return None
    return (a[i75] - a[i25]) / dr, n


_CHANNEL_LABELS = {"R": "Red", "G": "Green", "B": "Blue", "C": "Cyan", "M": "Magenta", "Y": "Yellow"}


def _describe_scnr(ch: str, amt: float, mode: str, preserve: bool, stats: dict,
                   masked: bool) -> None:
    """Write the SCNR that was committed to the process console. Never raises."""
    try:
        from setiastro.saspro.tool_cores.remove_green import CMY_TO_RGB as _CMY_TO_RGB
        inverted = ch in _CMY_TO_RGB
        eff = _CMY_TO_RGB.get(ch, ch)
        a, b = [n for n in "RGB" if n != eff]
        neutral = {"avg": f"({a} + {b})/2", "max": f"max({a}, {b})",
                   "min": f"min({a}, {b})"}[mode]
        lines = []
        if inverted:
            lines.append(f"{_CHANNEL_LABELS[ch]} = SCNR of {eff} on the inverted image: "
                         f"x → 1 − x, suppress {eff}, invert back")
        lines.append(f"{eff}' = {eff} − a·max(0, {eff} − n),   n = {neutral}   "
                     f"(neutral: {mode})")
        if preserve:
            lines.append("then R,G,B × s,  s = min(Y / Y', 1 / max(R', G', B')),  "
                         "Y = 0.2126 R + 0.7152 G + 0.0722 B   (lightness kept)")
        lines.append(f"a = {amt:.2f} · preserve lightness {'on' if preserve else 'off'}"
                     + (" · blended through the active mask" if masked else ""))
        n_px = int(stats.get("n_px", 0))
        if n_px > 0 and "n_above" in stats:
            n = int(stats["n_above"])
            where = f"{eff} above n" if not inverted else f"inverted {eff} above n"
            if amt > 0.0:
                lines.append(f"{n:,} pixels changed ({100.0 * n / n_px:.2f} %): {where}")
            else:
                lines.append(f"a = 0: nothing removed ({n:,} pixels had {where})")
        detail(*lines)
    except Exception:
        pass


def _describe_satchroma(mode: int, strength: float, points, lut: np.ndarray,
                        mask_name: Optional[str] = None) -> None:
    """Process-console lines for one Apply (never called from a preview)."""
    try:
        if int(mode) == 0:
            lines = ["HSV: S' = clamp(S × k(H), 0, 1),   V and H kept"]
        else:
            lines = ["Lab: (a*, b*)' = k(h) × (a*, b*),   h = atan2(b*, a*) / 2π,   L* kept"]
        lines.append(f"k(h) = clamp(PCHIP through the hue points × {float(strength):.2f}, 0, 3)")
        pts = ", ".join(f"{float(x):.3f}→{float(y):.2f}" for x, y in points)
        lines.append(f"{len(points)} hue points: {pts}")
        n = len(lut) - 1
        if int(mode) == 0:
            hues = (("R", 0.0), ("Y", 1 / 6), ("G", 2 / 6), ("C", 3 / 6), ("B", 4 / 6), ("M", 5 / 6))
        else:   # Lab hue angles are not the HSV primaries: name them by angle
            hues = tuple((f"{60 * i}°", i / 6) for i in range(6))
        lines.append("k at   " + "   ".join(f"{nm} {float(lut[int(h * n)]):.3f}" for nm, h in hues))
        if mask_name:
            lines.append(f"mask '{mask_name}': out = m·out + (1 − m)·x")
        detail(*lines)
    except Exception:
        pass


def _describe_clahe(hw: tuple, is_rgb: bool, clip: float, grid: tuple, precision: int,
                    blend: float, mask_name: str | None = None, tile_px: int | None = None) -> None:
    """Process-console lines for one Apply (never called from a preview). The
    tile geometry and per-bin cap are worked out exactly as the core does."""
    try:
        from setiastro.saspro.tool_cores.clahe import _clahe16_cap
        H, W = int(hw[0]), int(hw[1])
        nx, ny = int(grid[0]), int(grid[1])
        if W % nx or H % ny:     # cv2's reflect padding (a whole tile on an axis that divides)
            Hp, Wp = H + ny - H % ny, W + nx - W % nx
        else:
            Hp, Wp = H, W
        th, tw = Hp // ny, Wp // nx
        cap = _clahe16_cap(clip, th * tw)
        plane = "L* (Lab; a*, b* kept)" if is_rgb else "the mono plane"
        prec = ("16-bit: LUTs read linearly between the 256 levels"
                if int(precision) >= 16 else "8-bit: cv2 CLAHE, 256 output levels")
        lines = [f"CLAHE on {plane}: per tile a 256-bin histogram, bins capped, excess spread "
                 "evenly, CDF → LUT; each pixel blends its 4 nearest tile LUTs bilinearly",
                 f"{nx}×{ny} tiles of {tw}×{th} px"
                 + (f" (tile size {int(tile_px)} px requested)" if tile_px else "")
                 + (f", image padded to {Wp}×{Hp}" if (Hp, Wp) != (H, W) else "")
                 + "   ·   " + prec,
                 (f"clip limit {float(clip):.2f} → cap = int({float(clip):.2f} × {th * tw:,} / 256) = {cap:,} counts per bin"
                  if cap > 0 else "clip limit 0: no clipping (plain adaptive equalization)")]
        b = float(blend)
        if b < 1.0:
            lines.append(f"blend: out = {1.0 - b:.2f}·x + {b:.2f}·CLAHE(x)")
        if mask_name:
            lines.append(f"mask '{mask_name}': out = m·out + (1 − m)·x")
        detail(*lines)
    except Exception:
        pass


def _describe_texture_clarity(params: dict, is_rgb: bool, info: dict | None,
                              mask_name: str | None = None) -> None:
    """Process-console lines for one Apply (never called from a preview)."""
    try:
        p = {k: float(v) for k, v in params.items()}
        lines = [("on L = 0.2126 R + 0.7152 G + 0.0722 B, back to colour as RGB' = RGB × L'/L"
                  if is_rgb else "on the mono plane") + ";  stages in this order:"]
        if abs(p["t_amt"]) >= 0.001:
            r = p["t_rad"]
            k1 = int(2 * round(3 * r) + 1) | 1
            k2 = int(2 * round(3 * 2 * r) + 1) | 1
            lines.append(f"texture (DoG): x' = x + 2·{p['t_amt']:.2f}·(G_σ1(x) − G_σ2(x)),"
                         f"   σ1 = {r:.1f}, σ2 = {2 * r:.1f} px (kernels {k1}, {k2})")
        if abs(p["u_amt"]) >= 0.001:
            s = (f"unsharp: x' = x + {p['u_amt']:.2f}·w·(x − G_σ(x)),   σ = {p['u_rad']:.1f} px")
            if p["u_thr"] > 0.0:
                s += f",   w = clamp((|x − G_σ(x)| − {p['u_thr']:.3f}) / {p['u_thr']:.3f}, 0, 1)"
            else:
                s += ",   w = 1"
            lines.append(s)
        if abs(p["c_amt"]) >= 0.001:
            ss = p["c_rad"] * 10.0
            run = ""
            if ss > 10.0:
                sc = max(0.1, min(5.0 / ss, 1.0))
                run = f"; computed at {sc:.3f}× size"
            ms = p["mask_str"]
            lines.append(f"clarity: x' = x + {p['c_amt']:.2f}·(x − B(x))·M(x),   B = bilateral "
                         f"(d 9, σ_color 0.1, σ_space {ss:.1f} px{run})")
            lines.append(f"   M(x) = {ms:.2f}·clamp(1 − 4(x − 0.5)², 0, 1) + {1.0 - ms:.2f}   (midtone weight)")
        dh = p["dh_amt"]
        if dh >= 0.001:
            inf = info or {}
            floor, ped = inf.get("haze_floor"), inf.get("pedestal")
            if floor is not None and ped is not None and ped > 1e-6:
                w = inf.get("toe", (0.25 * ped,))[0]
                lines.append(f"dehaze: h = {min(1.0, dh):.2f} × P10(x > 0) = {min(1.0, dh):.2f} × {floor:.5f}"
                             f" = {ped:.5f};   x' = (w·softplus((x − h)/w) − s0) / (s1 − s0),  w = h/4 = {w:.5f}")
                if is_rgb:
                    k = 0.30 * min(1.0, dh)
                    lines.append(f"   colour: RGB' = {1.0 + k:.2f}·RGB·L'/L − {k:.2f}·L'   (+{100 * k:.0f} % chroma)")
            elif floor is not None:
                lines.append(f"dehaze: haze floor P10(x > 0) = {floor:.5f} → pedestal {ped:.2e}: nothing to remove")
        if len(lines) == 1:
            lines.append("all amounts are 0: the image is unchanged")
        if mask_name:
            lines.append(f"mask '{mask_name}': out = m·out + (1 − m)·x")
        detail(*lines)
    except Exception:
        pass


def _describe_morphology(operation: str, kernel_size: int, iterations: int,
                         shape, masked: bool) -> None:
    """Process-console lines for a committed Morphology (never the preview).
    Transcribes _morph_op: cv2 erode/dilate/morphologyEx on float32 with an
    elliptical structuring element; even kernels are bumped to odd."""
    try:
        import cv2
        k = int(kernel_size)
        if k % 2 == 0:
            k += 1
        n = int(iterations)
        npx = int(cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)).sum())
        op = str(operation).lower()
        formula = {
            "erosion":  "x' = x ⊖ B, n times:  x'(p) = min of x over B centred on p",
            "dilation": "x' = x ⊕ B, n times:  x'(p) = max of x over B centred on p",
            "opening":  "x' = (x ⊖ B ×n) ⊕ B ×n:  n erosions (min over B), then n dilations (max over B)",
            "closing":  "x' = (x ⊕ B ×n) ⊖ B ×n:  n dilations (max over B), then n erosions (min over B)",
        }.get(op, f"x' = {op}(x, B), n times")
        mono = len(shape) == 2 or (len(shape) == 3 and shape[2] == 1)
        chans = "mono" if mono else "per channel R, G, B"
        r = (k - 1) // 2
        lines = [
            formula,
            f"B = {k}×{k} ellipse ({npx} px)   n = {n}   {chans}   x clipped to [0, 1], 32-bit float, "
            f"edges ignored",
            f"reach per side: n·(k − 1)/2 = {n * r} px (≈ one pass of a {n * (k - 1) + 1} px ellipse)",
        ]
        if masked:
            lines.append("active mask m:  out = x·(1 − m) + x'·m")
        detail(*lines)
    except Exception:
        pass


def _describe_wavescale_hdr(info: dict | None, amount: float, was_mono: bool) -> None:
    """Process-console lines for an applied WaveScale HDR. `info` is the stats
    dict the preview run filled (compute_wavescale_hdr + HDRWorker); this only
    formats it, never touches pixels."""
    try:
        if not info or "n_scales" not in info:
            return
        n = int(info["n_scales"])
        k = float(info["compression"])
        gm = float(info["mask_gamma"])
        dec = float(info.get("decay", 0.5))
        sub = "₀₁₂₃₄₅₆₇₈₉"
        ws = "".join(sub[int(c)] for c in str(n - 1))
        gains = ", ".join(f"w{sub[i] if i < 10 else i} ×{2.0 * (1.0 + (k - 1.0) * dec ** i):.4g}"
                          for i in range(n))
        lines = [
            f"L = L* of CIELAB (linear sRGB, D65){'; mono taken as grey RGB' if was_mono else ''};  "
            f"{n} à trous B3-spline scales w₀…w{ws} + residual c",
            f"M = clip(L/100, 0, 1)^γ;   w_i ← 2·w_i·(1 + (k − 1)·M·{dec:g}^i);   L' = c + Σ w_i",
            f"n = {n} · k (compression) = {k:.2f} · mask γ = {gm:.2f} · Amount {float(amount):.2f}",
            f"scale gains at M = 1: {gains}  (×2 at M = 0)",
        ]
        if "med0" in info:
            lines.append(f"midtones: L' ← clip(L'·med(L)/med(L'), 0, 100):  med(L) = {info['med0']:.4f}, "
                         f"med(L') = {info['med1']:.4f} → × {info['ratio']:.5f}")
            nl, npx = int(info.get("n_limited", 0)), max(1, int(info.get("n_px", 1)))
            lines.append(f"headroom limiter, L' ← L + g·(L' − L) (g ≤ 1, 4 px gain map) where L' would "
                         f"leave the gamut: {nl:,} px re-converted ({100.0 * nl / npx:.2f} %)")
            if info.get("dim_auto", True):
                lines.append(f"rgb = Lab→RGB(L', a, b)^γd,  γd = 1 + 0.2·n = {info['dim_gamma']:.2f}")
            else:
                lines.append(f"rgb = Lab→RGB(L', a, b)^γd,  γd = {info['dim_gamma']:.2f} (Dimming set by hand; "
                             f"Auto would be {1.0 + 0.2 * n:.2f})")
        if info.get("has_doc_mask"):
            lines.append("out = x·(1 − M·m) + rgb·M·m   (m: active mask)")
        else:
            lines.append("out = x·(1 − M) + rgb·M")
        if float(amount) < 1.0:
            lines.append(f"Amount a = {float(amount):.2f}:  out ← (1 − a)·x + a·out")
        if was_mono:
            lines.append("mono: out = mean(R, G, B), clipped to [0, 1]")
        detail(*lines)
    except Exception:
        pass


def _describe_dse(info: dict | None, amount: float, was_mono: bool,
                  decay_rate: float = 0.5) -> None:
    """Process-console lines for an applied Dark Enhancer (the dialog's RGB/Lab
    path of compute_wavescale_dse). `info` is what the preview run recorded
    (DSEWorker); this only formats it, never touches pixels."""
    try:
        if not info or "n_scales" not in info:
            return
        n = int(info["n_scales"])
        b = float(info["boost"])
        gm = float(info["mask_gamma"])
        its = int(info["iterations"])
        sub = "₀₁₂₃₄₅₆₇₈₉"

        def w(i):
            return "w" + "".join(sub[int(c)] for c in str(i))
        # _darkness_mask_base reads planes[1:4] of a min(n, 4)-scale decomposition
        m = min(n, 4)
        sel = [w(i) for i in range(1, m)] + (["c"] if m < 4 else [])
        neg = ", ".join(f"max(−{s}, 0)" for s in sel)
        gains = ", ".join(f"{w(i)} ×{1.0 + (b - 1.0) * decay_rate ** i:.4g}" for i in range(1, n))
        lines = [
            f"L = L* of CIELAB (linear sRGB, D65){'; mono taken as grey RGB' if was_mono else ''};  "
            f"{n} à trous B3-spline scales {w(0)}…{w(n - 1)} + residual c",
            f"D = S(G₃(N^γ)),  N = mean({neg}) / max  (on L/100),  S(g) = clip(1.5g − 0.5g², 0, 1),  "
            f"G₃: Gaussian σ = 3 px",
            f"{w(1)}…{w(n - 1)}: w ← w − max(−w, 0)·D·(b − 1)·{decay_rate:g}^i  ({w(0)} untouched);  "
            f"L ← clip(c + Σ w, 0, 100);  out = Lab→RGB(L, a, b)",
            f"n = {n} · boost b = {b:.2f} · mask γ = {gm:.2f} · {its} iteration{'s' if its != 1 else ''} "
            f"(D rebuilt from the new L each pass) · Amount {float(amount):.2f}",
            f"dark (negative) coefficients × (1 + (b − 1)·{decay_rate:g}^i·D), at D = 1: {gains}",
            f"darkness mask D (last pass{' × active mask' if info.get('masked') else ''}): "
            f"mean ≈ {float(info.get('mask_mean', float('nan'))):.5f}",
        ]
        if info.get("masked"):
            lines.append("active mask m:  D ← D·m, then out = x·(1 − m) + out·m")
        if float(amount) < 1.0:
            lines.append(f"Amount a = {float(amount):.2f}:  out ← (1 − a)·x + a·out")
        if was_mono:
            lines.append("mono: out = mean(R, G, B), clipped to [0, 1]")
        detail(*lines)
    except Exception:
        pass


def _describe_banding(p: dict, offsets: np.ndarray, mono: bool, masked: bool) -> None:
    """Write the committed correction to the process console: the formula and,
    per channel, the size of the row (column) offsets it added. Reads only the
    (C, N) offsets. Never raises."""
    try:
        vert = p["direction"] == "vertical"
        line = "column" if vert else "row"
        a = float(p["amount"])
        lines = [f"x' = clip(x + a·(med_c − med_{line}))   per {line}, per channel"]
        if p["protect_highlights"]:
            lines.append(f"med_{line} over pixels ≤ med_c + σ·1.4826·mean|x − med_c|"
                         f"  (σ = {float(p['sigma']):.2f}; stars and bright nebula left out)")
        lines.append(f"{p['direction']} · a = {a:.2f} · highlight protection "
                     f"{'on' if p['protect_highlights'] else 'off'}"
                     + (" · blended through the active mask" if masked else ""))
        off = np.asarray(offsets, dtype=np.float64) * a
        names = ["L"] if mono else list("RGB")[:off.shape[0]]
        for c, nm in enumerate(names):
            o = off[c]
            if o.size == 0:
                continue
            rms = float(np.sqrt(np.mean(o * o)))
            lines.append(f"{nm}: {o.size:,} {line}s   shift RMS {rms:.5f}   "
                         f"range {float(o.min()):+.5f} … {float(o.max()):+.5f}")
        detail(*lines)
    except Exception:
        pass
