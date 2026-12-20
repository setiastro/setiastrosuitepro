# src/setiastro/saspro/cosmicclarity_engines/ai5_sat_strip.py
# SetiAstro Suite Pro -- Cosmic Clarity 5: satellite trails, the removal step.
#
# Copyright (c) 2026 Franklin Marek / SetiAstro
"""
AI5 satellite trail removal, second half: the finder (ai5_satellite.py, a small network on the reduced frame) says
WHERE the trails are; this step takes their light out at full size, on the original pixels, with no second network,
no resampling and nothing invented:
  1. bands from the finder's answer (Hough segments joined when they lie on one line; near-parallel neighbours
     become one band to search in);
  2. inside a band, trails are peeled off one at a time, brightest first. Each gets its OWN line, fitted at full
     size: in windows along the band the cross profile's peak is located and a straight line is fitted through the
     peaks. The line is then FOLLOWED ACROSS THE WHOLE FRAME: a satellite crosses the frame, so the finder only has
     to find a trail somewhere, not everywhere;
  3. an ON / OFF map along the line: the trail's light per small piece, against the line's own profile. A trail can
     start or stop inside the frame (the exposure began while the satellite was crossing);
  4. inside each ON stretch, in windows of L px with half overlap: every original pixel within the strip gets its
     distance v from the line. Sky = a straight fit across the strip's two outer flanks. The trail's cross profile
     P(v) = the MEDIAN of (pixel - sky) in fine steps of v over the window: stars under the trail are thrown out by
     the median, and because the pixels sample v at every sub-pixel phase the picture is never interpolated;
  5. a BRIGHT trail is then followed inside the window (brightness and sideways shift per 4 px piece);
  6. where a bright trail was, noise-sized left-overs are brought back to the sky's level, dark ones always (nothing
     in the sky is darker than the sky), bright ones unless they are large enough to be a star.
A line that runs through a bright star and fades away from it, or leaves the frame through a bright star's halo, is
a DIFFRACTION SPIKE and is left alone (spike_guard): the second, independent guard after the finder's training.
A raw Bayer mosaic is done phase by phase, a 3-channel picture channel by channel (each colour has its own sky and
trail brightness); the line fit uses all of them in their own noise units. 0.0 = no data, never read, never written.

  run(x, answer, bayer=False)  -> (result like x, the light taken out, trails, spikes left alone, ...)
  clip_mask(shape, layers)     -> where a removed trail was brighter than 3 sigma (the stacker's trail -> 0.0 clip)

numpy and OpenCV. With numba the per-window work (pixels, sky, cross profile) is compiled and runs on a thread pool
(ai5_sat_kern.py): the same answer bit for bit, many times faster; without numba the numpy form below does it.
GENERATED from the tested removal script: change that and build this file again (the build is count-checked and
followed by an identity test on real frames).
"""

from __future__ import annotations

import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

_DBG = os.environ.get("SASPRO_AI5_SAT_DEBUG", "").strip()      # 1: the guards' and the ON map's reasoning; 2: more
_NUMPY = os.environ.get("SASPRO_AI5_SAT_NUMPY", "").strip().lower() in ("1", "true", "yes")   # the numpy form only

L = 128            # window along the trail, full-size px
BIN = 0.5          # largest step across the trail, px
FLICK = 0.115      # a bright trail's own pixel-to-pixel flicker, as a share of its light (Orion 16 sigma trail:
#                    left-over scatter 2.1 sigma where the sky has 1.0 and photon noise explains 1.3)
WIG = 0.15         # and its sideways wiggle, px (measured 0.13 rms, largest 0.43, from one 4 px piece to the next)
DEBUG = bool(_DBG)
NUMPY_ONLY = _NUMPY
_KERN = None       # the compiled window (ai5_sat_kern): None = not tried yet, False = not there, else the module
_POOL = None       # ... and the threads its windows run on
_NT = 1
_KLOCK = threading.Lock()


def _kern():
    """The compiled window, ready to call (compiled on its first use, kept on disk after that), or False: numba is
    not there or the numpy form was asked for. The numpy form gives the same answer, bit for bit, one core."""
    global _KERN, _POOL, _NT
    if _KERN is None:
        with _KLOCK:
            if _KERN is None:
                k = False
                if not NUMPY_ONLY:
                    try:
                        try:
                            from . import ai5_sat_kern as k
                        except ImportError:                     # this file loaded on its own (the build's tests)
                            import ai5_sat_kern as k
                        z = np.zeros((8, 8), np.float32); o = np.ones((2, 2))
                        k.window(z, z, o, o, True, 4.0, 4.0, 1.0, 0.0, -2.0, 2.0, 2.0, 1.0, 0.5, 4, -1, -1, 1, 0, True)
                        k.wbox(z, 4.0, 4.0, 1.0, 0.0, -2.0, 2.0, 2.0, np.zeros(4), 0.0, 1.0, 4, 1)
                        q = np.zeros(4); e = np.zeros(1)
                        k.window_peaks(z, z, o, o, 4.0, 4.0, 1.0, 0.0, -2.0, 2.0, 2.0, 1.0, 0.5, 4, q, 1)
                        k.window_model(z, z, o, o, 4.0, 4.0, 1.0, 0.0, -2.0, 2.0, 2.0, 1.0, 0.5, 4, q, 2.0, True, -1, -1, 1, 0)
                        k.core_profile(e, e, e, e, 64.0, 1.0, 0.5, 4)
                        k.strip_sums(e, e, e, e, q, q, 4, 0.0, 1.0, 2, np.zeros(0))
                        b2 = np.ones((2, 2), np.float32)
                        k.blend_prod(b2.copy(), b2, b2, z, np.float32(1.0), 0, 0)
                        k.any_pos(z, 0, 2, 0, 2)
                        k.finish_layer(z.copy(), z.copy(), z.copy(), z.copy(), 0, 2, 0, 2, b2.copy(), True)
                        k.fitp_sub(z.copy(), np.zeros((3, 2, 2), np.float32), 3, 0, 2, 0, 2)
                        k.calm_window(z, z, z, 4.0, 4.0, 1.0, 0.0, -2.0, 2.0, 0.0, 2.0, 1.0, 1.0, -1, -1, 0.1, 0.1)
                        _NT = max(1, min(16, (os.cpu_count() or 4) - 1))
                        _POOL = ThreadPoolExecutor(max_workers=_NT, thread_name_prefix="ai5sat")
                    except Exception:
                        k = False
                _KERN = k
    return _KERN


def med_sig(s):
    med = float(np.median(s))
    return med, max(1.4826 * float(np.median(np.abs(s - med))), 1e-12)


def phase_stats(x, bayer):
    """(2, 2) arrays of sky level and noise, per 2x2 phase (all four alike for a mono frame)"""
    M = np.zeros((2, 2)); S = np.zeros((2, 2))
    if not bayer:
        s = x[::7, ::7]; M[:], S[:] = med_sig(s[s != 0])
        return M, S
    for py in (0, 1):
        for px in (0, 1):
            s = x[py::2, px::2][::5, ::5]
            M[py, px], S[py, px] = med_sig(s[s != 0])
    return M, S


THICK = 25          # reduced px (about 100 px of a full-size frame): a mark thicker than this in EVERY direction is no line
ASPECT = 12.0       # a trail is a line: at least this many times longer than wide,
ASPECT_WIDE = 50.0  # and a WIDE one (over 8 px: a plane, something out of focus) crosses much of the frame: a 20 px wide,
#                     250 px long "trail" of 48 sigma was a piece of M42 (the half-trained attention variant, 12-18)


def lines_from_answer(ans, tau):
    """-> (bands: dict(c=(x, y), d=(dx, dy), u0, u1, hw) in reduced pixels, the size in reduced px of a patch
    that was left out because it is no line)"""
    m = (ans > tau).astype(np.uint8)
    # A mark that a disc of THICK px fits into is a patch, not a line, whatever the network made of it: the half-trained
    # line and attention variants (12-18 evening) answered the whole clipped core of M42, the Hough step below drew
    # twenty "lines" through that patch and the removal step took light out of the nebula (largest change 540 sigma).
    # Only the thick part is left out: a trail that runs into such a patch keeps the rest of its mark.
    thick = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (THICK, THICK)))
    thick_px = int(thick.sum())
    if thick_px:
        m = m & (cv2.dilate(thick, np.ones((5, 5), np.uint8)) == 0).astype(np.uint8)
    segs = cv2.HoughLinesP(m * 255, 1, np.pi / 720.0, threshold=18, minLineLength=18, maxLineGap=14)
    if segs is None:
        return [], thick_px
    segs = segs[:, 0, :].astype(np.float64)
    ln = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])
    ys, xs = np.nonzero(m)
    w = ans[ys, xs].astype(np.float64)
    used = np.zeros(len(xs), bool)
    out = []
    for i in np.argsort(-ln):
        x0, y0, x1, y1 = segs[i]
        d = np.array([x1 - x0, y1 - y0]) / max(ln[i], 1e-6)
        n = np.array([-d[1], d[0]])
        v = (xs - x0) * n[0] + (ys - y0) * n[1]
        sel = (np.abs(v) < 2.5) & ~used
        if int(sel.sum()) < 18:
            continue
        for _ in range(2):                                        # refit on the answer's own pixels
            px, py, pw = xs[sel], ys[sel], w[sel]
            c = np.array([np.average(px, weights=pw), np.average(py, weights=pw)])
            q = np.stack([px - c[0], py - c[1]], 1)
            cov = (q * pw[:, None]).T @ q / pw.sum()
            ev, evec = np.linalg.eigh(cov)
            d = evec[:, 1]; n = np.array([-d[1], d[0]])
            v = (xs - c[0]) * n[0] + (ys - c[1]) * n[1]
            sel = (np.abs(v) < 2.5) & ~used
            if int(sel.sum()) < 18:
                break
        if int(sel.sum()) < 18:
            continue
        if d[0] < 0 or (d[0] == 0 and d[1] < 0):
            d = -d
        u = (xs[sel] - c[0]) * d[0] + (ys[sel] - c[1]) * d[1]
        if u.max() - u.min() < 18:
            continue
        used |= sel
        out.append(dict(c=c, d=d, u0=float(u.min()), u1=float(u.max()), hw=float(np.sqrt(max(ev[0], 0.05))) * 2.0, n=int(sel.sum())))
    merged = []                                                    # near-parallel neighbours: one band to search in
    for b in sorted(out, key=lambda t: -t["n"]):
        for a in merged:
            ang = abs(np.degrees(np.arcsin(np.clip(a["d"][0] * b["d"][1] - a["d"][1] * b["d"][0], -1, 1))))
            na = np.array([-a["d"][1], a["d"][0]])
            off = float((b["c"] - a["c"]) @ na)
            if ang < 2.5 and abs(off) < 12.0:
                ub = [float((b["c"] - a["c"]) @ a["d"]) + t for t in (b["u0"], b["u1"])]
                lo, hi = min(-a["hw"], off - b["hw"]), max(a["hw"], off + b["hw"])
                shift = (lo + hi) / 2.0
                a["c"] = a["c"] + na * shift
                a["hw"] = (hi - lo) / 2.0
                a["u0"], a["u1"] = min(a["u0"], min(ub)), max(a["u1"], max(ub))
                a["n"] += b["n"]
                break
        else:
            merged.append(dict(b))
    return merged, thick_px


def box(shape, c, d, ua, ub, V):
    """the pixels around the line between ua and ub -> (ya, yb, xa, xb, yy, xx, uu, vv) or None"""
    H, W = shape
    n = np.array([-d[1], d[0]])
    cx = [c[0] + d[0] * t + n[0] * s for t in (ua, ub) for s in (-V, V)]
    cy = [c[1] + d[1] * t + n[1] * s for t in (ua, ub) for s in (-V, V)]
    xa, xb = int(max(0, np.floor(min(cx)))), int(min(W, np.ceil(max(cx)) + 1))
    ya, yb = int(max(0, np.floor(min(cy)))), int(min(H, np.ceil(max(cy)) + 1))
    if xb - xa < 4 or yb - ya < 4:
        return None
    yy = np.arange(ya, yb)[:, None]; xx = np.arange(xa, xb)[None, :]   # (rows, 1) and (1, columns): they broadcast
    uu = (xx - c[0]) * d[0] + (yy - c[1]) * d[1]
    vv = (xx - c[0]) * n[0] + (yy - c[1]) * n[1]
    return ya, yb, xa, xb, yy, xx, uu, vv


def windows(shape, c, d, u0, u1, V, hop):
    """boxes of length L along the line: yields (ua, ya, yb, xa, xb, yy, xx, uu, vv)"""
    ua = u0
    while ua < u1:
        b = box(shape, c, d, ua, ua + L, V)
        if b is not None:
            yield (ua,) + b
        ua += hop


def iv_spans(ia, ib):
    """windows that cover [ia, ib) exactly, half overlap or more -> [(ua, ub)]"""
    span = ib - ia
    if span <= L:
        starts = [ia]
    else:
        k = int(np.ceil((span - L) / (L / 2.0)))
        starts = [ia + i * (span - L) / k for i in range(k + 1)]
    return [(ua, min(ua + L, ib)) for ua in starts]


def frame_span(shape, c, d):
    """the stretch of the line that lies inside the frame, as (u_lo, u_hi)"""
    H, W = shape
    lo, hi = -np.inf, np.inf
    for p, q, m in ((c[0], d[0], W - 1.0), (c[1], d[1], H - 1.0)):
        if abs(q) < 1e-9:
            continue
        t0, t1 = sorted(((0.0 - p) / q, (m - p) / q))
        lo, hi = max(lo, t0), min(hi, t1)
    return float(lo), float(hi)


def _binned_slow(k, dz, nc, P, N):
    order = np.argsort(k, kind="stable"); ks = k[order]; ds = dz[order]
    cuts = np.searchsorted(ks, np.arange(nc + 1))
    for j in range(nc):
        a_, b_ = cuts[j], cuts[j + 1]
        if b_ - a_ >= 4:
            P[j] = np.median(ds[a_:b_]); N[j] = b_ - a_


def binned_raw(v, dz, w_in, nc, bw=BIN):
    """median of dz in nc steps of v -> (P, pixels per step); a step with fewer than four pixels is NaN, 0"""
    k = np.clip(((v + w_in) / bw).astype(np.int64), 0, nc - 1)
    P = np.full(nc, np.nan); N = np.zeros(nc)
    if dz.size and np.isnan(dz).any():                              # np.median answers NaN for a step that holds one: keep that
        _binned_slow(k, dz, nc, P, N)
    else:
        # sorted by step, then by value: a step's median is its middle value (odd count) or the mean of its two middle
        # values (even count), which is what np.median returns, bit for bit
        order = np.lexsort((dz, k)); ks = k[order]; ds = dz[order]
        cuts = np.searchsorted(ks, np.arange(nc + 1))
        cnt = np.diff(cuts); ok = cnt >= 4
        if ok.any():
            mid = cuts[:-1][ok] + cnt[ok] // 2
            hi = ds[mid]; lo = ds[mid - 1]
            P[ok] = np.where(cnt[ok] % 2 == 1, hi, (lo + hi) / 2.0); N[ok] = cnt[ok]
    return P, N


def fill_gaps(P, N, cen):
    """the steps that hold too few pixels, from their neighbours -> (P, N), or (None, None) when too many are empty"""
    good = np.isfinite(P)
    if int(good.sum()) < max(4, len(cen) // 2):
        return None, None
    return np.interp(cen, cen[good], P[good]), np.maximum(np.interp(cen, cen[good], N[good]), 1.0)


def binned(v, dz, w_in, cen, bw=BIN):
    """median of dz in steps of v -> (P with gaps filled, pixels per step) or (None, None)"""
    P, N = binned_raw(v, dz, w_in, len(cen), bw)
    return fill_gaps(P, N, cen)


def sky_removed(v, z, w_in):
    """z minus a straight fit through the two flanks; -> (dz, flank noise) or (None, None)"""
    fl = np.abs(v) > w_in
    lo, hi = fl & (v < 0), fl & (v > 0)
    if int(lo.sum()) < 20 or int(hi.sum()) < 20:
        return None, None
    ml, mh = np.median(z[lo]), np.median(z[hi])
    vl, vh = v[lo].mean(), v[hi].mean()
    dz = z - (ml + (mh - ml) * (v - vl) / (vh - vl))
    return dz, max(1.4826 * float(np.median(np.abs(dz[fl] - np.median(dz[fl])))), 1e-12)


def smooth3(P):
    return np.convolve(np.pad(P, 1, mode="edge"), [0.25, 0.5, 0.25], mode="valid")


def _window_np(res, img, M, S, unit, c, d, ua, ub, V, w_in, bw, nc, py, px, minok, minsel, want_px):
    """One window of a line's strip, in numpy: the pixels with ua <= u < ub and |v| <= V that hold data (of phase
    (py, px) when py >= 0), the sky under them (sky_removed) and the cross profile in nc steps of bw (binned_raw).
    res is read in its phase's noise units when unit, else as it is. This is the reference form of the compiled
    window (ai5_sat_kern.window): the same answer bit for bit, used when numba is not there and for a window that
    holds a NaN. -> (status, pixels of all phases, flank noise, P, N, index in the box, u, v, dz, ya, yb, xa, xb);
    status 0 good, 1 no box, 2 fewer than minok pixels, 3 fewer than minsel of this phase, 4 a flank too thin."""
    e = np.empty(0)
    b = box(img.shape, c, d, ua, ub, V)
    if b is None:
        return 1, 0, 0.0, e, e, None, e, e, e, 0, 0, 0, 0
    ya, yb, xa, xb, yy, xx, uu, vv = b
    ok = (uu >= ua) & (uu < ub) & (np.abs(vv) <= V) & (img[ya:yb, xa:xb] != 0)
    nok = int(ok.sum())
    if nok < minok:
        return 2, nok, 0.0, e, e, None, e, e, e, ya, yb, xa, xb
    sel = ok if py < 0 else ok & ((yy % 2) == py) & ((xx % 2) == px)
    if int(sel.sum()) < minsel:
        return 3, nok, 0.0, e, e, None, e, e, e, ya, yb, xa, xb
    bx = res[ya:yb, xa:xb]
    z = ((bx - M[yy % 2, xx % 2]) / S[yy % 2, xx % 2])[sel] if unit else bx[sel].astype(np.float64)
    v = vv[sel]
    dz, sfl = sky_removed(v, z, w_in)
    if dz is None:
        return 4, nok, 0.0, e, e, None, e, e, e, ya, yb, xa, xb
    P = N = e
    if nc > 0:
        inn = np.abs(v) <= w_in
        P, N = binned_raw(v[inn], dz[inn], w_in, nc, bw)
    if want_px:
        return 0, nok, sfl, P, N, np.flatnonzero(sel), uu[sel], v, dz, ya, yb, xa, xb
    return 0, nok, sfl, P, N, None, e, e, e, ya, yb, xa, xb


def _window(a):
    """one window, a = the arguments of _window_np: compiled when that is there"""
    if _KERN:
        res, img, M, S, unit, c, d, ua, ub, V, w_in, bw, nc, py, px, minok, minsel, want_px = a
        r = _KERN.window(res, img, M, S, bool(unit), float(c[0]), float(c[1]), float(d[0]), float(d[1]), float(ua), float(ub), float(V),
                         float(w_in), float(bw), int(nc), int(py), int(px), int(minok), int(minsel), bool(want_px))
        if r[0] != 5:                                               # 5: a NaN in the window, the numpy form deals with it
            return r
    return _window_np(*a)


def _wbox_np(img, c, d, ua, ub, V, gate, ua0, stp, nb, minok):
    """The blend weights of one window of the removal, over its box, in numpy (the reference form of
    ai5_sat_kern.wbox): the triangle along the line on the pixels that hold data, and the ON / OFF gate per pixel.
    -> (status, pixels, weights, gate, ya, yb, xa, xb); status 0 good, 1 no box, 2 fewer than minok pixels."""
    b = box(img.shape, c, d, ua, ub, V)
    if b is None:
        return 1, 0, None, None, 0, 0, 0, 0
    ya, yb, xa, xb, yy, xx, uu, vv = b
    ok = (uu >= ua) & (uu < ub) & (np.abs(vv) <= V) & (img[ya:yb, xa:xb] != 0)
    nok = int(ok.sum())
    if nok < minok:
        return 2, nok, None, None, ya, yb, xa, xb
    hl = (ub - ua) / 2.0
    wwin = (np.maximum(1.0 - np.abs((uu - ua) / hl - 1.0), 0.05) * ok).astype(np.float32)   # triangle along u
    gt = gate[np.clip(((uu - ua0) / stp).astype(np.int64), 0, nb - 1)].astype(np.float32)
    return 0, nok, wwin, gt, ya, yb, xa, xb


def _wbox(a):
    """the blend weights of one window, a = the arguments of _wbox_np: compiled when that is there"""
    if _KERN:
        img, c, d, ua, ub, V, gate, ua0, stp, nb, minok = a
        return _KERN.wbox(img, float(c[0]), float(c[1]), float(d[0]), float(d[1]), float(ua), float(ub), float(V), gate,
                          float(ua0), float(stp), int(nb), int(minok))
    return _wbox_np(*a)


def _each(fn, jobs):
    """[fn(j) for j in jobs], in order. With the compiled window the jobs run on its threads (the compiled parts hold
    no GIL): a few jobs per task, so that handing them out costs little. Never called from one of those threads."""
    _kern()
    if _POOL is None or len(jobs) < 4:
        return [fn(j) for j in jobs]
    step = max(1, min(8, len(jobs) // (2 * _NT)))
    out = []
    for part in _POOL.map(lambda p: [fn(j) for j in p], [jobs[i:i + step] for i in range(0, len(jobs), step)]):
        out += part
    return out


def _peaks_np(P, N, sfl, cen, bw):
    """Up to three peaks of one window's cross profile (raw profile P, N; flank noise sfl): 5 sigma or more, 2 px
    apart, brightest first. The reference form of the compiled ai5_sat_kern.peaks. -> [(place, height, width)]"""
    pts = []
    P, N = fill_gaps(P, N, cen)
    if P is None:
        return pts
    Ps = smooth3(P); sP = 1.2533 * sfl / np.sqrt(N) * 0.61
    sn = Ps / sP
    cand = [int(j) for j in np.nonzero((sn[1:-1] >= 5.0) & (Ps[1:-1] >= Ps[:-2]) & (Ps[1:-1] >= Ps[2:]))[0] + 1]
    cand.sort(key=lambda j: -Ps[j])
    taken = []
    for j in cand:
        if all(abs(cen[j] - cen[t]) >= 2.0 for t in taken):
            taken.append(j)
        if len(taken) == 3:
            break
    for j in taken:
        a_, b_ = max(0, j - 3), min(len(cen), j + 4)
        wq = np.clip(Ps[a_:b_] - 0.3 * Ps[j], 0, None)
        vpk = float((wq * cen[a_:b_]).sum() / max(wq.sum(), 1e-12))
        hm = Ps > 0.5 * Ps[j]
        e0 = j
        while e0 > 0 and hm[e0 - 1]:
            e0 -= 1
        e1 = j
        while e1 + 1 < len(cen) and hm[e1 + 1]:
            e1 += 1
        pts.append((vpk, float(Ps[j]), (e1 - e0 + 1) * bw))
    return pts


def _fitwin(a):
    """one window of a line fit, a = (res, img, M, S, c, d, ua, ub, V, w_search, bw, cen): the peaks of its cross
    profile in noise units -> [(place, height, width)]"""
    res, img, M, S, c, d, ua, ub, V, w_in, bw, cen = a
    if _KERN:
        st, nt, vp, am, wd = _KERN.window_peaks(res, img, M, S, float(c[0]), float(c[1]), float(d[0]), float(d[1]), float(ua), float(ub),
                                                float(V), float(w_in), float(bw), len(cen), cen, 400)
        if st != 5:                                                 # 5: a NaN in the window, the numpy form deals with it
            return [(float(vp[t]), float(am[t]), float(wd[t])) for t in range(nt)] if st == 0 else []
    w = _window_np(res, img, M, S, True, c, d, ua, ub, V, w_in, bw, len(cen), -1, -1, 400, 0, False)
    return _peaks_np(w[3], w[4], w[2], cen, bw) if w[0] == 0 else []


def _model_np(P, N, sfl, usel, v, dz, cen, bw, w_in, fwhm, follow, ua, ub):
    """The trail's light on the pixels of one window, from the window's raw profile (P, N) and its pixels (place
    along the line usel, across it v, value over the sky dz). This is the reference form of the compiled
    ai5_sat_kern.model: the same answer bit for bit. -> (the window holds the trail, light per pixel)"""
    P, N = fill_gaps(P, N, cen)
    if P is None:
        return False, None
    Ps = smooth3(P)
    sP = 1.2533 * sfl / np.sqrt(N) * 0.61
    # THIS trail's own peak: on the fitted line, down to the first valley either side. (The first
    # version kept everything that hung together with a clear peak: a neighbour trail 6 px away came
    # into the profile and was subtracted along the whole stretch, also where the neighbour had
    # already stopped: a dark line. A neighbour is its own trail, with its own start and stop.)
    near = np.abs(cen) <= max(2.5, 0.75 * fwhm + 1.0)   # as wide as the ON / OFF map's template reads
    jp = int(np.argmax(np.where(near, Ps, -np.inf)))
    if Ps[jp] / sP[jp] < 4.5:
        return False, None
    Ps = np.clip(Ps, 0, None)
    keep = np.zeros(len(Ps), bool); keep[jp] = True
    for stp_ in (-1, 1):
        j = jp; low = Ps[jp]
        while 0 <= j + stp_ < len(Ps):
            j += stp_
            if Ps[j] < 1.0 * sP[j] or Ps[j] > low + 1.0 * sP[j]:   # down in the noise, or rising again
                break
            low = min(low, Ps[j]); keep[j] = True
    Ps[~keep] = 0.0
    Tsel = np.interp(v, cen, Ps, left=0.0, right=0.0)
    if follow and float(Ps.max()) > 6.0 * sfl and ub - ua >= 48:   # a BRIGHT trail: follow it along the window
        # Measured on the Orion sub's 15 sigma trail (strip_probe.py): from one 4 px piece to the next
        # the centre moves 0.13 px rms (up to 0.43) and the light changes 7 %: seeing while the
        # satellite crosses. Only bright trails (above 6 sigma) are followed: on the 5 sigma Orion
        # trails it gained nothing that shows and it dented stars sitting on the trail. Pieces that
        # hold extra light under the rigid model (a star, and 8 px either side of it) take their
        # factor and shift from their neighbours; the factor stays within 0.7 .. 1.4, the shift
        # within 0.6 px.
        inn = np.abs(v) <= w_in
        stp, km = 4.0, 3
        nb = int(np.ceil((ub - ua) / stp))
        g = np.clip(((usel - ua) / stp).astype(np.int64), 0, nb - 1)
        a = np.ones(nb); sh = np.zeros(nb); wgt = np.ones(len(v))
        rs = np.bincount(g, weights=(dz - Tsel) * inn, minlength=nb); ts = np.bincount(g, weights=Tsel, minlength=nb)
        npx = np.bincount(g, weights=inn.astype(np.float64), minlength=nb)
        star = rs > 0.15 * ts + 3.0 * sfl * np.sqrt(np.maximum(npx, 1.0))
        star = np.convolve(star.astype(float), np.ones(5), mode="same") > 0
        free = np.nonzero(~star)[0]
        medk = lambda q: np.median(np.stack([np.pad(q, km // 2, mode="edge")[t:t + nb] for t in range(km)]), 0)
        for rnd in range(3):
            dP = np.gradient(Ps, bw)
            Tv = np.interp(v - sh[g], cen, Ps, left=0.0, right=0.0)
            dTv = np.interp(v - sh[g], cen, dP, left=0.0, right=0.0)
            if rnd:
                wgt = (np.abs(dz - a[g] * Tv) < 4.0 * sfl + 0.3 * a[g] * Tv).astype(np.float64)
            bc = lambda q: np.bincount(g, weights=q * wgt, minlength=nb)
            Spp, Spd, Sdd, S1, S2 = bc(Tv * Tv), bc(Tv * dTv), bc(dTv * dTv), bc(Tv * dz), bc(dTv * dz)
            det = Spp * Sdd - Spd * Spd
            okb = det > 1e-9 * np.maximum(Spp * Sdd, 1e-300)
            a1 = np.where(okb, (S1 * Sdd - S2 * Spd) / np.where(okb, det, 1.0), 1.0)
            b1 = np.where(okb, (Spp * S2 - Spd * S1) / np.where(okb, det, 1.0), 0.0)
            d1 = np.where(a1 > 0.3, -b1 / np.maximum(a1, 0.3), 0.0)
            if free.size >= 3:                          # a star's pieces: from the neighbours
                a1 = np.interp(np.arange(nb), free, a1[free]); d1 = np.interp(np.arange(nb), free, d1[free])
            else:
                a1 = np.ones(nb); d1 = np.zeros(nb)
            a = medk(a1).clip(0.7, 1.4)
            sh = (sh + medk(d1)).clip(-0.6, 0.6)
            vi = (v - sh[g])[inn]; di = (dz / np.maximum(a[g], 0.3))[inn]
            P2, _ = binned(vi, di, w_in, cen, bw)
            if P2 is not None:
                P2 = np.clip(smooth3(P2) if rnd < 2 else P2, 0, None)   # last round: no smoothing left in the profile
                P2[~keep] = 0.0
                Ps = P2
        Tsel = a[g] * np.interp(v - sh[g], cen, Ps, left=0.0, right=0.0)
        if DEBUG:
            print("      window u %.0f: shift %+.2f .. %+.2f px, brightness %.2f .. %.2f, peak %.1f sigma" % (ua, sh.min(), sh.max(), a.min(), a.max(), Ps.max() / sfl), flush=True)
    return True, Tsel


def _modelwin(a):
    """one window of the removal for one layer and phase, a = (out, img, M, S, c, d, ua, ub, V, w_in, bw, cen, fwhm,
    follow, py, px): -> (status as _window_np's, the window holds the trail, index of its pixels in the box, the
    trail's light on them)"""
    res, img, M, S, c, d, ua, ub, V, w_in, bw, cen, fwhm, follow, py, px = a
    if _KERN and not DEBUG:
        r = _KERN.window_model(res, img, M, S, float(c[0]), float(c[1]), float(d[0]), float(d[1]), float(ua), float(ub), float(V),
                               float(w_in), float(bw), len(cen), cen, float(fwhm), bool(follow), int(py), int(px), 100, 60)
        if r[0] != 5:
            return r
    w = _window_np(res, img, M, S, False, c, d, ua, ub, V, w_in, bw, len(cen), py, px, 100, 60, True)
    if w[0] != 0:
        return w[0], False, None, None
    sig, T = _model_np(w[3], w[4], w[2], w[6], w[7], w[8], cen, bw, w_in, fwhm, follow, ua, ub)
    return 0, sig, w[5], T


TILT_SMEAR = 1.0   # px across one window: below this a tilted line's peak reads true (see fit_line)


def fit_line(res, img, M, S, c, d, u0, u1, w_search, smax=0.06, floor=1.0):
    """The line with the most support in the strip, at full size. Works in each phase's own noise units (a mosaic then
    reads as mono). Each window offers up to three cross-profile peaks and the line is VOTED for over slope and offset:
    with "the strongest peak per window" a band holding several faint parallel trails (the Orion sub's geostationary
    ones) gave no line at all once the brightest were out. -> dict(c, d, u0, u1, fwhm, peak, n, rms) or None"""
    n = np.array([-d[1], d[0]])
    V = w_search + 14.0
    edges = np.arange(-w_search, w_search + BIN, BIN); cen = 0.5 * (edges[:-1] + edges[1:])
    pts = []
    uas = []; ua = u0 - L
    while ua < u1 + L:                                             # windows of L, half overlap
        uas.append(ua); ua += L / 2.0
    for ua, pk in zip(uas, _each(_fitwin, [(res, img, M, S, c, d, ua, ua + L, V, w_search, BIN, cen) for ua in uas])):
        for vpk, hgt, wdt in pk:
            pts.append((ua + L / 2.0, vpk, hgt, wdt))
    if len(pts) < 3:
        return None
    u, v, amp, wid = np.array(pts).T
    pool = np.ones(len(u), bool)
    for _try in range(5):                                          # the best-supported line; if it is no trail, the next one
        if int(pool.sum()) < 3:
            return None
        up, vp, ap = u[pool], v[pool], amp[pool]
        um = float(up.mean()); ext = max(float(up.max() - up.min()), float(L))
        ns = int(min(801, max(3, 2 * np.ceil(smax / (0.5 / ext)) + 1)))
        wv = np.sqrt(ap)
        # the vote: which slope and offset do most peaks share? Every slope at once (the same sums in the same order
        # as one slope at a time; the first slope to reach the highest count wins, as before)
        sl = np.linspace(-smax, smax, ns)
        rr = vp[None, :] - sl[:, None] * (up - um)[None, :]
        rmin = rr.min(axis=1)
        kk = np.floor((rr - rmin[:, None]) / 0.5).astype(np.int64)
        nk_ = int(kk.max()) + 2
        hh = np.bincount((kk + (np.arange(ns) * nk_)[:, None]).ravel(), weights=np.tile(wv, ns), minlength=ns * nk_).reshape(ns, nk_)
        h2 = hh[:, :-1] + hh[:, 1:]
        jm = np.argmax(h2, axis=1); hm = h2[np.arange(ns), jm]
        ib_ = int(np.argmax(hm))
        best = (float(hm[ib_]), float(sl[ib_]), float(rmin[ib_] + (jm[ib_] + 1) * 0.5))
        co = np.array([best[2] - best[1] * um, best[1]])
        r = v - (co[0] + co[1] * u)
        keep = pool & (np.abs(r) < 1.0)
        first = keep.copy()
        good_line = True
        for _ in range(4):
            if int(keep.sum()) < 3:
                good_line = False; break
            A = np.stack([np.ones(int(keep.sum())), u[keep]], 1)
            co, *_ = np.linalg.lstsq(A * amp[keep, None] ** 0.5, v[keep] * amp[keep] ** 0.5, rcond=None)
            r = v - (co[0] + co[1] * u)
            tol = float(np.clip(3.0 * 1.4826 * float(np.median(np.abs(r[keep]))), 0.8, 1.5))   # one trail, not two neighbours
            keep = pool & (np.abs(r) < tol)
        if good_line and int(keep.sum()) >= 3:
            pk = float(np.median(amp[keep])); nk = int(keep.sum())
            # peaks that do not line up are not a trail; nor is a line below the floor (see run())
            if float(np.sqrt(np.mean(r[keep] ** 2))) <= 1.0 and pk >= floor and nk >= (5 if pk < 3.0 else 3):
                break
            # A line at an ANGLE to the strip is measured smeared: L px of it cover L x slope px across, so its peak
            # reads low by about its width over that smear. LUM_00219 (12-19): a 2.9 sigma trail, 1,350 px long, lying
            # 2.8 deg off the band it was searched in (two marks joined into one band) read as 1.00 sigma, 5.5 px wide,
            # exactly ON the floor: the CPU's answer kept it, the graphics card's (different in the 4th decimal) lost
            # it. Such a candidate is judged along its OWN direction, where nothing is smeared, by the same standard.
            if (smax > 0.01 and pk < floor and nk >= 5 and float(np.sqrt(np.mean(r[keep] ** 2))) <= 1.0):
                smear = L * abs(float(co[1])); wm = float(np.median(wid[keep]))
                if smear >= TILT_SMEAR and pk * wm / np.sqrt(max(wm * wm - smear * smear, 4.0)) >= floor:
                    th_ = np.arctan(co[1]); d_ = d * np.cos(th_) + n * np.sin(th_); c_ = c + n * co[0]
                    ends = [float(((c + d * t + n * (co[0] + co[1] * t)) - c_) @ d_) for t in (u[keep].min(), u[keep].max())]
                    if fit_line(res, img, M, S, c_, d_, ends[0], ends[1], max(6.0, 2.0 * wm + 3.0), smax=0.004, floor=floor) is not None:
                        break
        pool &= ~(first | keep)
    else:
        return None
    th = np.arctan(co[1])
    d2 = d * np.cos(th) + n * np.sin(th)
    c2 = c + n * co[0]
    uk = u[keep]
    uu0 = float(((c + d * uk.min() + n * (co[0] + co[1] * uk.min())) - c2) @ d2)
    uu1 = float(((c + d * uk.max() + n * (co[0] + co[1] * uk.max())) - c2) @ d2)
    pu = np.array([float(((c + d * t + n * (co[0] + co[1] * t)) - c2) @ d2) for t in uk])   # the windows, along the new line
    return dict(c=c2, d=d2, u0=uu0 - L / 2.0, u1=uu1 + L / 2.0, fwhm=float(np.median(wid[keep])), peak=float(np.median(amp[keep])),
                n=int(keep.sum()), rms=float(np.sqrt(np.mean(r[keep] ** 2))), pu=pu, pa=amp[keep].copy())


def _star_on_line(img, ln, med, sig, u_s, excess, lo_f, hi_f):
    """spike_guard for ONE bright thing on the line, at u_s: does the line fade away from it, on both sides, centred?"""
    H, W = img.shape
    c, d = ln["c"], ln["d"]; n = np.array([-d[1], d[0]])
    pu, pa = ln["pu"], ln["pa"]
    dist = np.abs(pu - u_s)
    rank = lambda q: np.argsort(np.argsort(q)).astype(np.float64)
    votes = []
    for side in (pu < u_s - L / 2.0, pu > u_s + L / 2.0):
        if int(side.sum()) < 4:
            continue
        dd, aa = dist[side], pa[side]
        rho = float(np.corrcoef(rank(dd), rank(aa))[0, 1])
        o = np.argsort(dd); k = max(1, len(o) // 3)
        ratio = float(np.median(aa[o[:k]]) / max(np.median(aa[o[-k:]]), 1e-9))
        votes.append((rho, ratio))
    if DEBUG:
        print("      guard: bright thing of %.0f sigma at u %.0f (x %.0f, y %.0f): windows %d / %d, votes %s" % (
            excess, u_s, c[0] + d[0] * u_s, c[1] + d[1] * u_s, int((pu < u_s - L / 2.0).sum()), int((pu > u_s + L / 2.0).sum()),
            ", ".join("%.2f / %.1f" % v for v in votes)), flush=True)
    if not votes or not all(rho < -0.6 and ratio > 2.0 for rho, ratio in votes):
        return None
    # A spike has an arm on BOTH sides of its star (unless the frame ends there) and is centred on the star. Followed
    # across the whole frame, a faint Orion trail passed 2 px from a 609 sigma star and brightened toward it on the
    # nebula: one side only, and the guard called it a spike.
    sides = [int((pu < u_s - L / 2.0).sum()) >= 4, int((pu > u_s + L / 2.0).sum()) >= 4]
    room = [u_s - lo_f > 384.0, hi_f - u_s > 384.0]
    if any(r and not s_ for r, s_ in zip(room, sides)):
        return None
    xs0, ys0 = c[0] + d[0] * u_s, c[1] + d[1] * u_s
    xa, xb, ya, yb = int(max(0, xs0 - 6)), int(min(W, xs0 + 7)), int(max(0, ys0 - 6)), int(min(H, ys0 + 7))
    cut = img[ya:yb, xa:xb].astype(np.float64) - med
    cut = np.clip(cut - 0.25 * float(cut.max()), 0, None)
    if float(cut.sum()) > 0:
        gy, gx = np.mgrid[ya:yb, xa:xb]
        v_star = float((((gx - c[0]) * n[0] + (gy - c[1]) * n[1]) * cut).sum() / cut.sum())
        if abs(v_star) > 1.0 + ln.get("rms", 0.0):
            return None
    return dict(x=float(c[0] + d[0] * u_s), y=float(c[1] + d[1] * u_s), kind="star",
                why="it runs through a star of %.0f sigma and fades away from it (" % excess + ", ".join("rank correlation %.2f, near / far %.1f" % v for v in votes) + ")")


EDGE_BOX, EDGE_STEP = 96, 384     # px: the box at the line's way out of the frame, and how far along the edge it is compared
EDGE_GLOW = 10.0                  # sigma over the sky: a bright star's halo crossing the frame edge there (Alnitak's in
                                  # OIII, 55 px outside an autocropped master: 21); twice that for a line too short
                                  # to show a fade (under 6 windows) ...
EDGE_PEAK = 2.0                   # ... and this many times the edge either side of it (nebula at an edge is broad)


def _edge_glow(img, med, sig, x, y, tx, ty):
    """(glow at the point, the larger of the two glows EDGE_STEP px either way along the edge), in sky sigma"""
    H, W = img.shape
    def box(px, py):
        xa = int(np.clip(px - EDGE_BOX / 2, 0, W - EDGE_BOX)); ya = int(np.clip(py - EDGE_BOX / 2, 0, H - EDGE_BOX))
        b = img[ya:ya + EDGE_BOX, xa:xa + EDGE_BOX]
        b = b[b != 0]
        return (float(np.median(b)) - med) / sig if b.size > 200 else -np.inf
    side = [box(x + s_ * EDGE_STEP * tx, y + s_ * EDGE_STEP * ty) for s_ in (-1, 1)
            if 0 <= x + s_ * EDGE_STEP * tx < W and 0 <= y + s_ * EDGE_STEP * ty < H]
    return box(x, y), (max(side) if side else -np.inf)


def _edge_star(img, ln, med, sig, lo_f, hi_f):
    """The spike of a star OUTSIDE the frame, or cut by its edge (12-19: Alnitak beside the Horsehead; an autocropped
    master ends 55 px from it and its long arm crossed the frame as 2 - 13 faint 'trails', all of them erased). The
    line leaves the frame through that star's halo, a bright patch on the frame edge that is local to that spot, and
    it fades away from there. A satellite does not aim at a star: for it to leave the frame through such a patch is a
    2 % chance, and it does not fade along its way."""
    H, W = img.shape
    c, d = ln["c"], ln["d"]
    pu, pa = ln["pu"], ln["pa"]
    rank = lambda q: np.argsort(np.argsort(q)).astype(np.float64)
    for u_e in (lo_f, hi_f):
        if not np.isfinite(u_e):
            continue
        x = float(np.clip(c[0] + d[0] * u_e, 0, W - 1)); y = float(np.clip(c[1] + d[1] * u_e, 0, H - 1))
        tx, ty = (0.0, 1.0) if (x <= 1.5 or x >= W - 2.5) else (1.0, 0.0)      # along the edge it leaves through
        g0, gs = _edge_glow(img, med, sig, x, y, tx, ty)
        fade = None
        if len(pu) >= 6:
            dist = np.abs(pu - u_e)
            rho = float(np.corrcoef(rank(dist), rank(pa))[0, 1])
            o = np.argsort(dist); k = max(1, len(o) // 3)
            fade = (rho, float(np.median(pa[o[:k]]) / max(np.median(pa[o[-k:]]), 1e-9)))
        if DEBUG:
            print("      guard: way out at (x %.0f, y %.0f): glow %.0f sigma, the edge beside it %.0f, %d windows, fade %s" % (
                x, y, g0, gs, len(pu), "-" if fade is None else "%.2f / %.1f" % fade), flush=True)
        if g0 < (EDGE_GLOW if fade is not None else 2.0 * EDGE_GLOW) or g0 < EDGE_PEAK * max(gs, 0.0):
            continue
        if fade is not None and not (fade[0] < -0.6 and fade[1] > 2.0):
            continue
        return dict(x=x, y=y, kind="edge",
                    why="it leaves the frame through a bright star's halo on the edge (%.0f sigma there, %.0f beside it)" % (g0, max(gs, 0.0))
                        + ("" if fade is None else " and fades away from it (rank correlation %.2f, near / far %.1f)" % fade))
    return None


def spike_guard(img, ln, med, sig):
    """A line that runs THROUGH a bright star and fades away from it is a diffraction spike, never a trail: a satellite
    does not know where the stars are, so its brightness along the line has nothing to do with a star it happens to
    cross. (Second, independent guard: the network is trained not to mark spikes, and when it still did, on Gamma Cas's
    long arm, this step erased the arm.) -> None, or dict(x, y, kind, why)
    12-19: EVERY bright thing on the line is asked, brightest first. Only the brightest was: on the Ghost of Cas L
    master a second clipped star lies on Gamma Cas's arm 5,300 px away, it read 1 sigma more, the arm does not fade
    away from THAT star, and 2,313 px of the arm were erased. And a star off the frame: see _edge_star."""
    H, W = img.shape
    c, d = ln["c"], ln["d"]; n = np.array([-d[1], d[0]])
    us = np.arange(ln["u0"] - 1.5 * max(H, W), ln["u1"] + 1.5 * max(H, W), 2.0)
    prof = np.full(len(us), -np.inf)
    for vv in (-2.0, -1.0, 0.0, 1.0, 2.0):
        xs = np.rint(c[0] + d[0] * us + n[0] * vv).astype(np.int64); ys = np.rint(c[1] + d[1] * us + n[1] * vv).astype(np.int64)
        ok = (xs >= 0) & (xs < W) & (ys >= 0) & (ys < H)
        q = np.full(len(us), -np.inf); q[ok] = img[ys[ok], xs[ok]]
        prof = np.maximum(prof, q)
    if not np.isfinite(prof).any():
        return None
    lo_f, hi_f = frame_span(img.shape, c, d)
    ex = (prof - med) / sig
    need = max(100.0, 10.0 * ln["peak"])
    for _ in range(8):
        j = int(np.argmax(ex))
        if not np.isfinite(ex[j]) or ex[j] < need:
            break
        sp = _star_on_line(img, ln, med, sig, float(us[j]), float(ex[j]), lo_f, hi_f)
        if sp is not None:
            return sp
        ex[max(0, j - 128):j + 129] = -np.inf                           # (2 px steps: 256 px either side of it)
    return _edge_star(img, ln, med, sig, lo_f, hi_f)


def on_map(res, img, M, S, ln, w_in, span):
    """Where along its line is the trail really there? The trail's light per small piece, measured against the line's
    own cross profile (taken from the windows the line was fitted through). A stretch counts as ON when a 24 px run
    holds the trail at 4 sigma; its ends are then placed where the fine pieces cross half the level inside.
    -> dict(ivs=[dict(ia, ib, wa, wb)], ua0, stp, gate (per piece, 0 .. 1), a) or None"""
    c, d = ln["c"], ln["d"]; V = w_in + 12.0
    bw = float(np.clip(ln["fwhm"] / 10.0, 0.2, BIN))
    edges = np.arange(-w_in, w_in + bw, bw); cen = 0.5 * (edges[:-1] + edges[1:])
    U, VV, Z, SF = [], [], [], []
    uas = []; ua = span[0]
    while ua < span[1]:                                            # windows of L, end to end
        uas.append(ua); ua += float(L)
    for w in _each(_window, [(res, img, M, S, True, c, d, ua, ua + L, V, w_in, bw, 0, -1, -1, 300, 0, True) for ua in uas]):
        if w[0] != 0:
            continue
        U.append(w[6]); VV.append(w[7]); Z.append(w[8]); SF.append(np.full(len(w[7]), w[2]))
    if not U:
        return None
    u = np.concatenate(U); v = np.concatenate(VV); z = np.concatenate(Z); sf = np.concatenate(SF)
    # The line's own profile: from the pixels inside a window the line was fitted through (|u - t| <= L / 2 for a
    # window centre t) and within w_in of the line. Compiled when that is there and the strip holds no NaN.
    ts = np.sort(np.asarray(ln["pu"], np.float64))
    fast = False
    P0 = None
    if _KERN:
        st, ncore, Pr, Nr = _KERN.core_profile(u, v, z, ts, L / 2.0, float(w_in), bw, len(cen))
        if st == 0:
            fast = True
            if ncore < 200:
                return None
            P0, _ = fill_gaps(Pr, Nr, cen)
    if not fast:
        # only the nearest centre below and the nearest above can decide (one pass per centre was 3.3 s of a
        # 45-trail frame)
        if ts.size:
            j = np.searchsorted(ts, u)
            fitted = (np.abs(u - ts[np.clip(j - 1, 0, ts.size - 1)]) <= L / 2.0) | (np.abs(u - ts[np.clip(j, 0, ts.size - 1)]) <= L / 2.0)
        else:
            fitted = np.zeros(len(u), bool)
        core = fitted & (np.abs(v) <= w_in)
        if int(core.sum()) < 200:
            return None
        P0, _ = binned(v[core], z[core], w_in, cen, bw)
    if P0 is None:
        return None
    P0 = np.clip(smooth3(P0), 0, None); P0[P0 < 0.1 * P0.max()] = 0.0
    if float(P0.max()) <= 0:
        return None
    # THIS trail's own peak only, as in the removal: with a neighbour trail 5 px away in the profile (Orion) the
    # template grew to 7 px half-width, the four parallel lines below no longer fitted in the strip and the check
    # against them was skipped without a word.
    near = np.abs(cen) <= max(2.5, 0.75 * ln["fwhm"] + 1.0)
    jp = int(np.argmax(np.where(near, P0, -np.inf)))
    if P0[jp] <= 0:
        return None
    own = np.zeros(len(P0), bool); own[jp] = True
    for st_ in (-1, 1):
        j = jp; low = P0[jp]
        while 0 <= j + st_ < len(P0):
            j += st_
            if P0[j] <= 0 or P0[j] > low + 0.05 * P0[jp]:           # down to nothing, or rising again
                break
            own[j] = True; low = min(low, P0[j])
    P0 = np.where(own, P0, 0.0)
    # the template is the profile widened by 1 px either side: two satellites on nearly one line (the Orion sub's
    # geostationary ones) sit up to a pixel off the fitted line, and read as "not there" against the exact profile
    k1 = int(round(1.0 / bw))
    Pn = P0.copy()                                                 # the exact profile (the drift test below needs it)
    P0 = np.max(np.stack([np.pad(P0, k1, mode="constant")[t:t + len(P0)] for t in range(2 * k1 + 1)]), 0)
    e2 = float((P0 ** 2).sum() * bw) * 0.5                         # the trail's signal per px of length, in sigma^2 (about)
    stp = 1.0                                                      # pieces of 1 px: every decision sums over many of them
    ua0 = float(span[0]); nb = int(np.ceil((span[1] - span[0]) / stp)) + 1
    # The same reading on four PARALLEL lines beside this one: what does this strip give where there is no trail?
    # Followed across the Orion frame, lines switched ON for 30 - 130 px on the nebula's own structure (the noise of
    # the flanks says nothing about structure). A trail has to stand out against its neighbours' readings.
    sup = cen[P0 > 0]; hw_t = float(max(abs(sup.min()), abs(sup.max()))) if sup.size else 1.0
    dmax = V - hw_t; dmin = max(2.0 * hw_t + 0.5, 0.55 * dmax)
    dls = (-dmax, -dmin, dmin, dmax) if dmax > dmin else ()
    pxs = {}

    def pixels(u=u, v=v, z=z, sf=sf):                              # per pixel: its piece, its weight, its value, the template there
        # (the strip's arrays are bound here: the end placement further down uses the name z for something else)
        if not pxs:
            Tv_ = np.interp(v, cen, P0, left=0.0, right=0.0)
            pxs["g"] = np.clip(((u - ua0) / stp).astype(np.int64), 0, nb - 1)
            pxs["wz"] = (z < 2.0 * Tv_ + 5.0 * sf).astype(np.float64)   # a star on the line is left out, not read as trail
            pxs["zc"] = np.maximum(z, -4.0 * sf)
            pxs["Tv"] = Tv_
        return pxs["g"], pxs["wz"], pxs["zc"], pxs["Tv"]

    if fast:                                                       # every sum per piece in one compiled pass
        num, den, cnt, sfs, pnum, pden = _KERN.strip_sums(u, v, z, sf, cen, P0, len(cen), ua0, stp, nb, np.array(dls, np.float64))
    else:
        g, wz, zc, Tv = pixels()
        num = np.bincount(g, weights=Tv * zc * wz, minlength=nb); den = np.bincount(g, weights=Tv * Tv * wz, minlength=nb)
        cnt = np.bincount(g, minlength=nb); sfs = np.bincount(g, weights=sf, minlength=nb)
        pnum = []; pden = []
        for dl in dls:
            Tk = np.interp(v - dl, cen, P0, left=0.0, right=0.0)
            wk = (z < 2.0 * Tk + 5.0 * sf).astype(np.float64)
            pnum.append(np.bincount(g, weights=Tk * zc * wk, minlength=nb)); pden.append(np.bincount(g, weights=Tk * Tk * wk, minlength=nb))
    sfm = sfs / np.maximum(cnt, 1)
    if not (den > 0).any():
        return None
    good = den > 0.4 * float(np.percentile(den[den > 0], 75))        # pieces at the frame's or the data's edge hold too little
    if int(good.sum()) < 5:
        return None
    a = np.where(good, num / np.maximum(den, 1e-12), 0.0)
    gnum = np.where(good, num, 0.0); gden = np.where(good, den, 0.0); gsf = np.where(good, sfm, 0.0); gg = good.astype(np.float64)
    # a run longer than the line itself (a line under 96 or 192 px): mode="same" would return k values, not len(q)
    bsum = lambda q, k: np.convolve(q, np.ones(k), mode="full")[(k - 1) // 2:(k - 1) // 2 + len(q)]
    par = [(pnum[q] * good, pden[q] * good) for q in range(len(dls))]

    def est(k):                                                    # the trail's light over a run of k pieces, and its error
        ds = bsum(gden, k)
        return bsum(gnum, k) / np.maximum(ds, 1e-12), bsum(gsf, k) / np.maximum(bsum(gg, k), 1.0) / np.sqrt(np.maximum(ds, 1e-12)), ds > 0

    nc = max(2, int(np.ceil(24.0 / stp))); ncL = max(nc + 1, int(np.ceil(96.0 / stp)))
    a_s, sa_s, ok_s = est(nc); a_L, sa_L, ok_L = est(ncL)
    if par:
        kk = max(3, int(np.ceil(192.0 / stp)))
        for k_, sa_ in ((nc, sa_s), (ncL, sa_L)):
            ak = np.stack([bsum(pn, k_) / np.maximum(bsum(pd, k_), 1e-12) for pn, pd in par])
            emp = 1.4826 * np.median(np.abs(ak), axis=0)
            emp = bsum(emp, kk) / np.maximum(bsum(np.ones(nb), kk), 1.0)     # four lines are few: average along the line
            np.maximum(sa_, emp, out=sa_)
    # ON = a 24 px run holds the trail at 4 sigma, or a 96 px run does at 4.5 (a faint trail broke into dashes with
    # the short run alone) unless the short run shows a real hole in it
    hole = (a_s < 0.3 * a_L) & ((a_L - a_s) > 4.0 * sa_s)
    on = (ok_s & (a_s > 4.0 * sa_s) & (a_s > 0.05)) | (ok_L & (a_L > 4.5 * sa_L) & (a_L > 0.05) & ~hole)
    on &= bsum(gg, nc) > 0
    runs = []
    i = 0
    while i < nb:
        if on[i]:
            e = i
            while e + 1 < nb and on[e + 1]:
                e += 1
            runs.append([i, e]); i = e + 1
        else:
            i += 1
    min_gap = int(np.ceil(max(12.0, 3 * stp) / stp)); min_run = int(np.ceil(max(24.0, 5 * stp) / stp))
    merged = []
    for r in runs:
        if merged and r[0] - merged[-1][1] - 1 < min_gap:
            merged[-1][1] = r[1]
        else:
            merged.append(r)
    # A trail does not switch off. Between two ON stretches of one line the gap is judged over its WHOLE length: it is
    # trail too when its reading is above half the level of the stretches beside it (the choice the end placement
    # makes), is 4 sigma over the gap, and is twice what any of the four parallel lines reads there. On Orion's bright
    # nebula a 1.4 - 1.9 sigma trail reached 4 sigma on no 24 or 96 px run and stayed in the frame over 80 - 500 px.
    def reading(i0_, i1_):
        dg = float(gden[i0_:i1_ + 1].sum())
        if dg <= 0:
            return 0.0, 1e9, 1e9
        s_ = float(gsf[i0_:i1_ + 1].sum()) / max(float(gg[i0_:i1_ + 1].sum()), 1.0) / np.sqrt(dg)
        e_ = max([abs(float(pn[i0_:i1_ + 1].sum()) / max(float(pd[i0_:i1_ + 1].sum()), 1e-12)) for pn, pd in par], default=0.0)
        return float(gnum[i0_:i1_ + 1].sum()) / dg, s_, e_
    if _DBG:
        print("      runs before the gap test: " + " ".join("[%.0f..%.0f]" % (ua0 + r[0] * stp, ua0 + (r[1] + 1) * stp) for r in merged), flush=True)
    br = []
    for r in [q for q in merged if q[1] - q[0] + 1 >= min_run]:     # (shorter runs are dropped below anyway)
        if br:
            g0, g1 = br[-1][1] + 1, r[0] - 1
            if g1 >= g0 and (g1 - g0 + 1) * stp < 768.0 and float(good[g0:g1 + 1].mean()) >= 0.3:
                ins = np.r_[br[-1][0]:br[-1][1] + 1, r[0]:r[1] + 1]
                lvl = float(gnum[ins].sum()) / max(float(gden[ins].sum()), 1e-12)
                ag, sg, eg = reading(g0, g1)
                yes = lvl > 0 and ag > 0.5 * lvl and ag >= 4.0 * sg and ag >= 2.0 * eg
                if _DBG == "2":
                    print("        parallel lines in the gap: " + " | ".join("num %.2f den %.2f" % (float(pn[g0:g1 + 1].sum()), float(pd[g0:g1 + 1].sum())) for pn, pd in par)
                          + " || own den %.2f, good %d of %d, dmin %.1f dmax %.1f hw_t %.1f" % (float(gden[g0:g1 + 1].sum()), int(good[g0:g1 + 1].sum()), g1 - g0 + 1, dmin, dmax, hw_t), flush=True)
                if _DBG:
                    print("      gap %.0f..%.0f (%d px): reading %.2f, level beside it %.2f, error %.3f, worst parallel line %.2f -> %s" % (
                        ua0 + g0 * stp, ua0 + (g1 + 1) * stp, g1 - g0 + 1, ag, lvl, sg, eg, "TRAIL" if yes else "left"), flush=True)
                if yes:
                    br[-1][1] = r[1]; continue
        br.append(list(r))
    merged = br
    a3 = np.median(np.stack([np.pad(a, 1, mode="edge")[t:t + nb] for t in range(3)]), 0)
    gate = np.zeros(nb); ivs = []; last = -1
    longest = max([r[1] - r[0] for r in merged], default=0)
    for i0, i1 in merged:
        if i1 - i0 + 1 < min_run:
            continue
        # the longest stretch is the trail the line was fitted on; any other one has to be 128 px long, or sit within
        # 128 px of a long one (a trail interrupted by a star). A 73 px stretch 1,300 px from the SVBony trail was false.
        if (i1 - i0) < longest and (i1 - i0 + 1) < 128 and not any(b1 - b0 + 1 >= 256 and i0 - b1 < 128 and b0 - i1 < 128 for b0, b1 in merged):
            continue
        real = []
        for end, step in ((i0, 1), (i1, -1)):
            is_real = 0 <= end - step < nb and bool(good[end - step])   # the trail really starts / stops here (not the frame's edge)
            e = end; lvl = 1.0
            if is_real:
                # the runs blur an end by up to half their length: place it where a STEP fits the 1 px pieces best
                # (outside: nothing; inside: the level the trail has further in), each piece weighted by what it holds
                far = np.array([k for k in range(end + step * nc, end + step * (nc + ncL), step) if i0 <= k <= i1 and good[k]], np.int64)
                if far.size < 8:
                    far = np.nonzero(good[i0:i1 + 1])[0] + i0
                lvl = max(float(gnum[far].sum() / max(gden[far].sum(), 1e-12)), 1e-6)
                zi = int(np.clip(end + step * ncL, i0, i1)); zo = int(np.clip(end - step * ncL, max(0, last + 1), nb - 1))
                z = np.arange(zo, zi + step, step)                   # from outside to inside
                if len(z) >= 3:
                    gain = lvl * lvl * gden[z] - 2.0 * lvl * gnum[z]          # cost of calling a piece "trail" rather than "empty"
                    c_in = np.cumsum(gain[::-1])[::-1]                         # ... for every piece from j inward
                    e = int(z[int(np.argmin(c_in))])
            real.append((e, is_real, lvl))
        (e0, r0, l0), (e1, r1, l1) = real
        e0 = max(e0, last + 1)                                     # the stretch before may have been placed past this one's start
        if e1 - e0 + 1 < min_run:
            continue
        if (i1 - i0) < longest:
            # the lone-stretch rule again, on the length the stretch has once its ends are placed: an 83 px stretch
            # on a bright star's halo (Orion's core) passed it at its raw length and cut 2.5 sigma out of the halo
            if (e1 - e0 + 1) < 128 and not any(b1 - b0 + 1 >= 256 and i0 - b1 < 128 and b0 - i1 < 128 for b0, b1 in merged):
                continue
            # ANOTHER trail crossing this line at a shallow angle stays inside the template for 100 - 300 px and read
            # as ON; this line then took part of its light and its own removal took all of it again (a dark dash).
            # Its light drifts across the line: the best-matching offset of the two halves differs. Leave it to its own line.
            if (e1 - e0 + 1) < 512:
                um_ = 0.5 * (e0 + e1); offs = []
                g, wz, zc = pixels()[:3]
                for hsel in ((g >= e0) & (g < um_), (g >= um_) & (g <= e1)):
                    hsel = hsel & (wz > 0)
                    if int(hsel.sum()) < 50:
                        break
                    vh, zh = v[hsel], zc[hsel]; sfh = max(float(np.median(sf[hsel])), 1e-6); bst = (0.0, 0.0)
                    for s_ in np.arange(-3.0, 3.01, 0.5):
                        Tk = np.interp(vh - s_, cen, Pn, left=0.0, right=0.0); dn = float((Tk * Tk).sum())
                        sn = float((Tk * zh).sum()) / np.sqrt(dn) / sfh if dn > 0 else 0.0
                        if sn > bst[1]:
                            bst = (float(s_), sn)
                    offs.append(bst)
                if len(offs) == 2 and min(offs[0][1], offs[1][1]) >= 5.0 and abs(offs[0][0] - offs[1][0]) >= 1.5:
                    continue
        gate[e0:e1 + 1] = 1.0
        pad = 0
        if e2 >= 64.0:                                             # a bright trail: the end's own roll-off, as the pieces hold it
            pad = 2
            for e, is_real, lvl, step in ((e0, r0, l0, 1), (e1, r1, l1, -1)):
                if not is_real:
                    continue
                for k in (e - 2 * step, e - step, e, e + step):
                    if max(0, last + 1) <= k < nb and good[k]:
                        gate[k] = float(np.clip(a3[k] / lvl, 0.0, 1.0))
        p0, p1 = max(last + 1, 0, e0 - (pad if r0 else 0)), min(nb - 1, e1 + (pad if r1 else 0))
        last = p1
        ivs.append(dict(ia=ua0 + e0 * stp, ib=ua0 + (e1 + 1) * stp, wa=ua0 + p0 * stp, wb=ua0 + (p1 + 1) * stp, real=(bool(r0), bool(r1))))
    return dict(ivs=ivs, ua0=ua0, stp=stp, gate=gate, a=a, nb=nb)


def remove_line(img, layers, ln, om, follow, w_in, work=None, fitp=None):
    """subtract the trail along ln, inside its ON stretches, from every layer. Returns (windows, windows with trail).
    work: a dict that keeps the frame-sized buffers from one trail to the next (they are handed back all zero).
    fitp: for a colour picture, the mean-of-channels picture the line fits read: the same light is taken out of it."""
    H, W = img.shape
    c, d = ln["c"], ln["d"]
    V = w_in + 12.0
    # steps across the trail: a tenth of its width (a 2 px wide trail in 0.5 px steps came out 20 % too low and too
    # wide; the brightness factor then made up the core and over-subtracted the flanks: dark pixel-step dots)
    bw = float(np.clip(ln["fwhm"] / 10.0, 0.2, BIN))
    edges = np.arange(-w_in, w_in + bw, bw); cen = 0.5 * (edges[:-1] + edges[1:])
    work = {} if work is None else work
    if "accs" not in work:
        work["accs"] = [np.zeros((H, W), np.float32) for _ in layers]; work["wacc"] = np.zeros((H, W), np.float32)
    accs, wacc = work["accs"], work["wacc"]
    boxes = []
    nwin = nsig = 0
    spans = [sp for iv in om["ivs"] for sp in iv_spans(iv["wa"], iv["wb"])]
    kk = _kern()

    def measure(sp):
        # one window: its blend weights and, per layer and phase, the trail's light on its pixels. Nothing is
        # written here (the layers change only once every window is measured), so the windows run side by side.
        wb = _wbox((img, c, d, sp[0], sp[1], V, om["gate"], om["ua0"], om["stp"], om["nb"], 100))
        if wb[0] != 0:
            return wb, None
        per = [[_modelwin((lay["out"], img, lay["M"], lay["S"], c, d, sp[0], sp[1], V, w_in, bw, cen, ln["fwhm"], follow,
                           -1 if py is None else py, -1 if px is None else px)) for (py, px) in lay["phases"]] for lay in layers]
        if not kk:
            return wb, per
        # compiled: each layer's light on the window's box, gated, without the clipped pixels and weighted
        # (ai5_sat_kern.blend_prod), ready to be added below; None where the window does not hold the trail
        wwin_, gt_, ya_, yb_, xa_, xb_ = wb[2:8]
        prods = []
        for lay, ws in zip(layers, per):
            T = None
            for w in ws:
                if w[0] != 0 or not w[1]:
                    continue
                if T is None:
                    T = np.zeros((yb_ - ya_, xb_ - xa_), np.float32)
                T.reshape(-1)[w[2]] = w[3]
            if T is not None:
                kk.blend_prod(T, gt_, wwin_, lay["orig"], lay["orig"].dtype.type(lay["sat"]), ya_, xa_)
            prods.append(T)
        return wb, prods

    for (ua, ub), (wb, per) in zip(spans, _each(measure, spans)):
        if wb[0] != 0:
            continue
        wwin, gt, ya, yb, xa, xb = wb[2:8]
        nwin += 1
        winsig = False
        for li, lay in enumerate(layers):
            if kk:
                if per[li] is not None:
                    winsig = True
                    accs[li][ya:yb, xa:xb] += per[li]
                continue
            T = np.zeros((yb - ya, xb - xa), np.float32)
            anysig = False
            for w in per[li]:
                if w[0] != 0 or not w[1]:                           # no window, or it does not hold the trail
                    continue
                anysig = True
                T.reshape(-1)[w[2]] = w[3]
            if anysig:
                winsig = True
                T *= gt
                T[lay["orig"][ya:yb, xa:xb] >= lay["sat"]] = 0.0    # a clipped pixel holds no trail light to take out
                accs[li][ya:yb, xa:xb] += T * wwin
        nsig += int(winsig)
        wacc[ya:yb, xa:xb] += wwin
        boxes.append((ya, yb, xa, xb))
    # Only the windows this trail touched (a whole-frame pass per trail, per channel, was a third of the run time on a
    # 45-trail colour frame). Windows overlap: a box is cleared once it is done, so the next one finds zeros there.
    for ya, yb, xa, xb in boxes:
        if kk:
            if not kk.any_pos(wacc, ya, yb, xa, xb):
                continue
            dbuf = np.empty((len(layers) if fitp is not None else 1, yb - ya, xb - xa), np.float32)
            for li, (lay, acc) in enumerate(zip(layers, accs)):
                kk.finish_layer(wacc, acc, lay["out"], lay["model"], ya, yb, xa, xb, dbuf[li if fitp is not None else 0], fitp is not None)
            if fitp is not None:
                kk.fitp_sub(fitp, dbuf, len(layers), ya, yb, xa, xb)
            wacc[ya:yb, xa:xb] = 0.0
            continue
        wb = wacc[ya:yb, xa:xb]
        pos = wb > 0
        if not pos.any():
            continue
        den = np.maximum(wb, 1e-6); diffs = []
        for lay, acc in zip(layers, accs):
            ab = acc[ya:yb, xa:xb]
            t = np.where(pos, ab / den, 0.0).astype(np.float32)
            ob = lay["out"][ya:yb, xa:xb]; mb = lay["model"][ya:yb, xa:xb]
            m0 = mb.copy() if fitp is not None else None
            ob -= t; mb += t
            if fitp is not None:
                diffs.append(mb - m0)
            ab[...] = 0.0
        if fitp is not None:
            fitp[ya:yb, xa:xb] -= np.mean(diffs, axis=0)
        wb[...] = 0.0
    return nwin, nsig


def _calm_window_np(img, lay, nrm, w_in, V, win):
    """The calming pass on one window of one layer, every phase of it: the reference (numpy) form of the compiled
    ai5_sat_kern.calm_window, and what runs without numba. -> pixels changed"""
    ua, ya, yb, xa, xb, yy, xx, uu, vv = win
    bx = lay["out"][ya:yb, xa:xb]; mod = lay["model"][ya:yb, xa:xb]
    if not (mod > 0).any():
        return 0
    inw = (uu >= ua) & (uu < ua + L / 2.0) & (np.abs(vv) <= V) & (img[ya:yb, xa:xb] != 0)
    gy, gx = np.gradient(mod.astype(np.float64))
    gv = np.abs(gx * nrm[0] + gy * nrm[1])                  # the model's slope across the trail, per px
    n_px = 0
    for (py, px) in lay["phases"]:
        sel = inw if py is None else inw & ((yy % 2) == py) & ((xx % 2) == px)
        sp = float(lay["S"][0, 0] if py is None else lay["S"][py, px])
        fl = sel & (np.abs(vv) > w_in) & (mod == 0)
        lo, hi = fl & (vv < 0), fl & (vv > 0)
        tg = sel & (mod > 3.0 * sp)
        if int(lo.sum()) < 12 or int(hi.sum()) < 12 or not tg.any():
            continue
        ml, mh = float(np.median(bx[lo])), float(np.median(bx[hi]))
        vl, vh = float(vv[lo].mean()), float(vv[hi].mean())
        sky = ml + (mh - ml) * (vv[tg] - vl) / (vh - vl)
        tt = mod[tg] / sp
        rough = np.sqrt(1.0 + (FLICK * tt) ** 2 + 0.02 * tt + (WIG * gv[tg] / sp) ** 2)
        dev = bx[tg] - sky
        k = np.clip((dev / (sp * rough) - 3.0) / 3.0, 0.0, 1.0)   # 0 = noise-sized or dark, 1 = a star
        g = 1.0 / rough
        new = dev * (g + (1.0 - g) * k * k * (3.0 - 2.0 * k))
        dark = new < 0                                      # and never darker than 2.5 sigma of the sky's noise
        new[dark] = -2.5 * sp * np.tanh(-new[dark] / (2.5 * sp))
        bx[tg] = sky + new
        n_px += int(tg.sum())
    return n_px


def calm_pass(img, layers, trails):
    """After every trail is out: where a BRIGHT trail was, the left-over is rougher than the sky (the trail flickered
    and wiggled pixel to pixel). Noise-sized left-overs are brought back to the sky's level. DARK ones always: nothing
    in the sky is darker than the sky. Bright ones unless they are large enough to be a star under the trail. The sky
    is fitted on the finished picture, on flank pixels no trail was taken from.

    Compiled: the windows of one trail are measured side by side and written afterwards. That is the same result as
    one after another: a window changes only its own pixels (those between its start and its middle, where the model
    is over 3 sigma) and reads, besides them, only flank pixels where the model is zero, which nothing here changes.
    Trails stay in turn: where two cross, the second reads what the first left."""
    n_px = 0
    kk = _kern()
    for t in trails:
        if t["peak"] < 6.0:
            continue
        w_in = t["w_in"]; V = w_in + 12.0
        nrm = np.array([-t["d"][1], t["d"][0]])
        if not kk:
            for win in windows(img.shape, t["c"], t["d"], t["u0"] - L, t["u1"] + L, V, L / 2.0):
                for lay in layers:
                    n_px += _calm_window_np(img, lay, nrm, w_in, V, win)
            continue
        cx, cy, dx, dy = float(t["c"][0]), float(t["c"][1]), float(t["d"][0]), float(t["d"][1])
        uas = []; ua = t["u0"] - L
        while ua < t["u1"] + L:
            uas.append(ua); ua += L / 2.0
        jobs = [(ua, lay) for ua in uas for lay in layers]

        def measure(j, cx=cx, cy=cy, dx=dx, dy=dy, V=V, w_in=w_in):
            ua, lay = j
            res = []
            for (py, px) in lay["phases"]:
                sp = float(lay["S"][0, 0] if py is None else lay["S"][py, px])
                res.append((sp, kk.calm_window(lay["out"], lay["model"], img, cx, cy, dx, dy, float(ua), float(ua + L), float(ua + L / 2.0),
                                               float(V), float(w_in), sp, -1 if py is None else py, -1 if px is None else px, FLICK, WIG)))
            return res

        for (ua, lay), res in zip(jobs, _each(measure, jobs)):
            if any(r[0] == 5 for (_sp, r) in res):                  # a value that is not finite: this window in numpy
                b = box(img.shape, t["c"], t["d"], ua, ua + L, V)
                if b is not None:
                    n_px += _calm_window_np(img, lay, nrm, w_in, V, (ua,) + b)
                continue
            for sp, r in res:
                if r[0] != 0:
                    continue
                rows, cols, sky, new = r[2:6]
                dark = new < 0                                      # and never darker than 2.5 sigma of the sky's noise
                new[dark] = -2.5 * sp * np.tanh(-new[dark] / (2.5 * sp))
                lay["out"][rows, cols] = sky + new
                n_px += int(r[1])
    return n_px


def run(x, ans, bayer=False, tau=0.12, follow=True, calm=True, extend=True, say=print, tick=None, stats=True):
    """x: (H, W) mono or raw mosaic, or (H, W, 3). ans: the stage-1 answer on the reduced frame.
    tick(done, total): called before every search for a line (progress in bands; it may raise to cancel the run).
    stats=False leaves out the per-trail core statistics (they are for the test sheets, not for the result).
    -> (result like x, model like x, trails, spikes left alone, seconds)"""
    t0 = time.time()
    color = x.ndim == 3
    img = x.mean(axis=2) if color else x                           # geometry and no-data: 0.0 in every channel
    R = 0.5 * (img.shape[0] / ans.shape[0] + img.shape[1] / ans.shape[1])
    phases = [(0, 0), (0, 1), (1, 0), (1, 1)] if bayer else [(None, None)]
    layers = []
    for k in range(3 if color else 1):
        o = np.ascontiguousarray(x[..., k]) if color else x
        M, S = phase_stats(o, bayer)
        layers.append(dict(orig=o, out=o.copy(), model=np.zeros_like(o), M=M, S=S, phases=phases, sat=0.98 * float(o.max())))
    fitp = img.copy() if color else layers[0]["out"]                # what the line fits look at
    Mf, Sf = phase_stats(img, bayer)
    sig = float(Sf.mean())
    bands, thick_px = lines_from_answer(ans, tau)
    say("frame %dx%d, %s, sky sigma %.3g | %d band(s) from the stage-1 answer (x%.2f)" % (
        img.shape[1], img.shape[0], "3 channels" if color else ("raw Bayer, phase by phase" if bayer else "mono"), sig, len(bands), R))
    if thick_px:
        say("  a PATCH in the stage-1 answer (%d reduced px, thicker than %d px every way) is no line: left out" % (thick_px, THICK))
    trails = []; spikes = []; work = {}
    for i, b in enumerate(bands):
        c = (np.asarray(b["c"]) + 0.5) * R - 0.5
        d = np.asarray(b["d"], np.float64)
        # places to look for a line: the band the network marked, then any stretch found along a trail's line that
        # turned out to be ANOTHER trail (see below). Each place is peeled until no line is left in it.
        seeds = [dict(c=c, d=d, u0=b["u0"] * R, u1=b["u1"] * R, ws=float(max(10.0, b["hw"] * R + 8.0)), smax=0.06, ext=extend, tries=12, depth=0)]
        nseed = 0
        while seeds:
            sd = seeds.pop(0)
            for peel in range(sd["tries"]):
                if tick is not None:
                    tick(i, len(bands))
                ln = fit_line(fitp, img, Mf, Sf, sd["c"], sd["d"], sd["u0"], sd["u1"], sd["ws"], smax=sd["smax"])
                if ln is None:
                    break
                lo, hi = frame_span(img.shape, ln["c"], ln["d"])
                if sd["ext"]:                                       # follow the line across the whole frame
                    ln2 = fit_line(fitp, img, Mf, Sf, ln["c"], ln["d"], lo + L, hi - L, max(6.0, 2.0 * ln["fwhm"] + 3.0), smax=0.004)
                else:
                    ln2 = fit_line(fitp, img, Mf, Sf, ln["c"], ln["d"], ln["u0"] + L / 2.0, ln["u1"] - L / 2.0, max(6.0, 2.0 * ln["fwhm"] + 3.0), smax=0.004)
                ln2 = ln2 or ln
                # A floor. Peeling went on to "lines" of 0.5 - 0.7 sigma, 4 - 9 px wide, on the Orion nebula (structure, or
                # peaks that line up by chance) and took light out there. Below 1 sigma per pixel a trail does not show
                # in a sub and the stacker's rejection has nothing to reject.
                # (fit_line applies it and moves on to the next-best line; a line that fails here ends the place)
                if ln2["peak"] < 1.0 or ln2["n"] < (5 if ln2["peak"] < 3.0 else 3):
                    break
                sp = spike_guard(img, ln2, float(Mf.mean()), sig)
                if sp is not None:
                    spikes.append(sp)
                    say("  band %d: a DIFFRACTION SPIKE of the star at (%.0f, %.0f), left alone: %s" % (i, sp["x"], sp["y"], sp["why"]))
                    break
                same = [t for t in trails if abs(float((ln2["c"] - t["c"]) @ np.array([-t["d"][1], t["d"][0]]))) < 2.0
                        and abs(t["d"][0] * ln2["d"][1] - t["d"][1] * ln2["d"][0]) < 0.004]
                if same and ln2["peak"] < 0.15 * max(t["peak"] for t in same):   # the left-over of a trail already taken out
                    break
                w_in = float(np.clip(2.5 * ln2["fwhm"] + 3.0, 6.0, 30.0))
                om = on_map(fitp, img, Mf, Sf, ln2, w_in, (max(lo, ln2["u0"] - 3 * L), min(hi, ln2["u1"] + 3 * L)))
                if om is None or not om["ivs"]:
                    break
                # ONE trail per round. Stretches more than 256 px from the main group may be another satellite on
                # nearly the same line (the Orion sub: two geostationary ones 0.17 deg apart; one line through both
                # left the shorter one up to 1.5 px off, its ON map broke into pieces and 540 px of a 1.4 - 2 sigma
                # trail stayed). Such a group is fitted on its own: if its line is not this one (more than 0.5 px
                # off) it becomes a place of its own, and the main group is fitted again without it. A group too
                # short to fit, or on this line, is taken now with this line.
                parts = []
                for v_ in om["ivs"]:
                    if parts and v_["ia"] - parts[-1][-1]["ib"] < 256.0:
                        parts[-1].append(v_)
                    else:
                        parts.append([v_])
                main = max(range(len(parts)), key=lambda k: max(v_["ib"] - v_["ia"] for v_ in parts[k]))
                nrm = np.array([-ln2["d"][1], ln2["d"][0]])

                def off_of(lk, qs):                                 # how far line lk runs from the common line at u = qs
                    sh = float((lk["c"] - ln2["c"]) @ ln2["d"])
                    return [abs(float((lk["c"] + lk["d"] * (q - sh) - ln2["c"] - ln2["d"] * q) @ nrm)) for q in qs]
                keep_far = []; other = {-1: [], 1: []}
                for k, pt in enumerate(parts):
                    if k == main:
                        continue
                    ka, kb = pt[0]["ia"], pt[-1]["ib"]
                    lk = fit_line(fitp, img, Mf, Sf, ln2["c"], ln2["d"], max(lo + L, ka - L), min(hi - L, kb + L), max(4.0, ln2["fwhm"] + 2.0), smax=0.006)
                    if lk is not None and max(off_of(lk, (ka, 0.5 * (ka + kb), kb))) > 0.5:
                        other[-1 if k < main else 1].append((ka, kb))
                    else:
                        keep_far += pt
                jobs = []
                n_other = len(other[-1]) + len(other[1])
                ma, mb = parts[main][0]["ia"], parts[main][-1]["ib"]
                if n_other:
                    l3 = fit_line(fitp, img, Mf, Sf, ln2["c"], ln2["d"], max(lo + L, ma + L / 2.0), min(hi - L, mb - L / 2.0), max(4.0, ln2["fwhm"] + 2.0), smax=0.006)
                    if l3 is not None and max(off_of(l3, (ma, 0.5 * (ma + mb), mb))) <= 2.0:
                        w3 = float(np.clip(2.5 * l3["fwhm"] + 3.0, 6.0, 30.0))
                        om3 = on_map(fitp, img, Mf, Sf, l3, w3, (max(lo, ma - 3 * L), min(hi, mb + 3 * L)))
                        if om3 is not None and om3["ivs"]:
                            jobs.append((l3, om3, w3, " | fitted again without %d other trail(s) on its line" % n_other))
                    for side in (-1, 1):
                        if other[side] and sd["depth"] < 2 and nseed < 6:
                            ka, kb = other[side][0][0], other[side][-1][1]
                            seeds.append(dict(c=ln2["c"].copy(), d=ln2["d"].copy(), u0=max(lo + L, ka - L / 2.0), u1=min(hi - L, kb + L / 2.0),
                                              ws=max(6.0, ln2["fwhm"] + 4.0), smax=0.006, ext=False, tries=3, depth=sd["depth"] + 1))
                            nseed += 1
                if not jobs:
                    jobs.append((ln2, dict(om, ivs=parts[main]), w_in, ""))
                if keep_far:
                    jobs.append((dict(ln2), dict(om, ivs=keep_far), w_in, " (far stretches on the same line)"))
                nsig_all = 0
                for lnx, omx, wx, note in jobs:
                    on_len = float(sum(v["ib"] - v["ia"] for v in omx["ivs"]))
                    if on_len < (ASPECT if lnx["fwhm"] <= 8.0 else ASPECT_WIDE) * lnx["fwhm"]:   # e.g. 41 px long and 50 px wide, on M42's core
                        say("  band %d: %.0f px long, %.1f px wide (%.1f sigma): not the shape of a trail, left alone" % (i, on_len, lnx["fwhm"], lnx["peak"]))
                        continue
                    nwin, nsig = remove_line(img, layers, lnx, omx, follow, wx, work, fitp if color else None)
                    lnx.update(band=i, nwin=nwin, nsig=nsig, w_in=wx, ivs=omx["ivs"], on_px=float(sum(v["ib"] - v["ia"] for v in omx["ivs"])))
                    trails.append(lnx); nsig_all += nsig
                    say("  band %d%s, trail %d: %.2f deg, width %.1f px, peak %.1f sigma, line through %d windows to %.2f px | ON for %.0f px in %d stretch(es)%s | taken out in %d of %d windows%s" % (
                        i, "" if sd["depth"] == 0 else " (another trail on a found line)", peel, float(np.degrees(np.arctan2(lnx["d"][1], lnx["d"][0]))), lnx["fwhm"], lnx["peak"], lnx["n"], lnx["rms"], lnx["on_px"], len(omx["ivs"]),
                        "".join(" [%s%.0f..%.0f%s]" % ("|" if v["real"][0] else "", v["ia"], v["ib"], "|" if v["real"][1] else "") for v in omx["ivs"][:6]), nsig, nwin, note))
                if nsig_all == 0:
                    break
    ncalm = calm_pass(img, layers, trails) if (calm and trails) else 0
    dt = time.time() - t0
    if color:
        out = np.stack([lay["out"] for lay in layers], 2); model = np.stack([lay["model"] for lay in layers], 2)
    else:
        out, model = layers[0]["out"], layers[0]["model"]
    for t in (trails if stats else ()):                             # how clean is the core? against the sky right beside it
        cv_, fv_ = [], []
        for ua, ya, yb, xa, xb, yy, xx, uu, vv in windows(img.shape, t["c"], t["d"], t["u0"], t["u1"], t["w_in"] + 12.0, L):
            inw = (uu >= ua) & (uu < ua + L) & (img[ya:yb, xa:xb] != 0)
            for lay in layers:
                okc = inw & (np.abs(vv) <= 1.0) & (lay["model"][ya:yb, xa:xb] > 0)
                okf = inw & (np.abs(vv) > t["w_in"] + 2.0) & (lay["model"][ya:yb, xa:xb] == 0)
                if int(okc.sum()) > 20 and int(okf.sum()) > 50:
                    zz = (lay["out"][ya:yb, xa:xb] - lay["M"][yy % 2, xx % 2]) / lay["S"][yy % 2, xx % 2]
                    f0 = float(np.median(zz[okf]))
                    cv_.append(zz[okc] - f0); fv_.append(zz[okf] - f0)
        if cv_:
            cv_ = np.concatenate(cv_); fv_ = np.concatenate(fv_)
            t["core_med"], t["core_sc"] = med_sig(cv_); t["flank_sc"] = med_sig(fv_)[1]
            t["core_min"] = float(cv_.min())
    return out, model, trails, spikes, dt, bands, (fitp, img, Mf, Sf, R, sig, layers, ncalm)


def clip_mask(shape, layers):
    """Where a removed trail was brighter than 3 sigma of its own phase's noise, in any channel -> bool (H, W).
    For the stacker's trail -> 0.0 clip: the faint wings are taken out by the subtraction, the bright core carries
    the trail's own photon noise and is better left out of the stack. layers: the last value run() returns holds
    them (index 6)."""
    mask = np.zeros((int(shape[0]), int(shape[1])), bool)
    for lay in layers:
        thr = np.tile(3.0 * lay["S"], (mask.shape[0] // 2 + 1, mask.shape[1] // 2 + 1))[:mask.shape[0], :mask.shape[1]]
        mask |= lay["model"] > thr
    return mask
