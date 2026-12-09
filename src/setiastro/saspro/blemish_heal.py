# src/setiastro/saspro/blemish_heal.py
# SetiAstro Suite Pro - Copyright (c) Franklin Marek / www.setiastro.com
# Licensed under the GNU General Public License v3.0 (GPLv3)
"""Blemish Blaster heal (Frank, 2026-12-09).

Whatever is inside the circle is bad - a star, a streak, a smudge, a
reflection, a gradient line - so every pixel there is rewritten and none of
them is ever read.

    result = S + M

S is one disc copied from elsewhere in the image. It brings the texture, grain
and structure. M is the harmonic membrane (the Laplace solution) of T - S on
the circle's edge, where T is the image just outside the circle. The result
therefore equals the image exactly at the edge, so there is no seam, no ring
and no level step. Inside, it keeps the source's own grain. This is
gradient-domain ("healing brush") cloning, after Perez, Gangnet & Blake 2003.

The edge matches in level but not in slope. When a halo or glow runs past
the circle, the outside keeps falling while the inside stays flat at the
edge level, and the eye sees that bend as a disc (Frank, IC 434, r = 130).
Feather therefore grows OUTWARD: the disc out to r (1 + feather) is healed,
and a band outside the circle fades back to the original. A feather inside
the circle would blend the junk back in and make a bright ring.

The source is chosen from pixels outside the circle only:
  band    the ring just outside the edge, target vs source, smoothed and with
          a plane removed (the membrane absorbs a plane for free)
  struct  mid-scale structure inside the source vs the structure the
          surroundings predict at each spot. That prediction is the band's
          local structure energy, interpolated into the circle. A quiet spot
          must not be given a blob, a filament or a star.
  grain   fine noise inside the source vs in the band
The search runs on a grid reduced so the circle is about 20 px in radius.

Tested on a real SII master, with junk injected into seven kinds of terrain
(smooth sky, wisps, bright nebula, a dark-cloud edge, the frame corner):
  - worst seam step 2.1 sigma, against 7.5-9.2 for the old median-of-3 heal
  - grain inside 0.98 of the surroundings, against about 0.8
Multiscale PatchMatch (Content-Aware Fill style) lost on this data. Noise
dominates its patch distances, so it prefers low-noise, darker patches and
fills with flat discs.
"""
from __future__ import annotations

import math

import cv2
import numpy as np
from numba import njit

__all__ = ["heal_disc", "outer_radius", "choose_source", "membrane", "warm_up"]


# ---------------------------------------------------------------------------
# Harmonic membrane: geometric multigrid on a masked grid
# ---------------------------------------------------------------------------
# Solves  c_p*u_p - sum(u_n) = f_p  on hole pixels.  The n are the
# 4-neighbours inside the array and c_p is their count, so the array edge is
# Neumann.  Pixels outside the hole are fixed (Dirichlet) values.

@njit(nogil=True, cache=True)
def _gs(u, f, hole, iters):
    """Red-black Gauss-Seidel sweeps over the hole pixels."""
    H, W = u.shape
    for _ in range(iters):
        for color in range(2):
            for y in range(H):
                for x in range((y + color) & 1, W, 2):
                    if hole[y, x]:
                        s = f[y, x]
                        c = 0
                        if y > 0:
                            s += u[y - 1, x]
                            c += 1
                        if y < H - 1:
                            s += u[y + 1, x]
                            c += 1
                        if x > 0:
                            s += u[y, x - 1]
                            c += 1
                        if x < W - 1:
                            s += u[y, x + 1]
                            c += 1
                        if c > 0:
                            u[y, x] = s / c


@njit(nogil=True, cache=True)
def _residual(u, f, hole, r):
    """r = f - A u on the hole (0 elsewhere).  Returns max |r|."""
    H, W = u.shape
    m = 0.0
    for y in range(H):
        for x in range(W):
            if hole[y, x]:
                s = 0.0
                c = 0
                if y > 0:
                    s += u[y - 1, x]
                    c += 1
                if y < H - 1:
                    s += u[y + 1, x]
                    c += 1
                if x > 0:
                    s += u[y, x - 1]
                    c += 1
                if x < W - 1:
                    s += u[y, x + 1]
                    c += 1
                v = f[y, x] - (c * u[y, x] - s)
                r[y, x] = v
                if abs(v) > m:
                    m = abs(v)
            else:
                r[y, x] = 0.0
    return m


@njit(nogil=True, cache=True)
def _restrict(r, hole, r2, hole2):
    """2x2 sum of the residual.  A coarse cell is unknown only when all
    four fine pixels are hole pixels.  Any-coarsening makes the coarse
    domain overhang the fine one, and the V-cycle diverges."""
    H, W = r.shape
    H2, W2 = r2.shape
    for Y in range(H2):
        for X in range(W2):
            s = 0.0
            all_h = True
            for dy in range(2):
                for dx in range(2):
                    y = 2 * Y + dy
                    x = 2 * X + dx
                    if y < H and x < W:
                        s += r[y, x]
                        if not hole[y, x]:
                            all_h = False
                    else:
                        all_h = False
            if all_h:
                r2[Y, X] = s
            else:
                r2[Y, X] = 0.0
            hole2[Y, X] = all_h


def _vcycle(u, f, hole):
    H, W = u.shape
    if H <= 12 or W <= 12 or int(np.count_nonzero(hole)) <= 64:
        _gs(u, f, hole, 300)
        return
    _gs(u, f, hole, 2)
    r = np.empty_like(u)
    _residual(u, f, hole, r)
    H2, W2 = (H + 1) // 2, (W + 1) // 2
    r2 = np.empty((H2, W2), np.float64)
    hole2 = np.empty((H2, W2), np.bool_)
    _restrict(r, hole, r2, hole2)
    if hole2.any():
        e2 = np.zeros((H2, W2), np.float64)
        _vcycle(e2, r2, hole2)
        e = cv2.resize(e2, (W2 * 2, H2 * 2), interpolation=cv2.INTER_LINEAR)[:H, :W]
        u[hole] += e[hole]
    _gs(u, f, hole, 2)


def membrane(b, hole, max_cycles: int = 30) -> np.ndarray:
    """Harmonic fill of `hole` from the known pixels of `b`.

    The hole's own values in `b` are never read.  Returns a float64 copy of
    `b` with the hole filled.  It converges to 1e-6 of the known values'
    range, which is 1e-4 sigma of the noise or better on real data.
    """
    hole = np.ascontiguousarray(hole, dtype=np.bool_)
    u = np.array(b, dtype=np.float64, copy=True)
    if not hole.any():
        return u
    # The boundary data: known pixels that touch the hole.  Only these enter
    # the solution, so only these may set the start value and the tolerance
    # (other box pixels can hold anything, e.g. a source box overlapping junk).
    edge = np.zeros_like(hole)
    edge[1:, :] |= hole[:-1, :]
    edge[:-1, :] |= hole[1:, :]
    edge[:, 1:] |= hole[:, :-1]
    edge[:, :-1] |= hole[:, 1:]
    edge &= ~hole
    known = u[edge]
    if known.size == 0:
        u[hole] = 0.0
        return u
    tol = 1e-6 * max(float(known.max()) - float(known.min()), 1e-12)
    u[hole] = float(np.median(known))
    f = np.zeros_like(u)
    r = np.empty_like(u)
    res = _residual(u, f, hole, r)
    cycles = 0
    while res > tol and cycles < max_cycles:
        _vcycle(u, f, hole)
        res = _residual(u, f, hole, r)
        cycles += 1
    return u


# ---------------------------------------------------------------------------
# Source search
# ---------------------------------------------------------------------------
_RINGS = ((2.3, 16, 0.0), (3.0, 24, 0.5), (4.0, 32, 0.0), (5.5, 40, 0.5))


def _offsets(cx, cy, r, H, W, need):
    """Candidate source centres on rings 2.3-5.5 r out.  A source's disc and
    band never overlap the target circle, and they lie wholly in the image."""
    out = []
    for mult, n_ang, phase in _RINGS:
        d = mult * r + 3
        for k in range(n_ang):
            a = 2.0 * math.pi * (k + phase) / n_ang
            ox, oy = int(round(math.cos(a) * d)), int(round(math.sin(a) * d))
            sx, sy = cx + ox, cy + oy
            if need <= sx < W - need and need <= sy < H - need:
                out.append((ox, oy))
    return out


def _guide(image, channels, y0, y1, x0, x1):
    """float32 mean of the processed channels over a box, no-data as 0."""
    if image.ndim == 2:
        a = np.array(image[y0:y1, x0:x1], dtype=np.float32)
    else:
        chans = [c for c in (channels or range(image.shape[2])) if 0 <= c < image.shape[2]] or [0]
        a = np.array(image[y0:y1, x0:x1, chans[0]], dtype=np.float32)
        for c in chans[1:]:
            a += image[y0:y1, x0:x1, c]
        if len(chans) > 1:
            a /= float(len(chans))
    return np.nan_to_num(a, copy=False, nan=0.0, posinf=0.0, neginf=0.0)


def _disc(y0, y1, x0, x1, cx, cy, r):
    yy, xx = np.ogrid[y0:y1, x0:x1]
    return ((xx - cx) ** 2 + (yy - cy) ** 2) <= r * r


def choose_source(image, channels, cx, cy, r):
    """Best source offset (ox, oy) for healing the circle (cx, cy, r), or
    None when no candidate disc fits in the image.  Reads no pixel inside
    the circle."""
    H, W = image.shape[:2]
    r = int(r)
    bwf = max(3, int(round(r * 0.25)))          # band width, full res
    f = max(1, int(round(r / 20.0)))            # search-grid reduction
    # slack of 2f: reduced-grid windows round outward by up to one cell
    offs = _offsets(cx, cy, r, H, W, r + bwf + 2 * f + 1)
    if not offs:
        return None
    xs = [cx] + [cx + o[0] for o in offs]
    ys = [cy] + [cy + o[1] for o in offs]
    pad = r + bwf + 4 * f + 8
    x0, x1 = max(0, min(xs) - pad), min(W, max(xs) + pad + 1)
    y0, y1 = max(0, min(ys) - pad), min(H, max(ys) + pad + 1)
    box = _guide(image, channels, y0, y1, x0, x1)

    # The target circle is never read: pre-fill it with its membrane.
    hy0, hy1 = max(0, cy - r - 2), min(H, cy + r + 3)
    hx0, hx1 = max(0, cx - r - 2), min(W, cx + r + 3)
    hole = _disc(hy0, hy1, hx0, hx1, cx, cy, r)
    sub = box[hy0 - y0:hy1 - y0, hx0 - x0:hx1 - x0]
    sub[...] = membrane(sub, hole).astype(np.float32)

    # Noise sigma from the surroundings (outside the circle)
    gy0, gy1 = max(y0, cy - 2 * r - bwf), min(y1, cy + 2 * r + bwf + 1)
    gx0, gx1 = max(x0, cx - 2 * r - bwf), min(x1, cx + 2 * r + bwf + 1)
    reg = box[gy0 - y0:gy1 - y0, gx0 - x0:gx1 - x0]
    hp = reg - cv2.GaussianBlur(reg, (0, 0), 1.0)
    outside = ~_disc(gy0, gy1, gx0, gx1, cx, cy, r + 2)
    v = hp[outside]
    if v.size > 250000:
        v = v[:: int(math.ceil(v.size / 250000))]
    sig_full = 1.4826 * float(np.median(np.abs(v - np.median(v)))) if v.size else 0.0
    sig_full = max(sig_full, 1e-12)

    # Reduced grid
    if f > 1:
        Hs, Ws = box.shape[0] // f, box.shape[1] // f
        sm = cv2.resize(box[:Hs * f, :Ws * f], (Ws, Hs), interpolation=cv2.INTER_AREA)
    else:
        sm = box
    sig = sig_full / f
    rs = r / f
    bw = max(2.0, bwf / f)
    Rs = int(math.ceil(rs + bw))
    s_det = max(1.5, rs / 4.0)
    det = cv2.GaussianBlur(sm, (0, 0), 1.0) - cv2.GaussianBlur(sm, (0, 0), s_det)
    E = cv2.GaussianBlur(det * det, (0, 0), max(1.0, s_det / 2.0))
    Lb = cv2.GaussianBlur(sm, (0, 0), max(1.0, bw / 3.0))
    P = Rs + 2
    Lb = np.pad(Lb, P, mode="constant", constant_values=np.nan)
    E = np.pad(E, P, mode="constant", constant_values=np.nan)
    det = np.pad(det, P, mode="constant", constant_values=np.nan)

    tcx = (cx - x0 - (f - 1) / 2.0) / f
    tcy = (cy - y0 - (f - 1) / 2.0) / f
    yy, xx = np.mgrid[-Rs:Rs + 1, -Rs:Rs + 1].astype(np.float64)
    d = np.hypot(xx - (tcx - math.floor(tcx)), yy - (tcy - math.floor(tcy)))
    inner = d <= rs
    ring = (d > rs) & (d <= rs + bw)

    def win(a, X, Y):
        ix, iy = int(math.floor(X)) + P, int(math.floor(Y)) + P
        return a[iy - Rs:iy + Rs + 1, ix - Rs:ix + Rs + 1]

    Tw = win(Lb, tcx, tcy)
    band = ring & np.isfinite(Tw)
    use_band = int(band.sum()) >= 8
    if use_band:
        A = np.c_[np.ones(int(band.sum())), xx[band], yy[band]]
        Ap = np.linalg.pinv(A)
        Tb = Tw[band].astype(np.float64)
    # structure the surroundings predict inside the circle
    ET = win(E, tcx, tcy).astype(np.float64)
    known = np.isfinite(ET) & ~inner
    fillv = float(np.median(ET[known])) if known.any() else 0.0
    E_exp = membrane(np.where(known, ET, fillv), inner)[inner]
    floor2 = (0.7 * sig) ** 2
    lim = 4.0 * np.sqrt(E_exp + floor2)

    rows = []
    for ox, oy in offs:
        sX, sY = tcx + ox / f, tcy + oy / f
        s_band = 0.0
        if use_band:
            diff = Tb - win(Lb, sX, sY)[band]
            res = diff - A @ (Ap @ diff)
            s_band = float(np.sqrt(np.mean(res * res))) / sig
        ES = win(E, sX, sY)[inner].astype(np.float64)
        lr = np.log((ES + floor2) / (E_exp + floor2))
        s_struct = float(np.mean(np.maximum(lr, 0.0)) + 0.25 * np.mean(np.maximum(-lr, 0.0)))
        dS = win(det, sX, sY)[inner].astype(np.float64)
        s_out = float(np.mean(np.abs(dS) > lim))
        rows.append((s_band + 3.0 * s_struct + 40.0 * s_out, ox, oy))
    rows.sort(key=lambda t: t[0])

    # Grain at full resolution, for the best few only
    R = r + bwf

    def grain(X, Y, mask_r_lo, mask_r_hi):
        wy0, wy1 = max(y0, Y - R), min(y1, Y + R + 1)
        wx0, wx1 = max(x0, X - R), min(x1, X + R + 1)
        w = box[wy0 - y0:wy1 - y0, wx0 - x0:wx1 - x0]
        g = w - cv2.GaussianBlur(w, (0, 0), 1.2)
        yy2, xx2 = np.ogrid[wy0:wy1, wx0:wx1]
        dd = (xx2 - X) ** 2 + (yy2 - Y) ** 2
        m = (dd > mask_r_lo * mask_r_lo) & (dd <= mask_r_hi * mask_r_hi) if mask_r_lo >= 0 \
            else dd <= mask_r_hi * mask_r_hi
        vals = g[m]
        return float(np.sqrt(np.mean(vals.astype(np.float64) ** 2))) if vals.size else 0.0

    T_fine = grain(cx, cy, r + 1, R)
    best, best_s = None, np.inf
    for score, ox, oy in rows[:6]:
        S_fine = grain(cx + ox, cy + oy, -1, r - 2 if r > 4 else r)
        s_grain = abs(math.log((S_fine + 1e-20) / (T_fine + 1e-20))) if T_fine > 0 else 0.0
        tot = score + 6.0 * s_grain
        if tot < best_s:
            best_s, best = tot, (ox, oy)
    return best


# ---------------------------------------------------------------------------
# Heal
# ---------------------------------------------------------------------------
def outer_radius(radius, feather=0.0) -> int:
    """Outer edge of the feather band: heal_disc changes nothing beyond it."""
    r = max(1, int(radius))
    return r + int(round(r * min(max(float(feather), 0.0), 1.0)))


def _blend(T, P, w, core_done, split=1.5):
    """T + w (P - T), keeping the grain.

    A plain cross-fade of two independent noise fields lowers the grain by
    up to 1/sqrt(2) at w = 0.5, which shows as a smooth ring.  So only the
    smooth part is cross-faded; the fine part (below `split` px) is mixed
    with weights normalised to keep its variance.  Where the circle is fully
    rebuilt (`core_done`) T is replaced by P before blurring, so the blur
    never reads the circle's contents either.
    """
    Tc = np.where(core_done, P, T)
    lt = cv2.GaussianBlur(Tc, (0, 0), split)
    lp = cv2.GaussianBlur(P, (0, 0), split)
    nrm = np.sqrt((1.0 - w) ** 2 + w ** 2)
    res = lt + w * (lp - lt) + ((1.0 - w) * (Tc - lt) + w * (P - lp)) / nrm
    return np.where(w >= 1.0, P, np.where(w <= 0.0, T, res))


def heal_disc(image, cx, cy, radius, channels=None, opacity=1.0, offset="auto",
              feather=0.0):
    """Heal the circle (cx, cy, radius) of `image`.

    image   : HxW or HxWxC float array; not modified
    channels: channel indices to heal (default all); the others are copied
    opacity : 1 = full heal; less leaves part of the original
    offset  : "auto" to search, a fixed (ox, oy), or None for a smooth fill
    feather : soft band OUTSIDE the circle, as a share of the radius (0-1).
              The disc out to outer_radius() is healed; inside the circle
              the heal is used in full, and across the band it fades back
              to the original.  This hides a glow or halo the circle did
              not take in.  Nothing inside the circle is read either way.

    Returns (y0, x0, patch).  patch is a float32 copy of the heal's
    bounding box (2 px margin, clipped to the image).  Only pixels within
    outer_radius() of the centre differ from the input.
    """
    H, W = image.shape[:2]
    cx, cy, r = int(cx), int(cy), max(1, int(radius))
    R = outer_radius(r, feather)
    m = 2
    y0, y1 = max(0, cy - R - m), min(H, cy + R + m + 1)
    x0, x1 = max(0, cx - R - m), min(W, cx + R + m + 1)
    patch = np.array(image[y0:max(y0, y1), x0:max(x0, x1)], dtype=np.float32)
    if y1 <= y0 or x1 <= x0:
        return y0, x0, patch
    hole = _disc(y0, y1, x0, x1, cx, cy, R)
    if not hole.any():
        return y0, x0, patch

    if image.ndim == 2:
        planes = [None]
    else:
        C = image.shape[2]
        planes = [c for c in (range(C) if channels is None else channels) if 0 <= c < C]
        if not planes:
            return y0, x0, patch

    if isinstance(offset, str):
        offset = choose_source(image, None if planes == [None] else planes, cx, cy, R)
    if offset is not None:
        ox, oy = int(offset[0]), int(offset[1])
        sy = np.clip(np.arange(y0, y1) + oy, 0, H - 1)[:, None]
        sx = np.clip(np.arange(x0, x1) + ox, 0, W - 1)[None, :]

    # Weight of the heal: `op` inside the circle, smoothstep down to 0 at R.
    op = float(min(max(opacity, 0.0), 1.0))
    yy, xx = np.mgrid[y0:y1, x0:x1]
    d = np.sqrt((xx - cx) ** 2.0 + (yy - cy) ** 2.0)
    if R > r:
        t = np.clip((R - d) / float(R - r), 0.0, 1.0)
        wgt = op * t * t * (3.0 - 2.0 * t)
    else:
        wgt = np.full(d.shape, op)
    wgt[~hole] = 0.0
    core_done = hole & (wgt >= 1.0)

    clean = lambda a: np.nan_to_num(a.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    for c in planes:
        T = clean(image[y0:y1, x0:x1] if c is None else image[y0:y1, x0:x1, c])
        if offset is None:
            fill = membrane(T, hole)
        else:
            S = clean(image[sy, sx] if c is None else image[sy, sx, c])
            fill = S + membrane(T - S, hole)
        out = patch if c is None else patch[..., c]
        if core_done.sum() == hole.sum():
            out[hole] = fill[hole]
        else:
            out[hole] = _blend(T, fill, wgt, core_done)[hole]
    return y0, x0, patch


def warm_up() -> None:
    """Compile or load the numba kernels.  The first compiled call in a
    process costs about a second; do it before the user's first click."""
    a = np.zeros((24, 24), np.float32)
    a[::2, ::2] = 1.0
    heal_disc(a, 12, 12, 4, offset=None)
