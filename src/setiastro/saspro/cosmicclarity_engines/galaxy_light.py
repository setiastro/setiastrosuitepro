# src/setiastro/saspro/cosmicclarity_engines/galaxy_light.py
# SetiAstro Suite Pro -- Dark Star: the light of catalogued galaxies, so star removal leaves them alone.
#
# Copyright (c) 2026 Franklin Marek / SetiAstro
"""
A small round galaxy looks like a star to a star remover. Where the image is plate-solved, a catalogue says which of the
"stars" are galaxies: their light is measured here, taken out before star removal, and put back afterwards.

    light, used, facts = galaxy_light(image, galaxies, stars)

One galaxy is a falling profile (the median of each ring) on ellipses that may turn and flatten outwards, plus the light
that has a twin across its centre (arms, bars, discs), plus the image's own innermost pixels. Medians and twins are what a
foreground star does not have, so the stars on a galaxy stay in the image and are removed as usual.

What keeps it honest (each from a real frame, 2026-12-31):
  * the light is never above the image, so putting it back can never add anything that was not there;
  * the sky under a galaxy is a tilted plane, and a galaxy ends where its rings become lopsided: near a bright star the
    glare is not the galaxy's (it came back as faint discs);
  * under a star the galaxy continues as it does around the star, not as the ideal ellipse does;
  * known stars (Gaia), when given, stay out of the fit; one that sits on the nucleus is not copied with it, and a
    catalogue row that is only a star is left out.

numpy, OpenCV and numba only: no Qt, no network. galaxy_protect.py finds the galaxies. Where there is no numba (the
Siril script), numpy does what its three loops do, with the same result, about three times slower.
"""

from __future__ import annotations

import concurrent.futures as cf
import math
import os

import cv2
import numpy as np

_RINGS = np.r_[0, np.arange(1.0, 6.0, 1.0), 6.0 * 1.13 ** np.arange(0, 60)]      # ring edges, px
OUT = 1e9                                                                        # a radius that belongs to no ring


def _compiled(plain=None):
    """Compile a function with numba. Without numba: `plain`, which does the same with numpy, or the function as it is."""
    def pick(f):
        try:
            from numba import njit
        except ImportError:
            return plain or f
        return njit(nogil=True, cache=True)(f)
    return pick


def _edges(radius):
    return _RINGS[:max(5, int(np.searchsorted(_RINGS, radius)) + 1)]


def _elliptic_radius(yy, xx, cx, cy, q, angle):
    c, s = np.cos(angle), np.sin(angle)
    u = (xx - cx) * c + (yy - cy) * s
    v = -(xx - cx) * s + (yy - cy) * c
    return np.sqrt(u * u * q + v * v / q)


def _group_medians_np(key, val, n, least):
    k = np.nonzero((key >= 0) & (key < n))[0]
    k = k[np.lexsort((val[k], key[k]))]
    v = val[k].astype(np.float64)
    cnt = np.bincount(key[k], minlength=n)
    a = np.cumsum(cnt) - cnt
    out = np.full(n, np.nan)
    j = np.nonzero((cnt >= least) & (cnt > 0))[0]
    out[j] = 0.5 * (v[a[j] + (cnt[j] - 1) // 2] + v[a[j] + cnt[j] // 2])
    return out


@_compiled(_group_medians_np)
def _group_medians(key, val, n, least):
    """The median of the values of each key 0..n-1 (nan with fewer than `least` of them); other keys are ignored."""
    cnt = np.zeros(n + 1, np.int64)
    for i in range(len(key)):
        if 0 <= key[i] < n:
            cnt[key[i] + 1] += 1
    for j in range(n):
        cnt[j + 1] += cnt[j]
    pos = cnt.copy()
    o = np.empty(cnt[n], np.float64)
    for i in range(len(key)):
        if 0 <= key[i] < n:
            o[pos[key[i]]] = val[i]
            pos[key[i]] += 1
    out = np.full(n, np.nan)
    for j in range(n):
        a = cnt[j]
        m = cnt[j + 1] - a
        if m >= least and m > 0:
            v = np.sort(o[a:a + m])
            out[j] = 0.5 * (v[(m - 1) // 2] + v[m // 2])
    return out


def _ring_medians(rad, val, edges):
    """The median of val in each ring (nan where a ring is empty)."""
    return _group_medians(np.searchsorted(edges, rad.ravel(), side="right") - 1, val.ravel(), len(edges) - 1, 1)


# ---------------------------------------------------------------------------------------------------------------------
# The ellipse: which centre, flattening and angle make the pixels a falling profile
# ---------------------------------------------------------------------------------------------------------------------
def _misfit_np(Y, X, V, e, m, cap, cx, cy, q, t):
    n = len(e) - 1
    c, s = math.cos(t), math.sin(t)
    dx, dy = X - cx, Y - cy
    r = np.sqrt((dx * c + dy * s) ** 2 * q + (dy * c - dx * s) ** 2 / q)
    k = np.minimum(np.searchsorted(e, r, side="right") - 1, n).astype(np.int16)
    o = V[np.argsort(k, kind="stable")]
    cnt = np.bincount(k, minlength=n + 1)[:n]
    a = np.cumsum(cnt) - cnt
    j = np.nonzero(cnt)[0]
    if len(j) < 3:
        return 1e9
    P = np.minimum.accumulate(0.5 * (o[a[j] + (cnt[j] - 1) // 2] + o[a[j] + cnt[j] // 2]))
    d = np.abs(V - np.interp(r.astype(np.float32), m[j], P))
    return float(np.minimum(d, cap).sum()) / len(V)


@_compiled(_misfit_np)
def _misfit(Y, X, V, e, m, cap, cx, cy, q, t):
    """Mean distance of the pixels from a falling profile on these ellipses. V is sorted, so counting the pixels into
    their rings in order leaves every ring sorted too, and its median is its middle."""
    n = len(e) - 1
    N = len(V)
    c = math.cos(t)
    s = math.sin(t)
    rad = np.empty(N, np.float32)
    k = np.empty(N, np.int32)
    cnt = np.zeros(n + 1, np.int64)
    for i in range(N):
        dx = X[i] - cx
        dy = Y[i] - cy
        u = dx * c + dy * s
        w = dy * c - dx * s
        r = math.sqrt(u * u * q + w * w / q)
        rad[i] = r
        if r < 6.0:
            j = int(r)
        else:
            j = 6
            while j < n and r >= e[j + 1]:
                j += 1
        if j > n:
            j = n
        k[i] = j
        cnt[j] += 1
    st = np.empty(n + 2, np.int64)
    st[0] = 0
    for j in range(n + 1):
        st[j + 1] = st[j] + cnt[j]
    pos = st[:n + 1].copy()
    o = np.empty(N, np.float64)
    for i in range(N):
        o[pos[k[i]]] = V[i]
        pos[k[i]] += 1
    M = np.empty(n)
    P = np.empty(n)
    z = 0
    low = np.inf
    for j in range(n):
        if cnt[j] == 0:
            continue
        a = st[j]
        b = cnt[j]
        low = min(low, 0.5 * (o[a + (b - 1) // 2] + o[a + b // 2]))
        M[z] = m[j]
        P[z] = low
        z += 1
    if z < 3:
        return 1e9
    tot = 0.0
    for i in range(N):
        r = rad[i]
        if r <= M[0]:
            p = P[0]
        elif r >= M[z - 1]:
            p = P[z - 1]
        else:
            a = 0
            b = z - 1
            while b - a > 1:
                h = (a + b) // 2
                if M[h] <= r:
                    a = h
                else:
                    b = h
            p = P[a] + (P[b] - P[a]) * (r - M[a]) / (M[b] - M[a])
        d = abs(V[i] - p)
        tot += d if d < cap[i] else cap[i]
    return tot / N


@_compiled()
def _descend(Y, X, V, e, m, cap, p, qmin, shapes, first):
    """The best (x, y, q, angle): the best of the trial shapes, then one parameter at a time in shrinking steps.
    first = 2 leaves the centre where it is."""
    p = p.copy()
    best = 1e300
    bi = 0
    for i in range(len(shapes)):
        s = _misfit(Y, X, V, e, m, cap, p[0], p[1], shapes[i, 0], shapes[i, 1])
        if s < best:
            best = s
            bi = i
    p[2] = shapes[bi, 0]
    p[3] = shapes[bi, 1]
    step = np.array([1.0, 1.0, 0.1, math.pi / 16])
    n = 0
    while step[0] > 0.08 and n < 16:
        n += 1
        was = best
        for k in range(first, 4):
            for sg in (-1.0, 1.0):
                v = p.copy()
                v[k] += sg * step[k]
                v[2] = min(1.0, max(qmin, v[2]))
                s = _misfit(Y, X, V, e, m, cap, v[0], v[1], v[2], v[3])
                if s < best:
                    best = s
                    p = v
        if best > was * 0.999:
            step /= 2
    return p, best


def _ellipse(yy, xx, L, rad, radius, sig, start, qmin, shapes, first=0, limit=2500):
    """The ellipse of the pixels with rad < radius (at most `limit` of them) -> ((x, y, q, angle) or None, misfit)."""
    k = np.nonzero(rad.ravel() < radius)[0]
    k = k[::max(1, len(k) // limit)]
    if len(k) < 12:
        return None, 1e9
    v = L.ravel()[k].astype(np.float64)
    o = np.argsort(v, kind="stable")
    v = v[o]
    e = _edges(radius * 2.2)
    return _descend(yy.ravel()[k][o].astype(np.float64), xx.ravel()[k][o].astype(np.float64), v, e,
                    0.5 * (e[1:] + e[:-1]), 4 * sig + 0.08 * np.abs(v), np.asarray(start, np.float64), float(qmin),
                    np.asarray(shapes, np.float64), first)


# ---------------------------------------------------------------------------------------------------------------------
# The sky and the stars around one galaxy
# ---------------------------------------------------------------------------------------------------------------------
def _between_np(L, cx, cy, r0, r1, limit):
    H, W = L.shape
    r = np.hypot(np.arange(H)[:, None] - cy, np.arange(W)[None] - cx)
    k = np.flatnonzero((r > r0) & (r < r1))
    k = k[::max(1, len(k) // limit)]
    y, x = np.divmod(k, W)
    return x - cx, y - cy, L.ravel()[k].astype(np.float64)


@_compiled(_between_np)
def _between(L, cx, cy, r0, r1, limit):
    """The pixels between two radii, evenly thinned to about `limit` of them -> x, y (from the centre), value."""
    H, W = L.shape
    n = 0
    for y in range(H):
        for x in range(W):
            if r0 < math.sqrt((y - cy) ** 2 + (x - cx) ** 2) < r1:
                n += 1
    step = max(1, n // limit)
    m = (n + step - 1) // step
    X = np.empty(m)
    Y = np.empty(m)
    V = np.empty(m)
    n = 0
    for y in range(H):
        for x in range(W):
            if r0 < math.sqrt((y - cy) ** 2 + (x - cx) ** 2) < r1:
                if n % step == 0:
                    X[n // step] = x - cx
                    Y[n // step] = y - cy
                    V[n // step] = L[y, x]
                n += 1
    return X, Y, V


def _local_sky(L, cx, cy, R):
    """The sky under a galaxy as a tilted plane through the ring just outside it -> coefficients, scatter."""
    X, Y, V = _between(L, cx, cy, 0.8 * R, 1.25 * R, 4000)
    if len(V) < 30:
        X, Y, V = _between(L, cx, cy, 0.7 * R, OUT, 4000)
    X /= R
    Y /= R
    med = np.median(V)
    s = max(1.4826 * np.median(np.abs(V - med)), 1e-12)
    w = V < med + 2.5 * s
    c = np.array([med, 0, 0])
    A = np.stack([np.ones_like(X), X, Y], 1).astype(np.float64)
    for _ in range(6):
        if w.sum() < 12:
            break
        c = np.linalg.lstsq(A[w], V[w], rcond=None)[0]
        d = V - A @ c
        s = max(1.4826 * np.median(np.abs(d[w] - np.median(d[w]))), 1e-12)
        w = (d < 2.5 * s) & (d > -4 * s)
    return c, s


def _plane(c, R, cx, cy, yy, xx):
    return (c[0] + c[1] * (xx - cx) / R + c[2] * (yy - cy) / R).astype(np.float32)


def _near(ax, ay, bx, by, fw):
    return np.hypot(ax - bx, ay - by) < max(1.5, 0.5 * fw)


def _disc(shape, x, y, r):
    """The window that holds every pixel within r of (x, y), and the distances in it."""
    y0, x0 = max(0, int(np.floor(y - r))), max(0, int(np.floor(x - r)))
    y1, x1 = max(y0, min(shape[0], int(np.ceil(y + r)) + 1)), max(x0, min(shape[1], int(np.ceil(x + r)) + 1))
    return (slice(y0, y1), slice(x0, x1)), np.hypot(np.arange(y0, y1)[:, None] - y, np.arange(x0, x1)[None] - x)


def _star_mask(stars, centre, yy, xx, fw, sig, rout):
    """True where a known star (not one on the centre) rules; None when that would leave too little of the galaxy."""
    m = np.zeros(yy.shape, bool)
    for sx, sy, peak, _sure in stars:
        if not _near(sx, sy, centre[0], centre[1], fw):
            r = fw * float(np.clip(0.5 * np.log(max(peak, 1e-12) / (2 * sig)), 1.0, 5.0))
            k, d = _disc(m.shape, sx, sy, r)
            m[k] |= d < r
    if not m.any():
        return None
    d = np.hypot(yy - centre[1], xx - centre[0])
    m &= d > 0.7 * fw
    return m if m.any() and (m & (d < rout)).sum() < 0.65 * (d < rout).sum() else None


# ---------------------------------------------------------------------------------------------------------------------
# One galaxy
# ---------------------------------------------------------------------------------------------------------------------
def _fit(L, g, sig):
    """Where the galaxy is and how it is shaped. L: its stamp (channels added, the other galaxies taken off); g: the
    catalogue's place x, y and shape a (half its diameter), q, th in the stamp's px, snap (how far off the place may be),
    stars [(x, y, peak, sure)]. None: nothing there, or only a star."""
    H, W = L.shape
    x0, y0, fw = g["x"], g["y"], g["fw"]
    R = min(max(12.0, 1.8 * g["a"]), min(H, W) / 2 - 1)
    c, s_loc = _local_sky(L, x0, y0, R)
    yy, xx = np.mgrid[:H, :W].astype(np.float32)
    L = L - _plane(c, R, x0, y0, yy, xx)
    sg = max(sig, s_loc)
    rout = min(R, max(7.0, 1.0 * g["a"]))
    qmin = max(0.2, g["q"] - 0.3) if g["q"] < 0.99 else 0.35
    shapes = [(1.0, 0.0), (max(g["q"], qmin), g["th"])] + [
        (q_, t_) for q_ in (0.85, 0.7, 0.55, 0.4, 0.28) if q_ >= qmin for t_ in np.arange(0, np.pi, np.pi / 8)]

    # the peaks near the catalogue's place (its positions can be several arcseconds off)
    w = max(1, int(round(g["snap"])))
    yi, xi = int(round(y0)), int(round(x0))
    y1, x1 = max(0, yi - w), max(0, xi - w)
    B = cv2.GaussianBlur(L, (0, 0), 1.0)
    k = B[y1:yi + w + 1, x1:xi + w + 1]
    if k.size < 4:
        return None

    def at(x, y):
        return float(B[min(H - 1, max(0, int(round(y)))), min(W - 1, max(0, int(round(x))))])

    top = (B >= cv2.dilate(B, np.ones((3, 3), np.uint8)) - 1e-12)[y1:yi + w + 1, x1:xi + w + 1]
    stars = [t for t in g["stars"] if t[2] > 0.5 * at(t[0], t[1])]          # the stars that rule the light where they are
    J, I = np.nonzero(top & (k > 2.2 * sg))
    peaks = sorted([(float(k[j, i]), float(x1 + i), float(y1 + j)) for j, i in zip(J, I)], reverse=True)
    peaks = [p for p in peaks if p[0] > 0.2 * peaks[0][0]][:4]

    def star_on(x, y):
        return next((t for t in stars if t[3] and _near(x, y, t[0], t[1], fw)), None)

    seen = bool(peaks)                                                      # no peak: only a neighbour's slope is here
    peak, cx, cy = peaks[0] if peaks else (at(x0, y0), x0, y0)
    if len(peaks) > 1 or (peaks and any(np.hypot(cx - t[0], cy - t[1]) < 1.5 * fw for t in stars)):
        # Several peaks, or a star beside the only one: the centre is the place that explains the galaxy's body, with
        # all peaks and stars left out of the question.
        body = np.hypot(yy - y0, xx - x0)
        for p in peaks:
            body = np.where(np.hypot(yy - p[2], xx - p[1]) < 1.2 * fw, OUT, body)
        m = _star_mask(stars, (-99, -99), yy, xx, fw, sg, rout)
        body = body if m is None else np.where(m, OUT, body)
        best = None
        for p in [(at(x0, y0), x0, y0)] + peaks:
            v, sc = _ellipse(yy, xx, L, body, max(rout, 3.2 * fw) + w, sg, (p[1], p[2], 1.0, 0.0), qmin, shapes)
            if v is None or np.hypot(v[0] - x0, v[1] - y0) > 1.5 * g["snap"] + 1:
                continue
            sc *= 1 + 0.15 * ((v[0] - x0) ** 2 + (v[1] - y0) ** 2) / (w * w + 1)
            if best is None or sc < best[0]:
                best = (sc, v)
        if best is not None:                                                # and the peak that belongs to it
            vx, vy = float(best[1][0]), float(best[1][1])
            mine = [p for p in peaks if np.hypot(p[1] - vx, p[2] - vy) < max(2.0, 0.6 * fw)]
            free = [p for p in mine if not star_on(p[1], p[2])]
            if mine:
                peak, cx, cy = (free or mine)[0]
            else:
                seen, cx, cy, peak = False, vx, vy, at(vx, vy)
    if peak < 2.2 * sg:
        return None                                                         # not above its own surroundings

    core = None                                                             # a star that hides the nucleus
    if seen and star_on(cx, cy):
        core = star_on(cx, cy)[:2]
    elif not seen:
        hides = [t for t in stars if t[3] and np.hypot(cx - t[0], cy - t[1]) < 1.2 * fw]
        if hides:
            core = max(hides, key=lambda t: t[2])[:2]
            peak = at(*core)
    if core:
        c0 = np.hypot(yy - core[1], xx - core[0])
        ring = np.median(B[(c0 > 1.5 * fw) & (c0 < 2.5 * fw)])
        if ring < g["wing"](peak) * peak + 2 * s_loc:
            return None                                                     # it falls off as a star does: it is one

    rin = max(4.0, 0.35 * rout)
    circ = np.hypot(yy - cy, xx - cx)
    mask = _star_mask(stars, core or (cx, cy), yy, xx, fw, sg, rout)
    if mask is not None:
        circ = np.where(mask, OUT, circ)
    if core:                                                                # one ellipse, from the light around the star
        cx, cy = core
        p, _ = _ellipse(yy, xx, L, np.where(c0 < 1.5 * fw, OUT, circ), max(rout, 3.2 * fw), sg, (cx, cy, 1.0, 0.0),
                        qmin, shapes, first=2)
        if p is None:
            return None
        qi, ti = qo, to = p[2], p[3]
    else:                                                                   # an inner one (it sets the centre), an outer one
        p, _ = _ellipse(yy, xx, L, circ, rin if seen else rout, sg, (cx, cy, 1.0, 0.0), qmin, shapes,
                        first=0 if seen else 2)
        if p is None:
            p, _ = _ellipse(yy, xx, L, circ, rout, sg, (cx, cy, 1.0, 0.0), qmin, shapes, first=2)
        if p is None or np.hypot(p[0] - x0, p[1] - y0) > 1.5 * g["snap"] + 1:
            return None
        cx, cy, qi, ti = p
        p, _ = _ellipse(yy, xx, L, circ, rout, sg, p, qmin, shapes + [(qi, ti)], first=2)
        if p is None:
            return None
        qo, to = p[2], p[3]
    to = ti + (to - ti + np.pi / 2) % np.pi - np.pi / 2                     # turn the short way
    return dict(cx=float(cx), cy=float(cy), q=float(qo), th=float(to), qi=float(qi), thi=float(ti), rin=rin, rout=rout,
                R=R, star=bool(core), seen=seen, mask=mask, stars=stars)


def _radius(f, yy, xx):
    """Each pixel's radius on the galaxy's ellipses, from the inner one to the outer one."""
    rho = np.hypot(yy - f["cy"], xx - f["cx"])
    k = np.clip(np.log(np.maximum(rho, 0.1) / (0.6 * f["rin"])) / np.log(max(1.5, f["rout"] / (0.6 * f["rin"]))), 0, 1)
    return _elliptic_radius(yy, xx, f["cx"], f["cy"], f["qi"] + (f["q"] - f["qi"]) * k, f["thi"] + (f["th"] - f["thi"]) * k)


def _lopsided(rad, yy, xx, f, val, edges):
    """Per ring: the largest difference between its two halves (medians of eight sectors), cut four ways."""
    k = np.searchsorted(edges, rad.ravel(), side="right") - 1
    sec = ((np.arctan2(yy - f["cy"], xx - f["cx"]).ravel() + np.pi) * (8 / (2 * np.pi))).astype(int) % 8
    n = len(edges) - 1
    keep = np.nonzero(k < n)[0]
    keep = keep[::max(1, len(keep) // 40000)]
    key = k[keep] * 8 + sec[keep]
    M = _group_medians(key, val.ravel()[keep], 8 * n, 3).reshape(n, 8)
    d = np.stack([np.abs(np.median(M[:, [h, h + 1, h + 2, h + 3]], 1)
                         - np.median(np.take(M, [h + 4, h + 5, h + 6, h + 7], axis=1, mode="wrap"), 1))
                  for h in range(4)], 1)
    return np.nan_to_num(d, nan=0.0).max(1)


def _fill(D, good, fw):
    """D under the masked pixels, from the good ones around them: the nearest scale that has enough of them."""
    out = np.zeros_like(D)
    left = np.ones_like(D)
    g = good.astype(np.float32)
    for sc in (0.6 * fw, 1.2 * fw, 2.5 * fw, 5 * fw):
        a, b = cv2.GaussianBlur(D * g, (0, 0), sc), cv2.GaussianBlur(g, (0, 0), sc)
        w = np.clip((b - 0.05) / 0.25, 0, 1) * left
        out += w * a / np.maximum(b, 1e-3)
        left = left - w
    return out


def _light(ch, f, yy, xx, rad, fw):
    """One channel of the stamp -> the galaxy's light in it, never above the image itself."""
    c, s_loc = _local_sky(ch, f["cx"], f["cy"], f["R"])
    I0 = ch - _plane(c, f["R"], f["cx"], f["cy"], yy, xx)
    e = _edges(f["R"])
    use = rad if f["mask"] is None else np.where(f["mask"], OUT, rad)
    p = _ring_medians(use, I0, e)
    m = 0.5 * (e[1:] + e[:-1])
    ok = np.isfinite(p)
    m, p = m[ok], p[ok]
    if len(m) < 4:
        return np.zeros_like(ch)
    if f["star"]:                                       # a star on the core: the galaxy's slope around it, carried inwards
        j = min(int(np.searchsorted(m, 1.5 * fw)), len(p) - 3)
        q = p - min(p[-1], p.min())
        u = np.maximum(q[j:j + 4], 1e-9)
        slope = min(0.0, float(np.polyfit(m[j:j + 4], np.log(u), 1)[0])) if u[0] > 0 else 0.0
        p = p.copy()
        p[:j] = p[j] + q[j] * (np.minimum(np.exp(slope * (m[:j] - m[j])), 2.5) - 1)
    p = np.minimum.accumulate(p)

    # where the rings turn lopsided and stay so, the light is a neighbour's glare: the galaxy ends there
    A = _lopsided(use, yy, xx, f, I0, e)[ok]
    R = f["R"]
    bad = (m > (3.0 * fw if f["star"] else max(5.0, 1.3 * fw))) & (A > 1.2 * (p - p[-1])) & (A > 1.5 * s_loc)
    run = bad[:-2] & bad[1:-1] & bad[2:]
    onward = np.array([bad[j:-1].mean() if j < len(bad) - 1 else 0 for j in range(len(bad) - 2)])
    cut = np.nonzero(run & (onward >= 0.6))[0]
    if len(cut):
        j = int(cut[0])
        R = max(float(m[j]), 6.0)
        p = np.where(np.arange(len(p)) >= j, p[j], p)
    edge = float(p[-1])
    E = np.interp(rad, m, p - edge, right=0.0).astype(np.float32)
    I = I0 - edge

    # light with a twin across the centre
    turned = cv2.warpAffine(I, np.float32([[-1, 0, 2 * f["cx"]], [0, -1, 2 * f["cy"]]]), ch.shape[::-1],
                            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    S = cv2.GaussianBlur(np.minimum(I, turned), (0, 0), 0.8)
    S = np.where(rad < f["rout"], np.minimum(S, 1.6 * E + 1e-9), 0)
    if f["star"]:
        S = np.where(rad < 2.2 * fw, np.minimum(S, E), S)
    both = np.maximum(E, S)

    # under a star: what the galaxy does around it
    d = cv2.GaussianBlur(I, (0, 0), 0.8) - both
    over = (d > np.maximum(3 * s_loc * 0.6, 0.25 * E)) & (rad > 3.2)
    rho = np.hypot(yy - f["cy"], xx - f["cx"])
    to_star = np.full(rad.shape, OUT, np.float32)
    if not f["star"]:
        for sx, sy, _peak, _sure in f["stars"]:
            if np.hypot(sx - f["cx"], sy - f["cy"]) > 1.5:
                w, near = _disc(rad.shape, sx, sy, 1.3 * fw)                # farther out it makes no difference
                to_star[w] = np.minimum(to_star[w], near)
        over |= (to_star < fw) & (rho > 1.5)
    over = cv2.dilate(over.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    if f["star"]:
        over &= rad > 2.2 * fw
    if over.any():
        good = ~over & (rad < 1.1 * f["R"])
        low = np.minimum(both, cv2.GaussianBlur(I, (0, 0), 1.2))
        v = np.clip(cv2.GaussianBlur(over.astype(np.float32), (0, 0), 1.5) * 2, 0, 1)
        both = both * (1 - v) + np.clip(E + _fill((low - E).astype(np.float32), good, fw), 0, None) * v

    # the nucleus is the image itself, unless a star is what is there
    k = np.clip((3.2 - rho) / 1.2, 0, 1).astype(np.float32) * np.clip((to_star - 0.8 * fw) / (0.4 * fw), 0, 1)
    if f["star"] or not f["seen"]:
        k = k * 0.0
    mod = both * (1 - k) + np.clip(I, 0, None) * k
    fade = np.clip((R - rad) / ((0.5 if len(cut) else 0.25) * R), 0, 1)
    return np.clip(np.minimum(mod * fade, I), 0, None).astype(np.float32)


# ---------------------------------------------------------------------------------------------------------------------
# The frame
# ---------------------------------------------------------------------------------------------------------------------
def star_width(L0, sig):
    """Rough FWHM of the frame's stars in px, from the pixels above half their peak."""
    b = cv2.GaussianBlur(L0, (0, 0), 1.0)
    y, x = np.nonzero((b > 30 * sig) & (b >= cv2.dilate(b, np.ones((9, 9), np.uint8)) - 1e-12))
    H, W = L0.shape
    ok = (y > 8) & (x > 8) & (y < H - 9) & (x < W - 9)
    y, x = y[ok], x[ok]
    ok = b[y, x] < 0.6 * L0.max()
    y, x = y[ok], x[ok]
    f = []
    for i in (np.linspace(0, len(y) - 1, min(len(y), 400)).astype(int) if len(y) else []):
        p = L0[y[i] - 7:y[i] + 8, x[i] - 7:x[i] + 8]
        p = p - np.median(np.r_[p[0], p[-1], p[:, 0], p[:, -1]])
        t = p[5:10, 5:10].max()
        if t > 0:
            f.append(2 * np.sqrt((p > 0.5 * t).sum() / np.pi))
    return float(np.clip(np.median(f), 1.5, 8.0)) if len(f) >= 5 else 3.0


def _star_facts(L0, x, y, mag, fw, sig):
    """From the frame's sure stars: the peak a star of a magnitude has here, and how much of its peak a star still has
    1.5 to 2.5 FWHM out. None with too few of them."""
    H, W = L0.shape
    h = int(np.ceil(2.5 * fw)) + 1
    ok = (x > h + 1) & (y > h + 1) & (x < W - h - 2) & (y < H - h - 2) & np.isfinite(mag)
    B = cv2.GaussianBlur(L0, (0, 0), 1.0)
    Y, X = np.mgrid[-h:h + 1, -h:h + 1]
    r = np.hypot(Y, X)
    ring = (r > 1.5 * fw) & (r < 2.5 * fw)
    o = np.nonzero(ok)[0]
    o = o[np.argsort(mag[o])][::max(1, len(o) // 600)]
    out = []
    for i in o:
        a, b = int(round(y[i])), int(round(x[i]))
        t = B[a - h:a + h + 1, b - h:b + h + 1]
        pk = float(t[h - 1:h + 2, h - 1:h + 2].max())
        if pk > 6 * sig:
            out.append((mag[i], pk, float(np.median(t[ring])) / pk))
    if len(out) < 12:
        return None
    T = np.array(out)
    T = T[np.argsort(T[:, 0])]
    k = max(5, len(T) // 40)
    G = np.array([np.median(T[max(0, i - k):i + k + 1, 0]) for i in range(len(T))])
    P = np.minimum.accumulate(np.array([np.median(T[max(0, i - k):i + k + 1, 1]) for i in range(len(T))]))
    q = T[np.argsort(T[:, 1])]
    lp = np.log(q[:, 1])
    wing = np.array([np.percentile(q[max(0, i - 2 * k):i + 2 * k + 1, 2], 85) for i in range(len(q))])
    return (lambda m: np.exp(np.interp(m, G, np.log(P)))), (lambda pk: float(np.interp(np.log(max(pk, 1e-9)), lp, wing)))


def galaxy_light(img, galaxies, stars=None, *, rounds=2, workers=None, stop=lambda: False):
    """The light of `galaxies` in img (float, H x W or H x W x C, 0 = no data) -> (light, used, facts).

    galaxies: dicts with x, y (px), a (half the diameter, px), q (axis ratio), th (its angle in the image, rad), snap
    (how far off x, y may be, px) and px (arcsec per px). stars: (x, y, magnitude, sure) arrays of the known sources, or
    None; sure = certainly a star. used: the galaxies that were looked at, with "fit" where light was found."""
    a = img if img.ndim == 3 else img[..., None]
    H, W, C = a.shape
    tot = np.zeros(a.shape, np.float32)
    L0 = a.sum(-1, dtype=np.float32)
    s = L0[::4, ::4]
    s = s[s != 0]
    facts = dict(fwhm=0.0, sigma=0.0, levels=0)
    if not len(galaxies) or s.size < 100:
        return (tot if img.ndim == 3 else tot[..., 0]), [], facts
    med = float(np.median(s))
    sig = max(1.4826 * float(np.median(np.abs(s - med))), 1e-9)
    L0 = L0 - med
    fw = star_width(L0, sig)

    sx = sy = sp = np.zeros(0)
    su = np.zeros(0, bool)
    wing = lambda pk: 0.0                                                   # noqa: E731
    if stars is not None and len(stars[0]):
        x, y, mag = (np.asarray(v, float) for v in stars[:3])
        sure = np.asarray(stars[3], bool)
        known = _star_facts(L0, x[sure], y[sure], mag[sure], fw, sig)
        if known:
            wing = known[1]
            gx, gy = np.array([g["x"] for g in galaxies]), np.array([g["y"] for g in galaxies])
            lim = np.array([max(1.5, g["snap"]) for g in galaxies])
            keep = sure.copy()                                              # an unsure source on a galaxy is that galaxy
            for i in np.nonzero(~sure)[0]:
                keep[i] = (np.hypot(gx - x[i], gy - y[i]) - lim).min() > 0
            sx, sy, sp, su = x[keep], y[keep], known[0](mag[keep]), sure[keep]

    G = []
    for g in galaxies:
        g = dict(g)
        h = int(np.ceil(max(16, 1.8 * g["a"]) * 1.25 + 2))
        x, y = int(round(g["x"])), int(round(g["y"]))
        y0, y1, x0, x1 = g["box"] = (max(0, y - h), min(H, y + h + 1), max(0, x - h), min(W, x + h + 1))
        if min(y1 - y0, x1 - x0) <= 20:
            continue
        g["fw"] = min(fw, max(2.0, 5.0 / g["px"]))
        g["wing"] = wing
        g["peak"] = float(np.max(cv2.GaussianBlur(L0[max(0, y - 6):y + 7, max(0, x - 6):x + 7], (0, 0), 1)[2:-2, 2:-2]))
        if g["peak"] <= 3 * sig:
            continue
        near = (sx > x0) & (sx < x1) & (sy > y0) & (sy < y1)
        g["stars"] = list(zip(sx[near] - x0, sy[near] - y0, sp[near], su[near]))
        G.append(g)
    G.sort(key=lambda g: -g["a"] * max(g["peak"], 0))                       # the biggest and brightest first

    # A galaxy waits for every earlier one its box touches. All the galaxies of one level can then run at once, with
    # the result of a plain loop.
    B = np.array([g["box"] for g in G]).reshape(-1, 4)
    lev = np.zeros(len(G), int)
    for i in range(1, len(G)):
        t = (B[:i, 0] < B[i, 1]) & (B[:i, 1] > B[i, 0]) & (B[:i, 2] < B[i, 3]) & (B[:i, 3] > B[i, 2])
        lev[i] = lev[:i][t].max() + 1 if t.any() else 0
    parts = {}

    def one(i):
        if stop():
            return
        g = G[i]
        y0, y1, x0, x1 = g["box"]
        own = parts.get(i, 0.0)
        st = a[y0:y1, x0:x1] - tot[y0:y1, x0:x1] + own
        f = _fit(st.sum(-1) - med, dict(g, x=g["x"] - x0, y=g["y"] - y0), sig)
        if f is None:
            g.pop("fit", None)
            if i in parts:
                tot[y0:y1, x0:x1] -= own
                del parts[i]
            return
        g["fit"] = f
        yy, xx = np.mgrid[:y1 - y0, :x1 - x0].astype(np.float32)
        rad = _radius(f, yy, xx).astype(np.float32)
        new = np.stack([_light(st[..., c], f, yy, xx, rad, g["fw"]) for c in range(C)], -1)
        tot[y0:y1, x0:x1] += new - own
        parts[i] = new

    levels = [np.nonzero(lev == v)[0].tolist() for v in range(lev.max() + 1)] if len(G) else []
    if workers is None:                                 # in a crowded cluster they wait for each other: no use for threads
        workers = max(1, min(8, (os.cpu_count() or 4) // 2, len(G) // max(1, 2 * len(levels))))
    if workers == 1:
        for _ in range(rounds):
            for level in levels:
                for i in level:
                    one(i)
    else:
        nt = cv2.getNumThreads()
        cv2.setNumThreads(1)
        try:
            with cf.ThreadPoolExecutor(workers) as ex:
                for _ in range(rounds):
                    for level in levels:
                        list(ex.map(one, level))
        finally:
            cv2.setNumThreads(nt)
    for i, new in parts.items():
        G[i]["light"] = new                             # in its box, always with a channel axis
    np.clip(tot, 0, None, out=tot)
    facts.update(fwhm=fw, sigma=sig, levels=len(levels))
    return (tot if img.ndim == 3 else tot[..., 0]), G, facts
