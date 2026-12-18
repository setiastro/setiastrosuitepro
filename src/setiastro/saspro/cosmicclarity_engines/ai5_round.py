# src/setiastro/saspro/cosmicclarity_engines/ai5_round.py
# SetiAstro Suite Pro -- Cosmic Clarity 5: three-pointed stars are made round before Sharpen.
#
# Copyright (c) 2026 Franklin Marek / SetiAstro
"""
A phone lens (and other small camera lenses) gives stars with three cusps: trefoil that turns with the place in the
field, plus defocus. The Correct net makes them smaller but leaves the three points, and Sharpen then draws the
points out (a user's phone frames, 12-16: "weirdly pointed squares"; Frank 12-17: "yes wire the round stars step
in").

The step runs on what Sharpen is about to be given (the Correct net's result, in the image's own units):
  1. gate, whole image: the typical single star's three-point strength |m3| (third angular moment of its light).
     Frank's own Correct results read 0.03, the phone frames 0.14; below IMG_M3 nothing at all happens and the run
     is bit-for-bit what it was without this step.
  2. each single, unclipped star with |m3| >= STAR_M3: inside its stamp the star's light above the local sky is
     blended toward its own average around the brightest point (weight 1 inside INNER x the stamp radius, cosine
     taper to 0 at the radius). The average keeps each ring's light, so the star's light does not change. Clipped
     cores, doubles, crowded stars and neighbours inside the stamp are left as they are. A neighbour = anything
     that stands above the star's own profile around its centre (see _stands_out): it is kept out of the average
     and keeps its own pixels.
  3. after Sharpen (only when 2 changed something): hole_floor, a floor near stars at min(input, local sky) - K
     sigma, so the dark pits Sharpen digs beside such stars are lifted back. Dust lanes away from stars are not
     touched.

Pure numpy / OpenCV, no network. The gate looks at up to GATE_STARS stars; on a frame above GATE_FULL_PX pixels it
samples a grid of windows, so an ordinary frame pays about a second.
"""
from __future__ import annotations

import numpy as np
import cv2

IMG_M3 = 0.09               # gate: the image's median |m3| over its single stars
STAR_M3 = 0.05              # a star is rounded from here
INNER = 0.85                # full weight inside this share of the stamp radius
ISO = 1.2                   # another bright star within this many stamp radii = not a single star
MAX_AREA, MAX_M2 = 700, 0.35
PEAK2 = 0.25                # a second peak above this share of the star's = a double
PEAK_R = 3.0
R0 = 26                     # half the stamp, px
CLIP = 0.98
GATE_STARS = 300               # the gate measures about this many stars (2 - 3 ms each)
GATE_FULL_PX = 16_000_000
GATE_WIN, GATE_GRID = 1024, (3, 4)
FLOOR_K, FLOOR_GROW = 3.0, 14


def _sky(ch):
    h_, w_ = ch.shape
    sm = cv2.resize(ch, (max(8, w_ // 4), max(8, h_ // 4)), interpolation=cv2.INTER_AREA)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    sm = cv2.morphologyEx(cv2.morphologyEx(sm, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)
    return cv2.GaussianBlur(cv2.resize(sm, (w_, h_), interpolation=cv2.INTER_LINEAR), (0, 0), 6.0)


def _noise(ch):
    r = ch - cv2.GaussianBlur(ch, (0, 0), 2.0)
    return 1.4826 * float(np.median(np.abs(r - np.median(r)))) * 1.25 + 1e-9


def _peaks(n, lab, v):
    """Each blob's brightest value (blob 0, the background, is not measured: ufunc.at is slow, and the blobs are a
    few per cent of the pixels)."""
    pk = np.zeros(n, np.float32)
    m = lab > 0
    np.maximum.at(pk, lab[m], v[m])
    return pk


def _stands_out(res, qy, qx, sg):
    """A bump at (qy, qx) of the stamp: does it stand above the star's own profile around its centre? Then it is
    not this star's to average: it is kept out of the profile and keeps its own pixels, whatever it is.
    (Through 2.3.2 a bump that did not fall to half within 2.5 px along the radius counted as a piece of the
    star's own arm and was averaged in. On a phone frame every star is about 5 px wide, so real neighbours failed
    that test: they were erased and drawn as a ring around the star, at 190 of the 4,965 stars rounded on one
    12 MP frame, 94 of them neighbours above 15 sigma (Frank
    12-18: "it is like it copied the star and smeared it in a circle"). A leftover piece of the star's own tail
    now stays as well: it is about 1 % of the star, and nothing tells it from a faint star of 1 %.)"""
    return float(res[qy, qx]) > 5 * sg


def round_stars(img, m3min=STAR_M3, dry=False, top=None, max_stars=None, cancelled=None):
    """img: HW or HWC float32 in its own units. -> (image, stars rounded, bright stars looked at, |m3| of every single
    star that passed the tests). dry: measure only (the image comes back as it is). top: the brightest luminance of
    the whole image, when img is a window of it. max_stars: look at no more than this many, evenly picked."""
    a = img if img.ndim == 3 else img[..., None]
    a = a.astype(np.float32)
    lum = a.mean(2)
    S = _sky(lum)
    sg = _noise(lum)
    n, lab, st, cen = cv2.connectedComponentsWithStats(((lum - S) > 8 * sg).astype(np.uint8), 8)
    pk = _peaks(n, lab, lum - S)
    H, W = lum.shape
    cands = [i for i in range(1, n) if pk[i] > 30 * sg and st[i, cv2.CC_STAT_AREA] >= 4]
    n_cands = len(cands)
    if max_stars is not None and n_cands > max_stars:
        cands = [cands[int(q)] for q in np.linspace(0, n_cands - 1, int(max_stars))]
    pos = np.array([cen[i] for i in range(1, n)]) if n > 1 else np.zeros((0, 2))
    out = a if dry else a.copy()
    done, m3s = 0, []
    skyc = None if dry else [_sky(a[..., c]) for c in range(a.shape[2])]
    lmax = float(lum.max()) if top is None else float(top)
    k5 = np.ones((5, 5), np.uint8)
    e5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    nb_ = 2 * R0 + 1
    for q, i in enumerate(cands):
        if cancelled is not None and q % 256 == 0 and cancelled():
            break
        cx, cy = cen[i]
        x0, x1, y0, y1 = int(cx) - R0, int(cx) + R0 + 1, int(cy) - R0, int(cy) + R0 + 1
        if x0 < 0 or y0 < 0 or x1 > W or y1 > H:
            continue                                    # at the edge
        L = lum[y0:y1, x0:x1] - S[y0:y1, x0:x1]
        if float(lum[y0:y1, x0:x1].max()) >= CLIP * lmax:
            continue                                    # clipped: its flat top is left alone
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        Lp = cv2.GaussianBlur(L, (0, 0), 1.0)           # the centre = the brightest point, not the blob's middle
        Lp = np.where(lab[y0:y1, x0:x1] == i, Lp, -np.inf)
        qy, qx = divmod(int(np.argmax(Lp)), Lp.shape[1])
        cy, cx = float(qy + y0), float(qx + x0)
        w = np.clip(L, 0, None) * (np.hypot(yy - cy, xx - cx) <= PEAK_R)
        gy, gx = float((w * yy).sum() / w.sum()), float((w * xx).sum() / w.sum())
        rr = np.hypot(yy - gy, xx - gx)
        rb = np.minimum((rr * 2).astype(np.int32), 2 * R0)
        cnt = np.bincount(rb.ravel(), minlength=nb_).astype(np.float64) + 1e-9
        prof = np.bincount(rb.ravel(), L.ravel().astype(np.float64), minlength=nb_) / cnt
        below = np.nonzero(prof < 3 * sg)[0]
        Rs = float(np.clip((below[0] / 2.0 if len(below) else R0) + 2, 4, 24))
        I_ = np.clip(L, 0, None) * (rr <= Rs)
        th_ = np.arctan2(-(yy - gy), xx - gx)
        m2 = abs((I_ * rr ** 2 * np.exp(2j * th_)).sum()) / max(float((I_ * rr ** 2).sum()), 1e-12)
        if st[i, cv2.CC_STAT_AREA] > MAX_AREA or m2 > MAX_M2:
            continue                                    # too big or too long to be one star
        m3 = abs((I_ * rr ** 3 * np.exp(3j * th_)).sum()) / max(float((I_ * rr ** 3).sum()), 1e-12)
        if m3 < m3min:
            continue                                    # round enough
        Ls = cv2.GaussianBlur(L, (0, 0), 1.0)
        lm = (Ls >= cv2.dilate(Ls, k5)) & (Ls > PEAK2 * float(Ls.max())) & (rr <= Rs)
        py, px = np.nonzero(lm)
        if len(py) > 1 and float(np.hypot(py - py.mean(), px - px.mean()).max()) > 1.5:
            continue                                    # two peaks: a double
        d = np.hypot(pos[:, 0] - cx, pos[:, 1] - cy)
        if np.sum((np.arange(len(d)) != i - 1) & (d < ISO * Rs) & (pk[1:] > 0.3 * pk[i])) > 0:
            continue                                    # a bright neighbour
        if dry:
            m3s.append(float(m3)); done += 1
            continue
        # fainter neighbours inside the stamp stay as they are and are left out of the star's own profile: every
        # local peak and every other blob that stands above the star's profile around its centre
        lab_s = lab[y0:y1, x0:x1]
        Lg = Ls
        pk_ = (Lg >= cv2.dilate(Lg, k5)) & (Lg > 5 * sg) & (rr > 3.5)
        c0 = np.bincount(rb.ravel(), minlength=nb_).astype(np.float64) + 1e-9
        p0 = np.bincount(rb.ravel(), Lg.ravel().astype(np.float64), minlength=nb_) / c0
        m0 = np.bincount(rb.ravel(), rr.ravel().astype(np.float64), minlength=nb_) / c0
        g0 = c0 > 0.5
        res = Lg - np.interp(rr.ravel(), m0[g0], p0[g0]).reshape(rr.shape).astype(np.float32)
        keep = np.zeros_like(pk_)
        for ky, kx in zip(*np.nonzero(pk_)):
            if _stands_out(res, ky, kx, sg):
                keep[ky, kx] = True
        nb = np.zeros(lab_s.shape, np.uint8)
        for j in np.unique(lab_s):                      # other blobs: kept out only if their brightest point passes
            if j == 0 or j == i:
                continue
            mj = lab_s == j
            ky, kx = divmod(int(np.argmax(np.where(mj, Lg, -np.inf))), Lg.shape[1])
            if _stands_out(res, ky, kx, sg):
                nb[mj] = 1
        nb = np.maximum(nb, cv2.dilate(keep.astype(np.uint8), e5))
        nb = cv2.dilate(nb, e5)
        nbs = np.clip(cv2.GaussianBlur(nb.astype(np.float32), (0, 0), 1.0) * 2.0, 0, 1)
        ok = (nb == 0).ravel().astype(np.float64)
        cnt = np.bincount(rb.ravel(), ok, minlength=nb_) + 1e-9
        rm = np.bincount(rb.ravel(), (rr.ravel() * ok), minlength=nb_) / cnt       # each bin's own mean radius
        good = cnt > 0.5                                # empty bins (a near-integer centre) are skipped, not zero
        t = np.clip((rr - INNER * Rs) / ((1 - INNER) * Rs), 0, 1)
        wt = 1.0 * 0.5 * (1 + np.cos(np.pi * t)) * (rr <= Rs) * (1 - nbs)
        for c in range(a.shape[2]):
            Lc = a[y0:y1, x0:x1, c] - skyc[c][y0:y1, x0:x1]
            pc = np.bincount(rb.ravel(), Lc.ravel().astype(np.float64) * ok, minlength=nb_) / cnt
            av = np.interp(rr.ravel(), rm[good], pc[good]).reshape(rr.shape).astype(np.float32)
            out[y0:y1, x0:x1, c] = out[y0:y1, x0:x1, c] * (1 - wt) + (av + skyc[c][y0:y1, x0:x1]) * wt
        done += 1
        m3s.append(float(m3))
    return out.reshape(img.shape), done, n_cands, m3s


def gate_windows(shape):
    """The places the gate looks at: the whole frame, or on a large one a grid of windows. -> [(y0, y1, x0, x1)]."""
    H, W = int(shape[0]), int(shape[1])
    if H * W <= GATE_FULL_PX:
        return [(0, H, 0, W)]
    ny, nx = GATE_GRID if W >= H else GATE_GRID[::-1]
    wh, ww = min(GATE_WIN, H), min(GATE_WIN, W)
    ys = [int(round(v)) for v in np.linspace(0, H - wh, ny + 2)[1:-1]]
    xs = [int(round(v)) for v in np.linspace(0, W - ww, nx + 2)[1:-1]]
    return [(y, y + wh, x, x + ww) for y in ys for x in xs]


def gate(wins, top=None):
    """wins: the image, or a list of windows of it (own units). -> (three-pointed?, median |m3|, single stars
    measured)."""
    wins = [wins] if isinstance(wins, np.ndarray) else list(wins)
    if top is None and len(wins) > 1:                   # windows of one image: 'clipped' means the same in each
        top = max(float((w if w.ndim == 2 else w.mean(-1)).max()) for w in wins)
    each = max(20, GATE_STARS // max(len(wins), 1))
    v = []
    for w in wins:
        v += round_stars(w, m3min=0.0, dry=True, top=top, max_stars=each)[3]
    med = float(np.median(v)) if v else 0.0
    return med >= IMG_M3, med, len(v)


def round_auto(img, cancelled=None):
    """The whole step on one image in its own units: the gate, then the rounding.
    -> (image, stars rounded, single stars the gate measured, the image's median |m3|). Nothing rounded = the very
    array that came in."""
    fire, med, n = gate([img[y0:y1, x0:x1] for (y0, y1, x0, x1) in gate_windows(img.shape)])
    if not fire:
        return img, 0, n, med
    out, k, _, _ = round_stars(img, m3min=STAR_M3, cancelled=cancelled)
    return (out if k else img), k, n, med


def hole_floor(x, o, K=FLOOR_K):
    """x: the image before Correct, o: the finished result (same shape, own units). Within FLOOR_GROW px of a star
    (above the local sky by > 8 sigma, >= 4 px, peak > 30 sigma) the result is not left below
    min(input, local sky) - K sigma, per channel. -> (result, share of pixels lifted, largest lift in sigma)."""
    x3 = x if x.ndim == 3 else x[..., None]
    o3 = o.reshape(x3.shape).astype(np.float32)
    lum = x3.mean(2)
    S = _sky(lum)
    sg = _noise(lum)
    n, lab, st, _ = cv2.connectedComponentsWithStats(((lum - S) > 8 * sg).astype(np.uint8), 8)
    pk = _peaks(n, lab, lum - S)
    keep = np.zeros(n, bool)
    keep[1:] = (pk[1:] > 30 * sg) & (st[1:, cv2.CC_STAT_AREA] >= 4)
    near = cv2.dilate(keep[lab].astype(np.uint8),
                      cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * FLOOR_GROW + 1,) * 2)) > 0
    out = o3.copy()
    for c in range(x3.shape[2]):
        xc = x3[..., c]
        fl = np.minimum(xc, _sky(xc)) - K * _noise(xc)
        out[..., c] = np.where(near, np.maximum(o3[..., c], fl), o3[..., c])
    d = (out - o3).max(2)
    return out.reshape(o.shape), float((d > 1e-6).mean()), float(d.max() / sg)


def note(k, n, med, lifted=None):
    """The step's words for a run's info line."""
    if k:
        s = f"{k} three-pointed stars made round before Sharpen (typical three-point strength {med:.2f})"
        return s + (f", {100 * lifted:.2f} % of pixels lifted beside stars" if lifted else "")
    return f"stars are round enough ({med:.2f} over {n} stars; rounds from {IMG_M3:g})"
