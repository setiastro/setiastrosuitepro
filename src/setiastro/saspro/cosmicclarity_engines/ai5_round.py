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
  1. gate, whole image: is there a three-pointed shape that neighbouring stars SHARE? Each single star's m3 (third
     angular moment of its light) is kept as a complex number, strength and direction; a part of the image shares
     a shape when the mean of its stars' m3 is large (_shared). A lens draws the same shape on neighbouring
     stars: a phone frame reads 0.13 - 0.20 toward its edges and nothing at its centre. A crowded field gives
     every star a large |m3| of its own (0.11 - 0.14, its neighbours' doing) but in every direction, so the mean
     is small. Until 12-19 the gate was the median |m3| and fired on crowded fields: Frank's S30 Pro mosaic (own
     0.11, shared 0.05) came out with a grey disc round each of 21,000 rounded stars ("look at this mess").
     Below SHARED nothing at all happens and the run is bit-for-bit what it was without this step.
  2. each single, unclipped star where its SHARED_K nearest single stars share a shape (the same test, from the
     lower SHARED_STAR: the middle of a phone frame shares none and is left alone, its edges all of it) and whose
     own m3 lies along that shape by STAR_M3 or more (_in_step): inside its stamp the star's light above the
     local sky is
     blended toward its own average around the brightest point where the star is bright (its own mean profile
     above FEATHER_HI sigma), fading out by FEATHER_LO sigma. In the wings the pixels stay and lose only the
     star's own shape around each ring (the waves HARM), so the lobes go, the sky's grain stays and the patch
     has no edge. Both keep each ring's light, so the star's light does not change. Clipped
     cores, doubles, crowded stars and neighbours inside the stamp are left as they are. A neighbour = anything
     that stands above the star's own profile around its centre (see _stands_out): it is kept out of the average
     and keeps its own pixels.
  3. after Sharpen (only when 2 changed something): hole_floor, a floor near stars at min(input, local sky) - K
     sigma, so the dark pits Sharpen digs beside such stars are lifted back. Dust lanes away from stars are not
     touched.

Pure numpy / OpenCV, no network. The gate looks at up to GATE_STARS stars; on a frame above GATE_FULL_PX pixels it
samples a grid of windows, so an ordinary frame pays a second or two.
"""
from __future__ import annotations

import numpy as np
import cv2

SHARED = 0.10               # the gate. A lens shape: the mean m3 of neighbouring single stars (complex: strength
                            # and direction), less twice its own uncertainty, reaches this somewhere in the image
SHARED_STAR = 0.05          # once it does, a star is rounded where its own neighbours share this much (same test)
SHARED_K = 32               # ... its this many nearest single stars
SHARED_REF = 6000           # the neighbours are looked for among at most this many stars, evenly picked
STAR_M3 = 0.05              # a star is rounded when its own m3 lies along the shared shape by this much
FEATHER_HI, FEATHER_LO = 8.0, 2.0   # the average takes the star's place where its mean profile stands above HI sigma
FEATHER_MIN = 4.0           # and not at all below LO sigma; the fall between is never narrower than this, px
HARM = (1, 2, 3, 4, 6)      # in the wings only a ring's shape is taken out: these waves around it (lean, stretch,
                            # the lens's three points and their double); the grain is every other wave and stays
ISO = 1.2                   # another bright star within this many stamp radii = not a single star
MAX_AREA, MAX_M2 = 700, 0.35
PEAK2 = 0.25                # a second peak above this share of the star's = a double
PEAK_R = 3.0
R0 = 26                     # half the stamp, px
CLIP = 0.98
GATE_STARS = 720               # the gate measures about this many stars (2 - 3 ms each)
GATE_CELLS = (4, 2, 1)         # a whole frame is cut into this many cells each way; coarser where stars are few
GATE_MIN = 12                  # fewer single stars than this say nothing about a shared shape
GATE_FULL_PX = 16_000_000
GATE_WIN, GATE_GRID = 1024, (3, 4)
FLOOR_K, FLOOR_GROW = 3.0, 14
PARTNER = 0.4               # a lobe's partners 120 degrees to either side reach this share of it
BUMP_SHARE = 0.5            # a bump counts from this share of the star's own profile at its radius
BUMP_SIGMA = 5.0            # ... and from this many sigma above that profile
_C120, _S120 = -0.5, 0.8660254037844386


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


def _falls_to(r, p, v):
    """The radius at which a falling profile p(r) first drops below v (between its samples); past the last
    sample when it never does."""
    k = np.nonzero(p < v)[0]
    if not len(k):
        return float(r[-1])
    k = int(k[0])
    if k == 0:
        return float(r[0])
    return float(r[k - 1] + (r[k] - r[k - 1]) * (p[k - 1] - v) / max(p[k - 1] - p[k], 1e-12))


def _harm_basis(rr, th, ok, rmax):
    """A star's stamp cut into 1 px rings, and on each ring the waves HARM around it, ready to be fitted to any
    channel (ok: 1 where a pixel is the star's own, 0 on a neighbour that is kept out), out to rmax. Once per
    star."""
    r = rr.ravel().astype(np.float64)
    sel = np.nonzero(r <= rmax)[0]
    r, t, ok = r[sel], th.ravel().astype(np.float64)[sel], ok[sel]
    B = [np.ones(t.size)]
    for m in HARM:
        B += [np.cos(m * t), np.sin(m * t)]
    B = np.stack(B)
    J, nr = B.shape[0], int(rmax) + 2
    rb1 = r.astype(np.int64)
    f = np.clip(r - 0.5, 0, None)                      # between two rings' middles, for a fit that has no steps
    k0 = f.astype(np.int64)
    oh = np.zeros((nr, t.size))                        # ring x pixel: which ring a pixel is in
    oh[rb1, np.arange(t.size)] = 1.0
    A = (oh @ ((B * ok)[:, None, :] * B[None, :, :]).reshape(J * J, -1).T).reshape(nr, J, J)
    n_ok = A[:, 0, 0].copy()
    A += (1e-3 * np.maximum(n_ok, 1.0))[:, None, None] * np.eye(J)
    return B, oh, k0, f - k0, np.linalg.inv(A), n_ok >= 2.5 * J, nr, sel, ok


def _harm_fit(v, hb):
    """v: one channel of the stamp less the star's mean profile. -> the part of it that is the star's shape: on
    every ring the waves HARM, fitted to the star's own pixels. A ring with too few of them gives nothing."""
    B, oh, k0, tt, Ai, full, nr, sel, ok = hb
    y = oh @ (B * (v.ravel()[sel].astype(np.float64) * ok)).T
    co = np.einsum("rij,rj->ri", Ai, y) * full[:, None]
    co[:, 0] = 0.0                                     # the ring's level is not shape
    cc = co[k0] * (1 - tt)[:, None] + co[np.minimum(k0 + 1, nr - 1)] * tt[:, None]
    h = np.zeros(v.size, np.float32)
    h[sel] = (cc.T * B).sum(0)
    return h.reshape(v.shape)


def _one_sided(res, qy, qx, cy, cx):
    """A bump of the light above the star's own profile at (qy, qx) of the stamp, the star's centre at (cy, cx):
    does it lack a partner 120 degrees to either side at its own radius? The three points of a phone star come
    in threes; a companion, or a piece of a tail, stands alone. (2.3.2.post1 looked for a neighbour as a peak of
    the star's light itself. A companion 4 - 7 px from a brighter star sits on that star's flank and is no such
    peak: within 2 px the flank is higher. It was averaged into a ring: a user's Orion frame, 12-19, "bright
    stars show blocky/ringing halos"; 9 seen on four 1024 px crops, companions of 10 - 80 % of their star.)"""
    h = float(res[qy, qx])
    dy, dx = qy - cy, qx - cx
    H, W = res.shape
    for s_ in (_S120, -_S120):
        py = int(round(cy + dy * _C120 + dx * s_))
        px = int(round(cx + dx * _C120 - dy * s_))
        a0, a1, b0, b1 = max(py - 2, 0), min(py + 3, H), max(px - 2, 0), min(px + 3, W)
        if a0 >= a1 or b0 >= b1 or float(res[a0:a1, b0:b1].max()) < PARTNER * h:
            return True
    return False


def _shared(z):
    """z: the m3 of some single stars, complex. -> (the shape they share = |mean|, the same less twice its own
    uncertainty, the mean). Stars that point every which way share nothing, however strong each one's own m3."""
    z = np.asarray(z, np.complex128)
    m = z.mean()
    e = float(np.sqrt(np.mean(np.abs(z - m) ** 2) / (2.0 * len(z))))
    return float(abs(m)), float(abs(m)) - 2.0 * e, m


def _in_step(shapes, m3min=STAR_M3):
    """shapes: every single star's (place among the candidates, x, y, m3 complex). -> the places of the stars to
    round: where the SHARED_K nearest single stars share a shape (_shared's test, from SHARED_STAR) and the star's own
    m3 lies along that shape by m3min or more. A star whose three points are its neighbours' light, or its own
    oddity, is not in step with the stars around it and is left alone."""
    n = len(shapes)
    if n <= GATE_MIN:
        return set()
    q = np.array([s[0] for s in shapes], np.int64)
    xy = np.array([(s[1], s[2]) for s in shapes], np.float32)
    z = np.array([s[3] for s in shapes], np.complex64)
    ref = np.arange(n) if n <= SHARED_REF else np.unique(np.linspace(0, n - 1, SHARED_REF).astype(np.int64))
    K = min(SHARED_K, len(ref) - 1)
    if K < GATE_MIN:
        return set()
    rx, ry, rz = xy[ref, 0], xy[ref, 1], z[ref]
    sel = set()
    for a in range(0, n, 512):
        b = min(a + 512, n)
        d2 = (xy[a:b, 0:1] - rx[None]) ** 2 + (xy[a:b, 1:2] - ry[None]) ** 2
        d2[d2 <= 0] = np.inf                            # a star is not its own neighbour
        zz = rz[np.argpartition(d2, K - 1, axis=1)[:, :K]]
        m = zz.mean(1)
        e = np.sqrt(np.mean(np.abs(zz - m[:, None]) ** 2, axis=1) / (2.0 * K))
        own = (z[a:b] * np.conj(m)).real / np.maximum(np.abs(m), 1e-9)
        ok = (np.abs(m) - 2.0 * e >= SHARED_STAR) & (own >= m3min)
        sel.update(int(v) for v in q[a:b][ok])
    return sel


def round_stars(img, m3min=STAR_M3, dry=False, top=None, max_stars=None, cancelled=None, shapes=None, only=None):
    """img: HW or HWC float32 in its own units. -> (image, stars rounded, bright stars looked at, |m3| of every single
    star that passed the tests). dry: measure only (the image comes back as it is). top: the brightest luminance of
    the whole image, when img is a window of it. max_stars: look at no more than this many, evenly picked.
    shapes (dry): a list that gets every measured star's (place among the candidates, x, y, m3 complex).
    only: the places to round. Left out, the stars are chosen here: all are measured first, then only those in
    step with the shape their neighbours share are rounded (_in_step); none in step = the very array that came in."""
    if not dry and only is None:
        sh = []
        _, _, n_c, m3s = round_stars(img, 0.0, True, top, None, cancelled, sh)
        sel = _in_step(sh, m3min)
        if not sel or (cancelled is not None and cancelled()):
            return img, 0, n_c, m3s
        return round_stars(img, 0.0, False, top, None, cancelled, None, sel)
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
    k3 = np.ones((3, 3), np.uint8)
    e5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    nb_ = 2 * R0 + 1
    for q, i in enumerate(cands):
        if cancelled is not None and q % 256 == 0 and cancelled():
            break
        if only is not None and q not in only:
            continue
        cx, cy = cen[i]
        x0, x1, y0, y1 = int(cx) - R0, int(cx) + R0 + 1, int(cy) - R0, int(cy) + R0 + 1
        if x0 < 0 or y0 < 0 or x1 > W or y1 > H:
            continue                                    # at the edge
        own = lab[y0:y1, x0:x1] == i
        if not own.any():
            continue                                    # a ring or an arc: its middle is empty sky, not a star
        L = lum[y0:y1, x0:x1] - S[y0:y1, x0:x1]
        if float(lum[y0:y1, x0:x1].max()) >= CLIP * lmax:
            continue                                    # clipped: its flat top is left alone
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        Lp = cv2.GaussianBlur(L, (0, 0), 1.0)           # the centre = the brightest point, not the blob's middle
        Lp = np.where(own, Lp, -np.inf)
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
        z3 = (I_ * rr ** 3 * np.exp(3j * th_)).sum() / max(float((I_ * rr ** 3).sum()), 1e-12)
        m3 = abs(z3)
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
            if shapes is not None:
                shapes.append((q, gx, gy, complex(z3)))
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
        # bumps that are no peak of their own: peaks of the light ABOVE the star's profile, large against that
        # profile and with no partners 120 degrees away (see _one_sided)
        rk_ = ((res >= cv2.dilate(res, k3)) & (res > BUMP_SIGMA * sg) & (res > BUMP_SHARE * (Lg - res))
               & (rr > 3.5) & (rr <= Rs + 2) & ~keep)
        for ky, kx in zip(*np.nonzero(rk_)):
            if _one_sided(res, ky, kx, gy - y0, gx - x0):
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
        # The average takes the place of the star only where the star is bright (12-19). It used to be whole to
        # 0.85 Rs and gone at Rs: a 1 px edge on a 5 px star, and the average has no grain, so the patch showed as
        # a smooth disc with a hard line, dark where the star sits in a shallow moat that the grain was hiding
        # (Frank: "it needs to feather out"). In the wings the pixels now stay and lose only the star's own shape
        # around each ring (_harm_fit), so the lobes go and the grain stays.
        pl = np.minimum.accumulate((np.bincount(rb.ravel(), Lg.ravel().astype(np.float64) * ok, minlength=nb_)
                                    / cnt)[good])
        r1, r2 = _falls_to(rm[good], pl, FEATHER_HI * sg), _falls_to(rm[good], pl, FEATHER_LO * sg)
        hw = 0.5 * max(r2 - r1, FEATHER_MIN)
        ra = max(0.5 * (r1 + r2) - hw, 1.0)
        rz = min(ra + 2 * hw, Rs + 1.0, R0 - 1.0)
        wr = (0.5 * (1 + np.cos(np.pi * np.clip((rr - ra) / max(rz - ra, 1e-6), 0, 1)))).astype(np.float32)
        wo = ((1 - wr) * np.clip((Rs + 1.0 - rr) / 2.5, 0, 1)).astype(np.float32)
        hb = _harm_basis(rr, th_, ok, Rs + 2.0)
        mine = 1 - nbs
        for c in range(a.shape[2]):
            sk = skyc[c][y0:y1, x0:x1]
            Lc = a[y0:y1, x0:x1, c] - sk
            pc = np.bincount(rb.ravel(), Lc.ravel().astype(np.float64) * ok, minlength=nb_) / cnt
            av = np.interp(rr.ravel(), rm[good], pc[good]).reshape(rr.shape).astype(np.float32)
            cur = out[y0:y1, x0:x1, c] - sk
            out[y0:y1, x0:x1, c] = cur - mine * (wr * (cur - av) + wo * _harm_fit(Lc - av, hb)) + sk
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
    # out to the frame's edges (4 % in): that is where a lens shape lives
    ys = [int(round(v)) for v in np.linspace(0.04 * H, max(0.04 * H, 0.96 * H - wh), ny)]
    xs = [int(round(v)) for v in np.linspace(0.04 * W, max(0.04 * W, 0.96 * W - ww), nx)]
    return [(y, y + wh, x, x + ww) for y in ys for x in xs]


def gate(wins, top=None):
    """wins: the image, or a list of windows of it (own units). -> (a lens shape somewhere?, the strongest shape
    any part of the image shares, single stars measured). A part = a window, or a cell of the whole image."""
    wins = [wins] if isinstance(wins, np.ndarray) else list(wins)
    if top is None and len(wins) > 1:                   # windows of one image: 'clipped' means the same in each
        top = max(float((w if w.ndim == 2 else w.mean(-1)).max()) for w in wins)
    each = max(40, GATE_STARS // max(len(wins), 1))
    best, best_lb, n = 0.0, -1.0, 0
    for w in wins:
        sh = []
        round_stars(w, m3min=0.0, dry=True, top=top, max_stars=each, shapes=sh)
        n += len(sh)
        if len(sh) < GATE_MIN:
            continue
        H, W = w.shape[:2]
        px = np.array([s[1] for s in sh])
        py = np.array([s[2] for s in sh])
        z = np.array([s[3] for s in sh])
        for g in (GATE_CELLS if len(wins) == 1 else (1,)):
            cell = (np.minimum((py * g / H).astype(np.int64), g - 1) * g
                    + np.minimum((px * g / W).astype(np.int64), g - 1))
            for c in np.unique(cell):
                zz = z[cell == c]
                if len(zz) >= GATE_MIN:
                    s_, lb, _ = _shared(zz)
                    if lb > best_lb:
                        best, best_lb = s_, lb
    return best_lb >= SHARED, float(best), n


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
        s = f"{k} three-pointed stars made round before Sharpen (the lens shape stars share reaches {med:.2f})"
        return s + (f", {100 * lifted:.2f} % of pixels lifted beside stars" if lifted else "")
    return f"no lens shape shared by the stars ({med:.2f} at most, {n} stars measured; rounds from {SHARED:g})"
