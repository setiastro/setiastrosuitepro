# src/setiastro/saspro/cosmicclarity_engines/ai5_spikes.py
# SetiAstro Suite Pro -- Cosmic Clarity 5: the two whole-frame rules for diffraction spikes.
#
# Copyright (c) 2026 Franklin Marek / SetiAstro
"""
Two rules that only a whole frame can apply, because a tile holding the faint far end of a diffraction spike without
its star cannot tell it from a filament. Both find the frame's bright stars and their cross (opposite arms, vanes at
90 or 60 degrees, the same angles for every star of the frame). No cross found = nothing changes.

  guard(given, out) -> (result, mask, notes)
      AI5 Sharpen. The nonstellar control thins a faint spike (2 - 5 sigma per pixel) to a 3 px crest that follows
      the noise, so the spike "wobbles". Where an arm is fainter than SNR_LO sigma (noise read at the spike's own
      scale, so a drizzled frame counts right) it gets back what the Sharpen pass was given; above SNR_HI it keeps
      the net's result, its crest straightened along the arm; a ramp between. Sharpen shrinks the star's halo and
      the spike inside it goes too: there the arm is drawn back in to the star's edge from its own light in the
      given picture. A star showing most of the frame's cross has all of it. Stars sitting on an arm keep the
      net's result; beads only the net shows do not.
  clean_darkstar(with_stars, starless) -> (result, mask, notes)
      AI5 Dark Star. A soft far spike that was denoised first is left as a faint straight line. Only a narrow line ON
      a known arm that beats the texture beside the arm and runs 80 px or more is taken out.

numpy, OpenCV and scipy.ndimage only; no torch, no Qt.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import cv2
from scipy.ndimage import median_filter

# ----------------------------------------------------------------------------- AI5 Sharpen: the far-spike rule
SNR_LO, SNR_HI = 4.0, 9.5                 # in the noise at the spike's own scale (_sigma_wide)
FILL_HALF = 7                             # px: the arm's light is summed over +-this across it
STRAIGHT_SIGMA = 12.0                     # px: the run along the arm the net's arm is averaged over
SOFTEN = 1.2                              # px (sigma): the kept arm is widened across itself by this (Frank 12-16:
                                          # "we just need a little softening"; 2.0 "is too much. just go soft 1.2"),
                                          # never past the width it had in the picture Sharpen was given
STAR_FEATHER = 4.0                        # px (sigma): the kept arm hands over to a star sitting on it over this
HALF_FLAT, HALF_OUT = 5.0, 10.0          # the mask across the arm: 1 inside +-5 px, to 0 at +-10 px
MAX_STARS = 30                            # per megapixel ...
MAX_STARS_FRAME = 600                     # ... and in all
SIDE_DEG = (-20.0, -12.0, 12.0, 20.0)     # the comparison lines beside an arm
NEAR_MIN = 2.0                            # an arm counts when its first 40 px stand this many sigma per pixel over them
NEAR_R0 = 8                               # (12-23) the finder's last try reads the ring from here (or 2 x the core)
NEAR_NOTE = "(read nearer the star: short spikes)"
FILL_MIN_END = 30                         # (12-23) px past r0: an arm this long can be joined (_given_join)
SHORT_R0 = 12                             # (12-23) short-spike frames: where the extra join pass reads an arm from
PEAK_MADS = 6.0                           # ... and this many times the angle-to-angle spread of that measure
NEAR_ROUGH = 2.5                          # ... and this many times the spread among the four side lines
REF_STARS, REF_SCAN = 5, 120              # the cross's proportions: the middle of this many stars whose every arm
                                          # passes on its own, looked for among this many of the brightest
PAIR_RATIO = 3.0                          # the two arms of one vane: within this factor of each other
VANE_TOL = 5.0                            # vanes at 90 deg (two) or 60 deg (three) to each other, within this
PAIR_TOL = 8                              # ... and 180 deg apart within this many half-degrees (a star centre 2 px off
                                          # turns a true pair by 3 deg at 50 px)
FOLD_TOL = 6                              # the arms taken together (_cross_fold): each within this many half-degrees
                                          # of its place on the cross ...
FOLD_RATIO = 3.0                          # ... the cross this many times anything else round the star ...
FOLD_MADS = 3.0                           # ... and this many times the angle-to-angle spread (half of PEAK_MADS:
                                          # four arms together)
R_MAX = 600
STAR_MED = 2.0                            # (12-27) one decision per star: its typical arm (the second faintest) reads this
STAR_HI = 4.0                             # many sigma per pixel; an arm over this many times it is a neighbour's light
JOIN_R0, JOIN_R1 = 0.15, 0.45             # (12-27) _given_join near the core: nothing where the arm stands under 0.15 x
                                          # the star's round light, all of it from 0.45 x


def _lum(a):
    a = np.asarray(a, np.float32)
    return a if a.ndim == 2 else np.ascontiguousarray(a.mean(axis=2))


def _sigma(L):
    d = (L[:, 1:] - L[:, :-1])[::2, ::2]
    return float(1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2.0)) or 1e-9


def _sigma_wide(L, k=3):
    """The noise per pixel as an arm's light feels it: k x the pixel-difference noise of the frame binned k x k.
    White noise: the same number as _sigma. A drizzled or resampled frame's neighbours share their noise, so
    _sigma reads 2 - 3 times low there (a 2x drizzle: 0.00015 against 0.00035) and a faint spike passes for a
    bright one."""
    h, w = (L.shape[0] // k) * k, (L.shape[1] // k) * k
    if h < 8 * k or w < 8 * k:
        return _sigma(L)
    B = L[:h, :w].reshape(h // k, k, w // k, k).mean(axis=(1, 3))
    d = B[:, 1:] - B[:, :-1]
    return max(_sigma(L), float(k * 1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2.0)))


def _run_median(v, k):
    """Running median along the last axis, window k (odd), ends held: a star on the arm does not lift it, and a
    run that only falls (a clean arm) comes back as it went in."""
    v = np.asarray(v, np.float32)
    n = v.shape[-1]
    if n < 3:
        return v.copy()
    h = k // 2
    # (12-27, speed: the same values, bit for bit) np.median over a gathered copy of every window took 4.5 ms for one
    # arm's strip, half the rule's time on a 47 MP frame. An odd window's median is its middle value: one row goes
    # through scipy's running median, a strip through one partition of its windows (as np.median partitions them,
    # the last place for its NaN test). np.median's mean turns a -0.0 into 0.0, hence the + 0.0.
    if k % 2 and v.ndim == 1 and not np.isnan(v).any():
        return median_filter(v, size=k, mode="nearest") + np.float32(0.0)
    p = np.pad(v, [(0, 0)] * (v.ndim - 1) + [(h, h)], mode="edge")
    if not k % 2:
        idx = np.arange(n)[:, None] + np.arange(k)[None, :]
        return np.median(p[..., idx], axis=-1).astype(np.float32)
    a = np.array(np.lib.stride_tricks.sliding_window_view(p, k, axis=-1), order="C", copy=True)
    a.partition((h, k - 1), axis=-1)
    m = a[..., h] + np.float32(0.0)
    bad = np.isnan(a[..., -1])
    if bad.any():
        m[bad] = np.nan
    return m


def _run_median_coarse(v, k, step=3):
    """_run_median on the strip averaged over `step` px along the arm (window k // step), stretched back: 9 x less
    work, for where the arm's run only has to tell a star from the arm (every candidate arm of every star)."""
    v = np.asarray(v, np.float32)
    n = v.shape[-1]
    m = n // step
    if m < 8:
        return _run_median(v, k)
    c = v[..., :m * step].reshape(v.shape[:-1] + (m, step)).mean(axis=-1)
    med = _run_median(c, max(3, (k // step) | 1))
    return med[..., np.minimum(np.arange(n) // step, m - 1)]


def _one_sided(St, lim):
    """Columns of an arm's strip where one flank stands compactly over the other (a star beside the arm, not a
    gradient: the difference is taken against its own 41 px run), 5 px wider either way."""
    d = (np.median(St[:5], axis=0) - np.median(St[-5:], axis=0)).astype(np.float32)
    one = np.abs(d - _run_median(d, 41)) > lim
    if one.any():
        one = cv2.dilate(one.astype(np.uint8)[None], np.ones((1, 11), np.uint8))[0] > 0
    return one


class _Plane:
    """One channel of a picture, or of (inp - pic), cut out where a strip needs it instead of being made whole: on a
    mosaic of hundreds of megapixels the whole planes were two more frames in memory."""

    def __init__(self, pic, ci=None, inp=None):
        self.pic, self.ci, self.inp, self.shape = pic, ci, inp, pic.shape[:2]

    def crop(self, y0, y1, x0, x1):
        cut = lambda a: a[y0:y1, x0:x1] if self.ci is None else a[y0:y1, x0:x1, self.ci]
        return np.ascontiguousarray(cut(self.pic) if self.inp is None else cut(self.inp) - cut(self.pic))


class _Patches:
    """A picture that is 0 but for the arms' boxes, kept in blocks of B px that are made when first painted."""
    B = 256

    def __init__(self, shape):
        self.nx = shape[1] // self.B + 1
        self.nc = shape[2] if len(shape) == 3 else None
        self.blocks = {}

    def put(self, ya, xa, top, maps):
        """maps (one per channel) written where top is set; both start at row ya, column xa."""
        B, (h, w) = self.B, top.shape
        for by in range(ya // B, (ya + h - 1) // B + 1):
            for bx in range(xa // B, (xa + w - 1) // B + 1):
                y0, y1, x0, x1 = max(ya, by * B), min(ya + h, (by + 1) * B), max(xa, bx * B), min(xa + w, (bx + 1) * B)
                src = np.s_[y0 - ya:y1 - ya, x0 - xa:x1 - xa]
                t = top[src]
                if not t.any():
                    continue
                key = by * self.nx + bx
                if key not in self.blocks:
                    self.blocks[key] = np.zeros((B, B, self.nc or 1), np.float32)
                box = self.blocks[key][y0 - by * B:y1 - by * B, x0 - bx * B:x1 - bx * B]
                for ci, m in enumerate(maps):
                    box[..., ci][t] = m[src][t]

    def at(self, ys, xs):
        """The pixels (ys, xs), as picture[ys, xs]."""
        B = self.B
        res = np.zeros((ys.size, self.nc or 1), np.float32)
        key = (ys // B) * self.nx + xs // B
        order = np.argsort(key, kind="stable")
        keys, starts = np.unique(key[order], return_index=True)
        for k, a, b in zip(keys, starts, np.append(starts[1:], ys.size)):
            block = self.blocks.get(int(k))
            if block is not None:
                q = order[a:b]
                res[q] = block[ys[q] % B, xs[q] % B]
        return res if self.nc else res[:, 0]


def _strip(a, cy, cx, ang, r0, r1, half):
    rr = np.arange(r0, r1 + 1, dtype=np.float32)
    tt = np.arange(-half, half + 1, dtype=np.float32)
    c, s = np.cos(np.radians(ang)), np.sin(np.radians(ang))
    mx = cx + rr[None, :] * c - tt[:, None] * s
    my = cy + rr[None, :] * s + tt[:, None] * c
    if isinstance(a, _Plane):            # the box the strip lies in; whole-pixel shifts leave the same sampling points
        H, W = a.shape
        mx, my = mx.astype(np.float32), my.astype(np.float32)
        x0, y0 = (min(max(0, int(np.floor(m.min())) - 1), n - 1) for m, n in ((mx, W), (my, H)))
        x1, y1 = (max(o + 1, min(n, int(np.ceil(m.max())) + 2)) for m, n, o in ((mx, W, x0), (my, H, y0)))
        a, mx, my = a.crop(y0, y1, x0, x1), mx - np.float32(x0), my - np.float32(y0)
    return cv2.remap(a, mx.astype(np.float32), my.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _arm_colour(box, on, side):
    """The colour of an arm's own light in the picture Sharpen was given: the arm's centre line less the picture
    8 - 10 px to either side of it, per channel, as three weights whose mean is 1 (so the luminance added stays what
    was asked for). None for equal channels (a mono picture handed as three) or when a channel shows no arm: the
    caller then keeps the pixel's own colour. (12-19: with the pixel's own colour a blue star's inner arms came out
    pink on a linear frame, the sky pedestal's tint: Ghost of Cas RGB, arms R .21 G .30 B .48 -> R .34 G .30 B .36.)"""
    if int(on.sum()) < 12 or int(side.sum()) < 24:
        return None
    tot = np.array([float(box[..., c][on].mean()) - float(np.median(box[..., c][side])) for c in range(box.shape[2])], np.float64)
    if tot.max() == tot.min() or not np.all(np.isfinite(tot)) or tot.min() <= 0.0:
        return None
    col = np.clip(tot / tot.mean(), 0.4, 2.2)
    return (col / col.mean()).astype(np.float32)


def _excess(L, cy, cx, ang, r0, r1, half):
    S = _strip(L, cy, cx, ang, r0, r1, half)
    flank = np.median(np.concatenate([S[:5], S[-5:]], axis=0), axis=0)
    return S[half - 1:half + 2].mean(axis=0) - flank


def find_stars(L, sig, max_stars=None, own_run=False, frame=None, cut=None):
    """Bright stars that could carry long spikes: local maxima of the lightly smoothed frame, far above the noise
    (300 sigma; on a stretched picture, where a clipped star is only ~50 sigma, half way to the brightest pixel),
    the most light first. -> [(y, x, peak above the frame's median in sigma, core radius px)], median
    frame: measure_frame's numbers of the frame L was cut from: the same stars are found in it as in the frame.
    cut: a list that gets the light of the faintest peak looked at, where the frame has more peaks than that."""
    if frame is not None:
        max_stars = L.size
    if max_stars is None:
        max_stars = int(np.clip(MAX_STARS * L.size / 1.0e6, MAX_STARS, MAX_STARS_FRAME))
    g = cv2.GaussianBlur(L, (0, 0), 2.0)
    med = float(np.median(L[::4, ::4])) if frame is None else frame["med"]
    top = (float(np.percentile(g[::2, ::2], 99.999)) - med) if frame is None else frame["top"]
    pk = cv2.dilate(g, np.ones((41, 41), np.uint8))
    ys, xs = np.nonzero((g == pk) & (g - med > min(300.0 * sig, 0.5 * top)))
    if ys.size == 0:
        return [], med
    # rank by the light inside 31 px, not by the peak: clipped stars all have the same peak
    flux = cv2.boxFilter(L, -1, (31, 31), normalize=False, borderType=cv2.BORDER_REPLICATE)[ys, xs]
    order = np.argsort(-flux)[:max_stars * 3]
    if cut is not None and ys.size > order.size:
        cut.append(float(flux[order[-1]]))
    if frame is not None:
        order = order[flux[order] >= frame["flux_min"]]
    out = []
    for i in order:
        y, x = int(ys[i]), int(xs[i])
        if min(y, x, L.shape[0] - y, L.shape[1] - x) < 12:
            continue
        if any(abs(y - q[0]) + abs(x - q[1]) < 2.0 * q[3] + 20 for q in out):
            continue                                     # another maximum on the flat top of a star already listed
        # core radius: where a row cut drops under half the (smoothed) peak
        h = 0.5 * (g[y, x] - med)
        row = g[y, max(0, x - 80):x + 81] - med
        core = max(2.0, 0.5 * float((row > h).sum()))
        if own_run:
            # only the run through the star itself: the count above takes in a brighter star on the same row. A
            # companion 40 px from a bright star got that star's width, its centre then walked onto the bright
            # star, and that star was handled twice, the second time from inside the companion: a hard thin line
            # at the companion's edge (Soul, 12-18)
            above = row > h
            i0 = i1 = x - max(0, x - 80)
            while i0 > 0 and above[i0 - 1]:
                i0 -= 1
            while i1 < above.size - 1 and above[i1 + 1]:
                i1 += 1
            core = max(2.0, 0.5 * float(i1 - i0 + 1))
        out.append((y, x, float((g[y, x] - med) / sig), core))
        if len(out) >= max_stars:
            break
    return out, med


def centre(L, y, x, core, med):
    """Centre of a (possibly clipped) star: the centroid of its light inside max(14, 2 x core) px, iterated."""
    rad = int(max(14, 2.0 * core)); cy, cx = float(y), float(x)
    for _ in range(5):
        ya, yb = int(max(0, cy - rad - 2)), int(min(L.shape[0], cy + rad + 3))
        xa, xb = int(max(0, cx - rad - 2)), int(min(L.shape[1], cx + rad + 3))
        yy, xx = np.mgrid[ya:yb, xa:xb].astype(np.float32)
        w = np.where(np.hypot(yy - cy, xx - cx) < rad, np.clip(L[ya:yb, xa:xb] - med, 0, None), 0)
        t = float(w.sum())
        if t <= 0:
            break
        cy, cx = float((w * yy).sum() / t), float((w * xx).sum() / t)
    return cy, cx


def line_excess(L, cy, cx, ang, r0, r1, sig, half=12):
    """How much brighter the line at this angle is than its flanks, per pixel, in sigma: the median along the arm
    (so a star sitting on it does not count) of (centre 3 px - flanks at 8..12 px)."""
    S = _strip(L, cy, cx, ang, r0, r1, half)
    crest = S[half - 1:half + 2].mean(axis=0)
    flank = np.concatenate([S[:5], S[-5:]], axis=0).mean(axis=0)
    return float(np.median(crest - flank) / sig)


def arm_profile(L, cy, cx, core, sig, near=False):
    """-> (angles deg at 0.5 steps, line excess in sigma per pixel, ring start px). near (12-23, the far-spike
    rule's last try): the ring from NEAR_R0 px or 2 x the core, for short spikes that fade before 18 + 60 px."""
    ra = int(max(NEAR_R0, 2.0 * core)) if near else int(max(18, 2.5 * core)); rb = ra + 60
    lim = int(min(cx, cy, L.shape[1] - 1 - cx, L.shape[0] - 1 - cy)) - 14
    rb = min(rb, lim)
    ang = np.arange(720) * 0.5
    if rb - ra < 25:
        return ang, np.zeros(720, np.float32), ra
    z = np.array([line_excess(L, cy, cx, float(t), ra, rb, sig) for t in ang], np.float32)
    return ang, z, ra


def _cross_fold(ang, z):
    """A spider's arms judged together, for a star the pair test turns down. Its 4 (or 6) arms stand 90 (60) deg
    apart, so the SMALLEST of the readings at t, t + 90, t + 180, t + 270 is large only on the cross: a neighbour
    star lifts one angle and nebula a line of two, neither lifts four. (Alone, each arm has to clear PEAK_MADS x
    how much the reading varies round the star, and three stars close to a bright one raise that over its real
    arms: Soul, 12-19, arms 7.6 - 9.6 against a bar of 10.4; on a crop round that star the rule found no cross.)
    ang, z: arm_profile's angles and readings, the readings less their median. -> sorted angles deg, or []."""
    n = len(ang)
    zd = np.max(np.stack([np.roll(z, d) for d in range(-FOLD_TOL, FOLD_TOL + 1)]), axis=0)
    best, score = [], 0.0
    for fold in (4, 6):
        step = n // fold
        c = np.min(np.stack([np.roll(zd, -k * step) for k in range(fold)]), axis=0)
        top = float(c.max())
        # 3 sigma per pixel on every arm, as for an arm alone, and well over how much the reading varies round
        # this star. (A star in a tight group has neighbours at every angle, and four of them can stand near 90
        # deg apart: a phone Pleiades frame, 9.8 with a spread of 5.9. The Soul's crosses read 4 - 11 x their
        # spread.)
        if top <= max(3.0, FOLD_MADS * 1.4826 * float(np.median(np.abs(z)))):
            continue
        lo = hi = int(np.argmax(c[:step]))                # zd is flat-topped: the middle of the top
        while hi - lo < step and c[(lo - 1) % n] >= top - 1e-6:
            lo -= 1
        while hi - lo < step and c[(hi + 1) % n] >= top - 1e-6:
            hi += 1
        # ... and nothing else round the star comes near it: the best such reading 9 deg or more off the cross.
        # (Soul, 24 brightest stars: the cross reads 3.4 - 22, the best elsewhere 0.4 - 1.6; one star in nebula
        # reads 5.3 against 4.4 elsewhere and is turned down.)
        d = (np.arange(step) - lo) % step
        away = c[:step][(d > (hi - lo) + 3 * FOLD_TOL) & (d < step - 3 * FOLD_TOL)]
        if not away.size or top <= FOLD_RATIO * max(float(away.max()), 0.0):
            continue
        mid = (lo + hi) // 2
        idx = [max(((mid + k * step + d) % n for d in range(-FOLD_TOL, FOLD_TOL + 1)), key=lambda q: z[q])
               for k in range(fold)]
        v = [float(z[q]) for q in idx]
        if max(v) > PAIR_RATIO * min(v) or len(set(idx)) < fold:
            continue
        if sum(v) > score:
            best, score = sorted(float(ang[q]) for q in idx), sum(v)
    return best


def find_arms(L, stars, med, sig, notes=None, rescue=False, near=False):
    """The frame's spike angles, from one of its brightest stars. A spider throws a CROSS: every vane a pair of
    opposite arms, and at least two vanes. So an arm counts only as one of a pair of peaks 180 deg apart (each
    >= 3 sigma per pixel over its flanks and over the star's round skirt, within a factor PAIR_RATIO of each other),
    and a star gives the angles only when it has two such pairs at right angles or three at 60 deg (the two usual
    spiders); other lines through the star are left out. Nebula edges and filaments beside a star give single
    lines, not a cross. -> sorted angles deg ([] = no spikes: the rule then changes nothing).
    rescue (the far-spike rule; the Dark Star rule keeps the finder as it was): when no star gives a cross that
    way, the same stars are asked again with their arms taken together (_cross_fold)."""
    seen = []
    for (y, x, snr, core) in stars[:6]:
        cy, cx = centre(L, y, x, core, med)
        ang, z, ra = arm_profile(L, cy, cx, core, sig, near)
        # a round skirt is brighter on any radial line than 8 - 12 px to its side: that part is the same at every
        # angle, an arm is not
        z = z - float(np.median(z))
        seen.append((cy, cx, snr, ang, z))
        n = len(ang)
        # in bright nebula every line through the star differs from its flanks by many sigma of the pixel noise: an
        # arm must also stand well over how much this measure varies from angle to angle round this star
        floor = max(3.0, PEAK_MADS * 1.4826 * float(np.median(np.abs(z))))
        pk = [i for i in range(n) if z[i] > floor and z[i] == max(z[(i + d) % n] for d in range(-8, 9))]
        pairs, used = [], set()
        for i in sorted(pk, key=lambda q: -z[q]):
            if i in used:
                continue
            opp = [j for j in pk if j not in used and j != i and abs(((j - i - n // 2 + n // 2) % n) - n // 2) <= PAIR_TOL]
            if not opp:
                continue
            j = max(opp, key=lambda q: z[q])
            if max(z[i], z[j]) > PAIR_RATIO * min(z[i], z[j]):
                continue
            used.update((i, j)); pairs.append((i, j))
        # the vanes of a spider: two at right angles (four arms) or three at 60 deg (six arms); the direction of a vane
        # is the mean of its two arms, which a small error in the star's centre does not turn
        def vane(pr):
            a, b = float(ang[pr[0]]), float(ang[pr[1]])
            return (a + ((b - 180.0 - a + 180.0) % 360.0 - 180.0) / 2.0) % 180.0
        sep = lambda p, q: min(abs(p - q), 180.0 - abs(p - q))
        d = [vane(pr) for pr in pairs]
        w = [float(z[i] + z[j]) for i, j in pairs]
        best, score = None, 0.0
        for i in range(len(pairs)):
            for j in range(i + 1, len(pairs)):
                if abs(sep(d[i], d[j]) - 90.0) <= VANE_TOL and w[i] + w[j] > score:
                    best, score = (i, j), w[i] + w[j]
                for k in range(j + 1, len(pairs)):
                    if (max(abs(sep(d[i], d[j]) - 60.0), abs(sep(d[j], d[k]) - 60.0), abs(sep(d[i], d[k]) - 60.0)) <= VANE_TOL
                            and w[i] + w[j] + w[k] > score):
                        best, score = (i, j, k), w[i] + w[j] + w[k]
        if best is not None:
            arms = sorted(float(ang[q]) for b in best for q in pairs[b])
            if notes is not None:
                notes.append(f"spike angles {', '.join('%.1f' % a for a in arms)} deg from the star at y {cy:.0f}, x {cx:.0f} "
                             f"({snr:.0f} sigma)")
            return arms
    if rescue:
        for (cy, cx, snr, ang, z) in seen:
            arms = _cross_fold(ang, z)
            if arms:
                if notes is not None:
                    notes.append(f"spike angles {', '.join('%.1f' % a for a in arms)} deg from the star at y {cy:.0f}, "
                                 f"x {cx:.0f} ({snr:.0f} sigma), its arms taken together")
                return arms
        if not near:
            # (12-23) Short spikes: on a user's comet field the spikes fade by ~50 px, and read 18 - 78 px out one
            # arm of each vane fell under the bar (11.1 / 5.1 / 2.8 / 2.2); the brightest star, 36 px from the edge,
            # could not be read at all but took one of the six places. Last try: the stars whose ring can be read,
            # the ring nearer the star (there the cross read 13.9 / 12.4 / 11.1 / 10.5). Only when all of the above
            # found nothing, so a frame whose spikes are found today is not changed.
            H_, W_ = L.shape
            ok_ = [s_ for s_ in stars if min(s_[0], s_[1], H_ - 1 - s_[0], W_ - 1 - s_[1]) - 14 - max(NEAR_R0, 2.0 * s_[3]) >= 25]
            arms = find_arms(L, ok_, med, sig, notes, rescue=True, near=True)
            if arms:
                if notes is not None:
                    notes.append(NEAR_NOTE)
                return arms
    return []


def fit_arm(L, cy, cx, ang, r0, r1, sig, half=14, sig_w=None, bounded=False):
    """One arm laid flat, re-aimed on its own bright part: the crest's position where the arm is over 6 sigma per
    pixel, fitted with a straight line; the strip is then cut again along that line.
    -> (strip, flank, cy, cx, ang) or None when there is no arm."""
    S = _strip(L, cy, cx, ang, r0, r1, half)
    flank = np.median(np.concatenate([S[:5], S[-5:]], axis=0), axis=0)
    Sb = cv2.blur(S - flank[None], (9, 1), borderType=cv2.BORDER_REPLICATE)
    core = Sb[half - 6:half + 7]
    i = np.argmax(core, axis=0)
    top = core[i, np.arange(core.shape[1])]
    good = np.nonzero(top > 6.0 * sig)[0]
    if bounded and good.size >= 12:                           # (fewer: no fit at all, see below)
        # a star sitting on the arm is not the arm: compact light over the strip's own running median along the
        # arm. Its columns stay out of the fit (two stars 3 px off one arm turned the line 1.4 deg on the Soul frame).
        med_s = _run_median_coarse(S, 31)
        lim = np.maximum(max(8.0 * sig, 6.0 * (sig_w or 0.0)), 0.2 * np.abs(med_s - flank[None]))
        star = ((S - med_s) > lim).astype(np.uint8)
        star = cv2.dilate(star, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
        clean = ~(star[half - 8:half + 9] > 0).any(axis=0)
        good = np.nonzero((top > 6.0 * sig) & clean)[0]
    if good.size >= 12:
        rr = (r0 + good).astype(np.float32); pos = (i[good] - 6).astype(np.float32)
        if bounded:
            # A spike goes through its star (whose centre is known to about 2 px) at the frame's arm angle (known
            # to about 1 deg). Of all such lines, the one most of the arm's columns agree with to 1 px; then a
            # straight-line fit of those columns alone. A free fit was turned by a bright neighbour's skirt and by
            # the faint far end (3 - 4 px off the star on NGC 660 and Soul).
            wt = np.minimum(top[good] / sig, 30.0).astype(np.float32)
            k1s = np.arange(-2.0, 2.01, 0.25, dtype=np.float32); k0s = np.arange(-0.02, 0.0201, 0.0025, dtype=np.float32)
            res = pos[None, None, :] - k1s[:, None, None] - k0s[None, :, None] * rr[None, None, :]
            score = (wt[None, None, :] * (np.abs(res) <= 1.0)).sum(axis=2)
            score = score - 1e-3 * (np.abs(k1s)[:, None] + 100.0 * np.abs(k0s)[None, :])     # ties: the smaller correction
            a_, b_ = np.unravel_index(int(np.argmax(score)), score.shape)
            k = np.array([float(k0s[b_]), float(k1s[a_])])
            ok = np.abs(pos - np.polyval(k, rr)) <= 1.0
            if ok.sum() >= 10 and float(np.ptp(rr[ok])) >= 20.0:
                k2 = np.polyfit(rr[ok], pos[ok], 1, w=wt[ok])
                if abs(k2[0]) <= 0.0225 and abs(k2[1]) <= 2.25:
                    k = k2
        else:                                                 # the free fit (the Dark Star rule keeps it)
            k = np.polyfit(rr, pos, 1)
            res = pos - np.polyval(k, rr)
            ok = np.abs(res) <= max(1.5, 2.5 * float(np.std(res)))
            if ok.sum() >= 10:
                k = np.polyfit(rr[ok], pos[ok], 1)
        if abs(k[0]) < 0.08 and abs(k[1]) < 8.0:              # under 4.6 deg and 8 px: a correction, not a new line
            c, s = np.cos(np.radians(ang)), np.sin(np.radians(ang))
            cx, cy = cx - k[1] * s, cy + k[1] * c
            ang = ang + float(np.degrees(np.arctan(k[0])))
            S = _strip(L, cy, cx, ang, r0, r1, half)
            flank = np.median(np.concatenate([S[:5], S[-5:]], axis=0), axis=0)
    return S, flank, cy, cx, ang


FADE_IN = 8                               # px: the mask's soft inner end
BACK_FADE = 10                            # px: a handed-back arm's inner fill ends over this, where its light was read
SKIRT_DEG = (-32.0, -22.0, 22.0, 32.0)    # the lines the skirt is read on: clear of the arm's own width from r0 on


def _skirt_diff(E, y, x, a, r0, r1):
    """(input - net) at each radius r0..r1 from the star, on the four side lines beside the arm (second lowest of four, 3 px
    wide, smoothed along the radius): what the net did to the star's round skirt where there is no spike."""
    planes = list(E) if isinstance(E, (list, tuple)) else ([E] if E.ndim == 2 else [E[..., c] for c in range(E.shape[2])])
    res = []
    for P in planes:
        if not isinstance(P, _Plane):
            P = np.ascontiguousarray(P, np.float32)
        lines = np.stack([_strip(P, y, x, a + d, r0, r1, 1).mean(axis=0) for d in SKIRT_DEG])
        # (the second lowest of the four: another star's halo on one side of the arm lifts both lines of that side)
        d = np.sort(lines, axis=0)[1].astype(np.float32)
        if d.size >= 60:                        # another star's arm or a star across two of the lines: a short bump
            d = _run_median(d, 41)
        res.append(cv2.blur(d[None], (15, 1), borderType=cv2.BORDER_REPLICATE)[0])
    return res


def _halo(St, r_s, half):
    """The star's round halo under a strip that starts r_s px from the star: the median level per 1 px of distance
    from the star, read on the strip's flank rows (10 px and more off the arm), then looked up for every pixel of the
    strip. Inside the table's first distance its first slope carries on."""
    n = St.shape[1]
    rr = (r_s + np.arange(n, dtype=np.float32))[None, :]
    tt = np.arange(-half, half + 1, dtype=np.float32)[:, None]
    rho = np.sqrt(rr * rr + tt * tt)
    fm = np.broadcast_to(np.abs(tt) >= 10, St.shape)
    rb = np.floor(rho[fm]).astype(np.int64)
    v = St[fm]
    lo, hi = int(rb.min()), int(rb.max())
    # (12-27, speed: the same values, bit for bit) one np.median per distance was 160 calls for every arm read,
    # 10 ms each time and a third of the rule's time. One sort by distance and then by value: each distance's median
    # is its middle value, or the mean of its two middle values; a NaN sorts last and makes the median NaN, and
    # np.median's mean turns a -0.0 into 0.0.
    order = np.lexsort((v, rb))
    rb_s, v_s = rb[order], v[order]
    edges = np.searchsorted(rb_s, np.arange(lo, hi + 2))
    tab = np.full(hi - lo + 1, np.nan, np.float32)
    cnt = edges[1:] - edges[:-1]
    has = cnt > 0
    e0, cn = edges[:-1][has], cnt[has]
    va, vb = v_s[e0 + (cn - 1) // 2], v_s[e0 + cn // 2]
    med = (np.where(cn % 2 == 1, va, (va + vb) * np.float32(0.5)) + np.float32(0.0)).astype(np.float32)
    med[np.isnan(v_s[e0 + cn - 1])] = np.nan
    tab[has] = med
    idx = np.arange(tab.size)
    ok = np.isfinite(tab)
    tab = np.interp(idx, idx[ok], tab[ok]).astype(np.float32)
    tab = cv2.blur(tab[None], (5, 1), borderType=cv2.BORDER_REPLICATE)[0]
    cen = lo + 0.5 + idx
    Hh = np.interp(rho.ravel(), cen, tab).reshape(rho.shape).astype(np.float32)
    if tab.size > 6:
        slope = min(0.0, float(tab[5] - tab[0]) / 5.0)   # the halo falls outward
        inner = rho < cen[0]
        Hh[inner] = tab[0] + (rho[inner] - cen[0]) * slope
    return Hh


def _width2(X, cols, half):
    """The width of an arm across itself: the second moment (px^2) of its cross profile over +-7 px, the profile
    being the median over the columns `cols` of the strip X (the arm over its own background). None = no arm."""
    if int(np.count_nonzero(cols)) < 8:
        return None
    p = np.clip(np.median(X[half - 7:half + 8][:, cols], axis=1), 0.0, None).astype(np.float64)
    if p.sum() <= 0:
        return None
    t = np.arange(-7, 8, dtype=np.float64)
    c = float((p * t).sum() / p.sum())
    return float((p * (t - c) ** 2).sum() / p.sum())


def _soft_sigma(w2_given, w2_net, soften):
    """How much to widen the net's arm: `soften`, but never past the given picture's own width (0 = leave it)."""
    if soften <= 0 or w2_given is None or w2_net is None:
        return 0.0
    s = float(np.sqrt(min(max(w2_given - w2_net, 0.0), soften * soften)))
    return s if s >= 0.2 else 0.0


def _arm_light(St, r_s, half, bad=None):
    """(ridge, light): the strip minus the star's round halo, and its sum across the arm (+-FILL_HALF) at each
    distance, with the columns a star sits on bridged, smoothed along the arm."""
    ridge = St - _halo(St, r_s, half)
    A = ridge[half - FILL_HALF:half + FILL_HALF + 1].sum(axis=0).astype(np.float32)
    if bad is not None and bad.any() and (~bad).sum() > 4:
        ii = np.arange(A.size)
        A = np.interp(ii, ii[~bad], A[~bad]).astype(np.float32)
    A = _run_median(A, 9)
    return ridge, cv2.blur(A[None], (9, 1), borderType=cv2.BORDER_REPLICATE)[0]


def _n_threads():
    return max(1, min(16, os.cpu_count() or 1))


def _rows(fn, shape, dtype=np.float32):
    """fn(row slice) -> those rows of a new array of this shape, the rows shared out over threads (numpy lets go
    of the GIL inside its loops). The same numbers as one call over all the rows."""
    res = np.empty(shape, dtype)
    n = _n_threads() if shape[0] >= 1024 else 1
    cuts = [int(round(i * shape[0] / n)) for i in range(n + 1)]

    def job(i):
        sl = slice(cuts[i], cuts[i + 1])
        res[sl] = fn(sl)
    if n == 1:
        job(0)
    else:
        with ThreadPoolExecutor(n) as pool:
            list(pool.map(job, range(n)))
    return res


def _lum_frame(a):
    """_lum of a whole frame, on all cores (1.2 s on one core for a 62 MP colour frame)."""
    a = np.asarray(a, np.float32)
    if a.ndim == 2:
        return a
    return _rows(lambda sl: a[sl].mean(axis=2), a.shape[:2])


def _radial(Limg, y, x, a, n):
    """(12-27) The star's round light 0 .. n - 1 px from it: the median over 24 directions around it, the nearest
    7.5 deg off the arm at angle a (a neighbour, or a cross's arms, on some of them do not count)."""
    th = np.radians(a + 7.5 + 15.0 * np.arange(24, dtype=np.float32))[:, None]
    rr = np.arange(n, dtype=np.float32)[None, :]
    v = cv2.remap(Limg, (x + rr * np.cos(th)).astype(np.float32), (y + rr * np.sin(th)).astype(np.float32),
                  cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return np.median(v, axis=0).astype(np.float32)


def _is_line(p):
    """(12-27) A cross profile (+-FILL_HALF) that is an arm's: half its light and more in the middle 5 px. A haze
    beside the star reads as a slope or a flat band, and filled in as an 'arm' it came back as a box."""
    p = np.clip(np.asarray(p, np.float64), 0.0, None)
    return bool(p.sum() > 0 and p[FILL_HALF - 2:FILL_HALF + 3].sum() >= 0.5 * p.sum())


def _given_join(L, Lo_net, y, x, a, core, r0, end, q, bl, bad, sig_q, half, line=False):
    """(12-23) The inner fill for an arm the fill in guard does not take: of middling brightness where it leaves the
    star (neither kept from the net nor handed back), shorter than 40 px past r0, kept with too few columns to read
    the net's share on, or (short-spike frames) on a star the rule's own pass did not handle. A user's comet field
    (short spikes): Correct took 30 - 40 % of every arm 8 - 25 px out and nothing gave it back. The arm is read on
    the given picture itself, from the star's edge out, where it stands over 3 sigma with no star on it (a short
    spike is steep, 13 x brighter at 9 px than at 35: past what the fill's power law can carry inward), and the
    net's arm is raised to it where it holds under 85 % of it and the arm is not handed back (q). L, Lo_net: the
    given and the net's luminance; r0, end, q, bl, bad: the arm's strip from r0 (as guard reads it). -> a fill
    for guard's lay (after the hand-back; at every distance never more light than the net took away there, no
    pixel over the given picture: an untouched picture gets nothing), or None."""
    r_in = int(max(4, round(0.5 * core)))
    n_in = r0 - r_in
    if n_in < 1:
        return None
    n2 = n_in + end
    Gi = _strip(L, y, x, a, r_in, r_in + n2 - 1, half)
    Ni = _strip(Lo_net, y, x, a, r_in, r_in + n2 - 1, half)
    bad_i = np.concatenate([np.zeros(n_in, bool), bad[:end]])   # (inside r0 the star's own rise is no star on it)
    rg_i, Ag_i = _arm_light(Gi, r_in, half, bad_i)
    _, An_i = _arm_light(Ni, r_in, half, bad_i)
    hc = np.zeros(n2, bool)
    hc[n_in + 3:n_in + min(end, 55)] = True
    hc &= (~bad_i) & (Ag_i > 3.0 * sig_q)
    if int(hc.sum()) < 8:
        return None
    pg = np.clip(np.median(rg_i[half - FILL_HALF:half + FILL_HALF + 1][:, hc] / np.maximum(Ag_i[hc], 1e-12)[None], axis=1),
                 0.0, None).astype(np.float32)
    if pg.sum() <= 0 or (line and not _is_line(pg)):
        return None
    pg /= pg.sum()
    T = np.clip(Ag_i, 0.0, None).astype(np.float32)
    miss = np.clip(1.0 - An_i / np.maximum(T, 1e-12), 0.0, 1.0)
    miss = cv2.blur(miss[None].astype(np.float32), (9, 1), borderType=cv2.BORDER_REPLICATE)[0]
    u = np.clip((miss - 0.15) / 0.25, 0.0, 1.0)
    u = (u * u * (3 - 2 * u)).astype(np.float32)
    # (12-27) Nearer the star than its halo can be read on the strip (the table starts on the flank rows, 10 px off
    # the arm; _arm_light smooths over 9 px more) the halo is a straight line carried inward, far under a real
    # star's rise, so the star's own glow counts as arm light there. On the comet field that is what the join is
    # for (a short spike stands 0.5 x over the star's round light at 10 px, 3 x at 18). On a fat round star with
    # a faint arm (Frank's IC 2169 frame: under 0.1 x out to 14 px) it laid the given picture's wide star back
    # in a strip, a white bump on the edge of the sharpened core. In there the join now acts only where the
    # given picture's arm stands over the star's round light at that distance (measured around the star).
    i1 = min(n2, int(np.ceil(np.sqrt(r_in * r_in + 100.0))) + 5 - r_in)
    rad = _radial(L, y, x, a, r_in + min(n2, 70))
    sky_ = float(cv2.blur(rad[None], (5, 1), borderType=cv2.BORDER_REPLICATE)[0][r_in:].min())
    R_ = (Gi[half - 1:half + 2, :i1].mean(axis=0) - rad[r_in:r_in + i1]) / np.maximum(rad[r_in:r_in + i1] - sky_, 3.0 * sig_q)
    R_ = cv2.blur(R_[None].astype(np.float32), (3, 1), borderType=cv2.BORDER_REPLICATE)[0]
    g_ = np.clip((R_ - JOIN_R0) / (JOIN_R1 - JOIN_R0), 0.0, 1.0)
    u[:i1] *= g_ * g_ * (3 - 2 * g_)
    u[n_in:] *= 1.0 - q[:end]                        # where the arm is given back, nothing is missing
    u[(T <= 3.0 * sig_q) | bad_i] = 0.0
    k0 = max(0, n2 - 15)
    u[k0:] *= np.linspace(1.0, 0.0, n2 - k0, dtype=np.float32)
    u = cv2.blur(u[None], (5, 1), borderType=cv2.BORDER_REPLICATE)[0]
    if float(u.max()) <= 0.0:
        return None
    Ms = np.zeros((2 * half + 1, n2), np.float32)
    Ms[half - FILL_HALF:half + FILL_HALF + 1] = pg[:, None] * T[None, :]
    Us = np.broadcast_to(u[None, :], Ms.shape).copy()
    Us[:, n_in:] *= 1.0 - cv2.GaussianBlur(bl[:, :end].astype(np.float32), (0, 0), 2.0)
    return (y, x, a, r_in, n2, Ms, Us, r_in + n2 + 1, True, True)



def _measure_star(L, st, arms, med, sig, sig_q, half):
    """One star: its centre and each arm laid flat (reads only the given picture's luminance L).
    -> (r0, core, per arm: None = cannot be measured here, else its pieces)"""
    H, W = L.shape
    y0_, x0_, snr, core = st
    r0 = int(max(18, 2.5 * core))
    yc, xc = centre(L, y0_, x0_, core, med)
    if np.hypot(yc - y0_, xc - x0_) > max(6.0, core):    # the centroid left it for a brighter neighbour: not a
        return r0, core, [None] * len(arms)              # star of its own (that neighbour would be handled twice)
    got = []                                         # per arm: None = cannot be measured here, else its pieces
    for a in arms:
        y, x = yc, xc
        c, s = np.cos(np.radians(a)), np.sin(np.radians(a))
        # how far the arm can run inside the frame
        lim = []
        if c > 1e-6: lim.append((W - 2 - x) / c)
        if c < -1e-6: lim.append((1 - x) / c)
        if s > 1e-6: lim.append((H - 2 - y) / s)
        if s < -1e-6: lim.append((1 - y) / s)
        r1 = int(min(R_MAX, min(lim) if lim else R_MAX))
        if r1 - r0 < 30:
            got.append(None); continue
        S, flank, y, x, a = fit_arm(L, y, x, a, r0, r1, sig, half, sig_w=sig_q, bounded=True)
        ex = S[half - 1:half + 2].mean(axis=0) - flank
        # the same measure on four lines beside the arm: what the star's round skirt and the nebula give with no
        # spike there (median of four, so a star or another arm on one of them does not count)
        side = np.stack([_excess(L, y, x, a + d, r0, r1, half) for d in SIDE_DEG])
        ex = (ex - np.median(side, axis=0)).astype(np.float32)
        # how much the four side lines differ among themselves over the same 40 px: in nebula that is the scale an
        # arm has to beat, not the pixel noise
        sm = np.median(side[:, :40], axis=1)
        got.append((S, flank, y, x, a, ex, float(np.median(ex[:40])) / sig, float(sm.max() - sm.min()) / sig))
    return r0, core, got


def _pre_mark(a):
    return (tuple(a.shape), float(a[::61, ::53].sum(dtype=np.float64)))


def measure_frame(inp, linear=True, after=()):
    """For a frame that is worked in blocks (ai5_blocks): what the rule reads from the whole of it. Each block then
    takes the same stars and angles, and measures against the same noise, as the frame would have.
    after: [((y0, y1, x0, x1), picture)], what the frame has become there when the rule reads it (Correct runs first).
    "near": the stars the arms' directions and strengths were read from."""
    inp = np.asarray(inp, np.float32)
    f = {"y0": None}
    light = _lum_frame
    if not linear:
        y0 = f["y0"] = float(np.median(_lum(inp[::4, ::4])))
        if 2.0 * X_MED < y0 < 0.9:
            m = X_MED * (y0 - 1.0) / (2.0 * X_MED * y0 - X_MED - y0)
            light = lambda p: _lum_frame(_rows(lambda sl: _mtf(1.0 - m, np.clip(p[sl], 0.0, 1.0)), p.shape))
    L = light(inp)
    if after:
        L = np.array(L) if np.may_share_memory(L, inp) else L
        for (y0_, y1_, x0_, x1_), p in after:
            L[y0_:y1_, x0_:x1_] = light(np.asarray(p, np.float32))
    f["sig"], f["sig_q"] = _sigma(L), _sigma_wide(L)
    cut = []
    stars, f["med"] = find_stars(L, f["sig"], own_run=True, cut=cut)
    g = cv2.GaussianBlur(L, (0, 0), 2.0)
    f["top"] = float(np.percentile(g[::2, ::2], 99.999)) - f["med"]
    del g
    f["flux_min"] = 0.999 * cut[0] if cut else -np.inf  # a crowded frame: its fainter peaks are never looked at
    if len(stars) >= int(np.clip(MAX_STARS * L.size / 1.0e6, MAX_STARS, MAX_STARS_FRAME)):    # only so many are taken
        y, x = stars[-1][:2]
        f["flux_min"] = 0.999 * float(L[max(0, y - 15):y + 16, max(0, x - 15):x + 16].sum(dtype=np.float64))
    f["notes"] = []
    f["arms"] = find_arms(L, stars, f["med"], f["sig"], f["notes"], rescue=True) if stars else []
    f["ref"], f["near"] = None, [s_[:2] for s_ in stars[:6]]
    if f["arms"]:                                       # the cross's reference, as guard reads it from a whole frame
        cand, close = [], []
        nt = min(4, _n_threads())
        batch = max(8, 4 * nt)
        with ThreadPoolExecutor(nt) as pool:
            for b0 in range(0, min(len(stars), REF_SCAN), batch):
                part = range(b0, min(b0 + batch, REF_SCAN, len(stars)))
                for q, m_ in zip(part, pool.map(lambda q: _measure_star(L, stars[q], f["arms"], f["med"], f["sig"], f["sig_q"], 14), part)):
                    how = min(0.0 if g is None else g[6] / max(NEAR_MIN, NEAR_ROUGH * g[7]) for g in m_[2])
                    if how >= 1.0:
                        cand.append((q, np.array([g[6] for g in m_[2]], np.float64)))
                    if how >= 0.5:                      # (a near miss may count once Correct has run)
                        close.append(stars[q][:2])
                if len(cand) >= REF_STARS:
                    break
        f["near"] += close[:12]
        cand = cand[:REF_STARS]
        f["ref"] = _cross_ref(cand, len(f["arms"]), len(stars))
        y, x = stars[min(f["ref"][2], len(stars) - 1)][:2]                 # the first reference star, by its light
        f["ref_flux"] = (1.001 * float(L[max(0, y - 15):y + 16, max(0, x - 15):x + 16].sum(dtype=np.float64))
                         if cand else -np.inf)
    return f


def _cross_ref(cand, n_arms, n_stars):
    """(each arm's share, the brightest reference star's typical arm, the first reference star's place in the list)."""
    if cand:
        return (np.median(np.stack([v / max(float(np.median(v)), 1e-9) for _, v in cand]), axis=0),
                max(float(np.median(v)) for _, v in cand), cand[0][0])
    return np.ones(n_arms), float("inf"), n_stars        # no such star (a crop; a star among neighbours): a spider's
                                                         # arms are equal, and there is no cap


def measure_ahead(inp, linear=True, cancelled=None, frame=None):
    """(12-27, speed) Everything guard / guard_any read from the picture Sharpen was GIVEN alone: its luminance and
    noise, the bright stars, the arms' angles and every star's arms laid flat (a third of the rule's time, on one
    core). The engine works it out while the GPU runs the Sharpen pass and hands it to guard_any as `pre`; the result
    is the same, value for value, as without it. -> an opaque dict, or None (cancelled).
    frame: measure_frame's numbers, when inp is a block of a larger frame."""
    inp = np.asarray(inp, np.float32)
    pre = {"mark": _pre_mark(inp), "linear": bool(linear), "on": "inp", "back": None}
    src = inp
    if not linear:                                    # as guard_any: a stretched picture is read on an un-stretched copy
        y0 = float(np.median(_lum(inp[::4, ::4]))) if frame is None else frame["y0"]
        pre["y0"] = y0
        if 2.0 * X_MED < y0 < 0.9:
            m = X_MED * (y0 - 1.0) / (2.0 * X_MED * y0 - X_MED - y0)
            src = _rows(lambda sl: _mtf(1.0 - m, np.clip(inp[sl], 0.0, 1.0)), inp.shape)
            pre["on"], pre["back"] = "back", src
    L = _lum_frame(src)
    sig = _sigma(L) if frame is None else frame["sig"]
    sig_q = _sigma_wide(L) if frame is None else frame["sig_q"]
    stars, med = find_stars(L, sig, own_run=True, frame=frame)
    notes = []
    if frame is None:
        arms = find_arms(L, stars, med, sig, notes, rescue=True) if stars else []
    else:
        arms, notes = list(frame["arms"]), list(frame["notes"])
        if frame["ref"] is not None:
            light = [float(L[max(0, s_[0] - 15):s_[0] + 16, max(0, s_[1] - 15):s_[1] + 16].sum(dtype=np.float64)) for s_ in stars]
            pre["ref"] = (*frame["ref"][:2], sum(v > frame["ref_flux"] for v in light))
    meas = {}
    if stars and arms:
        for q, st in enumerate(stars):
            if cancelled is not None and cancelled():
                return None
            meas[q] = _measure_star(L, st, arms, med, sig, sig_q, 14)
    pre.update(L=L, sig=sig, sig_q=sig_q, stars=stars, med=med, arms=arms, notes=notes, meas=meas)
    return pre


def guard(inp, out, snr_lo=SNR_LO, snr_hi=SNR_HI, notes=None, skirt=True, fade_in=FADE_IN, straighten=True,
          straight_sigma=STRAIGHT_SIGMA, cross=True, fill=True, soften=None, star_feather=None, pre=None):
    soften = SOFTEN if soften is None else float(soften)
    star_feather = STAR_FEATHER if star_feather is None else float(star_feather)
    inp = np.asarray(inp, np.float32); out = np.asarray(out, np.float32)
    L = pre["L"] if pre is not None else _lum_frame(inp)   # pre: measure_ahead's reading of this same picture
    H, W = L.shape
    M = np.zeros((H, W), np.float32)
    Dm = _Patches(out.shape)
    M2 = np.zeros((H, W), np.float32)                # where the net's arm is straightened, and by what (D2)
    D2 = _Patches(out.shape)
    fills = []                                           # the arms' inner light the net took away with the halo
    if pre is not None:
        sig, sig_q, stars, med = pre["sig"], pre["sig_q"], pre["stars"], pre["med"]
    else:
        sig = _sigma(L)
        sig_q = _sigma_wide(L)                       # the ramp's unit (the finder keeps its own)
        stars, med = find_stars(L, sig, own_run=True)
    if notes is None:
        notes = []
    if not stars:
        notes.append("no bright star"); return out, M, notes
    if pre is not None:
        notes.extend(pre["notes"]); arms = pre["arms"]
    else:
        arms = find_arms(L, stars, med, sig, notes, rescue=True)
    if not arms:
        notes.append("no spike arms on the brightest stars"); return out, M, notes
    # the net's picture and (input - net) per channel: every arm cuts strips out of them, each from its own small box
    # (from a copy of the whole channel per arm it took 94 s on a 62 MP frame)
    chans = [None] if out.ndim == 2 else range(out.shape[2])
    out_pl = [_Plane(out, ci) for ci in chans]
    E_pl = [_Plane(out, ci, inp) for ci in chans]
    Lo_net = _lum_frame(out)                         # once: the net's picture is not changed until the arms are done
    half = 14
    n_arm = 0
    ref, ref_level, ref_first = None, 0.0, 0             # the cross's reference: each arm's share (light over the
                                                         # first 40 px), the brightest reference star's typical
                                                         # arm, and that star's place in the list
    ln = np.zeros((6, max(1, len(stars) * len(arms))), np.float64)   # the arms accepted so far: y, x, cos, sin, r0, reach
    ln_ex, ln_k, n_ln = [], [], 0                        # ... each one's light along itself, and which arm it is
    opposite = [min(range(len(arms)), key=lambda j: abs(((arms[j] - a - 180.0 + 180.0) % 360.0) - 180.0)) for a in arms]
    measure = lambda st: _measure_star(L, st, arms, med, sig, sig_q, half)     # one star: its centre and each arm laid flat
    def reach_of(g):                                     # (12-27) how far an arm's own light runs past r0 (0 = not
        S, flank, y, x, a, ex, near, rough = g           # readable), as work reads it below
        across = (flank - _run_median(flank, 41)) > 3.0 * sig_q
        if across.any():
            across = cv2.dilate(across.astype(np.uint8)[None], np.ones((1, 11), np.uint8))[0] > 0
            if (~across).sum() > 20:
                ii_x = np.arange(ex.size)
                ex = np.interp(ii_x, ii_x[~across], ex[~across]).astype(np.float32)
        alive = cv2.blur(ex[None], (41, 1), borderType=cv2.BORDER_REPLICATE)[0] / sig > 0.7
        if not alive[:20].any():
            return 0
        dead = np.nonzero(~alive)[0]
        return int(dead[0]) if dead.size else len(alive)

    def work(r0, core, got, whole, soft=()):             # one star: what each of its arms paints (reads only)
        packs, done = [], {}
        # (12-27) A star that has its arms as a whole cross, and one of them cannot be read: a companion beside the
        # star sits on that arm's comparison lines, its light reads as less than none at the very start, and the
        # arm 'ended after 0 px' (the star Frank marked on IC 2169: two of four arms). A spider's arms are equally
        # long, so that arm runs as far as the middle of the star's arms that can be read.
        reach = 0
        if soft:
            ok_ = [e_ for e_ in (reach_of(got[k]) for k in whole if got[k] is not None) if e_ >= 25]
            reach = int(np.median(ok_)) if ok_ else 0
        for k, g in enumerate(got):
            if g is None:
                continue
            S, flank, y, x, a, ex, near, rough = g
            # this star shows the arm: a real line over its first 40 px, and the vane's other arm too (when the frame
            # holds it)
            if k not in whole:
                if near < max(NEAR_MIN, NEAR_ROUGH * rough):
                    continue
                o = got[opposite[k]]
                if o is not None and o[6] < 0.5 * NEAR_MIN:
                    continue
            c, s = np.cos(np.radians(a)), np.sin(np.radians(a))
            # Another star's arm (or a star) lying ACROSS this one lifts the flank the arm is measured against, and
            # the arm seems to dip there: it was handed back from that point on, a hard step in the spike (NGC 660,
            # 12-16). Those columns are bridged before the arm's brightness is read.
            fl_run = _run_median(flank, 41)
            across = (flank - fl_run) > 3.0 * sig_q
            if across.any():
                across = cv2.dilate(across.astype(np.uint8)[None], np.ones((1, 11), np.uint8))[0] > 0
                if (~across).sum() > 20:
                    ii_x = np.arange(ex.size)
                    ex = np.interp(ii_x, ii_x[~across], ex[~across]).astype(np.float32)
            amp = cv2.blur(ex[None], (21, 1), borderType=cv2.BORDER_REPLICATE)[0] / sig_q
            # the arm ends where its light, averaged over 41 px along it, stays under 0.7 sigma per pixel
            far = cv2.blur(ex[None], (41, 1), borderType=cv2.BORDER_REPLICATE)[0] / sig
            alive = far > 0.7
            dead = np.nonzero(~alive)[0]
            end = int(dead[0]) if dead.size else len(alive)
            if not alive[:20].any() or end < 25:
                if k not in soft or reach < 25:
                    continue
                end = int(min(reach, len(alive)))        # (12-27) see reach above
                if end < 25:
                    continue
            q = np.clip((snr_hi - amp) / (snr_hi - snr_lo), 0.0, 1.0)
            q = np.maximum.accumulate(q)                 # once faint, faint all the way out
            q[end:] = 0.0
            if fade_in and end > fade_in:                # ... and in over the first px: no hard inner edge
                q[:fade_in] *= np.linspace(0.0, 1.0, fade_in, dtype=np.float32)
            if end < len(q):                             # fade the mask out over the last 15 px
                k0 = max(0, end - 15)
                q[k0:end] *= np.linspace(1.0, 0.0, end - k0, dtype=np.float32)
            if q.max() <= 0 and not straighten:
                continue
            # stars sitting on the arm keep the net's result: compact light above the arm's own smooth run
            sm = cv2.blur(S, (31, 1), borderType=cv2.BORDER_REPLICATE)
            blob = ((S - sm) > np.maximum(8.0 * sig, 1.0 * np.abs(sm - flank[None]))).astype(np.uint8)
            blob = cv2.dilate(blob, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
            keep = 1.0 - cv2.GaussianBlur(blob.astype(np.float32), (0, 0), 2.0)
            if k in soft and blob.any():
                # (12-27) ... and where a star sits anywhere in the strip (14 px either side of the arm), a soft arm
                # keeps the net's result right across: the given picture's strip there holds that star's old wide
                # halo, and handed back it stood as a pale band beside a close pair (IC 2169).
                col_ = cv2.dilate(blob.any(axis=0).astype(np.uint8)[None], np.ones((1, 21), np.uint8))[0].astype(np.float32)
                keep = keep * (1.0 - cv2.GaussianBlur(col_[None], (0, 0), 4.0)[0])[None, :]
            # paint: every pixel of the arm's box takes q(r) x w(t) x keep(t, r)
            x0, x1 = sorted((x + r0 * c, x + (r0 + end) * c)); y0, y1 = sorted((y + r0 * s, y + (r0 + end) * s))
            xa, xb = int(max(0, x0 - half)), int(min(W, x1 + half + 1)); ya, yb = int(max(0, y0 - half)), int(min(H, y1 + half + 1))
            if xb <= xa or yb <= ya:
                continue
            dx = (np.arange(xa, xb, dtype=np.float32) - x)[None, :]; dy = (np.arange(ya, yb, dtype=np.float32) - y)[:, None]
            r = dx * c + dy * s; t = -dx * s + dy * c
            inside = (r >= r0) & (r <= r0 + end - 1) & (np.abs(t) <= half)
            w = np.clip((HALF_OUT - np.abs(t)) / (HALF_OUT - HALF_FLAT), 0.0, 1.0)
            w = w * w * (3 - 2 * w)
            mapx = (r - r0).astype(np.float32); mapy = (t + half).astype(np.float32)
            qq = cv2.remap((q[None] * keep).astype(np.float32), mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            m = np.where(inside, qq * w, 0.0).astype(np.float32)
            pk = [ya, yb, xa, xb, m, None, None, None]   # what this arm paints; painted in the stars' order below
            if skirt:                                    # the net's own skirt under the arm (see _skirt_diff)
                n = S.shape[1]
                rho = np.sqrt(dx * dx + dy * dy) - r0
                pk[5] = [np.interp(rho.ravel(), np.arange(n, dtype=np.float32), d).reshape(rho.shape).astype(np.float32)
                         for d in _skirt_diff(E_pl, y, x, a, r0, r0 + n - 1)]
            if straighten:
                # The net's own arm where the rule keeps it: on a faint or drizzled arm its thin crest wanders and
                # beads with the noise. The arm's light over its own flank, as a share of the arm's smooth run
                # P(r) (read on what Sharpen was given), is averaged ALONG the arm and put back on P(r). A straight
                # clean arm is P(r) x g(t) and comes back as it went in; the light across the arm is kept.
                n = S.shape[1]
                q2 = np.ones(n, np.float32)
                q2[end:] = 0.0
                if fade_in and end > fade_in:
                    q2[:fade_in] *= np.linspace(0.0, 1.0, fade_in, dtype=np.float32)
                if end < n:
                    k0 = max(0, end - 15)
                    q2[k0:end] *= np.linspace(1.0, 0.0, end - k0, dtype=np.float32)
                # ... with the columns a star sits on, and 10 px either side (its skirt), bridged: a star's own light
                # is not the arm's, and it made a bright stub beside a star pair on the Soul frame
                med_s = _run_median(S, 31)
                blob_s = ((S - med_s) > np.maximum(6.0 * sig_q, 0.2 * np.abs(med_s - flank[None]))).astype(np.uint8)
                blob_s = cv2.dilate(blob_s, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
                onarm = (np.maximum(blob, blob_s)[half - 8:half + 9] > 0).any(axis=0).astype(np.uint8)
                onarm = cv2.dilate(onarm[None], np.ones((1, 21), np.uint8))[0] > 0
                ex_p = ex
                if onarm.any() and (~onarm).sum() > 20:
                    ii = np.arange(n)
                    ex_p = np.interp(ii, ii[~onarm], ex[~onarm]).astype(np.float32)
                P = np.maximum(cv2.blur(_run_median(ex_p, 41)[None], (21, 1), borderType=cv2.BORDER_REPLICATE)[0],
                               sig_q).astype(np.float32)
                # stars, and anything else compact and bright in the NET's strip, stay out of the average and keep
                # the net's result
                So_l = _strip(Lo_net, y, x, a, r0, r0 + n - 1, half)
                smo = cv2.blur(So_l, (31, 1), borderType=cv2.BORDER_REPLICATE)
                Fl = np.median(np.concatenate([So_l[:5], So_l[-5:]], axis=0), axis=0)
                blob_o = ((So_l - smo) > np.maximum(8.0 * sig, 1.0 * np.abs(smo - Fl[None]))).astype(np.uint8)
                blob_o = cv2.dilate(blob_o, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
                # ... and so do the stars ON the arm, found where the arm is still smooth (what Sharpen was given):
                # compact light over the arm's running median along itself
                both = np.maximum(np.maximum(blob, blob_o), blob_s)
                # A blob only the NET shows, with nothing compact there in what it was given (a bead, or the bright
                # tip where its arm starts after the halo), is not a star: it stays out of the average and is
                # replaced by it. A real star, however faint in the given picture, keeps the net's result.
                Sg = cv2.blur(S, (3, 3), borderType=cv2.BORDER_REPLICATE)
                med_g = _run_median(Sg, 31)
                seed = ((Sg - med_g) > np.maximum(1.5 * sig_q, 0.08 * np.abs(med_g - flank[None]))).astype(np.uint8)
                seed = cv2.dilate(seed, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
                n_lab, lab = cv2.connectedComponents(blob_o)
                real_o = np.zeros_like(blob_o)
                for j in range(1, n_lab):
                    comp = lab == j
                    if seed[comp].any():
                        real_o[comp] = 1
                real = np.maximum(np.maximum(blob, blob_s), real_o)
                # A star BESIDE the arm (on one flank only) lifts the background the arm is measured against: the
                # average then dug a dark notch into the arm either side of it (Soul, untouched-picture test, 12-16).
                # Those columns keep the net's arm and stay out of the average.
                # (6 sigma: below that the dent is under 1 sigma; a blip only the net shows is not a star)
                side = _one_sided(S, 6.0 * sig_q) | (_one_sided(So_l, 6.0 * sig_q) & _one_sided(S, 3.0 * sig_q))
                if side.any():
                    both[:, side] = 1
                    real[:, side] = 1
                # the hand-over to a star on the arm, by distance from the star's mask: nothing changes more than
                # 3 px inside the mask's edge (the mask is 5.5 px wider than the star: a blur of the mask reached
                # the star's middle), the arm is whole 2.5 x star_feather - 3 px outside it
                realb = (real > 0).astype(np.uint8)
                if realb.any() and not realb.all():
                    d_ = cv2.distanceTransform(1 - realb, cv2.DIST_L2, 5) - cv2.distanceTransform(realb, cv2.DIST_L2, 5)
                    u_ = np.clip((d_ + 3.0) / max(2.5 * star_feather, 1.0), 0.0, 1.0)
                    keep2 = (u_ * u_ * (3.0 - 2.0 * u_)).astype(np.float32)
                else:
                    keep2 = np.full(real.shape, 0.0 if realb.any() else 1.0, np.float32)
                valid = 1.0 - both.astype(np.float32)
                ks = int(2 * round(3.0 * straight_sigma) + 1)
                den = cv2.GaussianBlur(valid, (ks, 1), straight_sigma, borderType=cv2.BORDER_REFLECT_101)
                q2m = cv2.remap((q2[None] * keep2).astype(np.float32), mapx, mapy, cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                m2 = np.where(inside, q2m * w, 0.0).astype(np.float32)
                dimgs = []
                cs = slice(half - 7, half + 8)
                colbad = (both[cs] > 0).any(axis=0)
                ii_ = np.arange(n)
                bright = np.clip((P / sig_q - 6.0) / 6.0, 0.0, 1.0)
                wcols = (~colbad) & (bright > 0.5)               # the arm's healthy columns, for its width
                w2_g = _width2((S - flank[None]) / P[None], wcols, half) if soften > 0 else None
                for Pl in out_pl:
                    So = _strip(Pl, y, x, a, r0, r0 + n - 1, half)
                    Fo = np.median(np.concatenate([So[:5], So[-5:]], axis=0), axis=0).astype(np.float32)
                    if side.any():                           # there: the other side's level at the same distance
                        Fo = np.where(side, np.minimum(np.median(So[:5], axis=0), np.median(So[-5:], axis=0)), Fo).astype(np.float32)
                    Fo = cv2.blur(Fo[None], (15, 1), borderType=cv2.BORDER_REPLICATE)[0]
                    Xo = (So - Fo[None]) / P[None]
                    num = cv2.GaussianBlur(Xo * valid, (ks, 1), straight_sigma, borderType=cv2.BORDER_REFLECT_101)
                    Xs = np.where(den > 0.2, num / np.maximum(den, 1e-3), Xo)
                    # Along the arm the light stays where the net put it: each distance keeps the light it had
                    # across the arm (that run smoothed over 15 px: beads even out, the arm's taper toward the star
                    # stays). Without this a steep taper was flattened into a bar (NGC 660, 12-16).
                    A_o = Xo[cs].sum(axis=0)
                    if colbad.any() and (~colbad).sum() > 20:
                        A_o = np.interp(ii_, ii_[~colbad], A_o[~colbad]).astype(np.float32)
                    A_t = cv2.blur(_run_median(A_o, 15)[None], (9, 1), borderType=cv2.BORDER_REPLICATE)[0]
                    A_s = Xs[cs].sum(axis=0)
                    f_ = np.where(A_s > 0.5, A_t / np.maximum(A_s, 0.5), 1.0)
                    f_ = 1.0 + bright * (np.clip(f_, 0.5, 2.0) - 1.0)
                    f_ = cv2.blur(f_[None].astype(np.float32), (9, 1), borderType=cv2.BORDER_REPLICATE)[0]
                    Xs = Xs * f_[None]
                    s_ = _soft_sigma(w2_g, _width2(Xs, wcols, half) if w2_g is not None else None, soften)
                    if s_ > 0:                               # wider across, the same light across
                        Xs = cv2.GaussianBlur(Xs, (1, 0), sigmaX=0.01, sigmaY=s_, borderType=cv2.BORDER_REPLICATE)
                    Xs = np.maximum(Xs, np.minimum(Xo, 0.0))     # never a hole under the arm's own background
                    dl = ((Xs - Xo) * P[None]).astype(np.float32)
                    dimgs.append(cv2.remap(dl, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0))
                pk[6], pk[7] = m2, dimgs
            packs.append(pk)
            done[k] = (y, x, a, end, q.copy(), amp)
        fl = []                                          # the inner fills of this star's arms
        fl_gi = []                                       # (12-23) ... the ones read on the given picture (_given_join)
        if fill and done:
            # The arm between the star's edge and where the net's own arm is whole. Sharpen shrinks the star's halo and
            # the part of the spike that sat inside the halo goes with it. For an arm the rule keeps from the net
            # (bright past r0): its light across itself is read from r0 on, on what Sharpen was given (Ag) and on the
            # net's result (An); the net's share of it on the healthy stretch is kap. Inside r0, where neither can be
            # read, the light carries on inward as a power of the distance. Where the net holds less than its share,
            # the arm is raised to that light as a thin line with the net's own cross profile.
            # (12-19) An arm HANDED BACK at its start (faint where it leaves the star) had no fill, and where Sharpen
            # shrinks the star well inside r0 the arm stopped short of it: a dark gap on all four arms of a Soul
            # star (Frank: "the spike isnt touching the star"). Such an arm is joined to the star too: its light is
            # read on its first healthy columns (15 px and more past r0, on what Sharpen was given), with the given
            # picture's own cross profile, and carried inward as a power of the distance. It is laid after the
            # hand-back (see lay), from the star's edge out to where it was read, and only raises.
            tgt, tgb = {}, {}
            f0_ = int(fade_in or 0)
            for k, (y, x, a, end, q, amp) in done.items():
                kept = float(np.median(amp[10:30])) >= snr_hi
                back = float(np.mean(q[f0_:f0_ + 12])) >= 0.5
                if end < FILL_MIN_END:
                    continue
                before = end >= 40 and (kept or back)        # the arms the fill took before 12-23
                G = _strip(L, y, x, a, r0, r0 + end - 1, half)
                N = _strip(Lo_net, y, x, a, r0, r0 + end - 1, half)
                med_g = _run_median(G, 31)
                bl = ((G - med_g) > np.maximum(6.0 * sig_q, 0.2 * np.abs(med_g - np.median(np.concatenate([G[:5], G[-5:]], axis=0), axis=0)[None]))).astype(np.uint8)
                bl = cv2.dilate(bl, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
                bad = bl[half - FILL_HALF:half + FILL_HALF + 1].any(axis=0)
                rg, Ag = _arm_light(G, r0, half, bad)
                rn, An = _arm_light(N, r0, half, bad)
                sel0 = np.zeros(end, bool)
                sel0[15:min(end, 55)] = True
                sel0 &= (~bad) & (Ag > 3.0 * sig_q)
                sel = sel0 & (q[:end] < 0.5)
                if not before:                               # (12-23) see _given_join
                    j_ = _given_join(L, Lo_net, y, x, a, core, r0, end, q, bl, bad, sig_q, half, line=k in soft)
                    if j_ is not None:
                        fl_gi.append(j_)
                    continue
                if not kept or sel.sum() < 8:                # not an arm kept from the net: one handed back?
                    cols = np.nonzero(sel0 & (q[:end] >= 0.5))[0]
                    if not back or cols.size < 8:
                        j_ = _given_join(L, Lo_net, y, x, a, core, r0, end, q, bl, bad, sig_q, half, line=k in soft)   # (12-23)
                        if j_ is not None:
                            fl_gi.append(j_)
                        continue
                    pg = np.clip(np.median(rg[half - FILL_HALF:half + FILL_HALF + 1][:, cols] / np.maximum(Ag[cols], 1e-12)[None], axis=1),
                                 0.0, None).astype(np.float32)
                    if pg.sum() <= 0 or (k in soft and not _is_line(pg)):
                        continue
                    okp = (~bad) & (Ag > 0)
                    okp[:15] = False
                    okp[120:] = False
                    p_ = 0.8
                    if okp.sum() >= 24:
                        p_ = float(np.clip(-np.polyfit(np.log((r0 + np.nonzero(okp)[0]).astype(np.float64)),
                                                       np.log(Ag[okp].astype(np.float64)), 1)[0], 0.5, 1.2))
                    ca = cols[:20]
                    tgb[k] = (float(np.median(Ag[ca])), float(r0 + np.median(ca)), p_, pg / pg.sum(), bl)
                    continue
                kap = float(np.clip(np.percentile(An[sel] / Ag[sel], 75), 0.7, 2.0))
                prof = np.median(rn[half - FILL_HALF:half + FILL_HALF + 1][:, sel] / np.maximum(An[sel], 1e-12)[None], axis=1)
                prof = np.clip(prof, 0.0, None).astype(np.float32)
                if prof.sum() <= 0 or (k in soft and not _is_line(prof)):
                    continue
                if soften > 0:                               # the inner fill as wide as the arm it meets
                    pg = np.clip(np.median(rg[half - FILL_HALF:half + FILL_HALF + 1][:, sel] / np.maximum(Ag[sel], 1e-12)[None], axis=1), 0.0, None)
                    tt_ = np.arange(-FILL_HALF, FILL_HALF + 1, dtype=np.float64)
                    w2 = [float((p_ * (tt_ - (p_ * tt_).sum() / p_.sum()) ** 2).sum() / p_.sum()) if p_.sum() > 0 else None
                          for p_ in (pg.astype(np.float64), prof.astype(np.float64))]
                    s_ = _soft_sigma(w2[0], w2[1], soften)
                    if s_ > 0:
                        prof = cv2.GaussianBlur(prof[:, None], (1, 0), sigmaX=0.01, sigmaY=s_, borderType=cv2.BORDER_REPLICATE)[:, 0]
                prof /= prof.sum()
                tgt[k] = (kap * np.clip(Ag, 0.0, None), An, prof, bl, bad)
            for k, (T, An, prof, bl, bad) in tgt.items():
                y, x, a, end, q, amp = done[k]
                o = tgt.get(opposite[k])
                if o is not None and opposite[k] != k:           # never more than the opposite arm shows there (+15 %)
                    m_ = min(T.size, o[0].size)
                    T = T.copy()
                    T[:m_] = np.minimum(T[:m_], 1.15 * o[0][:m_])
                # inward of r0: T(r) = T_a (r_a / r)^p, p read on the first 45 px (0.5 .. 2)
                rr = r0 + np.arange(end, dtype=np.float32)
                okc = (~bad) & (T > 0)
                okc[:3] = False
                okc[45:] = False
                p_ = 1.2
                if okc.sum() >= 12:
                    p_ = float(np.clip(-np.polyfit(np.log(rr[okc]), np.log(T[okc]), 1)[0], 0.5, 1.2))
                T_a = float(np.median(T[3:12]))
                r_a = float(r0 + 7)
                r_in = int(max(4, round(0.5 * core)))
                n_in = r0 - r_in
                rin = r_in + np.arange(n_in, dtype=np.float32)
                Tall = np.concatenate([T_a * np.minimum((r_a / rin) ** p_, 3.0), T]).astype(np.float32)
                # how much of its share the net holds, from r0 on; all of it counts as missing inside r0
                miss = np.clip(1.0 - An / np.maximum(T, 1e-12), 0.0, 1.0)
                miss = cv2.blur(miss[None].astype(np.float32), (9, 1), borderType=cv2.BORDER_REPLICATE)[0]
                u = np.clip((miss - 0.15) / 0.25, 0.0, 1.0)
                u = u * u * (3 - 2 * u)
                u = u * (1.0 - q[:end])                          # where the arm is given back, nothing is missing
                u[bad] = 0.0
                k0 = max(0, end - 15)
                u[k0:] *= np.linspace(1.0, 0.0, end - k0, dtype=np.float32)
                uall = np.concatenate([np.ones(n_in, np.float32), u]).astype(np.float32)
                uall = cv2.blur(uall[None], (5, 1), borderType=cv2.BORDER_REPLICATE)[0]
                n2 = n_in + end
                Ms = np.zeros((2 * half + 1, n2), np.float32)     # the model arm over its own background, strip coords
                Ms[half - FILL_HALF:half + FILL_HALF + 1] = prof[:, None] * Tall[None, :]
                Us = np.broadcast_to(uall[None, :], Ms.shape).copy()
                Us[:, n_in:] *= 1.0 - cv2.GaussianBlur(bl.astype(np.float32), (0, 0), 2.0)
                # (12-27) an arm taken on the star's decision alone (`soft`) gets back what the picture had and
                # never more: its fills put no pixel over the picture Sharpen was given (a fill carried inward as a
                # power of the distance stood a third over the given arm beside a round star, as pale wings)
                fl.append((y, x, a, r_in, n2, Ms, Us, r0, False, k in soft))
            for k, (T_a, r_a, p_, prof, bl) in tgb.items():      # the handed-back arms (laid after the hand-back)
                y, x, a, end, q, amp = done[k]
                o = tgb.get(opposite[k])
                if o is not None and opposite[k] != k:           # never more than the opposite arm shows there (+15 %)
                    T_a = min(T_a, 1.15 * o[0] * (o[1] / r_a) ** o[2])
                r_in = int(max(4, round(0.5 * core)))
                n2 = int(round(r_a)) - r_in
                n_in = r0 - r_in
                if n2 - n_in < 4:
                    continue
                rin = r_in + np.arange(n2, dtype=np.float32)
                Tall = (T_a * np.minimum((r_a / rin) ** p_, 3.0)).astype(np.float32)
                uall = np.ones(n2, np.float32)
                nf = min(BACK_FADE, n2)
                uall[n2 - nf:] = np.linspace(1.0, 0.0, nf, dtype=np.float32)
                Ms = np.zeros((2 * half + 1, n2), np.float32)
                Ms[half - FILL_HALF:half + FILL_HALF + 1] = prof[:, None] * Tall[None, :]
                Us = np.broadcast_to(uall[None, :], Ms.shape).copy()
                Us[:, n_in:] *= 1.0 - cv2.GaussianBlur(bl[:, :n2 - n_in].astype(np.float32), (0, 0), 2.0)
                fl.append((y, x, a, r_in, n2, Ms, Us, r_in + n2 + 1, True, k in soft))   # (r0f past its end: the cap holds all along)
            fl.extend(fl_gi)
        return packs, fl

    # The stars are measured and worked on all cores, a batch at a time; what they found is painted in the stars'
    # own order (a brighter star's arm keeps its pixels), so the result is the same as one star after another.
    # (4: measured on a 62 MP frame, 17.6 s on 1 thread, 12.8 s on 4, 16.2 s on 16 - many small steps, and past
    # four the threads wait on each other)
    nt = min(4, _n_threads()) if len(stars) >= 8 else 1
    pool = ThreadPoolExecutor(nt) if nt > 1 else None
    cv_n = cv2.getNumThreads()
    try:
        if pool is not None:
            cv2.setNumThreads(1)                         # the pool owns the cores
        run = (lambda f, items: list(pool.map(f, items))) if pool is not None else (lambda f, items: [f(i) for i in items])
        batch = max(8, 4 * nt)
        # The reference for the cross as a whole, found before any star is decided (12-19). It was one star, the first
        # whose every arm passes on its own, and only the stars after it were compared with it. On the Soul frame
        # that star has one arm reading 3 x its other three, so no star's arms stood "in the same proportion" and
        # the test passed nobody: a bright star among three close neighbours (they sit on its comparison lines)
        # kept one handled arm beside three of the net's thin ones (Frank: "it doesnt grab all spikes"). Now: the
        # middle of up to REF_STARS such stars, each one's arms over its own typical arm, and the stars brighter
        # than the first of them are compared too.
        meas, cand = (dict(pre["meas"]) if pre is not None else {}), []
        known = pre.get("ref") if pre is not None else None      # a block of a larger frame: that frame's reference
        if cross and known is None:
            for b0 in range(0, min(len(stars), REF_SCAN), batch):
                for i_, m_ in enumerate(run(lambda q: meas.get(q) or measure(stars[q]),
                                            range(b0, min(b0 + batch, REF_SCAN, len(stars))))):
                    meas[b0 + i_] = m_
                    if all(g is not None and g[6] >= max(NEAR_MIN, NEAR_ROUGH * g[7]) for g in m_[2]):
                        cand.append((b0 + i_, np.array([g[6] for g in m_[2]], np.float64)))
                if len(cand) >= REF_STARS:
                    break
            cand = cand[:REF_STARS]
        if cross:
            ref, ref_level, ref_first = known if known is not None else _cross_ref(cand, len(arms), len(stars))
        for b0 in range(0, len(stars), batch):
            jobs = []
            for si, (r0, core, got) in enumerate(run(lambda q: meas.pop(q, None) or measure(stars[q]),
                                                     range(b0, min(b0 + batch, len(stars)))), b0):
                # A star sitting ON a brighter star's arm: along that axis its 'arms' are the brighter star's light
                # (towards it they rise like an arm's inner end). Handled as its own, the stretch between a Soul
                # pair came back as a box with a hard start (12-18). That axis is left to the brighter star's
                # arm, unless this star's own arm past it is clearly the brighter thing there (a real spike).
                g0 = next((g for g in got if g is not None), None)
                if n_ln and g0 is not None:
                    dx_ = g0[3] - ln[1, :n_ln]; dy_ = g0[2] - ln[0, :n_ln]
                    al_ = dx_ * ln[2, :n_ln] + dy_ * ln[3, :n_ln] - ln[4, :n_ln]
                    on_ = (al_ >= 0) & (al_ < ln[5, :n_ln]) & (np.abs(dy_ * ln[2, :n_ln] - dx_ * ln[3, :n_ln]) <= FILL_HALF)
                    for j in np.nonzero(on_)[0]:
                        lk = ln_k[j]
                        seg = ln_ex[j][int(al_[j]) + 12:int(al_[j]) + 40]
                        g_ = got[lk]
                        if g_ is not None and seg.size >= 8 and float(np.median(seg)) < 0.5 * float(np.median(g_[5][:40])):
                            continue
                        got[lk] = None; got[opposite[lk]] = None
                # The cross as a whole. A star that shows most of the frame's arms, each in the same proportion as the
                # reference stars' (see above), has them all: nebula or a neighbour beside one arm does not veto it.
                # A star fainter than the first reference star has no brighter arms than 1.5 x the reference's.
                own = [g is not None and g[6] >= max(NEAR_MIN, NEAR_ROUGH * g[7]) for g in got]
                whole = set()
                if cross and ref is not None:
                    lit = [k for k, g in enumerate(got) if g is not None and ref[k] > 0 and g[6] * sig / sig_q >= NEAR_MIN]
                    if len(lit) >= max(3, len(arms) - 1):
                        ratio = np.array([got[k][6] / ref[k] for k in lit])
                        mid = float(np.median(ratio))
                        if ((si < ref_first or mid <= 1.5 * ref_level)
                                and bool(np.all((ratio > 0.5 * mid) & (ratio < 2.0 * mid)))):
                            whole = set(lit)
                            # ... and the cross's last arm with them when it too stands in that proportion: a star that
                            # shows three arms has the fourth, and leaving it out left one sharp wandering arm beside
                            # three handled ones (Soul, 12-16)
                            for k, g in enumerate(got):
                                if k not in whole and g is not None and ref[k] > 0 and 0.5 * mid < g[6] / ref[k] < 2.0 * mid:
                                    whole.add(k)
                # (12-27) One decision per star. The bar an arm has to clear on its own grows with how uneven the four
                # lines beside it are, and a companion or nebula beside one arm lifts it: of the 80 stars of Frank's
                # IC 2169 frame that show the cross and have an arm that passes on its own, 13 had all four pass and
                # 67 one to three, and the arms left to the net came out as detached dashes beside the handled ones
                # (Frank: "the rule not touching them correctly and consistantly"). So a star that has ONE arm
                # taken above has its arms: where its typical arm reads STAR_MED (the second faintest, as a
                # neighbour ON an arm lifts that arm's reading and one on its comparison lines lowers it; the
                # faintest when the frame's edge hides one), every arm not taken above joins (`soft`), but for an
                # arm over STAR_HI x the typical one (a neighbour's light: a tight triple came back with stubs
                # through its stars). A star with NO arm taken above stays as it was: taking those on the typical
                # arm alone was tried and added 39 stars with no line to show (a stub laid past a small neighbour,
                # a flat pale band beside a round star; Frank: "completely wrong").
                soft = set()
                if cross and (whole or any(own)) and len(whole) < len(arms):
                    vv = sorted(g[6] for g in got if g is not None)
                    if len(vv) >= max(3, len(arms) - 1):
                        typ = vv[1 if len(vv) == len(arms) else 0]
                        if typ >= STAR_MED:
                            soft = set(k for k, g in enumerate(got) if g is not None and k not in whole and not own[k]
                                       and g[6] <= STAR_HI * typ)
                            whole = whole | soft
                for k, g in enumerate(got):              # this star's arms, for the fainter stars that sit on them
                    if g is None or not (k in whole or own[k]):
                        continue
                    far_ = cv2.blur(g[5][None], (41, 1), borderType=cv2.BORDER_REPLICATE)[0] / sig
                    dead_ = np.nonzero(far_ <= 0.7)[0]
                    end_ = int(dead_[0]) if dead_.size else int(far_.size)
                    if end_ >= 25 and n_ln < ln.shape[1]:
                        ln[:, n_ln] = (g[2], g[3], np.cos(np.radians(g[4])), np.sin(np.radians(g[4])), r0, end_)
                        ln_ex.append(g[5]); ln_k.append(k); n_ln += 1
                jobs.append((r0, core, got, whole, soft))
            for packs, fl in run(lambda j: work(*j), jobs):
                for (ya, yb, xa, xb, m, dmaps, m2, dimgs) in packs:
                    if dmaps is not None:
                        top = m > M[ya:yb, xa:xb]
                        Dm.put(ya, xa, top, dmaps)
                    M[ya:yb, xa:xb] = np.maximum(M[ya:yb, xa:xb], m)
                    if m2 is not None:
                        top2 = m2 > M2[ya:yb, xa:xb]
                        D2.put(ya, xa, top2, dimgs)
                        M2[ya:yb, xa:xb] = np.maximum(M2[ya:yb, xa:xb], m2)
                    n_arm += 1
                fills.extend(fl)
    finally:
        if pool is not None:
            pool.shutdown(wait=True)
            cv2.setNumThreads(cv_n)
    n_sj = 0
    if fill and NEAR_NOTE in notes:
        # (12-23) Short spikes (the arms were found on the ring nearer the star): on the comet field the rule's own
        # pass took the four brightest stars only (the others' arms lie mostly inside its 18 px start), and the next
        # 31 kept the 30 - 40 % of their arms Correct took. Every arm not joined above is joined (_given_join) when
        # both arms of its vane show a line, 3 sigma per pixel over their flanks 12 - 24 px out. (Laid after the
        # hand-back and any fill above, it adds only what is still missing.)
        joined = [(f[0], f[1], f[2]) for f in fills if f[9]]   # arms already joined in the pass
        for (y0_, x0_, snr_, core_) in stars:
            yc, xc = centre(L, y0_, x0_, core_, med)
            if np.hypot(yc - y0_, xc - x0_) > max(6.0, core_):
                continue                                 # (the centroid left for a brighter neighbour)
            r0e = int(max(SHORT_R0, 2.5 * core_))
            got_ = {}
            for k, a in enumerate(arms):
                c, s = np.cos(np.radians(a)), np.sin(np.radians(a))
                lim = []
                if c > 1e-6: lim.append((W - 2 - xc) / c)
                if c < -1e-6: lim.append((1 - xc) / c)
                if s > 1e-6: lim.append((H - 2 - yc) / s)
                if s < -1e-6: lim.append((1 - yc) / s)
                end_e = int(min(40, (min(lim) if lim else R_MAX) - r0e))
                if end_e < FILL_MIN_END:
                    continue
                G = _strip(L, yc, xc, a, r0e, r0e + end_e - 1, half)
                fl_ = np.concatenate([G[:5], G[-5:]], axis=0).mean(axis=0)
                done_ = any(abs(yc - jy) + abs(xc - jx) < 2.0 * core_ + 6.0 and abs(((ja - a + 180.0) % 360.0) - 180.0) < 6.0
                            for jy, jx, ja in joined)
                got_[k] = (float(np.median((G[half - 1:half + 2].mean(axis=0) - fl_)[:12])) / sig, G, end_e, done_)
            for k, (e_, G, end_e, done_) in got_.items():
                o_ = got_.get(opposite[k])
                if done_ or e_ < 3.0 or o_ is None or o_[0] < 3.0:
                    continue
                med_g = _run_median(G, 31)
                bl = ((G - med_g) > np.maximum(6.0 * sig_q, 0.2 * np.abs(med_g - np.median(np.concatenate([G[:5], G[-5:]], axis=0), axis=0)[None]))).astype(np.uint8)
                bl = cv2.dilate(bl, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
                bad = bl[half - FILL_HALF:half + FILL_HALF + 1].any(axis=0)
                j_ = _given_join(L, Lo_net, yc, xc, arms[k], core_, r0e, end_e, np.zeros(end_e, np.float32), bl, bad, sig_q, half)
                if j_ is not None:
                    fills.append(j_)
                    n_sj += 1
    notes.append(f"{n_arm} arm(s) kept on {len(stars)} bright star(s); {100.0 * float((M > 0.5).mean()):.2f} % of the frame given back"
                 + (f", {100.0 * float((M2 > 0.5).mean()):.2f} % straightened" if straighten else "")
                 + (f", {n_sj} short arm(s) joined to their star" if n_sj else ""))
    # Only where an arm is does anything change: the net's picture is copied and those pixels rewritten. (Blending
    # the whole frame cost 15 s and gigabytes on a 62 MP colour frame; the numbers are the same.)
    out_pl = E_pl = Lo_net = None                        # every arm is read: only the painting is left
    out = out.copy()
    if straighten:
        ys, xs = np.nonzero(M2)
        if ys.size:
            m2v = M2[ys, xs]
            out[ys, xs] = out[ys, xs] + D2.at(ys, xs) * (m2v if out.ndim == 2 else m2v[:, None])
    def lay(late):                                       # the inner fills: before the hand-back for an arm kept from
        fl_now = [f for f in fills if f[8] == late] if fill else []   # the net, after it for an arm handed back
        if not fl_now:
            return
        top = float(out.max())
        Lo = _lum_frame(out)
        for (y, x, a, r_in, n2, Ms, Us, r0f, _late, cap_px) in fl_now:
                c, s = np.cos(np.radians(a)), np.sin(np.radians(a))
                x0, x1 = sorted((x + r_in * c, x + (r_in + n2) * c)); y0, y1 = sorted((y + r_in * s, y + (r_in + n2) * s))
                xa, xb = int(max(0, x0 - half)), int(min(W, x1 + half + 1)); ya, yb = int(max(0, y0 - half)), int(min(H, y1 + half + 1))
                if xb <= xa or yb <= ya:
                    continue
                dx = (np.arange(xa, xb, dtype=np.float32) - x)[None, :]; dy = (np.arange(ya, yb, dtype=np.float32) - y)[:, None]
                r = dx * c + dy * s; t = -dx * s + dy * c
                mx, my = (r - r_in).astype(np.float32), (t + half).astype(np.float32)
                ins = (r >= r_in) & (r <= r_in + n2 - 1) & (np.abs(t) <= FILL_HALF + 1)
                # the arm's own background at each distance: the net's level just beside the arm (8 - 10 px off it)
                So = _strip(Lo, y, x, a, r_in, r_in + n2 - 1, half)
                Bk = np.median(np.concatenate([So[half - 10:half - 7], So[half + 8:half + 11]], axis=0), axis=0).astype(np.float32)
                # a star beside the arm is not its background: there, the other side's level at the same distance
                Bt, Bb = np.median(So[half - 10:half - 7], axis=0), np.median(So[half + 8:half + 11], axis=0)
                dB = (Bt - Bb).astype(np.float32)
                sideb = np.abs(dB - _run_median(dB, 41)) > 6.0 * sig_q
                if sideb.any():
                    sideb = cv2.dilate(sideb.astype(np.uint8)[None], np.ones((1, 11), np.uint8))[0] > 0
                    Bk = np.where(sideb, np.minimum(Bt, Bb), Bk).astype(np.float32)
                Bk = cv2.blur(Bk[None], (5, 1), borderType=cv2.BORDER_REPLICATE)[0]
                want = cv2.remap(Ms + Bk[None, :], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                uu = cv2.remap(Us, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                add = np.where(ins, uu * np.clip(want - Lo[ya:yb, xa:xb], 0.0, None), 0.0).astype(np.float32)
                # inside the star's old halo the arm never takes more light, summed across itself at each distance,
                # than the net took away there: a picture the net left alone gets nothing. (Per pixel it may stand
                # over the picture Sharpen was given, as the net's own thin arm further out does; a cap per pixel
                # left the arm dim where the two meet.)
                room = np.clip(L[ya:yb, xa:xb] - Lo[ya:yb, xa:xb], 0.0, None)
                ri = np.clip(np.rint(r - r_in), 0, n2 - 1).astype(np.int64)
                a_sum = np.bincount(ri[ins], weights=add[ins].astype(np.float64), minlength=n2)
                r_sum = np.bincount(ri[ins], weights=room[ins].astype(np.float64), minlength=n2)
                share = np.clip(r_sum / np.maximum(a_sum, 1e-12), 0.0, 1.0).astype(np.float32)
                share = cv2.blur(share[None], (5, 1), borderType=cv2.BORDER_REPLICATE)[0]
                add = np.where(r < r0f, add * share[ri], add).astype(np.float32)
                if cap_px:                                       # (12-23) _given_join: no pixel over the given picture
                    add = np.minimum(add, room)
                if out.ndim == 2:
                    out[ya:yb, xa:xb] = np.minimum(out[ya:yb, xa:xb] + add, np.maximum(top, out[ya:yb, xa:xb]))
                else:                                            # colour: the added light takes the ARM's own colour
                    box = out[ya:yb, xa:xb]
                    col = _arm_colour(inp[ya:yb, xa:xb], ins & (np.abs(t) <= 1.5),
                                      (r >= r_in) & (r <= r_in + n2 - 1) & (np.abs(t) >= 7.5) & (np.abs(t) <= 10.5))
                    if col is None:                              # equal channels (a mono picture), or not readable:
                        g_ = 1.0 + add / np.maximum(Lo[ya:yb, xa:xb], 1e-6)       # the pixel's own colour, as before
                        out[ya:yb, xa:xb] = np.minimum(box * g_[..., None], np.maximum(top, box))
                    else:
                        out[ya:yb, xa:xb] = np.minimum(box + add[..., None] * col, np.maximum(top, box))
                Lo[ya:yb, xa:xb] = _lum(out[ya:yb, xa:xb])            # the arms' boxes meet at the star
    lay(False)
    ys, xs = np.nonzero(M)
    if ys.size:
        mv = M[ys, xs] if out.ndim == 2 else M[ys, xs][:, None]
        out[ys, xs] = out[ys, xs] * (1.0 - mv) + (inp[ys, xs] - Dm.at(ys, xs)) * mv
    lay(True)
    return out, M, notes


X_MED = 0.005                             # a stretched picture is taken back to a sky at this level for the rule


def _mtf(m, x):
    """The midtones curve: 0 -> 0, m -> 0.5, 1 -> 1. Its inverse is _mtf(1 - m, .)."""
    return ((m - 1.0) * x) / ((2.0 * m - 1.0) * x - m)


def guard_any(inp, out, linear=True, notes=None, pre=None, **kw):
    """guard for any picture. The rule reads light in proportion (a spike's brightness against the noise, the
    share of an arm's light the net kept), which only holds on linear data: on a stretched picture it found no
    arms, or left the net's wavering arms and the gap at the star as they were (Frank's stretched Soul frame,
    12-16). A stretched picture (linear=False) is taken back through a midtones curve that puts its sky at X_MED,
    the rule runs on that, and ONLY the pixels the rule changed go back through the same curve: every other
    pixel is the net's own, bit for bit. Whatever curve the picture really had, the two steps undo each other."""
    inp = np.asarray(inp, np.float32); out = np.asarray(out, np.float32)
    if pre is not None and (pre.get("linear") != bool(linear) or pre.get("mark") != _pre_mark(inp)):
        pre = None                                    # (measure_ahead's reading of another picture: not used)
    if linear:
        return guard(inp, out, notes=notes, pre=pre, **kw)
    y0 = pre["y0"] if (pre is not None and pre.get("y0") is not None) else float(np.median(_lum(inp[::4, ::4])))
    if not (2.0 * X_MED < y0 < 0.9):                  # already dark as a linear frame, or no sky to speak of
        return guard(inp, out, notes=notes, pre=(pre if (pre is not None and pre["on"] == "inp") else None), **kw)
    if pre is not None and pre["on"] != "back":
        pre = None
    m = X_MED * (y0 - 1.0) / (2.0 * X_MED * y0 - X_MED - y0)     # the curve that lifts a sky of X_MED to y0
    back = lambda a: _rows(lambda sl: _mtf(1.0 - m, np.clip(a[sl], 0.0, 1.0)), a.shape)
    nl = back(out)
    r, M, notes = guard(pre["back"] if pre is not None else back(inp), nl, notes=notes, pre=pre, **kw)
    ch = r != nl
    res = out.copy()
    res[ch] = _mtf(m, r[ch])
    notes.append("read on an un-stretched copy (the picture is not linear)")
    return res, M, notes


# ----------------------------------------------------------------------------- AI5 Dark Star: spike leftovers
# Constants of this rule carry a DS_ prefix (the finder above has its own HALF and so on).
DS_FIND_HALF = 14          # the finder's strip: as spike_guard.guard (its tests were screened at this)
DS_HALF = 31               # the strip across the arm in the starless image (v6: wide enough to read the texture beside it)
DS_FLANK = (12, 17)        # where the level beside the arm is read, on each side
DS_T_FLAT, DS_T_OUT = 8.0, 11.0
DS_RUN = 41                # px along the arm: what a ridge must outlast
DS_EXTRA = 60              # px past where the arm ends in the image with stars
DS_R_START = 12            # from this far out (or 1.5 x the star's core)
DS_CEN = 3                 # v6: the leftover sits ON the arm: its strength is read within +-3 px of it,
DS_SHOULDER = (6, 9)       # it is narrow: 6 - 9 px out it has fallen to under half (a halo or a nebula ridge has not),
DS_REF_T = (21, 28)        # it beats the same 7-row reading beside the arm, both sides (the nebula's own texture),
DS_CEN_NOISE = 4.0         # by this many sigma of those readings,
DS_MIN_RUN, DS_GAP = 80, 20   # and it runs this far along the arm (gaps up to DS_GAP px closed)
DS_WEAK_NOISE, DS_WEAK_PEAK = 1.5, 0.25   # v7: once such a line is found on an arm, its fainter ends go with it


def _long_runs(g, min_run, gap):
    """Boolean 1-D: gaps up to `gap` closed, then only runs of at least `min_run` kept."""
    g = np.asarray(g, bool).copy(); n = g.size
    idx = np.nonzero(g)[0]
    if idx.size == 0:
        return g
    for i0, i1 in zip(idx[:-1], idx[1:]):
        if 1 < i1 - i0 <= gap + 1:
            g[i0:i1] = True
    out = np.zeros(n, bool)
    e = np.diff(np.concatenate([[0], g.astype(np.int8), [0]]))
    for b0, b1 in zip(np.nonzero(e == 1)[0], np.nonzero(e == -1)[0]):
        if b1 - b0 >= min_run:
            out[b0:b1] = True
    return out


def _ds_read(St, tt, fl):
    """One strip across an arm of the starless image -> (d, model, gate).
    d: the strip minus the level beside the arm, a straight line across it from the left flank to the right one (v3:
       one level for both sides read a nebula gradient across the arm as light on its brighter side).
    model: d's running median along the arm, never negative: only light that runs along the arm.
    gate: where along the arm that light is a leftover of the spike.
       v6 (12-14): v4 took the largest value within +-8 px and tested it against the flank rows. On the Soul (nebula
       everywhere) that took as much light from a starless image SHIFTED against the stars, where no arm has a
       leftover, as from the real one. A leftover is ON the arm, narrow, and long; the nebula's texture along an arm
       is none of the three as a rule.
       v7: the line's fainter ends (through the dialog, v6 took the bright 90 px of a 160 px line and left the rest).
       A weaker reading counts only where it joins a line that passed the full test."""
    bl, br = np.median(St[fl & (tt < 0)], axis=0), np.median(St[fl & (tt > 0)], axis=0)
    tc = 0.5 * (DS_FLANK[0] + DS_FLANK[1])
    d = St - (bl[None] + (br - bl)[None] * ((tt[:, None] + tc) / (2.0 * tc)))
    raw = median_filter(d, size=(1, DS_RUN), mode="nearest")
    model = np.clip(raw, 0.0, None)
    cen = raw[np.abs(tt) <= DS_CEN].mean(axis=0)
    sh = raw[(np.abs(tt) >= DS_SHOULDER[0]) & (np.abs(tt) <= DS_SHOULDER[1])].mean(axis=0)
    refs = np.stack([raw[np.abs(tt - t0) <= DS_CEN].mean(axis=0) for t0 in (-DS_REF_T[1], -DS_REF_T[0], DS_REF_T[0], DS_REF_T[1])])
    ns = 1.4826 * float(np.median(np.abs(refs - np.median(refs)))) + 1e-12
    gate = (cen > DS_CEN_NOISE * ns) & (cen - sh > 0.5 * cen) & (cen > refs.max(axis=0))
    gate = _long_runs(gate, DS_MIN_RUN, DS_GAP)
    if gate.any():
        weak = _long_runs((cen > DS_WEAK_NOISE * ns) & (cen - sh > DS_WEAK_PEAK * cen), 1, DS_GAP)
        e = np.diff(np.concatenate([[0], weak.astype(np.int8), [0]]))
        for b0, b1 in zip(np.nonzero(e == 1)[0], np.nonzero(e == -1)[0]):
            if gate[b0:b1].any():
                gate[b0:b1] = True
    return d, model, gate


def clean_darkstar(with_stars, starless, notes=None):
    notes = [] if notes is None else notes
    a = np.asarray(with_stars, np.float32); s = np.asarray(starless, np.float32)
    shape = s.shape
    a2 = a.reshape(a.shape[0], a.shape[1], -1); s2 = s.reshape(s.shape[0], s.shape[1], -1).copy()
    L = _lum(a2 if a2.shape[2] > 1 else a2[..., 0])
    H, W = L.shape
    M = np.zeros((H, W), np.float32)
    sig = _sigma(L)
    stars, med = find_stars(L, sig)
    if not stars:
        notes.append("no bright star"); return s, M, notes
    arms = find_arms(L, stars, med, sig, notes)
    if not arms:
        notes.append("no spike arms on the brightest stars"); return s, M, notes
    opposite = [min(range(len(arms)), key=lambda j: abs(((arms[j] - x - 180.0 + 180.0) % 360.0) - 180.0)) for x in arms]
    tt = np.arange(-DS_HALF, DS_HALF + 1, dtype=np.float32)
    fl = (np.abs(tt) >= DS_FLANK[0]) & (np.abs(tt) <= DS_FLANK[1])
    wt = np.clip((DS_T_OUT - np.abs(tt)) / (DS_T_OUT - DS_T_FLAT), 0.0, 1.0)
    wt = (wt * wt * (3 - 2 * wt)).astype(np.float32)
    n_arm, took = 0, 0.0
    for (y0_, x0_, snr, core) in stars:
        r0g = int(max(18, 2.5 * core))                   # where the finder measures (as spike_guard.guard)
        yc, xc = centre(L, y0_, x0_, core, med)
        got = []
        for ang in arms:
            c, sn = np.cos(np.radians(ang)), np.sin(np.radians(ang))
            lim = []
            if c > 1e-6: lim.append((W - 2 - xc) / c)
            if c < -1e-6: lim.append((1 - xc) / c)
            if sn > 1e-6: lim.append((H - 2 - yc) / sn)
            if sn < -1e-6: lim.append((1 - yc) / sn)
            r1 = int(min(R_MAX, min(lim) if lim else R_MAX))
            if r1 - r0g < 30:
                got.append(None); continue
            S, flank, y, x, a_ = fit_arm(L, yc, xc, ang, r0g, r1, sig, DS_FIND_HALF)
            ex = S[DS_FIND_HALF - 1:DS_FIND_HALF + 2].mean(axis=0) - flank
            side = np.stack([_excess(L, y, x, a_ + d, r0g, r1, DS_FIND_HALF) for d in SIDE_DEG])
            ex = (ex - np.median(side, axis=0)).astype(np.float32)
            smd = np.median(side[:, :40], axis=1)
            got.append((y, x, a_, ex, float(np.median(ex[:40])) / sig, float(smd.max() - smd.min()) / sig, r1))
        for k, g in enumerate(got):
            if g is None:
                continue
            y, x, a_, ex, near, rough, r1 = g
            if near < max(NEAR_MIN, NEAR_ROUGH * rough):
                continue
            o = got[opposite[k]]
            if o is not None and o[4] < 0.5 * NEAR_MIN:
                continue
            far = cv2.blur(ex[None], (41, 1), borderType=cv2.BORDER_REPLICATE)[0] / sig
            dead = np.nonzero(~(far > 0.7))[0]
            end = int(dead[0]) if dead.size else len(far)
            if end < 25:
                continue
            ra = int(max(DS_R_START, 1.5 * core)); rb = int(min(r1, r0g + end + DS_EXTRA))
            if rb - ra < DS_RUN:
                continue
            c, sn = np.cos(np.radians(a_)), np.sin(np.radians(a_))
            xs = sorted((x + ra * c, x + rb * c)); ys = sorted((y + ra * sn, y + rb * sn))
            xa, xb = int(max(0, xs[0] - DS_HALF)), int(min(W, xs[1] + DS_HALF + 1)); ya, yb = int(max(0, ys[0] - DS_HALF)), int(min(H, ys[1] + DS_HALF + 1))
            if xb <= xa or yb <= ya:
                continue
            dx = (np.arange(xa, xb, dtype=np.float32) - x)[None, :]; dy = (np.arange(ya, yb, dtype=np.float32) - y)[:, None]
            r = dx * c + dy * sn; t = -dx * sn + dy * c
            inside = (r >= ra) & (r <= rb) & (np.abs(t) <= DS_HALF)
            mapx = (r - ra).astype(np.float32); mapy = (t + DS_HALF).astype(np.float32)
            fade = np.ones(rb - ra + 1, np.float32)       # in over the first 8 px, out over the last 20
            fade[:8] = np.linspace(0.0, 1.0, 8); fade[-20:] = np.minimum(fade[-20:], np.linspace(1.0, 0.0, 20))
            used = False
            nch = s2.shape[2]
            strips = [_strip(np.ascontiguousarray(s2[..., ch]), y, x, a_, ra, rb, DS_HALF) for ch in range(nch)]   # (2 DS_HALF + 1, n)
            gate_all = None
            if nch > 1:
                # v8: colour. One decision for the three channels, read from their mean: on NGC 660 RGB the line is
                # there after Dark Star but too faint in any one channel to pass the test on its own.
                gate_all = _ds_read(np.mean(strips, axis=0), tt, fl)[2]
                if not gate_all.any():
                    continue
            for ch in range(nch):
                d, model, gate = _ds_read(strips[ch], tt, fl)
                if gate_all is not None:
                    gate = gate_all
                # v2: the leftover line is not perfectly straight, and taking the model out pixel for pixel left a
                # dotted trace (too much where the line had stepped aside, too little where it had gone). So: how
                # strong the line is at each distance (amp), and then every pixel within the band gives up what it
                # has above the level beside the arm, up to that much. Never below that level, never more than the
                # line.
                amp = model[np.abs(tt) <= DS_T_FLAT].max(axis=0)
                amp = np.where(gate, amp, 0.0).astype(np.float32)
                amp = cv2.blur(amp[None], (9, 1), borderType=cv2.BORDER_REPLICATE)[0]
                # ... but only where the line stands clear of the PIXEL grain (a denoised image). In a grainy image
                # that would skim the grain's bright half off along the arm; there the smooth model itself is taken
                # (v4), which leaves the grain as it is.
                npx = 1.4826 * float(np.median(np.abs(d[fl] - np.median(d[fl])))) + 1e-12
                follow = (amp > 2.0 * npx)[None]
                ridge = np.where(follow, np.clip(np.minimum(amp[None], d), 0.0, None), np.where(amp[None] > 0, model, 0.0))
                ridge = ridge * wt[:, None] * fade[None]
                if float(ridge.max()) <= 0:
                    continue
                back = cv2.remap(ridge.astype(np.float32), mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                back = np.where(inside, back, 0.0).astype(np.float32)
                s2[ya:yb, xa:xb, ch] -= back
                took += float(back.sum()); used = True
                M[ya:yb, xa:xb] = np.maximum(M[ya:yb, xa:xb], (back > 0.25 * sig).astype(np.float32))
            n_arm += int(used)
    notes.append(f"{n_arm} arm(s) cleaned on {len(stars)} bright star(s); {100.0 * float(M.mean()):.3f} % of the frame touched")
    # (v5) light is only ever taken, and never to below zero unless the pixel was there already; no clip of the frame
    s0 = s.reshape(s2.shape)
    return np.maximum(s2, np.minimum(s0, 0.0)).reshape(shape).astype(np.float32), M, notes
