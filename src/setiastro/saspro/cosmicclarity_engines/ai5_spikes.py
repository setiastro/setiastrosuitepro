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
      the noise, so the spike "wobbles". Where an arm is fainter than SNR_LO sigma per pixel it gets back what the
      Sharpen pass was given; above SNR_HI it keeps the net's result; a ramp between.
  clean_darkstar(with_stars, starless) -> (result, mask, notes)
      AI5 Dark Star. A soft far spike that was denoised first is left as a faint straight line. Only a narrow line ON
      a known arm that beats the texture beside the arm and runs 80 px or more is taken out.

numpy, OpenCV and scipy.ndimage only; no torch, no Qt.
"""

from __future__ import annotations

import numpy as np
import cv2
from scipy.ndimage import median_filter

# ----------------------------------------------------------------------------- AI5 Sharpen: the far-spike rule
SNR_LO, SNR_HI = 5.0, 12.0
HALF_FLAT, HALF_OUT = 5.0, 10.0          # the mask across the arm: 1 inside +-5 px, to 0 at +-10 px
MAX_STARS = 30                            # per megapixel ...
MAX_STARS_FRAME = 600                     # ... and in all
SIDE_DEG = (-20.0, -12.0, 12.0, 20.0)     # the comparison lines beside an arm
NEAR_MIN = 2.0                            # an arm counts when its first 40 px stand this many sigma per pixel over them
PEAK_MADS = 6.0                           # ... and this many times the angle-to-angle spread of that measure
NEAR_ROUGH = 2.5                          # ... and this many times the spread among the four side lines
PAIR_RATIO = 3.0                          # the two arms of one vane: within this factor of each other
VANE_TOL = 5.0                            # vanes at 90 deg (two) or 60 deg (three) to each other, within this
PAIR_TOL = 8                              # ... and 180 deg apart within this many half-degrees (a star centre 2 px off
                                          # turns a true pair by 3 deg at 50 px)
R_MAX = 600


def _lum(a):
    a = np.asarray(a, np.float32)
    return a if a.ndim == 2 else np.ascontiguousarray(a.mean(axis=2))


def _sigma(L):
    d = (L[:, 1:] - L[:, :-1])[::2, ::2]
    return float(1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2.0)) or 1e-9


def _strip(a, cy, cx, ang, r0, r1, half):
    rr = np.arange(r0, r1 + 1, dtype=np.float32)
    tt = np.arange(-half, half + 1, dtype=np.float32)
    c, s = np.cos(np.radians(ang)), np.sin(np.radians(ang))
    mx = cx + rr[None, :] * c - tt[:, None] * s
    my = cy + rr[None, :] * s + tt[:, None] * c
    return cv2.remap(a, mx.astype(np.float32), my.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _excess(L, cy, cx, ang, r0, r1, half):
    S = _strip(L, cy, cx, ang, r0, r1, half)
    flank = np.median(np.concatenate([S[:5], S[-5:]], axis=0), axis=0)
    return S[half - 1:half + 2].mean(axis=0) - flank


def find_stars(L, sig, max_stars=None):
    """Bright stars that could carry long spikes: local maxima of the lightly smoothed frame, far above the noise
    (300 sigma; on a stretched picture, where a clipped star is only ~50 sigma, half way to the brightest pixel),
    the most light first. -> [(y, x, peak above the frame's median in sigma, core radius px)], median"""
    if max_stars is None:
        max_stars = int(np.clip(MAX_STARS * L.size / 1.0e6, MAX_STARS, MAX_STARS_FRAME))
    g = cv2.GaussianBlur(L, (0, 0), 2.0)
    med = float(np.median(L[::4, ::4]))
    top = float(np.percentile(g[::2, ::2], 99.999)) - med
    pk = cv2.dilate(g, np.ones((41, 41), np.uint8))
    ys, xs = np.nonzero((g == pk) & (g - med > min(300.0 * sig, 0.5 * top)))
    if ys.size == 0:
        return [], med
    # rank by the light inside 31 px, not by the peak: clipped stars all have the same peak
    flux = cv2.boxFilter(L, -1, (31, 31), normalize=False, borderType=cv2.BORDER_REPLICATE)[ys, xs]
    order = np.argsort(-flux)[:max_stars * 3]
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


def arm_profile(L, cy, cx, core, sig):
    """-> (angles deg at 0.5 steps, line excess in sigma per pixel, ring start px)."""
    ra = int(max(18, 2.5 * core)); rb = ra + 60
    lim = int(min(cx, cy, L.shape[1] - 1 - cx, L.shape[0] - 1 - cy)) - 14
    rb = min(rb, lim)
    ang = np.arange(720) * 0.5
    if rb - ra < 25:
        return ang, np.zeros(720, np.float32), ra
    z = np.array([line_excess(L, cy, cx, float(t), ra, rb, sig) for t in ang], np.float32)
    return ang, z, ra


def find_arms(L, stars, med, sig, notes=None):
    """The frame's spike angles, from one of its brightest stars. A spider throws a CROSS: every vane a pair of
    opposite arms, and at least two vanes. So an arm counts only as one of a pair of peaks 180 deg apart (each
    >= 3 sigma per pixel over its flanks and over the star's round skirt, within a factor PAIR_RATIO of each other),
    and a star gives the angles only when it has two such pairs at right angles or three at 60 deg (the two usual
    spiders); other lines through the star are left out. Nebula edges and filaments beside a star give single
    lines, not a cross. -> sorted angles deg ([] = no spikes: the rule then changes nothing)."""
    for (y, x, snr, core) in stars[:6]:
        cy, cx = centre(L, y, x, core, med)
        ang, z, ra = arm_profile(L, cy, cx, core, sig)
        # a round skirt is brighter on any radial line than 8 - 12 px to its side: that part is the same at every
        # angle, an arm is not
        z = z - float(np.median(z))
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
    return []


def fit_arm(L, cy, cx, ang, r0, r1, sig, half=14):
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
    if good.size >= 12:
        rr = (r0 + good).astype(np.float32); pos = (i[good] - 6).astype(np.float32)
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
SKIRT_DEG = (-32.0, -22.0, 22.0, 32.0)    # the lines the skirt is read on: clear of the arm's own width from r0 on


def _skirt_diff(E, y, x, a, r0, r1):
    """(input - net) at each radius r0..r1 from the star, on the four side lines beside the arm (median of four, 3 px
    wide, smoothed along the radius): what the net did to the star's round skirt where there is no spike."""
    planes = [E] if E.ndim == 2 else [E[..., c] for c in range(E.shape[2])]
    res = []
    for P in planes:
        P = np.ascontiguousarray(P, np.float32)
        lines = np.stack([_strip(P, y, x, a + d, r0, r1, 1).mean(axis=0) for d in SKIRT_DEG])
        d = np.median(lines, axis=0).astype(np.float32)
        res.append(cv2.blur(d[None], (15, 1), borderType=cv2.BORDER_REPLICATE)[0])
    return res


def guard(inp, out, snr_lo=SNR_LO, snr_hi=SNR_HI, notes=None, skirt=True, fade_in=FADE_IN):
    inp = np.asarray(inp, np.float32); out = np.asarray(out, np.float32)
    L = _lum(inp)
    H, W = L.shape
    M = np.zeros((H, W), np.float32)
    E = inp - out
    Dm = np.zeros(out.shape, np.float32)
    sig = _sigma(L)
    stars, med = find_stars(L, sig)
    if notes is None:
        notes = []
    if not stars:
        notes.append("no bright star"); return out, M, notes
    arms = find_arms(L, stars, med, sig, notes)
    if not arms:
        notes.append("no spike arms on the brightest stars"); return out, M, notes
    half = 14
    n_arm = 0
    opposite = [min(range(len(arms)), key=lambda j: abs(((arms[j] - a - 180.0 + 180.0) % 360.0) - 180.0)) for a in arms]
    for (y0_, x0_, snr, core) in stars:
        r0 = int(max(18, 2.5 * core))
        yc, xc = centre(L, y0_, x0_, core, med)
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
            S, flank, y, x, a = fit_arm(L, y, x, a, r0, r1, sig, half)
            ex = S[half - 1:half + 2].mean(axis=0) - flank
            # the same measure on four lines beside the arm: what the star's round skirt and the nebula give with no
            # spike there (median of four, so a star or another arm on one of them does not count)
            side = np.stack([_excess(L, y, x, a + d, r0, r1, half) for d in SIDE_DEG])
            ex = (ex - np.median(side, axis=0)).astype(np.float32)
            # how much the four side lines differ among themselves over the same 40 px: in nebula that is the scale an
            # arm has to beat, not the pixel noise
            sm = np.median(side[:, :40], axis=1)
            got.append((S, flank, y, x, a, ex, float(np.median(ex[:40])) / sig, float(sm.max() - sm.min()) / sig))
        for k, g in enumerate(got):
            if g is None:
                continue
            S, flank, y, x, a, ex, near, rough = g
            # this star shows the arm: a real line over its first 40 px, and the vane's other arm too (when the frame
            # holds it)
            if near < max(NEAR_MIN, NEAR_ROUGH * rough):
                continue
            o = got[opposite[k]]
            if o is not None and o[6] < 0.5 * NEAR_MIN:
                continue
            c, s = np.cos(np.radians(a)), np.sin(np.radians(a))
            amp = cv2.blur(ex[None], (21, 1), borderType=cv2.BORDER_REPLICATE)[0] / sig
            # the arm ends where its light, averaged over 41 px along it, stays under 0.7 sigma per pixel
            far = cv2.blur(ex[None], (41, 1), borderType=cv2.BORDER_REPLICATE)[0] / sig
            alive = far > 0.7
            if not alive[:20].any():
                continue
            dead = np.nonzero(~alive)[0]
            end = int(dead[0]) if dead.size else len(alive)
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
            if q.max() <= 0:
                continue
            # stars sitting on the arm keep the net's result: compact light above the arm's own smooth run
            sm = cv2.blur(S, (31, 1), borderType=cv2.BORDER_REPLICATE)
            blob = ((S - sm) > np.maximum(8.0 * sig, 1.0 * np.abs(sm - flank[None]))).astype(np.uint8)
            blob = cv2.dilate(blob, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
            keep = 1.0 - cv2.GaussianBlur(blob.astype(np.float32), (0, 0), 2.0)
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
            if skirt:                                    # the net's own skirt under the arm (see _skirt_diff)
                n = S.shape[1]
                rho = np.sqrt(dx * dx + dy * dy) - r0
                top = m > M[ya:yb, xa:xb]
                for ci, d in enumerate(_skirt_diff(E, y, x, a, r0, r0 + n - 1)):
                    dmap = np.interp(rho.ravel(), np.arange(n, dtype=np.float32), d).reshape(rho.shape).astype(np.float32)
                    box = Dm[ya:yb, xa:xb] if Dm.ndim == 2 else Dm[ya:yb, xa:xb, ci]
                    box[top] = dmap[top]
            M[ya:yb, xa:xb] = np.maximum(M[ya:yb, xa:xb], m)
            n_arm += 1
    notes.append(f"{n_arm} arm(s) kept on {len(stars)} bright star(s); {100.0 * float((M > 0.5).mean()):.2f} % of the frame given back")
    Mc = M if out.ndim == 2 else M[..., None]
    return (out * (1.0 - Mc) + (inp - Dm) * Mc).astype(np.float32), M, notes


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
