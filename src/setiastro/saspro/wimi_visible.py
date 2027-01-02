# ============================================================================
#  SetiAstro Suite Pro
#  Copyright (c) 2026 Franklin Marek
#  Licensed under the GNU General Public License v3.0
#  wimi_visible.py: can a catalogued object be seen in the image?
# ============================================================================
"""What's In My Image, "Show Visible Objects Only".

An object is visible when its place stands out from the places around it. The image's own 32-bit data is used, never the
picture on screen, and stretched hard inside (asinh, in units of the image's noise), so a linear image needs no
AutoStretch first and a stretched one is judged by nearly the same measure.

What is compared depends on the object:
  spot      stars, quasars, sources without a size: a peak the size of the image's stars, against the ring around it. On
            the slope of a brighter star there is no peak, so the glow of a neighbour does not count.
  area      galaxies, nebulae, clusters: the object's ellipse from the catalog (size, axis ratio, angle) against 24
            ellipses of the same size and shape around it, at full size and at 1/2, 1/4, ... of it. The small ones see
            the core of a galaxy that fills the image, where nothing is left to compare the full size with. The median
            of an ellipse is used, so that a star in front does not count; for a star cluster the mean, so that they do.
            A nebula often lies in more nebula: it is compared with the darker half of its surroundings and of the image.
  dark      dark nebulae and molecular clouds: as area, and darker than the surroundings counts too.

The scatter among the places around it is the measure: in a smooth sky a faint object is enough, in a rich star field it
takes more. An object larger than the image that shows no core cannot be judged (None): the caller keeps it.

Measured on 13 real images (2027-01-02, local catalogs): 79 to 99 % of the catalogued objects count as visible, and 1 to
6 % of the same objects put at random places, which is about how often a random place has something on it.

No Qt in here."""
from __future__ import annotations

import math
import os
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

SOFT = 3.0                  # the asinh stretch is linear up to about this many sigma, logarithmic above
AREA_Z = 4.0                # an area stands out at this many times the scatter of the places around it
AREA_MIN = 0.06             # and by at least this much on the stretched scale (about 0.2 sigma of a pixel at the sky level)
PLAIN = 0.3                 # this much (a pixel's noise; a third more light in a bright region) is plain to see: then it is
                            # enough to be brighter (darker) than nearly all places around it, however much they scatter
NEBULA_Z = 6.0              # a nebula, against the darker half of its surroundings and of the whole image
NEBULA_MIN = 0.15
SPOT_Z = 4.0
SPOT_MIN = 0.12
WIDE = (2, 4, 8)            # a large, saturated star is wider than the ring around a normal one: looked at again at these
WIDE_MIN = 1.0              # sizes, where it has to be this bright
MIN_PLACES = 8              # fewer places around it than this in the image: not comparable at this size
SMALLEST_AREA = 1.3         # an area's half width in star widths (FWHM); below it only the spot test is sharp enough
NO_SIZE = (1.5, 3.0)        # half widths (FWHM) tried for a nebula or cluster without a listed size

SPOT, GALAXY, NEBULA, CLUSTER, DARK, ANY = range(6)
_DARK_TYPES = {"DNe", "MoC", "glb", "Cld", "cor", "CGb"}                # SIMBAD's codes for what shows by blocking light
_KINDS = {"star": SPOT, "transient": SPOT, "galaxy": GALAXY, "nebula": NEBULA, "cluster": CLUSTER}


def kind_of(otype):
    """What to look for, from a SIMBAD object type."""
    from setiastro.saspro.wimi_sources import match_class
    return DARK if otype in _DARK_TYPES else _KINDS.get(match_class(otype or ""), ANY)


def _disc(n):
    """n points spread evenly over the unit disc (sunflower)."""
    k = np.arange(n) + 0.5
    r, t = np.sqrt(k / n), k * (math.pi * (3.0 - math.sqrt(5.0)))
    return np.stack([r * np.cos(t), r * np.sin(t)], 1).astype(np.float32)


_POINTS = _disc(128)
_RING = np.concatenate([np.stack([d * np.cos(t), d * np.sin(t)], 1) for d, t in
                        ((2.4, np.arange(12) * math.pi / 6), (3.8, (np.arange(12) + 0.5) * math.pi / 6),
                         (6.0, np.arange(12) * math.pi / 6))]).astype(np.float32)
_NEAR = 24                  # the first two rings; the third is for nebulae only
_GRID = (8, 6)              # and so are places spread over the whole image
# a dark nebula is ragged, its listed circle half bright: these parts of it are looked at too (offset, in its half axes)
_PARTS = [(0.55 * math.cos(q), 0.55 * math.sin(q)) for q in np.arange(6) * math.pi / 3]
_PART = 0.4                 # their size


def _median(a):
    """Median along the last axis without the nans (nan when there is nothing), and how many values there were."""
    s = np.sort(a, axis=-1)                                             # nans go last
    n = np.isfinite(a).sum(-1)
    lo, hi = np.maximum(n - 1, 0) // 2, np.minimum(n // 2, a.shape[-1] - 1)
    take = lambda i: np.take_along_axis(s, i[..., None], -1)[..., 0]
    return np.where(n > 0, 0.5 * (take(lo) + take(hi)), np.nan).astype(np.float32), n


class Visibility:
    """One image, made ready once; check() then takes thousands of objects in well under a second."""

    def __init__(self, image):
        a = np.asarray(image)
        if a.ndim == 3 and a.shape[2] == 1:
            a = a[..., 0]
        elif a.ndim == 3 and a.shape[2] > 3:
            a = a[..., :3]
        self.src = a
        self.h, self.w = a.shape[:2]
        self._levels_of_noise()
        self._pyramid()
        self.fwhm = self._star_width()

    # ── the stretched image ──────────────────────────────────────────────
    def _levels_of_noise(self):
        """Sky and noise of each channel, from rows spread over the image."""
        rows = np.unique(np.linspace(0, self.h - 1, min(self.h, 600)).astype(int))
        s = np.asarray(self.src[rows], np.float32).reshape(len(rows), self.w, -1)
        filled = (s != 0).any(-1)
        self.zero_is_sky = filled.mean() < 0.5          # a black, clipped sky; otherwise exact zero means "no data"
        sky, noise = [], []
        for c in range(s.shape[2]):
            v = s[..., c]
            ok = np.ones_like(filled) if self.zero_is_sky else filled
            x = v[ok]
            x = x[np.isfinite(x)][::max(1, x.size // 500_000)]
            if x.size < 100:
                sky.append(0.0), noise.append(1.0)
                continue
            d = (v[:, 3:] - v[:, :-3])[ok[:, 3:] & ok[:, :-3]]      # 3 px apart: also right for a resampled image
            d = d[np.isfinite(d)][::max(1, d.size // 500_000)]
            n = float(np.median(np.abs(d))) * 1.4826 / math.sqrt(2.0) if d.size else 0.0
            steps = np.diff(np.unique(x[:200_000]))
            step = float(np.median(steps)) if 0 < steps.size < 5000 else 0.0    # 8-bit and other coarse data
            low, mid, high = (float(q) for q in np.percentile(x, (25, 50, 99)))
            # a stretched image that was denoised has next to no noise; what differs by less than about one step of an
            # 8-bit picture cannot be seen in it all the same
            plain = (np.iinfo(self.src.dtype).max if self.src.dtype.kind in "ui" else 1.0) / 255.0
            sky.append(low)
            noise.append(max(n, 0.5 * step, plain if high - mid > 20 * plain else 0.0, 1e-7))
        self.sky = np.asarray(sky, np.float32)
        self.noise = np.asarray(noise, np.float32) * math.sqrt(len(noise))

    def _stretch(self, v):
        """Raw pixels (..., or ..., channels) -> stretched brightness; no data: nan."""
        v = np.asarray(v, np.float32)
        if self.src.ndim == 3:
            u = ((v - self.sky) / self.noise).sum(-1)               # every channel in units of its own noise
            gone = None if self.zero_is_sky else (v == 0).all(-1)
        else:
            u = (v - self.sky[0]) / self.noise[0]
            gone = None if self.zero_is_sky else v == 0
        u = np.arcsinh(u / SOFT)
        if gone is not None and gone.any():
            u[gone] = np.nan
        return u

    def _pyramid(self):
        """self.lev[k]: the stretched image, 2**k times smaller (k >= 1); nan where there is no data."""
        h2, w2 = self.h // 2, self.w // 2
        first = np.empty((h2, w2), np.float32)
        step = max(2, (1 << 22) // max(1, self.w) // 2 * 2)

        def strip(y):
            y1 = min(y + step, 2 * h2)
            u = self._stretch(self.src[y:y1, :2 * w2])
            first[y // 2:y1 // 2] = 0.25 * (u[::2, ::2] + u[1::2, ::2] + u[::2, 1::2] + u[1::2, 1::2])

        with ThreadPoolExecutor(min(8, os.cpu_count() or 4)) as pool:
            list(pool.map(strip, range(0, 2 * h2, step)))
        self.lev = [None, first]
        while min(self.lev[-1].shape) >= 24:
            a = self.lev[-1]
            a = a[:a.shape[0] // 2 * 2, :a.shape[1] // 2 * 2]
            self.lev.append(0.25 * (a[::2, ::2] + a[1::2, ::2] + a[::2, 1::2] + a[1::2, 1::2]))

    def _at(self, x, y, k):
        """Stretched brightness at image pixels x, y (arrays) on level k; outside the image: nan."""
        f = 1 << k
        ix, iy = np.floor((x + 0.5) / f).astype(np.int64), np.floor((y + 0.5) / f).astype(np.int64)
        h, w = (self.h, self.w) if k == 0 else self.lev[k].shape
        out = (ix < 0) | (iy < 0) | (ix >= w) | (iy >= h)
        ix[out] = iy[out] = 0
        v = self._stretch(self.src[iy, ix]) if k == 0 else self.lev[k][iy, ix]
        v[out] = np.nan
        return v

    def _star_width(self):
        """FWHM (px) of the image's stars; 4 when there are none. The faint and the bright ones are measured apart and the
        narrower answer is used: a stretch makes bright stars fat, and the faintest may be grain left by a denoiser."""
        size = min(1000, self.h, self.w) // 8 * 8

        def stars(at):
            y0, x0 = int(at[0] * (self.h - size)), int(at[1] * (self.w - size))
            p = np.asarray(self.src[y0:y0 + size, x0:x0 + size], np.float32)
            p = np.nan_to_num(p.mean(-1) if p.ndim == 3 else p)
            s = cv2.GaussianBlur(p, (0, 0), 1.0)
            noise = float(np.median(np.abs(p[:, 3:] - p[:, :-3]))) * 1.05 + 1e-9
            low = cv2.medianBlur(cv2.resize(s, None, fx=0.125, fy=0.125, interpolation=cv2.INTER_AREA), 5)
            flat = (s - low.repeat(8, 0).repeat(8, 1)) / noise
            top = (s == cv2.dilate(s, np.ones((9, 9), np.uint8))) & (flat > 15) & (p < 0.9 * float(p.max()))
            ys, xs = np.nonzero(top)
            ok = (ys > 16) & (xs > 16) & (ys < size - 17) & (xs < size - 17)
            ys, xs = ys[ok], xs[ok]
            out = ([], [])
            order = np.argsort(flat[ys, xs])
            for which, i in [(0, i) for i in order[:120]] + [(1, i) for i in order[::-1][:60]]:
                y, x = ys[i], xs[i]
                c = s[y - 16:y + 17, x - 16:x + 17]
                edge = float(np.median(np.concatenate([c[0], c[-1], c[:, 0], c[:, -1]])))
                _, lab = cv2.connectedComponents((c > 0.5 * (edge + float(c[16, 16]))).astype(np.uint8), connectivity=4)
                area = int((lab == lab[16, 16]).sum())
                if 6 < area < 400:                                      # 5 or 6 px: a hot pixel after the blur
                    out[which].append(2.0 * math.sqrt(area / math.pi))
            return out

        with ThreadPoolExecutor(min(5, os.cpu_count() or 4)) as pool:
            found = list(pool.map(stars, ((0.5, 0.5), (0.22, 0.22), (0.78, 0.78), (0.22, 0.78), (0.78, 0.22))))
        widths = [float(np.median(v)) for v in (sum((f[k] for f in found), []) for k in (0, 1)) if len(v) >= 8]
        if not widths:
            return 4.0
        return float(np.clip(math.sqrt(max(min(widths) ** 2 - 2.355 ** 2, 1.0)), 1.5, 16.0))

    # ── the two tests ────────────────────────────────────────────────────
    def _areas(self, x, y, a, b, t, mean, nebula):
        """Ellipses (centre, half axes, angle in rad) against those around them -> 1 brighter, -1 darker, 0 neither; places compared."""
        n = len(x)
        way, places = np.zeros(n, np.int32), np.zeros(n, np.int32)
        gap = np.sqrt(math.pi * a * b / len(_POINTS))                   # px between the sample points
        lev = np.clip(np.round(np.log2(np.maximum(gap, 1.0))), 0, len(self.lev) - 1).astype(int)
        co, si = np.cos(t), np.sin(t)

        def part(job):
            k, i, neb = job

            def place(u):                                               # unit disc -> image
                px, py = u[None, :, 0] * a[i, None], u[None, :, 1] * b[i, None]
                return px * co[i, None] - py * si[i, None], px * si[i, None] + py * co[i, None]

            ring = _RING if neb else _RING[:_NEAR]
            ox, oy = place(np.concatenate([np.zeros((1, 2), np.float32), ring]))
            sx, sy = place(_POINTS)
            if neb:
                gx, gy = np.meshgrid((np.arange(_GRID[0]) + 0.5) / _GRID[0] * self.w, (np.arange(_GRID[1]) + 0.5) / _GRID[1] * self.h)
                ox = np.concatenate([ox, gx.ravel()[None] - x[i, None]], 1)
                oy = np.concatenate([oy, gy.ravel()[None] - y[i, None]], 1)
            v = self._at(x[i, None, None] + ox[:, :, None] + sx[:, None, :],
                         y[i, None, None] + oy[:, :, None] + sy[:, None, :], k)
            s, _ = _median(v)
            s[np.isfinite(v).sum(-1) < 0.6 * len(_POINTS)] = np.nan
            if mean:
                with np.errstate(all="ignore"):
                    s = np.where(np.isfinite(s), np.nansum(v, -1) / np.maximum(np.isfinite(v).sum(-1), 1), np.nan)
            own, c = s[:, 0], s[:, 1:]
            m, count = _median(c)
            n_ok = np.maximum(count, 1)
            with np.errstate(invalid="ignore"):
                above, below = (c < own[:, None]).sum(1) / n_ok, (c > own[:, None]).sum(1) / n_ok
                if neb:
                    low = np.where(c <= m[:, None], c, np.nan)          # the sky: around a nebula there often is more of it
                    m, _ = _median(low)
                    spread = 2.5 * _median(np.abs(low - m[:, None]))[0]
                    share = above
                else:
                    spread = 1.4826 * _median(np.abs(c - m[:, None]))[0]
                    share = np.maximum(above, below)
                d = own - m
                q = d / np.hypot(spread, 0.012)
                out = (share >= 0.5) & (q > NEBULA_Z) & (d > NEBULA_MIN) if neb else \
                    (share >= 0.9) & (np.abs(q) > AREA_Z) & (np.abs(d) > AREA_MIN)
                out |= (share >= 0.95) & (np.abs(d) > PLAIN)
                if not neb:
                    out |= (below >= 0.9) & (d < -PLAIN)
            ok = np.isfinite(own) & (count >= MIN_PLACES)
            places[i] = np.where(ok, count, 0)
            way[i] = np.where(ok & out, np.sign(d), 0)

        jobs = []
        for k in np.unique(lev):
            for neb in (False, True):
                i = np.nonzero((lev == k) & (nebula == neb))[0]
                jobs += [(int(k), i[q:q + 64], neb) for q in range(0, len(i), 64)]
        self._run(part, jobs)
        return way, places

    def _spots(self, x, y, tol, size):
        """Is there a peak of this size (px, FWHM) within tol (px) of each place -> z, height."""
        n = len(x)
        z, high = np.zeros(n, np.float32), np.zeros(n, np.float32)
        k = int(np.clip(round(math.log2(max(size / 3.5, 1.0))), 0, len(self.lev) - 1))
        f = 1 << k
        w = max(size / f, 1.8)                                          # the width on this level
        R = int(math.ceil(6.5 * w)) + 1
        g = np.arange(-R, R + 1)
        gy, gx = np.meshgrid(g, g, indexing="ij")
        ang = np.arange(16) * math.pi / 8
        far = np.concatenate([np.stack([np.rint(d * w * np.cos(ang + o)), np.rint(d * w * np.sin(ang + o))], 1)
                              for d, o in ((3.5, 0.0), (5.0, math.pi / 16))]).astype(int)
        near = np.stack([np.rint(1.3 * w * np.cos(ang[::2])), np.rint(1.3 * w * np.sin(ang[::2]))], 1).astype(int)
        reach = np.maximum(np.rint(tol / f), 1).astype(int)

        def part(job):
            q, i = job
            c = self._at(x[i, None, None] + gx[None] * f, y[i, None, None] + gy[None] * f, k)
            bad = ~np.isfinite(c)
            use = ~bad[:, R, R] & (bad.mean((1, 2)) < 0.6)
            if bad.any():
                c = np.where(bad, np.nan_to_num(_median(c.reshape(len(i), -1))[0])[:, None, None], c)
            c = np.ascontiguousarray(np.moveaxis(c, 0, -1))             # all of them as the channels of one picture
            s = cv2.GaussianBlur(c, (0, 0), 0.35 * w).reshape(c.shape)
            peak = s >= cv2.dilate(s, np.ones((3, 3), np.uint8)).reshape(c.shape)
            inside = (gx ** 2 + gy ** 2 <= (q + 0.5) ** 2)[..., None]
            at = np.where(peak & inside, s, -np.inf).reshape(-1, len(i))
            top, at = at.max(0), at.argmax(0)                           # on a slope there is no peak: -inf
            use &= np.isfinite(top)
            # the ring is searched as the place itself was, so that a larger tolerance wins nothing
            d = cv2.dilate(s, np.ones((2 * q + 1, 2 * q + 1), np.uint8)).reshape(c.shape)
            ring = d[R + far[:, 1], R + far[:, 0]].T
            ring[bad[:, R + far[:, 1], R + far[:, 0]]] = np.nan
            m, count = _median(ring)
            use &= count >= MIN_PLACES
            sd = np.hypot(1.4826 * _median(np.abs(ring - m[:, None]))[0], 0.02)
            h = np.where(use, top - m, 0.0)
            py, px = at // len(g), at % len(g)
            ny, nx = (np.clip(u[:, None] + near[None, :, e], 0, 2 * R) for u, e in ((py, 1), (px, 0)))
            use &= (s[ny, nx, np.arange(len(i))[:, None]] < (top - 0.25 * h)[:, None]).sum(1) >= 6
            high[i], z[i] = np.where(use, h, 0.0), np.where(use, h / sd, 0.0)

        jobs = []
        for q in np.unique(reach):
            i = np.nonzero(reach == q)[0]
            jobs += [(int(q), i[e:e + 64]) for e in range(0, len(i), 64)]
        self._run(part, jobs)
        return z, high

    @staticmethod
    def _run(fn, jobs):
        if len(jobs) < 2:
            for j in jobs:
                fn(j)
            return
        with ThreadPoolExecutor(min(8, os.cpu_count() or 4)) as pool:
            list(pool.map(fn, jobs))

    # ── objects ──────────────────────────────────────────────────────────
    def check(self, kind, x, y, half=None, ratio=None, angle=None, tol=None):
        """One entry per object: kind, x, y (px), half width along the major axis (px), axis ratio, angle of the major axis
        in the image (deg), how far off the position may be (px); None or nan: not known.
        -> list of True, False or None (cannot be judged)."""
        n = len(x)
        x, y = (np.asarray(v, np.float64) for v in (x, y))
        kind = np.asarray(kind)
        none = np.full(n, np.nan)
        half, ratio, angle, tol = (none if v is None else np.array([np.nan if e is None else e for e in v], np.float64)
                                   for v in (half, ratio, angle, tol))
        tol = np.nan_to_num(tol, nan=0.0)
        loose = np.isin(kind, (NEBULA, CLUSTER, DARK)) * 1.5 * self.fwhm        # their listed places are rough
        tol = np.clip(np.maximum(tol, loose), max(0.8 * self.fwhm, 2.0), 2.0 * self.fwhm)
        seen = np.zeros(n, bool)
        judged = np.zeros(n, bool)
        small = SMALLEST_AREA * self.fwhm

        sized = np.isfinite(half) & (half > 0)
        # stars have no size worth using; a nebula's or cluster's position says nothing about a peak, unless it is tiny
        spot = np.isin(kind, (SPOT, GALAXY, ANY)) | (~sized | (half < 2 * small)) & np.isin(kind, (NEBULA, CLUSTER))
        i = np.nonzero(spot)[0]
        if i.size:
            z, high = self._spots(x[i], y[i], tol[i], self.fwhm)
            seen[i] |= (z > SPOT_Z) & (high > SPOT_MIN)
            for times in WIDE:
                j = i[~seen[i]]
                if not j.size or times * self.fwhm > 0.05 * min(self.h, self.w):
                    break
                z, high = self._spots(x[j], y[j], np.maximum(tol[j], 0.15 * times * self.fwhm), times * self.fwhm)
                seen[j] |= (z > SPOT_Z) & (high > WIDE_MIN)
            judged[i[kind[i] == SPOT]] = True

        jobs = {False: [], True: []}                                    # median, mean: object, half axes, angle, offset
        for j in np.nonzero(kind != SPOT)[0]:
            rows = jobs[kind[j] in (CLUSTER, ANY)]
            if sized[j]:
                r = ratio[j] if np.isfinite(ratio[j]) and np.isfinite(angle[j]) else 1.0
                r = min(1.0, max(r, 0.15))
                u = math.radians(angle[j]) if np.isfinite(angle[j]) else 0.0
                a, first = half[j], True
                least = small if kind[j] in (GALAXY, ANY) else max(2 * small, 0.2 * a)
                while first or a * r >= least:
                    rows.append((j, max(a, small), max(a * r, small), u, 0.0, 0.0))
                    a, first = a / 2, False
                if kind[j] == DARK and _PART * half[j] * r >= 2 * small:
                    c, s = math.cos(u), math.sin(u)
                    rows += [(j, _PART * half[j], _PART * half[j] * r, u, half[j] * (c * e - s * o * r), half[j] * (s * e + c * o * r))
                             for e, o in _PARTS]
            else:
                judged[j] = True
                if kind[j] in (NEBULA, CLUSTER, DARK):
                    rows += [(j, e * self.fwhm, e * self.fwhm, 0.0, 0.0, 0.0) for e in NO_SIZE]
        for mean, rows in jobs.items():
            if not rows:
                continue
            j, a, b, u, dx, dy = (np.asarray(v) for v in zip(*rows))
            a, b, u, dx, dy = (v.astype(np.float64) for v in (a, b, u, dx, dy))
            # a small one is compared with what is next to it only: in a galaxy every place is brighter than the sky
            way, places = self._areas(x[j] + dx, y[j] + dy, a, b, u, mean,
                                      (kind[j] == NEBULA) & (np.nan_to_num(half[j], nan=0.0) >= 2 * small))
            np.logical_or.at(seen, j, (way > 0) | (way < 0) & (kind[j] == DARK))
            whole = np.nan_to_num(half[j], nan=0.0)
            np.logical_or.at(judged, j, (places >= MIN_PLACES) & (a >= 0.45 * whole))
        judged &= (x > -0.5) & (y > -0.5) & (x < self.w - 0.5) & (y < self.h - 0.5)     # beside the image: nobody knows
        return [True if s else (False if g else None) for s, g in zip(seen, judged)]
