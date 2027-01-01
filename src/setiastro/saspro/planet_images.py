# src/setiastro/saspro/planet_images.py
# Copyright (c) Franklin Marek / SetiAstro (www.setiastro.com). GPLv3.
"""Planet images with a known time: find the disk, turn several images to one
instant and average them, unroll them into maps, and read positions off them.

No Qt here. Images are float32, mono (H, W) or colour (H, W, 3), top row
first. Brightness is only ever multiplied, never offset, so a black sky stays
black. In maps 0.0 means "no image covered this".
"""
from __future__ import annotations

import datetime as _dt
import math
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable, Optional

import cv2
import numpy as np
from numba import njit

from setiastro.saspro import planet_geometry as G
from setiastro.saspro.planet_geometry import DiskCamera, DiskFrame, PlanetView


class Cancelled(Exception):
    pass


class FitError(Exception):
    """The disk could not be found. args[0] is English; the dialog translates it."""


@dataclass
class PlanetImage:
    """One image with its time and disk."""
    image: np.ndarray
    view: PlanetView
    frame: Optional[DiskFrame] = None
    channel: str = "RGB"              # RGB, L, R, G, B, IR, UV, CH4
    name: str = ""
    k: float = 0.9                    # Minnaert limb-darkening exponent found by the fit
    weight: float = 1.0
    north_sigma: float = float("nan")  # how well the fit pinned north (deg)

    @property
    def utc(self) -> _dt.datetime:
        return self.view.utc


def luminance(img) -> np.ndarray:
    a = np.asarray(img)
    if a.ndim == 3:
        a = a[..., 0] if a.shape[2] == 1 else a[..., :3].mean(axis=2)
    return np.nan_to_num(a.astype(np.float32, copy=False))


def _smooth(x, lo, hi):
    t = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def limb_law(mu, mu0, k):
    """Minnaert: brightness of a uniform surface, 1 at the centre of a full disk."""
    mu = np.clip(mu, 0.02, 1.0)
    mu0 = np.clip(mu0, 0.0, 1.0)
    return np.power(mu0, k) * np.power(mu, k - 1.0)


# ---------------------------------------------------------------------------
# disk fit
# ---------------------------------------------------------------------------

def _blob(lum, sigma=1.2):
    """Centre, half extents and area of the brightest blob, or None."""
    p1, p99 = np.percentile(lum, (1.0, 99.7))
    if p99 <= p1:
        return None
    u8 = np.clip((lum - p1) * (255.0 / (p99 - p1)), 0, 255).astype(np.uint8)
    u8 = cv2.GaussianBlur(u8, (0, 0), sigma)
    thr, _b = cv2.threshold(u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bw = (u8 > 0.7 * thr).astype(np.uint8)
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, ce = cv2.connectedComponentsWithStats(bw, connectivity=8)
    if n <= 1:
        return None
    j = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    area = float(st[j, cv2.CC_STAT_AREA])
    if area < 60:
        return None
    m = cv2.moments((lab == j).astype(np.uint8), binaryImage=True)
    a, b, c = m["mu20"] / m["m00"], m["mu11"] / m["m00"], m["mu02"] / m["m00"]
    ang = 0.5 * math.degrees(math.atan2(2 * b, a - c))          # long axis, clockwise from +x (y down)
    rt = math.sqrt((a - c) ** 2 + 4 * b * b)
    return dict(cx=float(ce[j][0]), cy=float(ce[j][1]), area=area, major=2 * math.sqrt(max(0.0, (a + c + rt) / 2)),
                minor=2 * math.sqrt(max(0.0, (a + c - rt) / 2)), ang=ang)


class _FitProblem:
    """The image modelled as limb-darkened latitude bands (and rings) under a
    Gaussian blur. Band brightnesses are solved linearly, so only the geometry,
    the limb darkening and the blur are searched."""

    def __init__(self, img, view, mirror, nband):
        self.img, self.view, self.mirror = img.astype(np.float64), view, mirror
        h, w = img.shape
        self.yy, self.xx = np.mgrid[0:h, 0:w].astype(np.float64)
        self.nband = nband
        q = view.body.q
        self.cb = math.sqrt(1.0 - (1.0 - q * q) * math.cos(math.radians(view.sub_lat_c)) ** 2)

    def shade(self, p):
        """Limb-darkened globe with a soft one-pixel edge -> (shading, camera, surface points, on)"""
        cx, cy, r, north, _sig, k = p
        cam = DiskCamera(self.view, DiskFrame(cx, cy, r, north, self.mirror))
        P = cam.surface(self.xx, self.yy)
        on = np.isfinite(P[..., 0])
        P = np.where(on[..., None], P, 1.0)
        mu, mu0 = cam.mu(P)
        a, b = cam._plane(self.xx, self.yy)
        rho = np.hypot(a * cam.k / r, b * cam.k / (r * self.cb))
        cover = np.clip((1.0 - rho) * r + 0.5, 0.0, 1.0)
        ld = np.where(on, limb_law(mu, mu0, k), 0.0)
        rim = (~on) & (cover > 0)
        if rim.any():
            # past the limb by under a pixel: lit if that side faces the Sun
            f = 1.0 / np.maximum(rho, 1e-6) * 0.995
            Q = cam.surface(cam.frame.cx + (self.xx - cam.frame.cx) * f, cam.frame.cy + (self.yy - cam.frame.cy) * f)
            m1, m2 = cam.mu(np.where(np.isfinite(Q), Q, 1.0))
            ld = np.where(rim, limb_law(m1, m2, k), ld)
        return ld * cover, cam, P, on, rho

    def basis(self, p):
        ld, cam, P, on, _rho = self.shade(p)
        cols = []
        if self.view.body.rings:
            rad, front = cam.ring_plane(self.xx, self.yy)
            opaque = np.zeros(ld.shape, bool)
            seen = ~(on & ~front)
            for nm in ("C", "B", "A"):                       # each ring's brightness is free
                r0, r1 = G.RINGS[nm]
                # soft edges, about a pixel wide, so that the residual is smooth
                px = 1.0 / p[2]
                m = np.clip((rad - r0) / px + 0.5, 0, 1) * np.clip((r1 - rad) / px + 0.5, 0, 1)
                cols.append(m * seen)
                if nm != "C":
                    opaque |= (m > 0.5) & front
            ld = np.where(opaque, 0.0, ld)
        _c, lat = G.latitudes(P, self.view.body.q)
        pos = (np.clip(lat, -90, 90) + 90.0) / 180.0 * (self.nband - 1)
        i0 = np.clip(np.floor(pos).astype(int), 0, self.nband - 2)
        f = pos - i0
        lo, hi = ld * (1.0 - f), ld * f
        for j in range(self.nband):
            cols.append(np.where(i0 == j, lo, 0.0) + np.where(i0 + 1 == j, hi, 0.0))
        s = max(0.3, abs(p[4]))
        cols = [cv2.GaussianBlur(c, (0, 0), s) for c in cols]
        cols.append(np.ones_like(ld))
        return np.stack([c.ravel() for c in cols], 1)

    def residual(self, p):
        A = self.basis(p)
        y = self.img.ravel()
        AtA = A.T @ A
        # bands that hold no pixels, and wild steps between neighbours, are held
        # by a weak pull toward the neighbouring band
        nb = self.nband
        o = A.shape[1] - 1 - nb
        lam = 1e-3 * float(np.trace(AtA)) / A.shape[1]
        D = np.zeros((nb - 1, A.shape[1]))
        for i in range(nb - 1):
            D[i, o + i], D[i, o + i + 1] = -1.0, 1.0
        c = np.linalg.solve(AtA + lam * (D.T @ D) + 1e-9 * lam * np.eye(A.shape[1]), A.T @ y)
        return A @ c - y


class _SurfaceProblem(_FitProblem):
    """The image modelled as the planet's known surface (Mars): its markings no
    longer pull on the outline, they hold it."""

    def __init__(self, img, view, mirror, tex):
        super().__init__(img, view, mirror, 3)
        self.tex = tex

    def residual(self, p):
        ld, _cam, P, _on, _rho = self.shade(p)
        c, _g = G.latitudes(P, self.view.body.q)
        lon, _g = G.lonlat(self.view, P, self.view.body.systems[0])
        t = sample_texture(self.tex, lon if self.view.body.east_positive else -lon, c) / 0.3
        s = max(0.3, abs(p[4]))
        cols = [cv2.GaussianBlur(x, (0, 0), s) for x in (ld * t, ld, ld * np.clip((np.abs(c) - 60.0) / 15.0, 0, 1))]
        A = np.stack([x.ravel() for x in cols + [np.ones_like(ld)]], 1)
        y = self.img.ravel()
        AtA = A.T @ A
        z = np.linalg.solve(AtA + 1e-7 * float(np.trace(AtA)) * np.eye(4), A.T @ y)
        return A @ z - y


class _LimbProblem(_FitProblem):
    """Only a narrow belt around the limb, its brightness free along the limb:
    belts and spots cannot pull the centre the way they can in the full model."""

    def __init__(self, img, view, mirror, north, sig, k, r, cx, cy):
        super().__init__(img, view, mirror, 3)
        self.fixed = (north, k)
        ld, cam, _P, _on, rho = self.shade((cx, cy, r, north, sig, k))
        w = max(3.0 * sig, 0.10 * r)
        ok = (rho > 1.0 - w / r) & (rho < 1.0 + w / r)
        mu_lim = ld
        ok &= cv2.dilate((mu_lim > 0.12 * mu_lim.max()).astype(np.uint8), np.ones((3, 3), np.uint8),
                         iterations=max(1, int(2.5 * sig))) > 0
        if view.body.rings:
            rad, _f = cam.ring_plane(self.xx, self.yy)
            rr = cv2.dilate(((rad > G.RING_IN) & (rad < G.RING_OUT)).astype(np.uint8), np.ones((3, 3), np.uint8),
                            iterations=max(1, int(2.5 * sig))) > 0
            ok &= ~rr
        self.ok = ok
        self.n = int(ok.sum())
        az = np.arctan2(self.yy - cy, self.xx - cx)
        m = 24
        pos = (az / (2 * math.pi) % 1.0) * m
        i0 = np.floor(pos).astype(int) % m
        f = pos - np.floor(pos)
        self.w = [np.where(i0 == j, 1 - f, 0) + np.where((i0 + 1) % m == j, f, 0) for j in range(m)]

    def residual(self, z):
        cx, cy, r, sig = z
        ld, _c, _P, _on, _rho = self.shade((cx, cy, r, self.fixed[0], sig, self.fixed[1]))
        b = cv2.GaussianBlur(ld, (0, 0), max(0.3, abs(sig)))[self.ok]
        A = np.stack([b * w[self.ok] for w in self.w] + [np.ones(self.n)], 1)
        y = self.img[self.ok]
        AtA = A.T @ A
        c = np.linalg.solve(AtA + 1e-4 * float(np.trace(AtA)) / A.shape[1] * np.eye(A.shape[1]), A.T @ y)
        return A @ c - y


def _gauss_newton(fun, p, steps, lo, hi, it=14, tol=1e-5):
    """Small Levenberg-Marquardt with a numeric Jacobian. -> p, rss, cov"""
    p = np.array(p, np.float64)
    r = fun(p)
    f = float(r @ r)
    lam = 1e-2
    J = None
    for _ in range(it):
        J = np.stack([(fun(np.clip(p + np.eye(len(p))[i] * steps[i], lo, hi)) - r) / steps[i]
                      for i in range(len(p))], 1)
        H, g = J.T @ J, J.T @ r
        ok = False
        for _k in range(5):
            dp = -np.linalg.solve(H + lam * np.diag(np.diag(H) + 1e-12), g)
            q = np.clip(p + dp, lo, hi)
            rq = fun(q)
            fq = float(rq @ rq)
            if fq < f:
                ok = True
                break
            lam *= 8.0
        if not ok:
            break
        gain = (f - fq) / max(f, 1e-30)
        p, r, f, lam = q, rq, fq, lam / 5.0
        if gain < tol:
            break
    n = len(r)
    try:
        cov = np.linalg.inv(J.T @ J + 1e-12 * np.eye(len(p))) * f / max(1, n - len(p))
    except Exception:
        cov = np.full((len(p), len(p)), np.nan)
    return p, f, cov


class _Level:
    """The image cropped around the planet and shrunk to a globe of `target` px radius."""

    def __init__(self, lum, cx, cy, r, ext, target):
        H, W = lum.shape
        pad = 1.25 * ext + 6
        self.x0, self.y0 = max(0, int(cx - pad)), max(0, int(cy - pad))
        crop = lum[self.y0:min(H, int(cy + pad) + 1), self.x0:min(W, int(cx + pad) + 1)]
        s = min(1.0, target / r)
        small = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1.0 else crop
        self.sx, self.sy = small.shape[1] / crop.shape[1], small.shape[0] / crop.shape[0]
        self.s = math.sqrt(self.sx * self.sy)
        peak = float(np.percentile(small, 99.5))
        self.img = np.clip(small / (peak if peak > 0 else 1.0), 0.0, 1.5)

    def down(self, x, y):
        return (x - self.x0 + 0.5) * self.sx - 0.5, (y - self.y0 + 0.5) * self.sy - 0.5

    def up(self, x, y):
        return (x + 0.5) / self.sx - 0.5 + self.x0, (y + 0.5) / self.sy - 0.5 + self.y0


def _template(view, mirror, north):
    """Centroid (in radii) and area (in radii squared) of the lit globe, for a start."""
    n = 41
    f = DiskFrame((n - 1) / 2, (n - 1) / 2, (n - 1) / 2 - 0.5, north, mirror)
    cam = DiskCamera(view, f)
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float64)
    P = cam.surface(xx, yy)
    on = np.isfinite(P[..., 0])
    _m, mu0 = cam.mu(np.where(on[..., None], P, 1.0))
    lit = on & (mu0 > 0.12)
    if not lit.any():
        lit = on
    return (xx[lit].mean() - f.cx) / f.r, (yy[lit].mean() - f.cy) / f.r, lit.sum() / f.r ** 2


def fit_disk(image, view: PlanetView, *, mirror: bool = False, north_hint: float = 0.0,
             north_free: bool = True, start: Optional[DiskFrame] = None) -> tuple:
    """Find the planet in an image. -> (DiskFrame, info dict)

    The planet's shape is known from the time (flattening, tilt, phase, rings),
    so only its centre, size and the direction of north are searched. North
    comes from the flattened outline, the cloud belts, the rings and the shaded
    side; info["north_sigma"] says how well it is held. A planet looks nearly
    the same turned by 180 degrees: the answer nearer to north_hint is taken.
    """
    lum = luminance(image)
    bl = _blob(lum)
    if bl is None and start is None:
        raise FitError("No planet found in this image.")
    body = view.body
    banded = view.key in ("jupiter", "saturn")
    k0 = 0.95 if banded or view.key in ("uranus", "neptune") else 0.7
    wrap = lambda a: (a + 180.0) % 360.0 - 180.0

    def begin(a):
        """Centre and radius to start from when north points to a."""
        if start is not None:
            # size and north from the start; the place from the blob, unless it is
            # far from what the start says (two planets, a moon, a bright sky)
            if bl is not None and 0.6 < bl["major"] / (start.r * (G.RING_OUT * 0.94 if body.rings else 1.0)) < 1.5:
                tx, ty, _a = (0.0, 0.0, 0.0) if body.rings else _template(view, mirror, a)
                return bl["cx"] - tx * start.r, bl["cy"] - ty * start.r, start.r
            return start.cx, start.cy, start.r
        if body.rings:
            B = abs(math.sin(math.radians(view.sub_lat_c)))
            # the long axis of the blob is the rings, unless only the globe was bright enough
            r = bl["major"] / (G.RING_OUT * 0.94)
            if bl["minor"] > 0.9 * bl["major"] and B < 0.85:
                r = bl["major"]
            return bl["cx"], bl["cy"], r
        tx, ty, ar = _template(view, mirror, a)
        r = math.sqrt(bl["area"] / ar)
        return bl["cx"] - tx * r, bl["cy"] - ty * r, r

    base = start.north if start is not None else north_hint
    if not north_free:
        angs = [base]
    elif body.rings and start is None:                       # the rings' long axis is the equator
        angs = [bl["ang"] + d for d in (-12, 0, 12)] if bl["minor"] < 0.85 * bl["major"] else list(range(-90, 90, 15))
    elif view.phase > 12:
        angs = [base + a for a in range(0, 360, 20)]
    else:
        angs = [base + a for a in range(-90, 90, 15)]
    x0, y0, r0 = begin(angs[0])
    grow = G.RING_OUT if body.rings else 1.0
    if grow * r0 < 5:
        raise FitError("The planet is too small in this image to measure.")
    steps = np.array([0.1, 0.1, 0.1, 0.5, 0.1, 0.03])

    def bounds(u, v, r):
        return (np.array([u - 0.8 * r, v - 0.8 * r, 0.5 * r, -1e5, 0.3, 0.3]),
                np.array([u + 0.8 * r, v + 0.8 * r, 1.8 * r, 1e5, 0.3 * r, 1.4 if banded else 1.05]))

    if start is not None:
        x, y, r = x0, y0, r0
        north, sig, k = start.north, 0.03 * r0, k0
    else:
        # coarse: a globe of 16 px, every direction of north, then the best three freely
        far = max(begin(a)[2] for a in angs)
        lv = _Level(lum, bl["cx"] if bl else x0, bl["cy"] if bl else y0, far, grow * far * 1.35, 16.0)
        pr = _FitProblem(lv.img, view, mirror, 9 if banded else 3)
        sc = []
        for a in angs:
            x, y, r = begin(a)
            u, v = lv.down(x, y)
            r *= lv.s
            lo, hi = bounds(u, v, r)
            q, f, _c = _gauss_newton(lambda z: pr.residual(np.array([z[0], z[1], z[2], a, 0.9, k0])),
                                     [u, v, r], steps[:3], lo[:3], hi[:3], it=3, tol=1e-3)
            sc.append((f, a, q, lo, hi))
        sc.sort(key=lambda t: t[0])
        best = None
        taken = []
        for f, a, q, lo, hi in sc:
            if any(abs(wrap(a - b)) < 25 for b in taken):
                continue
            taken.append(a)
            if north_free:
                p, f, _c = _gauss_newton(pr.residual, [q[0], q[1], q[2], a, 0.9, k0], steps, lo, hi, it=10, tol=1e-4)
            else:
                p = np.array([q[0], q[1], q[2], a, 0.9, k0])
            if best is None or f < best[1]:
                best = (p, f)
            if len(taken) == (1 if body.rings else 3):
                break
        p = best[0]
        x, y = lv.up(p[0], p[1])
        r, north, sig, k = p[2] / lv.s, p[3], p[4] / lv.s, p[5]

    # fine: north, blur and limb darkening from the whole globe
    lv = _Level(lum, x, y, r, grow * r, 26.0 if body.rings else 40.0)
    pr = _FitProblem(lv.img, view, mirror, 15 if banded else 3)
    u, v = lv.down(x, y)
    lo, hi = bounds(u, v, r * lv.s)
    z0 = [u, v, r * lv.s, north, min(max(sig * lv.s, 0.35), 0.28 * r * lv.s), k]
    if north_free:
        p, f, cov = _gauss_newton(pr.residual, z0, steps, lo, hi, it=8, tol=3e-4)
        ns = math.sqrt(max(0.0, cov[3, 3]))
    else:
        ix = [0, 1, 2, 4, 5]
        full = lambda z: np.array([z[0], z[1], z[2], north, z[3], z[4]])
        p, f, _c = _gauss_newton(lambda z: pr.residual(full(z)), np.array(z0)[ix], steps[ix], lo[ix], hi[ix], it=8,
                                 tol=3e-4)
        p, ns = full(p), 0.0
    rms = math.sqrt(f / lv.img.size)
    if rms > 0.25 or not (lo[2] * 1.02 < p[2] < hi[2] * 0.98):
        raise FitError("The outline did not settle on the planet. Place it by hand.")
    x, y = lv.up(p[0], p[1])
    r, north, sig, k = p[2] / lv.s, p[3], p[4] / lv.s, p[5]

    # limb: centre and size from the edge alone
    open_rings = body.rings and abs(view.sub_lat_c) > 8.0       # most of the limb is behind or beside the rings
    lv = _Level(lum, x, y, r, r * 1.05, 75.0)
    u, v = lv.down(x, y)
    rs, ss = r * lv.s, min(max(sig * lv.s, 0.5), 0.12 * r * lv.s)
    lp = _LimbProblem(lv.img, view, mirror, north, ss, k, rs, u, v)
    c_sig = float("nan")
    if lp.n > 150 and not open_rings:
        lo3 = np.array([u - 0.08 * rs, v - 0.08 * rs, 0.92 * rs, 0.3])
        hi3 = np.array([u + 0.08 * rs, v + 0.08 * rs, 1.08 * rs, 0.2 * rs])
        z, _f, cov = _gauss_newton(lp.residual, [u, v, rs, ss], np.array([0.1, 0.1, 0.1, 0.1]), lo3, hi3, it=8, tol=3e-4)
        if np.all(np.abs(z[:3] - [u, v, rs]) < 0.075 * rs):
            x, y = lv.up(z[0], z[1])
            r = z[2] / lv.s
            sig = z[3] / lv.s
            c_sig = math.sqrt(max(0.0, cov[0, 0])) / lv.s * 3.0

    if view.phase <= 12 and north_free:                      # of the pair 180 deg apart, the one near the hint
        north += 180.0 * round((north_hint - north) / 180.0)
    # the residual is real detail, not noise: widen, with a floor
    corr = math.sqrt(2.0 * math.pi) * max(1.0, 2.0 * p[4])
    info = dict(rms=rms, k=float(min(max(k, 0.4), 1.2)), blur=float(sig), center_sigma=float(c_sig),
                north_sigma=float(max(0.2, ns * corr)) if north_free else 0.0)
    return DiskFrame(float(x), float(y), float(r), float(wrap(north)), bool(mirror)), info


def outline(view: PlanetView, frame: DiskFrame, n: int = 181) -> dict:
    """Curves to draw over an image, each a list of (x, y) arrays: limb,
    equator, meridian (central), terminator, rings, and the pole points."""
    cam = DiskCamera(view, frame)
    q = view.body.q
    t = np.linspace(0, 2 * math.pi, n)
    out = {}
    # limb: points where the surface normal is square to the line of sight
    o = cam.O * np.array([1.0, 1.0, 1.0 / q])
    D = float(np.linalg.norm(o))
    u = o / D
    e1 = np.cross(u, [0.0, 0.0, 1.0])
    e1 = e1 / np.linalg.norm(e1) if np.linalg.norm(e1) > 1e-9 else np.array([1.0, 0, 0])
    e2 = np.cross(u, e1)
    c = 1.0 / D
    P = c * u + math.sqrt(1 - c * c) * (np.cos(t)[:, None] * e1 + np.sin(t)[:, None] * e2)
    P[:, 2] *= q
    x, y, _ = cam.project(P)
    out["limb"] = [(x, y)]

    def seen(P, behind=None):
        x, y, _z = cam.project(P)
        vis = cam.visible(P)
        x, y = np.where(vis, x, np.nan), np.where(vis, y, np.nan)
        return x, y

    a = np.degrees(t)
    out["equator"] = [seen(G.surface_points(np.zeros(n), a, q))]
    ang0 = math.degrees(math.atan2(cam.O[1], cam.O[0]))
    la = np.linspace(-90, 90, n)
    out["meridian"] = [seen(G.surface_points(la, np.full(n, ang0), q))]
    poles = {}
    for nm, z in (("N", q), ("S", -q)):
        Pp = np.array([0.0, 0.0, z])
        x, y, _z = cam.project(Pp)
        # just outside the limb along the axis, for a label
        x2, y2, _z = cam.project(Pp * 1.16)
        poles[nm] = (float(x), float(y), bool(cam.visible(Pp)), float(x2), float(y2))
    out["poles"] = poles
    if view.phase > 1.0:
        s = cam.S * np.array([1.0, 1.0, q])                     # normal . S = 0 on the unit sphere image
        s = s / np.linalg.norm(s)
        f1 = np.cross(s, [0.3, 0.5, 0.8])
        f1 /= np.linalg.norm(f1)
        f2 = np.cross(s, f1)
        # surface normal n ~ (x, y, z/q^2); with X = (x, y, z/q) unit, n.S = X.(Sx, Sy, Sz/q)
        s2 = cam.S * np.array([1.0, 1.0, 1.0 / q])
        s2 = s2 / np.linalg.norm(s2)
        f1 = np.cross(s2, [0.3, 0.5, 0.8])
        f1 /= np.linalg.norm(f1)
        f2 = np.cross(s2, f1)
        P = np.cos(t)[:, None] * f1 + np.sin(t)[:, None] * f2
        P[:, 2] *= q
        out["terminator"] = [seen(P)]
    if view.body.rings:
        rr = []
        for rad in (G.RINGS["C"][0], G.RINGS["B"][0], G.RINGS["Cassini"][0], G.RINGS["A"][0], G.RING_OUT):
            P = np.stack([rad * np.cos(t), rad * np.sin(t), np.zeros(n)], 1)
            x, y, z = cam.project(P)
            # hidden where the globe is in front
            s = cam.surface(x, y)
            hid = np.isfinite(s[..., 0]) & (z < 0)
            rr.append((np.where(hid, np.nan, x), np.where(hid, np.nan, y)))
        out["rings"] = rr
    return out


# ---------------------------------------------------------------------------
# sampling
# ---------------------------------------------------------------------------

def _remap(img, x, y, interp):
    return cv2.remap(img, x.astype(np.float32), y.astype(np.float32), interp, borderMode=cv2.BORDER_CONSTANT,
                     borderValue=0)


def sample(img, x, y, sharp=None):
    """Image values at (x, y). Lanczos where `sharp` (0..1) is 1, bilinear where
    it is 0: Lanczos rings against the bright limb."""
    lo = _remap(img, x, y, cv2.INTER_LINEAR)
    if sharp is None:
        return lo
    hi = _remap(img, x, y, cv2.INTER_LANCZOS4)
    s = sharp.astype(np.float32)
    if img.ndim == 3:
        s = s[..., None]
    return hi * s + lo * (1.0 - s)


@njit(cache=True, nogil=True)
def _see(P, turn, O, d, right, up, k, m, R, N, cx, cy, q, S, out):
    """For surface points P (n, 3) turned about the pole by turn[i] degrees:
    pixel x, y, and the cosines of the viewing and the Sun's angle (negative =
    on the far or the dark side) into out (4, n). What DiskCamera.project and
    DiskCamera.mu do, without the arrays in between."""
    iq = 1.0 / (q * q)
    for i in range(P.shape[0]):
        a = turn[i] * 0.017453292519943295
        c, s = math.cos(a), math.sin(a)
        X = c * P[i, 0] - s * P[i, 1]
        Y = s * P[i, 0] + c * P[i, 1]
        Z = P[i, 2]
        vx, vy, vz = X - O[0], Y - O[1], Z - O[2]
        dep = vx * d[0] + vy * d[1] + vz * d[2]
        u = m * k * (vx * right[0] + vy * right[1] + vz * right[2]) / dep
        v = k * (vx * up[0] + vy * up[1] + vz * up[2]) / dep
        out[0, i] = cx + u * R[0] + v * N[0]
        out[1, i] = cy + u * R[1] + v * N[1]
        nz = Z * iq
        nn = math.sqrt(X * X + Y * Y + nz * nz)
        vn = math.sqrt(vx * vx + vy * vy + vz * vz)
        out[2, i] = -(X * vx + Y * vy + nz * vz) / (nn * vn)
        out[3, i] = (X * S[0] + Y * S[1] + nz * S[2]) / nn


def _look(cam: DiskCamera, P, turn=0.0) -> tuple:
    """x, y, mu, mu0 of surface points turned about the pole by `turn` degrees."""
    sh = P.shape[:-1]
    Q = np.ascontiguousarray(P, np.float64).reshape(-1, 3)
    t = np.ascontiguousarray(np.broadcast_to(np.asarray(turn, np.float64), sh)).reshape(-1)
    out = np.empty((4, len(Q)), np.float64)
    c = np.ascontiguousarray
    _see(Q, t, c(cam.O), c(cam.d), c(cam.right), c(cam.up), float(cam.k), float(cam.m), np.array(cam._R), np.array(cam._N),
         float(cam.frame.cx), float(cam.frame.cy), float(cam.body.q), c(cam.S), out)
    return tuple(o.reshape(sh) for o in out)


def _turn(P, deg):
    """Rotate node-frame points about the pole by deg (array or scalar)."""
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    return np.stack([c * P[..., 0] - s * P[..., 1], s * P[..., 0] + c * P[..., 1], P[..., 2]], -1)


def _disk_level(im: PlanetImage) -> np.ndarray:
    """Typical brightness of the globe per channel (limb darkening removed)."""
    f = im.frame
    key = (id(im.image), im.view.d_emit, im.k, f.cx, f.cy, f.r, f.north, f.mirror)
    if getattr(im, "_level", (None,))[0] == key:             # a movie asks again for every frame
        return im._level[1]
    im._level = (key, _measure_disk_level(im, f))
    return im._level[1]


def _measure_disk_level(im: PlanetImage, f: DiskFrame) -> np.ndarray:
    st = max(1, int(f.r / 60))
    yy, xx = np.mgrid[int(max(0, f.cy - f.r)):int(min(im.image.shape[0], f.cy + f.r)):st,
                      int(max(0, f.cx - f.r)):int(min(im.image.shape[1], f.cx + f.r)):st]
    cam = DiskCamera(im.view, f)
    P = cam.surface(xx, yy)
    on = np.isfinite(P[..., 0])
    mu, mu0 = cam.mu(np.where(on[..., None], P, 1.0))
    ok = on & (mu > 0.5) & (mu0 > 0.3)
    if im.view.body.rings:
        rad, front = cam.ring_plane(xx, yy)
        ok &= ~(front & (rad < G.RING_OUT) & (rad > G.RING_IN))
    a = im.image[yy[ok], xx[ok]]
    if a.size == 0:
        return np.ones(1, np.float64)
    a = a.reshape(len(a), -1) / limb_law(mu[ok], mu0[ok], im.k)[:, None]
    return np.maximum(np.median(a, axis=0), 1e-6)


def _pool():
    return ThreadPoolExecutor(max_workers=max(2, min(8, (os.cpu_count() or 4) // 2)))


class _Cv1:
    """cv2 on one thread while a pool owns the cores; restored afterwards."""

    def __enter__(self):
        self._n = cv2.getNumThreads()
        cv2.setNumThreads(1)

    def __exit__(self, *a):
        cv2.setNumThreads(self._n)


def _derotated_layer(im: PlanetImage, cam0: DiskCamera, xx, yy, P0, on, lat0, ld0, spin, gain):
    """One image seen at the target instant. -> (globe value, globe weight,
    plain value: the image moved, turned and scaled only)"""
    cam = DiskCamera(im.view, im.frame)
    dt = im.view.d_emit - cam0.view.d_emit
    turn = G.spin_rate(im.view.key, spin, lat0) * dt
    x, y, mu, mu0 = _look(cam, P0, turn)
    vis = on & (mu > 0)
    mu, mu0 = np.where(vis, mu, 0.0), np.where(vis, mu0, 0.0)
    val = sample(im.image, np.where(vis, x, -9), np.where(vis, y, -9), _smooth(mu, 0.18, 0.40))
    ld = limb_law(mu, mu0, im.k)
    ratio = np.clip(ld0 / np.maximum(ld, 1e-3), 0.4, 2.5).astype(np.float32)
    w = (_smooth(mu, 0.06, 0.45) * _smooth(mu0, 0.04, 0.30) * vis * im.weight).astype(np.float32)
    h, wd = im.image.shape[:2]
    w *= ((x >= 0) & (x <= wd - 1) & (y >= 0) & (y <= h - 1))
    # the same place in the picture, without any turning
    a, b = cam0._plane(xx, yy)
    s = cam0.k / cam0.frame.r * im.frame.r
    f = im.frame
    a, b = a * s * (1.0 if cam.m > 0 else -1.0), b * s
    px = f.cx + a * cam._R[0] + b * cam._N[0]
    py = f.cy + a * cam._R[1] + b * cam._N[1]
    plain = sample(im.image, px, py)
    g = gain.astype(np.float32)
    if im.image.ndim == 3:
        val = val * ratio[..., None] * g
        plain = plain * g
    else:
        val = val * ratio * g[0]
        plain = plain * g[0]
    return val, w, plain


def combine(images: list, target: PlanetView, frame: DiskFrame, shape: tuple, *, spin: Optional[str] = None,
            reference: int = 0, weights: Optional[list] = None, progress: Optional[Callable] = None,
            cancel: Optional[Callable] = None, pool=None) -> np.ndarray:
    """Turn every image to the target instant and average them.

    `frame` and `shape` (H, W) set the output picture. The globe is turned at
    the rate of `spin` (Body.spins); rings, moons and sky are only moved and
    scaled with the picture. Brightnesses are matched to images[reference] by a
    factor per channel. All images must have the same number of channels."""
    if not images:
        raise ValueError("no images")
    spin = spin if spin is not None else target.body.spins[0]
    nch = {1 if i.image.ndim == 2 else i.image.shape[2] for i in images}
    if len(nch) != 1:
        raise ValueError("images with different channel counts")
    H, W = int(shape[0]), int(shape[1])
    cam0 = DiskCamera(target, frame)
    ref = images[reference]
    lev0 = _disk_level(ref)
    gains = [lev0 / _disk_level(i) for i in images]
    color = images[0].image.ndim == 3
    out = np.zeros((H, W) + ((images[0].image.shape[2],) if color else ()), np.float32)
    rows = max(8, int(5e4 // max(1, W)))                    # small enough for every core to get some, and for its cache
    bands = [(y, min(H, y + rows)) for y in range(0, H, rows)]
    uw = [float(w) for w in (weights if weights is not None else [1.0] * len(images))]

    def band(yb):
        if cancel is not None and cancel():
            raise Cancelled()
        y0, y1 = yb
        yy, xx = np.mgrid[y0:y1, 0:W].astype(np.float64)
        P = cam0.surface(xx, yy)
        on = np.isfinite(P[..., 0])
        P0 = np.where(on[..., None], P, np.array([1.0, 0.0, 0.0]))
        mu, mu0 = cam0.mu(P0)
        mu, mu0 = np.where(on, mu, 0.0), np.where(on, mu0, 0.0)
        ld0 = limb_law(mu, mu0, ref.k)
        _c, lat = G.latitudes(P0, target.body.q)
        alpha = _smooth(mu, 0.06, 0.28) * _smooth(mu0, 0.04, 0.22)
        if target.body.rings:
            rad, front = cam0.ring_plane(xx, yy)
            alpha = np.where(front & (rad < G.RING_OUT + 0.02) & (rad > G.RING_IN - 0.02), 0.0, alpha)
        sh = (y1 - y0, W) + ((1,) if color else ())
        acc = np.zeros((y1 - y0, W) + ((images[0].image.shape[2],) if color else ()), np.float32)
        sw = np.zeros(sh, np.float32)
        pl = np.zeros_like(acc)
        tot = 0.0
        for im, g, u in zip(images, gains, uw):
            if u <= 0:
                continue
            val, w, plain = _derotated_layer(im, cam0, xx, yy, P0, on, lat, ld0, spin, g)
            w = (w * u).reshape(sh)
            acc += val * w
            sw += w
            pl += plain * (u * im.weight)
            tot += u * im.weight
        pl /= max(tot, 1e-12)
        al = (alpha.astype(np.float32).reshape(sh)) * _smooth(sw / max(tot, 1e-12), 0.02, 0.12)
        out[y0:y1] = pl * (1.0 - al) + acc / np.maximum(sw, 1e-9) * al
        return y1 - y0

    own = pool is None
    p = _pool() if own else pool
    try:
        with _Cv1():
            done = 0
            for n in p.map(band, bands):
                done += n
                if progress is not None:
                    progress(done / H)
    finally:
        if own:
            p.shutdown(wait=True)
    return np.maximum(out, 0.0, out=out)


def combine_rms_scale(frames: list) -> float:
    """Median of radius / apparent diameter over the images: one camera, one scale."""
    return float(np.median([i.frame.r / i.view.diam_eq for i in frames]))


# ---------------------------------------------------------------------------
# matching images to each other
# ---------------------------------------------------------------------------

def _hp(a, s):
    return cv2.GaussianBlur(a, (0, 0), s) - cv2.GaussianBlur(a, (0, 0), 4.0 * s)


class _Matcher:
    """How well one image, turned to another's instant, shows the same detail."""

    def __init__(self, ref: PlanetImage, n: int = 110):
        self.ref = ref
        s = min(1.0, (n / 2.0) / ref.frame.r)
        r = ref.frame.r * s
        size = int(2 * r + 9)
        self.frame = DiskFrame((size - 1) / 2.0, (size - 1) / 2.0, r, 0.0, False)
        self.cam = DiskCamera(ref.view, self.frame)
        self.yy, self.xx = np.mgrid[0:size, 0:size].astype(np.float64)
        P = self.cam.surface(self.xx, self.yy)
        self.on = np.isfinite(P[..., 0])
        self.P = np.where(self.on[..., None], P, np.array([1.0, 0.0, 0.0]))
        mu, mu0 = self.cam.mu(self.P)
        self.mu, self.mu0 = np.where(self.on, mu, 0), np.where(self.on, mu0, 0)
        _c, self.lat = G.latitudes(self.P, ref.view.body.q)
        self.ref_flat, self.ref_ok = self.flat(ref, ref.frame)

    def flat(self, im: PlanetImage, frame: DiskFrame, lum=None, spin=None):
        cam = DiskCamera(im.view, frame)
        dt = im.view.d_emit - self.ref.view.d_emit
        P = _turn(self.P, G.spin_rate(im.view.key, spin or im.view.body.spins[0], self.lat) * dt) if dt else self.P
        x, y, _ = cam.project(P)
        mu, mu0 = cam.mu(P)
        ok = self.on & (mu > 0.28) & (mu0 > 0.2)
        if im.view.body.rings:
            rad, front = cam.ring_plane(x, y)
            ok &= ~(front & (rad < G.RING_OUT) & (rad > G.RING_IN))
        a = luminance(im.image) if lum is None else lum
        f = _remap(a, x, y, cv2.INTER_LINEAR) / np.maximum(limb_law(mu, mu0, im.k), 1e-6).astype(np.float32)
        return f, ok

    def score(self, im, frame, lum=None, along_only=False):
        f, ok = self.flat(im, frame, lum)
        ok = ok & self.ref_ok
        if ok.sum() < 200:
            return -1.0
        m = float(f[ok].mean())
        m0 = float(self.ref_flat[ok].mean())
        a = np.where(ok, f / max(m, 1e-9) - 1.0, 0.0).astype(np.float32)
        b = np.where(ok, self.ref_flat / max(m0, 1e-9) - 1.0, 0.0).astype(np.float32)
        s = max(1.0, self.frame.r / 45.0)
        a, b = _hp(a, s), _hp(b, s)
        ok = cv2.erode(ok.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=int(2 * s)) > 0
        if along_only:                                          # detail that is not a belt: remove each latitude's mean
            bins = np.clip(((self.lat + 90) / 3).astype(int), 0, 60)
            for arr in (a, b):
                n = np.bincount(bins[ok], minlength=61)
                t = np.bincount(bins[ok], arr[ok], minlength=61) / np.maximum(n, 1)
                arr -= t[bins].astype(np.float32)
        x, y = a[ok] - a[ok].mean(), b[ok] - b[ok].mean()
        d = math.sqrt(float(x @ x) * float(y @ y))
        return float(x @ y) / d if d > 0 else -1.0


def match_to_reference(ref: PlanetImage, im: PlanetImage, *, turn_all: bool = False) -> tuple:
    """Refine im.frame so that its detail lands on the reference's after
    derotation. -> (DiskFrame, score before, score after). The frame is returned
    unchanged when nothing better is found."""
    from scipy.optimize import minimize
    M = _Matcher(ref)
    lum = luminance(im.image)
    f0 = im.frame
    s0 = M.score(im, f0, lum)
    base = f0
    if turn_all:
        best = (s0, f0.north)
        for a in np.arange(0, 360, 6.0):
            s = M.score(im, f0.copy(north=f0.north + a), lum)
            if s > best[0]:
                best = (s, f0.north + a)
        base = f0.copy(north=best[1])
    sc = max(0.5, 0.01 * f0.r)

    def fun(p):
        d2 = (p[0] ** 2 + p[1] ** 2) / 9.0 + (p[2] / 3.0) ** 2   # a gentle pull toward the limb fit
        return -M.score(im, base.copy(cx=base.cx + p[0] * sc, cy=base.cy + p[1] * sc, north=base.north + p[2]),
                        lum) + 0.01 * d2

    r = minimize(fun, [0.0, 0.0, 0.0], method="Nelder-Mead",
                 options=dict(initial_simplex=[[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.5]], xatol=0.02, fatol=1e-5,
                              maxiter=160))
    p = r.x
    f1 = base.copy(cx=base.cx + p[0] * sc, cy=base.cy + p[1] * sc,
                   north=(base.north + p[2] + 180.0) % 360.0 - 180.0)
    s1 = M.score(im, f1, lum)
    if s1 > s0 + 1e-4 and s1 > 0.25 and abs(p[0]) < 4 and abs(p[1]) < 4 and (turn_all or abs(p[2]) < 6):
        return f1, s0, s1
    return f0, s0, s0


_MARS = None


def surface_texture(key: str) -> Optional[np.ndarray]:
    """Albedo map of a planet whose surface never changes much, float32 0..1,
    180 W to 180 E, north at the top. Mars only (TES, Christensen et al. 2001)."""
    global _MARS
    if key != "mars":
        return None
    if _MARS is None:
        try:
            from setiastro.saspro.resources import get_data_path
            with open(get_data_path(os.path.join("data", "planets", "mars_tes_albedo.png")), "rb") as f:
                a = cv2.imdecode(np.frombuffer(f.read(), np.uint8), cv2.IMREAD_GRAYSCALE)
            _MARS = 0.05 + 0.32 * a.astype(np.float32) / 255.0
            # the poles were never measured: carry the ice around them inward
            for rows in (range(24, -1, -1), range(len(a) - 25, len(a))):
                last = None
                for y in rows:
                    if last is not None and a[y].max() < 12:
                        _MARS[y] = last
                    last = float(np.median(_MARS[y]))
        except Exception as e:
            print(f"[Planet maps] Mars albedo map not read: {e}")
            _MARS = np.zeros((0, 0), np.float32)
    return _MARS if _MARS.size else None


def sample_texture(tex, lon_east, lat_centric):
    """Texture values at east longitudes and planetocentric latitudes."""
    h, w = tex.shape[:2]
    t = np.concatenate([tex[:, -2:], tex, tex[:, :2]], axis=1)
    x = (np.asarray(lon_east) + 180.0) % 360.0 / 360.0 * w - 0.5 + 2
    y = np.clip((90.0 - np.asarray(lat_centric)) / 180.0 * h - 0.5, 0, h - 1)
    return _remap(t, x, y, cv2.INTER_LINEAR)


def render_texture(tex, view: PlanetView, frame: DiskFrame, shape, k=0.7) -> np.ndarray:
    """The planet as a texture shows it, in an image of the given shape."""
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]].astype(np.float64)
    cam = DiskCamera(view, frame)
    P = cam.surface(xx, yy)
    on = np.isfinite(P[..., 0])
    P = np.where(on[..., None], P, 1.0)
    c, _g = G.latitudes(P, view.body.q)
    lon, _g = G.lonlat(view, P, view.body.systems[0])
    east = lon if view.body.east_positive else -lon
    mu, mu0 = cam.mu(P)
    return np.where(on, sample_texture(tex, east, c) * limb_law(mu, mu0, k), 0.0).astype(np.float32)


def orient_by_surface(im: PlanetImage, *, try_mirror: bool = False) -> Optional[tuple]:
    """Turn the fitted outline until the planet's known surface lines up (Mars).
    -> (DiskFrame, score) or None when there is no map or no convincing match."""
    tex = surface_texture(im.view.key)
    if tex is None or im.frame is None:
        return None
    best = None
    for mir in ((im.frame.mirror, not im.frame.mirror) if try_mirror else (im.frame.mirror,)):
        fr = im.frame.copy(mirror=mir)
        size = int(2 * fr.r + 9)
        f0 = DiskFrame((size - 1) / 2.0, (size - 1) / 2.0, fr.r, 0.0, False)
        ref = PlanetImage(render_texture(tex, im.view, f0, (size, size)), im.view, f0, k=0.7)
        it = PlanetImage(im.image, im.view, fr, k=im.k)
        f1, _s0, s1 = match_to_reference(ref, it, turn_all=True)
        if best is None or s1 > best[1]:
            best = (f1, s1)
    return best if best[1] > 0.35 else None


def refine_by_surface(im: PlanetImage) -> bool:
    """Settle centre, size and north of an oriented Mars image on its known
    surface. Changes im.frame, im.k and im.north_sigma; False when it does not
    hold and nothing was changed."""
    tex = surface_texture(im.view.key)
    f = im.frame
    if tex is None or f is None or f.r < 12:
        return False
    lv = _Level(luminance(im.image), f.cx, f.cy, f.r, f.r, 45.0)
    pr = _SurfaceProblem(lv.img, im.view, f.mirror, tex)
    u, v = lv.down(f.cx, f.cy)
    r = f.r * lv.s
    lo = np.array([u - 0.1 * r, v - 0.1 * r, 0.92 * r, f.north - 9.0, 0.3, 0.35])
    hi = np.array([u + 0.1 * r, v + 0.1 * r, 1.08 * r, f.north + 9.0, 0.25 * r, 0.95])
    z0 = [u, v, r, f.north, max(0.5, 0.03 * r), min(max(im.k, 0.45), 0.85)]
    p, q, cov = _gauss_newton(pr.residual, z0, np.array([0.1, 0.1, 0.1, 0.5, 0.1, 0.03]), lo, hi, it=14, tol=3e-4)
    w = hi - lo
    if np.any(p[:4] < lo[:4] + 0.02 * w[:4]) or np.any(p[:4] > hi[:4] - 0.02 * w[:4]):
        return False
    x, y = lv.up(p[0], p[1])
    im.frame = f.copy(cx=float(x), cy=float(y), r=float(p[2] / lv.s), north=float((p[3] + 180.0) % 360.0 - 180.0))
    im.k = float(p[5])
    im.north_sigma = float(max(0.2, 5.0 * math.sqrt(max(0.0, cov[3, 3]))))
    return True


def which_way_up(images: list) -> Optional[tuple]:
    """Do the features move the way the planet turns? Compares the images as
    fitted with the same images turned by 180 degrees.
    -> (True if north should be flipped, score as is, score flipped), or None
    when the images are too close in time to tell."""
    fitted = [i for i in images if i.frame is not None]
    if len(fitted) < 2:
        return None
    fitted.sort(key=lambda i: i.view.d_emit)
    a, b = fitted[0], fitted[-1]
    rate = abs(float(G.spin_rate(a.view.key, a.view.body.spins[-1], 0.0)))
    # the best pair: turned by 8 to 50 degrees
    best = None
    for i, p in enumerate(fitted):
        for q in fitted[i + 1:]:
            t = abs(rate * (q.view.d_emit - p.view.d_emit))
            if 5.0 <= t <= 60.0 and (best is None or abs(t - 25) < best[0]):
                best = (abs(t - 25), p, q)
    if best is None:
        return None
    _d, a, b = best
    out = []
    for flip in (0.0, 180.0):
        ra = PlanetImage(a.image, a.view, a.frame.copy(north=a.frame.north + flip), a.channel, k=a.k)
        rb = PlanetImage(b.image, b.view, b.frame.copy(north=b.frame.north + flip), b.channel, k=b.k)
        out.append(_Matcher(ra).score(rb, rb.frame, along_only=True))
    if max(out) < 0.15 or abs(out[0] - out[1]) < 0.08:
        return None
    return out[1] > out[0], out[0], out[1]


def find_disks(images: list, *, mirrors=None, hints=None, only=None, same_camera: bool = True, align: bool = True,
               fixed_mirror: bool = False, progress: Optional[Callable] = None, cancel: Optional[Callable] = None) -> dict:
    """Find the planet in every image and bring the outlines into agreement.

    images: PlanetImage list; frames, k and north_sigma are filled in. only:
    indices to fit (default all); the others help but are not changed.
    same_camera: one scale for all, and detail is used to line up the turns.
    fixed_mirror: the user has said whether the images are mirrored.
    -> {"errors": {index: FitError}, "flipped": bool, "mirrored": bool,
        "surface": match with the known surface or None, "matches": {index: score}}"""
    n = len(images)
    only = list(range(n)) if only is None else list(only)
    mirrors = list(mirrors) if mirrors is not None else [False] * n
    hints = list(hints) if hints is not None else [0.0] * n
    out = dict(errors={}, flipped=False, mirrored=False, surface=None, matches={})
    total = len(only) * (2 if align and len(only) > 1 else 1) + 1
    done = 0

    def tick():
        nonlocal done
        done += 1
        if progress is not None:
            progress(min(1.0, done / total))
        if cancel is not None and cancel():
            raise Cancelled()

    lead = next((i for i in range(n) if i not in only and images[i].frame is not None), None) if same_camera else None

    def one(i, start):
        """Fit image i, from a start if there is one. -> FitError or None"""
        im = images[i]
        err = None
        for st in ((start, None) if start is not None else (None,)):
            try:
                # without belts the markings would turn the outline: keep the turn of the image before
                fr, info = fit_disk(im.image, im.view, mirror=mirrors[i] if st is None else st.mirror, start=st,
                                    north_hint=st.north if st is not None else hints[i],
                                    north_free=im.view.key in ("jupiter", "saturn") or (st is None and im.view.key != "sun"))
            except FitError as e:
                err = e
                continue
            if st is not None and abs(fr.r / st.r - 1.0) > 0.08:
                continue                                   # not the same scale after all: search from nothing
            im.frame, im.k, im.north_sigma = fr, info["k"], info["north_sigma"]
            return None
        return err or FitError("No planet found in this image.")

    def each(fun, idx):
        """Run fun(i) over images side by side; -> {i: result}"""
        res = {}
        with _Cv1(), ThreadPoolExecutor(max_workers=max(1, min(6, (os.cpu_count() or 4) - 1))) as p:
            fut = {i: p.submit(fun, i) for i in idx}
            try:
                for i, f in fut.items():
                    res[i] = f.result()
                    tick()
            except BaseException:
                for f in fut.values():
                    f.cancel()
                raise
        return res

    wrap = lambda a: (a + 180.0) % 360.0 - 180.0

    def orient(i, try_mirror=not fixed_mirror):
        """Mars: turn the outline until the known surface lines up."""
        im = images[i]
        if surface_texture(im.view.key) is None or im.frame.r < 12:
            return
        r = orient_by_surface(im, try_mirror=try_mirror)
        if r is None:
            return
        f0, (f1, score) = im.frame, r
        turn = wrap(f1.north - f0.north)
        if out["surface"] is None or score > out["surface"]:
            out["surface"] = float(score)
        if try_mirror:
            out["mirrored"] = bool(out["mirrored"] or f1.mirror != f0.mirror)
            out["flipped"] = bool(out["flipped"] or abs(turn) > 90)
        im.frame = f1
        refine_by_surface(im)

    def as_seen(i):
        """The lead's outline for image i: its size then, and the pole's direction in the sky then."""
        a, f = images[lead].view, images[lead].frame
        turn = wrap(a.pole_pa - images[i].view.pole_pa)
        return f.copy(r=f.r / a.diam_eq * images[i].view.diam_eq, north=wrap(f.north + (-turn if f.mirror else turn)))

    rest = list(only)
    if same_camera and lead is None:
        while lead is None and rest:                         # the first one that works sets scale and turn
            i = rest.pop(0)
            e = one(i, None)
            tick()
            if e is None:
                lead = i
            else:
                out["errors"][i] = e
        if lead is not None:
            a = images[lead]
            orient(lead)
            # which way round: the features of a second image, 5 to 60 degrees of turn away, tell
            rate = abs(float(G.spin_rate(a.view.key, a.view.body.spins[-1], 0.0)))
            turns = [(abs(abs(rate * (images[i].view.d_emit - a.view.d_emit)) - 25.0), i) for i in rest]
            near = [t for t in turns if t[0] <= 35.0]
            if near and out["surface"] is None:
                i = min(near)[1]
                if one(i, as_seen(i)) is None:
                    w = which_way_up([a, images[i]])
                    if w is not None and w[0]:
                        out["flipped"] = True
                        for m in (lead, i):
                            f = images[m].frame
                            one(m, f.copy(north=wrap(f.north + 180.0)))
                    rest.remove(i)
                    tick()

    def from_lead(i):
        f = None if lead is None else images[lead].frame
        e = one(i, None if f is None else as_seen(i))
        if e is None:
            orient(i, try_mirror=f is None and not fixed_mirror)
        return e

    for i, e in each(from_lead, rest).items():
        if e is not None:
            out["errors"][i] = e
    ok = [i for i in range(n) if images[i].frame is not None and i not in out["errors"]]
    new = [i for i in only if i in ok]
    if not new:
        return out
    first = lead if lead in new else new[0]
    if same_camera and len(ok) > 1:
        sc = combine_rms_scale([images[i] for i in ok])
        for i in new:
            r = sc * images[i].view.diam_eq
            if abs(images[i].frame.r / r - 1.0) < 0.04:
                images[i].frame.r = r
    if align and same_camera and len(ok) > 1:
        ref = next((i for i in ok if i not in new), first)
        for i, (f1, _s0, s1) in each(lambda i: match_to_reference(images[ref], images[i]),
                                     [i for i in new if i != ref]).items():
            images[i].frame = f1
            out["matches"][i] = s1
    if progress is not None:
        progress(1.0)
    return out


# ---------------------------------------------------------------------------
# sets of filters
# ---------------------------------------------------------------------------

def by_channel(images: list, one: bool = False) -> dict:
    """{channel: [images]}; one=True puts everything, as luminance, under "L"."""
    groups = {}
    for im in images:
        ch = "L" if one else ("RGB" if im.image.ndim == 3 else ("L" if im.channel == "RGB" else im.channel))
        if one and im.image.ndim == 3:
            im = PlanetImage(luminance(im.image), im.view, im.frame, ch, im.name, im.k, im.weight, im.north_sigma)
        groups.setdefault(ch, []).append(im)
    return groups


def derotate_set(images: list, when, frame: DiskFrame, shape, *, site=None, spin=None, color: str = "auto",
                 progress=None, cancel=None) -> list:
    """Turn a set of images to one instant and average them by channel.
    color: "auto" (a colour picture when R, G and B are all there, with L as
    its brightness if there is one, otherwise one picture per channel),
    "channels" (one per channel) or "all" (everything into one mono picture).
    -> [(channel name, image, number of images)]"""
    view = G.planet_view(images[0].view.key, when, site)
    groups = by_channel(images, color == "all")
    names = list(groups)
    res = {}
    for j, ch in enumerate(names):
        g = groups[ch]
        pr = None if progress is None else (lambda f, j=j: progress((j + f) / len(names)))
        res[ch] = combine(g, view, frame, shape, spin=spin, progress=pr, cancel=cancel)
    cnt = {ch: len(groups[ch]) for ch in names}
    if color == "auto" and all(c in res for c in "RGB"):
        rgb = np.dstack([res.pop(c) for c in "RGB"])
        nn = sum(cnt[c] for c in "RGB")
        nm = "RGB"
        if "L" in res:
            rgb = put_luminance(rgb, res.pop("L"), view, frame)
            nn += cnt["L"]
            nm = "LRGB"
        return [(nm, rgb, nn)] + [(c, a, cnt[c]) for c, a in res.items()]
    return [(c, a, cnt[c]) for c, a in res.items()]


def put_luminance(rgb, lum, view: PlanetView, frame: DiskFrame) -> np.ndarray:
    """Give a colour picture the brightness of a luminance picture: one factor
    for the three channels of a pixel, so the colours stay."""
    y = luminance(rgb)
    a = _disk_level(PlanetImage(y, view, frame))[0] / _disk_level(PlanetImage(lum, view, frame))[0]
    floor = 0.02 * float(np.percentile(y, 99.5)) + 1e-9
    f = (lum * float(a) + floor) / (y + floor)
    return (rgb * np.clip(f, 0.0, 4.0)[..., None]).astype(np.float32)


# ---------------------------------------------------------------------------
# a drawing of the planet
# ---------------------------------------------------------------------------

_TINT = {"mercury": (0.62, 0.60, 0.58), "venus": (0.93, 0.89, 0.78), "mars": (0.95, 0.66, 0.44),
         "jupiter": (0.87, 0.80, 0.70), "saturn": (0.90, 0.82, 0.63), "uranus": (0.67, 0.86, 0.89),
         "neptune": (0.46, 0.60, 0.93), "sun": (1.0, 0.86, 0.50), "moon": (0.72, 0.72, 0.70)}


def draw_planet(view: PlanetView, frame: DiskFrame, shape, ss: int = 2) -> np.ndarray:
    """The planet as it is lit and tilted at that moment, RGB 0..1: a plain
    globe in its usual colour (Mars with its real surface), with Saturn's rings
    and the shadow the globe throws on them."""
    H, W = int(shape[0]), int(shape[1])
    yy, xx = np.mgrid[0:H * ss, 0:W * ss].astype(np.float64)
    x, y = (xx + 0.5) / ss - 0.5, (yy + 0.5) / ss - 0.5
    cam = DiskCamera(view, frame)
    P = cam.surface(x, y)
    on = np.isfinite(P[..., 0])
    Pz = np.where(on[..., None], P, 1.0)
    mu, mu0 = cam.mu(Pz)
    k = 0.95 if view.key in ("jupiter", "saturn", "uranus", "neptune", "sun") else 0.72
    v = np.where(on, limb_law(mu, mu0, k), 0.0)
    tex = surface_texture(view.key)
    if tex is not None:
        c, _g = G.latitudes(Pz, view.body.q)
        lon, _g = G.lonlat(view, Pz, view.body.systems[0])
        v = v * np.clip(sample_texture(tex, lon if view.body.east_positive else -lon, c) / 0.30, 0.0, 1.15)
    rgb = v[..., None] * np.array(_TINT[view.key])
    if view.body.rings:
        rad, front = cam.ring_plane(x, y)
        br = np.zeros_like(rad)
        for nm, b in (("C", 0.10), ("B", 0.92), ("A", 0.66)):
            a0, a1 = G.RINGS[nm]
            br = np.where((rad >= a0) & (rad < a1), b, br)
        br[(rad > 2.214) & (rad < 2.219)] *= 0.4                # Encke gap
        # the globe's shadow on the rings: the line toward the Sun meets the globe
        a, b = cam._plane(x, y)
        dr = cam.d + a[..., None] * cam.right + b[..., None] * cam.up
        with np.errstate(divide="ignore", invalid="ignore"):
            R = cam.O + (-cam.O[2] / dr[..., 2])[..., None] * dr
        R = np.where(br[..., None] > 0, R, 10.0)
        iz = np.array([1.0, 1.0, 1.0 / view.body.q])
        u = cam.S * iz
        u = u / np.linalg.norm(u)
        p = R * iz
        al = p @ u
        dark = (np.sum(p * p, -1) - al * al < 1.0) & (al < 0)
        if view.sub_lat_c * view.sun_lat_c < 0:                  # seen from the unlit side
            br = br * 0.18
        br = np.where(dark, 0.0, br)
        ring = (rad >= G.RING_IN) & (rad < G.RING_OUT) & (~on | front) & (br > 0.02)
        rgb = np.where(ring[..., None], br[..., None] * np.array([0.92, 0.86, 0.74]), rgb)
    return cv2.resize(np.clip(rgb, 0, 1).astype(np.float32), (W, H), interpolation=cv2.INTER_AREA)


# ---------------------------------------------------------------------------
# maps
# ---------------------------------------------------------------------------

PROJECTIONS = ("cylindrical", "mercator", "sinusoidal", "mollweide", "hammer", "globe", "north_polar", "south_polar")


@dataclass
class MapSpec:
    projection: str = "cylindrical"
    width: int = 1440                     # pixels
    center_lon: float = 180.0             # longitude in the middle
    center_lat: float = 0.0               # globe only
    polar_edge: float = 30.0              # latitude at the rim of a polar map
    lat_limit: float = 75.0               # Mercator only
    graphic: bool = True                  # planetographic latitudes on the axis (else planetocentric)
    south_up: bool = False
    system: str = ""
    east_positive: bool = False

    def size(self) -> tuple:
        """(W, H) in pixels."""
        W = max(64, int(self.width))
        x1, y1 = self._extent()
        return W, max(32, int(round(W * y1 / x1)))

    def _extent(self):
        p = self.projection
        if p == "cylindrical":
            return 180.0, 90.0
        if p == "mercator":
            return math.pi, math.log(math.tan(math.pi / 4 + math.radians(self.lat_limit) / 2))
        if p == "sinusoidal":
            return 180.0, 90.0
        if p in ("mollweide", "hammer"):
            return 2 * math.sqrt(2.0), math.sqrt(2.0)
        return 1.0, 1.0

    # dlon: degrees east of the centre (to the right when north is up); lat on the axis scale
    def forward(self, dlon, lat):
        """-> pixel x, y (nan where the projection cannot show the point)"""
        W, H = self.size()
        X1, Y1 = self._extent()
        dlon = np.asarray(dlon, np.float64)
        lat = np.asarray(lat, np.float64)
        lo, la = np.radians(dlon), np.radians(lat)
        p = self.projection
        with np.errstate(invalid="ignore", divide="ignore"):
            if p == "cylindrical":
                X, Y = dlon, lat
            elif p == "mercator":
                Y = np.log(np.tan(np.pi / 4 + np.radians(np.clip(lat, -89.9, 89.9)) / 2))
                X, Y = lo, np.where(np.abs(lat) <= self.lat_limit + 1e-9, Y, np.nan)
            elif p == "sinusoidal":
                X, Y = dlon * np.cos(la), lat
            elif p == "mollweide":
                th = la.copy() if isinstance(la, np.ndarray) else np.array(la)
                th = np.array(np.broadcast_to(th, np.broadcast(lo, la).shape), np.float64)
                tgt = np.pi * np.sin(np.broadcast_to(la, th.shape))
                for _ in range(30):
                    dd = (2 * th + np.sin(2 * th) - tgt) / np.maximum(2 + 2 * np.cos(2 * th), 1e-9)
                    th = np.clip(th - dd, -np.pi / 2, np.pi / 2)
                X, Y = 2 * math.sqrt(2) / np.pi * lo * np.cos(th), math.sqrt(2) * np.sin(th)
            elif p == "hammer":
                z = np.sqrt(1 + np.cos(la) * np.cos(lo / 2))
                X, Y = 2 * math.sqrt(2) * np.cos(la) * np.sin(lo / 2) / z, math.sqrt(2) * np.sin(la) / z
            elif p == "globe":
                l0 = math.radians(self.center_lat)
                c = math.sin(l0) * np.sin(la) + math.cos(l0) * np.cos(la) * np.cos(lo)
                X = np.where(c >= 0, np.cos(la) * np.sin(lo), np.nan)
                Y = np.where(c >= 0, math.cos(l0) * np.sin(la) - math.sin(l0) * np.cos(la) * np.cos(lo), np.nan)
            else:
                n = p == "north_polar"
                r = (90.0 - (lat if n else -lat)) / (90.0 - self.polar_edge)
                r = np.where(r <= 1.0 + 1e-9, r, np.nan)
                # the centre longitude points down for the north pole, up for the south
                X, Y = r * np.sin(lo), (-r if n else r) * np.cos(lo)
        s = -1.0 if self.south_up else 1.0
        return (W - 1) / 2.0 * (1 + s * X / X1), (H - 1) / 2.0 * (1 - s * Y / Y1)

    def inverse(self, x, y):
        """Pixels -> dlon (deg east of centre), lat; nan outside the map."""
        W, H = self.size()
        X1, Y1 = self._extent()
        s = -1.0 if self.south_up else 1.0
        X = s * (np.asarray(x, np.float64) / ((W - 1) / 2.0) - 1.0) * X1
        Y = -s * (np.asarray(y, np.float64) / ((H - 1) / 2.0) - 1.0) * Y1
        p = self.projection
        with np.errstate(invalid="ignore", divide="ignore"):
            if p == "cylindrical":
                lo, la = X, Y
            elif p == "mercator":
                lo, la = np.degrees(X), np.degrees(2 * np.arctan(np.exp(Y)) - np.pi / 2)
            elif p == "sinusoidal":
                la = Y
                lo = X / np.maximum(np.cos(np.radians(la)), 1e-9)
            elif p == "mollweide":
                th = np.arcsin(np.where(np.abs(Y) <= math.sqrt(2), Y / math.sqrt(2), np.nan))
                la = np.degrees(np.arcsin((2 * th + np.sin(2 * th)) / np.pi))
                lo = np.degrees(np.pi * X / (2 * math.sqrt(2) * np.maximum(np.cos(th), 1e-9)))
            elif p == "hammer":
                in_ = (X / (2 * math.sqrt(2))) ** 2 + (Y / math.sqrt(2)) ** 2 <= 1.0
                z = np.sqrt(np.where(in_, 1 - (X / 4) ** 2 - (Y / 2) ** 2, np.nan))
                lo = np.degrees(2 * np.arctan2(z * X, 2 * (2 * z * z - 1)))
                la = np.degrees(np.arcsin(np.clip(z * Y, -1, 1)))
            elif p == "globe":
                r2 = X * X + Y * Y
                Z = np.sqrt(np.where(r2 <= 1.0, 1 - r2, np.nan))
                l0 = math.radians(self.center_lat)
                la = np.degrees(np.arcsin(np.clip(Y * math.cos(l0) + Z * math.sin(l0), -1, 1)))
                lo = np.degrees(np.arctan2(X, Z * math.cos(l0) - Y * math.sin(l0)))
            else:
                n = p == "north_polar"
                r = np.hypot(X, Y)
                la = 90.0 - np.where(r <= 1.0, r, np.nan) * (90.0 - self.polar_edge)
                la = la if n else -la
                lo = np.degrees(np.arctan2(X, -Y if n else Y))
        bad = ~(np.abs(lo) <= 180.0 + 1e-6) | ~(np.abs(la) <= 90.0 + 1e-6)
        return np.where(bad, np.nan, lo), np.where(bad, np.nan, la)

    def lon(self, dlon):
        return (self.center_lon + (dlon if self.east_positive else -np.asarray(dlon))) % 360.0

    def dlon(self, lon):
        d = (np.asarray(lon, np.float64) - self.center_lon + 180.0) % 360.0 - 180.0
        return d if self.east_positive else -d

    def to_graphic(self, lat, q):
        return lat if self.graphic else G.centric_to_graphic(lat, q)

    def from_graphic(self, lat, q):
        return lat if self.graphic else G.graphic_to_centric(lat, q)


def make_map(images: list, spec: MapSpec, *, follow_clouds: bool = True, epoch: Optional[_dt.datetime] = None,
             flatten: bool = True, reference: int = 0, min_mu: float = 0.18, progress=None, cancel=None) -> tuple:
    """Unroll images into one map. -> (map float32, coverage weight float32)

    Each image contributes most where the planet faced it. follow_clouds places
    each latitude where its own rotation puts it at `epoch` (default: the mean
    time), otherwise everything turns with the map's longitude system. flatten
    removes the limb darkening."""
    body = images[0].view.body
    W, H = spec.size()
    ref = images[reference]
    lev0 = _disk_level(ref)
    gains = [lev0 / _disk_level(i) for i in images]
    color = ref.image.ndim == 3
    if epoch is None:
        t = [i.utc.timestamp() if i.utc.tzinfo else (i.utc - _dt.datetime(1970, 1, 1)).total_seconds() for i in images]
        epoch = _dt.datetime(1970, 1, 1) + _dt.timedelta(seconds=float(np.mean(t)))
    ev = G.planet_view(body.key, epoch)
    spin = body.spins[0] if follow_clouds and body.spins[0] == "belts" else None
    out = np.zeros((H, W) + ((ref.image.shape[2],) if color else ()), np.float32)
    cov = np.zeros((H, W), np.float32)
    rows = max(8, int(5e4 // W))

    def band(y0):
        if cancel is not None and cancel():
            raise Cancelled()
        y1 = min(H, y0 + rows)
        yy, xx = np.mgrid[y0:y1, 0:W]
        dl, la = spec.inverse(xx, yy)
        good = np.isfinite(dl) & np.isfinite(la)
        lg = spec.to_graphic(np.where(good, la, 0.0), body.q)
        lon = spec.lon(np.where(good, dl, 0.0))
        acc = np.zeros((y1 - y0, W) + ((ref.image.shape[2],) if color else ()), np.float32)
        sw = np.zeros((y1 - y0, W), np.float32)
        a0 = G.angle_of_lon(ev, spec.system, lon)
        for im, g in zip(images, gains):
            if spin is not None:
                ang = a0 + G.spin_rate(body.key, spin, lg) * (im.view.d_emit - ev.d_emit)
            else:
                ang = G.angle_of_lon(im.view, spec.system, lon)
            P = G.surface_points(lg, ang, body.q)
            cam = DiskCamera(im.view, im.frame)
            x, y, mu, mu0 = _look(cam, P)
            vis = good & (mu > min_mu) & (mu0 > 0.08)
            if not vis.any():
                continue
            h, w = im.image.shape[:2]
            vis &= (x >= 0) & (x <= w - 1) & (y >= 0) & (y <= h - 1)
            if body.rings:
                rad, front = cam.ring_plane(np.where(vis, x, 0), np.where(vis, y, 0))
                vis &= ~(front & (rad < G.RING_OUT) & (rad > G.RINGS["B"][0]))
            v = sample(im.image, np.where(vis, x, -9), np.where(vis, y, -9), _smooth(mu, min_mu, 0.45))
            wt = (np.where(vis, np.clip(mu, 0, 1) ** 2 * _smooth(mu, min_mu, min_mu + 0.17)
                           * _smooth(mu0, 0.08, 0.3), 0.0) * im.weight + 1e-6 * vis).astype(np.float32)
            gl = g.astype(np.float32)
            f = (1.0 / np.maximum(limb_law(mu, mu0, im.k), 0.15)).astype(np.float32) if flatten else np.ones_like(wt)
            acc += v * (wt * f)[..., None] * gl if color else v * wt * f * gl[0]
            sw += wt
        s = np.maximum(sw, 1e-12)
        out[y0:y1] = acc / (s[..., None] if color else s)
        cov[y0:y1] = sw
        return y1 - y0

    with _Cv1(), _pool() as p:
        done = 0
        for n in p.map(band, range(0, H, rows)):
            done += n
            if progress is not None:
                progress(done / H)
    m = cov > 0
    out = np.maximum(out, 0.0)
    out = np.where(m[..., None] if color else m, np.maximum(out, 1e-6), 0.0).astype(np.float32)   # 0.0 = not covered
    return out, cov


def make_map_set(images: list, spec: MapSpec, *, progress=None, cancel=None, **kw) -> tuple:
    """make_map for a set of filters: a colour map when there are colour images
    or R, G and B, otherwise the channel with the most images.
    -> (map, coverage, channel name, number of images)"""
    g = by_channel(images)
    if "epoch" not in kw or kw["epoch"] is None:
        t0 = min(i.utc for i in images)
        kw["epoch"] = t0 + _dt.timedelta(seconds=float(np.mean([(i.utc - t0).total_seconds() for i in images])))
    if "RGB" not in g and all(c in g for c in "RGB"):
        parts = []
        for j, c in enumerate("RGB"):
            pr = None if progress is None else (lambda f, j=j: progress((j + f) / 3.0))
            parts.append(make_map(g[c], spec, progress=pr, cancel=cancel, **kw))
        cov = np.minimum(np.minimum(parts[0][1], parts[1][1]), parts[2][1])
        m = np.dstack([p[0] for p in parts])
        m[cov <= 0] = 0.0
        return m, cov, "RGB", sum(len(g[c]) for c in "RGB")
    c = "RGB" if "RGB" in g else max(g, key=lambda k: len(g[k]))
    m, cov = make_map(g[c], spec, progress=progress, cancel=cancel, **kw)
    return m, cov, c, len(g[c])


def graticule(spec: MapSpec, body, step_lon: float = 30.0, step_lat: float = 15.0) -> tuple:
    """Grid lines and labels for a map. -> ([(x, y)], [(x, y, text, kind)])
    kind: "lon" or "lat"."""
    lines, labels = [], []
    W, H = spec.size()
    t = np.linspace(-180, 180, 361)
    lim = spec.lat_limit if spec.projection == "mercator" else 90.0
    lats = np.arange(-90 + step_lat, 90 - 1e-6, step_lat)
    polar = spec.projection.endswith("polar")
    if polar:
        n = spec.projection == "north_polar"
        lats = np.array([a for a in np.arange(-90, 90.01, step_lat)
                         if (a > spec.polar_edge - 1e-6 and a < 90) and True]) * (1 if n else -1)
    for a in lats:
        if abs(a) > lim:
            continue
        x, y = spec.forward(t, np.full_like(t, a))
        lines.append((x, y))
        lx = spec.forward(np.array([45.0 if polar else -180.0]), np.array([a]))
        if spec.projection == "globe":
            ok = np.isfinite(x)
            if not ok.any():
                continue
            j = np.nonzero(ok)[0][0]
            lx = (x[j:j + 1], y[j:j + 1])
        labels.append((float(lx[0][0]), float(lx[1][0]), _lat_text(a), "lat"))
    la = np.linspace(-90, 90, 181)
    if polar:
        la = np.linspace(spec.polar_edge, 90, 91) * (1 if spec.projection == "north_polar" else -1)
    for L in np.arange(0, 360, step_lon):
        d = float(spec.dlon(L))
        for dd in ((d, -d) if abs(abs(d) - 180) < 1e-6 else (d,)):
            x, y = spec.forward(np.full_like(la, dd), la)
            lines.append((x, y))
            if polar:
                lx, ly = spec.forward(np.array([dd]), np.array([spec.polar_edge * (1 if spec.projection == "north_polar"
                                                                                   else -1)]))
            elif spec.projection in ("cylindrical", "mercator"):
                lx, ly = spec.forward(np.array([dd]), np.array([(lim if spec.south_up else -lim)]))
            else:
                # along the equator, away from the edge where the latitudes stand
                if abs(dd) > (72 if spec.projection == "globe" else 168):
                    continue
                lx, ly = spec.forward(np.array([dd]), np.array([0.0]))
            if np.isfinite(lx[0]) and abs(L % max(30.0, step_lon)) < 1e-6:      # closer ones would run together
                labels.append((float(lx[0]), float(ly[0]), "%d°" % round(L), "lon"))
    return lines, labels


def rim(spec: MapSpec) -> list:
    """The outer edge of a map that is not a rectangle."""
    W, H = spec.size()
    t = np.linspace(0, 2 * np.pi, 361)
    if spec.projection in ("globe", "north_polar", "south_polar", "mollweide", "hammer"):
        return [((W - 1) / 2 * (1 + np.cos(t)), (H - 1) / 2 * (1 + np.sin(t)))]
    if spec.projection in ("cylindrical", "mercator"):
        return [(np.array([0, W - 1, W - 1, 0, 0.0]), np.array([0, 0, H - 1, H - 1, 0.0]))]
    la = np.linspace(-90, 90, 181)
    return [spec.forward(np.full_like(la, -180.0), la), spec.forward(np.full_like(la, 180.0), la)]


def label_side(spec: MapSpec, x, y, kind) -> tuple:
    """Where a grid label goes: (dx, dy), each -1, 0 or 1 or between, from its
    point towards the free side of the map. y grows downwards."""
    W, H = spec.size()
    polar = spec.projection.endswith("polar")
    if kind == "lon" and polar:
        dx, dy = x - (W - 1) / 2, y - (H - 1) / 2
        n = max(1e-6, math.hypot(dx, dy))
        return dx / n, dy / n
    if kind == "lon" and spec.projection in ("cylindrical", "mercator"):
        return 0.0, 1.0
    if kind == "lat" and not polar:
        return (-1.0 if x < W / 2 else 1.0), 0.0
    return 0.0, 0.0


def _lat_text(a):
    a = round(float(a), 1)
    t = "%g°" % abs(a)
    return t if a == 0 else t + (" N" if a > 0 else " S")


# ---------------------------------------------------------------------------
# the globe: a map wrapped around the planet again, seen from any side
# ---------------------------------------------------------------------------

class GlobeView:
    """A planet turned to any side and seen from far away, for DiskCamera and
    everything that works with one: stands in for a PlanetView. lon and lat
    (planetographic) are the point in the middle of the disk."""
    phase = 0.0
    DIST = 400.0                          # equatorial radii

    def __init__(self, body, system: str, lon: float, lat: float):
        self.body, self.key, self.system = body, body.key, system
        self.W = {system: 0.0}
        self.cm = {system: float(lon) % 360.0}
        la = math.radians(float(np.clip(G.graphic_to_centric(lat, body.q), -89.9, 89.9)))
        a = math.radians(lon if body.east_positive else -lon)
        self.S = np.array([math.cos(la) * math.cos(a), math.cos(la) * math.sin(a), math.sin(la)])
        self.O = self.S * self.DIST       # lit from where it is seen


@dataclass
class Globe:
    """What the globe is covered with."""
    body: object
    system: str
    east: np.ndarray                      # (H, W + 2, 3) from -180 to 180 degrees east, first and last column repeated
    seen: np.ndarray                      # the same size: 1 where an image covered it, fading out at the edge
    ring: Optional[np.ndarray]            # (n, 4): colour and opacity from RING_IN to RING_OUT
    top: float                            # the value shown as white
    channel: str
    number: int
    epoch: _dt.datetime
    images: list


def ring_profile(images: list, n: int = 320) -> Optional[np.ndarray]:
    """Brightness of Saturn's rings by radius, (n, channels): the median along
    the two ends, where the rings are seen widest. None when they are closed."""
    rad = np.linspace(G.RING_IN, G.RING_OUT, n)
    lev0 = _disk_level(images[0])
    got = []
    for im in images:
        cam = DiskCamera(im.view, im.frame)
        if abs(im.view.sub_lat_c) < 2.0:
            continue
        mid = math.atan2(cam.O[1], cam.O[0])
        t = mid + np.radians(np.concatenate([np.arange(68, 113, 1.5), np.arange(-112, -67, 1.5)]))
        R, T = np.meshgrid(rad, t)
        x, y, _z = cam.project(np.stack([R * np.cos(T), R * np.sin(T), np.zeros_like(R)], -1))
        h, w = im.image.shape[:2]
        ok = (x >= 0) & (x <= w - 1) & (y >= 0) & (y <= h - 1)
        if ok.mean() < 0.5:
            continue
        v = sample(im.image, x, y).reshape(len(t), n, -1).astype(np.float64) * (lev0 / _disk_level(im))
        v[~ok] = np.nan
        got.append(np.nanmedian(v, axis=0))
    return np.nan_to_num(np.median(got, axis=0)) if got else None


def make_globe(images: list, system: str, *, follow_clouds: bool = True, progress=None, cancel=None) -> Globe:
    """Wrap a set of images around the planet."""
    body = images[0].view.body
    g = by_channel(images)
    used = [g[c] for c in "RGB"] if "RGB" not in g and all(c in g for c in "RGB") else \
        [g["RGB"] if "RGB" in g else max(g.values(), key=len)]
    r = max(i.frame.r for u in used for i in u)
    spec = MapSpec(width=int(np.clip(round(r * 2 * math.pi * 1.5 / 8) * 8, 1080, 4096)), center_lon=0.0, system=system,
                   east_positive=body.east_positive)
    t0 = min(i.utc for i in images)
    epoch = t0 + _dt.timedelta(seconds=float(np.mean([(i.utc - t0).total_seconds() for i in images])))
    m, cov, ch, n = make_map_set(images, spec, follow_clouds=follow_clouds, epoch=epoch, min_mu=0.08, progress=progress,
                                 cancel=cancel)            # closer to the limb than a map: the disk is filled to its edge
    if m.ndim == 2:
        m = np.repeat(m[..., None], 3, axis=2)
    on = (cov > 0).astype(np.uint8)
    # the last degrees before the edge of what was seen fade out. Wrapped, so
    # that 180 degrees is no edge
    k = max(2, m.shape[1] // 240)
    w = np.hstack([on[:, -3 * k:], on, on[:, :3 * k]])
    w = cv2.copyMakeBorder(w, 3 * k, 3 * k, 0, 0, cv2.BORDER_REPLICATE)
    near = cv2.distanceTransform(w, cv2.DIST_L2, 5)[3 * k:-3 * k, 3 * k:-3 * k]
    seen = _smooth(near, 0.0, 2.0 * k).astype(np.float32)
    v = m[near > 8 * k] if (near > 8 * k).any() else m[on > 0]       # not from the blurred edge
    top = float(np.percentile(v[:: max(1, len(v) // 200000)], 99.9)) if len(v) else 1.0
    ring = None
    if body.rings:
        pr = [ring_profile(u) for u in used]
        if all(p is not None for p in pr):
            pr = np.hstack(pr) if len(pr) > 1 else pr[0]
            pr = np.repeat(pr, 3, axis=1) if pr.shape[1] == 1 else pr[:, :3]
            rad = np.linspace(G.RING_IN, G.RING_OUT, len(pr))
            a = np.zeros(len(pr))
            for nm, o in (("C", 0.25), ("B", 1.0), ("Cassini", 0.35), ("A", 0.9)):
                a[(rad >= G.RINGS[nm][0]) & (rad <= G.RINGS[nm][1])] = o
            a = np.convolve(np.pad(a, 3, mode="edge"), np.ones(7) / 7.0, "valid")
            ring = np.ascontiguousarray(np.hstack([np.maximum(pr, 0.0), a[:, None]]), np.float32)
            top = max(top, float(np.percentile(pr, 99.0)))
    wrap = lambda a: np.ascontiguousarray(np.concatenate([a[:, -1:], a, a[:, :1]], axis=1), np.float32)
    return Globe(body, system, wrap(m * seen[..., None]), wrap(seen), ring, max(top, 1e-9), ch, n, epoch, list(images))


@njit(cache=True, nogil=True)
def _globe_rows(y0, y1, xo, yo, step, cx, cy, O, d, right, up, k, m, R, N, q, rpx, tex, seen, ring, has_ring, r_in, r_out,
                shade, unseen, out):
    """Rows y0..y1 of the picture. Each pixel is a ray: the globe, then the
    rings in front of it or behind it. The limb is smoothed over one pixel."""
    H, W = tex.shape[0], tex.shape[1] - 2
    iq = 1.0 / q
    ox, oy, oz = O[0], O[1], O[2] * iq
    oo = ox * ox + oy * oy + oz * oz
    nr = ring.shape[0]
    for j in range(y0, y1):
        for i in range(out.shape[1]):
            dx, dy = xo + i * step - cx, yo + j * step - cy
            a = (dx * R[0] + dy * R[1]) * m / k
            b = (dx * N[0] + dy * N[1]) / k
            vx = d[0] + a * right[0] + b * up[0]
            vy = d[1] + a * right[1] + b * up[1]
            vz = d[2] + a * right[2] + b * up[2]
            uz = vz * iq
            A = vx * vx + vy * vy + uz * uz
            B = vx * ox + vy * oy + uz * oz
            far = math.sqrt(max(0.0, oo - B * B / A))        # nearest the ray comes to the centre; 1 at the limb
            cover = min(1.0, max(0.0, (1.0 - far) * rpx / step + 0.5))
            c0 = c1 = c2 = 0.0
            tg = -B / A
            if cover > 0.0:
                disc = B * B - A * (oo - 1.0)
                if disc > 0.0:
                    tg = (-B - math.sqrt(disc)) / A
                X, Y, Z = ox + tg * vx, oy + tg * vy, oz + tg * uz          # on the unit sphere
                n = math.sqrt(X * X + Y * Y + Z * Z)
                X, Y, Z = X / n, Y / n, Z / n
                lat = math.atan2(Z, q * math.sqrt(X * X + Y * Y)) * 57.29577951308232
                lon = math.atan2(Y, X) * 57.29577951308232
                u = (lon + 180.0) / 360.0 * (W - 1) + 1.0
                v = (90.0 - lat) / 180.0 * (H - 1)
                iu, iv = int(u), int(v)
                iu, iv = min(max(iu, 0), W), min(max(iv, 0), H - 2)
                fu, fv = u - iu, min(max(v - iv, 0.0), 1.0)
                w0, w1, w2, w3 = (1 - fu) * (1 - fv), fu * (1 - fv), (1 - fu) * fv, fu * fv
                s = w0 * seen[iv, iu] + w1 * seen[iv, iu + 1] + w2 * seen[iv + 1, iu] + w3 * seen[iv + 1, iu + 1]
                f = 1.0
                if shade > 0.0:
                    nz = Z * iq
                    mu = -(X * vx + Y * vy + nz * vz) / math.sqrt((X * X + Y * Y + nz * nz) * (vx * vx + vy * vy + vz * vz))
                    f = max(mu, 0.02) ** shade
                f *= cover
                c0 = f * (w0 * tex[iv, iu, 0] + w1 * tex[iv, iu + 1, 0] + w2 * tex[iv + 1, iu, 0]
                          + w3 * tex[iv + 1, iu + 1, 0] + (1.0 - s) * unseen)
                c1 = f * (w0 * tex[iv, iu, 1] + w1 * tex[iv, iu + 1, 1] + w2 * tex[iv + 1, iu, 1]
                          + w3 * tex[iv + 1, iu + 1, 1] + (1.0 - s) * unseen)
                c2 = f * (w0 * tex[iv, iu, 2] + w1 * tex[iv, iu + 1, 2] + w2 * tex[iv + 1, iu, 2]
                          + w3 * tex[iv + 1, iu + 1, 2] + (1.0 - s) * unseen)
            if has_ring and abs(vz) > 1e-9:
                tr = -O[2] / vz
                X, Y = ox + tr * vx, oy + tr * vy
                g = (math.sqrt(X * X + Y * Y) - r_in) / (r_out - r_in) * (nr - 1)
                if 0.0 <= g <= nr - 1:
                    ig = min(int(g), nr - 2)
                    fg = g - ig
                    al = (1 - fg) * ring[ig, 3] + fg * ring[ig + 1, 3]
                    if tr > tg:
                        al *= 1.0 - cover                    # behind the globe
                    for c in range(3):
                        v = (1 - fg) * ring[ig, c] + fg * ring[ig + 1, c]
                        if c == 0:
                            c0 = c0 * (1 - al) + v * al
                        elif c == 1:
                            c1 = c1 * (1 - al) + v * al
                        else:
                            c2 = c2 * (1 - al) + v * al
            out[j, i, 0], out[j, i, 1], out[j, i, 2] = c0, c1, c2


def draw_globe(gl: Globe, view: GlobeView, frame: DiskFrame, shape: tuple, *, origin=(0.0, 0.0), step: float = 1.0,
               shade: bool = True, unseen: float = 0.07, pool=None) -> np.ndarray:
    """(H, W, 3) float32 in the units of the images. origin: where the centre
    of the first pixel is in the frame's coordinates; step: pixel size there.
    unseen: how bright the sides no image showed are, as a part of white."""
    H, W = int(shape[0]), int(shape[1])
    cam = DiskCamera(view, frame)
    out = np.empty((H, W, 3), np.float32)
    c = np.ascontiguousarray
    ring = gl.ring if gl.ring is not None else np.zeros((2, 4), np.float32)
    a = (float(origin[0]), float(origin[1]), float(step), float(frame.cx), float(frame.cy), c(cam.O), c(cam.d),
         c(cam.right), c(cam.up), float(cam.k), float(cam.m), np.array(cam._R), np.array(cam._N), float(gl.body.q),
         float(frame.r), gl.east, gl.seen, ring, gl.ring is not None, float(G.RING_IN), float(G.RING_OUT),
         0.55 if shade else 0.0, float(unseen * gl.top), out)
    if pool is None:
        _globe_rows(0, H, *a)
    else:
        n = max(16, H // 24)
        list(pool.map(lambda y: _globe_rows(y, min(H, y + n), *a), range(0, H, n)))
    return out


def to_screen(a: np.ndarray, top: float) -> np.ndarray:
    """8 bits, with `top` as white."""
    return cv2.convertScaleAbs(a, alpha=255.0 / top).reshape(a.shape)


def grid(view, frame: DiskFrame, step: float, system: str, name_step: float = 30.0) -> tuple:
    """Longitude and latitude lines every `step` degrees on the side that is
    seen. -> ([(x, y)], [(x, y, text, kind)]); kind "lon": a name on the
    equator, "lat": a name at the edge of the disk, for its outer side."""
    if not step or step <= 0:
        return [], []
    cam = DiskCamera(view, frame)
    q = view.body.q
    lats = np.arange(-90.0 + step, 90.0 - 1e-6, step)
    lons = np.arange(0.0, 360.0 - 1e-6, step)
    t = np.linspace(0.0, 360.0, 181)
    la = np.linspace(-90.0, 90.0, 91)
    mid = math.degrees(math.atan2(cam.O[1], cam.O[0]))
    A, T = np.meshgrid(lats, mid + 180.0 + t, indexing="ij")         # cut where nobody sees it
    L, B = np.meshgrid(G.angle_of_lon(view, system, lons), la, indexing="ij")
    lines, names = [], []
    for LA, AN, at in ((A, T, lats), (B, L, None)):
        P = G.surface_points(LA, AN, q)
        x, y, _z = cam.project(P)
        ok = cam.visible(P)
        x, y = np.where(ok, x, np.nan), np.where(ok, y, np.nan)
        for i in range(len(x)):
            if ok[i].any():
                lines.append((x[i], y[i]))
                if at is not None and abs(at[i]) > 1e-6 and abs(at[i] / name_step - round(at[i] / name_step)) < 1e-6:
                    j = np.nonzero(ok[i])[0]
                    j = j[0] if x[i][j[0]] <= x[i][j[-1]] else j[-1]          # the end on the left
                    names.append((float(x[i][j]), float(y[i][j]), _lat_text(at[i]), "lat"))
    for a in np.arange(0.0, 360.0 - 1e-6, name_step):
        P = G.surface_points(0.0, float(G.angle_of_lon(view, system, a)), q)
        x, y, _z = cam.project(P)
        if bool(cam.visible(P)) and math.hypot(x - frame.cx, y - frame.cy) < 0.93 * frame.r:
            names.append((float(x), float(y), "%d°" % round(a), "lon"))
    return lines, names


def latitude_profile(im: PlanetImage, half_width: float = 30.0, step: float = 0.5) -> tuple:
    """Mean brightness against planetographic latitude within half_width
    degrees of the central meridian, limb darkening removed.
    -> (latitudes, values (N,) or (N, C)), nan where nothing is seen"""
    body = im.view.body
    lat = np.arange(-90 + step / 2, 90, step)
    cam = DiskCamera(im.view, im.frame)
    a0 = math.degrees(math.atan2(cam.O[1], cam.O[0]))
    an = a0 + np.linspace(-half_width, half_width, 81)
    La, An = np.meshgrid(lat, an, indexing="ij")
    P = G.surface_points(La, An, body.q)
    mu, mu0 = cam.mu(P)
    x, y, _ = cam.project(P)
    ok = (mu > 0.2) & (mu0 > 0.1)
    if body.rings:
        rad, front = cam.ring_plane(x, y)
        ok &= ~(front & (rad < G.RING_OUT) & (rad > G.RING_IN))
    v = sample(im.image, x, y) / (np.maximum(limb_law(mu, mu0, im.k), 1e-6).astype(np.float32).reshape(mu.shape + (1,) * (im.image.ndim - 2)))
    okc = ok if v.ndim == 2 else ok[..., None]
    n = ok.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        m = np.where(okc, v, 0).sum(1) / (n if v.ndim == 2 else n[:, None])
    m = np.where((n if v.ndim == 2 else n[:, None]) >= 12, m, np.nan)
    return lat, m


# ---------------------------------------------------------------------------
# positions
# ---------------------------------------------------------------------------

@dataclass
class Position:
    lon: dict                      # {system: longitude}
    lat_graphic: float
    lat_centric: float
    from_cm: float                 # degrees from the central meridian, + toward planetary west
    mu: float
    lat_err: float                 # for an error of 1 px
    lon_err: float


def position_at(view: PlanetView, frame: DiskFrame, x: float, y: float) -> Optional[Position]:
    cam = DiskCamera(view, frame)
    px = np.array([x, x + 1, x - 1, x, x], np.float64)
    py = np.array([y, y, y, y + 1, y - 1], np.float64)
    P = cam.surface(px, py)
    if not np.isfinite(P[0]).all():
        return None
    c, g = G.latitudes(P, view.body.q)
    ang = np.degrees(np.arctan2(P[:, 1], P[:, 0]))
    a0 = math.degrees(math.atan2(cam.O[1], cam.O[0]))
    d = (ang - a0 + 180) % 360 - 180
    mu, _m0 = cam.mu(P[:1])
    with np.errstate(invalid="ignore"):
        la_e = math.hypot(np.nanmax(np.abs(g[1:3] - g[0])), np.nanmax(np.abs(g[3:5] - g[0])))
        lo_e = math.hypot(np.nanmax(np.abs(d[1:3] - d[0])), np.nanmax(np.abs(d[3:5] - d[0])))
    lon = {s: float(G.lonlat(view, P[:1], s)[0][0]) for s in view.body.systems}
    return Position(lon, float(g[0]), float(c[0]), float(-d[0]), float(mu[0]), float(la_e), float(lo_e))


def pixel_of(view: PlanetView, frame: DiskFrame, system: str, lon: float, lat_graphic: float) -> Optional[tuple]:
    """Where a position is in the image, or None when it is on the far side."""
    cam = DiskCamera(view, frame)
    P = G.surface_points(lat_graphic, G.angle_of_lon(view, system, lon), view.body.q)
    if not bool(cam.visible(P)):
        return None
    x, y, _ = cam.project(P)
    return float(x), float(y)


def drift_fit(times: list, lons: list, rate_deg_day: float) -> Optional[dict]:
    """Straight line through longitudes measured over several nights.
    Longitudes are unwrapped step by step; an outlier more than 4 sigma off is
    left out. -> dict(drift (deg/30 days), sigma, lon0, epoch, period_h, n, rms, used)"""
    if len(times) < 2:
        return None
    o = np.argsort([G._naive_utc(t) for t in times])
    t = [G._naive_utc(times[i]) for i in o]
    L = np.array([float(lons[i]) for i in o])
    d = np.array([(x - t[0]).total_seconds() / 86400.0 for x in t])
    y = L.copy()
    for i in range(1, len(y)):                                  # the nearest turn, then again around the line
        y[i] = y[i - 1] + (y[i] - y[i - 1] + 180) % 360 - 180
    use = np.ones(len(y), bool)
    if d[-1] - d[0] < 1e-6:
        return None
    for _ in range(6):
        A = np.stack([np.ones(use.sum()), d[use]], 1)
        c, *_r = np.linalg.lstsq(A, y[use], rcond=None)
        y = (c[0] + c[1] * d) + (L - (c[0] + c[1] * d) + 180) % 360 - 180
        res = y - (c[0] + c[1] * d)
        s = 1.4826 * float(np.median(np.abs(res[use]))) if use.sum() > 4 else np.inf
        new = np.abs(res) <= max(4 * s, 1.0) if np.isfinite(s) else use
        if (new == use).all():
            break
        use = new
    n = int(use.sum())
    A = np.stack([np.ones(n), d[use]], 1)
    c, *_r = np.linalg.lstsq(A, y[use], rcond=None)
    res = y[use] - A @ c
    sig = float("nan")
    if n > 2:
        cov = np.linalg.inv(A.T @ A) * float(res @ res) / (n - 2)
        sig = float(math.sqrt(cov[1, 1])) * 30.0
    return dict(drift=float(c[1]) * 30.0, sigma=sig, lon0=float(c[0]) % 360.0, epoch=t[0], rate=float(c[1]),
                n=n, rms=float(math.sqrt(np.mean(res ** 2))), days=d, lon=y, used=use, order=o,
                line=(float(c[0]), float(c[1])), body_rate=rate_deg_day)


def rotation_period_h(rate_deg_day: float, drift_deg_day: float, east_positive: bool) -> float:
    """Rotation period of a feature that drifts in a system of a known rate."""
    r = abs(rate_deg_day) - (drift_deg_day if not east_positive else -drift_deg_day) * (1 if rate_deg_day >= 0 else -1)
    return 360.0 / r * 24.0


# ---------------------------------------------------------------------------
# movies
# ---------------------------------------------------------------------------

def movie_times(images: list, frames: int) -> list:
    t = sorted(i.utc for i in images)
    span = (t[-1] - t[0]).total_seconds()
    return [t[0] + _dt.timedelta(seconds=span * i / max(1, frames - 1)) for i in range(frames)]


def movie_frame(images: list, when: _dt.datetime, frame: DiskFrame, shape, spin=None, site=None, reference: int = 0,
                north_up: bool = True, pool=None, between: bool = True) -> np.ndarray:
    """The planet at any instant between the first and the last image: the two
    images around it, each turned to that instant, faded into one another.
    between=False shows the nearest image as it is, only moved into place."""
    order = sorted(range(len(images)), key=lambda i: images[i].utc)
    ts = [images[i].utc for i in order]
    w = [0.0] * len(images)
    j = 0
    while j < len(ts) - 2 and when >= ts[j + 1]:
        j += 1
    if len(ts) == 1:
        w[order[0]] = 1.0
    else:
        a, b = ts[j], ts[j + 1]
        f = (when - a).total_seconds() / max((b - a).total_seconds(), 1e-9)
        f = min(max(f, 0.0), 1.0)
        w[order[j]], w[order[j + 1]] = 1.0 - f, f
    key = images[0].view.key
    if not between:
        i = int(np.argmax(w))
        view = images[i].view
        f0 = frame.copy(r=frame.r)
        return combine([images[i], images[reference]], view, f0, shape, spin=spin, reference=1, weights=[1.0, 0.0],
                       pool=pool)
    view = G.planet_view(key, when, site)
    return combine(images, view, frame, shape, spin=spin, reference=reference, weights=w, pool=pool)


def movie_groups(images: list) -> list:
    """Which images make the movie: [colour images], or [R, G, B] when each has
    two or more, otherwise [the channel with the most]."""
    g = by_channel(images)
    if len(g.get("RGB", ())) >= 2:
        return [g["RGB"]]
    if all(len(g.get(c, ())) >= 2 for c in "RGB"):
        return [g["R"], g["G"], g["B"]]
    return [max(g.values(), key=len)]


def movie_span(groups: list) -> tuple:
    """The instants between which every group has images around it."""
    return max(min(i.utc for i in g) for g in groups), min(max(i.utc for i in g) for g in groups)


def make_movie(images: list, frame: DiskFrame, shape, frames: int, *, spin=None, site=None, between: bool = True,
               progress=None, cancel=None):
    """Yields (time, picture) for a rotation movie. between=False: one picture
    per recorded image (of the first group), not turned, only lined up."""
    groups = movie_groups(images)
    a, b = movie_span(groups)
    if between:
        n = max(2, int(frames))
        times = [a + (b - a) * (i / (n - 1)) for i in range(n)]
    else:
        times = sorted(i.utc for i in groups[0] if a <= i.utc <= b)
    with _pool() as pool:
        for j, t in enumerate(times):
            if cancel is not None and cancel():
                raise Cancelled()
            pic = [movie_frame(g, t, frame, shape, spin, site, pool=pool, between=between) for g in groups]
            yield t, (pic[0] if len(pic) == 1 else np.dstack(pic))
            if progress is not None:
                progress((j + 1) / len(times))
