# src/setiastro/saspro/cosmicclarity_engines/ai5_grain.py
# SetiAstro Suite Pro -- Cosmic Clarity 5: Dark Star's filled patches get the sky's own grain.
#
# Copyright (c) 2026 Franklin Marek / SetiAstro
"""
Where Dark Star takes a star out it paints in a SMOOTH patch, often a little lighter than the sky around it. One
patch is invisible; in a dense star field they cover a large share of the frame (43 % of LBN 796), and a grainy sky
full of smooth, slightly lighter discs reads as mottle. Frank (12-16, LBN 796): "yes for sure we need this! this
looks amazing".

Only inside the patches Dark Star filled (smoother than the sky AND star light was taken out there):
  1. level: the patch's local mean is brought to the sky around it (its own inner structure kept, at most 3 noise
     sigma either way);
  2. grain: the patch gets grain with the sky's own statistics (spatial spectrum, strength, colour correlation),
     only as much as it lacks.
Never brighter than the input, never below 0. Nothing filled = no change. The grain is invented: there is no real
detail under a removed star; the rule only stops the fill looking different from the sky beside it.

Works in 1024 px tiles with an overlap wider than every blur it chains, in parallel threads, so a 240 MP frame
needs a few hundred MB per thread. Statistics come from fixed places in the frame and the noise from fixed 64 px
blocks of a fixed seed: the same image gives the same result every time, whatever the tiling.
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import cv2

_HALO = 112                     # > every chained blur's reach (R: ~52, + loc 10 + 4 + e 26; bg: 8 + 4 + 44 + 26)
_TILE = 1024                    # multiple of 4 (see _Gb)
_NB = 64                        # noise block
_TN = 128                       # noise is shaped only in sub-tiles that get grain
_WIN = 48                       # sky window for the grain's spectrum
_SEED = 5
_MAX_SAMPLES = 4_000_000        # per channel, for the robust noise and grain levels


def _G(a, s):
    return cv2.GaussianBlur(a, (0, 0), s)


def _Gb(a, s):
    """A wide Gaussian (sigma >= 5) of a smooth field, done at 1/2 or 1/4 size (15x faster on a large frame): area
    reduction, the Gaussian that makes up the rest of the variance, bilinear back up. a's corner sits on a multiple
    of 4 in the frame (every tile's does), so the result does not depend on the tiling."""
    if s < 5.0:
        return _G(a, s)
    f = 4 if s >= 8.0 else 2
    h, w = a.shape[:2]
    ph, pw = (-h) % f, (-w) % f
    if ph or pw:
        a = cv2.copyMakeBorder(a, 0, ph, 0, pw, cv2.BORDER_REPLICATE)
    H, W = a.shape[:2]
    d = cv2.resize(a, (W // f, H // f), interpolation=cv2.INTER_AREA)
    sd = float(np.sqrt(max(s * s - (f * f - 1) / 12.0 - f * f / 6.0, 0.25))) / f
    d = cv2.GaussianBlur(d, (0, 0), sd)
    return cv2.resize(d, (W, H), interpolation=cv2.INTER_LINEAR)[:h, :w]


def _ss(u):
    v = np.clip(u, 0.0, 1.0)
    return v * v * (3.0 - 2.0 * v)


def _tiles(h, w):
    """(y0, y1, x0, x1, a0, a1, b0, b1): the tile and its window with the overlap, clipped to the frame."""
    out = []
    for y0 in range(0, h, _TILE):
        for x0 in range(0, w, _TILE):
            y1, x1 = min(h, y0 + _TILE), min(w, x0 + _TILE)
            out.append((y0, y1, x0, x1, max(0, y0 - _HALO), min(h, y1 + _HALO), max(0, x0 - _HALO), min(w, x1 + _HALO)))
    return out


def _noise(r0, r1, c0, c1, c, lc, seed):
    """White noise (channels correlated by lc) for frame rows [r0, r1) x columns [c0, c1), the same whatever tile
    asks: drawn per fixed 64 x 64 block."""
    out = np.empty((r1 - r0, c1 - c0, c), np.float32)
    for by in range(r0 // _NB, (r1 - 1) // _NB + 1):
        for bx in range(c0 // _NB, (c1 - 1) // _NB + 1):
            z = np.random.default_rng([seed, by, bx]).standard_normal((_NB, _NB, c), dtype=np.float32)
            if c > 1:
                z = z @ lc.T
            ya, yb = max(r0, by * _NB), min(r1, (by + 1) * _NB)
            xa, xb = max(c0, bx * _NB), min(c1, (bx + 1) * _NB)
            out[ya - r0:yb - r0, xa - c0:xb - c0] = z[ya - by * _NB:yb - by * _NB, xa - bx * _NB:xb - bx * _NB]
    return out


def _pool_map(fn, items):
    """fn over items in threads (numpy and cv2 release the GIL); cv2 at one thread meanwhile, restored after."""
    n = max(1, min(len(items), (os.cpu_count() or 4) // 2, 8))
    if n == 1:
        return [fn(it) for it in items]
    old = cv2.getNumThreads()
    cv2.setNumThreads(1)
    try:
        with ThreadPoolExecutor(max_workers=n) as ex:
            return list(ex.map(fn, items))
    finally:
        cv2.setNumThreads(old)


def _grid(start, stop, step):
    """The frame positions start <= p < stop that are multiples of step, as a slice relative to start."""
    return slice((-start) % step, stop - start, step)


def fill_grain(x, S, cancelled=lambda: False, seed=_SEED):
    """x: the image Dark Star was given, S: its starless result (same shape, HW or HWC, the engine's 0..1 units,
    S <= x). -> (S with its filled patches matched to the sky, note)."""
    x = np.asarray(x, np.float32)
    S = np.asarray(S, np.float32)
    two_d = x.ndim == 2
    if two_d:
        x, S = x[..., None], S[..., None]
    h, w, c = x.shape
    back = lambda a: a[..., 0] if two_d else a
    if h < 2 * _WIN or w < 2 * _WIN:
        return back(S), "grain: image too small"
    tiles = _tiles(h, w)
    st1 = max(3, 3 * int(np.ceil(np.sqrt(h * w / 9.0 / _MAX_SAMPLES))))
    st2 = max(2, 2 * int(np.ceil(np.sqrt(h * w / 4.0 / _MAX_SAMPLES))))
    stw = max(8, int(np.sqrt(h * w / 60000.0)))          # about 60000 candidate sky windows on a fixed grid

    # pass 1: noise per channel from the input's finest scale (robust, from a fixed grid of the frame)
    def p1(t):
        y0, y1, x0, x1, a0, a1, b0, b1 = t
        xb = np.ascontiguousarray(x[a0:a1, b0:b1])
        hp = (xb - _G(xb, 2.0).reshape(xb.shape))[y0 - a0:y1 - a0, x0 - b0:x1 - b0]
        return hp[_grid(y0, y1, st1), _grid(x0, x1, st1)].reshape(-1, c)
    v = np.concatenate(_pool_map(p1, tiles), 0)
    sg = np.array([1.4826 * float(np.median(np.abs(v[:, k] - np.median(v[:, k])))) for k in range(c)], np.float32) + 1e-12
    del v
    if cancelled():
        return back(S), "grain: cancelled"

    def layers(a0, a1, b0, b1):
        xb, Sb = x[a0:a1, b0:b1], np.ascontiguousarray(S[a0:a1, b0:b1])
        T = np.clip(xb - Sb, 0.0, None)
        Tl = _G(np.ascontiguousarray((T / sg).mean(-1)), 2.0)
        sky = cv2.erode((Tl < 0.3).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))).astype(bool)
        R = Sb - _Gb(Sb, 12.0).reshape(Sb.shape)
        return Sb, Tl, sky, R

    # pass 2: the sky's grain (strength per channel, spectrum, colour correlation), from fixed places in the frame
    win = np.outer(np.hanning(_WIN), np.hanning(_WIN)).astype(np.float32)

    def p2(t):
        y0, y1, x0, x1, a0, a1, b0, b1 = t
        if cancelled():
            return None
        _, _, sky, R = layers(a0, a1, b0, b1)
        i0, i1, j0, j1 = y0 - a0, y1 - a0, x0 - b0, x1 - b0
        gy, gx = _grid(y0, y1, st2), _grid(x0, x1, st2)
        sk = sky[i0:i1, j0:j1][gy, gx]
        r2 = (R[i0:i1, j0:j1][gy, gx] ** 2)[sk]
        P = np.zeros((c, _WIN, _WIN), np.float64)
        C = np.zeros((c, c), np.float64)
        got = 0
        ii = cv2.integral((~sky).astype(np.uint8))
        for Y in range(y0 + (-y0) % stw, min(y1, h - _WIN + 1), stw):
            for X in range(x0 + (-x0) % stw, min(x1, w - _WIN + 1), stw):
                yy, xx = Y - a0, X - b0
                if ii[yy + _WIN, xx + _WIN] - ii[yy, xx + _WIN] - ii[yy + _WIN, xx] + ii[yy, xx] != 0:
                    continue
                q = R[yy:yy + _WIN, xx:xx + _WIN]
                for k in range(c):
                    P[k] += np.abs(np.fft.fft2(q[..., k] * win)) ** 2
                u = q.reshape(-1, c).astype(np.float64)
                C += u.T @ u / u.shape[0]
                got += 1
        return r2, P, C, got
    res = [r for r in _pool_map(p2, tiles) if r is not None]
    if cancelled():
        return back(S), "grain: cancelled"
    r2 = np.concatenate([r[0] for r in res], 0)
    got = sum(r[3] for r in res)
    if got < 8 or len(r2) < 1000:
        return back(S), "grain: too little clear sky to measure its grain; unchanged"
    P = sum(r[1] for r in res) / got
    C = sum(r[2] for r in res) / got
    del res
    var_sky = np.array([float(np.median(r2[:, k])) / 0.4549 for k in range(c)], np.float32) + 1e-20   # chi2(1) median
    del r2
    dg = np.sqrt(np.diag(C)) + 1e-20
    lc = np.linalg.cholesky(C / np.outer(dg, dg) + 1e-6 * np.eye(c)).astype(np.float32)
    kern = []
    for k in range(c):
        q = np.real(np.fft.fftshift(np.fft.ifft2(np.sqrt(P[k]))))[_WIN // 2 - 12:_WIN // 2 + 13, _WIN // 2 - 12:_WIN // 2 + 13]
        q = (q * np.outer(np.hanning(27)[1:-1], np.hanning(27)[1:-1])).astype(np.float32)
        kern.append(q / (np.sqrt(float((q ** 2).sum())) + 1e-12))
    nsd = [np.float32(np.sqrt(var_sky[k])) for k in range(c)]

    # pass 3: level and grain, tile by tile
    out = np.empty_like(S)

    def p3(t):
        y0, y1, x0, x1, a0, a1, b0, b1 = t
        if cancelled():
            return 0
        Sb, Tl, sky, R = layers(a0, a1, b0, b1)
        loc = np.stack([_G(np.ascontiguousarray(R[..., k] ** 2), 2.5) for k in range(c)], -1) / var_sky
        rho2 = loc.mean(-1)
        del loc, R
        filled = _G((_ss((0.75 - rho2) / 0.35) * _ss((Tl - 0.5) / 1.0)).astype(np.float32), 1.0)
        skyw = sky.astype(np.float32)
        gs = _Gb(skyw, 10.0)
        bg = np.stack([_Gb(np.ascontiguousarray(Sb[..., k] * skyw), 10.0) for k in range(c)], -1) / np.maximum(gs, 1e-4)[..., None]
        fo = filled * (gs > 0.05).astype(np.float32)          # enough sky around to know its level
        D = (_G(Sb, 3.0).reshape(Sb.shape) - bg) * fo[..., None]
        den = np.maximum(_Gb(fo, 6.0), 1e-3)[..., None]
        e = np.stack([_Gb(np.ascontiguousarray(D[..., k]), 6.0) for k in range(c)], -1) / den
        e = np.clip(e, -3.0 * sg, 3.0 * sg)
        i0, i1, j0, j1 = y0 - a0, y1 - a0, x0 - b0, x1 - b0
        S2 = np.ascontiguousarray((Sb - e * fo[..., None])[i0:i1, j0:j1])
        amp = (np.sqrt(np.clip(1.0 - rho2, 0.0, 1.0)) * filled)[i0:i1, j0:j1]
        th_, tw_ = y1 - y0, x1 - x0
        for ty in range(0, th_, _TN):                           # grain only where a sub-tile needs it
            for tx in range(0, tw_, _TN):
                am = amp[ty:ty + _TN, tx:tx + _TN]
                if not (am > 0).any():
                    continue
                r0, r1 = max(0, y0 + ty - 12), min(h, y0 + ty + _TN + 12)     # frame coordinates
                c0, c1 = max(0, x0 + tx - 12), min(w, x0 + tx + _TN + 12)
                z = _noise(r0, r1, c0, c1, c, lc, seed)
                yy, xx = y0 + ty - r0, x0 + tx - c0
                sh, sw = am.shape
                for k in range(c):
                    nz = cv2.filter2D(np.ascontiguousarray(z[..., k]), -1, kern[k], borderType=cv2.BORDER_REFLECT)
                    S2[ty:ty + sh, tx:tx + sw, k] += nz[yy:yy + sh, xx:xx + sw] * nsd[k] * am
        np.clip(S2, 0.0, None, out=S2)
        out[y0:y1, x0:x1] = np.minimum(S2, x[y0:y1, x0:x1])
        return int((filled[i0:i1, j0:j1] > 0.5).sum())

    filled_px = sum(_pool_map(p3, tiles))
    if cancelled():
        return back(S), "grain: cancelled"
    note = f"grain: {100.0 * filled_px / (h * w):.1f} % of the frame was filled smooth; matched to the sky's grain"
    return back(out), note
