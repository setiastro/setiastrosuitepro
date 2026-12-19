# src/setiastro/saspro/cosmicclarity_engines/ai5_sat_beams.py
# SetiAstro Suite Pro -- Cosmic Clarity 5: satellite trails, the finder's line sums on the CPU.
#
# Copyright (c) 2026 Franklin Marek / SetiAstro
"""
The AI5 satellite finder adds the light up along straight lines at every angle before it decides (LineFront in
ai5_satellite.py): the evidence map is turned to 96 angles, averaged along the rows over each line length, and
turned back. On an NVIDIA card PyTorch does that on the card. Everywhere else it is done here, on the CPU:

  * the ONNX twins (AMD and Intel cards through DirectML) and Apple's GPU then run plain convolutions only, the
    same kinds of operation the other Cosmic Clarity 5 nets run there;
  * on the CPU itself this is several times faster than PyTorch's grid_sample (a 768 x 514 map, 96 angles, two
    lengths: 1.1 s on six threads against 7.6 s).

The arithmetic is PyTorch's (bilinear, zeros outside, pixel centres as with align_corners=False), written as plain
loops: measured against it on a random map, the best value differs by 5e-5 at most and the same angle is picked on
99.98 % of the cells.

  beams(e, n_ang, lens) -> (best, angle index, mean), each [len(lens) * C, h, w], channels ordered (length, channel)

No numba prange: each kernel releases the GIL and a thread pool runs groups of angles (safe under every numba
threading layer, and next to torch).
"""

from __future__ import annotations

import math
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from numba import njit


@njit(nogil=True, cache=True)
def _bil(img, x, y):
    """bilinear sample of img [h, w] at (x, y) in pixel-index coordinates, zeros outside"""
    h, w = img.shape
    x0 = int(math.floor(x))
    y0 = int(math.floor(y))
    fx = x - x0
    fy = y - y0
    v = 0.0
    if 0 <= y0 < h:
        if 0 <= x0 < w:
            v += img[y0, x0] * (1.0 - fx) * (1.0 - fy)
        if 0 <= x0 + 1 < w:
            v += img[y0, x0 + 1] * fx * (1.0 - fy)
    if 0 <= y0 + 1 < h:
        if 0 <= x0 < w:
            v += img[y0 + 1, x0] * (1.0 - fx) * fy
        if 0 <= x0 + 1 < w:
            v += img[y0 + 1, x0 + 1] * fx * fy
    return v


@njit(nogil=True, cache=True)
def _some(e, n_ang, lens, k0, kstep):
    """The angles k0, k0 + kstep, ... of n_ang. e [C, h, w] float32
    -> (best [nL, C, h, w], its angle index, the sum over these angles)"""
    C, h, w = e.shape
    nL = len(lens)
    S = int(math.ceil(math.hypot(h, w))) + 2
    best = np.full((nL, C, h, w), -1e30, np.float32)
    bidx = np.zeros((nL, C, h, w), np.int32)
    tot = np.zeros((nL, C, h, w), np.float32)
    rot = np.zeros((S, S), np.float32)
    pooled = np.zeros((nL, S, S), np.float32)
    csum = np.zeros(S + 1, np.float64)
    cs_ = (S - 1) / 2.0
    cx = (w - 1) / 2.0
    cy = (h - 1) / 2.0
    k = k0
    while k < n_ang:
        a = k * math.pi / n_ang
        c = math.cos(a)
        s = math.sin(a)
        for ch in range(C):
            img = e[ch]
            for v in range(S):                                  # the turned map: a row = a line at angle a
                dv = v - cs_
                for u in range(S):
                    du = u - cs_
                    rot[v, u] = _bil(img, c * du - s * dv + cx, s * du + c * dv + cy)
            for v in range(S):                                  # mean along the row over L cells (zeros outside)
                csum[0] = 0.0
                for u in range(S):
                    csum[u + 1] = csum[u] + rot[v, u]
                for li in range(nL):
                    L = lens[li]
                    hl = L // 2
                    for u in range(S):
                        lo = u - hl
                        if lo < 0:
                            lo = 0
                        hi = u + hl + 1
                        if hi > S:
                            hi = S
                        pooled[li, v, u] = (csum[hi] - csum[lo]) / L
            for li in range(nL):                                # and back
                pl = pooled[li]
                for y in range(h):
                    dy = y - cy
                    for x in range(w):
                        dx = x - cx
                        val = _bil(pl, c * dx + s * dy + cs_, -s * dx + c * dy + cs_)
                        tot[li, ch, y, x] += val
                        if val > best[li, ch, y, x]:
                            best[li, ch, y, x] = val
                            bidx[li, ch, y, x] = k
        k += kstep
    return best, bidx, tot


def threads_default() -> int:
    return max(1, min(8, (os.cpu_count() or 4) - 1))


def beams(e, n_ang, lens, threads=None):
    """e [C, h, w] float32 -> (best, angle index (int64), mean over all angles), each [len(lens) * C, h, w] with the
    channels ordered (length, channel), as LineFront.beams hands them to the network."""
    e = np.ascontiguousarray(e, np.float32)
    lens = np.asarray([int(v) for v in lens], np.int64)
    n_ang = int(n_ang)
    n = max(1, min(int(threads or threads_default()), n_ang))
    if n == 1:
        parts = [_some(e, n_ang, lens, 0, 1)]
    else:
        with ThreadPoolExecutor(max_workers=n) as ex:
            parts = list(ex.map(lambda k0: _some(e, n_ang, lens, k0, n), range(n)))
    best, bidx, tot = parts[0]
    for b2, i2, t2 in parts[1:]:
        up = (b2 > best) | ((b2 == best) & (i2 < bidx))            # the lowest angle wins a tie, as one pass would have it
        best = np.where(up, b2, best)
        bidx = np.where(up, i2, bidx)
        tot = tot + t2
    C, h, w = e.shape
    nL = len(lens)
    shp = (nL * C, h, w)
    return (best.reshape(shp), bidx.reshape(shp).astype(np.int64), (tot / np.float32(n_ang)).reshape(shp).astype(np.float32))
