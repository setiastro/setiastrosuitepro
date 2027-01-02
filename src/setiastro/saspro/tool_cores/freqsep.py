# src/setiastro/saspro/tool_cores/freqsep.py
# SetiAstro Suite Pro  ·  Franklin Marek  ·  www.setiastro.com
"""
Frequency Separation as functions: float image in, float image out. Needs no widget.

    tone   = smooth(image)          the low frequencies: gradients, glow, large colour
    detail = image - tone           the high frequencies: stars, filaments, grain
    result = clip(tone' + detail')  each adjusted on its own

With nothing adjusted the two add up to the image again, whatever smooth() did, so the
split itself never costs anything.

`Separation` holds one image and works out any rectangle of it, also from a reduced copy
(`step` image pixels to one). The window's live preview asks for what is on screen, Apply
and the command line for the whole image, strip by strip: one code path for all.
"""
from __future__ import annotations

import math
import os
import threading
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from numba import njit

from setiastro.saspro.ops.tool_registry import ToolContext

from setiastro.saspro.tool_specs.freqsep import DECL, METHODS, PARAMS   # noqa: E402  (the declaration; no heavy imports)

LAYERS = ("detail", "tone")
NEUTRAL = {"detail": 1.0, "fine": 1.0, "denoise": 0.0, "smooth": 0.0, "color": 1.0}
_SCALES = 3                                     # the "fine" scales: 1, 2 and 4 px
_B3 = np.array([1, 4, 6, 4, 1], np.float32) / 16.0
_LEVELS = 4096                                  # the median's histogram
_STRIP = 1024                                   # rows of the full image worked out at a time


# ─── kernels: each does rows r0:r1, without the GIL, called on threads ────────
# Images are passed as (H, W*C): a row of interleaved colours filters like any other.

@njit(nogil=True, cache=True)
def _mirror(i, n):
    """Index i of a line of n mirrored at its ends (...2 1 [0 1 2...)."""
    if n == 1:
        return 0
    i = abs(i) % (2 * n - 2)
    return i if i < n else 2 * n - 2 - i


@njit(nogil=True, cache=True, fastmath=True)
def _conv_v(src, out, k, dil, r0, r1):
    H, W = src.shape
    m = k.size // 2
    for y in range(r0, r1):
        o = out[y]
        o[:] = 0.0
        for j in range(k.size):
            s = src[_mirror(y + (j - m) * dil, H)]
            kj = k[j]
            for x in range(W):
                o[x] += kj * s[x]


@njit(nogil=True, cache=True, fastmath=True)
def _conv_h(src, out, k, dil, C, r0, r1):
    W = src.shape[1] // C
    m = k.size // 2 * dil
    line = np.empty((W + 2 * m) * C, np.float32)
    at = np.empty(W + 2 * m, np.int64)
    for x in range(-m, W + m):
        at[x + m] = _mirror(x, W) * C
    for y in range(r0, r1):
        s = src[y]
        for x in range(at.size):
            for c in range(C):
                line[x * C + c] = s[at[x] + c]
        o = out[y]
        o[:] = 0.0
        for j in range(k.size):
            kj = k[j]
            part = line[j * dil * C:]
            for x in range(W * C):
                o[x] += kj * part[x]


@njit(nogil=True, cache=True, fastmath=True)
def _energy(c, s, inv, e, r0, r1):
    """e = mean over the colours of ((c - s) · inv)²: a scale's energy, 1 where it is all noise."""
    W, C = e.shape[1], inv.size
    for y in range(r0, r1):
        for x in range(W):
            t = np.float32(0.0)
            for k in range(C):
                v = (c[y, x * C + k] - s[y, x * C + k]) * inv[k]
                t += v * v
            e[y, x] = t / C


@njit(nogil=True, cache=True, fastmath=True)
def _add_scale(c, s, e, limit, gain, out, r0, r1):
    """out += gain · (c - s), less where the energy `e` is no more than noise has. Real detail
    is well above it and stays as it is."""
    W = e.shape[1]
    C = c.shape[1] // W
    for y in range(r0, r1):
        for x in range(W):
            g = gain
            if limit > 0.0:
                g *= max(0.0, 1.0 - limit / max(e[y, x], np.float32(1e-6)))
            for k in range(x * C, x * C + C):
                out[y, k] += g * (c[y, k] - s[y, k])


@njit(nogil=True, cache=True)
def _median_rows(lv, lo, hi, out, r, r0, r1):
    """Running median of the (2r+1)² window over levels `lv`, edges repeated. The window
    snakes over the rows, so each step only takes one line of it out and one in. Within the
    level it lands on, the value is interpolated by count: no steps in the result."""
    H, W = lv.shape
    hist = np.zeros(lo.size, np.int64)
    half = ((2 * r + 1) * (2 * r + 1)) // 2
    for yy in range(r0 - r, r0 + r + 1):
        row = lv[min(max(yy, 0), H - 1)]
        for xx in range(-r, r + 1):
            hist[row[min(max(xx, 0), W - 1)]] += 1
    cur, below = 0, 0                           # `below` values lie under level `cur`
    x = 0
    for y in range(r0, r1):
        step = 1 if (y - r0) % 2 == 0 else -1
        for i in range(W):
            if i:
                old, new = x - step * r, x + step * (r + 1)
                old, new = min(max(old, 0), W - 1), min(max(new, 0), W - 1)
                for yy in range(y - r, y + r + 1):
                    row = lv[min(max(yy, 0), H - 1)]
                    a, b = row[old], row[new]
                    hist[a] -= 1
                    hist[b] += 1
                    below += int(b < cur) - int(a < cur)
                x += step
            while below > half:
                cur -= 1
                below -= hist[cur]
            while below + hist[cur] <= half:
                below += hist[cur]
                cur += 1
            out[y, x] = lo[cur] + (hi[cur] - lo[cur]) * ((half - below + 0.5) / hist[cur])
        if y + 1 < r1:
            old, new = lv[max(y - r, 0)], lv[min(y + 1 + r, H - 1)]
            for xx in range(x - r, x + r + 1):
                xc = min(max(xx, 0), W - 1)
                a, b = old[xc], new[xc]
                hist[a] -= 1
                hist[b] += 1
                below += int(b < cur) - int(a < cur)


@njit(nogil=True, cache=True, fastmath=True)
def _bilateral_small(x, g, out, ss, sr, r0, r1):
    """Joint bilateral, pixel by pixel: for a small radius."""
    H, W, C = x.shape
    r = max(1, int(math.ceil(2.5 * ss)))
    ws = np.empty((2 * r + 1, 2 * r + 1), np.float32)
    for j in range(-r, r + 1):
        for i in range(-r, r + 1):
            ws[j + r, i + r] = math.exp(-(i * i + j * j) / (2.0 * ss * ss))
    n = 1024                                    # exp(-d²/2) for d = 0..4, as a table
    lut = np.empty(n + 1, np.float32)
    for i in range(n + 1):
        lut[i] = math.exp(-0.5 * (4.0 * i / n) ** 2)
    f = n / (4.0 * sr)
    acc = np.empty(C, np.float32)
    for y in range(r0, r1):
        for px in range(W):
            acc[:] = 0.0
            tot, g0 = np.float32(0.0), g[y, px]
            for j in range(-r, r + 1):
                yy = _mirror(y + j, H)
                for i in range(-r, r + 1):
                    xx = px + i
                    if xx < 0 or xx >= W:
                        xx = _mirror(xx, W)
                    d = int(abs(g[yy, xx] - g0) * f)
                    if d < n:
                        w = ws[j + r, i + r] * lut[d]
                        tot += w
                        for c in range(C):
                            acc[c] += w * x[yy, xx, c]
            for c in range(C):
                out[y, px, c] = acc[c] / tot


@njit(nogil=True, cache=True, fastmath=True)
def _blur_line(G, axis):
    """[1 4 6 4 1]/16 along one of the first three axes of a grid, in place."""
    n = G.shape[axis]
    other = 1
    for a in range(G.ndim):
        if a != axis:
            other *= G.shape[a]
    stride = 1
    for a in range(axis + 1, G.ndim):
        stride *= G.shape[a]
    f = G.reshape(-1)
    for block in range(0, f.size, stride * n):
        for s in range(stride):
            b = block + s
            p2 = p1 = np.float32(0.0)
            for i in range(n):
                q = b + i * stride
                v = f[q]
                n1 = f[q + stride] if i + 1 < n else np.float32(0.0)
                n2 = f[q + 2 * stride] if i + 2 < n else np.float32(0.0)
                f[q] = (p2 + n2 + 4.0 * (p1 + n1) + 6.0 * v) * 0.0625
                p2, p1 = p1, v


@njit(nogil=True, cache=True, fastmath=True)
def _bilateral_grid(x, g, out, ss, sr, oy, ox, r0, r1):
    """Joint bilateral through a grid of (row, column, brightness) cells (Chen, Paris & Durand
    2007): its cost hardly depends on the radius. (oy, ox): where x lies in the whole image, so
    that the cells, and with them the result, do not move with the piece that is asked for."""
    H, W, C = x.shape
    a, b = max(0, r0 - int(3.5 * ss) - 1), min(H, r1 + int(3.5 * ss) + 1)
    gy, gx = int((a + oy) / ss) - 2, int(ox / ss) - 2
    ny = int((b - 1 + oy) / ss + 0.5) - gy + 4
    nx = int((W - 1 + ox) / ss + 0.5) - gx + 4
    nz = int(1.0 / sr + 0.5) + 6
    G = np.zeros((ny, nx, nz, C + 1), np.float32)
    for y in range(a, b):
        iy = int((y + oy) / ss + 0.5) - gy
        for px in range(W):
            cell = G[iy, int((px + ox) / ss + 0.5) - gx, int(g[y, px] / sr + 0.5) + 2]
            for c in range(C):
                cell[c] += x[y, px, c]
            cell[C] += 1.0
    for axis in range(3):
        _blur_line(G, axis)
    acc = np.empty(C + 1, np.float32)
    for y in range(r0, r1):
        fy = (y + oy) / ss - gy
        iy = int(fy)
        fy -= iy
        for px in range(W):
            fx = (px + ox) / ss - gx
            ix = int(fx)
            fx -= ix
            fz = g[y, px] / sr + 2.0
            iz = int(fz)
            fz -= iz
            acc[:] = 0.0
            for j in range(2):
                wy = fy if j else 1.0 - fy
                for i in range(2):
                    wx = wy * (fx if i else 1.0 - fx)
                    for l in range(2):
                        w = wx * (fz if l else 1.0 - fz)
                        cell = G[iy + j, ix + i, iz + l]
                        for c in range(C + 1):
                            acc[c] += w * cell[c]
            for c in range(C):
                out[y, px, c] = acc[c] / acc[C] if acc[C] > 1e-12 else x[y, px, c]


# ─── filters ──────────────────────────────────────────────────────────────────

_pool = None


def _rows(n, fn, least=24, threads=16):
    """fn(r0, r1) over n rows, on threads that stay (starting them for each of the many short
    steps costs more than some of the steps). `fn` must not call this again."""
    global _pool
    if _pool is None:
        _pool = ThreadPoolExecutor(max(1, min(16, os.cpu_count() or 1)), thread_name_prefix="freqsep")
    block = max(least, -(-n // (2 * threads)))
    if n <= block:
        fn(0, n)
        return
    gate = threading.BoundedSemaphore(threads)

    def run(r0):
        with gate:
            fn(r0, min(n, r0 + block))
    list(_pool.map(run, range(0, n, block)))


def _flat(a):
    return a.reshape(a.shape[0], -1)


def _channels(a) -> int:
    return 1 if a.ndim == 2 else a.shape[2]


def _convolve(a, k, dil=1):
    """`a` filtered with the line kernel k down and across; `dil` spaces its taps out."""
    a = np.ascontiguousarray(a, dtype=np.float32)
    half, out = np.empty_like(a), np.empty_like(a)
    _rows(a.shape[0], lambda r0, r1: _conv_v(_flat(a), _flat(half), k, dil, r0, r1))
    _rows(a.shape[0], lambda r0, r1: _conv_h(_flat(half), _flat(out), k, dil, _channels(a), r0, r1))
    return out


def _gauss_kernel(s):
    m = max(1, int(math.ceil(4.0 * s)))
    k = np.exp(-0.5 * (np.arange(-m, m + 1) / s) ** 2)
    return (k / k.sum()).astype(np.float32)


def _shrink(a, f, oy=0, ox=0):
    """Means of f x f blocks; the last ones are filled up with the edge pixels. (oy, ox), the
    place of `a` in the whole image, sets the blocks' raster. Returns (small, rows, columns
    added in front)."""
    h, w = a.shape[:2]
    t, l = oy % f, ox % f
    b, r = -(h + t) % f, -(w + l) % f
    if t or l or b or r:
        a = cv2.copyMakeBorder(a, t, b, l, r, cv2.BORDER_REPLICATE)
    return cv2.resize(a, (a.shape[1] // f, a.shape[0] // f), interpolation=cv2.INTER_AREA), t, l


def gaussian(a, sigma, oy=0, ox=0):
    """Gaussian blur of a float32 image. A wide one is worked out on a reduced copy: it has
    nothing left in it that would need the full one."""
    if sigma < 0.2:
        return np.array(a, dtype=np.float32)
    f = int(sigma / 5.0)
    if f < 2:
        return _convolve(a, _gauss_kernel(sigma))
    small, t, l = _shrink(a, f, oy, ox)
    small = _convolve(small, _gauss_kernel(math.sqrt((sigma / f) ** 2 - 1.0 / 12.0)))
    big = cv2.resize(small, (small.shape[1] * f, small.shape[0] * f), interpolation=cv2.INTER_CUBIC)
    return np.ascontiguousarray(big[t:t + a.shape[0], l:l + a.shape[1]])


class _Levels:
    """The median's 4096 brightness levels. Half of them follow how often a brightness occurs
    in the image, half are spread evenly: a linear image's sky and a galaxy's core are both
    told apart finely."""

    def __init__(self, sample):
        top = int(np.float32(1.0).view(np.int32)) >> 12     # bins: a float's leading bits, in order
        edge = (np.arange(top + 2, dtype=np.int32) << 12).view(np.float32)
        v = np.sort(np.clip(sample, 0.0, 1.0))
        cdf = np.searchsorted(v, edge[:-1]) / max(1, v.size)
        self.lut = np.minimum((cdf + np.minimum(edge[:-1], 1.0)) * (_LEVELS / 2), _LEVELS - 1).astype(np.uint16)
        first = np.searchsorted(self.lut, np.arange(_LEVELS + 1))
        self.lo, self.hi = (np.minimum(edge[np.minimum(first[s], top + 1)], 1.0).astype(np.float32)
                            for s in (slice(0, -1), slice(1, None)))

    def of(self, a):
        return self.lut[np.clip(a, 0.0, 1.0).view(np.int32) >> 12]


def median(a, r, levels: _Levels):
    """Median over the (2r+1)² window, each colour on its own, for any radius."""
    r = int(r)
    if r < 1:
        return np.array(a, dtype=np.float32)
    out = np.empty(a.shape, np.float32)
    lv = np.empty(a.shape, np.uint16)
    _rows(a.shape[0], lambda r0, r1: lv.__setitem__(slice(r0, r1), levels.of(a[r0:r1])))
    for c in range(_channels(a)):
        one = lv if a.ndim == 2 else np.ascontiguousarray(lv[..., c])
        o = out if a.ndim == 2 else np.empty(one.shape, np.float32)
        _rows(one.shape[0], lambda r0, r1: _median_rows(one, levels.lo, levels.hi, o, r, r0, r1), 2 * r + 1)
        if a.ndim == 3:
            out[..., c] = o
    return out


def bilateral(a, guide, sigma, spread, oy=0, ox=0):
    """Blur that averages only pixels of like brightness in `guide` (within about `spread`).
    One guide for all colours, so an edge stays in the same place in each."""
    x = np.ascontiguousarray(a if a.ndim == 3 else a[..., None], dtype=np.float32)
    g, out = np.ascontiguousarray(guide, dtype=np.float32), np.empty(x.shape, np.float32)
    if sigma < 2.0:
        _rows(x.shape[0], lambda r0, r1: _bilateral_small(x, g, out, sigma, spread, r0, r1))
    else:
        _rows(x.shape[0], lambda r0, r1: _bilateral_grid(x, g, out, sigma, spread, oy, ox, r0, r1),
              max(64, int(3 * sigma)), threads=8)     # each thread has a grid of its own
    return out if a.ndim == 3 else out[..., 0]


def _luma(a):
    return a if a.ndim == 2 else cv2.transform(a, np.full((1, a.shape[2]), 1.0 / a.shape[2], np.float32))


def _mtf(v, m):
    """Midtones transfer: 0 and 1 stay, m becomes 0.5."""
    return ((m - 1.0) * v) / ((2.0 * m - 1.0) * v - m)


# ─── the separation ───────────────────────────────────────────────────────────

def resolve_params(preset: dict | None) -> dict:
    """The full parameter set a preset means: missing keys take the tool defaults."""
    p = dict(preset or {})
    out = {}
    for q in PARAMS:
        v = p.get(q.key, q.default)
        if q.type == "choice":
            v = str(v).strip().lower()
            out[q.key] = v if v in METHODS else q.default
        else:
            out[q.key] = round(min(max(float(v), q.min), q.max), 2)
    return out


def is_neutral(p: dict) -> bool:
    """Nothing adjusted: tone + detail is the image."""
    return all(abs(p[k] - v) < 1e-9 for k, v in NEUTRAL.items())


def encode(layer: str, a):
    """A layer as an ordinary picture, 0 to 1: detail is stored around mid-grey at half
    strength, as in other programs, so that the Linear Light blend (base + 2·top - 1) puts
    it back. Every value fits, and no tool or file format cuts off its dark half."""
    return np.clip(a * 0.5 + 0.5, 0.0, 1.0) if layer == "detail" else np.clip(a, 0.0, 1.0)


def decode(layer: str, a):
    """The layer a picture holds. Detail may also be the plain difference around 0, as this
    tool used to hand it out. None if the picture is neither: it is not a detail layer."""
    a = np.nan_to_num(np.asarray(a, dtype=np.float32))
    if layer != "detail":
        return np.array(a)
    mid = float(np.median(a[::max(1, a.shape[0] // 700), ::max(1, a.shape[1] // 700)]))
    if abs(mid - 0.5) < 0.12:
        return a * 2.0 - 1.0
    return np.array(a) if abs(mid) < 0.02 and float(a.min()) < 0.0 else None


class Separation:
    """One image and the changes made to its two layers.

    Rectangles are (y0, y1, x0, x1) in image pixels, y0 and x0 multiples of `step`; the arrays
    that come back have one pixel for step x step of the image.
    """

    def __init__(self, image):
        x = np.asarray(image)
        x = x[..., 0] if x.ndim == 3 and x.shape[2] == 1 else x
        x = np.ascontiguousarray(x[..., :3] if x.ndim == 3 else x, dtype=np.float32)
        if not np.isfinite(x).all():
            x = np.nan_to_num(x, nan=0.0, posinf=1.0, neginf=0.0)
        self.x = x                              # may be the document's own array: never written
        self.h, self.w = x.shape[:2]
        # what was changed in a layer, added to whatever the split gives: it stays when the
        # split is set differently. None: nothing.
        self.changes = {k: None for k in LAYERS}
        self.version = {k: 0 for k in LAYERS}
        self._small, self._noise = {}, {}
        k = max(1, int(math.sqrt(self.h * self.w / 400_000)))
        sample = x[k // 2::k, k // 2::k]
        self._sample = sample[sample > 0.0] if (sample > 0.0).any() else sample.ravel()
        self._levels = None
        med = float(np.median(self._sample))
        # the bilateral's tolerance is meant for a picture as it is seen: a linear image is
        # compared with its sky lifted to 0.25
        self._mid = med * 0.75 / (med * 0.5 + 0.25) if 0.0 < med < 0.25 else None

    # ---- reduced copies ------------------------------------------------------
    def _reduced(self, a, step, key):
        """`a`, one pixel for step x step: kept for the last few that were asked for."""
        if step == 1:
            return a
        if key not in self._small:
            for old in [k for k in self._small if k[0] == key[0]][:-1]:
                self._small.pop(old, None)
            self._small[key] = _shrink(a, step)[0]
        return self._small[key]

    def source(self, step=1):
        return self._reduced(self.x, step, ("image", step))

    def _change(self, layer, step):
        d = self.changes[layer]
        if d is None:
            return None
        return self._reduced(d, step, (layer, step, self.version[layer]))

    def touched(self, layer, rect=None):
        """self.changes[layer] was written to: inside `rect` only, if one is given. The reduced
        copies are then brought up to date in that area instead of being made again."""
        was = self.version[layer]
        self.version[layer] += 1
        for key in [k for k in self._small if k[0] == layer]:
            small = self._small.pop(key)
            if rect is None or key[2] != was:
                continue
            step = key[1]
            y0, x0 = rect[0] // step, rect[2] // step
            part = _shrink(self.changes[layer][y0 * step:-(-rect[1] // step) * step,
                                               x0 * step:-(-rect[3] // step) * step], step)[0]
            small[y0:y0 + part.shape[0], x0:x0 + part.shape[1]] = part
            self._small[(layer, step, was + 1)] = small

    def noise(self, step=1):
        """Noise of each fine scale and colour, measured in up to 9 pieces of the image: the
        same numbers whichever part of it is on screen."""
        if step not in self._noise:
            a, n = self.source(step), 320
            H, W = a.shape[:2]
            ys = sorted({int(t * max(0, H - n)) for t in (0.1, 0.5, 0.9)})
            xs = sorted({int(t * max(0, W - n)) for t in (0.1, 0.5, 0.9)})
            got = [[] for _ in range(_SCALES)]
            for y in ys:
                for x in xs:
                    c = a[y:y + n, x:x + n]
                    seen = (c if c.ndim == 2 else c.max(axis=2)) > 0.0      # 0 = no data
                    if seen.sum() < 400:
                        continue
                    for j in range(_SCALES):
                        s = _convolve(c, _B3, 2 ** j)
                        got[j].append(np.median(np.abs((c - s)[seen]).reshape(seen.sum(), -1), axis=0))
                        c = s
            self._noise[step] = [np.maximum(1.4826 * np.median(g, axis=0), 1e-7) if g
                                 else np.full(_channels(a), 1e-7) for g in got]
        return self._noise[step]

    # ---- the split -----------------------------------------------------------
    def _reach(self, p, step) -> int:
        """How far (reduced pixels) a result reads beyond its own rectangle."""
        r = p["radius"] / step
        far = {"gaussian": 4.0 * r, "median": r, "bilateral": 3.5 * r}[p["method"]]
        return int(math.ceil(far + 4.0 * p["smooth"] / step + 2 * (2 ** _SCALES - 1))) + 3

    def _seen(self, a):
        """The brightness of `a` as it is looked at, for the blurs that stop at edges."""
        g = np.clip(_luma(a), 0.0, 1.0)
        return g if self._mid is None else _mtf(g, self._mid).astype(np.float32)

    def _tone(self, a, p, step, oy, ox):
        r = p["radius"] / step
        if p["method"] == "median":
            if self._levels is None:
                self._levels = _Levels(self._sample)
            return median(a, round(r), self._levels)
        if p["method"] == "bilateral" and r >= 0.3:
            return bilateral(a, self._seen(a), r, max(0.01, 50.0 / 255.0 * p["tolerance"] / 100.0), oy, ox)
        return gaussian(a, r, oy, ox)

    def layers(self, p, rect, step=1, pad=0):
        """(detail, tone) of a rectangle as the split gives them, with the changes made to
        each, but before the sliders. `pad`: up to that many reduced pixels more on each side,
        as far as the image goes. Returns (detail, tone, rows, columns really added in front)."""
        src = self.source(step)
        H, W = src.shape[:2]
        y0, y1, x0, x1 = rect[0] // step, -(-rect[1] // step), rect[2] // step, -(-rect[3] // step)
        a0, a1, b0, b1 = max(0, y0 - pad), min(H, y1 + pad), max(0, x0 - pad), min(W, x1 + pad)
        m = self._reach({**p, "smooth": 0.0}, step)
        c0, c1, d0, d1 = max(0, a0 - m), min(H, a1 + m), max(0, b0 - m), min(W, b1 + m)
        piece = src[c0:c1, d0:d1]
        cut = (slice(a0 - c0, a1 - c0), slice(b0 - d0, b1 - d0))
        tone = np.array(self._tone(piece, p, step, c0, d0)[cut])
        detail = piece[cut] - tone
        for layer, arr in (("detail", detail), ("tone", tone)):
            ch = self._change(layer, step)
            if ch is not None:
                arr += ch[a0:a1, b0:b1]
        return detail, tone, y0 - a0, x0 - b0

    # ---- the sliders -----------------------------------------------------------
    def _shape_detail(self, d, p, step):
        """Noise reduction and fine strength on the finest scales (an à trous wavelet), then
        the strength of it all."""
        if p["denoise"] > 0.0 or p["fine"] != 1.0:
            first = int(round(math.log2(step)))         # finer scales are averaged away
            limit = 2.5 * p["denoise"] ** 1.5
            d = np.ascontiguousarray(d)
            hw, c, out = d.shape[:2], d, np.zeros_like(d)
            e = np.empty(hw, np.float32)
            for j in range(first, _SCALES):
                s = _convolve(c, _B3, 2 ** (j - first))
                gain = 1.0 + (p["fine"] - 1.0) * (1.0, 1.0, 0.5)[j]
                if limit > 0.0:
                    inv = (1.0 / self.noise(step)[j - first]).astype(np.float32)
                    _rows(hw[0], lambda r0, r1: _energy(_flat(c), _flat(s), inv, e, r0, r1))
                    e = _convolve(e, np.full(5, 0.2, np.float32))
                _rows(hw[0], lambda r0, r1: _add_scale(_flat(c), _flat(s), e, limit, gain, _flat(out), r0, r1))
                c = s
            out += c
            d = out
        return d if p["detail"] == 1.0 else d * np.float32(p["detail"])

    def _shape_tone(self, t, p, step, oy=0, ox=0):
        s = p["smooth"] / step
        if s >= 0.3:
            # A plain blur would spread every bright star over the sky around it; this one
            # evens out what differs little and leaves stars and edges where they are.
            t = np.ascontiguousarray(t)
            t = bilateral(t, self._seen(t), s, 0.05, oy, ox)
        if p["color"] != 1.0 and t.ndim == 3:
            grey = _luma(t)[..., None]
            t = grey + (t - grey) * np.float32(p["color"])
        return t

    def shaped(self, p, rect, step=1, raw=None):
        """(detail, tone) of a rectangle with everything applied; they add up to the result.
        `raw`: what layers() gave for it with pad=self.pad_for(p, step), if that is at hand."""
        d, t, top, left = raw or self.layers(p, rect, step, self.pad_for(p, step))
        h, w = -(-rect[1] // step) - rect[0] // step, -(-rect[3] // step) - rect[2] // step
        cut = (slice(top, top + h), slice(left, left + w))
        return (self._shape_detail(d, p, step)[cut],
                self._shape_tone(t, p, step, rect[0] // step - top, rect[2] // step - left)[cut])

    @staticmethod
    def pad_for(p, step) -> int:
        return int(math.ceil(4.0 * p["smooth"] / step)) + 2 * (2 ** _SCALES - 1) + 3

    def result(self, p, rect, step=1, raw=None):
        d, t = self.shaped(p, rect, step, raw)
        return np.clip(d + t, 0.0, 1.0)

    def render(self, p, what=("result",), progress=None, cancelled=None):
        """Whole images, strip by strip: "result", or "detail" / "tone" with everything applied.
        None when cancelled."""
        out = {k: np.empty(self.x.shape, np.float32) for k in what}
        if tuple(what) == ("result",) and is_neutral(p) and not any(c is not None for c in self.changes.values()):
            np.clip(self.x, 0.0, 1.0, out=out["result"])    # nothing to do: not even a rounding
            return out
        rows = max(_STRIP, 3 * self._reach(p, 1))
        for y in range(0, self.h, rows):
            if cancelled is not None and cancelled():
                return None
            end = min(self.h, y + rows)
            d, t = self.shaped(p, (y, end, 0, self.w))
            if "result" in out:
                np.clip(d + t, 0.0, 1.0, out=out["result"][y:end])
            if "detail" in out:
                out["detail"][y:end] = d
            if "tone" in out:
                out["tone"][y:end] = t
            if progress is not None:
                progress(end / self.h)
        return out


# ─── the tool ─────────────────────────────────────────────────────────────────

def core(image: np.ndarray, preset: dict, tc: ToolContext) -> np.ndarray:
    p = resolve_params(preset)
    if is_neutral(p):
        tc.warn("Frequency Separation: detail, fine, denoise, smooth and color are all at their neutral "
                "values, so nothing changes")
    sep = Separation(image)
    tc.info["mono"] = sep.x.ndim == 2
    return sep.render(p)["result"]


core.resolve_params = resolve_params


def step_name(p: dict, masked: bool) -> str:
    return "Frequency Separation" + (" (masked)" if masked else "")


def summary(p: dict) -> str:
    """What was set, on one line, for the console."""
    parts = [f"{p['method']}, radius {p['radius']:g} px"
             + (f", tolerance {p['tolerance']:g} %" if p["method"] == "bilateral" else "")]
    for key, text in (("detail", "detail x{:g}"), ("fine", "fine x{:g}"), ("denoise", "denoise {:g}"),
                      ("smooth", "tone smoothed {:g} px"), ("color", "tone colour x{:g}")):
        if p[key] != NEUTRAL[key]:
            parts.append(text.format(p[key]))
    return ", ".join(parts)


def log_line(p: dict, masked: bool) -> str:
    return f"Frequency Separation ({summary(resolve_params(p))}){' (masked)' if masked else ''}"


def describe(p: dict, tc: ToolContext, masked: bool) -> None:
    from setiastro.saspro.process_console import detail
    p = resolve_params(p)
    how = {"gaussian": "Gaussian(x, σ = {r:g} px)", "median": "median(x, {k}×{k} window)",
           "bilateral": "bilateral(x, σ = {r:g} px, tolerance {t:g} %)"}[p["method"]]
    lines = ["tone = " + how.format(r=p["radius"], k=2 * round(p["radius"]) + 1, t=p["tolerance"]),
             "detail = x − tone"]
    if p["denoise"] or p["fine"] != 1.0:
        lines.append(f"detail, scales of 1, 2 and 4 px: noise reduction {p['denoise']:g}, strength × {p['fine']:g}")
    if p["detail"] != 1.0:
        lines.append(f"detail × {p['detail']:g}")
    if p["smooth"]:
        lines.append(f"tone smoothed, σ = {p['smooth']:g} px")
    if p["color"] != 1.0 and not tc.info.get("mono"):
        lines.append(f"tone colour saturation × {p['color']:g}")
    lines += list(tc.info.get("changes") or [])
    lines.append("out = clip(tone + detail, 0, 1)" + ("   masked: out = m·out + (1 − m)·x" if masked else ""))
    detail(*lines)


SPEC = DECL.bind(core=core, step_name=step_name, describe=describe, log_line=log_line)
