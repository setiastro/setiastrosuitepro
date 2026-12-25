# src/setiastro/saspro/drizzle_poly.py
# Copyright (c) Franklin Marek / SetiAstro (www.setiastro.com). GPLv3.
"""Drizzle from the original pixels when registration used a polynomial.

WHY
---
Registration resamples a frame with ONE map, reference pixel -> raw pixel,
because that is the direction cv2.remap reads. Drizzle works the other way:
it takes every RAW pixel and needs to know where it lands on the reference.
For an affine or a homography that is a 3x3 matrix, and every deposit kernel
(numba mono and colour, the GPU accumulator) takes exactly that.

A polynomial has no matrix. The alignment thread used to hand drizzle the
rough affine of the refinement passes in its place, so a poly3 / poly4 frame
was drizzled with the polynomial left out: raw pixels placed by an affine
that is a pixel or more off in the corners of a full-frame sensor, and the
stars there came out doubled.

HOW
---
The registration polynomial is inverted numerically on a coarse grid of raw
pixels (Newton, to about 1e-9 px), and the inverse is split in two:

    landing(x, y) = base(x, y) + leftover(x, y)

`base` is the best-fit affine, a 3x3 like any other. `leftover` is what the
polynomial adds on top of it: a fraction of a pixel to a few pixels, smooth,
kept on the grid and read bilinearly. The kernels keep their 3x3 arithmetic
and add one small lookup, so a frame without a polynomial takes exactly the
path it always took, and any later non-matrix model only has to supply a
grid.

It is the inverse of THE registration polynomial, not a second fit in the
other direction. The rejection maps and the AFN maps were computed on frames
resampled with that polynomial, so drizzle has to place the pixels with the
same one.

The grid is checked, not assumed: the exact inverse is compared with the
bilinear read at cell centres, and the cell is halved until they agree to
`tol` (5e-4 px by default, under the float32 precision of the deposit's own
3x3 arithmetic at the edge of a 60 MP frame).

WHAT IS STORED
--------------
The polynomial itself, as a flat float64 vector (`pack` / `unpack`): format,
order, the normalisation of the reference coordinates, the raw frame's size
and the two coefficient sets. That is what travels in memory, in the .sasd
(POLY / POLYX / POLYY lines) and in the aligned frame's header stamp
(SASDZP* cards). The grid is rebuilt from it when a frame is deposited.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

__all__ = [
    "PolyModel", "ForwardMap",
    "pack", "unpack", "xform", "model_of", "affine_of",
    "sasd_lines", "from_sasd", "header_cards", "from_header",
    "ref_to_raw", "forward_map", "mask_to_raw",
]

FORMAT = 1.0
_HEAD = 7                 # format, order, x0, y0, half, raw_w, raw_h
DEFAULT_CELL = 32.0       # raw pixels between grid nodes
MIN_CELL = 4.0
DEFAULT_TOL = 5e-4        # px: bilinear read vs the exact inverse
_CONVERGED = 1e-6         # px: Newton residual of a node that counts as solved


def powers(order: int):
    """(i, j) exponents of every x^i * y^j term with i + j <= order.

    The order of the terms is part of FORMAT 1: it is the order
    star_alignment._poly_powers produces and the coefficients are stored in.
    """
    return [(i, j) for i in range(order + 1) for j in range(order + 1 - i)]


def n_terms(order: int) -> int:
    return (order + 1) * (order + 2) // 2


@dataclass
class PolyModel:
    """reference pixel -> raw pixel, as registration fitted it."""
    order: int
    x0: float            # reference coordinates are normalised as
    y0: float            # ((X - x0) / half, (Y - y0) / half)
    half: float
    raw_w: int           # size of the frame the polynomial points into
    raw_h: int
    cx: np.ndarray       # n_terms(order) coefficients for raw x
    cy: np.ndarray       # ... and for raw y


@dataclass
class ForwardMap:
    """raw pixel -> reference pixel: `base` plus a bilinear `grid`."""
    base: np.ndarray     # (3, 3) float64 affine, raw -> reference
    grid: np.ndarray     # (gh, gw, 2) float32 leftover (dx, dy) in reference px;
    cell: float          # node (j, i) sits on raw pixel (i * cell, j * cell)
    max_shift: float     # largest leftover on the grid, px
    interp_err: float    # bilinear read vs exact inverse at cell centres, px


# ════════════════════════════════════════════════════════════════════════
#  The stored form
# ════════════════════════════════════════════════════════════════════════

def pack(order, x0, y0, half, raw_w, raw_h, cx, cy) -> np.ndarray:
    """One flat float64 vector holding the whole polynomial."""
    order = int(order)
    n = n_terms(order)
    cx = np.asarray(cx, np.float64).reshape(-1)
    cy = np.asarray(cy, np.float64).reshape(-1)
    if cx.size != n or cy.size != n:
        raise ValueError(f"order {order} takes {n} coefficients, got {cx.size} and {cy.size}")
    head = np.array([FORMAT, order, x0, y0, half, int(raw_w), int(raw_h)], np.float64)
    return np.concatenate([head, cx, cy])


def unpack(vec) -> Optional[PolyModel]:
    """PolyModel from `pack`'s vector, or None when it is not one."""
    if isinstance(vec, PolyModel):
        return vec
    if vec is None:
        return None
    try:
        v = np.asarray(vec, np.float64).reshape(-1)
    except Exception:
        return None
    if v.size < _HEAD or not np.all(np.isfinite(v)) or v[0] != FORMAT:
        return None
    order = int(round(v[1]))
    if order < 1 or order > 8:
        return None
    n = n_terms(order)
    if v.size != _HEAD + 2 * n or not (v[4] > 0.0) or v[5] < 2 or v[6] < 2:
        return None
    return PolyModel(order, float(v[2]), float(v[3]), float(v[4]),
                     int(round(v[5])), int(round(v[6])),
                     v[_HEAD:_HEAD + n].copy(), v[_HEAD + n:].copy())


def xform(affine23, packed) -> dict:
    """The value that rides beside the kind in drizzle_xforms for a polynomial.

    'affine' is the base registration (raw -> reference, 2x3). It is what
    auto crop and the dither analysis read, and nothing places pixels with
    it. 'poly' is `pack`'s vector.
    """
    d = {"poly": np.asarray(packed, np.float64).reshape(-1)}
    if affine23 is not None:
        try:
            d["affine"] = np.asarray(affine23, np.float64).reshape(2, 3)
        except Exception:
            pass
    return d


def model_of(X) -> Optional[PolyModel]:
    """The polynomial inside a drizzle_xforms value, or None."""
    if isinstance(X, dict):
        return unpack(X.get("poly"))
    return None


def affine_of(X) -> Optional[np.ndarray]:
    """The base 2x3 inside a drizzle_xforms value, or None."""
    if isinstance(X, dict):
        A = X.get("affine")
        if A is not None:
            try:
                return np.asarray(A, np.float64).reshape(2, 3)
            except Exception:
                return None
    return None


def sasd_lines(X) -> list:
    """POLY / POLYX / POLYY lines for a .sasd block, or [] without a model."""
    m = model_of(X) if isinstance(X, dict) else unpack(X)
    if m is None:
        return []
    f = lambda a: ", ".join(repr(float(v)) for v in a)
    return [
        f"POLY: {int(FORMAT)}, {m.order}, {f([m.x0, m.y0, m.half])}, {m.raw_w}, {m.raw_h}",
        f"POLYX: {f(m.cx)}",
        f"POLYY: {f(m.cy)}",
    ]


def from_sasd(head, xs, ys) -> Optional[np.ndarray]:
    """`pack`'s vector from the numbers of the three lines, or None."""
    try:
        head = [float(v) for v in head]
        if len(head) != _HEAD:
            return None
        vec = np.array(list(head) + [float(v) for v in xs] + [float(v) for v in ys],
                       np.float64)
    except Exception:
        return None
    return vec if unpack(vec) is not None else None


def header_cards(packed) -> list:
    """(keyword, value, comment) cards that hold the vector in a FITS header."""
    v = np.asarray(packed, np.float64).reshape(-1)
    if unpack(v) is None or v.size > 100:
        return []
    cards = [("SASDZPN", int(v.size), "Drizzle polynomial: number of values")]
    for i, val in enumerate(v):
        cards.append((f"SASDZP{i:02d}", float(val), f"Drizzle polynomial value {i}"))
    return cards


def from_header(hdr) -> Optional[np.ndarray]:
    """`pack`'s vector from SASDZP* cards, or None."""
    try:
        n = int(hdr.get("SASDZPN", 0) or 0)
        if n < _HEAD or n > 100:
            return None
        vals = []
        for i in range(n):
            val = hdr.get(f"SASDZP{i:02d}", None)
            if val is None:
                return None
            vals.append(float(val))
        vec = np.asarray(vals, np.float64)
    except Exception:
        return None
    return vec if unpack(vec) is not None else None


# ════════════════════════════════════════════════════════════════════════
#  Evaluation and inverse
# ════════════════════════════════════════════════════════════════════════

def _eval(m: PolyModel, X, Y, jac: bool = False):
    """Raw (x, y) of reference (X, Y); with jac also d(x, y) / d(X, Y)."""
    nx = (np.asarray(X, np.float64) - m.x0) / m.half
    ny = (np.asarray(Y, np.float64) - m.y0) / m.half
    px = [np.ones_like(nx)]
    py = [np.ones_like(ny)]
    for _ in range(m.order):
        px.append(px[-1] * nx)
        py.append(py[-1] * ny)
    x = np.zeros_like(nx)
    y = np.zeros_like(nx)
    if jac:
        xX = np.zeros_like(nx); xY = np.zeros_like(nx)
        yX = np.zeros_like(nx); yY = np.zeros_like(nx)
    for k, (i, j) in enumerate(powers(m.order)):
        t = px[i] * py[j]
        x += m.cx[k] * t
        y += m.cy[k] * t
        if jac:
            if i:
                d = i * px[i - 1] * py[j]
                xX += m.cx[k] * d
                yX += m.cy[k] * d
            if j:
                d = j * px[i] * py[j - 1]
                xY += m.cx[k] * d
                yY += m.cy[k] * d
    if not jac:
        return x, y
    s = 1.0 / m.half
    return x, y, xX * s, xY * s, yX * s, yY * s


def ref_to_raw(model, X, Y):
    """The registration polynomial itself: reference pixel -> raw pixel."""
    m = unpack(model)
    if m is None:
        raise ValueError("not a polynomial model")
    return _eval(m, X, Y)


def _invert(m: PolyModel, xr, yr, iters: int = 40):
    """Reference (X, Y) whose polynomial image is raw (xr, yr).

    Newton from the inverse of the polynomial's own linear terms. Returns
    X, Y and a mask of the points that solved, or None when the linear part
    cannot be inverted at all.
    """
    xr = np.asarray(xr, np.float64)
    yr = np.asarray(yr, np.float64)
    pw = powers(m.order)
    k00, k10, k01 = pw.index((0, 0)), pw.index((1, 0)), pw.index((0, 1))
    a, b = m.cx[k10], m.cx[k01]
    c, d = m.cy[k10], m.cy[k01]
    det = a * d - b * c
    if not np.isfinite(det) or abs(det) < 1e-12:
        return None
    ex = xr - m.cx[k00]
    ey = yr - m.cy[k00]
    X = m.x0 + m.half * (d * ex - b * ey) / det
    Y = m.y0 + m.half * (-c * ex + a * ey) / det
    # one step may not carry a point further than the frame is wide: a node
    # far outside the reference, where the polynomial folds, then fails
    # cleanly instead of running away
    lim = 2.0 * float(max(m.raw_w, m.raw_h, 2.0 * m.half))
    with np.errstate(all="ignore"):
        for _ in range(int(iters)):
            fx, fy, xX, xY, yX, yY = _eval(m, X, Y, jac=True)
            rx = fx - xr
            ry = fy - yr
            dj = xX * yY - xY * yX
            dj = np.where(np.abs(dj) > 1e-12, dj, np.nan)
            sx = np.clip((yY * rx - xY * ry) / dj, -lim, lim)
            sy = np.clip((-yX * rx + xX * ry) / dj, -lim, lim)
            X = X - sx
            Y = Y - sy
            step = np.nanmax(np.maximum(np.abs(sx), np.abs(sy))) if sx.size else 0.0
            if not np.isfinite(step) or step < 1e-10:
                break
        fx, fy = _eval(m, X, Y)
        good = np.hypot(fx - xr, fy - yr) < _CONVERGED
    good &= np.isfinite(X) & np.isfinite(Y)
    return X, Y, good


def _bilinear(grid, cell, x, y):
    """The kernels' own lookup, in float64, for points (x, y) in raw pixels."""
    gh, gw = grid.shape[:2]
    fx = np.asarray(x, np.float64) / cell
    fy = np.asarray(y, np.float64) / cell
    i0 = np.clip(np.floor(fx).astype(np.int64), 0, gw - 2)
    j0 = np.clip(np.floor(fy).astype(np.int64), 0, gh - 2)
    tx = (fx - i0)[..., None]
    ty = (fy - j0)[..., None]
    g = grid.astype(np.float64, copy=False)
    top = g[j0, i0] * (1.0 - tx) + g[j0, i0 + 1] * tx
    bot = g[j0 + 1, i0] * (1.0 - tx) + g[j0 + 1, i0 + 1] * tx
    return top * (1.0 - ty) + bot * ty


def _fill_from_neighbours(r, good):
    """Give every unsolved node the mean of its solved neighbours, outward."""
    r = r.copy()
    good = good.copy()
    for _ in range(int(max(r.shape[:2])) + 1):
        if good.all():
            break
        acc = np.zeros_like(r)
        cnt = np.zeros(good.shape, np.float64)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                src_y = slice(max(0, -dy), r.shape[0] - max(0, dy))
                dst_y = slice(max(0, dy), r.shape[0] - max(0, -dy))
                src_x = slice(max(0, -dx), r.shape[1] - max(0, dx))
                dst_x = slice(max(0, dx), r.shape[1] - max(0, -dx))
                g = good[src_y, src_x]
                acc[dst_y, dst_x] += np.where(g[..., None], r[src_y, src_x], 0.0)
                cnt[dst_y, dst_x] += g
        new = (~good) & (cnt > 0)
        if not new.any():
            break
        r[new] = acc[new] / cnt[new][:, None]
        good |= new
    return r


def forward_map(model, raw_hw=None, ref_hw=None, cell: float = DEFAULT_CELL,
                tol: float = DEFAULT_TOL):
    """Where each raw pixel lands on the reference: (ForwardMap, note).

    Returns (None, reason) when the polynomial cannot be inverted over the
    part of the frame that reaches the reference. The caller then deposits
    the registered frame instead; nothing is placed with a guess.

    raw_hw: (H, W) of the pixels about to be deposited; it must be the frame
            the polynomial was fitted to.
    ref_hw: (H, W) of the reference. With it a node may fail to solve as long
            as it lands well outside the reference (a frame dithered far off
            it, where the polynomial is extrapolating); without it every node
            has to solve.
    """
    m = unpack(model)
    if m is None:
        return None, "no polynomial stored"
    H, W = (int(raw_hw[0]), int(raw_hw[1])) if raw_hw is not None else (m.raw_h, m.raw_w)
    if (H, W) != (m.raw_h, m.raw_w):
        return None, (f"the pixels are {W}x{H} but the polynomial was fitted to "
                      f"a {m.raw_w}x{m.raw_h} frame")
    cell = float(cell)
    last = None
    while True:
        gw = max(2, int(math.ceil((W - 1) / cell)) + 1)
        gh = max(2, int(math.ceil((H - 1) / cell)) + 1)
        xn, yn = np.meshgrid(np.arange(gw, dtype=np.float64) * cell,
                             np.arange(gh, dtype=np.float64) * cell)
        sol = _invert(m, xn, yn)
        if sol is None:
            return None, "the polynomial has no usable linear part"
        X, Y, good = sol
        if int(good.sum()) < 6:
            return None, "the polynomial could not be inverted"

        # best-fit affine of the inverse, over the nodes that solved
        D = np.stack([xn[good], yn[good], np.ones(int(good.sum()))], axis=1)
        ax = np.linalg.lstsq(D, X[good], rcond=None)[0]
        ay = np.linalg.lstsq(D, Y[good], rcond=None)[0]
        bx = ax[0] * xn + ax[1] * yn + ax[2]
        by = ay[0] * xn + ay[1] * yn + ay[2]
        r = np.stack([np.where(good, X - bx, 0.0), np.where(good, Y - by, 0.0)], axis=-1)

        if not good.all():
            bad = ~good
            if ref_hw is None:
                return None, f"{int(bad.sum())} grid point(s) could not be inverted"
            rh, rw = int(ref_hw[0]), int(ref_hw[1])
            pad = 2.0 * cell
            on_ref = ((bx > -pad) & (bx < rw - 1 + pad) & (by > -pad) & (by < rh - 1 + pad))
            if (bad & on_ref).any():
                return None, (f"{int((bad & on_ref).sum())} grid point(s) on the "
                              f"reference could not be inverted")
            r = _fill_from_neighbours(r, good)

        grid = np.ascontiguousarray(r, dtype=np.float32)

        # the check: exact inverse vs the bilinear read, at cell centres
        ci = np.arange(gw - 1, dtype=np.float64)
        cj = np.arange(gh - 1, dtype=np.float64)
        si = max(1, int(math.ceil(ci.size / 64.0)))
        sj = max(1, int(math.ceil(cj.size / 64.0)))
        xc, yc = np.meshgrid(np.minimum((ci[::si] + 0.5) * cell, W - 1.0),
                             np.minimum((cj[::sj] + 0.5) * cell, H - 1.0))
        sol_c = _invert(m, xc, yc)
        err = 0.0
        if sol_c is not None and sol_c[2].any():
            Xc, Yc, gc = sol_c
            rr = _bilinear(grid, cell, xc, yc)
            ex = (ax[0] * xc + ax[1] * yc + ax[2] + rr[..., 0]) - Xc
            ey = (ay[0] * xc + ay[1] * yc + ay[2] + rr[..., 1]) - Yc
            err = float(np.max(np.hypot(ex, ey)[gc]))

        base = np.eye(3, dtype=np.float64)
        base[0] = ax
        base[1] = ay
        last = ForwardMap(base=base, grid=grid, cell=cell,
                          max_shift=float(np.max(np.hypot(grid[..., 0], grid[..., 1]))),
                          interp_err=err)
        if err <= tol or cell * 0.5 < MIN_CELL:
            break
        cell *= 0.5

    note = (f"grid {last.grid.shape[1]}x{last.grid.shape[0]} every {last.cell:g} px, "
            f"leftover up to {last.max_shift:.3f} px, read to {last.interp_err:.1e} px")
    return last, note


# ════════════════════════════════════════════════════════════════════════
#  Rejection masks: reference grid -> raw frame
# ════════════════════════════════════════════════════════════════════════

def mask_to_raw(mask_ref, fwd: ForwardMap, raw_hw, rows: int = 256, workers=None):
    """Boolean raw-frame mask: a raw pixel is set when the reference pixel it
    lands on is set in `mask_ref`.

    The same rule the 3x3 paths apply with warpAffine / warpPerspective and
    nearest-neighbour sampling, with the landing position taken from the
    full map. Done in strips so the two float32 coordinate planes never
    exist at full frame size (2 x 244 MB on a 61 MP sensor), and the strips
    run on a thread pool: every step is a cv2 call or a big numpy ufunc, and
    both release the GIL. Measured on 61 MP: 585 ms in one thread.
    """
    import os
    import cv2
    from concurrent.futures import ThreadPoolExecutor

    H, W = int(raw_hw[0]), int(raw_hw[1])
    src = np.ascontiguousarray(mask_ref, dtype=np.uint8)
    out = np.zeros((H, W), dtype=bool)
    if not src.any():
        return out
    b = np.asarray(fwd.base, np.float64)
    inv = 1.0 / float(fwd.cell)
    xs = np.arange(W, dtype=np.float32)
    bxx = (np.float32(b[0, 0]) * xs)[None, :]
    byx = (np.float32(b[1, 0]) * xs)[None, :]
    rows = max(16, int(rows))

    def _strip(y0):
        y1 = min(H, y0 + rows)
        # leftover on this strip: the grid, read bilinearly at every pixel.
        # WARP_INVERSE_MAP: the matrix takes a strip pixel to grid coords.
        S = np.array([[inv, 0.0, 0.0], [0.0, inv, y0 * inv]], np.float64)
        r = cv2.warpAffine(fwd.grid, S, (W, y1 - y0),
                           flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                           borderMode=cv2.BORDER_REPLICATE)
        ys = np.arange(y0, y1, dtype=np.float64)[:, None]
        mx = bxx + (b[0, 1] * ys + b[0, 2]).astype(np.float32)
        mx += r[..., 0]
        my = byx + (b[1, 1] * ys + b[1, 2]).astype(np.float32)
        my += r[..., 1]
        out[y0:y1] = cv2.remap(src, mx, my, cv2.INTER_NEAREST,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=0) != 0

    starts = list(range(0, H, rows))
    if workers is None:
        workers = max(1, min(8, (os.cpu_count() or 4) // 2))
    workers = max(1, min(int(workers), len(starts)))
    if workers == 1:
        for y0 in starts:
            _strip(y0)
        return out
    # the pool owns the cores for this phase; cv2's own threads would only
    # oversubscribe them. Process-wide, so it is put back whatever happens.
    prev = cv2.getNumThreads()
    cv2.setNumThreads(1)
    try:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            list(ex.map(_strip, starts))
    finally:
        cv2.setNumThreads(prev)
    return out
