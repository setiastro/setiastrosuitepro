# src/setiastro/saspro/blink_display.py
"""Blink's 8-bit display frames, built from its stored uint16 frames, fast.

Every frame change in Blink builds a display frame on the GUI thread. Serial
numpy took ~150 ms per 26 MP colour frame for the plain view and ~2.3 s with
Aggressive Stretch (a user saw 2 s per arrow press). Here the same arithmetic
runs in numba kernels over all cores, with a threaded-numpy fallback.

Both give the same bytes as the serial numpy code they replace:
  plain:       (stored >> 8).astype(uint8)
  aggressive:  base01 = stored / 65535 (or / 255 for uint8), float32
               mono:   disp01 = boost(base01)
               colour: lum = base01.mean(axis=2)
                       disp01 = clip(base01 * boost(lum) / (lum + 1e-6), 0, 1)
               (disp01 * 255).astype(uint8)
  boost(v) = clip(arcsinh(k * (v - min) / (max - min)) / arcsinh(k), 0, 1),
             k = max(1, 1.25 * strength); v itself if max <= min + 1e-8.

The kernels keep numpy's float32 arithmetic step for step: every constant is
the float32 numpy would cast a Python float to, mean(axis=2) is ((r+g)+b)/3
(what numpy 1.24 and 2.2 both compute), and arcsinh is the C library's
asinhf, as in numpy's scalar loop. Measured identical on Windows, numpy 2.2;
a platform where numpy vectorizes arcsinh differently could differ by 1 level
on the odd pixel, which nobody can see.
"""
from __future__ import annotations

import math

import numpy as np

try:
    from numba import njit, prange
    _HAVE_NUMBA = True
except Exception:                                   # pragma: no cover
    _HAVE_NUMBA = False

# Set when a kernel fails once (e.g. no compiler cache dir and no JIT); the
# threaded-numpy path is used from then on.
_NUMBA_BROKEN = False


def _constants(strength: float, mn: float, mx: float):
    """The float32 values numpy uses for the boost's Python-float constants."""
    flat = mx <= mn + 1e-8
    k = max(1.0, float(strength) * 1.25)
    inv_range = 1.0 / (mx - mn) if not flat else 0.0
    inv_ak = 1.0 / float(np.arcsinh(k))
    f = np.float32
    return flat, f(mn), f(inv_range), f(k), f(inv_ak)


# ── numba kernels ───────────────────────────────────────────────────────────
if _HAVE_NUMBA:

    @njit(parallel=True, cache=True)
    def _plain_nb(stored, out):
        flat_in = stored.ravel()
        flat_out = out.ravel()
        n = flat_in.size
        nblk = (n + 65535) // 65536
        for b in prange(nblk):
            lo = b * 65536
            hi = min(n, lo + 65536)
            for i in range(lo, hi):
                flat_out[i] = np.uint8(flat_in[i] >> 8)

    @njit(parallel=True, cache=True)
    def _mono_minmax_nb(stored, scale, rlo, rhi):
        H, W = stored.shape
        for i in prange(H):
            lo = np.float32(np.inf)
            hi = np.float32(-np.inf)
            for j in range(W):
                v = np.float32(stored[i, j]) / scale
                if v < lo:
                    lo = v
                if v > hi:
                    hi = v
            rlo[i] = lo
            rhi[i] = hi

    @njit(parallel=True, cache=True)
    def _lum_minmax_nb(stored, scale, lum, rlo, rhi):
        H, W, C = stored.shape
        nc = np.float32(C)
        for i in prange(H):
            lo = np.float32(np.inf)
            hi = np.float32(-np.inf)
            for j in range(W):
                s = np.float32(stored[i, j, 0]) / scale
                for c in range(1, C):
                    s = s + np.float32(stored[i, j, c]) / scale
                v = s / nc
                lum[i, j] = v
                if v < lo:
                    lo = v
                if v > hi:
                    hi = v
            rlo[i] = lo
            rhi[i] = hi

    @njit(inline="always")
    def _boost1(v, mn, inv_range, k, inv_ak):
        y = (v - mn) * inv_range
        y = y * k
        y = np.float32(math.asinh(y))
        y = y * inv_ak
        if y < np.float32(0.0):
            y = np.float32(0.0)
        elif y > np.float32(1.0):
            y = np.float32(1.0)
        return y

    @njit(parallel=True, cache=True)
    def _mono_out_nb(stored, scale, flat, mn, inv_range, k, inv_ak, out):
        H, W = stored.shape
        f255 = np.float32(255.0)
        for i in prange(H):
            for j in range(W):
                v = np.float32(stored[i, j]) / scale
                if not flat:
                    v = _boost1(v, mn, inv_range, k, inv_ak)
                out[i, j] = np.uint8(v * f255)

    @njit(parallel=True, cache=True)
    def _rgb32_from_rgb_nb(src, dst):
        # Format_RGB32 is 0xffRRGGBB per pixel: bytes B, G, R, 255 in memory.
        H, W, _ = src.shape
        for i in prange(H):
            for j in range(W):
                o = 4 * j
                dst[i, o] = src[i, j, 2]
                dst[i, o + 1] = src[i, j, 1]
                dst[i, o + 2] = src[i, j, 0]
                dst[i, o + 3] = 255

    @njit(parallel=True, cache=True)
    def _rgb32_from_grey_nb(src, dst):
        H, W = src.shape
        for i in prange(H):
            for j in range(W):
                o = 4 * j
                v = src[i, j]
                dst[i, o] = v
                dst[i, o + 1] = v
                dst[i, o + 2] = v
                dst[i, o + 3] = 255

    @njit(parallel=True, cache=True)
    def _colour_out_nb(stored, lum, scale, flat, mn, inv_range, k, inv_ak, out):
        H, W, C = stored.shape
        f255 = np.float32(255.0)
        eps = np.float32(1e-6)
        zero = np.float32(0.0)
        one = np.float32(1.0)
        for i in prange(H):
            for j in range(W):
                l = lum[i, j]
                b = l
                if not flat:
                    b = _boost1(l, mn, inv_range, k, inv_ak)
                g = b / (l + eps)
                for c in range(C):
                    v = (np.float32(stored[i, j, c]) / scale) * g
                    if v < zero:
                        v = zero
                    elif v > one:
                        v = one
                    out[i, j, c] = np.uint8(v * f255)


def _numba_lock():
    try:
        from setiastro.saspro.legacy.numba_utils import NUMBA_PARALLEL_LOCK
        return NUMBA_PARALLEL_LOCK
    except Exception:                               # pragma: no cover
        import contextlib
        return contextlib.nullcontext()


def _plain_numba(stored):
    out = np.empty(stored.shape, dtype=np.uint8)
    with _numba_lock():
        _plain_nb(np.ascontiguousarray(stored), out)
    return out


def _aggressive_numba(stored, strength):
    stored = np.ascontiguousarray(stored)
    scale = np.float32(255.0 if stored.dtype == np.uint8 else 65535.0)
    H = stored.shape[0]
    rlo = np.empty(H, dtype=np.float32)
    rhi = np.empty(H, dtype=np.float32)
    out = np.empty(stored.shape, dtype=np.uint8)
    with _numba_lock():
        if stored.ndim == 2:
            _mono_minmax_nb(stored, scale, rlo, rhi)
            flat, mn, inv_range, k, inv_ak = _constants(
                strength, float(rlo.min()), float(rhi.max()))
            _mono_out_nb(stored, scale, flat, mn, inv_range, k, inv_ak, out)
        else:
            lum = np.empty(stored.shape[:2], dtype=np.float32)
            _lum_minmax_nb(stored, scale, lum, rlo, rhi)
            flat, mn, inv_range, k, inv_ak = _constants(
                strength, float(rlo.min()), float(rhi.max()))
            _colour_out_nb(stored, lum, scale, flat, mn, inv_range, k, inv_ak, out)
    return out


# ── threaded numpy (fallback, and the reference the kernels match) ───────────

def _block_rows(width: int) -> int:
    """Rows per block: ~256K pixels, so a block's whole chain stays in cache."""
    return max(8, (1 << 18) // max(1, int(width)))


def _plain_numpy(stored):
    from setiastro.saspro.widgets.image_utils import run_row_blocks
    out = np.empty(stored.shape, dtype=np.uint8)

    def _rows(r0, r1):
        out[r0:r1] = stored[r0:r1] >> 8      # < 256, so the cast is exact

    run_row_blocks(stored.shape[0], _rows, block=_block_rows(stored.shape[1]))
    return out


def _aggressive_numpy(stored, strength):
    from setiastro.saspro.widgets.image_utils import run_row_blocks
    scale = 255.0 if stored.dtype == np.uint8 else 65535.0
    H, W = stored.shape[:2]
    block = _block_rows(W)
    colour = stored.ndim == 3

    def _base01(r0, r1):
        return stored[r0:r1].astype(np.float32) / scale

    # Frame-wide min / max of what gets boosted (base01 for mono, its
    # luminance for colour), combined from per-block results: exact.
    lum = np.empty((H, W), dtype=np.float32) if colour else None
    nblk = (H + block - 1) // block
    los = [None] * nblk
    his = [None] * nblk

    def _stats(r0, r1):
        if colour:
            v = lum[r0:r1] = _base01(r0, r1).mean(axis=2).astype(np.float32)
        else:
            v = _base01(r0, r1)
        los[r0 // block] = v.min()
        his[r0 // block] = v.max()

    run_row_blocks(H, _stats, block=block)
    mn = float(min(los))
    mx = float(max(his))
    flat = mx <= mn + 1e-8          # the boost hands its input back unchanged
    k = max(1.0, float(strength) * 1.25)
    inv_range = 1.0 / (mx - mn) if not flat else 0.0
    inv_ak = 1.0 / float(np.arcsinh(k))

    def _boost(x):
        if flat:
            return x
        y = (x - mn) * inv_range
        np.multiply(y, k, out=y)
        np.arcsinh(y, out=y)
        y *= inv_ak
        np.clip(y, 0.0, 1.0, out=y)
        return y

    out = np.empty(stored.shape, dtype=np.uint8)

    def _rows(r0, r1):
        x = _base01(r0, r1)
        if colour:
            l = lum[r0:r1]
            gain = _boost(l) / (l + 1e-6)
            disp = np.clip(x * gain[..., None], 0.0, 1.0)
        else:
            disp = _boost(x)
        out[r0:r1] = (disp * 255.0).astype(np.uint8)

    run_row_blocks(H, _rows, block=block)
    return out


# ── public ───────────────────────────────────────────────────────────────────

def plain_u8(stored: np.ndarray) -> np.ndarray:
    """Display frame for a uint16 stored frame: its high byte."""
    global _NUMBA_BROKEN
    if _HAVE_NUMBA and not _NUMBA_BROKEN:
        try:
            return _plain_numba(stored)
        except Exception as e:                      # pragma: no cover
            _NUMBA_BROKEN = True
            print(f"[Blink] display kernel failed, using numpy: {e!r}")
    return _plain_numpy(stored)


def aggressive_u8(stored: np.ndarray, strength: float) -> np.ndarray:
    """Aggressive Stretch display frame for a uint8 / uint16 stored frame."""
    global _NUMBA_BROKEN
    if _HAVE_NUMBA and not _NUMBA_BROKEN:
        try:
            return _aggressive_numba(stored, strength)
        except Exception as e:                      # pragma: no cover
            _NUMBA_BROKEN = True
            print(f"[Blink] display kernel failed, using numpy: {e!r}")
    return _aggressive_numpy(stored, strength)


def qimage_rgb32(frame: np.ndarray):
    """A Format_RGB32 QImage of an 8-bit display frame (H x W grey, or
    H x W x 3 RGB), or None for any other shape.

    The pixels are written straight into memory the QImage allocated and
    owns, so nothing outside Qt has to stay alive for it. QPixmap.fromImage
    shares an RGB32 image's pixels instead of converting them: on a 26 MP
    colour frame that saves the ~20 ms bytes copy and the ~35 ms RGB888 to
    RGB32 conversion QPixmap.fromImage did on every frame change.
    """
    from PyQt6.QtGui import QImage

    if frame is None or frame.dtype != np.uint8:
        return None
    if frame.ndim == 3 and frame.shape[2] == 1:
        frame = frame[..., 0]
    if not (frame.ndim == 2 or (frame.ndim == 3 and frame.shape[2] == 3)):
        return None
    H, W = frame.shape[:2]
    img = QImage(W, H, QImage.Format.Format_RGB32)
    if img.isNull():
        return None
    ptr = img.bits()
    ptr.setsize(img.sizeInBytes())
    dst = np.frombuffer(ptr, dtype=np.uint8).reshape(H, img.bytesPerLine())
    if not dst.flags.writeable:                     # pragma: no cover
        return None
    src = np.ascontiguousarray(frame)

    global _NUMBA_BROKEN
    if _HAVE_NUMBA and not _NUMBA_BROKEN:
        try:
            with _numba_lock():
                if src.ndim == 2:
                    _rgb32_from_grey_nb(src, dst)
                else:
                    _rgb32_from_rgb_nb(src, dst)
            return img
        except Exception as e:                      # pragma: no cover
            _NUMBA_BROKEN = True
            print(f"[Blink] display kernel failed, using numpy: {e!r}")
    px = dst[:, :4 * W].reshape(H, W, 4)
    if src.ndim == 2:
        px[..., 0] = src
        px[..., 1] = src
        px[..., 2] = src
    else:
        px[..., 0] = src[..., 2]
        px[..., 1] = src[..., 1]
        px[..., 2] = src[..., 0]
    px[..., 3] = 255
    return img
