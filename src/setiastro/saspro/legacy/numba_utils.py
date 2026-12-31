#src.setiastro.saspro.legacy.numba_utils.py
import numpy as np
from numba import njit, prange, get_num_threads
from numba.typed import List
import cv2 
import math
import os
import sys
import threading
# moved to abe_engine (Qt-free there; this package's __init__ pulls in Qt); re-exported for old callers
from setiastro.saspro.abe_engine import build_poly_terms, evaluate_polynomial  # noqa: F401

# ONE process-wide lock guarding EVERY entry into a numba parallel=True region.
# numba's threading layers (the workqueue layer in particular) are NOT safe to
# enter concurrently from multiple Python threads — doing so aborts the process
# ("Concurrent access has been detected"). This MUST be the same lock for
# debayer, stretch, and any other parallel kernel: two *different* parallel
# functions entered at the same time collide just as badly as one entered twice.
# prange still uses every core from a single call, so serializing the call costs
# no CPU parallelism — it only stops the oversubscription that was aborting.
# RLock (not Lock): stretch_color_image nests into stretch_mono_image, and both
# serialize on this same lock, so the same thread must be able to re-enter.
#
# WHY A LAZY PROXY (not a plain RLock/no-op chosen at import time):
# the real predictor of "will concurrent entry abort?" is numba's *resolved
# threading layer*, not the OS. Only 'tbb' and 'omp' are threadsafe; 'workqueue'
# is not, and numba falls back to workqueue on any box without tbb/omp — Linux
# (StellarMate/ARM) included, not just macOS. But numba.threading_layer() is not
# knowable until the first parallel region has run, which is usually AFTER this
# module is imported. Deciding at import time therefore mis-guesses, and any
# module that grabbed the lock object by reference (imageops.stretch) would be
# frozen to that wrong guess even after a runtime swap. So we defer the
# serialize-or-not decision to acquire time: one singleton object, never
# rebound, that consults the resolved layer on every __enter__. Import order
# and by-reference imports stop mattering.

# Layers safe to enter concurrently from multiple Python threads.
_THREADSAFE_LAYERS = ("tbb", "omp")

# Cache of the resolved threading-layer name (lowercased) once it's known.
_RESOLVED_THREADING_LAYER = None            # None = not resolved yet

# Force flag: None = auto (decide by resolved layer), True/False = forced.
def _env_force_serialize():
    #   SASPRO_NUMBA_SERIALIZE=1  -> always serialize (safe, slower)
    #   SASPRO_NUMBA_SERIALIZE=0  -> never serialize (fast)
    ev = os.environ.get("SASPRO_NUMBA_SERIALIZE", "").strip().lower()
    if ev in ("1", "true", "yes", "on"):
        return True
    if ev in ("0", "false", "no", "off"):
        return False
    return None

_FORCE_SERIALIZE = _env_force_serialize()


def record_numba_threading_layer(name) -> None:
    """Let the startup warmup — which resolves and logs the layer — push the
    authoritative name here. Makes the serialize decision deterministic even
    before numba.threading_layer() would answer on its own."""
    global _RESOLVED_THREADING_LAYER
    if name:
        _RESOLVED_THREADING_LAYER = str(name).strip().lower()


def _resolved_threading_layer():
    """Best-effort resolved layer name (lowercased), or None if not yet known.
    numba.threading_layer() raises until a parallel region has executed once."""
    global _RESOLVED_THREADING_LAYER
    if _RESOLVED_THREADING_LAYER is not None:
        return _RESOLVED_THREADING_LAYER
    try:
        import numba
        layer = str(numba.threading_layer()).strip().lower()
    except Exception:
        return None
    _RESOLVED_THREADING_LAYER = layer
    return layer


def numba_threading_layer_unsafe():
    """True  -> resolved layer is NOT threadsafe (workqueue): must serialize.
       False -> resolved layer is threadsafe (tbb/omp): no need to serialize.
       None  -> not resolved yet: caller should fall back to a platform guess."""
    layer = _resolved_threading_layer()
    if layer is None:
        return None
    return layer not in _THREADSAFE_LAYERS


def _effective_serialize() -> bool:
    """The live decision: explicit force wins; otherwise trust the resolved
    layer; while the layer is still unknown, fall back to the old OS heuristic
    (macOS has historically resolved to workqueue too)."""
    if _FORCE_SERIALIZE is not None:
        return _FORCE_SERIALIZE
    unsafe = numba_threading_layer_unsafe()
    if unsafe is not None:
        return unsafe
    return sys.platform == "darwin"


# Thread-local stack recording, per nested `with`, whether THAT enter acquired
# the RLock — so __exit__ releases exactly what __enter__ took even if the
# effective decision were to change between them.
_lock_tls = threading.local()


class _LazyNumbaLock:
    """Process-wide guard whose behavior is decided at acquire time, not import
    time. Serializes iff _effective_serialize() says so; otherwise a no-op so
    debayer / stretch run concurrently at full speed. Re-entrant when it does
    serialize (stretch_color nests into stretch_mono)."""
    __slots__ = ("_rlock",)

    def __init__(self):
        self._rlock = threading.RLock()

    def __enter__(self):
        acquired = False
        if _effective_serialize():
            self._rlock.acquire()
            acquired = True
        stack = getattr(_lock_tls, "stack", None)
        if stack is None:
            stack = _lock_tls.stack = []
        stack.append(acquired)
        return self

    def __exit__(self, exc_type, exc, tb):
        stack = getattr(_lock_tls, "stack", None)
        acquired = stack.pop() if stack else False
        if acquired:
            self._rlock.release()
        return False

    # Kept for the rare direct acquire()/release() caller. The decision is read
    # once here; pair these within a single serialize regime.
    def acquire(self, *a, **k):
        if _effective_serialize():
            return self._rlock.acquire(*a, **k)
        return True

    def release(self):
        try:
            self._rlock.release()
        except RuntimeError:
            pass  # wasn't held (no-op regime) — nothing to release


# Single instance, imported by name OR by reference — either is safe now.
NUMBA_PARALLEL_LOCK = _LazyNumbaLock()
_DEBAYER_LOCK = NUMBA_PARALLEL_LOCK


def numba_parallel_serialized() -> bool:
    """True when numba parallel entry is currently being serialized."""
    return _effective_serialize()


def set_numba_parallel_serialize(enabled) -> None:
    """Force serialization on/off at runtime, or pass None to return to auto
    (decide by the resolved threading layer). Because NUMBA_PARALLEL_LOCK is a
    single lazy object that re-reads this flag on every entry, the change
    reaches every caller — including modules that imported the lock object by
    reference — with no rebinding needed."""
    global _FORCE_SERIALIZE
    _FORCE_SERIALIZE = None if enabled is None else bool(enabled)

@njit(parallel=True, fastmath=True, cache=True)
def blend_add_numba(A, B, alpha):
    H, W, C = A.shape
    out = np.empty_like(A)
    for y in prange(H):
        for x in range(W):
            for c in range(C):
                v = A[y,x,c] + B[y,x,c] * alpha
                # clamp 0..1
                if v < 0.0: v = 0.0
                elif v > 1.0: v = 1.0
                out[y,x,c] = v
    return out

@njit(parallel=True, fastmath=True, cache=True)
def blend_subtract_numba(A, B, alpha):
    H, W, C = A.shape
    out = np.empty_like(A)
    for y in prange(H):
        for x in range(W):
            for c in range(C):
                v = A[y,x,c] - B[y,x,c] * alpha
                if v < 0.0: v = 0.0
                elif v > 1.0: v = 1.0
                out[y,x,c] = v
    return out

@njit(parallel=True, fastmath=True, cache=True)
def blend_multiply_numba(A, B, alpha):
    H, W, C = A.shape
    out = np.empty_like(A)
    for y in prange(H):
        for x in range(W):
            for c in range(C):
                v = (A[y,x,c] * (1-alpha)) + (A[y,x,c] * B[y,x,c] * alpha)
                if v < 0.0: v = 0.0
                elif v > 1.0: v = 1.0
                out[y,x,c] = v
    return out

@njit(parallel=True, fastmath=True, cache=True)
def blend_divide_numba(A, B, alpha):
    H, W, C = A.shape
    out = np.empty_like(A)
    eps = 1e-6
    for y in prange(H):
        for x in range(W):
            for c in range(C):
                # avoid division by zero
                b = A[y,x,c] / (B[y,x,c] + eps)
                # clamp f(A,B)
                if b < 0.0: b = 0.0
                elif b > 1.0: b = 1.0
                # mix with original
                v = A[y,x,c] * (1.0 - alpha) + b * alpha
                # clamp final
                if v < 0.0: v = 0.0
                elif v > 1.0: v = 1.0
                out[y,x,c] = v
    return out

@njit(parallel=True, fastmath=True, cache=True)
def blend_screen_numba(A, B, alpha):
    H, W, C = A.shape
    out = np.empty_like(A)
    for y in prange(H):
        for x in range(W):
            for c in range(C):
                # Screen: 1 - (1-A)*(1-B)
                b = 1.0 - (1.0 - A[y,x,c]) * (1.0 - B[y,x,c])
                if b < 0.0: b = 0.0
                elif b > 1.0: b = 1.0
                v = A[y,x,c] * (1.0 - alpha) + b * alpha
                if v < 0.0: v = 0.0
                elif v > 1.0: v = 1.0
                out[y,x,c] = v
    return out

@njit(parallel=True, fastmath=True, cache=True)
def blend_overlay_numba(A, B, alpha):
    H, W, C = A.shape
    out = np.empty_like(A)
    for y in prange(H):
        for x in range(W):
            for c in range(C):
                a = A[y,x,c]
                b_in = B[y,x,c]
                # Overlay: if a < .5: 2*a*b, else: 1 - 2*(1-a)*(1-b)
                if a <= 0.5:
                    b = 2.0 * a * b_in
                else:
                    b = 1.0 - 2.0 * (1.0 - a) * (1.0 - b_in)
                if b < 0.0: b = 0.0
                elif b > 1.0: b = 1.0
                v = a * (1.0 - alpha) + b * alpha
                if v < 0.0: v = 0.0
                elif v > 1.0: v = 1.0
                out[y,x,c] = v
    return out

@njit(parallel=True, fastmath=True, cache=True)
def blend_difference_numba(A, B, alpha):
    H, W, C = A.shape
    out = np.empty_like(A)
    for y in prange(H):
        for x in range(W):
            for c in range(C):
                # Difference: |A - B|
                b = A[y,x,c] - B[y,x,c]
                if b < 0.0: b = -b
                # clamp f(A,B) is redundant since abs() already ≥0; we cap above 1
                if b > 1.0: b = 1.0
                v = A[y,x,c] * (1.0 - alpha) + b * alpha
                if v < 0.0: v = 0.0
                elif v > 1.0: v = 1.0
                out[y,x,c] = v
    return out

@njit(parallel=True, fastmath=True, cache=True)
def rescale_image_numba(image, factor):
    """
    Custom rescale function using bilinear interpolation optimized with numba.
    Supports both mono (2D) and color (3D) images.
    """
    if image.ndim == 2:
        height, width = image.shape
        new_width = int(width * factor)
        new_height = int(height * factor)
        output = np.zeros((new_height, new_width), dtype=np.float32)
        for y in prange(new_height):
            for x in prange(new_width):
                src_x = x / factor
                src_y = y / factor
                x0, y0 = int(src_x), int(src_y)
                x1 = x0 + 1 if x0 + 1 < width else width - 1
                y1 = y0 + 1 if y0 + 1 < height else height - 1
                dx = src_x - x0
                dy = src_y - y0
                output[y, x] = (image[y0, x0] * (1 - dx) * (1 - dy) +
                                image[y0, x1] * dx * (1 - dy) +
                                image[y1, x0] * (1 - dx) * dy +
                                image[y1, x1] * dx * dy)
        return output
    else:
        height, width, channels = image.shape
        new_width = int(width * factor)
        new_height = int(height * factor)
        output = np.zeros((new_height, new_width, channels), dtype=np.float32)
        for y in prange(new_height):
            for x in prange(new_width):
                src_x = x / factor
                src_y = y / factor
                x0, y0 = int(src_x), int(src_y)
                x1 = x0 + 1 if x0 + 1 < width else width - 1
                y1 = y0 + 1 if y0 + 1 < height else height - 1
                dx = src_x - x0
                dy = src_y - y0
                for c in range(channels):
                    output[y, x, c] = (image[y0, x0, c] * (1 - dx) * (1 - dy) +
                                       image[y0, x1, c] * dx * (1 - dy) +
                                       image[y1, x0, c] * (1 - dx) * dy +
                                       image[y1, x1, c] * dx * dy)
        return output

@njit(parallel=True, fastmath=True, cache=True)
def bin2x2_numba(image):
    """
    Downsample the image by 2×2 via simple averaging (“integer binning”).
    Works on 2D (H×W) or 3D (H×W×C) arrays.  If dimensions aren’t even,
    the last row/column is dropped.
    """
    h, w = image.shape[:2]
    h2 = h // 2
    w2 = w // 2

    # allocate output
    if image.ndim == 2:
        out = np.empty((h2, w2), dtype=np.float32)
        for i in prange(h2):
            for j in prange(w2):
                # average 2×2 block
                s = image[2*i  , 2*j  ] \
                  + image[2*i+1, 2*j  ] \
                  + image[2*i  , 2*j+1] \
                  + image[2*i+1, 2*j+1]
                out[i, j] = s * 0.25
    else:
        c = image.shape[2]
        out = np.empty((h2, w2, c), dtype=np.float32)
        for i in prange(h2):
            for j in prange(w2):
                for k in range(c):
                    s = image[2*i  , 2*j  , k] \
                      + image[2*i+1, 2*j  , k] \
                      + image[2*i  , 2*j+1, k] \
                      + image[2*i+1, 2*j+1, k]
                    out[i, j, k] = s * 0.25

    return out

@njit(parallel=True, fastmath=True, cache=True)
def _bin_NxN_numba(image, n):
    """General integer binning by N×N averaging."""
    h, w = image.shape[:2]
    h2 = h // n
    w2 = w // n
    scale = 1.0 / (n * n)
    if image.ndim == 2:
        out = np.zeros((h2, w2), dtype=np.float32)
        for i in prange(h2):
            for j in prange(w2):
                s = 0.0
                for di in range(n):
                    for dj in range(n):
                        s += image[i*n + di, j*n + dj]
                out[i, j] = s * scale
    else:
        c = image.shape[2]
        out = np.zeros((h2, w2, c), dtype=np.float32)
        for i in prange(h2):
            for j in prange(w2):
                for k in range(c):
                    s = 0.0
                    for di in range(n):
                        for dj in range(n):
                            s += image[i*n + di, j*n + dj, k]
                    out[i, j, k] = s * scale
    return out


def _upsample_NxN(image: np.ndarray, n: int) -> np.ndarray:
    """Integer upsampling by pixel repetition using numpy repeat."""
    out = np.repeat(np.repeat(image, n, axis=0), n, axis=1)
    return np.ascontiguousarray(out, dtype=np.float32)

@njit(parallel=True, fastmath=True, cache=True)
def flip_horizontal_numba(image):
    """
    Flips an image horizontally using Numba JIT.
    Works with both mono (2D) and color (3D) images.
    """
    if image.ndim == 2:
        height, width = image.shape
        output = np.empty((height, width), dtype=image.dtype)
        for y in prange(height):
            for x in prange(width):
                output[y, x] = image[y, width - x - 1]
        return output
    else:
        height, width, channels = image.shape
        output = np.empty((height, width, channels), dtype=image.dtype)
        for y in prange(height):
            for x in prange(width):
                for c in range(channels):
                    output[y, x, c] = image[y, width - x - 1, c]
        return output


@njit(parallel=True, fastmath=True, cache=True)
def flip_vertical_numba(image):
    """
    Flips an image vertically using Numba JIT.
    Works with both mono (2D) and color (3D) images.
    """
    if image.ndim == 2:
        height, width = image.shape
        output = np.empty((height, width), dtype=image.dtype)
        for y in prange(height):
            for x in prange(width):
                output[y, x] = image[height - y - 1, x]
        return output
    else:
        height, width, channels = image.shape
        output = np.empty((height, width, channels), dtype=image.dtype)
        for y in prange(height):
            for x in prange(width):
                for c in range(channels):
                    output[y, x, c] = image[height - y - 1, x, c]
        return output


@njit(parallel=True, fastmath=True, cache=True)
def rotate_90_clockwise_numba(image):
    """
    Rotates the image 90 degrees clockwise.
    Works with both mono (2D) and color (3D) images.
    """
    if image.ndim == 2:
        height, width = image.shape
        output = np.empty((width, height), dtype=image.dtype)
        for y in prange(height):
            for x in prange(width):
                output[x, height - 1 - y] = image[y, x]
        return output
    else:
        height, width, channels = image.shape
        output = np.empty((width, height, channels), dtype=image.dtype)
        for y in prange(height):
            for x in prange(width):
                for c in range(channels):
                    output[x, height - 1 - y, c] = image[y, x, c]
        return output


@njit(parallel=True, fastmath=True, cache=True)
def rotate_90_counterclockwise_numba(image):
    """
    Rotates the image 90 degrees counterclockwise.
    Works with both mono (2D) and color (3D) images.
    """
    if image.ndim == 2:
        height, width = image.shape
        output = np.empty((width, height), dtype=image.dtype)
        for y in prange(height):
            for x in prange(width):
                output[width - 1 - x, y] = image[y, x]
        return output
    else:
        height, width, channels = image.shape
        output = np.empty((width, height, channels), dtype=image.dtype)
        for y in prange(height):
            for x in prange(width):
                for c in range(channels):
                    output[width - 1 - x, y, c] = image[y, x, c]
        return output


@njit(parallel=True, fastmath=True, cache=True)
def invert_image_numba(image):
    """
    Inverts an image (1 - pixel value) using Numba JIT.
    Works with both mono (2D) and color (3D) images.
    """
    if image.ndim == 2:
        height, width = image.shape
        output = np.empty((height, width), dtype=image.dtype)
        for y in prange(height):
            for x in prange(width):
                output[y, x] = 1.0 - image[y, x]
        return output
    else:
        height, width, channels = image.shape
        output = np.empty((height, width, channels), dtype=image.dtype)
        for y in prange(height):
            for x in prange(width):
                for c in range(channels):
                    output[y, x, c] = 1.0 - image[y, x, c]
        return output

@njit(parallel=True, fastmath=True)
def rotate_180_numba(image):
    """
    Rotates the image 180 degrees.
    Works with both mono (2D) and color (3D) images.
    """
    if image.ndim == 2:
        height, width = image.shape
        output = np.empty((height, width), dtype=image.dtype)
        for y in prange(height):
            for x in prange(width):
                output[y, x] = image[height - 1 - y, width - 1 - x]
        return output
    else:
        height, width, channels = image.shape
        output = np.empty((height, width, channels), dtype=image.dtype)
        for y in prange(height):
            for x in prange(width):
                for c in range(channels):
                    output[y, x, c] = image[height - 1 - y, width - 1 - x, c]
        return output

def normalize_flat_cfa_inplace(flat2d: np.ndarray, pattern: str, *, combine_greens: bool = True) -> np.ndarray:
    """
    Normalize a Bayer/mosaic flat so each CFA plane has median 1.0.
    Operates in-place on flat2d and returns it.

    pattern: 'RGGB','BGGR','GRBG','GBRG'
    combine_greens: if True, use one median for both greens (reduces checkerboard risk)
    """
    pat = (pattern or "RGGB").strip().upper()
    if pat not in ("RGGB", "BGGR", "GRBG", "GBRG"):
        pat = "RGGB"

    # map (row_parity, col_parity) -> plane key
    # row0: even rows, row1: odd rows; col0: even cols, col1: odd cols
    if pat == "RGGB":
        m = {(0,0):"R",  (0,1):"G1", (1,0):"G2", (1,1):"B"}
    elif pat == "BGGR":
        m = {(0,0):"B",  (0,1):"G1", (1,0):"G2", (1,1):"R"}
    elif pat == "GRBG":
        m = {(0,0):"G1", (0,1):"R",  (1,0):"B",  (1,1):"G2"}
    else:  # "GBRG"
        m = {(0,0):"G1", (0,1):"B",  (1,0):"R",  (1,1):"G2"}

    # build slice views
    planes = {
        m[(0,0)]: flat2d[0::2, 0::2],
        m[(0,1)]: flat2d[0::2, 1::2],
        m[(1,0)]: flat2d[1::2, 0::2],
        m[(1,1)]: flat2d[1::2, 1::2],
    }

    def safe_median(a: np.ndarray) -> float:
        v = a[np.isfinite(a) & (a > 0)]
        if v.size == 0:
            return 1.0
        d = float(np.median(v))
        return d if np.isfinite(d) and d > 0 else 1.0

    # greens
    if combine_greens and ("G1" in planes) and ("G2" in planes):
        g = np.concatenate([
            planes["G1"][np.isfinite(planes["G1"]) & (planes["G1"] > 0)].ravel(),
            planes["G2"][np.isfinite(planes["G2"]) & (planes["G2"] > 0)].ravel(),
        ])
        denom_g = float(np.median(g)) if g.size else 1.0
        if not np.isfinite(denom_g) or denom_g <= 0:
            denom_g = 1.0
        planes["G1"][:] = planes["G1"] / denom_g
        planes["G2"][:] = planes["G2"] / denom_g
    else:
        for k in ("G1","G2"):
            if k in planes:
                d = safe_median(planes[k])
                planes[k][:] = planes[k] / d

    # R / B
    for k in ("R","B"):
        if k in planes:
            d = safe_median(planes[k])
            planes[k][:] = planes[k] / d

    # final safety
    np.nan_to_num(flat2d, copy=False, nan=1.0, posinf=1.0, neginf=1.0)
    flat2d[flat2d == 0] = 1.0
    return flat2d



@njit(parallel=True, fastmath=True)
def _flat_div_2d(img, flat):
    h, w = img.shape
    for y in prange(h):
        for x in range(w):
            f = flat[y, x]
            if (not np.isfinite(f)) or f <= 0.0:
                f = 1.0
            img[y, x] = img[y, x] / f
    return img

@njit(parallel=True, fastmath=True)
def _flat_div_hwc(img, flat):
    h, w, c = img.shape
    flat_is_2d = (flat.ndim == 2)
    for y in prange(h):
        for x in range(w):
            if flat_is_2d:
                f0 = flat[y, x]
                if (not np.isfinite(f0)) or f0 <= 0.0:
                    f0 = 1.0
                for k in range(c):
                    img[y, x, k] = img[y, x, k] / f0
            else:
                for k in range(c):
                    f = flat[y, x, k]
                    if (not np.isfinite(f)) or f <= 0.0:
                        f = 1.0
                    img[y, x, k] = img[y, x, k] / f
    return img

@njit(parallel=True, fastmath=True)
def _flat_div_chw(img, flat):
    c, h, w = img.shape
    flat_is_2d = (flat.ndim == 2)
    for y in prange(h):
        for x in range(w):
            if flat_is_2d:
                f0 = flat[y, x]
                if (not np.isfinite(f0)) or f0 <= 0.0:
                    f0 = 1.0
                for k in range(c):
                    img[k, y, x] = img[k, y, x] / f0
            else:
                for k in range(c):
                    f = flat[k, y, x]
                    if (not np.isfinite(f)) or f <= 0.0:
                        f = 1.0
                    img[k, y, x] = img[k, y, x] / f
    return img

def apply_flat_division_numba(image, master_flat, master_bias=None):
    """
    Supports:
      - 2D mono/bayer: (H,W)
      - Color HWC:     (H,W,3)
      - Color CHW:     (3,H,W)

    NOTE: master_bias arg kept for API compatibility; do bias/dark subtraction outside.
    """
    if image.ndim == 2:
        return _flat_div_2d(image, master_flat)

    if image.ndim == 3:
        # CHW common in your pipeline
        if image.shape[0] == 3 and image.shape[-1] != 3:
            return _flat_div_chw(image, master_flat)
        # HWC
        if image.shape[-1] == 3:
            return _flat_div_hwc(image, master_flat)

        # fallback: treat as HWC
        return _flat_div_hwc(image, master_flat)

    raise ValueError(f"apply_flat_division_numba: expected 2D or 3D, got shape {image.shape}")

def _bayerpat_to_id(pat: str) -> int:
    pat = (pat or "RGGB").strip().upper()
    if pat == "RGGB": return 0
    if pat == "BGGR": return 1
    if pat == "GRBG": return 2
    if pat == "GBRG": return 3
    return 0

def _bayer_plane_medians(flat2d: np.ndarray, pat: str) -> np.ndarray:
    pat = (pat or "RGGB").strip().upper()
    if pat == "RGGB":
        r  = np.median(flat2d[0::2, 0::2])
        g1 = np.median(flat2d[0::2, 1::2])
        g2 = np.median(flat2d[1::2, 0::2])
        b  = np.median(flat2d[1::2, 1::2])
    elif pat == "BGGR":
        b  = np.median(flat2d[0::2, 0::2])
        g1 = np.median(flat2d[0::2, 1::2])
        g2 = np.median(flat2d[1::2, 0::2])
        r  = np.median(flat2d[1::2, 1::2])
    elif pat == "GRBG":
        g1 = np.median(flat2d[0::2, 0::2])
        r  = np.median(flat2d[0::2, 1::2])
        b  = np.median(flat2d[1::2, 0::2])
        g2 = np.median(flat2d[1::2, 1::2])
    else:  # GBRG
        g1 = np.median(flat2d[0::2, 0::2])
        b  = np.median(flat2d[0::2, 1::2])
        r  = np.median(flat2d[1::2, 0::2])
        g2 = np.median(flat2d[1::2, 1::2])

    med4 = np.array([r, g1, g2, b], dtype=np.float32)
    med4[~np.isfinite(med4)] = 1.0
    med4[med4 <= 0] = 1.0
    return med4

@njit(parallel=True, fastmath=True)
def apply_flat_division_numba_bayer_2d(image, master_flat, med4, pat_id):
    """
    Bayer-aware mono division. image/master_flat are (H,W).
    med4 is [R,G1,G2,B] for that master_flat, pat_id in {0..3}.
    """
    # parity index = (row&1)*2 + (col&1)
    # med4 index order: 0=R, 1=G1, 2=G2, 3=B

    # tables map parity_index -> med4 index
    # parity_index: 0:(0,0) 1:(0,1) 2:(1,0) 3:(1,1)
    if pat_id == 0:      # RGGB:  (0,0)R (0,1)G1 (1,0)G2 (1,1)B
        t0, t1, t2, t3 = 0, 1, 2, 3
    elif pat_id == 1:    # BGGR:  (0,0)B (0,1)G1 (1,0)G2 (1,1)R
        t0, t1, t2, t3 = 3, 1, 2, 0
    elif pat_id == 2:    # GRBG:  (0,0)G1 (0,1)R (1,0)B (1,1)G2
        t0, t1, t2, t3 = 1, 0, 3, 2
    else:                # GBRG:  (0,0)G1 (0,1)B (1,0)R (1,1)G2
        t0, t1, t2, t3 = 1, 3, 0, 2

    H, W = image.shape
    for y in prange(H):
        y1 = y & 1
        for x in range(W):
            x1 = x & 1
            p = (y1 << 1) | x1  # 0..3
            if p == 0:
                pi = t0
            elif p == 1:
                pi = t1
            elif p == 2:
                pi = t2
            else:
                pi = t3

            denom = master_flat[y, x] / med4[pi]
            if denom == 0.0 or (not np.isfinite(denom)):
                denom = 1.0
            image[y, x] /= denom
    return image

def apply_flat_division_bayer(image2d: np.ndarray, flat2d: np.ndarray, bayerpat: str):
    med4 = _bayer_plane_medians(flat2d, bayerpat)
    pid = _bayerpat_to_id(bayerpat)
    return apply_flat_division_numba_bayer_2d(image2d, flat2d, med4, pid)
@njit(parallel=True, cache=True)
def subtract_dark_3d(frames, dark_frame, dark_median):
    """
    frames: (F,H,W), dark_frame: (H,W)
    Subtracts only the dark's spatial deviation from its median,
    preserving the image DC pedestal. Equivalent to flat normalization
    philosophy: remove spatial non-uniformity, not absolute level.
    """
    num_frames, height, width = frames.shape
    result = np.empty_like(frames, dtype=np.float32)
    for i in prange(num_frames):
        result[i] = frames[i] - dark_frame + dark_median
    return result


@njit(parallel=True, cache=True)
def subtract_dark_4d(frames, dark_frame, dark_median):
    """
    frames: (F,H,W,C), dark_frame: (H,W,C)
    dark_median: scalar — median of the full dark frame across all pixels/channels.
    """
    num_frames, height, width, channels = frames.shape
    result = np.empty_like(frames, dtype=np.float32)
    for i in prange(num_frames):
        for y in range(height):
            for x in range(width):
                for c in range(channels):
                    result[i, y, x, c] = frames[i, y, x, c] - dark_frame[y, x, c] + dark_median
    return result


def subtract_dark(frames, dark_frame):
    """
    Standard dark subtraction: img - dark.
    dark_median addback has been removed — it was causing overcorrection
    during flat division.
    """
    dark_median = 0.0  # was: float(np.median(dark_frame)) — removed
    if frames.ndim == 3:
        return subtract_dark_3d(frames, dark_frame, dark_median)
    elif frames.ndim == 4:
        return subtract_dark_4d(frames, dark_frame, dark_median)
    else:
        raise ValueError(f"subtract_dark: frames must be 3D or 4D, got {frames.shape}")
    
import numpy as np
from numba import njit, prange

# -------------------------------
# Winsorized Sigma Clipping (Weighted, Iterative)
# -------------------------------
@njit(parallel=True, fastmath=True, cache=True)
def winsorized_sigma_clip_weighted_3d_iter(stack, weights, lower=2.5, upper=2.5, iterations=2):
    num_frames, height, width = stack.shape
    clipped = np.zeros((height, width), dtype=np.float32)
    rej_mask = np.zeros((num_frames, height, width), dtype=np.bool_)

    for i in prange(height):
        for j in range(width):
            pixel_values = stack[:, i, j]
            if weights.ndim == 1:
                pixel_weights = weights[:]
            else:
                pixel_weights = weights[:, i, j]

            valid_mask = pixel_values != 0.0
            med_final = 0.0

            for _ in range(iterations):
                count = 0
                for k in range(num_frames):
                    if valid_mask[k]:
                        count += 1
                if count == 0:
                    break
                valid_vals = pixel_values[valid_mask]
                n = valid_vals.shape[0]
                sorted_vals = np.sort(valid_vals)
                mid = n // 2
                med_final = sorted_vals[mid] if n % 2 == 1 else (sorted_vals[mid - 1] + sorted_vals[mid]) * 0.5
                sum_sq = 0.0
                for k in range(n):
                    d = valid_vals[k] - med_final
                    sum_sq += d * d
                std_dev = (sum_sq / float(n)) ** 0.5
                if std_dev < 1e-12:
                    break
                lower_bound = med_final - lower * std_dev
                upper_bound = med_final + upper * std_dev
                for k in range(num_frames):
                    if valid_mask[k]:
                        v = pixel_values[k]
                        if v < lower_bound or v > upper_bound:
                            valid_mask[k] = False

            for f in range(num_frames):
                rej_mask[f, i, j] = not valid_mask[f]

            # Winsorized mean: rejected pixels replaced with converged median,
            # not excluded and not clamped to boundary
            wsum = 0.0
            vsum = 0.0
            for k in range(num_frames):
                if pixel_values[k] != 0.0:
                    v = pixel_values[k] if valid_mask[k] else med_final
                    w = pixel_weights[k]
                    wsum += w
                    vsum += v * w

            if wsum > 0:
                clipped[i, j] = vsum / wsum
            else:
                clipped[i, j] = med_final

    return clipped, rej_mask


@njit(parallel=True, fastmath=True, cache=True)
def winsorized_sigma_clip_weighted_4d_iter(stack, weights, lower=2.5, upper=2.5, iterations=2):
    num_frames, height, width, channels = stack.shape
    clipped = np.zeros((height, width, channels), dtype=np.float32)
    rej_mask = np.zeros((num_frames, height, width, channels), dtype=np.bool_)

    for i in prange(height):
        for j in range(width):
            for c in range(channels):
                pixel_values = stack[:, i, j, c]
                if weights.ndim == 1:
                    pixel_weights = weights[:]
                else:
                    pixel_weights = weights[:, i, j, c]

                valid_mask = pixel_values != 0.0
                med_final = 0.0

                for _ in range(iterations):
                    count = 0
                    for k in range(num_frames):
                        if valid_mask[k]:
                            count += 1
                    if count == 0:
                        break
                    valid_vals = pixel_values[valid_mask]
                    n = valid_vals.shape[0]
                    sorted_vals = np.sort(valid_vals)
                    mid = n // 2
                    med_final = sorted_vals[mid] if n % 2 == 1 else (sorted_vals[mid - 1] + sorted_vals[mid]) * 0.5
                    sum_sq = 0.0
                    for k in range(n):
                        d = valid_vals[k] - med_final
                        sum_sq += d * d
                    std_dev = (sum_sq / float(n)) ** 0.5
                    if std_dev < 1e-12:
                        break
                    lower_bound = med_final - lower * std_dev
                    upper_bound = med_final + upper * std_dev
                    for k in range(num_frames):
                        if valid_mask[k]:
                            v = pixel_values[k]
                            if v < lower_bound or v > upper_bound:
                                valid_mask[k] = False

                for f in range(num_frames):
                    rej_mask[f, i, j, c] = not valid_mask[f]

                wsum = 0.0
                vsum = 0.0
                for k in range(num_frames):
                    if pixel_values[k] != 0.0:
                        v = pixel_values[k] if valid_mask[k] else med_final
                        w = pixel_weights[k]
                        wsum += w
                        vsum += v * w

                if wsum > 0:
                    clipped[i, j, c] = vsum / wsum
                else:
                    clipped[i, j, c] = med_final

    return clipped, rej_mask

def winsorized_sigma_clip_weighted(stack, weights, lower=2.5, upper=2.5, iterations=2):
    if stack.ndim == 3:
        return winsorized_sigma_clip_weighted_3d_iter(stack, weights, lower, upper, iterations)
    elif stack.ndim == 4:
        return winsorized_sigma_clip_weighted_4d_iter(stack, weights, lower, upper, iterations)
    else:
        raise ValueError(f"winsorized_sigma_clip_weighted: stack must be 3D or 4D, got {stack.shape}")


# -------------------------------
# Kappa-Sigma Clipping (Weighted)
# -------------------------------
@njit(parallel=True, fastmath=True, cache=True)
def kappa_sigma_clip_weighted_3d(stack, weights, kappa=2.5, iterations=3):
    num_frames, height, width = stack.shape
    clipped = np.empty((height, width), dtype=np.float32)
    rej_mask = np.zeros((num_frames, height, width), dtype=np.bool_)

    for i in prange(height):
        for j in range(width):
            pixel_values = stack[:, i, j].copy()
            if weights.ndim == 1:
                pixel_weights = weights[:]
            else:
                pixel_weights = weights[:, i, j].copy()

            valid_mask = pixel_values != 0.0
            n_valid = 0
            for k in range(num_frames):
                if valid_mask[k]:
                    n_valid += 1

            med = 0.0
            for _ in range(iterations):
                count = 0
                for k in range(num_frames):
                    if valid_mask[k]:
                        count += 1
                if count == 0:
                    break
                current_vals = pixel_values[valid_mask]
                n = current_vals.shape[0]
                sorted_vals = np.sort(current_vals)
                mid = n // 2
                med = sorted_vals[mid] if n % 2 == 1 else (sorted_vals[mid-1] + sorted_vals[mid]) * 0.5
                abs_dev = np.abs(current_vals - med)
                sorted_dev = np.sort(abs_dev)
                mad = sorted_dev[mid] if n % 2 == 1 else (sorted_dev[mid-1] + sorted_dev[mid]) * 0.5
                std = mad * 1.4826
                if std < 1e-12:
                    break
                lower_bound = med - kappa * std
                upper_bound = med + kappa * std
                for k in range(num_frames):
                    if valid_mask[k]:
                        val = pixel_values[k]
                        if val < lower_bound or val > upper_bound:
                            valid_mask[k] = False

            for f in range(num_frames):
                rej_mask[f, i, j] = not valid_mask[f]

            n_kept = 0
            for k in range(num_frames):
                if valid_mask[k]:
                    n_kept += 1

            wsum = 0.0
            vsum = 0.0
            for k in range(num_frames):
                if valid_mask[k]:
                    w = pixel_weights[k]
                    v = pixel_values[k]
                    wsum += w
                    vsum += v * w

            if wsum > 0:
                mean_kept = vsum / wsum
            else:
                mean_kept = med

            # blend toward converged median when rejection is heavy
            rej_frac = 1.0 - (float(n_kept) / float(max(n_valid, 1)))
            blend = (rej_frac - 0.30)
            if blend < 0.0:
                blend = 0.0
            elif blend > 0.70:
                blend = 0.70
            blend = blend / 0.70
            clipped[i, j] = (1.0 - blend) * mean_kept + blend * med

    return clipped, rej_mask


@njit(parallel=True, fastmath=True, cache=True)
def kappa_sigma_clip_weighted_4d(stack, weights, kappa=2.5, iterations=3):
    num_frames, height, width, channels = stack.shape
    clipped = np.empty((height, width, channels), dtype=np.float32)
    rej_mask = np.zeros((num_frames, height, width, channels), dtype=np.bool_)

    for i in prange(height):
        for j in range(width):
            for c in range(channels):
                pixel_values = stack[:, i, j, c].copy()
                if weights.ndim == 1:
                    pixel_weights = weights[:]
                else:
                    pixel_weights = weights[:, i, j, c].copy()

                valid_mask = pixel_values != 0.0
                n_valid = 0
                for k in range(num_frames):
                    if valid_mask[k]:
                        n_valid += 1

                med = 0.0
                for _ in range(iterations):
                    count = 0
                    for k in range(num_frames):
                        if valid_mask[k]:
                            count += 1
                    if count == 0:
                        break
                    current_vals = pixel_values[valid_mask]
                    n = current_vals.shape[0]
                    sorted_vals = np.sort(current_vals)
                    mid = n // 2
                    med = sorted_vals[mid] if n % 2 == 1 else (sorted_vals[mid-1] + sorted_vals[mid]) * 0.5
                    abs_dev = np.abs(current_vals - med)
                    sorted_dev = np.sort(abs_dev)
                    mad = sorted_dev[mid] if n % 2 == 1 else (sorted_dev[mid-1] + sorted_dev[mid]) * 0.5
                    std = mad * 1.4826
                    if std < 1e-12:
                        break
                    lower_bound = med - kappa * std
                    upper_bound = med + kappa * std
                    for k in range(num_frames):
                        if valid_mask[k]:
                            val = pixel_values[k]
                            if val < lower_bound or val > upper_bound:
                                valid_mask[k] = False

                for f in range(num_frames):
                    rej_mask[f, i, j, c] = not valid_mask[f]

                n_kept = 0
                for k in range(num_frames):
                    if valid_mask[k]:
                        n_kept += 1

                wsum = 0.0
                vsum = 0.0
                for k in range(num_frames):
                    if valid_mask[k]:
                        w = pixel_weights[k]
                        v = pixel_values[k]
                        wsum += w
                        vsum += v * w

                if wsum > 0:
                    mean_kept = vsum / wsum
                else:
                    mean_kept = med

                rej_frac = 1.0 - (float(n_kept) / float(max(n_valid, 1)))
                blend = (rej_frac - 0.30)
                if blend < 0.0:
                    blend = 0.0
                elif blend > 0.70:
                    blend = 0.70
                blend = blend / 0.70
                clipped[i, j, c] = (1.0 - blend) * mean_kept + blend * med

    return clipped, rej_mask

def kappa_sigma_clip_weighted(stack, weights, kappa=2.5, iterations=3):
    if stack.ndim == 3:
        return kappa_sigma_clip_weighted_3d(stack, weights, kappa, iterations)
    elif stack.ndim == 4:
        return kappa_sigma_clip_weighted_4d(stack, weights, kappa, iterations)
    else:
        raise ValueError(f"kappa_sigma_clip_weighted: stack must be 3D or 4D, got {stack.shape}")


# -------------------------------
# Trimmed Mean (Weighted)
# -------------------------------

@njit(parallel=True, fastmath=True, cache=True)
def trimmed_mean_weighted_3d(stack, weights, trim_fraction=0.1):
    num_frames, height, width = stack.shape
    clipped = np.empty((height, width), dtype=np.float32)
    rej_mask = np.zeros((num_frames, height, width), dtype=np.bool_)

    for i in prange(height):
        for j in range(width):
            pix_all = stack[:, i, j]
            if weights.ndim == 1:
                w_all = weights[:]
            else:
                w_all = weights[:, i, j]

            valid = pix_all != 0.0
            pix = pix_all[valid]
            w = w_all[valid]

            orig_idx = np.empty(pix_all.shape[0], dtype=np.int64)
            count = 0
            for f in range(num_frames):
                if valid[f]:
                    orig_idx[count] = f
                    count += 1

            n = pix.size
            if n == 0:
                clipped[i, j] = 0.0
                for f in range(num_frames):
                    rej_mask[f, i, j] = True
                continue

            trim = int(trim_fraction * n)
            order = np.argsort(pix)

            if n > 2 * trim:
                keep_order = order[trim:n - trim]
            else:
                keep_order = order

            keep_mask = np.zeros(n, dtype=np.bool_)
            for k in range(keep_order.size):
                keep_mask[keep_order[k]] = True

            for f in range(num_frames):
                rej_mask[f, i, j] = True
            for idx in range(n):
                frame = orig_idx[idx]
                rej_mask[frame, i, j] = not keep_mask[idx]

            sorted_pix = pix[order]
            sorted_w = w[order]
            if n > 2 * trim:
                trimmed_values = sorted_pix[trim:n - trim]
                trimmed_weights = sorted_w[trim:n - trim]
            else:
                trimmed_values = sorted_pix
                trimmed_weights = sorted_w

            wsum = trimmed_weights.sum()
            if wsum > 0:
                clipped[i, j] = np.sum(trimmed_values * trimmed_weights) / wsum
            else:
                clipped[i, j] = np.median(trimmed_values)

    return clipped, rej_mask


@njit(parallel=True, fastmath=True, cache=True)
def trimmed_mean_weighted_4d(stack, weights, trim_fraction=0.1):
    num_frames, height, width, channels = stack.shape
    clipped = np.empty((height, width, channels), dtype=np.float32)
    rej_mask = np.zeros((num_frames, height, width, channels), dtype=np.bool_)

    for i in prange(height):
        for j in range(width):
            for c in range(channels):
                pix_all = stack[:, i, j, c]
                if weights.ndim == 1:
                    w_all = weights[:]
                else:
                    w_all = weights[:, i, j, c]

                valid = pix_all != 0.0
                pix = pix_all[valid]
                w = w_all[valid]

                orig_idx = np.empty(pix_all.shape[0], dtype=np.int64)
                count = 0
                for f in range(num_frames):
                    if valid[f]:
                        orig_idx[count] = f
                        count += 1

                n = pix.size
                if n == 0:
                    clipped[i, j, c] = 0.0
                    for f in range(num_frames):
                        rej_mask[f, i, j, c] = True
                    continue

                trim = int(trim_fraction * n)
                order = np.argsort(pix)

                if n > 2 * trim:
                    keep_order = order[trim:n - trim]
                else:
                    keep_order = order

                keep_mask = np.zeros(n, dtype=np.bool_)
                for k in range(keep_order.size):
                    keep_mask[keep_order[k]] = True

                for f in range(num_frames):
                    rej_mask[f, i, j, c] = True
                for idx in range(n):
                    frame = orig_idx[idx]
                    rej_mask[frame, i, j, c] = not keep_mask[idx]

                sorted_pix = pix[order]
                sorted_w = w[order]
                if n > 2 * trim:
                    trimmed_values = sorted_pix[trim:n - trim]
                    trimmed_weights = sorted_w[trim:n - trim]
                else:
                    trimmed_values = sorted_pix
                    trimmed_weights = sorted_w

                wsum = trimmed_weights.sum()
                if wsum > 0:
                    clipped[i, j, c] = np.sum(trimmed_values * trimmed_weights) / wsum
                else:
                    clipped[i, j, c] = np.median(trimmed_values)

    return clipped, rej_mask


def trimmed_mean_weighted(stack, weights, trim_fraction=0.1):
    if stack.ndim == 3:
        return trimmed_mean_weighted_3d(stack, weights, trim_fraction)
    elif stack.ndim == 4:
        return trimmed_mean_weighted_4d(stack, weights, trim_fraction)
    else:
        raise ValueError(f"trimmed_mean_weighted: stack must be 3D or 4D, got {stack.shape}")


# -------------------------------
# Extreme Studentized Deviate (ESD) Clipping (Weighted)
# -------------------------------
@njit(parallel=True, fastmath=True, cache=True)
def esd_clip_weighted_3d(stack, weights, threshold=3.0, iterations=3):
    num_frames, height, width = stack.shape
    clipped = np.empty((height, width), dtype=np.float32)
    rej_mask = np.zeros((num_frames, height, width), dtype=np.bool_)

    for i in prange(height):
        for j in range(width):
            pix = stack[:, i, j]
            if weights.ndim == 1:
                w = weights[:]
            else:
                w = weights[:, i, j]

            valid = pix != 0.0
            values = pix[valid]
            wvals = w[valid]

            if values.size == 0:
                clipped[i, j] = 0.0
                for f in range(num_frames):
                    rej_mask[f, i, j] = True
                continue

            n_valid = values.size
            keep2 = np.ones(values.size, dtype=np.bool_)
            med_val = 0.0

            for _it in range(iterations):
                active = values[keep2]
                if active.size == 0:
                    break
                n = active.size
                sorted_active = np.sort(active)
                mid = n // 2
                med_val = sorted_active[mid] if n % 2 == 1 else (sorted_active[mid-1] + sorted_active[mid]) * 0.5

                # std from kept pixels (not MAD)
                sum_sq = 0.0
                for k in range(n):
                    d = active[k] - med_val
                    sum_sq += d * d
                std_val = (sum_sq / float(n)) ** 0.5
                if std_val < 1e-12:
                    break

                for k in range(values.size):
                    if keep2[k]:
                        z = abs(values[k] - med_val) / std_val
                        if z >= threshold:
                            keep2[k] = False

            for f in range(num_frames):
                rej_mask[f, i, j] = not valid[f]
            idx = 0
            for f in range(num_frames):
                if valid[f]:
                    rej_mask[f, i, j] = not keep2[idx]
                    idx += 1

            active = values[keep2]
            if active.size == 0:
                # all rejected — fall back to median of all valid
                n = values.size
                sorted_vals = np.sort(values)
                mid = n // 2
                clipped[i, j] = sorted_vals[mid] if n % 2 == 1 else (sorted_vals[mid-1] + sorted_vals[mid]) * 0.5
                continue

            wvals_kept = wvals[keep2]
            wsum = wvals_kept.sum()
            if wsum > 0:
                mean_kept = np.sum(active * wvals_kept) / wsum
            else:
                mean_kept = 0.0
                for k in range(active.size):
                    mean_kept += active[k]
                mean_kept /= float(active.size)

            # converged median of kept pixels
            n_act = active.size
            sorted_act = np.sort(active)
            mid_act = n_act // 2
            med_kept = sorted_act[mid_act] if n_act % 2 == 1 else (sorted_act[mid_act-1] + sorted_act[mid_act]) * 0.5

            # blend toward converged median when rejection is heavy
            rej_frac = 1.0 - (float(n_act) / float(n_valid))
            blend = (rej_frac - 0.30)
            if blend < 0.0:
                blend = 0.0
            elif blend > 0.70:
                blend = 0.70
            blend = blend / 0.70
            clipped[i, j] = (1.0 - blend) * mean_kept + blend * med_kept

    return clipped, rej_mask


@njit(parallel=True, fastmath=True, cache=True)
def esd_clip_weighted_4d(stack, weights, threshold=3.0, iterations=3):
    num_frames, height, width, channels = stack.shape
    clipped = np.empty((height, width, channels), dtype=np.float32)
    rej_mask = np.zeros((num_frames, height, width, channels), dtype=np.bool_)

    for i in prange(height):
        for j in range(width):
            for c in range(channels):
                pix = stack[:, i, j, c]
                if weights.ndim == 1:
                    w = weights[:]
                else:
                    w = weights[:, i, j, c]

                valid = pix != 0.0
                values = pix[valid]
                wvals = w[valid]

                if values.size == 0:
                    clipped[i, j, c] = 0.0
                    for f in range(num_frames):
                        rej_mask[f, i, j, c] = True
                    continue

                n_valid = values.size
                keep2 = np.ones(values.size, dtype=np.bool_)
                med_val = 0.0

                for _it in range(iterations):
                    active = values[keep2]
                    if active.size == 0:
                        break
                    n = active.size
                    sorted_active = np.sort(active)
                    mid = n // 2
                    med_val = sorted_active[mid] if n % 2 == 1 else (sorted_active[mid-1] + sorted_active[mid]) * 0.5

                    sum_sq = 0.0
                    for k in range(n):
                        d = active[k] - med_val
                        sum_sq += d * d
                    std_val = (sum_sq / float(n)) ** 0.5
                    if std_val < 1e-12:
                        break

                    for k in range(values.size):
                        if keep2[k]:
                            z = abs(values[k] - med_val) / std_val
                            if z >= threshold:
                                keep2[k] = False

                for f in range(num_frames):
                    rej_mask[f, i, j, c] = not valid[f]
                idx = 0
                for f in range(num_frames):
                    if valid[f]:
                        rej_mask[f, i, j, c] = not keep2[idx]
                        idx += 1

                active = values[keep2]
                if active.size == 0:
                    n = values.size
                    sorted_vals = np.sort(values)
                    mid = n // 2
                    clipped[i, j, c] = sorted_vals[mid] if n % 2 == 1 else (sorted_vals[mid-1] + sorted_vals[mid]) * 0.5
                    continue

                wvals_kept = wvals[keep2]
                wsum = wvals_kept.sum()
                if wsum > 0:
                    mean_kept = np.sum(active * wvals_kept) / wsum
                else:
                    mean_kept = 0.0
                    for k in range(active.size):
                        mean_kept += active[k]
                    mean_kept /= float(active.size)

                n_act = active.size
                sorted_act = np.sort(active)
                mid_act = n_act // 2
                med_kept = sorted_act[mid_act] if n_act % 2 == 1 else (sorted_act[mid_act-1] + sorted_act[mid_act]) * 0.5

                rej_frac = 1.0 - (float(n_act) / float(n_valid))
                blend = (rej_frac - 0.30)
                if blend < 0.0:
                    blend = 0.0
                elif blend > 0.70:
                    blend = 0.70
                blend = blend / 0.70
                clipped[i, j, c] = (1.0 - blend) * mean_kept + blend * med_kept

    return clipped, rej_mask


def esd_clip_weighted(stack, weights, threshold=3.0, iterations=3):
    if stack.ndim == 3:
        return esd_clip_weighted_3d(stack, weights, threshold, iterations)
    elif stack.ndim == 4:
        return esd_clip_weighted_4d(stack, weights, threshold, iterations)
    else:
        raise ValueError(f"esd_clip_weighted: stack must be 3D or 4D, got {stack.shape}")


# -------------------------------
# Biweight Location (Weighted)
# -------------------------------

@njit(parallel=True, fastmath=True, cache=True)
def biweight_location_weighted_3d(stack, weights, tuning_constant=6.0):
    num_frames, height, width = stack.shape
    clipped = np.empty((height, width), dtype=np.float32)
    rej_mask = np.zeros((num_frames, height, width), dtype=np.bool_)

    if weights.ndim == 1 and weights.shape[0] == num_frames:
        pass
    elif weights.ndim == 3 and weights.shape == stack.shape:
        pass
    else:
        raise ValueError("biweight_location_weighted_3d: mismatch in shapes for 3D stack & weights")

    for i in prange(height):
        for j in range(width):
            x = stack[:, i, j]
            if weights.ndim == 1:
                w = weights[:]
            else:
                w = weights[:, i, j]

            valid = x != 0.0
            x_valid = x[valid]
            w_valid = w[valid]

            for f in range(num_frames):
                rej_mask[f, i, j] = not valid[f]

            n = x_valid.size
            if n == 0:
                clipped[i, j] = 0.0
                continue

            M = np.median(x_valid)
            mad = np.median(np.abs(x_valid - M))
            if mad == 0:
                clipped[i, j] = M
                continue

            u = (x_valid - M) / (tuning_constant * mad)
            mask = np.abs(u) < 1.0

            idx = 0
            for f in range(num_frames):
                if valid[f]:
                    if not mask[idx]:
                        rej_mask[f, i, j] = True
                    idx += 1

            x_masked = x_valid[mask]
            w_masked = w_valid[mask]

            numerator = ((x_masked - M) * (1.0 - u[mask]**2)**2 * w_masked).sum()
            denominator = ((1.0 - u[mask]**2)**2 * w_masked).sum()

            if denominator != 0:
                clipped[i, j] = M + numerator / denominator
            else:
                clipped[i, j] = M

    return clipped, rej_mask


@njit(parallel=True, fastmath=True, cache=True)
def biweight_location_weighted_4d(stack, weights, tuning_constant=6.0):
    num_frames, height, width, channels = stack.shape
    clipped = np.empty((height, width, channels), dtype=np.float32)
    rej_mask = np.zeros((num_frames, height, width, channels), dtype=np.bool_)

    if weights.ndim == 1 and weights.shape[0] == num_frames:
        pass
    elif weights.ndim == 4 and weights.shape == stack.shape:
        pass
    else:
        raise ValueError("biweight_location_weighted_4d: mismatch in shapes for 4D stack & weights")

    for i in prange(height):
        for j in range(width):
            for c in range(channels):
                x = stack[:, i, j, c]
                if weights.ndim == 1:
                    w = weights[:]
                else:
                    w = weights[:, i, j, c]

                valid = x != 0.0
                x_valid = x[valid]
                w_valid = w[valid]

                for f in range(num_frames):
                    rej_mask[f, i, j, c] = not valid[f]

                n = x_valid.size
                if n == 0:
                    clipped[i, j, c] = 0.0
                    continue

                M = np.median(x_valid)
                mad = np.median(np.abs(x_valid - M))
                if mad == 0:
                    clipped[i, j, c] = M
                    continue

                u = (x_valid - M) / (tuning_constant * mad)
                mask = np.abs(u) < 1.0

                idx = 0
                for f in range(num_frames):
                    if valid[f]:
                        if not mask[idx]:
                            rej_mask[f, i, j, c] = True
                        idx += 1

                x_masked = x_valid[mask]
                w_masked = w_valid[mask]

                numerator = ((x_masked - M) * (1.0 - u[mask]**2)**2 * w_masked).sum()
                denominator = ((1.0 - u[mask]**2)**2 * w_masked).sum()

                if denominator != 0:
                    clipped[i, j, c] = M + numerator / denominator
                else:
                    clipped[i, j, c] = M

    return clipped, rej_mask


def biweight_location_weighted(stack, weights, tuning_constant=6.0):
    if stack.ndim == 3:
        return biweight_location_weighted_3d(stack, weights, tuning_constant)
    elif stack.ndim == 4:
        return biweight_location_weighted_4d(stack, weights, tuning_constant)
    else:
        raise ValueError(f"biweight_location_weighted: stack must be 3D or 4D, got {stack.shape}")


# -------------------------------
# Modified Z-Score Clipping (Weighted)
# -------------------------------

@njit(parallel=True, fastmath=True, cache=True)
def modified_zscore_clip_weighted_3d(stack, weights, threshold=3.5):
    num_frames, height, width = stack.shape
    clipped = np.empty((height, width), dtype=np.float32)
    rej_mask = np.zeros((num_frames, height, width), dtype=np.bool_)

    if weights.ndim == 1 and weights.shape[0] == num_frames:
        pass
    elif weights.ndim == 3 and weights.shape == stack.shape:
        pass
    else:
        raise ValueError("modified_zscore_clip_weighted_3d: mismatch in shapes for 3D stack & weights")

    for i in prange(height):
        for j in range(width):
            x = stack[:, i, j]
            if weights.ndim == 1:
                w = weights[:]
            else:
                w = weights[:, i, j]

            valid = x != 0.0
            x_valid = x[valid]
            w_valid = w[valid]

            if x_valid.size == 0:
                clipped[i, j] = 0.0
                for f in range(num_frames):
                    rej_mask[f, i, j] = True
                continue

            median_val = np.median(x_valid)
            mad = np.median(np.abs(x_valid - median_val))
            if mad == 0:
                clipped[i, j] = median_val
                for f in range(num_frames):
                    rej_mask[f, i, j] = not valid[f]
                continue

            modified_z = 0.6745 * (x_valid - median_val) / mad
            valid2 = np.abs(modified_z) < threshold

            idx = 0
            for f in range(num_frames):
                if valid[f]:
                    rej_mask[f, i, j] = not valid2[idx]
                    idx += 1
                else:
                    rej_mask[f, i, j] = True

            x_final = x_valid[valid2]
            w_final = w_valid[valid2]
            wsum = w_final.sum()
            if wsum > 0:
                clipped[i, j] = np.sum(x_final * w_final) / wsum
            else:
                clipped[i, j] = median_val

    return clipped, rej_mask


@njit(parallel=True, fastmath=True, cache=True)
def modified_zscore_clip_weighted_4d(stack, weights, threshold=3.5):
    num_frames, height, width, channels = stack.shape
    clipped = np.empty((height, width, channels), dtype=np.float32)
    rej_mask = np.zeros((num_frames, height, width, channels), dtype=np.bool_)

    if weights.ndim == 1 and weights.shape[0] == num_frames:
        pass
    elif weights.ndim == 4 and weights.shape == stack.shape:
        pass
    else:
        raise ValueError("modified_zscore_clip_weighted_4d: mismatch in shapes for 4D stack & weights")

    for i in prange(height):
        for j in range(width):
            for c in range(channels):
                x = stack[:, i, j, c]
                if weights.ndim == 1:
                    w = weights[:]
                else:
                    w = weights[:, i, j, c]

                valid = x != 0.0
                x_valid = x[valid]
                w_valid = w[valid]

                if x_valid.size == 0:
                    clipped[i, j, c] = 0.0
                    for f in range(num_frames):
                        rej_mask[f, i, j, c] = True
                    continue

                median_val = np.median(x_valid)
                mad = np.median(np.abs(x_valid - median_val))
                if mad == 0:
                    clipped[i, j, c] = median_val
                    for f in range(num_frames):
                        rej_mask[f, i, j, c] = not valid[f]
                    continue

                modified_z = 0.6745 * (x_valid - median_val) / mad
                valid2 = np.abs(modified_z) < threshold

                idx = 0
                for f in range(num_frames):
                    if valid[f]:
                        rej_mask[f, i, j, c] = not valid2[idx]
                        idx += 1
                    else:
                        rej_mask[f, i, j, c] = True

                x_final = x_valid[valid2]
                w_final = w_valid[valid2]
                wsum = w_final.sum()
                if wsum > 0:
                    clipped[i, j, c] = np.sum(x_final * w_final) / wsum
                else:
                    clipped[i, j, c] = median_val

    return clipped, rej_mask


def modified_zscore_clip_weighted(stack, weights, threshold=3.5):
    if stack.ndim == 3:
        return modified_zscore_clip_weighted_3d(stack, weights, threshold)
    elif stack.ndim == 4:
        return modified_zscore_clip_weighted_4d(stack, weights, threshold)
    else:
        raise ValueError(f"modified_zscore_clip_weighted: stack must be 3D or 4D, got {stack.shape}")


# -------------------------------
# Winsorized Sigma Clipping (Non-weighted)
# -------------------------------
@njit(parallel=True, fastmath=True, cache=True)
def winsorized_sigma_clip_3d(stack, lower=2.5, upper=2.5):
    num_frames, height, width = stack.shape
    clipped = np.zeros((height, width), dtype=np.float32)
    rej_mask = np.zeros((num_frames, height, width), dtype=np.bool_)

    for i in prange(height):
        for j in range(width):
            pixel_values = stack[:, i, j]
            valid_mask = pixel_values != 0.0
            med_final = 0.0

            for _ in range(3):
                count = 0
                for k in range(num_frames):
                    if valid_mask[k]:
                        count += 1
                if count == 0:
                    break
                valid_vals = pixel_values[valid_mask]
                n = valid_vals.shape[0]
                sorted_vals = np.sort(valid_vals)
                mid = n // 2
                med_final = sorted_vals[mid] if n % 2 == 1 else (sorted_vals[mid - 1] + sorted_vals[mid]) * 0.5
                sum_sq = 0.0
                for k in range(n):
                    d = valid_vals[k] - med_final
                    sum_sq += d * d
                std_dev = (sum_sq / float(n)) ** 0.5
                if std_dev < 1e-12:
                    break
                lower_bound = med_final - lower * std_dev
                upper_bound = med_final + upper * std_dev
                for k in range(num_frames):
                    if valid_mask[k]:
                        v = pixel_values[k]
                        if v < lower_bound or v > upper_bound:
                            valid_mask[k] = False

            for f in range(num_frames):
                rej_mask[f, i, j] = not valid_mask[f]

            vsum = 0.0
            count = 0
            for f in range(num_frames):
                if pixel_values[f] != 0.0:
                    v = pixel_values[f] if valid_mask[f] else med_final
                    vsum += v
                    count += 1

            if count > 0:
                clipped[i, j] = vsum / float(count)
            else:
                clipped[i, j] = med_final

    return clipped, rej_mask


@njit(parallel=True, fastmath=True, cache=True)
def winsorized_sigma_clip_4d(stack, lower=2.5, upper=2.5):
    num_frames, height, width, channels = stack.shape
    clipped = np.zeros((height, width, channels), dtype=np.float32)
    rej_mask = np.zeros((num_frames, height, width, channels), dtype=np.bool_)

    for i in prange(height):
        for j in range(width):
            for c in range(channels):
                pixel_values = stack[:, i, j, c]
                valid_mask = pixel_values != 0.0
                med_final = 0.0

                for _ in range(3):
                    count = 0
                    for k in range(num_frames):
                        if valid_mask[k]:
                            count += 1
                    if count == 0:
                        break
                    valid_vals = pixel_values[valid_mask]
                    n = valid_vals.shape[0]
                    sorted_vals = np.sort(valid_vals)
                    mid = n // 2
                    med_final = sorted_vals[mid] if n % 2 == 1 else (sorted_vals[mid - 1] + sorted_vals[mid]) * 0.5
                    sum_sq = 0.0
                    for k in range(n):
                        d = valid_vals[k] - med_final
                        sum_sq += d * d
                    std_dev = (sum_sq / float(n)) ** 0.5
                    if std_dev < 1e-12:
                        break
                    lower_bound = med_final - lower * std_dev
                    upper_bound = med_final + upper * std_dev
                    for k in range(num_frames):
                        if valid_mask[k]:
                            v = pixel_values[k]
                            if v < lower_bound or v > upper_bound:
                                valid_mask[k] = False

                for f in range(num_frames):
                    rej_mask[f, i, j, c] = not valid_mask[f]

                vsum = 0.0
                count = 0
                for f in range(num_frames):
                    if pixel_values[f] != 0.0:
                        v = pixel_values[f] if valid_mask[f] else med_final
                        vsum += v
                        count += 1

                if count > 0:
                    clipped[i, j, c] = vsum / float(count)
                else:
                    clipped[i, j, c] = med_final

    return clipped, rej_mask


def winsorized_sigma_clip(stack, lower=2.5, upper=2.5):
    if stack.ndim == 3:
        return winsorized_sigma_clip_3d(stack, lower, upper)
    elif stack.ndim == 4:
        return winsorized_sigma_clip_4d(stack, lower, upper)
    else:
        raise ValueError(f"winsorized_sigma_clip: stack must be 3D or 4D, got {stack.shape}")


def max_value_stack(stack, weights=None):
    """
    Stacking by taking the maximum non-zero value along the frame axis.
    Returns:
      clipped: H×W (or H×W×C)
      rejection_mask: same shape as stack, True where ignored/rejected
    """
    valid = stack != 0.0
    masked = np.where(valid, stack, -np.inf)
    clipped = np.max(masked, axis=0)
    clipped = np.where(np.isfinite(clipped), clipped, 0.0).astype(np.float32)
    rej_mask = ~valid
    return clipped, rej_mask

@njit(parallel=True, cache=True)
def subtract_dark_with_pedestal_3d(frames, dark_frame, pedestal, dark_median):
    """
    frames: (F,H,W), dark_frame: (H,W)
    Subtracts only the dark's spatial deviation from its median,
    preserving the image DC pedestal. Pedestal is a PI-era holdover
    for integer pipelines that clip to zero — use 0.0 in SASpro float32.
    """
    num_frames, height, width = frames.shape
    result = np.empty_like(frames, dtype=np.float32)
    for i in prange(num_frames):
        for y in range(height):
            for x in range(width):
                result[i, y, x] = frames[i, y, x] - dark_frame[y, x] + dark_median + pedestal
    return result


@njit(parallel=True, cache=True)
def subtract_dark_with_pedestal_4d(frames, dark_frame, pedestal, dark_median):
    """
    frames: (F,H,W,C), dark_frame: (H,W,C)
    Subtracts only the dark's spatial deviation from its median,
    preserving the image DC pedestal. Pedestal is a PI-era holdover
    for integer pipelines that clip to zero — use 0.0 in SASpro float32.
    """
    num_frames, height, width, channels = frames.shape
    result = np.empty_like(frames, dtype=np.float32)
    for i in prange(num_frames):
        for y in range(height):
            for x in range(width):
                for c in range(channels):
                    result[i, y, x, c] = (frames[i, y, x, c] - dark_frame[y, x, c]
                                          + dark_median + pedestal)
    return result


def subtract_dark_with_pedestal(frames, dark_frame, pedestal):
    """
    Standard dark subtraction: img - dark + pedestal.
    dark_median addback has been removed — it was causing overcorrection
    during flat division. pedestal is a PI-era holdover; use 0.0 in SASpro.
    """
    dark_median = 0.0  # was: float(np.median(dark_frame)) — removed
    if frames.ndim == 3:
        return subtract_dark_with_pedestal_3d(frames, dark_frame, pedestal, dark_median)
    elif frames.ndim == 4:
        return subtract_dark_with_pedestal_4d(frames, dark_frame, pedestal, dark_median)
    else:
        raise ValueError(
            f"subtract_dark_with_pedestal: frames must be 3D or 4D, got {frames.shape}"
        )


@njit(parallel=True, fastmath=True, cache=True)
def _parallel_measure_frames_stack(stack):  # stack: float32[N,H,W] or float32[N,H,W,C]
    n = stack.shape[0]
    means = np.empty(n, np.float32)
    for i in prange(n):
        # Option A: mean then cast
        # m = np.mean(stack[i])
        # means[i] = np.float32(m)

        # Option B (often a hair faster): sum / size then cast
        s = np.sum(stack[i])          # no kwargs
        means[i] = np.float32(s / stack[i].size)
    return means

def parallel_measure_frames(images_py):
    a = [np.ascontiguousarray(x, dtype=np.float32) for x in images_py]
    a = [x[:, :, None] if x.ndim == 2 else x for x in a]
    stack = np.ascontiguousarray(np.stack(a, axis=0))  # (N,H,W,C)
    return _parallel_measure_frames_stack(stack)
@njit(fastmath=True, cache=True)
def fast_mad(image):
    """ Computes the Median Absolute Deviation (MAD) as a robust noise estimator. """
    flat_image = image.ravel()  # ✅ Flatten the 2D array into 1D
    median_val = np.median(flat_image)  # Compute median
    mad = np.median(np.abs(flat_image - median_val))  # Compute MAD
    return mad * 1.4826  # ✅ Scale MAD to match standard deviation (for Gaussian noise)



@njit(fastmath=True, cache=True)
def compute_snr(image):
    """ Computes the Signal-to-Noise Ratio (SNR) using fast Numba std. """
    mean_signal = np.mean(image)
    noise = compute_noise(image)
    return mean_signal / noise if noise > 0 else 0




@njit(fastmath=True, cache=True)
def compute_noise(image):
    """ Estimates noise using Median Absolute Deviation (MAD). """
    return fast_mad(image)

def _downsample_for_stars(img: np.ndarray, factor: int = 4) -> np.ndarray:
    """
    Very cheap spatial downsample for star counting.
    Works on mono or RGB. Returns float32 2D.
    """
    if img.ndim == 3 and img.shape[-1] == 3:
        # luma first
        r, g, b = img[..., 0], img[..., 1], img[..., 2]
        img = 0.2126*r + 0.7152*g + 0.0722*b
    img = np.asarray(img, dtype=np.float32, order="C")
    if factor <= 1:
        return img
    # stride (fast & cache friendly), not interpolation
    return img[::factor, ::factor]


def fast_star_count_lite(img: np.ndarray,
                         sample_stride: int = 8,
                         localmax_k: int = 3,
                         thr_sigma: float = 4.0,
                         max_ecc_samples: int = 200) -> tuple[int, float]:
    """
    Super-fast star counter:
      • sample a tiny subset to estimate background mean/std
      • local-maxima on small image
      • optional rough eccentricity on a small random subset
    Returns (count, avg_ecc).
    """
    # img is 2D float32, already downsampled
    H, W = img.shape
    # 1) quick background stats on a sparse grid
    samp = img[::sample_stride, ::sample_stride]
    mu = float(np.mean(samp))
    sigma = float(np.std(samp))
    thr = mu + thr_sigma * max(sigma, 1e-6)

    # 2) find local maxima above threshold
    # small structuring element; k must be odd
    k = localmax_k if (localmax_k % 2 == 1) else (localmax_k + 1)
    se = np.ones((k, k), np.uint8)
    # dilate the image (on float -> do it via cv2.dilate after scaling)
    # scale to 16-bit to keep numeric fidelity (cheap)
    scaled = (img * (65535.0 / max(np.max(img), 1e-6))).astype(np.uint16)
    dil = cv2.dilate(scaled, se)
    # peaks are pixels that equal the local max and exceed thr
    peaks = (scaled == dil) & (img > thr)
    count = int(np.count_nonzero(peaks))

    # 3) (optional) rough eccentricity on a tiny subset
    if count == 0:
        return 0, 0.0
    if max_ecc_samples <= 0:
        return count, 0.0

    ys, xs = np.where(peaks)
    if xs.size > max_ecc_samples:
        idx = np.random.choice(xs.size, max_ecc_samples, replace=False)
        xs, ys = xs[idx], ys[idx]

    ecc_vals = []
    # small window around each peak
    r = 2  # 5×5 window
    for x, y in zip(xs, ys):
        x0, x1 = max(0, x - r), min(W, x + r + 1)
        y0, y1 = max(0, y - r), min(H, y + r + 1)
        patch = img[y0:y1, x0:x1]
        if patch.size < 9:
            continue
        # second moments for ellipse approximation
        yy, xx = np.mgrid[y0:y1, x0:x1]
        yy = yy.astype(np.float32) - y
        xx = xx.astype(np.float32) - x
        w = patch - patch.min()
        s = float(w.sum())
        if s <= 0:
            continue
        mxx = float((w * (xx*xx)).sum() / s)
        myy = float((w * (yy*yy)).sum() / s)
        # approximate major/minor from variances
        a = math.sqrt(max(mxx, myy))
        b = math.sqrt(min(mxx, myy))
        if a > 1e-6:
            e = math.sqrt(max(0.0, 1.0 - (b*b)/(a*a)))
            ecc_vals.append(e)
    avg_ecc = float(np.mean(ecc_vals)) if ecc_vals else 0.0
    return count, avg_ecc

def compute_star_count_fast_preview(preview_2d: np.ndarray, *, return_size: bool = False):
    """
    Star counter for stacking suite measurement phase.

    sep detection 5σ above the global background RMS (minarea 5) on the full
    preview — the same detector registration uses (astroalign._find_sources).
    The threshold is referenced to the noise, so the count follows the stars
    rather than the noise: fast_star_count's percentile stretch + Otsu cut
    sits inside the background on sparse fields and counts noise fragments.

    Returns (count, ecc) by default; ecc is the median eccentricity. With
    return_size=True returns (count, ecc, median_size), where median_size is
    a relative FWHM proxy in preview pixels (smaller = sharper). Only
    comparable across frames measured through this same path — good enough
    for frame weighting, not calibrated to arcsec.
    """
    import sep
    from setiastro.saspro.sep_tiled import extract_auto
    data = np.ascontiguousarray(np.asarray(preview_2d, dtype=np.float32))
    bkg = sep.Background(data)
    # extract_auto, not one sep.extract: SEP's per-call cost grows faster than
    # the object count, and on a ~3000-star preview it was ~1 s a frame and
    # capped the whole measurement phase at ~5 frames/s however many worker
    # processes ran. A dense field is extracted in overlapping strips; a
    # sparse one is the same single call as before. The pixel stack is raised
    # only as far as needed (never lowered -- other sep users share it), and
    # an overflow is retried at full size, so no frame is ever truncated.
    # See sep_tiled for the equivalence measurements.
    cat = extract_auto(sep, data - bkg.back(), 5.0, err=bkg.globalrms, minarea=5)
    if len(cat) == 0:
        return (0, 0.0, 0.0) if return_size else (0, 0.0)
    a = np.maximum(cat["a"], 1e-12)
    b = np.maximum(cat["b"], 0.0)
    q = np.clip(b / a, 0.0, 1.0)
    count = int(len(cat))
    ecc = float(np.median(np.sqrt(1.0 - q * q)))
    if return_size:
        size = float(np.median(2.3548 * np.sqrt(a * b)))
        return count, ecc, size
    return count, ecc

def compute_star_count(image):
    return fast_star_count(image)

def fast_star_count(
    image,
    blur_size=None,
    threshold_factor=0.8,
    min_area=None,
    max_area=None,
    *,
    # robust stretch controls (file1)
    stretch=True,
    gamma=0.45,
    p_lo=0.1,
    p_hi=99.8,
    # morphology behavior
    morph_open="auto",   # "auto" | True | False
    # opt-in: also return a median star size (FWHM proxy, in *this image's* px)
    return_size=False,
):
    """
    Returns (star_count, avg_ecc) by default, or
    (star_count, avg_ecc, median_size) when return_size=True.

    median_size is the median over detected stars of the fitted-ellipse mean
    diameter (a+b)/2, in pixels *of the image passed in*. It is a relative
    sharpness / FWHM proxy: smaller = tighter stars = sharper frame. Because
    it is measured on whatever (possibly downsampled) image is handed in, it is
    only comparable across frames that went through the identical pre-scaling —
    which is exactly the case during the stacking measurement phase. It is NOT
    calibrated to arcseconds. 0.0 means no stars were measured.

    stretch=True (default): robust for linear astro images (percentile stretch + gamma)
    stretch=False: simple min/max normalize (legacy behavior)
    """

    # 1) grayscale float32
    if image.ndim == 3:
        r, g, b = image[..., 0], image[..., 1], image[..., 2]
        img = (0.2126 * r + 0.7152 * g + 0.0722 * b).astype(np.float32, copy=False)
    else:
        img = np.asarray(image, dtype=np.float32, order="C")

    H, W = img.shape[:2]
    short_side = max(1, min(H, W))

    # 2) adaptive params (file1 style)
    if blur_size is None:
        k = max(3, int(round(short_side / 80)))
        blur_size = k if (k % 2 == 1) else (k + 1)

    if min_area is None:
        min_area = 1

    if max_area is None:
        max_area = max(100, int(0.01 * H * W))

    # 3) build 8-bit working image
    if stretch:
        lo = float(np.percentile(img, p_lo))
        hi = float(np.percentile(img, p_hi))
        if not (hi > lo):
            lo, hi = float(img.min()), float(img.max())
            if not (hi > lo):
                # Flat / all-zero core (e.g. a fully black-bordered aligned
                # preview): no stars to measure. Respect the requested arity so
                # callers doing `c, ecc, size = ...` don't blow up on unpack.
                return (0, 0.0, 0.0) if return_size else (0, 0.0)

        norm = (img - lo) / max(1e-8, (hi - lo))
        norm = np.clip(norm, 0.0, 1.0)

        if gamma and gamma > 0:
            norm = np.power(norm, gamma, dtype=np.float32)

        image_8u = (norm * 255.0).astype(np.uint8)
    else:
        img_min = float(img.min())
        img_max = float(img.max())
        if img_max > img_min:
            image_8u = (255.0 * (img - img_min) / (img_max - img_min)).astype(np.uint8)
        else:
            # Flat image with no dynamic range → no measurable stars. Match the
            # requested return arity (see note in the stretch branch above).
            return (0, 0.0, 0.0) if return_size else (0, 0.0)

    # 4) blur + subtract
    blurred = cv2.GaussianBlur(image_8u, (blur_size, blur_size), 0)
    sub = cv2.absdiff(image_8u, blurred)

    # 5) Otsu + threshold_factor
    otsu, _ = cv2.threshold(sub, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    thr = max(2, int(otsu * threshold_factor))
    _, mask = cv2.threshold(sub, thr, 255, cv2.THRESH_BINARY)

    # 6) morphology
    do_morph = False
    if morph_open == "auto":
        do_morph = short_side >= 600
    elif morph_open is True:
        do_morph = True

    if do_morph:
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))

    # 7) contours -> ellipse ecc
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    star_count = 0
    ecc_values = []
    size_values = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < min_area or area > max_area:
            continue
        if len(c) < 5:
            continue
        (_, _), (a, b), _ = cv2.fitEllipse(c)
        # fitEllipse can return nan/inf axis lengths for near-degenerate
        # contours (collinear points that still pass len>=5). Skip them so a
        # single bad fit doesn't poison the median size with nan — this is
        # what produced "FWHM~nan" on high-star-count frames (thousands of
        # contours → far more chances to hit one degenerate fit).
        if not (math.isfinite(a) and math.isfinite(b)) or a <= 0.0 or b <= 0.0:
            continue
        if b > a:
            a, b = b, a
        e = math.sqrt(max(0.0, 1.0 - (b * b) / (a * a))) if a > 0 else 0.0
        ecc_values.append(e)
        # ellipse mean diameter = FWHM proxy (px of this image). a,b are axis
        # *lengths* from fitEllipse; (a+b)/2 is the round-equivalent diameter.
        size_values.append(0.5 * (a + b))
        star_count += 1

    # 8) fallback if too few
    if star_count < 5:
        k2 = max(3, (blur_size // 2) | 1)
        blurred2 = cv2.GaussianBlur(image_8u, (k2, k2), 0)
        sub2 = cv2.absdiff(image_8u, blurred2)
        otsu2, _ = cv2.threshold(sub2, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        thr2 = max(2, int(otsu2 * 0.6))
        _, mask2 = cv2.threshold(sub2, thr2, 255, cv2.THRESH_BINARY)
        contours2, _ = cv2.findContours(mask2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        star_count = 0
        ecc_values = []
        size_values = []
        for c in contours2:
            area = cv2.contourArea(c)
            if area < 1 or area > max_area:
                continue
            if len(c) < 5:
                continue
            (_, _), (a, b), _ = cv2.fitEllipse(c)
            if not (math.isfinite(a) and math.isfinite(b)) or a <= 0.0 or b <= 0.0:
                continue
            if b > a:
                a, b = b, a
            e = math.sqrt(max(0.0, 1.0 - (b * b) / (a * a))) if a > 0 else 0.0
            ecc_values.append(e)
            size_values.append(0.5 * (a + b))
            star_count += 1

    avg_ecc = float(np.mean(ecc_values)) if star_count > 0 else 0.0
    if return_size:
        # median is more robust than mean to a few blown-out/merged blobs.
        # Filter any non-finite entries defensively so the size proxy can
        # never come back nan (which would silently neutralise the sharpness
        # term downstream and, worse, print as "FWHM~nan").
        _finite_sizes = [s for s in size_values if math.isfinite(s) and s > 0.0]
        median_size = float(np.median(_finite_sizes)) if _finite_sizes else 0.0
        return star_count, avg_ecc, median_size
    return star_count, avg_ecc


@njit(parallel=True, fastmath=True, cache=True)
def normalize_images_3d(stack, ref_median):
    """
    Normalizes each frame in a 3D mono stack (F,H,W)
    so that its median equals ref_median.

    Returns a 3D result (F,H,W).
    """
    num_frames, height, width = stack.shape
    normalized_stack = np.zeros_like(stack, dtype=np.float32)

    for i in prange(num_frames):
        # shape of one frame: (H,W)
        img = stack[i]
        img_median = np.median(img)

        # Prevent division by zero
        scale_factor = ref_median / max(img_median, 1e-6)
        # Scale the entire 2D frame
        normalized_stack[i] = img * scale_factor

    return normalized_stack

@njit(parallel=True, fastmath=True, cache=True)
def normalize_images_4d(stack, ref_median):
    """
    Normalizes each frame in a 4D color stack (F,H,W,C)
    so that its median equals ref_median.

    Returns a 4D result (F,H,W,C).
    """
    num_frames, height, width, channels = stack.shape
    normalized_stack = np.zeros_like(stack, dtype=np.float32)

    for i in prange(num_frames):
        # shape of one frame: (H,W,C)
        img = stack[i]  # (H,W,C)
        # Flatten to 1D to compute median across all channels/pixels
        img_median = np.median(img.ravel())

        # Prevent division by zero
        scale_factor = ref_median / max(img_median, 1e-6)

        # Scale the entire 3D frame
        for y in range(height):
            for x in range(width):
                for c in range(channels):
                    normalized_stack[i, y, x, c] = img[y, x, c] * scale_factor

    return normalized_stack

def normalize_images(stack, ref_median):
    """
    Dispatcher that calls either the 3D or 4D specialized Numba function
    depending on 'stack.ndim'.

    - If stack.ndim == 3, we assume shape (F,H,W).
    - If stack.ndim == 4, we assume shape (F,H,W,C).
    """
    if stack.ndim == 3:
        return normalize_images_3d(stack, ref_median)
    elif stack.ndim == 4:
        return normalize_images_4d(stack, ref_median)
    else:
        raise ValueError(f"normalize_images: stack must be 3D or 4D, got shape {stack.shape}")

# ── Bilinear and edge-aware demosaic, read from the IMMUTABLE mosaic ────────
# Both used to fill the zero sites of a sparse (H,W,3) array in place, while
# reading the same array from a parallel loop. A pixel could therefore average
# samples that had just been invented by its neighbours, in whatever order the
# threads ran: the same frame gave a different result every time, and star
# centroids moved by up to 0.4 px between channels. Reading only the mosaic
# makes each output depend on real samples alone.
#
# A sample that is exactly 0 is no data (a clipped satellite or cosmic-ray
# pixel), so it never enters an average. A pixel with nothing to average from
# stays 0.
@njit(inline="always")
def _cfa_channel(y, x, r0, c0, r1, c1):
    if (y & 1) == 0:
        return c0 if (x & 1) else r0
    return c1 if (x & 1) else r1


@njit(inline="always")
def _cfa_box_mean(image, y, x, c, r0, c0, r1, c1, H, W):
    """Mean of the non-zero samples of channel c in the 3x3 around (y, x)."""
    s = 0.0
    n = 0
    for dy in range(-1, 2):
        yy = y + dy
        if yy < 0 or yy >= H:
            continue
        for dx in range(-1, 2):
            xx = x + dx
            if xx < 0 or xx >= W:
                continue
            if _cfa_channel(yy, xx, r0, c0, r1, c1) == c:
                v = image[yy, xx]
                if v != 0:
                    s += v
                    n += 1
    return s / n if n > 0 else 0.0


@njit(parallel=True, cache=True)
def _bilinear_from_mosaic(image, r0, c0, r1, c1):
    """Full (H,W,3) bilinear demosaic of a Bayer mosaic."""
    H, W = image.shape
    out = np.zeros((H, W, 3), dtype=image.dtype)
    for y in prange(H):
        for x in range(W):
            own = _cfa_channel(y, x, r0, c0, r1, c1)
            for c in range(3):
                if c == own:
                    out[y, x, c] = image[y, x]
                else:
                    out[y, x, c] = _cfa_box_mean(image, y, x, c, r0, c0, r1, c1, H, W)
    return out


@njit(parallel=True, cache=True)
def _edge_aware_from_mosaic(image, r0, c0, r1, c1):
    """
    Full (H,W,3) edge-aware demosaic of a Bayer mosaic. For each missing sample:
      1) Compute horizontal gradient = abs( left - right )
      2) Compute vertical gradient   = abs( top - bottom )
      3) Choose the direction with the smaller gradient => average neighbors
      4) If neighbors are missing or zero, fallback to a small 3x3 average

    This is simpler than AHD but usually better than naive bilinear
    for high-contrast features like star cores.
    """
    H, W = image.shape
    out = np.zeros((H, W, 3), dtype=image.dtype)
    for y in prange(H):
        for x in range(W):
            own = _cfa_channel(y, x, r0, c0, r1, c1)
            for c in range(3):
                if c == own:
                    out[y, x, c] = image[y, x]
                    continue
                left = right = top = bottom = 0.0
                if x >= 1 and _cfa_channel(y, x - 1, r0, c0, r1, c1) == c:
                    left = image[y, x - 1]
                if x + 1 < W and _cfa_channel(y, x + 1, r0, c0, r1, c1) == c:
                    right = image[y, x + 1]
                if y >= 1 and _cfa_channel(y - 1, x, r0, c0, r1, c1) == c:
                    top = image[y - 1, x]
                if y + 1 < H and _cfa_channel(y + 1, x, r0, c0, r1, c1) == c:
                    bottom = image[y + 1, x]
                have_h = left != 0 and right != 0
                have_v = top != 0 and bottom != 0
                gh = abs(left - right) if have_h else 1e6
                gv = abs(top - bottom) if have_v else 1e6
                if gh < gv and have_h:
                    out[y, x, c] = 0.5 * (left + right)
                elif gv <= gh and have_v:
                    out[y, x, c] = 0.5 * (top + bottom)
                else:
                    out[y, x, c] = _cfa_box_mean(image, y, x, c, r0, c0, r1, c1, H, W)
    return out


# === Separate Full-Resolution Demosaicing Kernels ===
# These njit functions assume the raw image is arranged in a Bayer pattern
# and that we want a full (H,W,3) output.

@njit(parallel=True, fastmath=True, cache=True)
def debayer_RGGB_fullres_fast(image, interpolate=True):
    H, W = image.shape
    if interpolate:
        return _edge_aware_from_mosaic(image, 0, 1, 1, 2)
    out = np.zeros((H, W, 3), dtype=image.dtype)
    for y in prange(H):
        for x in range(W):
            if (y & 1) == 0:
                if (x & 1) == 0: out[y, x, 0] = image[y, x]  # R
                else:            out[y, x, 1] = image[y, x]  # G
            else:
                if (x & 1) == 0: out[y, x, 1] = image[y, x]  # G
                else:            out[y, x, 2] = image[y, x]  # B
    return out

@njit(parallel=True, fastmath=True, cache=True)
def debayer_BGGR_fullres_fast(image, interpolate=True):
    H, W = image.shape
    if interpolate:
        return _edge_aware_from_mosaic(image, 2, 1, 1, 0)
    out = np.zeros((H, W, 3), dtype=image.dtype)
    for y in prange(H):
        for x in range(W):
            if (y & 1) == 0:
                if (x & 1) == 0: out[y, x, 2] = image[y, x]  # B
                else:            out[y, x, 1] = image[y, x]  # G
            else:
                if (x & 1) == 0: out[y, x, 1] = image[y, x]  # G
                else:            out[y, x, 0] = image[y, x]  # R
    return out

@njit(parallel=True, fastmath=True, cache=True)
def debayer_GRBG_fullres_fast(image, interpolate=True):
    H, W = image.shape
    if interpolate:
        return _edge_aware_from_mosaic(image, 1, 0, 2, 1)
    out = np.zeros((H, W, 3), dtype=image.dtype)
    for y in prange(H):
        for x in range(W):
            if (y & 1) == 0:
                if (x & 1) == 0: out[y, x, 1] = image[y, x]  # G
                else:            out[y, x, 0] = image[y, x]  # R
            else:
                if (x & 1) == 0: out[y, x, 2] = image[y, x]  # B
                else:            out[y, x, 1] = image[y, x]  # G
    return out

@njit(parallel=True, fastmath=True, cache=True)
def debayer_GBRG_fullres_fast(image, interpolate=True):
    H, W = image.shape
    if interpolate:
        return _edge_aware_from_mosaic(image, 1, 2, 0, 1)
    out = np.zeros((H, W, 3), dtype=image.dtype)
    for y in prange(H):
        for x in range(W):
            if (y & 1) == 0:
                if (x & 1) == 0: out[y, x, 1] = image[y, x]  # G
                else:            out[y, x, 2] = image[y, x]  # B
            else:
                if (x & 1) == 0: out[y, x, 0] = image[y, x]  # R
                else:            out[y, x, 1] = image[y, x]  # G
    return out

@njit(parallel=True, fastmath=True, cache=True)
def _strict_cfa_fill(image, out, r0, c0_r, r1, c1_r):
    """
    Strict CFA: place each raw sample into its true channel, leave everything
    else black. No interpolation whatsoever.

    r0/c0_r/r1/c1_r encode the 2x2 Bayer tile as channel indices (0=R,1=G,2=B):
      pixel (even_row, even_col) → channel r0
      pixel (even_row, odd_col)  → channel c0_r
      pixel (odd_row,  even_col) → channel r1
      pixel (odd_row,  odd_col)  → channel c1_r
    """
    H, W = image.shape
    for y in prange(H):
        for x in range(W):
            yr = y & 1
            xr = x & 1
            if yr == 0:
                ch = c0_r if xr else r0
            else:
                ch = c1_r if xr else r1
            out[y, x, ch] = image[y, x]
    return out

# channel-index tuples for _strict_cfa_fill: (even_row/even_col, even_row/odd_col, odd_row/even_col, odd_row/odd_col)
_CFA_CHAN = {
    "RGGB": (0, 1, 1, 2),
    "BGGR": (2, 1, 1, 0),
    "GRBG": (1, 0, 2, 1),
    "GBRG": (1, 2, 0, 1),
}

# ============================== VNG demosaic ==================================
# Variable Number of Gradients (Chang, Cheung & Pan 1999), ported faithfully
# from LibRaw/dcraw's vng_interpolate (LibRaw src/demosaic/misc_demosaic.cpp).
# Verified to match OpenCV's LibRaw-derived VNG to <0.5 LSB (8-bit) across all
# four Bayer phases; unlike cv2's VNG (8-bit only) this runs in float32, so it
# preserves the full precision / >1.0 linear range of astro data. The gradient
# 'terms' and 'chood' tables below are LibRaw's verbatim.
_VNG_TERMS = (
    -2,-2,0,-1,0,0x01,-2,-2,0,0,1,0x01,-2,-1,-1,0,0,0x01,-2,-1,0,-1,0,0x02,
    -2,-1,0,0,0,0x03,-2,-1,0,1,1,0x01,-2,0,0,-1,0,0x06,-2,0,0,0,1,0x02,
    -2,0,0,1,0,0x03,-2,1,-1,0,0,0x04,-2,1,0,-1,1,0x04,-2,1,0,0,0,0x06,
    -2,1,0,1,0,0x02,-2,2,0,0,1,0x04,-2,2,0,1,0,0x04,-1,-2,-1,0,0,0x80,
    -1,-2,0,-1,0,0x01,-1,-2,1,-1,0,0x01,-1,-2,1,0,1,0x01,-1,-1,-1,1,0,0x88,
    -1,-1,1,-2,0,0x40,-1,-1,1,-1,0,0x22,-1,-1,1,0,0,0x33,-1,-1,1,1,1,0x11,
    -1,0,-1,2,0,0x08,-1,0,0,-1,0,0x44,-1,0,0,1,0,0x11,-1,0,1,-2,1,0x40,
    -1,0,1,-1,0,0x66,-1,0,1,0,1,0x22,-1,0,1,1,0,0x33,-1,0,1,2,1,0x10,
    -1,1,1,-1,1,0x44,-1,1,1,0,0,0x66,-1,1,1,1,0,0x22,-1,1,1,2,0,0x10,
    -1,2,0,1,0,0x04,-1,2,1,0,1,0x04,-1,2,1,1,0,0x04,0,-2,0,0,1,0x80,
    0,-1,0,1,1,0x88,0,-1,1,-2,0,0x40,0,-1,1,0,0,0x11,0,-1,2,-2,0,0x40,
    0,-1,2,-1,0,0x20,0,-1,2,0,0,0x30,0,-1,2,1,1,0x10,0,0,0,2,1,0x08,
    0,0,2,-2,1,0x40,0,0,2,-1,0,0x60,0,0,2,0,1,0x20,0,0,2,1,0,0x30,
    0,0,2,2,1,0x10,0,1,1,0,0,0x44,0,1,1,2,0,0x10,0,1,2,-1,1,0x40,
    0,1,2,0,0,0x60,0,1,2,1,0,0x20,0,1,2,2,0,0x10,1,-2,1,0,0,0x80,
    1,-1,1,1,0,0x88,1,0,1,2,0,0x08,1,0,2,-1,0,0x40,1,0,2,1,0,0x10,
)
_VNG_CHOOD = (-1,-1,-1,0,-1,1,0,1,1,1,1,0,1,-1,0,-1)

# Per-pattern precomputed gradient/averaging tables, keyed by pattern string.
_VNG_TABLE_CACHE = {}

def _vng_build_tables(bp):
    """Build LibRaw VNG code tables for a 2x2 Bayer phase grid. Cached per pattern."""
    tables = _VNG_TABLE_CACHE.get(bp)
    if tables is not None:
        return tables
    t = _CFA_CHAN[bp]  # (evenrow/evencol, evenrow/oddcol, oddrow/evencol, oddrow/oddcol)
    def fcol(r, c):
        return t[(r & 1) * 2 + (c & 1)]
    term_arr = np.zeros((4, 64, 7), np.int64)  # y1,x1,y2,x2,tcolor,weight,gradmask
    term_cnt = np.zeros(4, np.int64)
    chood_arr = np.zeros((4, 8, 3), np.int64)  # y,x,special
    color_arr = np.zeros(4, np.int64)
    for rp in range(2):
        for cp in range(2):
            ph = rp * 2 + cp
            color0 = fcol(rp, cp)
            color_arr[ph] = color0
            n = 0
            for k in range(64):
                y1, x1, y2, x2, weight, grads = _VNG_TERMS[k*6:k*6+6]
                color = fcol(rp + y1, cp + x1)
                if fcol(rp + y2, cp + x2) != color:
                    continue
                diag = 2 if (fcol(rp, cp+1) == color and fcol(rp+1, cp) == color) else 1
                if abs(y1 - y2) == diag and abs(x1 - x2) == diag:
                    continue
                term_arr[ph, n] = (y1, x1, y2, x2, color, weight, grads)
                n += 1
            term_cnt[ph] = n
            for g in range(8):
                y = _VNG_CHOOD[g*2]; x = _VNG_CHOOD[g*2 + 1]
                special = 1 if (fcol(rp + y, cp + x) != color0 and
                                fcol(rp + 2*y, cp + 2*x) == color0) else 0
                chood_arr[ph, g] = (y, x, special)
    tables = (term_arr, term_cnt, chood_arr, color_arr)
    _VNG_TABLE_CACHE[bp] = tables
    return tables

@njit(parallel=True, fastmath=True, cache=True)
def _vng_bilinear_prefill(image, r0, c0, r1, c1):
    """Full (H,W,3) bilinear demosaic used as the base image VNG refines.
    Reads only the immutable raw mosaic so the result is order-independent."""
    H, W = image.shape
    out = np.zeros((H, W, 3), dtype=np.float32)
    for y in prange(H):
        for x in range(W):
            yr = y & 1; xr = x & 1
            sc = (c0 if xr else r0) if yr == 0 else (c1 if xr else r1)
            for c in range(3):
                if c == sc:
                    out[y, x, c] = image[y, x]
                else:
                    s = 0.0; nn = 0
                    for dy in range(-1, 2):
                        yy = y + dy
                        if yy < 0 or yy >= H:
                            continue
                        for dx in range(-1, 2):
                            xx = x + dx
                            if xx < 0 or xx >= W:
                                continue
                            yyr = yy & 1; xxr = xx & 1
                            fc = (c0 if xxr else r0) if yyr == 0 else (c1 if xxr else r1)
                            if fc == c:
                                s += image[yy, xx]; nn += 1
                    if nn > 0:
                        out[y, x, c] = s / nn
    return out

@njit(parallel=True, fastmath=True, cache=True)
def _vng_interpolate_core(img, term_arr, term_cnt, chood_arr, color_arr):
    """LibRaw VNG refinement over the interior of a bilinear-prefilled image.
    Border pixels (2px frame) and flat regions keep the bilinear estimate."""
    H, W, _ = img.shape
    out = img.copy()
    for row in prange(2, H - 2):
        for col in range(2, W - 2):
            ph = (row & 1) * 2 + (col & 1)
            color = color_arr[ph]
            g0=0.0;g1=0.0;g2=0.0;g3=0.0;g4=0.0;g5=0.0;g6=0.0;g7=0.0
            nt = term_cnt[ph]
            for k in range(nt):
                y1=term_arr[ph,k,0]; x1=term_arr[ph,k,1]
                y2=term_arr[ph,k,2]; x2=term_arr[ph,k,3]
                tc=term_arr[ph,k,4]; w=term_arr[ph,k,5]; gm=term_arr[ph,k,6]
                diff = abs(img[row+y1, col+x1, tc] - img[row+y2, col+x2, tc]) * (1 << w)
                if gm & 1:   g0 += diff
                if gm & 2:   g1 += diff
                if gm & 4:   g2 += diff
                if gm & 8:   g3 += diff
                if gm & 16:  g4 += diff
                if gm & 32:  g5 += diff
                if gm & 64:  g6 += diff
                if gm & 128: g7 += diff
            gmin = g0; gmax = g0
            for gv in (g1, g2, g3, g4, g5, g6, g7):
                if gv < gmin: gmin = gv
                if gv > gmax: gmax = gv
            if gmax == 0.0:
                continue  # flat: keep bilinear value already in out
            thold = gmin + gmax * 0.5
            gvals = (g0, g1, g2, g3, g4, g5, g6, g7)
            sR = 0.0; sG = 0.0; sB = 0.0; num = 0
            for g in range(8):
                if gvals[g] <= thold:
                    y = chood_arr[ph, g, 0]; x = chood_arr[ph, g, 1]
                    # Symmetric color accumulator: every selected direction
                    # contributes exactly one neighbor sample to each of the
                    # R/G/B accumulators. LibRaw's original kernel added a
                    # (center + 2-away)/2 average into s[color] when sp==1
                    # (direction code points at a same-color pixel), on the
                    # grounds that the center is a real sample. The practical
                    # effect on linear astro data is a per-pixel chrominance
                    # bias: at R and B sites, s_color (R or B) ends up weighted
                    # higher than s_G, so (s_G - s_color)/num pushes G too
                    # bright — a visible green cast at every reconstructed G
                    # site, which is most of the image. Dropping the special
                    # case makes the accumulator symmetric, costs ~0.1-0.3 dB
                    # PSNR on daylight benchmarks (LibRaw gained that from the
                    # trick), and removes the color bias on astro data where
                    # SASpro doesn't apply camera WB in the stacking path.
                    for c in range(3):
                        val = img[row + y, col + x, c]
                        if c == 0: sR += val
                        elif c == 1: sG += val
                        else: sB += val
                    num += 1
            s = (sR, sG, sB)
            base = img[row, col, color]
            for c in range(3):
                tv = base
                if c != color:
                    tv += (s[c] - s[color]) / num
                if tv < 0.0:
                    tv = 0.0
                out[row, col, c] = tv
    return out

def _vng_demosaic(image_data, bp):
    """Full VNG demosaic: raw 2D mosaic + pattern string -> (H,W,3) float32."""
    term_arr, term_cnt, chood_arr, color_arr = _vng_build_tables(bp)
    r0, c0, r1, c1 = _CFA_CHAN[bp]
    pre = _vng_bilinear_prefill(image_data, r0, c0, r1, c1)
    return _vng_interpolate_core(pre, term_arr, term_cnt, chood_arr, color_arr)


# ─────────────────────────────────────────────────────────────────────────
# RCD — Ratio-Corrected Demosaicing (Luis Miguel Sanz Rodríguez, 2016)
#
# Why add it:
#   VNG's first-order gradient test gets randomized by noise on dim OSC
#   data (narrowband especially), producing the chrominance speckling the
#   user saw in the VNG-vs-bilinear comparison. RCD uses second-order
#   color-space gradients to pick the interpolation direction — much more
#   noise-robust — and interpolates R/B as ratios of G rather than as
#   additive differences, which preserves saturation on faint color
#   features where VNG tends to desaturate.
#
# Three passes over the mosaic:
#   1. Green at R/B sites. Hamilton-Adams H and V estimates, weighted by
#      the inverse-square of a second-order color gradient. The gradient
#      combines a G-plane first difference with a C-plane Laplacian
#      (C = R at R sites, B at B sites); this is more selective than
#      VNG's "sum of absolute differences" and far less random under
#      shot noise.
#   2. R/B at G sites. The two neighbors in one axis are R and the two
#      in the other axis are B (the layout depends on the pattern phase
#      detected per pixel via the color masks). Interpolate R and B as
#      G-weighted ratios of the neighbors' R-or-B-over-G, then multiply
#      by the local G. Ratio form smooths noise in dark channels where
#      the difference form amplifies it.
#   3. R at B sites and B at R sites. Diagonal ratio interpolation along
#      whichever diagonal has the smaller RCD gradient.
#
# The 2-pixel frame around the border is filled by the bilinear prefill
# and left untouched by the RCD passes, so the core loops don't need
# out-of-bounds handling. On a typical OSC stack frame the loss of RCD
# quality on that frame (~0.1% of the pixels) is invisible.
# ─────────────────────────────────────────────────────────────────────────

def _rcd_build_masks(bp, H, W):
    """Build R, G, B boolean masks for a given Bayer phase."""
    # The CFA is a 2x2 period: _CFA_CHAN[bp][phase] is the channel at
    # phase = (y & 1) * 2 + (x & 1). Set the four parity slices directly
    # rather than building full-frame index/colour maps -- the np.indices
    # version cost ~110 ms per 8 Mpx frame, every frame. (Direct-slice
    # form from Spec-Chum.)
    masks = tuple(np.zeros((H, W), dtype=np.bool_) for _ in range(3))
    for phase, channel in enumerate(_CFA_CHAN[bp]):
        masks[channel][phase // 2::2, phase % 2::2] = True
    return masks


@njit(parallel=True, fastmath=True, cache=True)
def _rcd_green_at_rb(image, out, r_mask, b_mask, noise_sigma, denoise_k):
    """Phase 1 — RCD green at R/B sites, noise-adaptive (Chen/Nguyen RCD-N).

    Hamilton-Adams H and V estimates for G, weighted by inverse-square of
    a second-order color-space gradient (G first difference + C-channel
    Laplacian). Writes G into out[:,:,1] at every R and B interior pixel.

    `noise_sigma` is a MAD-based per-frame estimate of the raw mosaic's
    shot+read noise standard deviation (0.0 disables denoising; falls back
    to the original Rodríguez 2016 behavior). `denoise_k` scales the noise
    floor subtracted from the raw gradient magnitudes before direction
    weighting; k ≈ 4 matches the LMMSE literature's ~3-4σ "edge is real"
    threshold. In genuinely flat/dark regions this collapses D_H and D_V
    to near zero, and the arithmetic mean of G_H and G_V falls out — but
    without the Laplacian amplifying raw-pixel noise, because the floor
    subtraction also damps the C-channel second difference's contribution
    to the direction pick. On real edges above a few σ the subtraction
    is negligible and the standard RCD direction selection returns.
    """
    H, W, _ = out.shape
    eps = 1e-10
    # Scale the raw-pixel noise to the 4-term gradient magnitude: the first-
    # difference term has σ ≈ √2·σ_raw and the Laplacian term σ ≈ √6·σ_raw,
    # so the full |·|+|·| sum has an expected noise floor of about √2+√6 ≈ 3.9
    # times σ_raw. k_denoise then multiplies that for the "edge is real" test.
    noise_floor = denoise_k * (1.414 + 2.449) * noise_sigma
    for y in prange(2, H - 2):
        for x in range(2, W - 2):
            is_r = r_mask[y, x]
            is_b = b_mask[y, x]
            if not (is_r or is_b):
                continue
            c = image[y, x]  # the sampled R or B value here

            # Hamilton-Adams H/V G estimates. The Laplacian correction on
            # the center-color channel removes the DC bias in the simple
            # neighbor-average G estimate.
            G_H = 0.5 * (image[y, x - 1] + image[y, x + 1]) \
                + 0.25 * (2.0 * c - image[y, x - 2] - image[y, x + 2])
            G_V = 0.5 * (image[y - 1, x] + image[y + 1, x]) \
                + 0.25 * (2.0 * c - image[y - 2, x] - image[y + 2, x])

            # RCD gradient. First term is a plain G first difference (the
            # VNG-style edge detector); second is the Laplacian of the
            # center color — a second-order signal that noise rarely
            # pushes above an edge. Together they pick the correct
            # interpolation direction on noisy OSC data where VNG alone
            # randomizes.
            D_H = abs(image[y, x - 1] - image[y, x + 1]) \
                + abs(image[y, x - 2] - 2.0 * c + image[y, x + 2])
            D_V = abs(image[y - 1, x] - image[y + 1, x]) \
                + abs(image[y - 2, x] - 2.0 * c + image[y + 2, x])

            # Noise-floor subtraction (Chen/Nguyen RCD-N). Below the floor
            # the direction cue is indistinguishable from noise, so we zero
            # it; above, the subtraction is tiny and the full RCD gradient
            # drives the pick. This is the single change vs. Rodríguez 2016.
            if noise_floor > 0.0:
                D_H = D_H - noise_floor
                if D_H < 0.0:
                    D_H = 0.0
                D_V = D_V - noise_floor
                if D_V < 0.0:
                    D_V = 0.0

            # Inverse-square weighting biases strongly toward the smaller
            # gradient direction without being binary (helps on 45° edges).
            w_H = 1.0 / ((D_H * D_H) + eps)
            w_V = 1.0 / ((D_V * D_V) + eps)
            G_est = (w_H * G_H + w_V * G_V) / (w_H + w_V)
            if G_est < 0.0:
                G_est = 0.0
            out[y, x, 1] = G_est


@njit(parallel=True, fastmath=True, cache=True)
def _rcd_rb_at_g(image, out, g_mask, r_mask, b_mask):
    """Phase 2 — RCD R and B at G sites, difference form (Malvar/HA).

    At every G site, two of the four 4-neighbors are R and two are B
    (perpendicular axes). Which axis holds which color depends on the
    pattern phase — we read it off the mask instead of threading a
    pattern index down, so the kernel is pattern-agnostic.

    Interpolates in color-difference space: R = G + mean((R_neighbor -
    G_neighbor)). We previously used the ratio form R = G * mean(R/G),
    which propagated Phase-1 G overshoot multiplicatively — producing
    green star cores and a purple background on linear astro data where
    G_est at R/B sites regularly exceeds the actual local G by orders of
    magnitude at high-contrast features. Difference form is additive and
    well-behaved across the full linear dynamic range (0..many), which is
    the regime SASpro feeds the demosaic (flat-divided floats > 1.0 are
    normal). Standard choice for linear astro data; what dcraw-style AHD
    and Malvar-He-Cutler use.
    """
    H, W, _ = out.shape
    for y in prange(1, H - 1):
        for x in range(1, W - 1):
            if not g_mask[y, x]:
                continue
            g_c = out[y, x, 1]

            # Decide which axis is R vs B by sampling the mask once. Each
            # G site has exactly two R neighbors on one axis and two B on
            # the other — the mask tells us which. We use the "left"
            # neighbor's color as a probe; the opposite is symmetric.
            if r_mask[y, x - 1]:
                # Horizontal = R axis, Vertical = B axis
                r_h1 = out[y, x - 1, 0]; g_h1 = out[y, x - 1, 1]
                r_h2 = out[y, x + 1, 0]; g_h2 = out[y, x + 1, 1]
                b_v1 = out[y - 1, x, 2]; g_v1 = out[y - 1, x, 1]
                b_v2 = out[y + 1, x, 2]; g_v2 = out[y + 1, x, 1]
                r_est = g_c + 0.5 * ((r_h1 - g_h1) + (r_h2 - g_h2))
                b_est = g_c + 0.5 * ((b_v1 - g_v1) + (b_v2 - g_v2))
            else:
                # Horizontal = B axis, Vertical = R axis
                b_h1 = out[y, x - 1, 2]; g_h1 = out[y, x - 1, 1]
                b_h2 = out[y, x + 1, 2]; g_h2 = out[y, x + 1, 1]
                r_v1 = out[y - 1, x, 0]; g_v1 = out[y - 1, x, 1]
                r_v2 = out[y + 1, x, 0]; g_v2 = out[y + 1, x, 1]
                r_est = g_c + 0.5 * ((r_v1 - g_v1) + (r_v2 - g_v2))
                b_est = g_c + 0.5 * ((b_h1 - g_h1) + (b_h2 - g_h2))
            if r_est < 0.0: r_est = 0.0
            if b_est < 0.0: b_est = 0.0
            out[y, x, 0] = r_est
            out[y, x, 2] = b_est


@njit(parallel=True, fastmath=True, cache=True)
def _rcd_rb_at_br(image, out, r_mask, b_mask, noise_sigma, denoise_k):
    """Phase 3 — RCD R at B sites and B at R sites, difference form.

    Diagonal neighbors of an R site are B (and vice-versa). Picks the
    diagonal (NE-SW vs NW-SE) with the smaller RCD gradient and takes a
    difference-form average along that diagonal: C = G + mean((C_diag -
    G_diag)). Second-order diagonal gradient weighting is kept — that's
    the direction picker and it's the actually novel part of RCD, which
    stays noise-robust. The ratio form on this step was replaced for the
    same reason as Phase 2: Phase-1 G overshoot at star cores was being
    multiplied through here, producing the color crosses on bright stars.

    `noise_sigma` and `denoise_k` enable the RCD-N noise-floor subtraction
    on the diagonal direction gradients, matching Phase 1.
    """
    H, W, _ = out.shape
    eps = 1e-10
    # Diagonal gradient has one C first-difference (σ ≈ √2·σ_raw) and one
    # G-channel Laplacian (σ ≈ √6·σ_raw) — same shape as Phase 1.
    noise_floor = denoise_k * (1.414 + 2.449) * noise_sigma
    for y in prange(2, H - 2):
        for x in range(2, W - 2):
            is_r = r_mask[y, x]
            is_b = b_mask[y, x]
            if not (is_r or is_b):
                continue
            g_c = out[y, x, 1]
            # Diagonal neighbors (both diagonals carry the opposite color)
            nw_c = out[y - 1, x - 1, 2 if is_r else 0]
            ne_c = out[y - 1, x + 1, 2 if is_r else 0]
            sw_c = out[y + 1, x - 1, 2 if is_r else 0]
            se_c = out[y + 1, x + 1, 2 if is_r else 0]
            g_nw = out[y - 1, x - 1, 1]
            g_ne = out[y - 1, x + 1, 1]
            g_sw = out[y + 1, x - 1, 1]
            g_se = out[y + 1, x + 1, 1]
            # Second-order diagonal gradients, same spirit as phase 1 but
            # along NE-SW and NW-SE. The G-Laplacian term captures real
            # diagonal edges without being fooled by chrominance noise.
            D_NESW = abs(ne_c - sw_c) + abs(2.0 * g_c - g_ne - g_sw)
            D_NWSE = abs(nw_c - se_c) + abs(2.0 * g_c - g_nw - g_se)
            # Noise-floor subtraction (see Phase 1).
            if noise_floor > 0.0:
                D_NESW = D_NESW - noise_floor
                if D_NESW < 0.0:
                    D_NESW = 0.0
                D_NWSE = D_NWSE - noise_floor
                if D_NWSE < 0.0:
                    D_NWSE = 0.0
            w1 = 1.0 / ((D_NESW * D_NESW) + eps)
            w2 = 1.0 / ((D_NWSE * D_NWSE) + eps)
            # Difference-correct each diagonal independently, then weighted-blend
            c_NESW = g_c + 0.5 * ((ne_c - g_ne) + (sw_c - g_sw))
            c_NWSE = g_c + 0.5 * ((nw_c - g_nw) + (se_c - g_se))
            c_est = (w1 * c_NESW + w2 * c_NWSE) / (w1 + w2)
            if c_est < 0.0:
                c_est = 0.0
            if is_r:
                out[y, x, 2] = c_est   # need B at this R site
            else:
                out[y, x, 0] = c_est   # need R at this B site


def _estimate_mosaic_noise_sigma(image_data, g_mask) -> float:
    """Robust per-frame raw-mosaic noise σ, used by RCD-N.

    Uses MAD of a Laplacian response on the green sub-plane: that cancels
    low-frequency signal (gradients, flats, nebulosity) and leaves pixel-
    scale fluctuations whose MAD ≈ σ·√(sum of filter weights²)/0.6745. We
    sample on green because it's the densest CFA plane, which gives a
    reliable estimate even on sparse star fields. Sub-sampled to a cap of
    ~250k pixels for cost: on a 6224×4168 frame the full green plane is
    13M pixels and the estimate converges well below 1% at 250k.
    """
    H, W = image_data.shape
    # Collect green pixels (via mask) at a stride that caps sample size.
    # Each pixel is cheap but we don't need all 13M — ~250k is plenty.
    stride_y = 1
    stride_x = 1
    total_green = int(g_mask.sum())
    target = 250_000
    if total_green > target:
        # pick a stride so that total/stride² ≈ target
        s = int(np.sqrt(total_green / target))
        if s < 1:
            s = 1
        # The stride MUST be odd. This walks the full index grid and keeps the
        # points that land on a green site, but a constant EVEN stride only
        # ever visits CFA phase 0 (y&1 == 0 and x&1 == 0). Phase 0 is R for
        # RGGB and B for BGGR, so not one green pixel is collected: `samples`
        # comes back empty, this returns 0.0, and the RCD-N noise-floor
        # subtraction is silently disabled for the whole frame.
        # int(sqrt(total_green / 250_000)) lands on an even number for many
        # common sensors -- IMX571 bin1 and bin2, IMX533, IMX294, IMX183,
        # IMX464 and most full-frame DSLRs all give s = 2, 4 or 6.
        # GRBG/GBRG, whose phase 0 IS green, instead collect every grid point
        # and overshoot the 250k sample target by ~4x. An odd stride keeps
        # both green sub-lattices reachable and the sample count near target
        # for every pattern.
        if s % 2 == 0:
            s += 1
        stride_y = s
        stride_x = s
    # Laplacian on green pixels (3-tap horizontal + 3-tap vertical) at g sites
    # that have green neighbors 2 away in both axes (always true for Bayer).
    #
    # Vectorized over the same strided grid, in the same row-major order.
    # This used to be a pure-Python double loop: ~250 ms per frame with the
    # GIL held throughout, so concurrent normalization workers queued behind
    # it one frame at a time however many cores the machine had.
    ys = slice(2, H - 2, stride_y)
    xs = slice(2, W - 2, stride_x)
    m = g_mask[ys, xs]
    if not m.any():
        return 0.0
    # Match the scalar loop's arithmetic on every numpy: `4.0 * f32 scalar`
    # promoted to float64 on numpy 1.x and stays float32 on numpy 2, and
    # result_type reproduces whichever this numpy does. (Spec-Chum caught
    # the numpy 1.x difference.) RCD-N's direction picks stay bit-identical.
    _dt = np.result_type(4.0, image_data.dtype.type(0))
    def _tap(rows, cols):           # strided slice first, then convert
        return image_data[rows, cols].astype(_dt, copy=False)
    lap = (4.0 * _tap(ys, xs)
           - _tap(slice(0, H - 4, stride_y), xs)
           - _tap(slice(4, H, stride_y), xs)
           - _tap(ys, slice(0, W - 4, stride_x))
           - _tap(ys, slice(4, W, stride_x)))
    arr = lap[m].astype(np.float32)
    mad = float(np.median(np.abs(arr - np.median(arr))))
    # σ_raw = MAD * 1.4826 / √(Σw²); 4-tap Laplacian with weights (4,-1,-1,-1,-1)
    # has √(16+4) = √20. Convert: σ_raw = (MAD * 1.4826) / √20.
    sigma = (mad * 1.4826) / 4.4721
    if not np.isfinite(sigma) or sigma < 0.0:
        return 0.0
    return sigma


@njit(parallel=True, cache=True)
def _clip_blend_lerp(out, bilinear, blend):
    """out = out * (1 - blend) + bilinear * blend, per channel, in place.

    The same float32 operations in the same order as the numpy expression
    it replaces (no fastmath, so no FMA contraction): bit-identical output.
    The numpy form broadcast an (H,W,1) mask over (H,W,3), which runs its
    inner loop three elements at a time and allocates two full-frame
    temporaries -- ~290 ms per 4K frame, single-threaded.
    """
    H, W, C = out.shape
    one = np.float32(1.0)
    for y in prange(H):
        for x in range(W):
            b = blend[y, x]
            w = one - b
            for c in range(C):
                out[y, x, c] = out[y, x, c] * w + bilinear[y, x, c] * b
    return out


def _rcd_build_clip_blend(image_data: np.ndarray,
                          clip_threshold: float,
                          clip_feather: float) -> np.ndarray | None:
    """Build a soft (H,W) blend mask for RCD → bilinear crossfade near clip.

    At saturated star cores the color-difference assumption that underpins
    RCD, VNG, and AHD breaks down: one channel (usually G, which has 2× the
    QE of R or B on most CMOS) clips first, so the recovered color
    differences are wrong by construction, not just noisy. Bilinear doesn't
    care — it only averages — so we fall back to it there and crossfade
    smoothly in a neighborhood around the clipped pixel.

    Returns a float32 mask in [0, 1] (1 = full bilinear, 0 = full RCD), or
    None if no pixel is above `clip_threshold`. The 3-pixel dilation covers
    RCD's ±2-pixel read neighborhood, so RCD contributions whose inputs
    include a clipped pixel are suppressed in the result. The Gaussian
    feather with σ = `clip_feather` prevents a visible mask seam.
    """
    # Fast short-circuit: on frames with no near-clip pixels (any flat-field
    # calibrated subs, most faint-target data), skip the OpenCV calls.
    hard = image_data >= clip_threshold
    if not hard.any():
        return None
    hard = hard.view(np.uint8)          # bool -> 0/1 bytes, no copy
    # Dilate ±3 px so every RCD interior pixel whose read neighborhood
    # touches a clipped sample is counted. Rectangular kernel is fine —
    # the Gaussian feather below rounds the edges.
    k = np.ones((7, 7), np.uint8)
    dilated = cv2.dilate(hard, k)
    # Feather to a soft mask. σ in pixels; a 2–3 px σ gives a transition
    # band of ~6–9 px, well below any realistic star-core radius but wide
    # enough to hide the step from a viewer.
    sigma = max(0.5, float(clip_feather))
    ksize = int(2 * round(3.0 * sigma) + 1)
    soft = cv2.GaussianBlur(dilated.astype(np.float32), (ksize, ksize), sigma)
    # Normalize: dilation output was 0 or 1, so the blur stays in [0,1].
    # Clamp defensively in case floating-point drift pushes a hair over.
    np.clip(soft, 0.0, 1.0, out=soft)
    return soft


def _rcd_demosaic(image_data, bp, denoise: bool = True, denoise_k: float = 4.0,
                  clip_blend: bool = True, clip_threshold: float = 0.95,
                  clip_feather: float = 2.0):
    """Full RCD demosaic: raw 2D mosaic + pattern string -> (H,W,3) float32.

    Mirrors _vng_demosaic's shape — bilinear prefill then three refinement
    passes over the 2-px-interior. Border (2-pixel frame) keeps the
    bilinear estimate so the core loops stay out-of-bounds-free.

    `denoise=True` enables the Chen/Nguyen RCD-N noise-floor subtraction on
    the Phase-1 and Phase-3 direction gradients: a per-frame σ is estimated
    once from the raw mosaic (Laplacian-MAD on the green sub-plane) and
    passed to the kernels. In flat/dark regions this stops shot noise from
    randomizing the direction pick and leaves a cleaner background without
    softening real edges above k_denoise·σ (default k=4, i.e. the LMMSE-
    standard "edge is real" threshold). Set denoise=False (or k=0) to run
    plain Rodríguez 2016 RCD.

    `clip_blend=True` crossfades RCD → bilinear in a soft neighborhood
    around saturated samples (any CFA pixel ≥ `clip_threshold`). This
    addresses RCD's known dark-halo artifact at bright star cores:
    differential channel clipping (G saturates before R/B on most CMOS)
    breaks the color-difference assumption underlying every ratio/
    difference-form interpolator, and bilinear — which just averages — is
    the safe fallback. Costs ~1 dilation + 1 Gaussian blur + 1 lerp over
    the full frame; a fraction of RCD's own cost, and skipped entirely on
    frames with no near-clip pixels. `clip_feather` is the Gaussian σ in
    pixels for the mask transition (2 px ≈ 6-9 px blend band).
    """
    H, W = image_data.shape
    r_mask, g_mask, b_mask = _rcd_build_masks(bp, H, W)
    r0, c0, r1, c1 = _CFA_CHAN[bp]
    # The blend mask depends only on the raw mosaic, so resolve it first:
    # frames with no near-clip pixels then skip the full-frame RGB copy
    # below (~100 MB at 4K). (Spec-Chum.)
    blend = (_rcd_build_clip_blend(image_data, clip_threshold, clip_feather)
             if clip_blend else None)
    bilinear = _vng_bilinear_prefill(image_data, r0, c0, r1, c1)
    # Hold onto the bilinear estimate separately — the RCD passes mutate
    # `out` in place, but if we're blending we need the untouched baseline.
    out = bilinear.copy() if blend is not None else bilinear
    if denoise and denoise_k > 0.0:
        sigma = _estimate_mosaic_noise_sigma(image_data, g_mask)
    else:
        sigma = 0.0
    _rcd_green_at_rb(image_data, out, r_mask, b_mask, sigma, denoise_k)
    _rcd_rb_at_g(image_data, out, g_mask, r_mask, b_mask)
    _rcd_rb_at_br(image_data, out, r_mask, b_mask, sigma, denoise_k)
    # Crossfade back to bilinear in saturated neighborhoods. Done after the
    # RCD passes so the un-clipped majority of the frame gets RCD's full
    # treatment; only star cores and their immediate halos see bilinear.
    if blend is not None:
        # out = (1-blend)*out + blend*bilinear, per channel.
        _clip_blend_lerp(out, bilinear, blend)
    return out


# ─────────────────────────────────────────────────────────────────────────
# AHD — Adaptive Homogeneity-Directed demosaicing (Hirakawa & Parks, 2005)
#
# AHD builds two full-resolution RGB candidates — one from horizontal
# interpolation only, one from vertical — then picks per pixel which one
# to keep based on a local-homogeneity score computed in CIELab space.
# The idea: on a horizontal edge, horizontal interpolation produces a
# locally-flat chrominance region (good homogeneity); vertical
# interpolation across the edge produces a chrominance stripe (bad
# homogeneity). The homogeneity map identifies which direction got it
# right at every pixel without needing an explicit edge detector.
#
# Why bother in a suite that already has RCD-N: AHD is a different kind
# of win than RCD. RCD uses noise-adaptive second-order gradients to
# make a smart H/V choice per pixel; AHD actually reconstructs both and
# compares the result in a perceptually-weighted color space. On frames
# with lots of fine-scale detail (planetary, lunar, dense star fields,
# daylight subjects) AHD generally edges out RCD on PSNR benchmarks.
# RCD still wins on faint nebulosity where its noise-adaptive gradient
# pick really matters. Having both lets users pick based on content.
# ─────────────────────────────────────────────────────────────────────────

@njit(parallel=True, fastmath=True, cache=True)
def _ahd_fill_green_candidates(image, out_h, out_v, r_mask, b_mask):
    """Phase 1 of AHD: Hamilton-Adams green at R/B sites, both H and V.

    out_h and out_v are seeded from the bilinear prefill (so border
    pixels and G sites already carry a sensible G value) before this
    runs; this kernel overwrites G only at R/B interior sites.
    """
    H, W, _ = out_h.shape
    for y in prange(2, H - 2):
        for x in range(2, W - 2):
            if not (r_mask[y, x] or b_mask[y, x]):
                continue
            c = image[y, x]
            G_H = 0.5 * (image[y, x - 1] + image[y, x + 1]) \
                + 0.25 * (2.0 * c - image[y, x - 2] - image[y, x + 2])
            G_V = 0.5 * (image[y - 1, x] + image[y + 1, x]) \
                + 0.25 * (2.0 * c - image[y - 2, x] - image[y + 2, x])
            if G_H < 0.0: G_H = 0.0
            if G_V < 0.0: G_V = 0.0
            out_h[y, x, 1] = G_H
            out_v[y, x, 1] = G_V


@njit(parallel=True, fastmath=True, cache=True)
def _ahd_fill_rb(out, g_mask, r_mask, b_mask):
    """Phase 2 of AHD: R and B everywhere, difference form.

    Operates in-place on a candidate that already has G filled at every
    pixel. R-at-G and B-at-G use the 4-neighbor R and B samples (which
    sit on perpendicular axes at every G site); R-at-B and B-at-R use
    the 4-diagonal neighbors. Both use the same (C - G) + G form as
    RCD's fixed Phase 2/3 — safe on linear astro data.
    """
    H, W, _ = out.shape
    # R/B at G sites
    for y in prange(1, H - 1):
        for x in range(1, W - 1):
            if not g_mask[y, x]:
                continue
            g_c = out[y, x, 1]
            if r_mask[y, x - 1]:
                # Horizontal axis holds R, vertical holds B
                r_h1 = out[y, x - 1, 0]; g_h1 = out[y, x - 1, 1]
                r_h2 = out[y, x + 1, 0]; g_h2 = out[y, x + 1, 1]
                b_v1 = out[y - 1, x, 2]; g_v1 = out[y - 1, x, 1]
                b_v2 = out[y + 1, x, 2]; g_v2 = out[y + 1, x, 1]
                r_est = g_c + 0.5 * ((r_h1 - g_h1) + (r_h2 - g_h2))
                b_est = g_c + 0.5 * ((b_v1 - g_v1) + (b_v2 - g_v2))
            else:
                b_h1 = out[y, x - 1, 2]; g_h1 = out[y, x - 1, 1]
                b_h2 = out[y, x + 1, 2]; g_h2 = out[y, x + 1, 1]
                r_v1 = out[y - 1, x, 0]; g_v1 = out[y - 1, x, 1]
                r_v2 = out[y + 1, x, 0]; g_v2 = out[y + 1, x, 1]
                r_est = g_c + 0.5 * ((r_v1 - g_v1) + (r_v2 - g_v2))
                b_est = g_c + 0.5 * ((b_h1 - g_h1) + (b_h2 - g_h2))
            if r_est < 0.0: r_est = 0.0
            if b_est < 0.0: b_est = 0.0
            out[y, x, 0] = r_est
            out[y, x, 2] = b_est
    # R at B sites and B at R sites — 4-diagonal neighbors.
    for y in prange(1, H - 1):
        for x in range(1, W - 1):
            is_r = r_mask[y, x]
            is_b = b_mask[y, x]
            if not (is_r or is_b):
                continue
            g_c = out[y, x, 1]
            tgt_c = 2 if is_r else 0  # need B at R, R at B
            c_nw = out[y - 1, x - 1, tgt_c]; g_nw = out[y - 1, x - 1, 1]
            c_ne = out[y - 1, x + 1, tgt_c]; g_ne = out[y - 1, x + 1, 1]
            c_sw = out[y + 1, x - 1, tgt_c]; g_sw = out[y + 1, x - 1, 1]
            c_se = out[y + 1, x + 1, tgt_c]; g_se = out[y + 1, x + 1, 1]
            # Average over all four diagonals in difference form.
            c_est = g_c + 0.25 * ((c_nw - g_nw) + (c_ne - g_ne)
                                  + (c_sw - g_sw) + (c_se - g_se))
            if c_est < 0.0:
                c_est = 0.0
            out[y, x, tgt_c] = c_est


# D65 scaled whitepoint for Lab conversion. Reusing the matrix constants
# already defined above for the rgb_to_xyz / xyz_to_lab kernels. On linear
# astro data we skip the sRGB gamma inverse and feed linear RGB directly
# — the matrix is for sRGB primaries + D65, which is a fine choice of
# perceptually-weighted space for the homogeneity test even without gamma.
@njit(parallel=True, fastmath=True, cache=True)
def _ahd_rgb_to_lab_linear(rgb, lab_out):
    """Linear RGB (as sRGB primaries, D65) → CIELab, in-place-ish.

    `lab_out` is a preallocated (H, W, 3) float32 buffer. Writes L, a, b.
    The piecewise f() uses the standard δ=6/29 cube-root curve.
    """
    H, W, _ = rgb.shape
    delta = 6.0 / 29.0
    delta3 = delta * delta * delta
    three_delta2 = 3.0 * delta * delta
    four_29 = 4.0 / 29.0
    for y in prange(H):
        for x in range(W):
            r = rgb[y, x, 0]
            g = rgb[y, x, 1]
            b = rgb[y, x, 2]
            X = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047
            Y = (0.2126729 * r + 0.7151522 * g + 0.0721750 * b) / 1.00000
            Z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883
            # f(t)
            if X > delta3:
                fx = X ** (1.0 / 3.0)
            else:
                fx = X / three_delta2 + four_29
            if Y > delta3:
                fy = Y ** (1.0 / 3.0)
            else:
                fy = Y / three_delta2 + four_29
            if Z > delta3:
                fz = Z ** (1.0 / 3.0)
            else:
                fz = Z / three_delta2 + four_29
            lab_out[y, x, 0] = 116.0 * fy - 16.0
            lab_out[y, x, 1] = 500.0 * (fx - fy)
            lab_out[y, x, 2] = 200.0 * (fy - fz)


@njit(parallel=True, fastmath=True, cache=True)
def _ahd_homogeneity_map(lab, hom_out, ball):
    """Phase 4: compute per-pixel homogeneity in Lab space.

    For each pixel, counts how many of its 4 cardinal neighbors are
    within `ball` CIE76 distance in Lab. A ball of 1.0 CIE76 unit is
    just below the Just-Noticeable-Difference and matches the original
    Hirakawa paper's ε. Writes an integer count 0..4 into hom_out as
    float32 (plain float for easier downstream smoothing).

    Note: We don't separate L and chroma thresholds (as some variants
    do). On linear astro data the brightness-vs-chroma distinction
    matters less, and the single-ball test is both simpler and faster.
    """
    H, W, _ = lab.shape
    for y in prange(1, H - 1):
        for x in range(1, W - 1):
            Lc = lab[y, x, 0]; ac = lab[y, x, 1]; bc = lab[y, x, 2]
            count = 0.0
            # 4-connected neighbors
            for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                yy = y + dy; xx = x + dx
                dL = lab[yy, xx, 0] - Lc
                da = lab[yy, xx, 1] - ac
                db = lab[yy, xx, 2] - bc
                d2 = dL * dL + da * da + db * db
                if d2 <= ball * ball:
                    count += 1.0
            hom_out[y, x] = count


@njit(parallel=True, fastmath=True, cache=True)
def _ahd_box_blur_3x3(src, dst):
    """3×3 box smoothing of the homogeneity map (Hirakawa Phase 4b).

    Smoothing the per-pixel integer count means pixels at a 1-pixel-wide
    chrominance stripe (where only ONE direction scored 4/4 and the other
    scored, say, 2/4) still get a clear winner after neighborhood averaging.
    Without this step you can see 1-pixel direction flip-flopping, which
    looks like fine salt-and-pepper noise in the output.
    """
    H, W = src.shape
    for y in prange(1, H - 1):
        for x in range(1, W - 1):
            s = 0.0
            for dy in range(-1, 2):
                for dx in range(-1, 2):
                    s += src[y + dy, x + dx]
            dst[y, x] = s * (1.0 / 9.0)


@njit(parallel=True, fastmath=True, cache=True)
def _ahd_select_winner(cand_h, cand_v, hom_h, hom_v, out):
    """Phase 5: per-pixel pick between the two candidates by homogeneity.

    Tie-break by averaging — a tie means neither direction found a clear
    edge, so averaging reduces noise without smearing anything real.
    Border pixels (where the homogeneity map is 0) fall back to the
    H candidate's bilinear seed, which is already correct there.
    """
    H, W, _ = out.shape
    for y in prange(H):
        for x in range(W):
            hH = hom_h[y, x]; hV = hom_v[y, x]
            if hH > hV:
                out[y, x, 0] = cand_h[y, x, 0]
                out[y, x, 1] = cand_h[y, x, 1]
                out[y, x, 2] = cand_h[y, x, 2]
            elif hV > hH:
                out[y, x, 0] = cand_v[y, x, 0]
                out[y, x, 1] = cand_v[y, x, 1]
                out[y, x, 2] = cand_v[y, x, 2]
            else:
                out[y, x, 0] = 0.5 * (cand_h[y, x, 0] + cand_v[y, x, 0])
                out[y, x, 1] = 0.5 * (cand_h[y, x, 1] + cand_v[y, x, 1])
                out[y, x, 2] = 0.5 * (cand_h[y, x, 2] + cand_v[y, x, 2])


def _ahd_demosaic(image_data, bp, lab_ball: float = 1.0,
                  clip_blend: bool = True, clip_threshold: float = 0.95,
                  clip_feather: float = 2.0):
    """Full AHD demosaic: raw 2D mosaic + pattern string -> (H,W,3) float32.

    Pipeline:
      1. Bilinear prefill for both H and V candidates (shared starting
         point; the G at R/B sites is overwritten per direction next).
      2. Hamilton-Adams G at R/B sites, horizontal and vertical, into
         the two candidates independently.
      3. R and B everywhere in each candidate (difference form; same
         math as RCD's fixed Phase 2/3). Produces two full RGB images.
      4. Convert each to CIELab (linear → XYZ → Lab, D65).
      5. Compute per-pixel 4-neighbor homogeneity in Lab for each.
      6. 3×3 box-smooth both homogeneity maps.
      7. Per pixel, pick the candidate with higher smoothed homogeneity;
         tie-break by averaging.
      8. Optional: crossfade back to the shared bilinear prefill in soft
         neighborhoods around saturated samples (same mechanism as RCD's
         clip crossfade — addresses the blue/magenta-cored star artifact
         AHD shows on linear astro data, caused by the Lab-homogeneity
         test picking directions that favor the under-clipped channel
         at differentially-clipped star cores).

    `lab_ball`: CIE76 radius for the homogeneity test. 1.0 ≈ just-
    noticeable-difference, which is the Hirakawa paper's default. Larger
    values make AHD less direction-sensitive (approaches bilinear);
    smaller values make it more aggressive (approaches a pure directional
    pick, less tolerant of noise).

    `clip_blend=True` crossfades AHD → bilinear in a soft neighborhood
    around saturated samples. Short-circuits on frames with no near-clip
    pixels (flat-field-calibrated faint-target data pays zero cost).
    `clip_feather` is the Gaussian σ in pixels for the mask transition.
    """
    H, W = image_data.shape
    r_mask, g_mask, b_mask = _rcd_build_masks(bp, H, W)
    r0, c0, r1, c1 = _CFA_CHAN[bp]
    # Shared starting candidate: a bilinear prefill. We hold onto it as
    # `bilinear` for the clip crossfade; both candidates derive from a
    # copy so the AHD passes don't mutate the baseline.
    bilinear = _vng_bilinear_prefill(image_data, r0, c0, r1, c1)
    # The blend mask depends only on the raw mosaic. With nothing to blend
    # the baseline is never read again, so cand_h can take it over instead
    # of copying it (same idea as RCD's conditional copy).
    blend = (_rcd_build_clip_blend(image_data, clip_threshold, clip_feather)
             if clip_blend else None)
    cand_v = bilinear.copy()
    cand_h = bilinear.copy() if blend is not None else bilinear
    # Phase 1: directional G at R/B sites.
    _ahd_fill_green_candidates(image_data, cand_h, cand_v, r_mask, b_mask)
    # Phase 2: R and B everywhere, in each candidate independently.
    _ahd_fill_rb(cand_h, g_mask, r_mask, b_mask)
    _ahd_fill_rb(cand_v, g_mask, r_mask, b_mask)
    # Phase 3: Lab conversion. Preallocate the two Lab buffers once.
    lab_h = np.empty((H, W, 3), dtype=np.float32)
    lab_v = np.empty((H, W, 3), dtype=np.float32)
    _ahd_rgb_to_lab_linear(cand_h, lab_h)
    _ahd_rgb_to_lab_linear(cand_v, lab_v)
    # Phase 4: homogeneity + smoothing.
    hom_h = np.zeros((H, W), dtype=np.float32)
    hom_v = np.zeros((H, W), dtype=np.float32)
    _ahd_homogeneity_map(lab_h, hom_h, lab_ball)
    _ahd_homogeneity_map(lab_v, hom_v, lab_ball)
    hom_h_s = np.empty_like(hom_h)
    hom_v_s = np.empty_like(hom_v)
    _ahd_box_blur_3x3(hom_h, hom_h_s)
    _ahd_box_blur_3x3(hom_v, hom_v_s)
    # Phase 5: pick the per-pixel winner.
    out = np.empty_like(cand_h)
    _ahd_select_winner(cand_h, cand_v, hom_h_s, hom_v_s, out)
    # Phase 8 (optional): crossfade back to bilinear in saturated
    # neighborhoods. Reuses _rcd_build_clip_blend since the mask it
    # computes is a function of the raw mosaic only — identical across
    # demosaic methods. On frames with no near-clip pixels, the helper
    # returned None above and we skip the blend entirely.
    if blend is not None:
        _clip_blend_lerp(out, bilinear, blend)
    return out


def _debayer_fits_fast_impl(image_data, bayer_pattern, cfa_drizzle=False,
                            method="edge", preserve_zeros=True,
                            rcd_denoise: bool = True,
                            rcd_denoise_k: float = 4.0,
                            rcd_clip_blend: bool = True,
                            rcd_clip_threshold: float = 0.95,
                            rcd_clip_feather: float = 2.0,
                            ahd_lab_ball: float = 1.0,
                            ahd_clip_blend: bool = True,
                            ahd_clip_threshold: float = 0.95,
                            ahd_clip_feather: float = 2.0):
    bp = (bayer_pattern or "").upper()
    interpolate = not cfa_drizzle

    # Hard-zero pixels (satellite/cosmic-ray trails clipped to exactly 0.0
    # upstream) must survive demosaic. The interp kernels use 0 as the
    # "unsampled CFA site" sentinel, so without this they treat clipped pixels
    # as holes and fill them from neighbors — reviving the removed trail and
    # defeating rejection in the stack.
    zero_mask = (image_data == 0) if preserve_zeros else None

    if bp not in ("RGGB", "BGGR", "GRBG", "GBRG"):
        raise ValueError(f"Unsupported Bayer pattern: {bayer_pattern}")

    # 1) lay down samples -- only for CFA drizzle, which wants the sparse
    # split itself. Every interpolating method builds its RGB from the raw
    # mosaic; building the split anyway cost a 3-plane allocation and a
    # full-frame kernel per frame, then went straight in the bin.
    # (Spotted by Spec-Chum.)
    out = None
    if not interpolate:
        if bp == "RGGB":
            out = debayer_RGGB_fullres_fast(image_data, interpolate=False)
        elif bp == "BGGR":
            out = debayer_BGGR_fullres_fast(image_data, interpolate=False)
        elif bp == "GRBG":
            out = debayer_GRBG_fullres_fast(image_data, interpolate=False)
        else:
            out = debayer_GBRG_fullres_fast(image_data, interpolate=False)

    # 2) method dispatch
    if interpolate:
        m = (method or "edge").lower()
        if m == "bilinear":
            r0, c0r, r1, c1r = _CFA_CHAN[bp]
            out = _bilinear_from_mosaic(image_data, r0, c0r, r1, c1r)
        elif m == "strict_cfa":
            out = np.zeros(image_data.shape[:2] + (3,), dtype=image_data.dtype)
            r0, c0r, r1, c1r = _CFA_CHAN[bp]
            _strict_cfa_fill(image_data, out, r0, c0r, r1, c1r)
        elif m == "vng":
            # VNG demosaics from the raw mosaic directly (its own bilinear
            # prefill + gradient refinement); the sparse `out` laid down
            # above is replaced. preserve_zeros is re-asserted below.
            out = _vng_demosaic(image_data, bp)
        elif m == "rcd":
            # Ratio-Corrected Demosaicing (Sanz Rodríguez, 2016) with
            # Chen/Nguyen RCD-N noise-floor subtraction on the direction
            # gradients. R/B at G and R/B at B/R sites use the difference
            # form (Malvar/HA) rather than Rodríguez's ratio form — on
            # linear astro data the ratio propagates Phase-1 G overshoot
            # multiplicatively and produces green star cores + purple
            # background. Still the best choice for OSC narrowband data,
            # where VNG speckles. The sparse `out` is replaced here.
            out = _rcd_demosaic(image_data, bp,
                                denoise=rcd_denoise,
                                denoise_k=rcd_denoise_k,
                                clip_blend=rcd_clip_blend,
                                clip_threshold=rcd_clip_threshold,
                                clip_feather=rcd_clip_feather)
        elif m == "ahd":
            # Adaptive Homogeneity-Directed demosaicing (Hirakawa &
            # Parks, 2005). Builds two full RGB candidates — one from
            # purely horizontal interpolation, one from vertical — and
            # picks per pixel which one has higher local homogeneity
            # in CIELab. Where RCD-N uses a gradient heuristic to pick
            # a direction, AHD actually reconstructs both and compares;
            # it tends to win on fine-detail subjects (planetary,
            # lunar, dense star fields, daylight) at the cost of ~2-3×
            # the compute of RCD. The sparse `out` is replaced here.
            out = _ahd_demosaic(image_data, bp,
                                lab_ball=ahd_lab_ball,
                                clip_blend=ahd_clip_blend,
                                clip_threshold=ahd_clip_threshold,
                                clip_feather=ahd_clip_feather)
        else:   # "edge" default
            r0, c0r, r1, c1r = _CFA_CHAN[bp]
            out = _edge_aware_from_mosaic(image_data, r0, c0r, r1, c1r)

    # 3) re-assert clipped pixels as (0,0,0) across all channels
    if zero_mask is not None and zero_mask.any():
        out[zero_mask] = 0.0

    return out


def debayer_fits_fast(image_data, bayer_pattern, cfa_drizzle=False,
                      method="edge", preserve_zeros=True,
                      rcd_denoise: bool = True,
                      rcd_denoise_k: float = 4.0,
                      rcd_clip_blend: bool = True,
                      rcd_clip_threshold: float = 0.95,
                      rcd_clip_feather: float = 2.0,
                      ahd_lab_ball: float = 1.0,
                      ahd_clip_blend: bool = True,
                      ahd_clip_threshold: float = 0.95,
                      ahd_clip_feather: float = 2.0):
    with NUMBA_PARALLEL_LOCK:
        return _debayer_fits_fast_impl(
            image_data, bayer_pattern, cfa_drizzle=cfa_drizzle,
            method=method, preserve_zeros=preserve_zeros,
            rcd_denoise=rcd_denoise, rcd_denoise_k=rcd_denoise_k,
            rcd_clip_blend=rcd_clip_blend,
            rcd_clip_threshold=rcd_clip_threshold,
            rcd_clip_feather=rcd_clip_feather,
            ahd_lab_ball=ahd_lab_ball,
            ahd_clip_blend=ahd_clip_blend,
            ahd_clip_threshold=ahd_clip_threshold,
            ahd_clip_feather=ahd_clip_feather,
        )

def debayer_raw_fast(raw_image_data, bayer_pattern="RGGB", cfa_drizzle=False,
                     method="edge", preserve_zeros=True,
                     rcd_denoise: bool = True, rcd_denoise_k: float = 4.0,
                     rcd_clip_blend: bool = True,
                     rcd_clip_threshold: float = 0.95,
                     rcd_clip_feather: float = 2.0,
                     ahd_lab_ball: float = 1.0,
                     ahd_clip_blend: bool = True,
                     ahd_clip_threshold: float = 0.95,
                     ahd_clip_feather: float = 2.0):
    return debayer_fits_fast(raw_image_data, bayer_pattern,
                             cfa_drizzle=cfa_drizzle, method=method,
                             preserve_zeros=preserve_zeros,
                             rcd_denoise=rcd_denoise,
                             rcd_denoise_k=rcd_denoise_k,
                             rcd_clip_blend=rcd_clip_blend,
                             rcd_clip_threshold=rcd_clip_threshold,
                             rcd_clip_feather=rcd_clip_feather,
                             ahd_lab_ball=ahd_lab_ball,
                             ahd_clip_blend=ahd_clip_blend,
                             ahd_clip_threshold=ahd_clip_threshold,
                             ahd_clip_feather=ahd_clip_feather)


@njit(parallel=True, fastmath=True, cache=True)
def applyPixelMath_numba(image_array, amount):
    factor = 3 ** amount
    denom_factor = 3 ** amount - 1
    height, width, channels = image_array.shape
    output = np.empty_like(image_array, dtype=np.float32)

    for y in prange(height):
        for x in prange(width):
            for c in prange(channels):
                val = (factor * image_array[y, x, c]) / (denom_factor * image_array[y, x, c] + 1)
                output[y, x, c] = min(max(val, 0.0), 1.0)  # Equivalent to np.clip()
    
    return output

@njit(parallel=True, fastmath=True, cache=True)
def adjust_saturation_numba(image_array, saturation_factor):
    height, width, channels = image_array.shape
    output = np.empty_like(image_array, dtype=np.float32)

    for y in prange(int(height)):  # Ensure y is an integer
        for x in prange(int(width)):  # Ensure x is an integer
            r, g, b = image_array[int(y), int(x)]  # Force integer indexing

            # Convert RGB to HSV manually
            max_val = max(r, g, b)
            min_val = min(r, g, b)
            delta = max_val - min_val

            # Compute Hue (H)
            if delta == 0:
                h = 0
            elif max_val == r:
                h = (60 * ((g - b) / delta) + 360) % 360
            elif max_val == g:
                h = (60 * ((b - r) / delta) + 120) % 360
            else:
                h = (60 * ((r - g) / delta) + 240) % 360

            # Compute Saturation (S)
            s = (delta / max_val) if max_val != 0 else 0
            s *= saturation_factor  # Apply saturation adjustment
            s = min(max(s, 0.0), 1.0)  # Clip saturation

            # Convert back to RGB
            if s == 0:
                r, g, b = max_val, max_val, max_val
            else:
                c = s * max_val
                x_val = c * (1 - abs((h / 60) % 2 - 1))
                m = max_val - c

                if 0 <= h < 60:
                    r, g, b = c, x_val, 0
                elif 60 <= h < 120:
                    r, g, b = x_val, c, 0
                elif 120 <= h < 180:
                    r, g, b = 0, c, x_val
                elif 180 <= h < 240:
                    r, g, b = 0, x_val, c
                elif 240 <= h < 300:
                    r, g, b = x_val, 0, c
                else:
                    r, g, b = c, 0, x_val

                r, g, b = r + m, g + m, b + m  # Add m to shift brightness

            # ✅ Fix: Explicitly cast indices to integers
            output[int(y), int(x), 0] = r
            output[int(y), int(x), 1] = g
            output[int(y), int(x), 2] = b

    return output




@njit(parallel=True, fastmath=True, cache=True)
def applySCNR_numba(image_array):
    height, width, _ = image_array.shape
    output = np.empty_like(image_array, dtype=np.float32)

    for y in prange(int(height)):
        for x in prange(int(width)):
            r, g, b = image_array[y, x]
            g = min(g, (r + b) / 2)  # Reduce green to the average of red & blue
            
            # ✅ Fix: Assign channels individually instead of a tuple
            output[int(y), int(x), 0] = r
            output[int(y), int(x), 1] = g
            output[int(y), int(x), 2] = b


    return output

# D65 reference
_Xn, _Yn, _Zn = 0.95047, 1.00000, 1.08883

# Matrix for RGB -> XYZ (sRGB => D65)
_M_rgb2xyz = np.array([
    [0.4124564, 0.3575761, 0.1804375],
    [0.2126729, 0.7151522, 0.0721750],
    [0.0193339, 0.1191920, 0.9503041]
], dtype=np.float32)

# Matrix for XYZ -> RGB (sRGB => D65)
_M_xyz2rgb = np.array([
    [ 3.2404542, -1.5371385, -0.4985314],
    [-0.9692660,  1.8760108,  0.0415560],
    [ 0.0556434, -0.2040259,  1.0572252]
], dtype=np.float32)



@njit(parallel=True, fastmath=True, cache=True)
def apply_lut_gray(image_in, lut):
    """
    Numba-accelerated application of 'lut' to a single-channel image_in in [0..1].
    'lut' is a 1D array of shape (size,) also in [0..1].
    """
    out = np.empty_like(image_in)
    height, width = image_in.shape
    size_lut = len(lut) - 1

    for y in prange(height):
        for x in range(width):
            v = image_in[y, x]
            idx = int(v * size_lut + 0.5)
            if idx < 0: idx = 0
            elif idx > size_lut: idx = size_lut
            out[y, x] = lut[idx]

    return out

@njit(parallel=True, fastmath=True, cache=True)
def apply_lut_color(image_in, lut):
    """
    Numba-accelerated application of 'lut' to a 3-channel image_in in [0..1].
    'lut' is a 1D array of shape (size,) also in [0..1].
    """
    out = np.empty_like(image_in)
    height, width, channels = image_in.shape
    size_lut = len(lut) - 1

    for y in prange(height):
        for x in range(width):
            for c in range(channels):
                v = image_in[y, x, c]
                idx = int(v * size_lut + 0.5)
                if idx < 0: idx = 0
                elif idx > size_lut: idx = size_lut
                out[y, x, c] = lut[idx]

    return out

@njit(parallel=True, fastmath=True, cache=True)
def apply_lut_mono_inplace(array2d, lut):
    """
    In-place LUT application on a single-channel 2D array in [0..1].
    'lut' has shape (size,) also in [0..1].
    """
    H, W = array2d.shape
    size_lut = len(lut) - 1
    for y in prange(H):
        for x in prange(W):
            v = array2d[y, x]
            idx = int(v * size_lut + 0.5)
            if idx < 0:
                idx = 0
            elif idx > size_lut:
                idx = size_lut
            array2d[y, x] = lut[idx]

@njit(parallel=True, fastmath=True, cache=True)
def apply_lut_color_inplace(array3d, lut):
    """
    In-place LUT application on a 3-channel array in [0..1].
    'lut' has shape (size,) also in [0..1].
    """
    H, W, C = array3d.shape
    size_lut = len(lut) - 1
    for y in prange(H):
        for x in prange(W):
            for c in range(C):
                v = array3d[y, x, c]
                idx = int(v * size_lut + 0.5)
                if idx < 0:
                    idx = 0
                elif idx > size_lut:
                    idx = size_lut
                array3d[y, x, c] = lut[idx]

@njit(parallel=True, fastmath=True, cache=True)
def rgb_to_xyz_numba(rgb):
    """
    Convert an image from sRGB to XYZ (D65).
    rgb: float32 array in [0..1], shape (H,W,3)
    returns xyz in [0..maybe >1], shape (H,W,3)
    """
    H, W, _ = rgb.shape
    out = np.empty((H, W, 3), dtype=np.float32)
    for y in prange(H):
        for x in prange(W):
            r = rgb[y, x, 0]
            g = rgb[y, x, 1]
            b = rgb[y, x, 2]
            # Multiply by M_rgb2xyz
            X = _M_rgb2xyz[0,0]*r + _M_rgb2xyz[0,1]*g + _M_rgb2xyz[0,2]*b
            Y = _M_rgb2xyz[1,0]*r + _M_rgb2xyz[1,1]*g + _M_rgb2xyz[1,2]*b
            Z = _M_rgb2xyz[2,0]*r + _M_rgb2xyz[2,1]*g + _M_rgb2xyz[2,2]*b
            out[y, x, 0] = X
            out[y, x, 1] = Y
            out[y, x, 2] = Z
    return out

@njit(parallel=True, fastmath=True, cache=True)
def xyz_to_rgb_numba(xyz):
    """
    Convert an image from XYZ (D65) to sRGB.
    xyz: float32 array, shape (H,W,3)
    returns rgb in [0..1], shape (H,W,3)
    """
    H, W, _ = xyz.shape
    out = np.empty((H, W, 3), dtype=np.float32)
    for y in prange(H):
        for x in prange(W):
            X = xyz[y, x, 0]
            Y = xyz[y, x, 1]
            Z = xyz[y, x, 2]
            # Multiply by M_xyz2rgb
            r = _M_xyz2rgb[0,0]*X + _M_xyz2rgb[0,1]*Y + _M_xyz2rgb[0,2]*Z
            g = _M_xyz2rgb[1,0]*X + _M_xyz2rgb[1,1]*Y + _M_xyz2rgb[1,2]*Z
            b = _M_xyz2rgb[2,0]*X + _M_xyz2rgb[2,1]*Y + _M_xyz2rgb[2,2]*Z
            # Clip to [0..1]
            if r < 0: r = 0
            elif r > 1: r = 1
            if g < 0: g = 0
            elif g > 1: g = 1
            if b < 0: b = 0
            elif b > 1: b = 1
            out[y, x, 0] = r
            out[y, x, 1] = g
            out[y, x, 2] = b
    return out

@njit(cache=True)
def f_lab_numba(t):
    delta = 6/29
    out = np.empty_like(t, dtype=np.float32)
    for i in range(t.size):
        val = t.flat[i]
        if val > delta**3:
            out.flat[i] = val**(1/3)
        else:
            out.flat[i] = val/(3*delta*delta) + (4/29)
    return out

@njit(parallel=True, fastmath=True, cache=True)
def xyz_to_lab_numba(xyz):
    """
    xyz => shape(H,W,3), in D65. 
    returns lab in shape(H,W,3): L in [0..100], a,b in ~[-128..127].
    """
    H, W, _ = xyz.shape
    out = np.empty((H,W,3), dtype=np.float32)
    for y in prange(H):
        for x in prange(W):
            X = xyz[y, x, 0] / _Xn
            Y = xyz[y, x, 1] / _Yn
            Z = xyz[y, x, 2] / _Zn
            fx = (X)**(1/3) if X > (6/29)**3 else X/(3*(6/29)**2) + 4/29
            fy = (Y)**(1/3) if Y > (6/29)**3 else Y/(3*(6/29)**2) + 4/29
            fz = (Z)**(1/3) if Z > (6/29)**3 else Z/(3*(6/29)**2) + 4/29
            L = 116*fy - 16
            a = 500*(fx - fy)
            b = 200*(fy - fz)
            out[y, x, 0] = L
            out[y, x, 1] = a
            out[y, x, 2] = b
    return out

@njit(parallel=True, fastmath=True, cache=True)
def lab_to_xyz_numba(lab):
    """
    lab => shape(H,W,3): L in [0..100], a,b in ~[-128..127].
    returns xyz shape(H,W,3).
    """
    H, W, _ = lab.shape
    out = np.empty((H,W,3), dtype=np.float32)
    delta = 6/29
    for y in prange(H):
        for x in prange(W):
            L = lab[y, x, 0]
            a = lab[y, x, 1]
            b = lab[y, x, 2]
            fy = (L+16)/116
            fx = fy + a/500
            fz = fy - b/200

            if fx > delta:
                xr = fx**3
            else:
                xr = 3*delta*delta*(fx - 4/29)
            if fy > delta:
                yr = fy**3
            else:
                yr = 3*delta*delta*(fy - 4/29)
            if fz > delta:
                zr = fz**3
            else:
                zr = 3*delta*delta*(fz - 4/29)

            X = _Xn * xr
            Y = _Yn * yr
            Z = _Zn * zr
            out[y, x, 0] = X
            out[y, x, 1] = Y
            out[y, x, 2] = Z
    return out

@njit(parallel=True, fastmath=True, cache=True)
def rgb_to_hsv_numba(rgb):
    H, W, _ = rgb.shape
    out = np.empty((H,W,3), dtype=np.float32)
    for y in prange(H):
        for x in prange(W):
            r = rgb[y,x,0]
            g = rgb[y,x,1]
            b = rgb[y,x,2]
            cmax = max(r,g,b)
            cmin = min(r,g,b)
            delta = cmax - cmin
            # Hue
            h = 0.0
            if delta != 0.0:
                if cmax == r:
                    h = 60*(((g-b)/delta) % 6)
                elif cmax == g:
                    h = 60*(((b-r)/delta) + 2)
                else:
                    h = 60*(((r-g)/delta) + 4)
            # Saturation
            s = 0.0
            if cmax > 0.0:
                s = delta / cmax
            v = cmax
            out[y,x,0] = h
            out[y,x,1] = s
            out[y,x,2] = v
    return out

@njit(parallel=True, fastmath=True, cache=True)
def hsv_to_rgb_numba(hsv):
    H, W, _ = hsv.shape
    out = np.empty((H,W,3), dtype=np.float32)
    for y in prange(H):
        for x in prange(W):
            h = hsv[y,x,0]
            s = hsv[y,x,1]
            v = hsv[y,x,2]
            c = v*s
            hh = (h/60.0) % 6
            x_ = c*(1 - abs(hh % 2 - 1))
            m = v - c
            r = 0.0
            g = 0.0
            b = 0.0
            if 0 <= hh < 1:
                r,g,b = c,x_,0
            elif 1 <= hh < 2:
                r,g,b = x_,c,0
            elif 2 <= hh < 3:
                r,g,b = 0,c,x_
            elif 3 <= hh < 4:
                r,g,b = 0,x_,c
            elif 4 <= hh < 5:
                r,g,b = x_,0,c
            else:
                r,g,b = c,0,x_
            out[y,x,0] = (r + m)
            out[y,x,1] = (g + m)
            out[y,x,2] = (b + m)
    return out

@njit(parallel=True, fastmath=True, cache=True)
def _cosmetic_correction_core(src, dst, H, W, C,
                              hot_sigma, cold_sigma,
                              star_mean_ratio,
                              star_max_ratio,
                              sat_threshold,
                              cold_cluster_max):
    # 5x5 neighborhood = 24 pixels excluding center
    local_vals = np.empty(24, dtype=np.float32)

    for y in prange(2, H - 2):
        for x in range(2, W - 2):
            for c in range(C if src.ndim == 3 else 1):
                # gather 5x5 ring excluding center
                k = 0
                ring_sum = 0.0
                ring_max = -1e30
                for dy in range(-2, 3):
                    for dx in range(-2, 3):
                        if dy == 0 and dx == 0:
                            continue
                        if src.ndim == 3:
                            v = src[y + dy, x + dx, c]
                        else:
                            v = src[y + dy, x + dx]
                        local_vals[k] = v
                        ring_sum += v
                        if v > ring_max:
                            ring_max = v
                        k += 1

                # median and std from 24-pixel neighborhood
                # std is more appropriate than MAD here — we want
                # sensitivity to genuine outliers, not robustness
                sorted_vals = np.sort(local_vals[:24])
                M = (sorted_vals[11] + sorted_vals[12]) * 0.5  # median of 24

                mean_val = 0.0
                for i in range(24):
                    mean_val += local_vals[i]
                mean_val /= 24.0
                sum_sq = 0.0
                for i in range(24):
                    d = local_vals[i] - mean_val
                    sum_sq += d * d
                sigma = (sum_sq / 24.0) ** 0.5 + 1e-8

                # center pixel
                T = src[y, x, c] if src.ndim == 3 else src[y, x]

                # saturation guard
                if T >= sat_threshold:
                    if src.ndim == 3:
                        dst[y, x, c] = T
                    else:
                        dst[y, x] = T
                    continue

                high = M + hot_sigma * sigma
                low  = M - cold_sigma * sigma

                replace = False

                if T > high:
                    # star guard: if neighbors form a PSF footprint, skip
                    ring_mean = ring_sum / 24.0
                    if (ring_mean / (T + 1e-8) < star_mean_ratio) and \
                       (ring_max / (T + 1e-8) < star_max_ratio):
                        replace = True
                elif T < low:
                    # cold guard: only fix isolated cold pixels
                    count_below = 0
                    for i in range(24):
                        if local_vals[i] < low:
                            count_below += 1
                    if count_below <= cold_cluster_max:
                        replace = True

                if replace:
                    if src.ndim == 3:
                        dst[y, x, c] = M
                    else:
                        dst[y, x] = M
                else:
                    if src.ndim == 3:
                        dst[y, x, c] = T
                    else:
                        dst[y, x] = T


@njit(parallel=True, fastmath=True, cache=True)
def _detect_hot_cold_pixels(src, H, W, hot_sigma, cold_sigma, avg_dev):
    """
    Pass 1: identify hot and cold pixels
    """
    hot_map  = np.zeros((H, W), dtype=np.bool_)
    cold_map = np.zeros((H, W), dtype=np.bool_)

    for y in prange(1, H - 1):
        for x in range(1, W - 1):
            T = src[y, x]

            # 5 nearest neighbors: N, S, E, W + center itself
            five = np.empty(5, dtype=np.float32)
            five[0] = src[y - 1, x]  # N
            five[1] = src[y + 1, x]  # S
            five[2] = src[y, x - 1]  # W
            five[3] = src[y, x + 1]  # E
            five[4] = T               # center

            # sort and take median of 5
            # simple insertion sort — faster than np.sort for 5 elements in numba
            for ii in range(1, 5):
                key = five[ii]
                jj = ii - 1
                while jj >= 0 and five[jj] > key:
                    five[jj + 1] = five[jj]
                    jj -= 1
                five[jj + 1] = key
            m5 = five[2]  # median of 5

            hot_thresh  = m5 + max(avg_dev, hot_sigma * avg_dev)
            cold_thresh = m5 - cold_sigma * avg_dev

            if T > hot_thresh:
                # star guard: if 3x3 neighbor average is elevated,
                # this is likely a star PSF core — don't flag it
                s = 0.0
                for dy in range(-1, 2):
                    for dx in range(-1, 2):
                        if dy == 0 and dx == 0:
                            continue
                        s += src[y + dy, x + dx]
                avg3x3 = s / 8.0
                if avg3x3 < m5 + avg_dev * 0.5:
                    hot_map[y, x] = True

            elif T < cold_thresh:
                cold_map[y, x] = True

    return hot_map, cold_map


@njit(parallel=True, fastmath=True, cache=True)
def _correct_hot_cold_pixels(src, dst, hot_map, cold_map, H, W):
    """
    Pass 2: correct flagged pixels
    """
    for y in prange(1, H - 1):
        for x in range(1, W - 1):
            if not hot_map[y, x] and not cold_map[y, x]:
                dst[y, x] = src[y, x]
                continue

            # Collect clean (non-flagged) 8-neighbors
            vals = np.empty(8, dtype=np.float32)
            k = 0
            for dy in range(-1, 2):
                for dx in range(-1, 2):
                    if dy == 0 and dx == 0:
                        continue
                    ny = y + dy
                    nx = x + dx
                    if not hot_map[ny, nx] and not cold_map[ny, nx]:
                        vals[k] = src[ny, nx]
                        k += 1

            if k == 0:
                # Rare: all 8 neighbors are also flagged
                # Fall back to using all neighbors regardless of flag status
                k = 0
                for dy in range(-1, 2):
                    for dx in range(-1, 2):
                        if dy == 0 and dx == 0:
                            continue
                        vals[k] = src[y + dy, x + dx]
                        k += 1

            # Insertion sort and median of k clean neighbors
            for ii in range(1, k):
                key = vals[ii]
                jj = ii - 1
                while jj >= 0 and vals[jj] > key:
                    vals[jj + 1] = vals[jj]
                    jj -= 1
                vals[jj + 1] = key

            mid = k // 2
            dst[y, x] = vals[mid] if k % 2 == 1 else (vals[mid - 1] + vals[mid]) * 0.5


def bulk_cosmetic_correction_numba(image,
                                   hot_sigma=3.0,
                                   cold_sigma=3.0,
                                   star_mean_ratio=0.22,
                                   star_max_ratio=0.55,
                                   sat_quantile=0.9995,
                                   protect_sigma=5.0,
                                   bayer_pattern=None,
                                   star_ratio=None):
    """
    Orchestrator: try GPU first, fall back to Numba CPU.

    `bayer_pattern` / `star_ratio` are passed straight through to the kernel.
    With a pattern set the kernel runs its CFA branch (per-phase background
    statistics + cross-colour star protection); without one it runs the mono
    structure gate on `protect_sigma` exactly as before.
    """
    from setiastro.saspro.torch_rejection import (
        cosmetic_correction_gpu, torch_available as _torch_ok,
        CFA_STAR_PROTECT_RATIO,
    )

    if star_ratio is None:
        star_ratio = CFA_STAR_PROTECT_RATIO

    return cosmetic_correction_gpu(image, hot_sigma=hot_sigma, cold_sigma=cold_sigma,
                                   protect_sigma=protect_sigma,
                                   bayer_pattern=bayer_pattern,
                                   star_ratio=star_ratio)



def bulk_cosmetic_correction_bayer(image,
                                   hot_sigma=5.5,
                                   cold_sigma=5.0,
                                   star_mean_ratio=0.22,
                                   star_max_ratio=0.55,
                                   sat_quantile=0.9995,
                                   pattern="RGGB",
                                   protect_sigma=5.0,
                                   star_ratio=None):
    """
    Bayer-safe cosmetic correction on a full CFA mosaic.

    Delegates to the kernel's CFA branch, which calibrates background
    statistics per Bayer phase and gates the hot pass on cross-colour
    evidence: a star lights every photosite under the PSF regardless of
    filter, a hot pixel lights only itself.

    This used to decimate the mosaic into four same-colour sub-planes and run
    the MONO kernel on each. Don't go back to that -- inside a sub-plane the
    nearest neighbour is 2 px away in the mosaic and the cross-colour evidence
    has been discarded before the kernel ever sees it, so tight star cores read
    as hot pixels at any protect_sigma.

    `star_mean_ratio` / `star_max_ratio` / `sat_quantile` are accepted for
    call-site compatibility and unused, as in the mono wrapper.
    """
    if pattern is None or str(pattern).upper() not in ("RGGB", "BGGR", "GRBG", "GBRG"):
        pattern = "RGGB"

    return bulk_cosmetic_correction_numba(
        image,
        hot_sigma=hot_sigma,
        cold_sigma=cold_sigma,
        protect_sigma=protect_sigma,
        bayer_pattern=str(pattern).upper(),
        star_ratio=star_ratio,
    )


@njit(parallel=True, fastmath=True, cache=True)
def numba_mono_final_formula(rescaled, median_rescaled, target_median):
    """
    Applies the final formula *after* we already have the rescaled values.
    
    rescaled[y,x] = (original[y,x] - black_point) / (1 - black_point)
    median_rescaled = median(rescaled)
    
    out_val = ((median_rescaled - 1) * target_median * r) /
              ( median_rescaled*(target_median + r -1) - target_median*r )
    """
    H, W = rescaled.shape
    out = np.empty_like(rescaled)

    for y in prange(H):
        for x in range(W):
            r = rescaled[y, x]
            if r < 0.0:   # below the black point -> black (pole guard, see *_from_img)
                r = 0.0
            numer = (median_rescaled - 1.0) * target_median * r
            denom = median_rescaled * (target_median + r - 1.0) - target_median * r
            if np.abs(denom) < 1e-12:
                denom = 1e-12
            out[y, x] = numer / denom

    return out

@njit(parallel=True, fastmath=True, cache=True)
def numba_mono_from_img(img, bp, denom, median_rescaled, target_median):
    H, W = img.shape
    out = np.empty_like(img)
    for y in prange(H):
        for x in range(W):
            r = (img[y, x] - bp) / denom
            # Below the black point the rational curve has a pole at
            # r* = -m(1-t)/(t-m); pixels past it (e.g. 0.0 borders on a
            # low-noise image) came out white. Clip them to black.
            if r < 0.0:
                r = 0.0
            numer = (median_rescaled - 1.0) * target_median * r
            denom2 = median_rescaled * (target_median + r - 1.0) - target_median * r
            if abs(denom2) < 1e-12:
                denom2 = 1e-12
            out[y, x] = numer / denom2
    return out

@njit(parallel=True, fastmath=True, cache=True)
def numba_color_linked_from_img(img, bp, denom, median_rescaled, target_median):
    H, W, C = img.shape
    out = np.empty_like(img)
    for y in prange(H):
        for x in range(W):
            for c in range(C):
                r = (img[y, x, c] - bp) / denom
                # Below the black point the rational curve has a pole at
                # r* = -m(1-t)/(t-m); pixels past it (e.g. 0.0 borders on a
                # low-noise image) came out white. Clip them to black.
                if r < 0.0:
                    r = 0.0
                numer = (median_rescaled - 1.0) * target_median * r
                denom2 = median_rescaled * (target_median + r - 1.0) - target_median * r
                if abs(denom2) < 1e-12:
                    denom2 = 1e-12
                out[y, x, c] = numer / denom2
    return out

@njit(parallel=True, fastmath=True, cache=True)
def numba_color_unlinked_from_img(img, bp3, denom3, meds_rescaled3, target_median):
    H, W, C = img.shape
    out = np.empty_like(img)
    for y in prange(H):
        for x in range(W):
            for c in range(C):
                r = (img[y, x, c] - bp3[c]) / denom3[c]
                # Below the black point the rational curve has a pole at
                # r* = -m(1-t)/(t-m); pixels past it (e.g. 0.0 borders on a
                # low-noise image) came out white. Clip them to black.
                if r < 0.0:
                    r = 0.0
                med = meds_rescaled3[c]
                numer = (med - 1.0) * target_median * r
                denom2 = med * (target_median + r - 1.0) - target_median * r
                if abs(denom2) < 1e-12:
                    denom2 = 1e-12
                out[y, x, c] = numer / denom2
    return out

@njit(parallel=True, fastmath=True, cache=True)
def numba_mono_final_formula(rescaled, median_rescaled, target_median):
    """
    Applies the final formula *after* we already have the rescaled values.
    
    rescaled[y,x] = (original[y,x] - black_point) / (1 - black_point)
    median_rescaled = median(rescaled)
    
    out_val = ((median_rescaled - 1) * target_median * r) /
              ( median_rescaled*(target_median + r -1) - target_median*r )
    """
    H, W = rescaled.shape
    out = np.empty_like(rescaled)

    for y in prange(H):
        for x in range(W):
            r = rescaled[y, x]
            if r < 0.0:   # below the black point -> black (pole guard, see *_from_img)
                r = 0.0
            numer = (median_rescaled - 1.0) * target_median * r
            denom = median_rescaled * (target_median + r - 1.0) - target_median * r
            if np.abs(denom) < 1e-12:
                denom = 1e-12
            out[y, x] = numer / denom

    return out

@njit(parallel=True, fastmath=True, cache=True)
def numba_color_final_formula_linked(rescaled, median_rescaled, target_median):
    """
    Linked color transform: we use one median_rescaled for all channels.
    rescaled: (H,W,3), already = (image - black_point)/(1 - black_point)
    median_rescaled = median of *all* pixels in rescaled
    """
    H, W, C = rescaled.shape
    out = np.empty_like(rescaled)

    for y in prange(H):
        for x in range(W):
            for c in range(C):
                r = rescaled[y, x, c]
                if r < 0.0:   # below the black point -> black (pole guard, see *_from_img)
                    r = 0.0
                numer = (median_rescaled - 1.0) * target_median * r
                denom = median_rescaled * (target_median + r - 1.0) - target_median * r
                if np.abs(denom) < 1e-12:
                    denom = 1e-12
                out[y, x, c] = numer / denom

    return out

@njit(parallel=True, fastmath=True, cache=True)
def numba_color_final_formula_unlinked(rescaled, medians_rescaled, target_median):
    """
    Unlinked color transform: a separate median_rescaled per channel.
    rescaled: (H,W,3), where each channel is already (val - black_point[c]) / (1 - black_point[c])
    medians_rescaled: shape (3,) with median of each channel in the rescaled array.
    """
    H, W, C = rescaled.shape
    out = np.empty_like(rescaled)

    for y in prange(H):
        for x in range(W):
            for c in range(C):
                r = rescaled[y, x, c]
                if r < 0.0:   # below the black point -> black (pole guard, see *_from_img)
                    r = 0.0
                med = medians_rescaled[c]
                numer = (med - 1.0) * target_median * r
                denom = med * (target_median + r - 1.0) - target_median * r
                if np.abs(denom) < 1e-12:
                    denom = 1e-12
                out[y, x, c] = numer / denom

    return out





def generate_sample_points(image: np.ndarray, num_points: int = 100) -> np.ndarray:
    """
    Generates sample points uniformly across the image.

    - Places points in a uniform grid (no randomization).
    - Avoids border pixels.
    - Skips any points with value 0.000 or above 0.85.

    Returns:
        np.ndarray: Array of shape (N, 2) containing (x, y) coordinates of sample points.
    """
    H, W = image.shape[:2]
    points = []

    # Create a uniform grid (avoiding the border)
    grid_size = int(np.sqrt(num_points))  # Roughly equal spacing
    x_vals = np.linspace(10, W - 10, grid_size, dtype=int)  # Avoids border
    y_vals = np.linspace(10, H - 10, grid_size, dtype=int)

    for y in y_vals:
        for x in x_vals:
            # Skip values that are too dark (0.000) or too bright (> 0.85)
            if np.any(image[int(y), int(x)] == 0.000) or np.any(image[int(y), int(x)] > 0.85):
                continue  # Skip this pixel

            points.append((int(x), int(y)))

            if len(points) >= num_points:
                return np.array(points, dtype=np.int32)  # Return only valid points

    return np.array(points, dtype=np.int32)  # Return all collected points

@njit(parallel=True, fastmath=True, cache=True)
def numba_unstretch(image: np.ndarray, stretch_original_medians: np.ndarray, stretch_original_mins: np.ndarray) -> np.ndarray:
    """
    Numba-optimized function to undo the unlinked stretch.
    Restores each channel separately.
    """
    H, W, C = image.shape
    out = np.empty_like(image, dtype=np.float32)

    for c in prange(C):  # Parallelize per channel
        cmed_stretched = np.median(image[..., c])
        orig_med = stretch_original_medians[c]
        orig_min = stretch_original_mins[c]

        if cmed_stretched != 0 and orig_med != 0:
            for y in prange(H):
                for x in range(W):
                    r = image[y, x, c]
                    numerator = (cmed_stretched - 1) * orig_med * r
                    denominator = cmed_stretched * (orig_med + r - 1) - orig_med * r
                    if denominator == 0:
                        denominator = 1e-6  # Avoid division by zero
                    out[y, x, c] = numerator / denominator

            # Restore the original black point
            out[..., c] += orig_min

    return np.clip(out, 0, 1)  # Clip to valid range


@njit(fastmath=True, cache=True)
def drizzle_deposit_numba_naive(
    img_data,       # shape (H, W), mono
    transform,      # shape (2, 3), e.g. [[a,b,tx],[c,d,ty]]
    drizzle_buffer, # shape (outH, outW)
    coverage_buffer,# shape (outH, outW)
    drizzle_factor: float,
    frame_weight: float
):
    """
    Naive deposit: each input pixel is mapped to exactly one output pixel,
    ignoring drop_shrink. 2D single-channel version (mono).
    """
    h, w = img_data.shape
    out_h, out_w = drizzle_buffer.shape

    # Build a 3×3 matrix M
    # transform is 2×3, so we expand to 3×3 for the standard [x, y, 1] approach
    M = np.zeros((3, 3), dtype=np.float32)
    M[0, 0] = transform[0, 0]  # a
    M[0, 1] = transform[0, 1]  # b
    M[0, 2] = transform[0, 2]  # tx
    M[1, 0] = transform[1, 0]  # c
    M[1, 1] = transform[1, 1]  # d
    M[1, 2] = transform[1, 2]  # ty
    M[2, 2] = 1.0

    # We'll reuse a small input vector for each pixel
    in_coords = np.zeros(3, dtype=np.float32)
    in_coords[2] = 1.0

    for y in range(h):
        for x in range(w):
            val = img_data[y, x]
            if val == 0:
                continue

            # Fill the input vector
            in_coords[0] = x
            in_coords[1] = y

            # Multiply
            out_coords = M @ in_coords
            X = out_coords[0]
            Y = out_coords[1]

            # Multiply by drizzle_factor
            Xo = int(X * drizzle_factor)
            Yo = int(Y * drizzle_factor)

            if 0 <= Xo < out_w and 0 <= Yo < out_h:
                drizzle_buffer[Yo, Xo] += val * frame_weight
                coverage_buffer[Yo, Xo] += frame_weight

    return drizzle_buffer, coverage_buffer


@njit(fastmath=True, cache=True)
def drizzle_deposit_numba_footprint(
    img_data,       # shape (H, W), mono
    transform,      # shape (2, 3)
    drizzle_buffer, # shape (outH, outW)
    coverage_buffer,# shape (outH, outW)
    drizzle_factor: float,
    drop_shrink: float,
    frame_weight: float
):
    """
    Distributes each input pixel over a bounding box of width=drop_shrink
    in the drizzle (out) plane. (Mono 2D version)
    """
    h, w = img_data.shape
    out_h, out_w = drizzle_buffer.shape

    # Build a 3×3 matrix M
    M = np.zeros((3, 3), dtype=np.float32)
    M[0, 0] = transform[0, 0]  # a
    M[0, 1] = transform[0, 1]  # b
    M[0, 2] = transform[0, 2]  # tx
    M[1, 0] = transform[1, 0]  # c
    M[1, 1] = transform[1, 1]  # d
    M[1, 2] = transform[1, 2]  # ty
    M[2, 2] = 1.0

    in_coords = np.zeros(3, dtype=np.float32)
    in_coords[2] = 1.0

    footprint_radius = drop_shrink * 0.5

    for y in range(h):
        for x in range(w):
            val = img_data[y, x]
            if val == 0:
                continue

            # Transform to output coords
            in_coords[0] = x
            in_coords[1] = y
            out_coords = M @ in_coords
            X = out_coords[0]
            Y = out_coords[1]

            # Upsample
            Xo = X * drizzle_factor
            Yo = Y * drizzle_factor

            # bounding box
            min_x = int(np.floor(Xo - footprint_radius))
            max_x = int(np.floor(Xo + footprint_radius))
            min_y = int(np.floor(Yo - footprint_radius))
            max_y = int(np.floor(Yo + footprint_radius))

            # clip
            if max_x < 0 or min_x >= out_w or max_y < 0 or min_y >= out_h:
                continue
            if min_x < 0:
                min_x = 0
            if max_x >= out_w:
                max_x = out_w - 1
            if min_y < 0:
                min_y = 0
            if max_y >= out_h:
                max_y = out_h - 1

            width_foot = (max_x - min_x + 1)
            height_foot = (max_y - min_y + 1)
            area_pixels = width_foot * height_foot
            if area_pixels <= 0:
                continue

            deposit_val = (val * frame_weight) / area_pixels
            coverage_fraction = frame_weight / area_pixels

            for oy in range(min_y, max_y+1):
                for ox in range(min_x, max_x+1):
                    drizzle_buffer[oy, ox] += deposit_val
                    coverage_buffer[oy, ox] += coverage_fraction

    return drizzle_buffer, coverage_buffer

@njit(fastmath=True)
def _drizzle_kernel_weights(kernel_code: int, Xo: float, Yo: float,
                            min_x: int, max_x: int, min_y: int, max_y: int,
                            sigma_out: float,
                            weights_out):  # preallocated 2D view (max_y-min_y+1, max_x-min_x+1)
    """
    Fill `weights_out` with unnormalized kernel weights centered at (Xo,Yo).
    Returns (sum_w, count_used).

    kernel_code 0 = square  -> TRUE drizzle drop: fractional overlap area between
                              the drop square [Xo±rad, Yo±rad] (rad = sigma_out,
                              the pixfrac-shrunken input pixel mapped to output
                              space) and each output cell [ox,ox+1]x[oy,oy+1].
                              Sub-pixel-position aware; normalized weights conserve
                              flux (sum over full drop = (2*rad)^2).
    kernel_code 1 = circle  -> hard disk (uniform inside radius).
    kernel_code 2 = gaussian.
    """
    H = max_y - min_y + 1
    W = max_x - min_x + 1
    r2_limit = sigma_out * sigma_out  # for circle, sigma_out := radius

    # square-drop edges in output-pixel coords (rad == sigma_out for the box)
    rad = sigma_out
    drop_lx = Xo - rad
    drop_hx = Xo + rad
    drop_ly = Yo - rad
    drop_hy = Yo + rad

    sum_w = 0.0
    cnt = 0
    for j in range(H):
        oy = min_y + j
        cy = (oy + 0.5) - Yo  # pixel-center distance (circle/gaussian)
        # vertical overlap of this cell row with the drop (square kernel)
        ovy = min(oy + 1.0, drop_hy) - max(float(oy), drop_ly)
        for i in range(W):
            ox = min_x + i
            cx = (ox + 0.5) - Xo
            w = 0.0

            if kernel_code == 0:
                # true fractional-area overlap
                ovx = min(ox + 1.0, drop_hx) - max(float(ox), drop_lx)
                if ovx > 0.0 and ovy > 0.0:
                    w = ovx * ovy
            elif kernel_code == 1:
                # circle = uniform weight if inside radius
                if (cx*cx + cy*cy) <= r2_limit:
                    w = 1.0
            else:  # gaussian
                z = (cx*cx + cy*cy) / (2.0 * sigma_out * sigma_out)
                if z <= 9.0:  # ~3σ
                    w = math.exp(-z)

            weights_out[j, i] = w
            sum_w += w
            if w > 0.0:
                cnt += 1

    return sum_w, cnt


@njit(fastmath=True)
def drizzle_deposit_numba_kernel_mono(
    img_data, transform, drizzle_buffer, coverage_buffer,
    drizzle_factor: float, drop_shrink: float, frame_weight: float,
    kernel_code: int, gaussian_sigma_or_radius: float
):
    H, W = img_data.shape
    outH, outW = drizzle_buffer.shape

    # build 3x3
    M = np.zeros((3, 3), dtype=np.float32)
    M[0,0], M[0,1], M[0,2] = transform[0,0], transform[0,1], transform[0,2]
    M[1,0], M[1,1], M[1,2] = transform[1,0], transform[1,1], transform[1,2]
    M[2,2] = 1.0

    v = np.zeros(3, dtype=np.float32); v[2] = 1.0

    # interpret width parameter:
    # - square/circle: radius = drop_shrink * 0.5   (pixfrac-like)
    # - gaussian: sigma_out = max(gaussian_sigma_or_radius, drop_shrink * 0.5)
    # Footprint width must live in OUTPUT (drizzle) pixels, not input pixels
    radius = 0.5 * drop_shrink * drizzle_factor

    if kernel_code == 2:
        # Gaussian sigma should also be interpreted in output-pixel space.
        # If user gave a custom sigma, scale it too.
        sigma_out = max(gaussian_sigma_or_radius * drizzle_factor, 1e-6)
    else:
        sigma_out = max(radius, 1e-6)

    # temp weights tile (safely sized later per pixel)
    for y in range(H):
        for x in range(W):
            val = img_data[y, x]
            if val == 0.0:
                continue

            v[0] = x; v[1] = y
            out_coords = M @ v
            Xo = out_coords[0] * drizzle_factor
            Yo = out_coords[1] * drizzle_factor

            # choose bounds
            if kernel_code == 2:
                r = int(math.ceil(3.0 * sigma_out))
            else:
                r = int(math.ceil(radius))

            if r <= 0:
                # degenerate → nearest pixel
                ox = int(Xo); oy = int(Yo)
                if 0 <= ox < outW and 0 <= oy < outH:
                    drizzle_buffer[oy, ox] += val * frame_weight
                    coverage_buffer[oy, ox] += frame_weight
                continue

            min_x = int(math.floor(Xo - r))
            max_x = int(math.floor(Xo + r))
            min_y = int(math.floor(Yo - r))
            max_y = int(math.floor(Yo + r))
            if max_x < 0 or min_x >= outW or max_y < 0 or min_y >= outH:
                continue
            if min_x < 0: min_x = 0
            if min_y < 0: min_y = 0
            if max_x >= outW: max_x = outW - 1
            if max_y >= outH: max_y = outH - 1

            Ht = max_y - min_y + 1
            Wt = max_x - min_x + 1
            if Ht <= 0 or Wt <= 0:
                continue

            # allocate small tile (Numba-friendly: fixed-size via stack array)
            weights = np.zeros((Ht, Wt), dtype=np.float32)
            sum_w, cnt = _drizzle_kernel_weights(kernel_code, Xo, Yo,
                                                 min_x, max_x, min_y, max_y,
                                                 sigma_out, weights)
            if cnt == 0 or sum_w <= 1e-12:
                # fallback to nearest
                ox = int(Xo); oy = int(Yo)
                if 0 <= ox < outW and 0 <= oy < outH:
                    drizzle_buffer[oy, ox] += val * frame_weight
                    coverage_buffer[oy, ox] += frame_weight
                continue

            scale = (val * frame_weight) / sum_w
            cov_scale = frame_weight / sum_w
            for j in range(Ht):
                oy = min_y + j
                for i in range(Wt):
                    w = weights[j, i]
                    if w > 0.0:
                        ox = min_x + i
                        drizzle_buffer[oy, ox] += w * scale
                        coverage_buffer[oy, ox] += w * cov_scale

    return drizzle_buffer, coverage_buffer


@njit(fastmath=True)
def drizzle_deposit_color_kernel(
    img_data, transform, drizzle_buffer, coverage_buffer,
    drizzle_factor: float, drop_shrink: float, frame_weight: float,
    kernel_code: int, gaussian_sigma_or_radius: float
):
    H, W, C = img_data.shape
    outH, outW, _ = drizzle_buffer.shape

    M = np.zeros((3, 3), dtype=np.float32)
    M[0,0], M[0,1], M[0,2] = transform[0,0], transform[0,1], transform[0,2]
    M[1,0], M[1,1], M[1,2] = transform[1,0], transform[1,1], transform[1,2]
    M[2,2] = 1.0

    v = np.zeros(3, dtype=np.float32); v[2] = 1.0

    # Footprint width must live in OUTPUT (drizzle) pixels, not input pixels
    radius = 0.5 * drop_shrink * drizzle_factor

    if kernel_code == 2:
        # Gaussian sigma should also be interpreted in output-pixel space.
        # If user gave a custom sigma, scale it too.
        sigma_out = max(gaussian_sigma_or_radius * drizzle_factor, 1e-6)
    else:
        sigma_out = max(radius, 1e-6)

    for y in range(H):
        for x in range(W):
            # (minor optimization) skip all-zero triplets
            nz = False
            for cc in range(C):
                if img_data[y, x, cc] != 0.0:
                    nz = True; break
            if not nz:
                continue

            v[0] = x; v[1] = y
            out_coords = M @ v
            Xo = out_coords[0] * drizzle_factor
            Yo = out_coords[1] * drizzle_factor

            if kernel_code == 2:
                r = int(math.ceil(3.0 * sigma_out))
            else:
                r = int(math.ceil(radius))

            if r <= 0:
                ox = int(Xo); oy = int(Yo)
                if 0 <= ox < outW and 0 <= oy < outH:
                    for c in range(C):
                        val = img_data[y, x, c]
                        if val != 0.0:
                            drizzle_buffer[oy, ox, c] += val * frame_weight
                            coverage_buffer[oy, ox, c] += frame_weight
                continue

            min_x = int(math.floor(Xo - r))
            max_x = int(math.floor(Xo + r))
            min_y = int(math.floor(Yo - r))
            max_y = int(math.floor(Yo + r))
            if max_x < 0 or min_x >= outW or max_y < 0 or min_y >= outH:
                continue
            if min_x < 0: min_x = 0
            if min_y < 0: min_y = 0
            if max_x >= outW: max_x = outW - 1
            if max_y >= outH: max_y = outH - 1

            Ht = max_y - min_y + 1
            Wt = max_x - min_x + 1
            if Ht <= 0 or Wt <= 0:
                continue

            weights = np.zeros((Ht, Wt), dtype=np.float32)
            sum_w, cnt = _drizzle_kernel_weights(kernel_code, Xo, Yo,
                                                 min_x, max_x, min_y, max_y,
                                                 sigma_out, weights)
            if cnt == 0 or sum_w <= 1e-12:
                ox = int(Xo); oy = int(Yo)
                if 0 <= ox < outW and 0 <= oy < outH:
                    for c in range(C):
                        val = img_data[y, x, c]
                        if val != 0.0:
                            drizzle_buffer[oy, ox, c] += val * frame_weight
                            coverage_buffer[oy, ox, c] += frame_weight
                continue

            inv_sum = 1.0 / sum_w
            for c in range(C):
                val = img_data[y, x, c]
                if val == 0.0:
                    continue
                scale = (val * frame_weight) * inv_sum
                cov_scale = frame_weight * inv_sum
                for j in range(Ht):
                    oy = min_y + j
                    for i in range(Wt):
                        w = weights[j, i]
                        if w > 0.0:
                            ox = min_x + i
                            drizzle_buffer[oy, ox, c] += w * scale
                            coverage_buffer[oy, ox, c] += w * cov_scale

    return drizzle_buffer, coverage_buffer


@njit(fastmath=True)
def _project_3x3(M, x, y):
    """Apply a full 3x3 projective transform to (x, y) and return the
    perspective-divided (X, Y). For an affine matrix (bottom row 0,0,1) the
    divide is by 1.0, so this is exactly the old affine behavior — one kernel
    correctly handles affine, homography, and any projective model."""
    wx = M[0, 0] * x + M[0, 1] * y + M[0, 2]
    wy = M[1, 0] * x + M[1, 1] * y + M[1, 2]
    ww = M[2, 0] * x + M[2, 1] * y + M[2, 2]
    if ww == 0.0:
        ww = 1e-12
    inv = 1.0 / ww
    return wx * inv, wy * inv


# No leftover: the array the kernels are handed when a frame has no
# polynomial. Never read (res_inv_cell is 0.0), it only keeps one signature.
_NO_RES = np.zeros((2, 2, 2), dtype=np.float32)


@njit(fastmath=True)
def _res_shift(res, inv_cell, x, y):
    """Leftover (dx, dy), in reference pixels, of a polynomial registration
    at raw pixel (x, y).

    A poly3 / poly4 frame lands at base 3x3 + leftover (drizzle_poly.py).
    `res` is that leftover on a coarse grid, node (j, i) on raw pixel
    (i / inv_cell, j / inv_cell); this is the bilinear read. In float64: the
    leftover is a fraction of a pixel and must not be rounded to the float32
    grain of a coordinate near 9000.
    """
    gh = res.shape[0]
    gw = res.shape[1]
    fx = x * inv_cell
    fy = y * inv_cell
    i0 = int(fx)
    j0 = int(fy)
    if i0 > gw - 2:
        i0 = gw - 2
    if j0 > gh - 2:
        j0 = gh - 2
    if i0 < 0:
        i0 = 0
    if j0 < 0:
        j0 = 0
    tx = fx - i0
    ty = fy - j0
    ux = 1.0 - tx
    uy = 1.0 - ty
    dx = ((res[j0, i0, 0] * ux + res[j0, i0 + 1, 0] * tx) * uy
          + (res[j0 + 1, i0, 0] * ux + res[j0 + 1, i0 + 1, 0] * tx) * ty)
    dy = ((res[j0, i0, 1] * ux + res[j0, i0 + 1, 1] * tx) * uy
          + (res[j0 + 1, i0, 1] * ux + res[j0 + 1, i0 + 1, 1] * tx) * ty)
    return dx, dy


@njit
def _res_guard(res, scale):
    """How far, in output pixels, the leftover can move a pixel off the place
    its 3x3 puts it: the largest value on the grid, plus two for safety."""
    m = 0.0
    for j in range(res.shape[0]):
        for i in range(res.shape[1]):
            for k in range(2):
                v = abs(res[j, i, k])
                if v > m:
                    m = v
    return m * scale + 2.0


@njit
def _invert_3x3_f64(M, H, W):
    """Invert a 3x3 float32 projective matrix in float64 and verify no horizon
    crosses the input image corners."""
    m00 = np.float64(M[0, 0]); m01 = np.float64(M[0, 1]); m02 = np.float64(M[0, 2])
    m10 = np.float64(M[1, 0]); m11 = np.float64(M[1, 1]); m12 = np.float64(M[1, 2])
    m20 = np.float64(M[2, 0]); m21 = np.float64(M[2, 1]); m22 = np.float64(M[2, 2])

    inv = np.empty((3, 3), dtype=np.float64)
    c00 = m11 * m22 - m12 * m21
    c01 = m12 * m20 - m10 * m22
    c02 = m10 * m21 - m11 * m20
    det = m00 * c00 + m01 * c01 + m02 * c02
    norm2 = (m00 * m00 + m01 * m01 + m02 * m02
             + m10 * m10 + m11 * m11 + m12 * m12
             + m20 * m20 + m21 * m21 + m22 * m22)
    scale3 = norm2 * math.sqrt(norm2) if (math.isfinite(norm2) and norm2 > 0.0) else 0.0
    if not math.isfinite(det) or scale3 <= 0.0 or abs(det) <= 1e-12 * scale3:
        return False, inv

    # Ensure the forward projective denominator does not change sign on [0,W]x[0,H].
    w0 = m22
    w1 = m20 * W + m22
    w2 = m21 * H + m22
    w3 = m20 * W + m21 * H + m22
    if (not math.isfinite(w0) or not math.isfinite(w1)
            or not math.isfinite(w2) or not math.isfinite(w3)):
        return False, inv
    if abs(w0) <= 1e-6 or abs(w1) <= 1e-6 or abs(w2) <= 1e-6 or abs(w3) <= 1e-6:
        return False, inv
    pos = w0 > 0.0
    if (w1 > 0.0) != pos or (w2 > 0.0) != pos or (w3 > 0.0) != pos:
        return False, inv

    inv_det = 1.0 / det
    inv[0, 0] = c00 * inv_det
    inv[0, 1] = (m02 * m21 - m01 * m22) * inv_det
    inv[0, 2] = (m01 * m12 - m02 * m11) * inv_det
    inv[1, 0] = c01 * inv_det
    inv[1, 1] = (m00 * m22 - m02 * m20) * inv_det
    inv[1, 2] = (m02 * m10 - m00 * m12) * inv_det
    inv[2, 0] = c02 * inv_det
    inv[2, 1] = (m01 * m20 - m00 * m21) * inv_det
    inv[2, 2] = (m00 * m11 - m01 * m10) * inv_det
    return True, inv


@njit
def _band_input_row_range(M_inv, inv_ok, outW, yb0, yb1, guard, drizzle_factor, H):
    """Conservative input row slice [y_start, y_end) covering output band
    [yb0, yb1) padded by `guard` output pixels. Falls back to [0, H) if the
    homography is singular or a horizon crosses the band corners."""
    if not inv_ok or drizzle_factor <= 0.0:
        return 0, H

    inv_df = 1.0 / drizzle_factor
    px0 = -guard * inv_df
    px1 = (outW + guard) * inv_df
    py0 = (yb0 - guard) * inv_df
    py1 = (yb1 + guard) * inv_df

    y_lo = 1e300
    y_hi = -1e300
    sign = 0
    for k in range(4):
        px = px0 if (k & 1) == 0 else px1
        py = py0 if (k & 2) == 0 else py1
        ww = M_inv[2, 0] * px + M_inv[2, 1] * py + M_inv[2, 2]
        if not math.isfinite(ww) or abs(ww) <= 1e-6:
            return 0, H
        s = 1 if ww > 0.0 else -1
        if k == 0:
            sign = s
        elif s != sign:
            return 0, H
        yi = (M_inv[1, 0] * px + M_inv[1, 1] * py + M_inv[1, 2]) / ww
        if not math.isfinite(yi):
            return 0, H
        if yi < y_lo:
            y_lo = yi
        if yi > y_hi:
            y_hi = yi

    # Clamp in float64 before int conversion to avoid int64 overflow on huge values.
    hf = np.float64(H)
    if y_hi < -2.0 or y_lo > hf + 2.0:
        return 0, 0
    y_lo_c = y_lo if y_lo > 0.0 else 0.0
    y_hi_c = y_hi if y_hi < hf else hf
    ys = int(math.floor(y_lo_c)) - 2
    ye = int(math.ceil(y_hi_c)) + 3
    if ys < 0:
        ys = 0
    if ye > H:
        ye = H
    return ys, ye


@njit(fastmath=True)
def _affine_row_x_range(m10, m11, m12, y, lo_b, hi_b, inv_m10, W):
    """Conservative input x slice [x_start, x_end) on row `y` for an affine
    transform whose output y lies in [lo_b, hi_b] (in pre-scale pixels)."""
    off = m11 * y + m12
    lo_t = lo_b - off
    hi_t = hi_b - off
    if inv_m10 == 0.0:
        if lo_t > 0.0 or hi_t < 0.0:
            return 0, 0
        return 0, W
    t0 = lo_t * inv_m10
    t1 = hi_t * inv_m10
    if t0 > t1:
        tmp = t0
        t0 = t1
        t1 = tmp
    if not math.isfinite(t0) or not math.isfinite(t1):
        return 0, W
    wf = np.float64(W)
    if t1 < -2.0 or t0 > wf + 2.0:
        return 0, 0
    t0_c = t0 if t0 > 0.0 else 0.0
    t1_c = t1 if t1 < wf else wf
    xs = int(math.floor(t0_c)) - 1
    xe = int(math.ceil(t1_c)) + 2
    if xs < 0:
        xs = 0
    if xe > W:
        xe = W
    return xs, xe


@njit(parallel=True, fastmath=True, cache=True)
def _drizzle_deposit_kernel_mono_proj_nb(
    img_data, transform, drizzle_buffer, coverage_buffer,
    drizzle_factor, drop_shrink, frame_weight,
    kernel_code, gaussian_sigma_or_radius, n_bands,
    res, res_inv_cell
):
    """Mono projective drizzle deposit, parallelized by output-row bands.
    Each band is written by exactly one thread → race-free, no extra memory.
    Bit-identical to the serial version.

    res / res_inv_cell: the leftover of a polynomial registration (see
    _res_shift). With res_inv_cell == 0.0 nothing is read and every pixel is
    placed by the 3x3 alone, as before."""
    H, W = img_data.shape
    outH, outW = drizzle_buffer.shape
    has_res = res_inv_cell > 0.0
    res_guard = _res_guard(res, drizzle_factor) if has_res else 0.0

    M = np.empty((3, 3), dtype=np.float32)
    for a in range(3):
        for b in range(3):
            M[a, b] = transform[a, b]
    is_affine = (M[2, 0] == 0.0 and M[2, 1] == 0.0 and M[2, 2] == 1.0)
    m10 = float(M[1, 0]); m11 = float(M[1, 1]); m12 = float(M[1, 2])
    inv_m10 = (1.0 / m10) if abs(m10) > 1e-12 else 0.0
    inv_ok, M_inv = _invert_3x3_f64(M, H, W)

    radius = 0.5 * drop_shrink * drizzle_factor
    # never let the quad collapse: at drop shrink 0 this degenerates to a
    # point deposit, which is what kernel_code 0 does there too
    qhalf = 0.5 * drop_shrink
    if qhalf < 1e-4:
        qhalf = 1e-4
    if kernel_code == 2:
        sigma_out = max(gaussian_sigma_or_radius * drizzle_factor, 1e-6)
        rmax = int(math.ceil(3.0 * sigma_out))
    elif kernel_code == 3:
        # the exact drop turns with the frame, so its bounding box grows by
        # (|m00| + |m01|) per axis -- sqrt(2) for a pure rotation at 45 deg
        sigma_out = max(radius, 1e-6)
        _ex = abs(M[0, 0]) + abs(M[0, 1])
        _ey = abs(M[1, 0]) + abs(M[1, 1])
        rmax = int(math.ceil(radius * (_ex if _ex > _ey else _ey))) + 1
    else:
        sigma_out = max(radius, 1e-6)
        rmax = int(math.ceil(radius))
    if rmax < 0:
        rmax = 0
    tile_side = 2 * rmax + 2
    # How far, in output rows, a footprint can reach from its centre. A
    # footprint is at most tile_side rows tall (the scratch tile holds
    # it) and contains its centre, so it cannot reach further than this.
    band_guard = 2.0 * rmax + 2.0
    band_row_guard = (rmax + res_guard + 2.0) if has_res else (band_guard + 2.0)

    if n_bands < 1:
        n_bands = 1
    rows_per_band = (outH + n_bands - 1) // n_bands

    for t in prange(n_bands):
        yb0 = t * rows_per_band
        yb1 = yb0 + rows_per_band
        if yb1 > outH:
            yb1 = outH
        if yb0 >= yb1:
            continue

        y_start, y_end = _band_input_row_range(
            M_inv, inv_ok, outW, yb0, yb1, band_row_guard, drizzle_factor, H
        )
        if y_start >= y_end:
            continue

        use_aff_x = is_affine and drizzle_factor > 0.0
        lo_b = (yb0 - band_row_guard) / drizzle_factor if use_aff_x else 0.0
        hi_b = (yb1 + band_row_guard) / drizzle_factor if use_aff_x else 0.0

        # one scratch tile per band (not per pixel)
        scratch = np.empty((tile_side, tile_side), dtype=np.float32)
        g_ex = np.empty(tile_side, dtype=np.float64)
        g_cx2 = np.empty(tile_side, dtype=np.float64)
        qxs = np.empty(4, dtype=np.float64)
        qys = np.empty(4, dtype=np.float64)

        for y in range(y_start, y_end):
            if use_aff_x:
                x_start, x_end = _affine_row_x_range(
                    m10, m11, m12, float(y), lo_b, hi_b, inv_m10, W
                )
                if x_start >= x_end:
                    continue
            else:
                x_start = 0
                x_end = W

            for x in range(x_start, x_end):
                val = img_data[y, x]
                if val == 0.0:
                    continue

                Px, Py = _project_3x3(M, np.float32(x), np.float32(y))
                Xo = Px * drizzle_factor
                Yo = Py * drizzle_factor
                if has_res:
                    # Only pay the residual lookup for pixels that can reach this band.
                    if Yo + rmax + res_guard < yb0 or Yo - rmax - res_guard >= yb1:
                        continue
                    sx, sy = _res_shift(res, res_inv_cell, x, y)
                    Xo += sx * drizzle_factor
                    Yo += sy * drizzle_factor
                elif Yo + band_guard < yb0 or Yo - band_guard >= yb1:
                    continue

                if rmax <= 0:
                    ox = int(Xo); oy = int(Yo)
                    if yb0 <= oy < yb1 and 0 <= ox < outW:
                        drizzle_buffer[oy, ox] += val * frame_weight
                        coverage_buffer[oy, ox] += frame_weight
                    continue

                if kernel_code == 3:
                    if has_res:
                        if _drop_quad_proj_res(M, x, y, qhalf, drizzle_factor,
                                               qxs, qys, res, res_inv_cell) <= 0.0:
                            continue
                    elif _drop_quad_proj(M, x, y, qhalf, drizzle_factor,
                                         qxs, qys) <= 0.0:
                        continue
                    min_x = int(math.floor(qxs.min())); max_x = int(math.floor(qxs.max()))
                    min_y = int(math.floor(qys.min())); max_y = int(math.floor(qys.max()))
                else:
                    min_x = int(math.floor(Xo - rmax)); max_x = int(math.floor(Xo + rmax))
                    min_y = int(math.floor(Yo - rmax)); max_y = int(math.floor(Yo + rmax))
                if max_x < 0 or min_x >= outW or max_y < 0 or min_y >= outH:
                    continue
                if min_x < 0: min_x = 0
                if min_y < 0: min_y = 0
                if max_x >= outW: max_x = outW - 1
                if max_y >= outH: max_y = outH - 1

                # skip footprints that don't touch this band at all
                if max_y < yb0 or min_y >= yb1:
                    continue

                Ht = max_y - min_y + 1; Wt = max_x - min_x + 1
                if Ht <= 0 or Wt <= 0:
                    continue

                if Ht <= tile_side and Wt <= tile_side:
                    tile = scratch[:Ht, :Wt]
                else:
                    # Projective magnification can exceed the affine scratch estimate.
                    tile = np.empty((Ht, Wt), dtype=np.float32)
                if kernel_code == 3:
                    sum_w, cnt = _drizzle_quad_weights_preallocated(
                        qxs, qys, min_x, max_x, min_y, max_y, tile
                    )
                elif kernel_code == 2:
                    sum_w, cnt = _drizzle_gauss_weights_preallocated(
                        Xo, Yo, min_x, max_x, min_y, max_y, sigma_out, tile, g_ex, g_cx2
                    )
                else:
                    sum_w, cnt = _drizzle_kernel_weights_preallocated(
                        kernel_code, Xo, Yo, min_x, max_x, min_y, max_y, sigma_out, tile
                    )
                if cnt == 0 or sum_w <= 1e-12:
                    ox = int(Xo); oy = int(Yo)
                    if yb0 <= oy < yb1 and 0 <= ox < outW:
                        drizzle_buffer[oy, ox] += val * frame_weight
                        coverage_buffer[oy, ox] += frame_weight
                    continue

                scale = (val * frame_weight) / sum_w
                cov_scale = frame_weight / sum_w

                # deposit only the footprint rows that fall in this band
                j_start = 0
                if min_y < yb0:
                    j_start = yb0 - min_y
                j_end = Ht
                if (max_y + 1) > yb1:
                    j_end = yb1 - min_y

                for j in range(j_start, j_end):
                    oy = min_y + j
                    for i in range(Wt):
                        w = tile[j, i]
                        if w > 0.0:
                            ox = min_x + i
                            drizzle_buffer[oy, ox] += w * scale
                            coverage_buffer[oy, ox] += w * cov_scale

    return drizzle_buffer, coverage_buffer


# The band count is read here, outside the jitted body: get_num_threads()
# inside an njit function makes numba refuse cache=True ("uses dynamic
# globals"), so both deposit kernels were recompiled on every launch.
def drizzle_deposit_kernel_mono_proj(
    img_data, transform, drizzle_buffer, coverage_buffer,
    drizzle_factor, drop_shrink, frame_weight,
    kernel_code, gaussian_sigma_or_radius,
    res=None, res_cell=0.0
):
    """res / res_cell: a polynomial frame's leftover grid and its node
    spacing in raw pixels (drizzle_poly.ForwardMap.grid / .cell)."""
    if res is None or not (res_cell > 0.0):
        res, inv_cell = _NO_RES, 0.0
    else:
        res = np.ascontiguousarray(res, dtype=np.float32)
        inv_cell = 1.0 / float(res_cell)
    return _drizzle_deposit_kernel_mono_proj_nb(
        img_data, transform, drizzle_buffer, coverage_buffer,
        drizzle_factor, drop_shrink, frame_weight,
        kernel_code, gaussian_sigma_or_radius, get_num_threads(),
        res, inv_cell)


@njit(parallel=True, fastmath=True, cache=True)
def _drizzle_deposit_color_kernel_proj_nb(
    img_data, transform, drizzle_buffer, coverage_buffer,
    drizzle_factor, drop_shrink, frame_weight,
    kernel_code, gaussian_sigma_or_radius, n_bands,
    res, res_inv_cell
):
    """Color projective drizzle deposit, parallelized by output-row bands.
    Per-channel coverage preserved for sparse CFA-drizzle planes.

    res / res_inv_cell: as in the mono kernel."""
    H, W, C = img_data.shape
    outH, outW, _ = drizzle_buffer.shape
    has_res = res_inv_cell > 0.0
    res_guard = _res_guard(res, drizzle_factor) if has_res else 0.0

    M = np.empty((3, 3), dtype=np.float32)
    for a in range(3):
        for b in range(3):
            M[a, b] = transform[a, b]
    is_affine = (M[2, 0] == 0.0 and M[2, 1] == 0.0 and M[2, 2] == 1.0)
    m10 = float(M[1, 0]); m11 = float(M[1, 1]); m12 = float(M[1, 2])
    inv_m10 = (1.0 / m10) if abs(m10) > 1e-12 else 0.0
    inv_ok, M_inv = _invert_3x3_f64(M, H, W)

    radius = 0.5 * drop_shrink * drizzle_factor
    # never let the quad collapse: at drop shrink 0 this degenerates to a
    # point deposit, which is what kernel_code 0 does there too
    qhalf = 0.5 * drop_shrink
    if qhalf < 1e-4:
        qhalf = 1e-4
    if kernel_code == 2:
        sigma_out = max(gaussian_sigma_or_radius * drizzle_factor, 1e-6)
        rmax = int(math.ceil(3.0 * sigma_out))
    elif kernel_code == 3:
        # the exact drop turns with the frame, so its bounding box grows by
        # (|m00| + |m01|) per axis -- sqrt(2) for a pure rotation at 45 deg
        sigma_out = max(radius, 1e-6)
        _ex = abs(M[0, 0]) + abs(M[0, 1])
        _ey = abs(M[1, 0]) + abs(M[1, 1])
        rmax = int(math.ceil(radius * (_ex if _ex > _ey else _ey))) + 1
    else:
        sigma_out = max(radius, 1e-6)
        rmax = int(math.ceil(radius))
    if rmax < 0:
        rmax = 0
    tile_side = 2 * rmax + 2
    # How far, in output rows, a footprint can reach from its centre. A
    # footprint is at most tile_side rows tall (the scratch tile holds
    # it) and contains its centre, so it cannot reach further than this.
    band_guard = 2.0 * rmax + 2.0
    band_row_guard = (rmax + res_guard + 2.0) if has_res else (band_guard + 2.0)

    if n_bands < 1:
        n_bands = 1
    rows_per_band = (outH + n_bands - 1) // n_bands

    for t in prange(n_bands):
        yb0 = t * rows_per_band
        yb1 = yb0 + rows_per_band
        if yb1 > outH:
            yb1 = outH
        if yb0 >= yb1:
            continue

        y_start, y_end = _band_input_row_range(
            M_inv, inv_ok, outW, yb0, yb1, band_row_guard, drizzle_factor, H
        )
        if y_start >= y_end:
            continue

        use_aff_x = is_affine and drizzle_factor > 0.0
        lo_b = (yb0 - band_row_guard) / drizzle_factor if use_aff_x else 0.0
        hi_b = (yb1 + band_row_guard) / drizzle_factor if use_aff_x else 0.0

        scratch = np.empty((tile_side, tile_side), dtype=np.float32)
        g_ex = np.empty(tile_side, dtype=np.float64)
        g_cx2 = np.empty(tile_side, dtype=np.float64)
        qxs = np.empty(4, dtype=np.float64)
        qys = np.empty(4, dtype=np.float64)

        for y in range(y_start, y_end):
            if use_aff_x:
                x_start, x_end = _affine_row_x_range(
                    m10, m11, m12, float(y), lo_b, hi_b, inv_m10, W
                )
                if x_start >= x_end:
                    continue
            else:
                x_start = 0
                x_end = W

            for x in range(x_start, x_end):
                nz = False
                for cc in range(C):
                    if img_data[y, x, cc] != 0.0:
                        nz = True; break
                if not nz:
                    continue

                Px, Py = _project_3x3(M, np.float32(x), np.float32(y))
                Xo = Px * drizzle_factor
                Yo = Py * drizzle_factor
                if has_res:
                    # Only pay the residual lookup for pixels that can reach this band.
                    if Yo + rmax + res_guard < yb0 or Yo - rmax - res_guard >= yb1:
                        continue
                    sx, sy = _res_shift(res, res_inv_cell, x, y)
                    Xo += sx * drizzle_factor
                    Yo += sy * drizzle_factor
                elif Yo + band_guard < yb0 or Yo - band_guard >= yb1:
                    continue

                if rmax <= 0:
                    ox = int(Xo); oy = int(Yo)
                    if yb0 <= oy < yb1 and 0 <= ox < outW:
                        for c in range(C):
                            val = img_data[y, x, c]
                            if val != 0.0:
                                drizzle_buffer[oy, ox, c] += val * frame_weight
                                coverage_buffer[oy, ox, c] += frame_weight
                    continue

                if kernel_code == 3:
                    if has_res:
                        if _drop_quad_proj_res(M, x, y, qhalf, drizzle_factor,
                                               qxs, qys, res, res_inv_cell) <= 0.0:
                            continue
                    elif _drop_quad_proj(M, x, y, qhalf, drizzle_factor,
                                         qxs, qys) <= 0.0:
                        continue
                    min_x = int(math.floor(qxs.min())); max_x = int(math.floor(qxs.max()))
                    min_y = int(math.floor(qys.min())); max_y = int(math.floor(qys.max()))
                else:
                    min_x = int(math.floor(Xo - rmax)); max_x = int(math.floor(Xo + rmax))
                    min_y = int(math.floor(Yo - rmax)); max_y = int(math.floor(Yo + rmax))
                if max_x < 0 or min_x >= outW or max_y < 0 or min_y >= outH:
                    continue
                if min_x < 0: min_x = 0
                if min_y < 0: min_y = 0
                if max_x >= outW: max_x = outW - 1
                if max_y >= outH: max_y = outH - 1

                if max_y < yb0 or min_y >= yb1:
                    continue

                Ht = max_y - min_y + 1; Wt = max_x - min_x + 1
                if Ht <= 0 or Wt <= 0:
                    continue

                if Ht <= tile_side and Wt <= tile_side:
                    tile = scratch[:Ht, :Wt]
                else:
                    # Projective magnification can exceed the affine scratch estimate.
                    tile = np.empty((Ht, Wt), dtype=np.float32)
                if kernel_code == 3:
                    sum_w, cnt = _drizzle_quad_weights_preallocated(
                        qxs, qys, min_x, max_x, min_y, max_y, tile
                    )
                elif kernel_code == 2:
                    sum_w, cnt = _drizzle_gauss_weights_preallocated(
                        Xo, Yo, min_x, max_x, min_y, max_y, sigma_out, tile, g_ex, g_cx2
                    )
                else:
                    sum_w, cnt = _drizzle_kernel_weights_preallocated(
                        kernel_code, Xo, Yo, min_x, max_x, min_y, max_y, sigma_out, tile
                    )
                if cnt == 0 or sum_w <= 1e-12:
                    ox = int(Xo); oy = int(Yo)
                    if yb0 <= oy < yb1 and 0 <= ox < outW:
                        for c in range(C):
                            val = img_data[y, x, c]
                            if val != 0.0:
                                drizzle_buffer[oy, ox, c] += val * frame_weight
                                coverage_buffer[oy, ox, c] += frame_weight
                    continue

                inv_sum = 1.0 / sum_w

                j_start = 0
                if min_y < yb0:
                    j_start = yb0 - min_y
                j_end = Ht
                if (max_y + 1) > yb1:
                    j_end = yb1 - min_y

                for c in range(C):
                    val = img_data[y, x, c]
                    if val == 0.0:
                        continue
                    scale = (val * frame_weight) * inv_sum
                    cov_scale = frame_weight * inv_sum
                    for j in range(j_start, j_end):
                        oy = min_y + j
                        for i in range(Wt):
                            w = tile[j, i]
                            if w > 0.0:
                                ox = min_x + i
                                drizzle_buffer[oy, ox, c] += w * scale
                                coverage_buffer[oy, ox, c] += w * cov_scale

    return drizzle_buffer, coverage_buffer


def drizzle_deposit_color_kernel_proj(
    img_data, transform, drizzle_buffer, coverage_buffer,
    drizzle_factor, drop_shrink, frame_weight,
    kernel_code, gaussian_sigma_or_radius,
    res=None, res_cell=0.0
):
    """res / res_cell: as in drizzle_deposit_kernel_mono_proj."""
    if res is None or not (res_cell > 0.0):
        res, inv_cell = _NO_RES, 0.0
    else:
        res = np.ascontiguousarray(res, dtype=np.float32)
        inv_cell = 1.0 / float(res_cell)
    return _drizzle_deposit_color_kernel_proj_nb(
        img_data, transform, drizzle_buffer, coverage_buffer,
        drizzle_factor, drop_shrink, frame_weight,
        kernel_code, gaussian_sigma_or_radius, get_num_threads(),
        res, inv_cell)

@njit(parallel=True)
def finalize_drizzle_2d(drizzle_buffer, coverage_buffer, final_out):
    """
    parallel-friendly final step: final_out = drizzle_buffer / coverage_buffer,
    with coverage < 1e-8 => 0
    """
    out_h, out_w = drizzle_buffer.shape
    for y in prange(out_h):
        for x in range(out_w):
            cov = coverage_buffer[y, x]
            if cov < 1e-8:
                final_out[y, x] = 0.0
            else:
                final_out[y, x] = drizzle_buffer[y, x] / cov
    return final_out

@njit(fastmath=True, cache=True)
def drizzle_deposit_color_naive(
    img_data,         # shape (H,W,C)
    transform,        # shape (2,3)
    drizzle_buffer,   # shape (outH,outW,C)
    coverage_buffer,  # shape (outH,outW,C)
    drizzle_factor: float,
    drop_shrink: float,  # unused here
    frame_weight: float
):
    """
    Naive color deposit:
    Each input pixel is mapped to exactly one output pixel (ignores drop_shrink).
    """
    H, W, channels = img_data.shape
    outH, outW, outC = drizzle_buffer.shape

    # Build 3×3 matrix M
    M = np.zeros((3, 3), dtype=np.float32)
    M[0, 0] = transform[0, 0]
    M[0, 1] = transform[0, 1]
    M[0, 2] = transform[0, 2]
    M[1, 0] = transform[1, 0]
    M[1, 1] = transform[1, 1]
    M[1, 2] = transform[1, 2]
    M[2, 2] = 1.0

    in_coords = np.zeros(3, dtype=np.float32)
    in_coords[2] = 1.0

    for y in range(H):
        for x in range(W):
            # 1) Transform
            in_coords[0] = x
            in_coords[1] = y
            out_coords = M @ in_coords
            X = out_coords[0]
            Y = out_coords[1]

            # 2) Upsample
            Xo = int(X * drizzle_factor)
            Yo = int(Y * drizzle_factor)

            # 3) Check bounds
            if 0 <= Xo < outW and 0 <= Yo < outH:
                # 4) For each channel
                for cidx in range(channels):
                    val = img_data[y, x, cidx]
                    if val != 0:
                        drizzle_buffer[Yo, Xo, cidx] += val * frame_weight
                        coverage_buffer[Yo, Xo, cidx] += frame_weight

    return drizzle_buffer, coverage_buffer

@njit(fastmath=True, cache=True)
def drizzle_deposit_color_footprint(
    img_data,         # shape (H,W,C)
    transform,        # shape (2,3)
    drizzle_buffer,   # shape (outH,outW,C)
    coverage_buffer,  # shape (outH,outW,C)
    drizzle_factor: float,
    drop_shrink: float,
    frame_weight: float
):
    """
    Color version with a bounding-box footprint of width=drop_shrink
    for distributing flux in the output plane.
    """
    H, W, channels = img_data.shape
    outH, outW, outC = drizzle_buffer.shape

    # Build 3×3 matrix
    M = np.zeros((3, 3), dtype=np.float32)
    M[0, 0] = transform[0, 0]
    M[0, 1] = transform[0, 1]
    M[0, 2] = transform[0, 2]
    M[1, 0] = transform[1, 0]
    M[1, 1] = transform[1, 1]
    M[1, 2] = transform[1, 2]
    M[2, 2] = 1.0

    in_coords = np.zeros(3, dtype=np.float32)
    in_coords[2] = 1.0

    footprint_radius = drop_shrink * 0.5

    for y in range(H):
        for x in range(W):
            # Transform once per pixel
            in_coords[0] = x
            in_coords[1] = y
            out_coords = M @ in_coords
            X = out_coords[0]
            Y = out_coords[1]

            # Upsample
            Xo = X * drizzle_factor
            Yo = Y * drizzle_factor

            # bounding box
            min_x = int(np.floor(Xo - footprint_radius))
            max_x = int(np.floor(Xo + footprint_radius))
            min_y = int(np.floor(Yo - footprint_radius))
            max_y = int(np.floor(Yo + footprint_radius))

            if max_x < 0 or min_x >= outW or max_y < 0 or min_y >= outH:
                continue
            if min_x < 0:
                min_x = 0
            if max_x >= outW:
                max_x = outW - 1
            if min_y < 0:
                min_y = 0
            if max_y >= outH:
                max_y = outH - 1

            width_foot = (max_x - min_x + 1)
            height_foot = (max_y - min_y + 1)
            area_pixels = width_foot * height_foot
            if area_pixels <= 0:
                continue

            for cidx in range(channels):
                val = img_data[y, x, cidx]
                if val == 0:
                    continue

                deposit_val = (val * frame_weight) / area_pixels
                coverage_fraction = frame_weight / area_pixels

                for oy in range(min_y, max_y + 1):
                    for ox in range(min_x, max_x + 1):
                        drizzle_buffer[oy, ox, cidx] += deposit_val
                        coverage_buffer[oy, ox, cidx] += coverage_fraction

    return drizzle_buffer, coverage_buffer


@njit(parallel=True, cache=True)
def finalize_drizzle_3d(drizzle_buffer, coverage_buffer, final_out):
    """
    final_out[y,x,c] = drizzle_buffer[y,x,c] / coverage_buffer[y,x,c]
    if coverage < 1e-8 => 0
    """
    outH, outW, channels = drizzle_buffer.shape
    for y in prange(outH):
        for x in range(outW):
            for cidx in range(channels):
                cov = coverage_buffer[y, x, cidx]
                if cov < 1e-8:
                    final_out[y, x, cidx] = 0.0
                else:
                    final_out[y, x, cidx] = drizzle_buffer[y, x, cidx] / cov
    return final_out

# ---------------------------------------------------------------------------
# kernel_code 3: the exact drop, i.e. the image of the shrunk input pixel
# under the full 3x3 transform.
#
# kernel_code 0 deposits an axis-aligned square of side pixfrac*scale centred
# on the mapped pixel. Right area, right centroid, right width -- but the
# corners never turn with the frame, so the drops stop tiling the output as
# soon as there is field rotation. kernel_code 3 keeps the drop's true
# orientation and clips it exactly against each output cell.
#
# The overlap is Green's theorem rather than polygon clipping, so the inner
# loop needs no vertex list and no allocation: eight parametric segment
# clips. torch_drizzle.py uses the same formulation so the CPU and GPU
# accumulators agree.
# ---------------------------------------------------------------------------


@njit(fastmath=True)
def _drop_quad_proj(M, x, y, half, scale, qx, qy):
    """Corners of the shrunk input pixel, mapped into output coords.

    Fills qx/qy (length 4) counter-clockwise and returns the quad's area.
    A non-positive area means the transform collapsed the pixel.
    """
    for k in range(4):
        if k == 0:
            dx = -half
            dy = -half
        elif k == 1:
            dx = half
            dy = -half
        elif k == 2:
            dx = half
            dy = half
        else:
            dx = -half
            dy = half
        Px, Py = _project_3x3(M, np.float32(x + dx), np.float32(y + dy))
        qx[k] = Px * scale
        qy[k] = Py * scale

    s = 0.0
    for i in range(4):
        j = (i + 1) & 3
        s += qx[i] * qy[j] - qx[j] * qy[i]
    if s < 0.0:
        # counter-clockwise, so every half-plane test has one consistent sign
        sx = qx[1]
        sy = qy[1]
        qx[1] = qx[3]
        qy[1] = qy[3]
        qx[3] = sx
        qy[3] = sy
        s = -s
    return 0.5 * s


@njit(fastmath=True)
def _drop_quad_proj_res(M, x, y, half, scale, qx, qy, res, inv_cell):
    """_drop_quad_proj for a frame registered with a polynomial.

    Each corner is the 3x3's image of the input corner plus the leftover AT
    that corner, so the drop takes the polynomial's local stretch and turn as
    well as its shift. Same corner arithmetic as _drop_quad_proj otherwise,
    so with an all-zero leftover the two return the same quad.
    """
    for k in range(4):
        if k == 0:
            dx = -half
            dy = -half
        elif k == 1:
            dx = half
            dy = -half
        elif k == 2:
            dx = half
            dy = half
        else:
            dx = -half
            dy = half
        Px, Py = _project_3x3(M, np.float32(x + dx), np.float32(y + dy))
        rx, ry = _res_shift(res, inv_cell, x + dx, y + dy)
        qx[k] = Px * scale + rx * scale
        qy[k] = Py * scale + ry * scale

    s = 0.0
    for i in range(4):
        j = (i + 1) & 3
        s += qx[i] * qy[j] - qx[j] * qy[i]
    if s < 0.0:
        sx = qx[1]
        sy = qy[1]
        qx[1] = qx[3]
        qy[1] = qy[3]
        qx[3] = sx
        qy[3] = sy
        s = -s
    return 0.5 * s


@njit(fastmath=True)
def _quad_cell_overlap(qx, qy, x0, y0):
    """Area shared by a CCW convex quad and the unit cell rooted at (x0, y0).

    area = contour integral of x dy, with x clamped into [x0, x1] and y
    restricted to [y0, y1]. For a convex polygon that integral IS the shared
    area, because at each y the polygon spans [xl(y), xr(y)] and clamping
    turns the integrand into the length of that span intersected with the
    cell. Nothing is ever counted twice -- there is one integral, not a sum
    over "edges of this" and "edges of that" -- and clamping is continuous,
    so an edge lying exactly along a cell boundary, a zero-length edge or a
    collinear pair contribute zero instead of needing a special case. That
    matters: at drop shrink 1.0 with an integer drizzle scale, drop edges
    land exactly on output pixel lines for every unrotated frame.

    Along one edge x(t) is linear, so clamp(x(t)) is piecewise linear with at
    most three pieces -- clamped low, linear, clamped high -- and each piece
    is a trapezoid.
    """
    x1 = x0 + 1.0
    y1 = y0 + 1.0

    # cheap accept/reject first. Along each quad edge the half-plane value is
    # linear over the cell, so its extremes over the four corners cost one
    # evaluation plus two adds. Both shortcuts return values the full
    # integral below would produce anyway.
    n_in = 0
    for i in range(4):
        j = (i + 1) & 3
        A = qx[j] - qx[i]
        B = -(qy[j] - qy[i])
        c00 = A * (y0 - qy[i]) + B * (x0 - qx[i])
        clo = c00
        chi = c00
        if A < 0.0:
            clo += A
        else:
            chi += A
        if B < 0.0:
            clo += B
        else:
            chi += B
        if chi < 0.0:
            return 0.0
        if clo >= 0.0:
            n_in += 1
    if n_in == 4:
        return 1.0

    acc = 0.0
    for i in range(4):
        j = (i + 1) & 3
        ax = qx[i]
        ay = qy[i]
        dx = qx[j] - ax
        dy = qy[j] - ay
        if dy == 0.0:
            continue
        ta = (y0 - ay) / dy
        tb = (y1 - ay) / dy
        if ta < tb:
            t0 = ta
            t1 = tb
        else:
            t0 = tb
            t1 = ta
        if t0 < 0.0:
            t0 = 0.0
        if t1 > 1.0:
            t1 = 1.0
        if t1 <= t0:
            continue
        if dx == 0.0:
            xc = ax
            if xc < x0:
                xc = x0
            elif xc > x1:
                xc = x1
            acc += dy * (t1 - t0) * xc
            continue
        s0 = (x0 - ax) / dx
        s1 = (x1 - ax) / dx
        if s0 < s1:
            lo = s0
            hi = s1
        else:
            lo = s1
            hi = s0
        if lo < t0:
            lo = t0
        elif lo > t1:
            lo = t1
        if hi < t0:
            hi = t0
        elif hi > t1:
            hi = t1
        if dx > 0.0:
            cL = x0
            cH = x1
        else:
            cL = x1
            cH = x0
        xlo = ax + lo * dx
        if xlo < x0:
            xlo = x0
        elif xlo > x1:
            xlo = x1
        xhi = ax + hi * dx
        if xhi < x0:
            xhi = x0
        elif xhi > x1:
            xhi = x1
        acc += dy * ((lo - t0) * cL
                     + (hi - lo) * 0.5 * (xlo + xhi)
                     + (t1 - hi) * cH)
    if acc <= 0.0:
        return 0.0
    return acc


@njit(fastmath=True)
def _drizzle_quad_weights_preallocated(qx, qy, min_x, max_x, min_y, max_y,
                                       weights_out):
    """Same contract as _drizzle_kernel_weights_preallocated, for the exact
    drop: fill the tile and return (sum of weights, non-zero count)."""
    H = max_y - min_y + 1
    W = max_x - min_x + 1
    sum_w = 0.0
    cnt = 0
    for j in range(H):
        oy = min_y + j
        for i in range(W):
            ox = min_x + i
            w = _quad_cell_overlap(qx, qy, np.float64(ox), np.float64(oy))
            weights_out[j, i] = w
            sum_w += w
            if w > 0.0:
                cnt += 1
    return sum_w, cnt



@njit(fastmath=True)
def _drizzle_gauss_weights_preallocated(
    Xo: float, Yo: float,
    min_x: int, max_x: int, min_y: int, max_y: int,
    sigma_out: float,
    weights_out,
    ex,
    cx2,
):
    """Separable Gaussian drizzle weights using caller-provided 1D scratch
    arrays (H + W exp() calls instead of H * W)."""
    H = max_y - min_y + 1
    W = max_x - min_x + 1
    inv2s2 = 1.0 / (2.0 * sigma_out * sigma_out)
    for i in range(W):
        cx = (min_x + i + 0.5) - Xo
        d = cx * cx * inv2s2
        cx2[i] = d
        ex[i] = math.exp(-d) if d <= 9.0 else 0.0

    sum_w = 0.0
    cnt = 0
    for j in range(H):
        cy = (min_y + j + 0.5) - Yo
        dy = cy * cy * inv2s2
        if dy > 9.0:
            for i in range(W):
                weights_out[j, i] = 0.0
            continue
        ey = math.exp(-dy)
        for i in range(W):
            if cx2[i] + dy <= 9.0:
                w = ey * ex[i]
                weights_out[j, i] = w
                sum_w += w
                if w > 0.0:
                    cnt += 1
            else:
                weights_out[j, i] = 0.0
    return sum_w, cnt


@njit(fastmath=True)
def _drizzle_kernel_weights_preallocated(
    kernel_code: int, Xo: float, Yo: float,
    min_x: int, max_x: int, min_y: int, max_y: int,
    sigma_out: float,
    weights_out,   # caller-allocated (Ht, Wt) tile — we just fill it
):
    """See _drizzle_kernel_weights. kernel_code 0 = true fractional-overlap square
    drop (sub-pixel aware, flux-conserving); 1 = hard disk; 2 = gaussian."""
    H = max_y - min_y + 1
    W = max_x - min_x + 1
    sum_w = 0.0
    cnt = 0

    if kernel_code == 0:
        drop_lx = Xo - sigma_out
        drop_hx = Xo + sigma_out
        drop_ly = Yo - sigma_out
        drop_hy = Yo + sigma_out
        for j in range(H):
            oy = min_y + j
            ovy = min(oy + 1.0, drop_hy) - max(float(oy), drop_ly)
            if ovy <= 0.0:
                for i in range(W):
                    weights_out[j, i] = 0.0
                continue
            for i in range(W):
                ox = min_x + i
                ovx = min(ox + 1.0, drop_hx) - max(float(ox), drop_lx)
                if ovx > 0.0:
                    w = ovx * ovy
                    weights_out[j, i] = w
                    sum_w += w
                    cnt += 1
                else:
                    weights_out[j, i] = 0.0
        return sum_w, cnt

    if kernel_code == 1:
        r2_limit = sigma_out * sigma_out
        for j in range(H):
            cy = (min_y + j + 0.5) - Yo
            cy2 = cy * cy
            for i in range(W):
                cx = (min_x + i + 0.5) - Xo
                if cx * cx + cy2 <= r2_limit:
                    weights_out[j, i] = 1.0
                    sum_w += 1.0
                    cnt += 1
                else:
                    weights_out[j, i] = 0.0
        return sum_w, cnt

    ex = np.empty(W, dtype=np.float64)
    cx2 = np.empty(W, dtype=np.float64)
    return _drizzle_gauss_weights_preallocated(
        Xo, Yo, min_x, max_x, min_y, max_y, sigma_out, weights_out, ex, cx2
    )

 
@njit(fastmath=True)
def drizzle_deposit_kernel_mono_fast(
    img_data, transform, drizzle_buffer, coverage_buffer,
    drizzle_factor: float, drop_shrink: float, frame_weight: float,
    kernel_code: int, gaussian_sigma_or_radius: float,
    scratch,        # ← pre-allocated (max_tile, max_tile) float32 scratch tile
):
    H, W = img_data.shape
    outH, outW = drizzle_buffer.shape
 
    M = np.zeros((3, 3), dtype=np.float32)
    M[0,0], M[0,1], M[0,2] = transform[0,0], transform[0,1], transform[0,2]
    M[1,0], M[1,1], M[1,2] = transform[1,0], transform[1,1], transform[1,2]
    M[2,2] = 1.0
 
    v = np.zeros(3, dtype=np.float32); v[2] = 1.0
 
    radius    = 0.5 * drop_shrink * drizzle_factor
    sigma_out = max(gaussian_sigma_or_radius * drizzle_factor, 1e-6) if kernel_code == 2 else max(radius, 1e-6)
 
    for y in range(H):
        for x in range(W):
            val = img_data[y, x]
            if val == 0.0:
                continue
 
            v[0] = x; v[1] = y
            out_coords = M @ v
            Xo = out_coords[0] * drizzle_factor
            Yo = out_coords[1] * drizzle_factor
 
            r = int(math.ceil(3.0 * sigma_out)) if kernel_code == 2 else int(math.ceil(radius))
            if r <= 0:
                ox = int(Xo); oy = int(Yo)
                if 0 <= ox < outW and 0 <= oy < outH:
                    drizzle_buffer[oy, ox] += val * frame_weight
                    coverage_buffer[oy, ox] += frame_weight
                continue
 
            min_x = int(math.floor(Xo - r))
            max_x = int(math.floor(Xo + r))
            min_y = int(math.floor(Yo - r))
            max_y = int(math.floor(Yo + r))
            if max_x < 0 or min_x >= outW or max_y < 0 or min_y >= outH:
                continue
            if min_x < 0: min_x = 0
            if min_y < 0: min_y = 0
            if max_x >= outW: max_x = outW - 1
            if max_y >= outH: max_y = outH - 1
 
            Ht = max_y - min_y + 1
            Wt = max_x - min_x + 1
            if Ht <= 0 or Wt <= 0:
                continue
 
            # ← USE the pre-allocated scratch slice instead of allocating
            tile = scratch[:Ht, :Wt]
            sum_w, cnt = _drizzle_kernel_weights_preallocated(
                kernel_code, Xo, Yo, min_x, max_x, min_y, max_y, sigma_out, tile
            )
            if cnt == 0 or sum_w <= 1e-12:
                ox = int(Xo); oy = int(Yo)
                if 0 <= ox < outW and 0 <= oy < outH:
                    drizzle_buffer[oy, ox] += val * frame_weight
                    coverage_buffer[oy, ox] += frame_weight
                continue
 
            scale     = (val * frame_weight) / sum_w
            cov_scale = frame_weight / sum_w
            for j in range(Ht):
                oy2 = min_y + j
                for i in range(Wt):
                    w = tile[j, i]
                    if w > 0.0:
                        drizzle_buffer[oy2, min_x + i] += w * scale
                        coverage_buffer[oy2, min_x + i] += w * cov_scale
 
 
@njit(fastmath=True)
def drizzle_deposit_kernel_color_fast(
    img_data, transform, drizzle_buffer, coverage_buffer,
    drizzle_factor: float, drop_shrink: float, frame_weight: float,
    kernel_code: int, gaussian_sigma_or_radius: float,
    scratch,        # ← pre-allocated (max_tile, max_tile) float32 scratch tile
):
    H, W, C = img_data.shape
    outH, outW, _ = drizzle_buffer.shape
 
    M = np.zeros((3, 3), dtype=np.float32)
    M[0,0], M[0,1], M[0,2] = transform[0,0], transform[0,1], transform[0,2]
    M[1,0], M[1,1], M[1,2] = transform[1,0], transform[1,1], transform[1,2]
    M[2,2] = 1.0
 
    v = np.zeros(3, dtype=np.float32); v[2] = 1.0
 
    radius    = 0.5 * drop_shrink * drizzle_factor
    sigma_out = max(gaussian_sigma_or_radius * drizzle_factor, 1e-6) if kernel_code == 2 else max(radius, 1e-6)
 
    for y in range(H):
        for x in range(W):
            nz = False
            for cc in range(C):
                if img_data[y, x, cc] != 0.0:
                    nz = True; break
            if not nz:
                continue
 
            v[0] = x; v[1] = y
            out_coords = M @ v
            Xo = out_coords[0] * drizzle_factor
            Yo = out_coords[1] * drizzle_factor
 
            r = int(math.ceil(3.0 * sigma_out)) if kernel_code == 2 else int(math.ceil(radius))
            if r <= 0:
                ox = int(Xo); oy = int(Yo)
                if 0 <= ox < outW and 0 <= oy < outH:
                    for c in range(C):
                        drizzle_buffer[oy, ox, c] += img_data[y, x, c] * frame_weight
                        coverage_buffer[oy, ox, c] += frame_weight
                continue
 
            min_x = int(math.floor(Xo - r))
            max_x = int(math.floor(Xo + r))
            min_y = int(math.floor(Yo - r))
            max_y = int(math.floor(Yo + r))
            if max_x < 0 or min_x >= outW or max_y < 0 or min_y >= outH:
                continue
            if min_x < 0: min_x = 0
            if min_y < 0: min_y = 0
            if max_x >= outW: max_x = outW - 1
            if max_y >= outH: max_y = outH - 1
 
            Ht = max_y - min_y + 1
            Wt = max_x - min_x + 1
            if Ht <= 0 or Wt <= 0:
                continue
 
            tile = scratch[:Ht, :Wt]
            sum_w, cnt = _drizzle_kernel_weights_preallocated(
                kernel_code, Xo, Yo, min_x, max_x, min_y, max_y, sigma_out, tile
            )
            if cnt == 0 or sum_w <= 1e-12:
                ox = int(Xo); oy = int(Yo)
                if 0 <= ox < outW and 0 <= oy < outH:
                    for c in range(C):
                        drizzle_buffer[oy, ox, c] += img_data[y, x, c] * frame_weight
                        coverage_buffer[oy, ox, c] += frame_weight
                continue
 
            inv_sum = 1.0 / sum_w
            for c in range(C):
                val = img_data[y, x, c]
                if val == 0.0:
                    continue
                scale     = (val * frame_weight) * inv_sum
                cov_scale = frame_weight * inv_sum
                for j in range(Ht):
                    oy2 = min_y + j
                    for i in range(Wt):
                        w = tile[j, i]
                        if w > 0.0:
                            drizzle_buffer[oy2, min_x + i, c] += w * scale
                            coverage_buffer[oy2, min_x + i, c] += w * cov_scale


@njit(cache=True)
def piecewise_linear(val, xvals, yvals):
    """
    Performs piecewise linear interpolation:
    Given a scalar 'val', and arrays xvals, yvals (each of length N),
    finds i s.t. xvals[i] <= val < xvals[i+1],
    then returns the linear interpolation between yvals[i], yvals[i+1].
    If val < xvals[0], returns yvals[0].
    If val > xvals[-1], returns yvals[-1].
    """
    if val <= xvals[0]:
        return yvals[0]
    for i in range(len(xvals)-1):
        if val < xvals[i+1]:
            # Perform a linear interpolation in interval [xvals[i], xvals[i+1]]
            dx = xvals[i+1] - xvals[i]
            dy = yvals[i+1] - yvals[i]
            ratio = (val - xvals[i]) / dx
            return yvals[i] + ratio * dy
    return yvals[-1]

@njit(parallel=True, fastmath=True, cache=True)
def apply_curves_numba(image, xvals, yvals):
    """
    Numba-accelerated routine to apply piecewise linear interpolation 
    to each pixel in 'image'.
    - image can be (H,W) or (H,W,3).
    - xvals, yvals are the curve arrays in ascending order.
    Returns the adjusted image as float32.
    """
    if image.ndim == 2:
        H, W = image.shape
        out = np.empty((H, W), dtype=np.float32)
        for y in prange(H):
            for x in range(W):
                val = image[y, x]
                out[y, x] = piecewise_linear(val, xvals, yvals)
        return out
    elif image.ndim == 3:
        H, W, C = image.shape
        out = np.empty((H, W, C), dtype=np.float32)
        for y in prange(H):
            for x in range(W):
                for c in range(C):
                    val = image[y, x, c]
                    out[y, x, c] = piecewise_linear(val, xvals, yvals)
        return out
    else:
        # Unexpected shape
        return image  # Fallback

def fast_star_detect(image, 
                     blur_size=9, 
                     threshold_factor=0.7, 
                     min_area=1, 
                     max_area=5000):
    """
    Finds star positions via contour detection + ellipse fitting.
    Returns Nx2 array of (x, y) star coordinates in the same coordinate system as 'image'.
    """

    # 1) Convert to grayscale if needed
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    # 2) Normalize to 8-bit [0..255]
    img_min, img_max = image.min(), image.max()
    if img_max <= img_min:
        return np.empty((0,2), dtype=np.float32)  # All pixels same => no stars
    image_8u = (255.0 * (image - img_min) / (img_max - img_min)).astype(np.uint8)

    # 3) Blur => subtract => highlight stars
    blurred = cv2.GaussianBlur(image_8u, (blur_size, blur_size), 0)
    subtracted = cv2.absdiff(image_8u, blurred)

    # 4) Otsu's threshold => scaled by threshold_factor
    otsu_thresh, _ = cv2.threshold(subtracted, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    final_thresh_val = max(2, int(otsu_thresh * threshold_factor))

    _, thresh = cv2.threshold(subtracted, final_thresh_val, 255, cv2.THRESH_BINARY)

    # 5) (Optional) morphological opening to remove single-pixel noise
    kernel = np.ones((2, 2), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)

    # 6) Find contours
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # 7) Filter by area, fit ellipse => use ellipse center as star position
    star_positions = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < min_area or area > max_area:
            continue
        if len(c) < 5:
            # Need >=5 points to fit an ellipse
            continue

        ellipse = cv2.fitEllipse(c)
        (cx, cy), (major_axis, minor_axis), angle = ellipse
        # You could check eccentricity, etc. if you want to filter out weird shapes
        star_positions.append((cx, cy))

    if len(star_positions) == 0:
        return np.empty((0,2), dtype=np.float32)
    else:
        return np.array(star_positions, dtype=np.float32)


@njit(fastmath=True)
def _drizzle_kernel_weights(kernel_code: int, Xo: float, Yo: float,
                            min_x: int, max_x: int, min_y: int, max_y: int,
                            sigma_out: float,
                            weights_out):  # preallocated 2D view (max_y-min_y+1, max_x-min_x+1)
    """
    Fill `weights_out` with unnormalized kernel weights centered at (Xo,Yo).
    Returns (sum_w, count_used).
    """
    H = max_y - min_y + 1
    W = max_x - min_x + 1
    r2_limit = sigma_out * sigma_out  # for circle, sigma_out := radius

    sum_w = 0.0
    cnt = 0
    for j in range(H):
        oy = min_y + j
        cy = (oy + 0.5) - Yo  # pixel-center distance
        for i in range(W):
            ox = min_x + i
            cx = (ox + 0.5) - Xo
            w = 0.0

            if kernel_code == 0:
                # square = uniform weight in the bounding box
                w = 1.0
            elif kernel_code == 1:
                # circle = uniform weight if inside radius
                if (cx*cx + cy*cy) <= r2_limit:
                    w = 1.0
            else:  # gaussian
                # gaussian centered at (Xo,Yo) with sigma_out
                z = (cx*cx + cy*cy) / (2.0 * sigma_out * sigma_out)
                # drop tiny far-away contributions to keep perf ok
                if z <= 9.0:  # ~3σ
                    w = math.exp(-z)

            weights_out[j, i] = w
            sum_w += w
            if w > 0.0:
                cnt += 1

    return sum_w, cnt



@njit(nogil=True, fastmath=True, cache=True)
def gradient_descent_to_dim_spot_numba(gray_small, start_x, start_y, patch_size):
    """
    Numba implementation of _gradient_descent_to_dim_spot.
    Walks to the local minimum (median-of-patch) around (start_x, start_y).
    gray_small: 2D float32 array
    """
    H, W = gray_small.shape
    half = patch_size // 2
    
    cx = int(min(max(start_x, 0), W - 1))
    cy = int(min(max(start_y, 0), H - 1))

    # Helper to compute patch median manually or efficiently
    # Numba supports np.median on arrays, but slicing inside a loop can be costly.
    # However, for small patches (e.g. 15x15), it should be okay.
    
    for _ in range(60):
        # Current value
        x0 = max(0, cx - half)
        x1 = min(W, cx + half + 1)
        y0 = max(0, cy - half)
        y1 = min(H, cy + half + 1)
        sub = gray_small[y0:y1, x0:x1].flatten()
        if sub.size == 0:
            cur_val = 1e9 # Should not happen
        else:
            cur_val = np.median(sub)

        best_x, best_y = cx, cy
        best_val = cur_val
        
        # 3x3 search
        changed = False
        
        # Unroll for strict 3x3 neighborhood
        for dy in range(-1, 2):
            for dx in range(-1, 2):
                if dx == 0 and dy == 0:
                    continue
                
                nx = cx + dx
                ny = cy + dy
                
                if nx < 0 or ny < 0 or nx >= W or ny >= H:
                    continue
                
                # Compute median for neighbor
                nx0 = max(0, nx - half)
                nx1 = min(W, nx + half + 1)
                ny0 = max(0, ny - half)
                ny1 = min(H, ny + half + 1)
                
                # In Numba, median on a slice creates a copy.
                # For small patches this is acceptable given the huge speedup vs Python interpreter overhead.
                n_sub = gray_small[ny0:ny1, nx0:nx1].flatten()
                if n_sub.size == 0:
                    val = 1e9
                else:
                    val = np.median(n_sub)
                
                if val < best_val:
                    best_val = val
                    best_x = nx
                    best_y = ny
                    changed = True
        
        if not changed:
            break
            
        cx, cy = best_x, best_y
        
    return cx, cy


@njit(parallel=True, cache=True)
def _esd_peel_sorted_nb(ts, w, valid, crit_by_n, max_out, max_bridge, n_bands):
    """Fused per-pixel sorted ESD peel (matches torch_rejection._esd_peel_step
    in float64 centered sums) with per-pixel early exit when n < 3 or
    run > max_bridge."""
    F = ts.shape[0]
    P = ts.shape[1]
    out = np.empty(P, dtype=np.float32)
    rej = np.empty((F, P), dtype=np.bool_)
    if n_bands < 1:
        n_bands = 1
    chunk = (P + n_bands - 1) // n_bands

    for b in prange(n_bands):
        p0 = b * chunk
        p1 = p0 + chunk
        if p1 > P:
            p1 = P
        if p0 >= p1:
            continue

        buf = np.empty(F, dtype=np.float32)
        for p in range(p0, p1):
            n0 = 0
            sum_raw = 0.0
            for f in range(F):
                if valid[f, p]:
                    v = ts[f, p]
                    buf[n0] = v
                    sum_raw += float(v)
                    n0 += 1

            if n0 == 0:
                out[p] = np.float32(0.0)
                for f in range(F):
                    rej[f, p] = True
                continue

            # Center in float32 before explicit float64 moments, matching torch_rejection.py.
            c = np.float32(sum_raw / np.float64(n0))
            buf[:n0].sort()
            med = buf[(n0 - 1) // 2]

            keep_lo = 0
            keep_hi = 0
            if n0 >= 3:
                S = np.float64(0.0)
                Q = np.float64(0.0)
                for k in range(n0):
                    vc = np.float64(np.float32(buf[k] - c))
                    S += vc
                    Q += vc * vc

                lo = 0
                hi = n0 - 1
                n = n0
                cum_lo = 0
                cum_hi = 0
                run = 0
                for _ in range(max_out):
                    if n < 3 or run > max_bridge:
                        break
                    nf = np.float64(n)
                    mean = S / nf
                    a = np.float64(np.float32(buf[lo] - c))
                    b_val = np.float64(np.float32(buf[hi] - c))
                    da = abs(a - mean)
                    db = abs(b_val - mean)
                    if da >= db:
                        take_lo = True
                        dmax = da
                        xc = a
                    else:
                        take_lo = False
                        dmax = db
                        xc = b_val

                    ss_all = Q - S * S / nf
                    if ss_all < 0.0:
                        ss_all = 0.0
                    n_loo = nf - 1.0
                    ss_loo = ss_all - dmax * dmax * (nf / n_loo)
                    if ss_loo < 0.0:
                        ss_loo = 0.0
                    std_loo = math.sqrt(ss_loo / (n_loo - 1.0))
                    if std_loo < 1e-12:
                        std_loo = 1e-12
                    R = dmax * math.sqrt(nf / n_loo) / std_loo

                    if R > crit_by_n[n]:
                        run = 0
                        if take_lo:
                            cum_lo += 1
                            lo += 1
                        else:
                            cum_hi += 1
                            hi -= 1
                        keep_lo = cum_lo
                        keep_hi = cum_hi
                    else:
                        run += 1
                        if take_lo:
                            cum_lo += 1
                            lo += 1
                        else:
                            cum_hi += 1
                            hi -= 1

                    S -= xc
                    Q -= xc * xc
                    n -= 1

            v_low = buf[keep_lo]
            v_high = buf[n0 - 1 - keep_hi]
            num = 0.0
            den = 0.0
            for f in range(F):
                if valid[f, p]:
                    v = ts[f, p]
                    if v >= v_low and v <= v_high:
                        rej[f, p] = False
                        wf = np.float64(w[f])
                        num += np.float64(v) * wf
                        den += wf
                    else:
                        rej[f, p] = True
                else:
                    rej[f, p] = True

            out[p] = np.float32(num / den) if den > 1e-20 else med

    return out, rej


@njit(parallel=True, cache=True)
def _esd_shallow_rejections_nb(ts, valid, crit, max_out, max_bridge, n_bands):
    """The rejections of the unsorted ESD loop, one pixel at a time: every sum in
    float32 and in frame order, as numpy's axis-0 sums and torch's loop do them.

    Stacks under _ESD_PEEL_MIN_FRAMES frames take this and not the sorted peel
    above. With three or four samples left, the leave-one-out scatter is mostly
    rounding, and the peel's float64 sums decide some of those pixels the other
    way; the GPU keeps the float32 loop there too, so the two still agree.
    No fastmath: the order of the sums is the point. (SASPRO_ESD_SHALLOW_EXACT_V1)"""
    F, P = ts.shape
    rej = np.empty((F, P), dtype=np.bool_)
    n_bands = max(1, n_bands)
    chunk = (P + n_bands - 1) // n_bands
    one = np.float32(1.0)
    zero = np.float32(0.0)
    tiny = np.float32(1e-12)
    for b in prange(n_bands):
        p1 = min(P, (b + 1) * chunk)
        active = np.empty(F, dtype=np.bool_)
        step = np.empty(F, dtype=np.int64)
        for p in range(b * chunk, p1):
            cnt = 0
            for f in range(F):
                active[f] = valid[f, p]
                step[f] = -1
                if active[f]:
                    cnt += 1
            jstar = -1
            run = 0
            for j in range(max_out):
                if cnt < 3 or run > max_bridge:
                    break           # no later step can pass: jstar is final
                n = np.float32(cnt)
                s = zero
                for f in range(F):
                    if active[f]:
                        s = np.float32(s + ts[f, p])
                mean = np.float32(s / n)
                ss_all = zero
                dmax = np.float32(-1.0)
                idx = 0
                for f in range(F):
                    if active[f]:
                        dv = np.float32(ts[f, p] - mean)
                        ss_all = np.float32(ss_all + np.float32(dv * dv))
                        a = np.float32(abs(dv))
                        if a > dmax:
                            dmax = a
                            idx = f
                # Leave-one-out identities: ss_loo = ss_all - dmax^2 * n/(n-1), and
                # dmax*sqrt(n/(n-1))/s_loo is an exact t with n-2 degrees of freedom.
                n_loo = np.float32(n - one)
                ratio = np.float32(n / n_loo)
                ss_loo = np.float32(ss_all - np.float32(np.float32(dmax * dmax) * ratio))
                if ss_loo < zero:
                    ss_loo = zero
                dof = np.float32(n_loo - one)
                if dof < one:
                    dof = one
                std = np.float32(np.sqrt(np.float32(ss_loo / dof)))
                if std < tiny:
                    std = tiny
                R = np.float32(np.float32(dmax * np.float32(np.sqrt(ratio))) / std)
                if R > crit[cnt]:
                    jstar = j
                    run = 0
                else:
                    run += 1
                active[idx] = False
                step[idx] = j
                cnt -= 1
            for f in range(F):
                rej[f, p] = not (valid[f, p] and (step[f] < 0 or step[f] > jstar))
    return rej


def esd_shallow_rejections_nb(ts, valid, crit_by_n, max_out, max_bridge):
    """(F, ...) rejections of a shallow stack; see _esd_shallow_rejections_nb."""
    F = ts.shape[0]
    with NUMBA_PARALLEL_LOCK:
        rej = _esd_shallow_rejections_nb(
            np.ascontiguousarray(ts.reshape(F, -1), dtype=np.float32),
            np.ascontiguousarray(valid.reshape(F, -1), dtype=np.bool_),
            np.ascontiguousarray(crit_by_n), int(max_out), int(max_bridge), get_num_threads())
    return rej.reshape(ts.shape)


def esd_clip_weighted_nb(ts, w, valid, crit_by_n, max_out, max_bridge):
    """Wrapper reading thread count outside njit so cache=True stays enabled."""
    F = ts.shape[0]
    tail_shape = ts.shape[1:]
    ts_2d = np.ascontiguousarray(ts.reshape(F, -1), dtype=np.float32)
    valid_2d = np.ascontiguousarray(valid.reshape(F, -1), dtype=np.bool_)
    w_1d = np.ascontiguousarray(w.reshape(F), dtype=np.float32)
    crit_f64 = np.ascontiguousarray(crit_by_n, dtype=np.float64)
    with NUMBA_PARALLEL_LOCK:
        out_1d, rej_2d = _esd_peel_sorted_nb(
            ts_2d, w_1d, valid_2d, crit_f64, int(max_out), int(max_bridge), get_num_threads()
        )
    return out_1d.reshape(tail_shape), rej_2d.reshape(ts.shape)


@njit(cache=True)
def _antiring_blend_clamp_2d_nb(hi, lo, mask):
    """Fused hi * (1 - mask) + lo * mask with zero floor, IEEE NaN/Inf exact.
    Kept serial so finalize worker processes do not oversubscribe CPU threads."""
    H, W = hi.shape
    out = np.empty((H, W), dtype=np.float32)
    for y in range(H):
        for x in range(W):
            m = mask[y, x]
            v = np.float32(hi[y, x] * (np.float32(1.0) - m) + lo[y, x] * m)
            if v < np.float32(0.0):
                v = np.float32(0.0)
            out[y, x] = v
    return out


@njit(cache=True)
def _antiring_blend_clamp_3d_nb(hi, lo, mask):
    """Fused HWC anti-ring blend with 2D (H,W) or (H,W,1) mask and zero floor,
    IEEE NaN/Inf exact. Kept serial to avoid worker oversubscription."""
    H, W, C = hi.shape
    out = np.empty((H, W, C), dtype=np.float32)
    for y in range(H):
        for x in range(W):
            m = mask[y, x]
            om = np.float32(1.0) - m
            for c in range(C):
                v = np.float32(hi[y, x, c] * om + lo[y, x, c] * m)
                if v < np.float32(0.0):
                    v = np.float32(0.0)
                out[y, x, c] = v
    return out


def antiring_blend_clamp_f32(hi, lo, mask):
    """Single-pass anti-ring blend + zero floor in float32 (IEEE NaN/Inf safe)."""
    hi_f = np.ascontiguousarray(hi, dtype=np.float32)
    lo_f = np.ascontiguousarray(lo, dtype=np.float32)
    m2 = mask[..., 0] if (mask.ndim == 3 and mask.shape[2] == 1) else mask
    m_f = np.ascontiguousarray(m2, dtype=np.float32)
    if hi_f.ndim == 2:
        return _antiring_blend_clamp_2d_nb(hi_f, lo_f, m_f)
    return _antiring_blend_clamp_3d_nb(hi_f, lo_f, m_f)
