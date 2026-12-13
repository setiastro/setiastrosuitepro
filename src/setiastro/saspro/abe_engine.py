# src/setiastro/saspro/abe_engine.py
"""
The Automatic Background Extraction engine: sample-point generation, polynomial and RBF
fits and `abe_run`. Array math only, no Qt, so the ABE tool core loads and runs without it.
`abe.py` (the dialog module) imports every name back, so the old import paths keep working.
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None

from scipy.interpolate import RBFInterpolator


def build_poly_terms(x_array: np.ndarray, y_array: np.ndarray, degree: int) -> np.ndarray:
    """
    Precomputes polynomial basis terms efficiently using NumPy, supporting up to degree 6.
    """
    ones = np.ones_like(x_array, dtype=np.float32)

    if degree == 1:
        return np.column_stack((ones, x_array, y_array))

    elif degree == 2:
        return np.column_stack((ones, x_array, y_array, 
                                x_array**2, x_array * y_array, y_array**2))

    elif degree == 3:
        return np.column_stack((ones, x_array, y_array, 
                                x_array**2, x_array * y_array, y_array**2, 
                                x_array**3, x_array**2 * y_array, x_array * y_array**2, y_array**3))

    elif degree == 4:
        return np.column_stack((ones, x_array, y_array, 
                                x_array**2, x_array * y_array, y_array**2, 
                                x_array**3, x_array**2 * y_array, x_array * y_array**2, y_array**3,
                                x_array**4, x_array**3 * y_array, x_array**2 * y_array**2, x_array * y_array**3, y_array**4))

    elif degree == 5:
        return np.column_stack((ones, x_array, y_array, 
                                x_array**2, x_array * y_array, y_array**2, 
                                x_array**3, x_array**2 * y_array, x_array * y_array**2, y_array**3,
                                x_array**4, x_array**3 * y_array, x_array**2 * y_array**2, x_array * y_array**3, y_array**4,
                                x_array**5, x_array**4 * y_array, x_array**3 * y_array**2, x_array**2 * y_array**3, x_array * y_array**4, y_array**5))

    elif degree == 6:
        return np.column_stack((ones, x_array, y_array, 
                                x_array**2, x_array * y_array, y_array**2, 
                                x_array**3, x_array**2 * y_array, x_array * y_array**2, y_array**3,
                                x_array**4, x_array**3 * y_array, x_array**2 * y_array**2, x_array * y_array**3, y_array**4,
                                x_array**5, x_array**4 * y_array, x_array**3 * y_array**2, x_array**2 * y_array**3, x_array * y_array**4, y_array**5,
                                x_array**6, x_array**5 * y_array, x_array**4 * y_array**2, x_array**3 * y_array**3, x_array**2 * y_array**4, x_array * y_array**5, y_array**6))

    else:
        raise ValueError(f"Unsupported polynomial degree={degree}. Max supported is 6.")

def evaluate_polynomial(H: int, W: int, coeffs: np.ndarray, degree: int) -> np.ndarray:
    """
    Evaluates the polynomial function over the entire image domain.
    """
    xx, yy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32), indexing="xy")
    A_full = build_poly_terms(xx.ravel(), yy.ravel(), degree)
    return (A_full @ coeffs).reshape(H, W)


def _tr(text: str) -> str:
    try:
        from PyQt6.QtCore import QCoreApplication
    except ImportError:
        return text
    return QCoreApplication.translate("ABE", text)


def _scale_points_to_small(points: np.ndarray, src_hw: tuple[int, int], small_hw: tuple[int, int]) -> np.ndarray:
    """
    Scale image-space points from source resolution into downsampled 'small' resolution.
    points: Nx2 in full-image pixel coords
    """
    pts = np.asarray(points, dtype=np.float32)
    if pts.size == 0:
        return np.zeros((0, 2), dtype=np.int32)

    src_h, src_w = int(src_hw[0]), int(src_hw[1])
    sm_h, sm_w = int(small_hw[0]), int(small_hw[1])

    sx = float(sm_w) / float(max(1, src_w))
    sy = float(sm_h) / float(max(1, src_h))

    out = np.empty_like(pts, dtype=np.int32)
    out[:, 0] = np.clip(np.round(pts[:, 0] * sx), 0, sm_w - 1).astype(np.int32)
    out[:, 1] = np.clip(np.round(pts[:, 1] * sy), 0, sm_h - 1).astype(np.int32)
    return out


def _downsample_area(img: np.ndarray, scale: int) -> np.ndarray:
    if scale <= 1:
        return img
    if cv2 is None:
        return img[::scale, ::scale] if img.ndim == 2 else img[::scale, ::scale, :]
    h, w = img.shape[:2]
    return cv2.resize(img, (max(1, w // scale), max(1, h // scale)), interpolation=cv2.INTER_AREA)


# ---------------------------------------------------------------------------
# Speed helpers. Each one returns exactly (bit for bit) what the plain numpy
# expression it stands in for returns; they only skip redundant work. ABE's
# output must not move when these change -- verify with np.array_equal.
# ---------------------------------------------------------------------------
_MEDIAN_FAST_MIN = 1 << 20      # below ~1M elements np.median is already quick
_MEDIAN_CHUNK = 1 << 22         # elements per counting task (16 MB of float32)


def _abe_threads(n_tasks: int) -> int:
    return max(1, min(int(n_tasks), 8, os.cpu_count() or 1))


def _median_exact(a):
    """
    np.median(a) for a large float array, or for a list of arrays taken as one
    concatenated sample -- the same value, several times faster.

    The median depends only on the multiset of values, so any exact selection
    finds the same middle element(s); they are then averaged by the very np.mean
    call np.median makes. A strided sample brackets the middle ranks, one
    threaded counting pass checks the bracket, and only the bracketed ~1% of the
    data is partitioned. Small or non-float input, NaNs, and a missed bracket
    all fall back to np.median itself.
    """
    parts = [np.asarray(p) for p in a] if isinstance(a, (list, tuple)) else [np.asarray(a)]

    def _fallback():
        if len(parts) == 1:
            return np.median(parts[0])
        return np.median(np.concatenate([p.reshape(-1) for p in parts]))

    dt = parts[0].dtype
    n = int(sum(p.size for p in parts))
    if (n < _MEDIAN_FAST_MIN or dt not in (np.float32, np.float64)
            or any(p.dtype != dt for p in parts)):
        return _fallback()
    flats = [p.reshape(-1) for p in parts]
    if n % 2 == 0:
        k_lo, k_hi = n // 2 - 1, n // 2
    else:
        k_lo = k_hi = (n - 1) // 2

    step = max(1, n // 262144)
    samp = np.sort(np.concatenate([f[::step] for f in flats]))
    m = samp.size
    tasks = [(f, s) for f in flats for s in range(0, f.size, _MEDIAN_CHUNK)]

    for widen in (1, 8):
        r = (k_lo + 0.5) * m / n
        margin = widen * (6.0 * np.sqrt(m * 0.25) + 32.0)
        lo = samp[int(max(0, np.floor(r - margin)))]
        hi = samp[int(min(m - 1, np.ceil(r + margin)))]
        if not (np.isfinite(lo) and np.isfinite(hi)):
            break

        def _count(task, lo=lo, hi=hi):
            f, s = task
            ch = f[s:s + _MEDIAN_CHUNK]
            below = ch < lo
            above = ch > hi
            keep = ~(below | above)
            return int(np.count_nonzero(below)), int(np.count_nonzero(above)), ch[keep]

        nt = _abe_threads(len(tasks))
        if nt > 1:
            with ThreadPoolExecutor(nt) as ex:
                res = list(ex.map(_count, tasks))
        else:
            res = [_count(t) for t in tasks]
        c_lo = sum(r_[0] for r_ in res)
        c_hi = sum(r_[1] for r_ in res)
        mid = np.concatenate([r_[2] for r_ in res])
        if c_lo + c_hi + mid.size != n or np.isnan(mid).any():
            break                               # NaNs present -> np.median
        if c_lo <= k_lo and k_hi < c_lo + mid.size:
            mid.partition(sorted({k_lo - c_lo, k_hi - c_lo}))
            if k_hi != k_lo:
                pair = np.array([mid[k_lo - c_lo], mid[k_hi - c_lo]], dtype=dt)
            else:
                pair = np.array([mid[k_lo - c_lo]], dtype=dt)
            return np.mean(pair, axis=0)
    return _fallback()


def _channel_planes(img: np.ndarray, n: int = 3) -> list:
    """Contiguous float32 copies of the first n channels of an HWC image."""
    if cv2 is not None and img.ndim == 3 and img.shape[2] == n == 3 and img.dtype == np.float32:
        return [np.ascontiguousarray(p) for p in cv2.split(img)]
    return [np.array(img[..., c], dtype=np.float32) for c in range(n)]


def _stack_planes(planes: list) -> np.ndarray:
    """np.stack(planes, axis=-1) -- cv2.merge is the same copy, ~2x faster."""
    if (cv2 is not None and len(planes) == 3
            and all(p.dtype == np.float32 and p.ndim == 2 for p in planes)):
        return cv2.merge(list(planes))
    return np.stack(planes, axis=-1)


def _upscale_bg(bg_small: np.ndarray, out_shape: tuple[int, int]) -> np.ndarray:
    oh, ow = out_shape
    if cv2 is None:
        ys = (np.linspace(0, bg_small.shape[0] - 1, oh)).astype(int)
        xs = (np.linspace(0, bg_small.shape[1] - 1, ow)).astype(int)
        if bg_small.ndim == 2:
            return bg_small[ys][:, xs]
        return np.stack([bg_small[..., c][ys][:, xs] for c in range(bg_small.shape[2])], axis=-1)
    if bg_small.ndim == 2:
        return cv2.resize(bg_small, (ow, oh), interpolation=cv2.INTER_LANCZOS4).astype(np.float32)
    # Per-channel resize exactly as before; only the stacking changed (no
    # second full-size .astype copy).
    planes = [cv2.resize(bg_small[..., c], (ow, oh), interpolation=cv2.INTER_LANCZOS4)
              .astype(np.float32, copy=False) for c in range(bg_small.shape[2])]
    return _stack_planes(planes)


def _fit_poly_on_small(small: np.ndarray, points: np.ndarray, degree: int, patch_size: int = 15,
                       info: dict | None = None) -> np.ndarray:
    """info: optional dict given the RMS residual of the fit at the sample
    points, per channel (the fitting domain's units)."""
    H, W = small.shape[:2]
    half = patch_size // 2
    pts = np.asarray(points, dtype=np.int32)
    xs = np.clip(pts[:, 0], 0, W - 1)
    ys = np.clip(pts[:, 1], 0, H - 1)

    A = build_poly_terms(xs.astype(np.float32), ys.astype(np.float32), degree).astype(np.float32)

    if small.ndim == 3 and small.shape[2] == 3:
        bg_small = np.zeros_like(small, dtype=np.float32)
        
        # Batch collect samples: (num_samples, 3)
        # We need N samples. z will be list of (3,) arrays
        
        # Pre-allocate Z: (N, 3)
        Z = np.zeros((len(xs), 3), dtype=np.float32)
        
        for k, (x, y) in enumerate(zip(xs, ys)):
            x0, x1 = max(0, x - half), min(W, x + half + 1)
            y0, y1 = max(0, y - half), min(H, y + half + 1)
            # Efficiently compute median for all channels in this patch
            patch = small[y0:y1, x0:x1, :]
            Z[k] = np.median(patch, axis=(0, 1))

        # Solve once: A is (N, terms), Z is (N, 3) -> coeffs is (terms, 3)
        coeffs_all, *_ = np.linalg.lstsq(A, Z, rcond=None)
        if info is not None:
            try:
                res = (A.astype(np.float64) @ coeffs_all.astype(np.float64)) - Z
                info["poly_rms"] = np.sqrt(np.mean(res * res, axis=0)).tolist()
                info["poly_terms"] = int(A.shape[1])
            except Exception:
                pass

        # Evaluate per channel
        for c in range(3):
            # coeffs_all[:, c] gives the terms for channel c
            bg_small[..., c] = evaluate_polynomial(H, W, coeffs_all[:, c].astype(np.float32), degree)
            
        return bg_small
    else:
        z = []
        for x, y in zip(xs, ys):
            x0, x1 = max(0, x - half), min(W, x + half + 1)
            y0, y1 = max(0, y - half), min(H, y + half + 1)
            z.append(np.median(small[y0:y1, x0:x1]))
        z = np.asarray(z, dtype=np.float32)
        coeffs, *_ = np.linalg.lstsq(A, z, rcond=None)
        if info is not None:
            try:
                res = (A.astype(np.float64) @ coeffs.astype(np.float64)) - z
                info["poly_rms"] = [float(np.sqrt(np.mean(res * res)))]
                info["poly_terms"] = int(A.shape[1])
            except Exception:
                pass
        return evaluate_polynomial(H, W, coeffs.astype(np.float32), degree)


def _divide_into_quartiles(image: np.ndarray):
    h, w = image.shape[:2]
    hh, ww = h // 2, w // 2
    return {
        "top_left":     (slice(0, hh),     slice(0, ww),     (0, 0)),
        "top_right":    (slice(0, hh),     slice(ww, w),     (ww, 0)),
        "bottom_left":  (slice(hh, h),     slice(0, ww),     (0, hh)),
        "bottom_right": (slice(hh, h),     slice(ww, w),     (ww, hh)),
    }


def _exclude_bright_regions(gray: np.ndarray, exclusion_fraction: float = 0.5) -> np.ndarray:
    flat = gray.ravel()
    thresh = np.percentile(flat, 100 * (1 - exclusion_fraction))
    return (gray < thresh)


def _to_luminance(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img
    return np.dot(img[..., :3], [0.2989, 0.5870, 0.1140]).astype(np.float32)


def _gradient_descent_to_dim_spot(
    image: np.ndarray,
    x: int,
    y: int,
    max_iter: int = 60,
    patch_size: int = 15,
    exclusion_mask: np.ndarray | None = None,
    max_offset: int | None = None,
    _lum_cache: np.ndarray | None = None,
) -> tuple[int, int]:
    """
    Slide a sample seed downhill in brightness until it lands on the
    locally dimmest reachable patch — a star- and nebula-free spot
    suitable for background sampling.

    Four things the previous one-pixel-step median descent got wrong:

      1. **Star rejection.** The old score was the patch median. Median is
         robust against a few bright pixels but a dense star field or a
         saturated star PSF whose core fills >50% of the patch still drags
         the median up, so the descent stalls on top of the star. New
         score is the 25th percentile of the patch: stars live in the
         upper tail, the lower quartile tracks sky even when the patch
         straddles a bright source, so the score decreases monotonically
         as the patch slides OFF the star.

      2. **Step size.** 1-pixel neighbour steps meant moving even one
         patch-width away took `patch_size` iterations. Two-stage descent
         now: a coarse pass (step = max(2, patch_size // 3), up to 15
         iters) to escape a nearby star glow quickly, then a fine 1-px
         pass (up to max_iter - 15 iters) to settle on the local minimum.

      3. **Exclusion awareness.** The old descent didn't know about the
         user's drawn exclusion polygons — a seed near the edge of a
         masked-out galaxy could still happily descend INTO the galaxy
         along its brightness gradient. Now, if `exclusion_mask` is
         provided (True = sampling allowed; same convention as the rest
         of ABE), the descent will never step onto an excluded pixel.
         A seed that starts inside the excluded region is returned
         unchanged, and the caller's `allowed()` check drops it.

      4. **Bounded travel.** The old descent could wander arbitrarily far
         from the seed. On an image with a smooth background gradient
         (every real sky image has one — that is the WHOLE POINT of ABE)
         every seed slid downhill toward the dim corner, collapsing the
         sampler's intended spatial tiling into a lopsided cluster and
         starving the polynomial fit of coverage on the bright side. The
         new `max_offset` parameter clamps descent travel to a radius
         around the seed; `_generate_sample_points` sets this to half
         the grid-cell size, so each seed can slide OFF a local star
         but cannot drift into another cell's territory.

    `_lum_cache` lets batch callers (notably `_generate_sample_points`)
    pass in `_to_luminance(image)` once instead of re-computing it on
    every seed. Noticeable speedup when num_points is in the hundreds.
    """
    half = patch_size // 2
    lum = _lum_cache if _lum_cache is not None else (
        _to_luminance(image) if image.ndim == 3
        else image.astype(np.float32, copy=False)
    )
    H, W = lum.shape

    sx0, sy0 = int(np.clip(x, 0, W - 1)), int(np.clip(y, 0, H - 1))

    def _in_bounds(px: int, py: int) -> bool:
        return 0 <= px < W and 0 <= py < H

    def _in_radius(px: int, py: int) -> bool:
        if max_offset is None:
            return True
        return abs(px - sx0) <= max_offset and abs(py - sy0) <= max_offset

    def _mask_ok(px: int, py: int) -> bool:
        if exclusion_mask is None:
            return True
        return bool(exclusion_mask[py, px])

    def patch_score(px: int, py: int) -> float:
        x0, x1 = max(0, px - half), min(W, px + half + 1)
        y0, y1 = max(0, py - half), min(H, py + half + 1)
        # 25th-percentile sky estimate: robust to stars/compact sources.
        return float(np.percentile(lum[y0:y1, x0:x1], 25.0))

    cx, cy = sx0, sy0

    # Seed inside the drawn exclusion → return unchanged. The caller's
    # allowed() check treats this as "drop" (see _generate_sample_points).
    if not _mask_ok(cx, cy):
        return cx, cy

    def _descent_pass(step: int, iters: int) -> None:
        """
        One descent pass at a fixed 8-neighbour step size. Mutates cx, cy
        in the enclosing scope. Stops early when no neighbour improves.
        A neighbour is considered only if it is in-bounds, within the
        allowed max_offset radius from the seed, AND outside the
        exclusion mask — so the descent slides AROUND excluded regions
        and never leaves its grid cell.
        """
        nonlocal cx, cy
        for _ in range(iters):
            cur = patch_score(cx, cy)
            best = (cx, cy)
            best_val = cur
            for dy in (-step, 0, step):
                for dx in (-step, 0, step):
                    if dx == 0 and dy == 0:
                        continue
                    nx = cx + dx
                    ny = cy + dy
                    if (not _in_bounds(nx, ny)
                            or not _in_radius(nx, ny)
                            or not _mask_ok(nx, ny)):
                        continue
                    val = patch_score(nx, ny)
                    if val < best_val:
                        best_val = val
                        best = (nx, ny)
            if best == (cx, cy):
                break
            cx, cy = best

    coarse_step = max(2, patch_size // 3)
    coarse_iters = min(15, max(1, max_iter // 2))
    fine_iters = max(5, max_iter - coarse_iters)

    _descent_pass(coarse_step, coarse_iters)   # escape nearby bright features
    _descent_pass(1, fine_iters)               # settle on the local minimum

    return cx, cy


def _patch_p25_scores(lum: np.ndarray, positions, half: int, memo: dict) -> None:
    """
    memo[(x, y)] = float(np.percentile(lum[patch at (x, y)], 25.0)) for every
    position -- the patch_score of _gradient_descent_to_dim_spot.

    Full-size (2*half+1)^2 patches go through ONE np.percentile call along
    axis 1; per row that is the same partition and the same interpolation as
    the single call, so every value is identical. Edge-clipped patches have
    their own sizes and are scored one at a time, as before.
    """
    H, W = lum.shape
    p = 2 * half + 1
    full = []
    for px, py in positions:
        x0, x1 = max(0, px - half), min(W, px + half + 1)
        y0, y1 = max(0, py - half), min(H, py + half + 1)
        if x1 - x0 == p and y1 - y0 == p:
            full.append((px, py))
        else:
            memo[(px, py)] = float(np.percentile(lum[y0:y1, x0:x1], 25.0))
    if not full:
        return
    xs0 = np.fromiter((q[0] - half for q in full), dtype=np.intp, count=len(full))
    ys0 = np.fromiter((q[1] - half for q in full), dtype=np.intp, count=len(full))
    win = np.lib.stride_tricks.sliding_window_view(lum, (p, p))
    patches = win[ys0, xs0].reshape(len(full), p * p)
    vals = np.percentile(patches, 25.0, axis=1, overwrite_input=True)
    for q, v in zip(full, vals.tolist()):
        memo[q] = float(v)


def _descend_seeds_lockstep(
    lum: np.ndarray,
    seeds,
    patch_size: int = 15,
    exclusion_mask: np.ndarray | None = None,
    max_offset: int | None = None,
    max_iter: int = 60,
) -> list[tuple[int, int]]:
    """
    _gradient_descent_to_dim_spot for many seeds at once, with identical
    results: the same two passes, the same neighbour order and the same strict
    `<` tie-break per seed. Only the work is shared -- every patch score is
    computed once (a position's score never changes), and each iteration's new
    scores for all moving seeds are batched into one np.percentile call.
    """
    H, W = lum.shape
    half = patch_size // 2

    def _mask_ok(px: int, py: int) -> bool:
        if exclusion_mask is None:
            return True
        return bool(exclusion_mask[py, px])

    state = []          # [cx, cy, sx0, sy0] per seed
    start_live = []
    for i, (x, y) in enumerate(seeds):
        sx0, sy0 = int(np.clip(x, 0, W - 1)), int(np.clip(y, 0, H - 1))
        state.append([sx0, sy0, sx0, sy0])
        # Seed inside the drawn exclusion -> returned unchanged (the
        # caller's allowed() check drops it), exactly as the single descent.
        if _mask_ok(sx0, sy0):
            start_live.append(i)

    coarse_step = max(2, patch_size // 3)
    coarse_iters = min(15, max(1, max_iter // 2))
    fine_iters = max(5, max_iter - coarse_iters)
    memo: dict = {}

    for step, iters in ((coarse_step, coarse_iters), (1, fine_iters)):
        live = list(start_live)
        for _ in range(iters):
            if not live:
                break
            cands = {}
            need = []
            need_set = set()
            for i in live:
                cx, cy, sx0, sy0 = state[i]
                lst = [(cx, cy)]
                for dy in (-step, 0, step):
                    for dx in (-step, 0, step):
                        if dx == 0 and dy == 0:
                            continue
                        nx = cx + dx
                        ny = cy + dy
                        if not (0 <= nx < W and 0 <= ny < H):
                            continue
                        if max_offset is not None and (abs(nx - sx0) > max_offset
                                                       or abs(ny - sy0) > max_offset):
                            continue
                        if not _mask_ok(nx, ny):
                            continue
                        lst.append((nx, ny))
                cands[i] = lst
                for q in lst:
                    if q not in memo and q not in need_set:
                        need_set.add(q)
                        need.append(q)
            if need:
                _patch_p25_scores(lum, need, half, memo)
            moved = []
            for i in live:
                lst = cands[i]
                best = lst[0]
                best_val = memo[best]
                for q in lst[1:]:
                    val = memo[q]
                    if val < best_val:
                        best_val = val
                        best = q
                if best == lst[0]:
                    continue        # converged for this pass
                state[i][0], state[i][1] = best
                moved.append(i)
            live = moved

    return [(s[0], s[1]) for s in state]


def _generate_sample_points(image, num_points=100, exclusion_mask=None, patch_size=15, rng=None,
                            info: dict | None = None):
    """
    Build a well-tiled set of background sample points for the polynomial
    (and RBF) fit stage.

    The previous sampler walked the four corners + 5 border points + a
    few random picks per image quartile. That left big interior gaps on
    high-aspect fields, over-sampled corners (not where polynomial fits
    need coverage anyway), and the random quartile picks changed run to
    run even with the same seed count.

    The new sampler:

      - **Uniform grid tiling.** The image is divided into an
        aspect-ratio-aware grid sized to hit roughly `num_points` cells
        (wider images get more columns than rows). Each cell contributes
        one seed at its centre, which gives a dense, even coverage —
        exactly what a polynomial fit needs to avoid being pulled around
        by any single bright region.

      - **Exclusion-aware seeding.** A grid cell whose centre falls
        inside the drawn exclusion mask does a short spiral search for
        a valid starting point nearby — a cell straddling the edge of a
        galaxy mask still contributes a point from its sky-side half.
        A cell fully inside the exclusion zone is skipped; nothing in
        that region influences the fit.

      - **Star-robust descent.** Each seed is slid downhill by the
        upgraded `_gradient_descent_to_dim_spot` (lower-percentile score,
        two-stage step size, exclusion-aware). A seed that drops onto a
        star therefore slides off it; a seed near the edge of an
        excluded galaxy slides AWAY from the galaxy, not into it.

      - **Deduplication.** Two adjacent seeds that happen to settle on
        the same dim patch only contribute once, so a crowded local min
        doesn't get oversampled relative to the rest of the frame.

    Returns an (N, 2) int32 array of (x, y) pixel coordinates. Falls back
    to a coarse grid if exclusion is so aggressive nothing survives, so
    the downstream polynomial fit never gets a zero-point input.
    """
    H, W = image.shape[:2]
    border = 10

    # Pre-compute luminance once and share it with every descent call.
    # Avoids an _to_luminance per seed on an RGB input — on a 500 point
    # grid that's hundreds of redundant array allocations.
    lum = (_to_luminance(image) if image.ndim == 3
           else image.astype(np.float32, copy=False))

    def allowed(x: int, y: int) -> bool:
        if exclusion_mask is None:
            return True
        return bool(exclusion_mask[min(max(0, y), H - 1), min(max(0, x), W - 1)])

    # Grid dimensions — aspect-ratio aware so a wide field doesn't get
    # over-sampled vertically. Clamp to at least 2×2 so even a tiny image
    # produces something a polynomial fit can use.
    target = max(4, int(num_points))
    aspect = max(W, 1) / max(H, 1)
    ny = max(2, int(round(np.sqrt(target / max(aspect, 1e-6)))))
    nx = max(2, int(round(ny * aspect)))

    xs = np.linspace(border, W - border - 1, nx, dtype=int)
    ys = np.linspace(border, H - border - 1, ny, dtype=int)

    # Per-seed descent radius: half the cell size (whichever is smaller).
    # This is what keeps the sampler's intended tiling intact even on an
    # image with a strong background gradient — without it, every seed
    # would slide downhill into the dim corner and the fit would starve
    # on the bright side. A seed can still move far enough to escape a
    # local star (patch_size px is a few hops with coarse step), but it
    # cannot leave its own cell.
    cell_w = int((W - 2 * border) / max(nx - 1, 1))
    cell_h = int((H - 2 * border) / max(ny - 1, 1))
    cell_offset = max(patch_size, min(cell_w, cell_h) // 2)

    # Spiral offsets for finding a valid starting point when a cell
    # centre lands inside the exclusion mask. Walks outward in square
    # rings up to ~patch_size/2 — enough to clear a thin mask edge
    # without wandering into the next cell's territory.
    max_ring = max(3, patch_size // 2)
    spiral_offsets: list[tuple[int, int]] = [(0, 0)]
    for r in range(1, max_ring + 1):
        for dx in range(-r, r + 1):
            spiral_offsets.append((dx, -r))
            spiral_offsets.append((dx,  r))
        for dy in range(-r + 1, r):
            spiral_offsets.append((-r, dy))
            spiral_offsets.append(( r, dy))

    seen: set[tuple[int, int]] = set()
    pts: list[tuple[int, int]] = []

    seeds: list[tuple[int, int]] = []
    for sy in ys:
        for sx in xs:
            # Find a valid seed near this cell centre. For cells wholly
            # outside the exclusion, the first offset (0, 0) hits.
            seed = None
            for dx, dy in spiral_offsets:
                px = int(sx) + dx
                py = int(sy) + dy
                if 0 <= px < W and 0 <= py < H and allowed(px, py):
                    seed = (px, py)
                    break
            if seed is None:
                continue   # cell fully inside the exclusion mask
            seeds.append(seed)

    # Star-robust, exclusion-aware, cell-bounded descent of every seed. The
    # exclusion mask is passed through so a seed near a mask edge slides
    # AROUND the excluded region, not into it; the max_offset cap keeps the
    # seed inside its grid cell so the tiling isn't collapsed by a strong
    # background gradient. Same walk as _gradient_descent_to_dim_spot, run
    # for all seeds in lockstep so the patch scores are batched.
    ends = _descend_seeds_lockstep(
        lum, seeds,
        patch_size=patch_size,
        exclusion_mask=exclusion_mask,
        max_offset=cell_offset,
    )

    for nx_, ny_ in ends:
        # Belt-and-suspenders: the descent should never return an
        # excluded pixel, but if a future refactor regresses that or
        # the seed itself started inside the mask, drop the point.
        if not allowed(nx_, ny_):
            continue

        key = (int(nx_), int(ny_))
        if key in seen:
            continue
        seen.add(key)
        pts.append(key)

    if info is not None:
        # grid cells, cells wholly inside the exclusion (no seed), seeds that
        # settled on a point another seed already took
        info.update(cells=int(nx * ny), excluded=int(nx * ny - len(seeds)),
                    merged=int(len(seeds) - len(pts)), fallback=(len(pts) == 0))

    if len(pts) == 0:
        # Fallback: coarse exclusion-respecting grid. Keeps the function
        # from ever returning zero points, which would break the polyfit
        # downstream.
        g = int(np.sqrt(max(9, num_points)))
        xs_f = np.linspace(border, W - border - 1, g, dtype=int)
        ys_f = np.linspace(border, H - border - 1, g, dtype=int)
        pts = [(int(x), int(y)) for y in ys_f for x in xs_f if allowed(int(x), int(y))]
        if len(pts) == 0:
            # Last resort — ignore exclusion so the caller gets SOMETHING.
            # This only trips if the entire image is masked out.
            pts = [(int(x), int(y)) for y in ys_f for x in xs_f]

    return np.asarray(pts, dtype=np.int32)

def _fit_rbf_on_small(small: np.ndarray, points: np.ndarray, smooth: float = 0.1, patch_size: int = 15,
                      info: dict | None = None) -> np.ndarray:
    """
    RBF background fit using scipy.interpolate.RBFInterpolator (scipy 1.7+).
    Replaces the deprecated scipy.interpolate.Rbf.
    Runs in float32 throughout — sufficient precision for smooth gradient fitting.
    Hard-capped at 1MP to prevent OOM regardless of downsample factor.
    info: optional dict given the RMS residual at the sample points per
    channel ("rbf_rms") -- the smoothing lets the surface miss them.
    """
    rms = [None, None, None]

    def _note_rms(c, interp, z):
        if info is None:
            return
        try:
            d = np.asarray(interp(sample_coords), dtype=np.float64).reshape(-1) - z
            rms[c] = float(np.sqrt(np.mean(d * d)))
        except Exception:
            pass

    H, W = small.shape[:2]
    half = patch_size // 2

    # Hard cap: reduce further for RBF only if still too large
    MAX_RBF_PIXELS = 1_000_000
    rbf_scale = 1
    if H * W > MAX_RBF_PIXELS:
        rbf_scale = int(np.ceil(np.sqrt(H * W / MAX_RBF_PIXELS)))
        if cv2 is not None:
            small_rbf = cv2.resize(
                small,
                (max(1, W // rbf_scale), max(1, H // rbf_scale)),
                interpolation=cv2.INTER_AREA
            ).astype(np.float32, copy=False)
        else:
            small_rbf = small[::rbf_scale, ::rbf_scale].astype(np.float32, copy=False)
    else:
        small_rbf = small.astype(np.float32, copy=False)

    H_r, W_r = small_rbf.shape[:2]

    pts = np.asarray(points, dtype=np.int32)
    xs = np.clip(np.round(pts[:, 0] / rbf_scale), 0, W_r - 1).astype(np.float32)
    ys = np.clip(np.round(pts[:, 1] / rbf_scale), 0, H_r - 1).astype(np.float32)

    # RBFInterpolator expects (N, 2) array of (y, x) coordinates
    sample_coords = np.column_stack([ys, xs])  # (N, 2) float32

    # Query grid: (H_r * W_r, 2)
    grid_y, grid_x = np.mgrid[0:H_r, 0:W_r]
    query_coords = np.column_stack([
        grid_y.ravel().astype(np.float32),
        grid_x.ravel().astype(np.float32)
    ])

    def _median_patch(arr2d, x, y):
        x0, x1 = max(0, int(x) - half), min(W_r, int(x) + half + 1)
        y0, y1 = max(0, int(y) - half), min(H_r, int(y) + half + 1)
        return float(np.median(arr2d[y0:y1, x0:x1]))

    if small_rbf.ndim == 3 and small_rbf.shape[2] == 3:
        bg_r = np.zeros((H_r, W_r, 3), dtype=np.float32)

        def _fit_channel(c):
            z = np.array(
                [_median_patch(small_rbf[..., c], x, y) for x, y in zip(xs, ys)],
                dtype=np.float32
            )
            interp = RBFInterpolator(
                sample_coords, z,
                kernel='multiquadric',
                smoothing=float(smooth) * len(z),  # RBFInterpolator smoothing scales with N
                epsilon=1.0
            )
            _note_rms(c, interp, z)
            return interp(query_coords).reshape(H_r, W_r).astype(np.float32)

        # A mono image comes in stacked three times: identical channels give
        # identical fits, so one fit is copied.
        if (np.array_equal(small_rbf[..., 0], small_rbf[..., 1])
                and np.array_equal(small_rbf[..., 0], small_rbf[..., 2])):
            plane = _fit_channel(0)
            for c in range(3):
                bg_r[..., c] = plane
            rms[1] = rms[2] = rms[0]
        else:
            # One fit with three columns. The channels share the sample points,
            # kernel, epsilon and smoothing (it scales with the point count),
            # so this solves the same system for three right-hand sides and
            # builds the kernel matrix once instead of three times.
            #
            # It used to be three single-channel fits on three threads: three
            # BLAS calls in flight at once, the only BLAS work ADBE and SRGC
            # (which runs abe_run) do concurrently. On macOS, where numpy's
            # BLAS is Accelerate, a user's M1 and M3 Ultra runs came back with
            # a red or blue line across the image about half the time: a run
            # of one channel's background grid gone wrong, then upscaled. Those
            # concurrent calls are the suspected cause, not a proven one; it
            # never showed on Windows or on Frank's Mac (2026-12-08).
            Z = np.stack(
                [np.array([_median_patch(small_rbf[..., c], x, y) for x, y in zip(xs, ys)],
                          dtype=np.float32) for c in range(3)],
                axis=1)
            interp = RBFInterpolator(
                sample_coords, Z,
                kernel='multiquadric',
                smoothing=float(smooth) * len(Z),
                epsilon=1.0
            )
            if info is not None:
                try:
                    d = np.asarray(interp(sample_coords), dtype=np.float64) - Z
                    rms[:] = [float(v) for v in np.sqrt(np.mean(d * d, axis=0))]
                except Exception:
                    pass
            vals = interp(query_coords)
            for c in range(3):
                bg_r[..., c] = vals[:, c].reshape(H_r, W_r)
            del vals
        if info is not None and all(v is not None for v in rms):
            info["rbf_rms"] = list(rms)
        return _upscale_bg(bg_r, (H, W)) if rbf_scale > 1 else bg_r
    else:
        z = np.array(
            [_median_patch(small_rbf, x, y) for x, y in zip(xs, ys)],
            dtype=np.float32
        )
        interp = RBFInterpolator(
            sample_coords, z,
            kernel='multiquadric',
            smoothing=float(smooth) * len(z),
            epsilon=1.0
        )
        _note_rms(0, interp, z)
        if info is not None and rms[0] is not None:
            info["rbf_rms"] = [rms[0]]
        bg_r = interp(query_coords).reshape(H_r, W_r).astype(np.float32)
        return _upscale_bg(bg_r, (H, W)) if rbf_scale > 1 else bg_r

def _stretch_plane(p: np.ndarray, target_median: float):
    """One channel of the legacy unlinked stretch, in place on a contiguous
    float32 plane (the per-channel body of the original loop, verbatim)."""
    m0 = float(np.min(p))
    p -= m0
    med = float(_median_exact(p))
    if med != 0.0:
        num = (med - 1.0) * target_median * p
        den = (med * (target_median + p - 1.0) - target_median * p)
        den = np.where(den == 0.0, 1e-6, den)
        np.divide(num, den, out=p)
    return p, m0, med


def _unstretch_plane(p: np.ndarray, m0: float, orig_med: float) -> np.ndarray:
    """One channel of the legacy unstretch, in place on a contiguous plane."""
    ch_med = float(_median_exact(p))
    orig_med = float(orig_med)
    if ch_med != 0.0 and orig_med != 0.0:
        num = (ch_med - 1.0) * orig_med * p
        den = (ch_med * (orig_med + p - 1.0) - orig_med * p)
        den = np.where(den == 0.0, 1e-6, den)
        np.divide(num, den, out=p)
    p += float(m0)
    return p


def _legacy_stretch_unlinked(image: np.ndarray, _channels_identical: bool = False):
    """
    Unlinked midtone stretch used for background FITTING only.

    Each channel is processed as a contiguous plane (strided per-channel
    arithmetic on an HWC array was most of the cost), the three channels in
    parallel threads. `_channels_identical` lets abe_run say "this is a mono
    image stacked three times": channel 0 is then computed once and copied,
    which is exactly what three identical computations would give.
    """
    was_single = False
    img = image
    if img.ndim == 2 or (img.ndim == 3 and img.shape[2] == 1):
        was_single = True
        img = img[..., 0] if img.ndim == 3 else img
        planes = [np.array(img, dtype=np.float32, copy=True)]
    elif _channels_identical:
        planes = [np.array(img[..., 0], dtype=np.float32, copy=True)]
    else:
        planes = _channel_planes(img, 3)
    target_median = 0.25

    if len(planes) == 1:
        results = [_stretch_plane(planes[0], target_median)] * 3
    else:
        with ThreadPoolExecutor(_abe_threads(3)) as ex:
            results = list(ex.map(lambda p: _stretch_plane(p, target_median), planes))

    ch_mins: list[float] = [r[1] for r in results]
    ch_meds: list[float] = [r[2] for r in results]
    out = _stack_planes([r[0] for r in results])
    if img.ndim == 3 and img.shape[2] > 3:
        # Extra channels (never used by abe_run) pass through as before.
        out = np.concatenate([out, img[..., 3:].astype(np.float32)], axis=-1)

    # *** NO np.clip here — bright stars legitimately exceed 1.0 in stretch domain ***
    return out, {"mins": ch_mins, "meds": ch_meds, "was_single": was_single}


def _legacy_unstretch_unlinked(image: np.ndarray, state: dict):
    mins = state["mins"]; meds = state["meds"]; was_single = state["was_single"]
    img = np.asarray(image)

    if was_single:
        # Only channel 0 is returned; the other two were never used.
        base = img if img.ndim == 2 else img[..., 0]
        return _unstretch_plane(np.array(base, dtype=np.float32, copy=True), mins[0], meds[0])

    # Contiguous float32 planes; a 2-D / single-channel input stands for
    # three identical channels.
    if img.ndim == 2 or (img.ndim == 3 and img.shape[2] == 1):
        base = img if img.ndim == 2 else img[..., 0]
        planes = [np.array(base, dtype=np.float32, copy=True) for _ in range(3)]
    else:
        planes = _channel_planes(img, 3)

    if (mins[0] == mins[1] == mins[2] and meds[0] == meds[1] == meds[2]
            and np.array_equal(planes[0], planes[1]) and np.array_equal(planes[0], planes[2])):
        # Mono stacked x3: identical inputs give identical outputs -> once.
        p0 = _unstretch_plane(planes[0], mins[0], meds[0])
        planes = [p0, p0, p0]
    else:
        with ThreadPoolExecutor(_abe_threads(3)) as ex:
            planes = list(ex.map(lambda c: _unstretch_plane(planes[c], mins[c], meds[c]), range(3)))
    out = _stack_planes(planes)
    if img.ndim == 3 and img.shape[2] > 3:
        out = np.concatenate([out, img[..., 3:].astype(np.float32)], axis=-1)

    # *** NO np.clip here — let abe_run do the single final rescale ***
    return out

def _anchor_median_linear_rescale(img: np.ndarray, pivot: float, eps: float = 1e-8,
                                  *, _inplace: bool = False, info: dict | None = None) -> np.ndarray:
    """
    Clip-free range normalization anchored at the median (pivot).
    Step 1: lift negatives (shift so min == 0, pivot adjusts accordingly).
    Step 2: compress ceiling if max > 1.0, keeping pivot fixed.
    No hard clipping — all data is preserved via linear mapping.

    `_inplace=True` (abe_run's own scratch arrays) works on `img` itself when
    it is already float32, skipping two full-size copies; values are identical.
    """
    if _inplace and isinstance(img, np.ndarray) and img.dtype == np.float32:
        out = img
    else:
        out = np.asarray(img, dtype=np.float32).copy()

    # Step 1: lift negatives
    mn = float(np.nanmin(out))
    if mn < 0.0:
        out -= mn
        pivot = float(pivot) - mn
    if info is not None:
        info["lift"] = -mn if mn < 0.0 else 0.0

    # Step 2: compress ceiling only if needed
    mx = float(np.nanmax(out))
    if not np.isfinite(mx) or mx <= 1.0:
        return out

    p = float(pivot) if np.isfinite(pivot) else 0.0
    denom = max(mx - p, eps)
    a = (1.0 - p) / denom
    if info is not None:
        info.update(compress=a, compress_pivot=p, compress_max=mx)
    # out = p + (out - p) * a, without two full-size temporaries (operand
    # order kept, so even NaN payloads match the expression above)
    np.subtract(out, p, out=out)
    np.multiply(out, a, out=out)
    np.add(p, out, out=out)

    return out.astype(np.float32, copy=False)

def _build_nodata_mask(img: np.ndarray,
                       pad_px: int = 4,
                       zero_tol: float = 1e-6) -> np.ndarray | None:
    """
    Detect "no-data" border pixels that come from registered / rotated frames
    (black triangular wedges after a warp, zero-fill border from cv2.warpAffine
    with BORDER_CONSTANT=0, etc.) and from NaN/inf anywhere in the frame.

    Returned mask follows the ABE sampling convention:
        True  = sample this pixel (good)
        False = DO NOT sample (no-data / infinite)

    `pad_px` dilates the no-data region slightly so the sampler also skips
    the few-pixel resampling fringe at the border where values are still
    "real" but photometrically unreliable (Lanczos ringing, bilinear
    half-pixels of zero bleeding into the first row of real sky). Dropping
    those keeps the polynomial fit from being tugged toward 0 along the
    wedge edge.

    Returns None if there are no no-data pixels at all — lets the caller
    cheap-check and skip the OR work.
    """
    if img is None:
        return None
    a = np.asarray(img)
    if a.ndim == 3:
        # No-data = all channels at/below tol, OR any channel non-finite.
        # ANY-non-finite is stricter than ALL on purpose: if even one
        # channel is NaN there, we don't want the sampler landing on it.
        zero_all = np.all(np.abs(a) <= zero_tol, axis=2)
        nonfinite_any = np.any(~np.isfinite(a), axis=2)
        nodata = zero_all | nonfinite_any
    else:
        nodata = (np.abs(a) <= zero_tol) | ~np.isfinite(a)
    if not nodata.any():
        return None
    if pad_px > 0 and cv2 is not None:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                      (2 * pad_px + 1, 2 * pad_px + 1))
        nodata = cv2.dilate(nodata.astype(np.uint8), k).astype(bool)
    # Convert "nodata" to the sampling mask (True = sample).
    return ~nodata


def abe_run(
    image: np.ndarray,
    degree: int = 2,
    num_samples: int = 100,
    downsample: int = 4,
    patch_size: int = 15,
    use_rbf: bool = True,
    rbf_smooth: float = 0.1,
    exclusion_mask: np.ndarray | None = None,
    return_background: bool = True,
    progress_cb=None,
    legacy_prestretch: bool = True,
    manual_points: np.ndarray | None = None,
    rng=None,
    correction_mode: str = "subtract",
    ignore_nodata: bool = False,
    nodata_pad_px: int = 4,
    info: dict | None = None,
) -> tuple[np.ndarray, np.ndarray] | np.ndarray:
    """
    ABE core.

    `info`: optional dict filled with the numbers the run used (sample
    counts, fit residuals, the median shift and range rescale), for the
    process console. Filling it costs no extra pass over the image.

    `ignore_nodata` (default False for back-compat): when True, auto-detect
    zero-valued or non-finite border pixels and treat them as excluded
    sample sites. Essential for images coming out of star alignment or
    reprojection, where the rotated frame leaves black wedges at the
    corners — otherwise the polynomial fit tries to interpolate the frame
    down to 0.0 along those wedges and drags the real sky with it. The
    detected mask is OR-ed into whatever `exclusion_mask` the caller
    passed. `nodata_pad_px` dilates the no-data region to also drop the
    few-pixel resampling fringe at the wedge edge.
    """
    if image is None:
        raise ValueError("ABE: image is None")

    img_src = np.asarray(image).astype(np.float32, copy=False)
    mono = (img_src.ndim == 2) or (img_src.ndim == 3 and img_src.shape[2] == 1)

    # Max over the finite pixels. A finite np.max means no NaN and no +inf,
    # and -inf cannot be the max, so it IS the max over the finite pixels --
    # no full-size mask and boolean copy needed in the usual all-finite case.
    _mx = np.max(img_src) if img_src.size else np.float32(np.nan)
    if np.isfinite(_mx):
        work_scale = float(_mx)
    else:
        finite_mask = np.isfinite(img_src)
        work_scale = float(np.max(img_src[finite_mask])) if np.any(finite_mask) else 1.0
        del finite_mask
    if not np.isfinite(work_scale) or work_scale <= 0.0:
        work_scale = 1.0

    img_src_work = img_src / work_scale if work_scale > 1.0 else img_src
    img_rgb = img_src_work if (img_src_work.ndim == 3 and img_src_work.shape[2] == 3) else np.stack(
        [img_src_work.squeeze()] * 3, axis=-1
    )

    # Auto no-data detection. Built on img_rgb (not img_src) so a mono input
    # that we just stacked up to 3 channels is still handled correctly. Done
    # before any stretching so a legacy_prestretch mapping NaN→huge doesn't
    # hide the no-data wedge. Then OR into any user-supplied exclusion mask.
    if ignore_nodata:
        if progress_cb: progress_cb(_tr("Detecting no-data border/wedge…"))
        auto_mask = _build_nodata_mask(img_rgb, pad_px=int(nodata_pad_px))
        if auto_mask is not None:
            if exclusion_mask is None:
                exclusion_mask = auto_mask
            else:
                try:
                    ex = np.asarray(exclusion_mask, dtype=bool)
                    if ex.shape[:2] == auto_mask.shape[:2]:
                        exclusion_mask = ex & auto_mask
                    else:
                        # Shape mismatch — can't merge safely; keep the user's.
                        if progress_cb:
                            progress_cb(_tr("No-data mask shape differs from "
                                        "user exclusion; keeping user mask."))
                except Exception:
                    pass

    # --- Stretch for background FITTING only ---
    stretch_state = None
    img_rgb_stretched = img_rgb
    if legacy_prestretch:
        img_rgb_stretched, stretch_state = _legacy_stretch_unlinked(
            img_rgb, _channels_identical=(mono and img_rgb is not img_src_work))

    # A fit grid narrower than two sample patches leaves too few points for the
    # polynomial (96x128 at downsample 4 kept 7 points for 6 terms), and the
    # background overshoots. Use the largest downsample that keeps two patches.
    downsample_requested = int(downsample)
    downsample = max(1, min(int(downsample), min(img_rgb_stretched.shape[:2]) // (2 * int(patch_size))))

    orig_med = float(_median_exact(img_rgb_stretched))
    if info is not None:
        info.update(downsample_requested=downsample_requested)
        info.update(mono=bool(mono), work_scale=float(work_scale), degree=int(degree),
                    use_rbf=bool(use_rbf), rbf_smooth=float(rbf_smooth),
                    downsample=int(downsample), patch_size=int(patch_size),
                    num_samples=int(num_samples), correction_mode=str(correction_mode),
                    prestretch=bool(legacy_prestretch and stretch_state is not None),
                    excluded=exclusion_mask is not None)
        if stretch_state is not None:
            info["stretch_mins"] = [float(v) for v in stretch_state["mins"]]
            info["stretch_meds"] = [float(v) for v in stretch_state["meds"]]

    if progress_cb: progress_cb(_tr("Downsampling image…"))
    small = _downsample_area(img_rgb_stretched, downsample)
    mask_small = None
    if exclusion_mask is not None:
        if progress_cb: progress_cb(_tr("Downsampling exclusion mask…"))
        mask_small = _downsample_area(exclusion_mask.astype(np.float32), downsample) >= 0.5
    manual_small = None
    if manual_points is not None:
        mp = np.asarray(manual_points, dtype=np.int32)
        if mp.ndim == 2 and mp.shape[1] == 2 and len(mp) > 0:
            manual_small = _scale_points_to_small(mp, img_rgb.shape[:2], small.shape[:2])
            if mask_small is not None and len(manual_small) > 0:
                keep = []
                Hs, Ws = mask_small.shape[:2]
                for x, y in manual_small:
                    xx = int(np.clip(x, 0, Ws - 1))
                    yy = int(np.clip(y, 0, Hs - 1))
                    if bool(mask_small[yy, xx]):
                        keep.append((xx, yy))
                manual_small = np.asarray(keep, dtype=np.int32) if keep else np.zeros((0, 2), dtype=np.int32)

    # --- Polynomial stage ---
    if degree <= 0:
        if progress_cb: progress_cb(_tr("Degree 0: skipping polynomial stage…"))
        bg_poly_stretched = np.zeros_like(img_rgb_stretched, dtype=np.float32)
    else:
        if progress_cb: progress_cb(_tr("Sampling points (poly stage)…"))
        _samp = {} if info is not None else None
        if manual_small is not None and len(manual_small) > 0:
            pts = manual_small
        else:
            pts = _generate_sample_points(
                small,
                num_points=num_samples,
                exclusion_mask=mask_small,
                patch_size=patch_size,
                rng=rng,
                info=_samp,
            )
        if info is not None:
            info["poly_points"] = int(len(pts))
            info["poly_manual"] = pts is manual_small
            if manual_points is not None:
                info["manual_given"] = int(len(np.asarray(manual_points).reshape(-1, 2)))
            info["poly_sampler"] = _samp
        if progress_cb: progress_cb(_tr("Fitting polynomial (degree {0})…").format(degree))
        bg_poly_small = _fit_poly_on_small(small, pts, degree=degree, patch_size=patch_size,
                                           info=info)
        if progress_cb: progress_cb(_tr("Upscaling polynomial background…"))
        bg_poly_stretched = _upscale_bg(bg_poly_small, img_rgb_stretched.shape[:2])

    # --- RBF stage ---
    if use_rbf:
        # RBF refines on the poly-subtracted stretched image
        if degree > 0:
            after_poly_stretched = img_rgb_stretched - bg_poly_stretched
            med_after = float(_median_exact(after_poly_stretched))
            after_poly_stretched += (orig_med - med_after)
            after_poly_stretched = _anchor_median_linear_rescale(
                after_poly_stretched, orig_med, _inplace=True)
        else:
            after_poly_stretched = img_rgb_stretched.copy()

        if progress_cb: progress_cb(_tr("Downsampling for RBF stage…"))
        small_rbf = _downsample_area(after_poly_stretched, downsample)

        if progress_cb: progress_cb(_tr("Sampling points (RBF stage)…"))
        if manual_points is not None and len(manual_points) > 0:
            pts_rbf = _scale_points_to_small(
                np.asarray(manual_points, dtype=np.int32),
                img_rgb.shape[:2],
                small_rbf.shape[:2],
            )
            if mask_small is not None and len(pts_rbf) > 0:
                keep = []
                Hs, Ws = small_rbf.shape[:2]
                mask_rbf = mask_small if mask_small.shape[:2] == small_rbf.shape[:2] else \
                    _downsample_area(exclusion_mask.astype(np.float32), downsample) >= 0.5
                for x, y in pts_rbf:
                    xx = int(np.clip(x, 0, Ws - 1))
                    yy = int(np.clip(y, 0, Hs - 1))
                    if bool(mask_rbf[yy, xx]):
                        keep.append((xx, yy))
                pts_rbf = np.asarray(keep, dtype=np.int32) if keep else np.zeros((0, 2), dtype=np.int32)
        else:
            pts_rbf = _generate_sample_points(
                small_rbf,
                num_points=num_samples,
                exclusion_mask=mask_small,
                patch_size=patch_size,
                rng=rng,
            )
        if info is not None:
            info["rbf_points"] = int(len(pts_rbf))

        if progress_cb: progress_cb(_tr("Fitting RBF (smooth={0:.3f})…").format(rbf_smooth))
        bg_rbf_small = _fit_rbf_on_small(small_rbf, pts_rbf, smooth=rbf_smooth, patch_size=patch_size,
                                         info=info)
        if progress_cb: progress_cb(_tr("Upscaling RBF background…"))
        bg_rbf_stretched = _upscale_bg(bg_rbf_small, img_rgb_stretched.shape[:2])

        # Total background in stretched space
        total_bg_stretched = (bg_poly_stretched + bg_rbf_stretched).astype(np.float32, copy=False)
        del bg_rbf_stretched, after_poly_stretched
    else:
        total_bg_stretched = bg_poly_stretched.astype(np.float32)

    # ---------------------------------------------------------------
    # KEY FIX: unstretch the background BEFORE subtracting,
    # then subtract in linear space from the original linear image.
    # This preserves star colors and all linear photometric relationships.
    # ---------------------------------------------------------------
    if legacy_prestretch and stretch_state is not None:
        if progress_cb: progress_cb(_tr("Unstretching background to linear domain…"))
        total_bg_linear = _legacy_unstretch_unlinked(total_bg_stretched, stretch_state)
        total_bg_linear = total_bg_linear.astype(np.float32, copy=False)
    else:
        total_bg_linear = total_bg_stretched

    del img_rgb_stretched, bg_poly_stretched
    if progress_cb: progress_cb(_tr("Applying background correction in linear space…"))
    # median(img_rgb) was computed twice (three times in divide mode); it is
    # one value, so compute it once.
    img_rgb_med = float(_median_exact(img_rgb))
    if correction_mode == "divide":
        # Normalize background to 1.0 at its median so division is stable
        bg_med = float(_median_exact(total_bg_linear))
        bg_med = bg_med if bg_med > 1e-8 else 1e-8
        bg_norm = total_bg_linear / bg_med
        bg_norm = np.where(bg_norm < 1e-8, 1e-8, bg_norm)
        corrected = img_rgb / bg_norm
        del bg_norm
        # Re-center to original median
        orig_linear_med = img_rgb_med
        corr_med = float(_median_exact(corrected))
        if corr_med > 1e-8:
            corrected *= (orig_linear_med / corr_med)
        if info is not None:
            info.update(bg_median=bg_med, rescale=(orig_linear_med / corr_med
                                                   if corr_med > 1e-8 else 1.0))
    else:
        corrected = img_rgb - total_bg_linear
        orig_linear_med = img_rgb_med
        corr_med = float(_median_exact(corrected))
        corrected += (orig_linear_med - corr_med)
        if info is not None:
            info["offset"] = orig_linear_med - corr_med
    if info is not None:
        info["median"] = img_rgb_med

    corrected = _anchor_median_linear_rescale(corrected, img_rgb_med, _inplace=True, info=info)
    corrected = corrected.astype(np.float32, copy=False)
    total_bg_linear = total_bg_linear.astype(np.float32, copy=False)

    # Restore original input scale
    if work_scale > 1.0:
        corrected *= work_scale
        total_bg_linear = total_bg_linear * work_scale

    # Squeeze mono back to 2D (a contiguous copy, so the 3-channel buffer
    # is not kept alive behind a strided view)
    if mono:
        if corrected.ndim == 3:
            corrected = np.ascontiguousarray(corrected[..., 0])
        if total_bg_linear.ndim == 3:
            total_bg_linear = np.ascontiguousarray(total_bg_linear[..., 0])

    if progress_cb: progress_cb(_tr("Ready"))
    if return_background:
        return corrected.astype(np.float32, copy=False), total_bg_linear.astype(np.float32, copy=False)
    return corrected.astype(np.float32, copy=False)
