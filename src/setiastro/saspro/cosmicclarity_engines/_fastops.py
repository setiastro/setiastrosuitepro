# src/setiastro/saspro/cosmicclarity_engines/_fastops.py
# SetiAstro Suite Pro -- faster, bit-identical forms of full-frame numpy steps
# the Cosmic Clarity engines repeat on every run, and the tile-overlap floor
# their stitches share.
#
# Copyright (c) 2026 Franklin Marek / SetiAstro

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

_POOL: ThreadPoolExecutor | None = None


def _pool() -> ThreadPoolExecutor:
    global _POOL
    if _POOL is None:
        _POOL = ThreadPoolExecutor(max_workers=3, thread_name_prefix="cc-median")
    return _POOL


def _median_of_channel(a: np.ndarray, c: int):
    # its own copy, so the selection may reorder it instead of copying it again
    return np.median(np.array(a[..., c], order="C"), overwrite_input=True)


def for_rows(fn, height: int, rows: int = 256) -> None:
    """
    fn(row slice) for every band of rows, on up to 8 threads. For per-pixel
    steps on a whole frame: the temporaries are band-sized, not frame-sized,
    and the values are those of one call over all the rows.
    """
    bands = [slice(y, min(y + rows, height)) for y in range(0, height, rows)]
    n = min(8, os.cpu_count() or 1, len(bands))
    if n <= 1:
        for s in bands:
            fn(s)
        return
    with ThreadPoolExecutor(n) as ex:
        for _ in ex.map(fn, bands):         # re-raises a band's exception
            pass


def clip01(a: np.ndarray) -> np.ndarray:
    """np.clip(a, 0, 1), or a itself (no copy: read only) when it is in range."""
    if a.size and float(a.min()) >= 0.0 and float(a.max()) <= 1.0:
        return a
    return np.clip(a, 0.0, 1.0)


def median_above_min(x: np.ndarray) -> float:
    """float(np.median(x - float(np.min(x)))) with one temporary copy, not two."""
    return float(np.median(x - float(np.min(x)), overwrite_input=True))


def channel_medians(img) -> np.ndarray:
    """
    np.median(img, axis=(0, 1)) for an H x W x C image, same values, ~4x faster.

    For the two-axis form numpy first copies the whole frame into channel-major
    order (on a 12 MP RGB frame that copy is most of the 0.9 s), then selects.
    Here each channel is copied on its own and the three selections run at
    once: np.partition releases the GIL. Same selection, same float32 mean of
    the two middle values, so the results are identical, NaN included.
    """
    a = np.asarray(img)
    if a.ndim != 3 or a.shape[2] < 2:
        return np.median(a, axis=(0, 1))
    meds = list(_pool().map(lambda c: _median_of_channel(a, c), range(a.shape[2])))
    return np.array(meds)


def fill_batch(arr: np.ndarray, batch_size: int, total: int) -> np.ndarray:
    """
    Pad a short last batch up to batch_size with copies of its last tile, when
    the run has more than one batch. Callers drop the extra outputs.

    Under fp16 autocast cuDNN compiles kernels for every new input shape it
    meets: ~3.5 s apiece on an RTX 3070 Ti, paid again in every session. The
    short last batch was always a new shape. A tile's fp16 output does shift
    with the batch it rides in (up to ~5e-4 on a 0..1 scale, measured), which
    every batch already does today.
    """
    n = int(arr.shape[0])
    if n == 0 or n >= batch_size or total <= batch_size:
        return arr
    return np.concatenate([arr, np.repeat(arr[-1:], batch_size - n, axis=0)], axis=0)


def pad_constant(image: np.ndarray, border_size: int, values) -> np.ndarray:
    """
    np.pad(..., mode="constant") of each channel with its own value, then
    np.stack -- as one allocation and one copy instead of a padded copy per
    channel plus a stacked copy of those. values: one per channel (a scalar
    for a 2-D image). Output dtype is image.dtype, as np.pad's is.
    """
    image = np.asarray(image)
    b = int(border_size)
    H, W = image.shape[:2]
    out = np.empty((H + 2 * b, W + 2 * b) + image.shape[2:], dtype=image.dtype)
    if image.ndim == 2:
        out[...] = values
    else:
        for c, v in enumerate(values):
            out[..., c] = v
    out[b:b + H, b:b + W, ...] = image
    return out


# Sharpen and Denoise stitch only each tile's interior: they drop STITCH_BORDER
# pixels on every side, where a net's output is least reliable.
STITCH_BORDER = 16


def seam_safe_overlap(chunk_size: int, overlap: int, border: int = STITCH_BORDER) -> int:
    """
    The tile overlap raised to at least 2 * border, and kept below the tile.

    With less overlap, the interiors of two neighbouring tiles leave a strip
    that no tile covers, and the stitch leaves it at 0: a black grid along
    every seam. The Overlap setting's 0, 5 and 10 % choices give under 32 px
    at a 256 px tile. So did the aberration-correction pass at Chunk 512 /
    10 %, which re-tiled to 256 px with a 26 px overlap (2026-12-07).
    """
    chunk_size = int(chunk_size)
    return max(0, min(chunk_size - 1, max(int(overlap), 2 * int(border))))
