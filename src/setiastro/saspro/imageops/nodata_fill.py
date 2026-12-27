# src/setiastro/saspro/imageops/nodata_fill.py
# Copyright (c) Franklin Marek / SetiAstro (www.setiastro.com). GPLv3.
"""
Fill the no-data patches of an image that are closed in by data.

Why: a survey mosaic has no data where every input pixel was thrown out. In a
Roman Space Telescope coadd that is the middle of each saturated star and each
dead pixel: the file holds NaN there (weight 0), SASpro's loader makes it 0.0 =
no-data, and the star shows a black dot in its middle.

What is filled: patches of no-data (exactly 0.0, or not a number) that are closed
in by data on every side and no larger than MAX_PATCH_PX across. The empty area
around the mosaic reaches the edge of the image and is never touched, so 0.0 stays
no-data there. Larger closed patches are gaps in the mosaic, not star cores, and
stay empty too.

How: the PixelClip routine, the method the JWST and Roman imaging teams use:

    PixelClip.js v1.1
    2022 Joseph DePasquale - STScI
    Adapted from Copyright (C) 2019 Gerrit Barrere
    GNU General Public License, version 3.

The scan runs top down and left to right. Each empty pixel becomes the mean of its
3x3 neighbours that hold a value, and a pixel already filled counts as a value for
the next one. The PixInsight script picks its pixels by a threshold (below 0.0001)
and so also fills the empty area around the mosaic; here the pixels are the
no-data patches described above, and real negative pixels are left alone. For the
same set of pixels the values are the same.

This is for an image opened to look at and process (DocManager.open_path). It is
NOT called by load_image: stacking reads through load_image and must see no-data
as no-data, so that another visit's real pixel fills a dead pixel.
"""
from __future__ import annotations

import cv2
import numpy as np

# Closed patches wider or taller than this stay empty. The saturated cores in
# Roman F213 coadds are up to about 20 px across; this leaves room for stars some
# five magnitudes brighter.
MAX_PATCH_PX = 100


def closed_nodata(plane: np.ndarray, max_px: int = MAX_PATCH_PX):
    """The no-data pixels of one plane that sit in patches closed in by data.

    Returns (mask or None, patches taken, larger closed patches left). Patches are
    joined through all eight neighbours, the same neighbours the fill reads, so a
    pixel of a closed patch never has an empty neighbour outside its own patch.
    """
    nodata = (plane == 0) | ~np.isfinite(plane)
    if not nodata.any() or nodata.all():
        return None, 0, 0
    n, labels, stats, _ = cv2.connectedComponentsWithStats(nodata.astype(np.uint8), connectivity=8)
    H, W = plane.shape
    x, y, w, h = stats[:, 0], stats[:, 1], stats[:, 2], stats[:, 3]
    closed = (x > 0) & (y > 0) & (x + w < W) & (y + h < H)
    closed[0] = False                                   # label 0 is the data
    take = closed & (w <= max_px) & (h <= max_px)
    left = int(np.count_nonzero(closed & ~take))
    if not take.any():
        return None, 0, left
    return take[labels], int(np.count_nonzero(take)), left


def _fill_plane(plane: np.ndarray, mask: np.ndarray) -> int:
    """PixelClip's scan over the pixels of `mask`, in place (`mask` is used up).
    Returns the number of pixels filled."""
    empty = mask
    ys, xs = np.nonzero(mask)                           # row by row: the scan order
    filled = 0
    for y, x in zip(ys.tolist(), xs.tolist()):
        total = 0.0
        good = 0
        for iy in (-1, 0, 1):
            for ix in (-1, 0, 1):
                if not empty[y + iy, x + ix]:
                    total += float(plane[y + iy, x + ix])
                    good += 1
        if good:
            # the pixels above and to the left are data or already filled, so
            # there is always a value to take
            plane[y, x] = total / good
            empty[y, x] = False
            filled += 1
    return filled


def fill_closed_nodata(image: np.ndarray, max_px: int = MAX_PATCH_PX):
    """Fill the closed no-data patches of a mono or colour float image.

    Returns (image, pixels filled, patches filled, larger closed patches left).
    The image comes back as the same object when nothing was filled; otherwise a
    new float32 array. A colour image has each channel done on its own.
    """
    a = np.asarray(image)
    if a.ndim == 2:
        planes = [a]
    elif a.ndim == 3:
        planes = [a[:, :, c] for c in range(a.shape[2])]
    else:
        return image, 0, 0, 0

    out = None
    n_px = n_patches = n_left = 0
    for c, plane in enumerate(planes):
        mask, patches, left = closed_nodata(plane, max_px)
        n_left += left
        if mask is None:
            continue
        if out is None:
            out = np.array(a, dtype=np.float32, order="C")
        work = out if a.ndim == 2 else np.ascontiguousarray(out[:, :, c])
        n_px += _fill_plane(work, mask)
        n_patches += patches
        if a.ndim == 3:
            out[:, :, c] = work
    if out is None:
        return image, 0, 0, n_left
    return out, n_px, n_patches, n_left
