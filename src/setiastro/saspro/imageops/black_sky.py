# src/setiastro/saspro/imageops/black_sky.py
"""
Exact zeros in a picture that is already stretched: no data, or black sky?

SASpro reads an exact 0.0 as "no data". A stretch cuts its black point, so its darkest sky
is exactly 0 as well. The two look different at their edges: a cut pixel lies in sky whose
noise reaches down to 0, and a patch of cut sky fades into its surroundings, while missing
data starts at a hard edge.

Used by Mosaic Master (stretched panels) and by Statistical Stretch's Match to reference.
numpy and OpenCV only, no widget.
"""
from __future__ import annotations

import cv2
import numpy as np

CUT_NOISE_RATIO = 10.0      # sky whose level is under this many of its own sigmas reaches 0
                            # (a stretch is steepest at black: its noise has a long dark tail)


def cut_sky(a: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """The pixels of `a` (H,W) or (H,W,C) outside `valid` that are sky cut at the black
    point: a bool mask (H,W). `valid` = the pixels that are not 0 / not finite."""
    if valid.all() or not valid.any():
        return np.zeros(valid.shape, dtype=bool)
    if a.ndim == 2:
        a = a[..., None]
    lum = a[..., 0] if a.shape[2] == 1 else a.mean(axis=2)
    finite = np.isfinite(a).all(axis=2)
    lum = np.where(finite, lum, 0.0).astype(np.float32)
    zero = ~valid & finite
    z8 = zero.astype(np.uint8)

    # Scattered zeros and thin patches: does the sky around them reach 0?
    box = (9, 9)
    n = cv2.boxFilter(valid.astype(np.float32), cv2.CV_32F, box, normalize=False)
    s1 = cv2.boxFilter(lum * valid, cv2.CV_64F, box, normalize=False)
    s2 = cv2.boxFilter((lum * valid).astype(np.float64) ** 2, cv2.CV_64F, box, normalize=False)
    nn = np.maximum(n, 1.0)
    mean = s1 / nn
    sd = np.sqrt(np.maximum(s2 / nn - mean * mean, 0.0))
    # (with three quarters of the window at 0 the few pixels left say nothing
    # about the noise, and the zeros themselves say it all)
    cut = zero & ((n < 20) | (mean <= CUT_NOISE_RATIO * sd))
    del n, s1, s2, nn, mean, sd

    # Solid patches (15 px and more): the frame around a panel, or the empty
    # corner of a panel that is itself a mosaic, ends at a hard edge: the sky
    # has its full level right beside it. Cut sky fades: just outside the patch
    # it is still nearly black, or (a small dark nebula) not half as bright as
    # a few pixels further out. The world beyond the frame counts as empty
    # here, so a black frame a few px wide is solid.
    k15 = np.ones((15, 15), np.uint8)
    solid = cv2.morphologyEx(cv2.copyMakeBorder(z8, 15, 15, 15, 15, cv2.BORDER_CONSTANT, value=1),
                             cv2.MORPH_OPEN, k15)[15:-15, 15:-15].copy()
    if solid.any():
        some = lum[valid]
        dark = 0.25 * float(np.percentile(some[::max(1, some.size // 1_000_000)], 10))
        cnt, lab, st, _c = cv2.connectedComponentsWithStats(solid, connectivity=8)
        order = np.argsort(st[1:, cv2.CC_STAT_AREA])[::-1] + 1
        H, W = z8.shape
        disc = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))   # noqa: E731
        d3, d6, d9, d16 = disc(3), disc(6), disc(9), disc(16)
        for k in order[:5000]:
            x, y, w, h = (int(v) for v in st[k, :4])
            box_ = np.s_[max(0, y - 18):min(H, y + h + 18), max(0, x - 18):min(W, x + w + 18)]
            me = lab[box_] == k
            m8, lum_, free = me.astype(np.uint8), lum[box_], solid[box_] == 0

            def _ring(outer, inner):
                r = (cv2.dilate(m8, outer) > 0) & (cv2.dilate(m8, inner) == 0) & free
                return float(np.median(lum_[r])) if r.any() else None

            rim = _ring(d9, d3)
            fades = rim is not None and rim <= dark
            if rim is not None and not fades:
                close, away = _ring(d6, d3), _ring(d16, d9)
                fades = close is not None and away is not None and close <= 0.5 * away
            cut[box_][me] = fades
    return cut
