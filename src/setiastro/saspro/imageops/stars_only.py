#saspro/imageops/stars_only.py
# SetiAstro Suite Pro  ·  Franklin Marek  ·  www.setiastro.com
"""
Is this a stars-only image: the layer a star remover took out, with no sky or
nebula behind the stars?

Tools that need the real picture (Continuum Subtract) get one by mistake, and
nothing else tells: it has the right size, filter keyword and plate solution.

The test reads small patches over the whole frame. In a picture with a sky, a
patch is nearly flat next to its own level, and that level is a fair part of the
brightest stars'. In a stars-only image the patches between the stars hold next
to nothing, so what is left there is uneven and far below the stars. Measured
2027-01-01 on 31 stretched starry / starless pairs, 6 linear masters and 5
stars-only images out of Siril:

    median over the patches of p90 / p50    sky 1.00 - 1.26    stars-only 1.55 up
    median patch level / brightest stars    sky 0.02 up        stars-only 0.017 down

A linear image whose sky was subtracted and clipped at 0 is close to the second
group. Its sky noise is still far above a stars-only image's (0.0035 of the stars
and up, against 0.0004), and it is let through unless its name says stars.
"""
from __future__ import annotations

import os
import re

import numpy as np

_PATCH = 16
_GRID = 48


def _patches(image):
    """(patches, lit): up to 48 x 48 patches of 16 x 16 px, flattened; the brightest
    channel of a color image. Patches that are 0 all over (no data, or nothing between
    the stars) are left out, `lit` is the share that stays. (None, 0.0) = too little to tell."""
    a = np.asarray(image)
    if a.ndim not in (2, 3) or min(a.shape[:2]) < 4 * _PATCH:
        return None, 0.0
    h, w = a.shape[:2]
    ys = np.linspace(0, h - _PATCH, min(_GRID, h // _PATCH)).astype(int)
    xs = np.linspace(0, w - _PATCH, min(_GRID, w // _PATCH)).astype(int)
    out = []
    for y in ys:
        for x in xs:
            p = a[y:y + _PATCH, x:x + _PATCH]
            if p.ndim == 3:
                p = p[..., :3].max(axis=-1)
            out.append(p.ravel())
    p = np.asarray(out, dtype=np.float32)
    p = p[np.isfinite(p).all(axis=1)]
    some = p[p.any(axis=1)]
    return (some, len(some) / len(p)) if len(some) >= 16 else (None, 0.0)


def name_says_stars_only(*texts) -> bool:
    """True when a file name or view title says so: 'M31_Ha_stars', 'Stars-Only',
    'starmask_M31'. 'starless' and 'no_stars' do not."""
    for text in texts:
        t = os.path.basename(str(text or "")).lower()
        t = re.sub(r"\.(fits?|fts|fz|xisf|tiff?|png|jpe?g|jxl|webp|psb)\b.*$", "", t)
        if re.search(r"(no|without|minus|remove[ds]?)[ _-]*stars", t):
            continue
        if re.search(r"(?<![a-z])(stars?[ _-]*only|only[ _-]*stars?|stars?[ _-]*mask)(?![a-z])", t):
            return True
        if re.search(r"(?<![a-z])stars[ _-]*\d*\W*$", t):       # the last word; '_1' = a second view of that name
            return True
    return False


def looks_stars_only(image, named: bool = False) -> bool:
    """True when the pixels are those of a stars-only image. `named`: its name or
    history says stars-only, so the pixels only have to not say otherwise."""
    p, lit = _patches(image)
    if p is None:
        return False
    bright = float(np.percentile(p, 99.9))
    if bright <= 0.0 or float((p < 0).mean()) > 0.05:    # blank, or a sky that was subtracted and not clipped
        return False
    p50, p90 = np.percentile(p, [50, 90], axis=1)
    peak = p.max(axis=1)
    eps = 1e-12 * bright
    uneven = float(np.median(p90 / np.maximum(p50, eps)))
    level = float(np.median(p50)) / bright
    if level < 1e-5 or not float(np.median(p90)) > 0.0:  # next to nothing between the stars, or exact zeros
        uneven = float("inf")
    lo, hi = np.percentile(peak, [85, 98])
    some = (peak >= lo) & (peak <= hi)
    spikes = float(np.median(peak[some] / np.maximum(p50[some], eps)))
    if spikes < 3.0:                                     # bright, but not stars: a nebula on a black sky
        return False
    if named:
        return uneven >= 1.3 and level <= 0.1
    if uneven < 1.5 or level > 0.02:
        return False
    middle = float(np.median(p50))
    if middle > 0.0 and float(np.percentile(p50, 10)) > 0.9 * middle:
        return False                                     # the same faint level everywhere: a sky, in a very short stack
    if lit > 0.9 and float((p <= 0).mean()) > 0.45 and float(np.median(p90)) / bright > 0.002:
        return False                                     # noise everywhere, half of it clipped at 0: a subtracted sky
    return True
