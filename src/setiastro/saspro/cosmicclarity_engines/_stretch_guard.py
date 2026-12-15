# src/setiastro/saspro/cosmicclarity_engines/_stretch_guard.py
# SetiAstro Suite Pro -- how hard Cosmic Clarity may stretch an image before
# inference.
#
# Copyright (c) 2026 Franklin Marek / SetiAstro
"""
The engines stretch an image so its median lands on a target (0.25) before the
models see it. On linear deep-sky data the median is the sky background and the
stretch lifts it into the range the models were trained on.

On a full-disc Moon, Sun or planet the median is the black sky around the disc,
so the same stretch drives the whole disc into the last few percent below 1.0.
The models then see a flat white blob, and the inverse stretch, which is steep
up there, turns their small changes into large ones. Measured 2026-11-30 on a
full-disc Moon: Sharpen took the disc mean from 0.34 to 0.54, Super Resolution
nearly doubled its contrast.

The rule here: a stretch may push at most MAX_FRAC of the image above CEIL.
Linear deep-sky masters put 0.14-0.26 % there (star cores; IC 1805, SH2-157,
Bubble, LBN809 and a Foraxx blend, measured 2026-11-30), so their stretch is
unchanged. Full-disc Moons put 35-42 % there.
"""

from __future__ import annotations

import functools
import inspect

import numpy as np

MAX_FRAC = 0.01
CEIL = 0.90
_SAMPLES = 4_000_000


def sample(x) -> np.ndarray:
    """x, or an every-n-th-pixel grid of it with about _SAMPLES values. No
    averaging, so the bright tail keeps its values."""
    a = np.asarray(x)
    if a.size <= _SAMPLES or a.ndim < 2:
        return a
    step = int(np.ceil(np.sqrt(a.size / _SAMPLES)))
    return a[::step, ::step]


def stretch_median(x, med: float, target: float, *,
                   max_frac: float = MAX_FRAC, ceil: float = CEIL) -> float:
    """
    The median to stretch x by. x is already min-subtracted, and the stretch is
    the one these engines use, which maps that median to `target`.

    Returns med itself, or a higher value when stretching med to `target` would
    leave more than max_frac of x above `ceil`. The result is never above
    target: the guard only weakens a brightening stretch, at most to no stretch,
    and leaves a darkening one (med >= target) alone.
    """
    t = float(target)
    med = float(med)
    if med >= t:
        return med
    p = float(np.percentile(sample(x), 100.0 * (1.0 - float(max_frac))))
    if not np.isfinite(p) or p <= 0.0:
        return med
    c = float(ceil)
    # The stretch that maps m to t sends p to c when m = t p (c-1) / (c (t+p-1) - t p).
    den = c * (t + p - 1.0) - t * p
    if den >= 0.0:
        return t
    m_cap = t * p * (c - 1.0) / den
    return float(min(max(med, m_cap), t))


# ---------------------------------------------------------------------------
# 0.0 = no-data stays out of the stretch
# ---------------------------------------------------------------------------
# The engines subtract the frame's MINIMUM before they stretch. On a master
# whose sky sits on a pedestal, one 0.0 pixel (the black border of an uncropped
# registered stack, a pixel no frame covered) makes that minimum 0.0 and the
# stretch many times weaker: the models are handed an image with almost no
# noise in it. Measured 2026-12-14 on a luminance master (sky 480 sigma above
# 0.0): AI4 Denoise left 52-56 % of the fine noise instead of 4 %, and a crop of
# the same stack without its border came out different from the uncropped one.
#
# The rule: where 0.0 cannot be sky, the pixels that are 0.0 in every channel
# take their channel's median of the real pixels for the engine, and get 0.0
# back in the result. The frame's minimum and medians are then those of the
# real pixels, and the bordered stack is processed like its crop.
#
# "Cannot be sky" is decided once for the frame, from its real pixels: their
# floor (the 0.1st percentile) must be further from 0.0 than NODATA_K times the
# distance from that floor up to their median. Then 0.0 lies well below
# anything the sky's noise reaches (for plain noise: the median is more than
# 4.6 sigma above 0.0). Otherwise 0.0 is an ordinary value there and the frame
# is left exactly as it is:
#   - a background-subtracted image whose sky was clipped at 0.0 (filling and
#     restoring those pixels would leave black specks in a denoised sky),
#   - a Moon, Sun or planet on a black sky, a stars-only image, a mask: the
#     real pixels fade into 0.0, which is their true black.
# Where the rule does not apply the 0.0 pixels cost little: the real floor is
# then close to 0.0 anyway, so the stretch is close to the right one.
NODATA_K = 0.5
_NODATA_FLOOR_PCT = 0.1
_NODATA_SAMPLES = 2_000_000


def nodata_mask(x):
    """
    The no-data pixels of x (HxW, HxWx1 or HxWxC float) as an HxW bool mask,
    or None when the frame has none by the rule above (no 0.0 pixel, all 0.0,
    or 0.0 is an ordinary value in it).
    """
    a = np.asarray(x)
    if a.dtype.kind != "f" or a.ndim not in (2, 3) or a.size == 0:
        return None
    nd = (a == 0.0) if a.ndim == 2 else (a == 0.0).all(axis=-1)
    n = int(np.count_nonzero(nd))
    if n == 0 or n == nd.size:
        return None
    step = max(1, int(np.ceil(np.sqrt(nd.size / float(_NODATA_SAMPLES)))))
    if step > 1 and (nd.size - n) // (step * step) < 1000:
        step = 1                                  # few real pixels: use them all
    real = ~nd[::step, ::step]
    if not real.any():
        real, step = ~nd, 1
    for c in range(1 if a.ndim == 2 else a.shape[2]):
        ch = a[::step, ::step] if a.ndim == 2 else a[::step, ::step, c]
        v = ch[real]
        v = v[np.isfinite(v)]
        if v.size == 0:
            continue
        floor, med = (float(q) for q in np.percentile(v, [_NODATA_FLOOR_PCT, 50.0]))
        if floor > NODATA_K * (med - floor):
            return nd
    return None


def fill_nodata(x):
    """
    -> (x with its no-data pixels at each channel's median of the real pixels,
    their HxW mask), or (x itself, None) when nodata_mask finds none. The
    filled copy is float32; x is not changed.
    """
    nd = nodata_mask(x)
    if nd is None:
        return x, None
    y = np.array(x, dtype=np.float32)
    if y.ndim == 2:
        y[nd] = float(np.median(y[~nd]))
    else:
        for c in range(y.shape[-1]):
            ch = y[..., c]
            ch[nd] = float(np.median(ch[~nd]))
    return y, nd


def restore_nodata(result, nd):
    """
    Put 0.0 back at the no-data pixels of every image in `result` (an array,
    or a tuple / list holding arrays) whose height and width are the mask's.
    Returns result, with read-only arrays replaced by copies.
    """
    if nd is None:
        return result
    if isinstance(result, np.ndarray):
        if result.ndim >= 2 and result.shape[:2] == nd.shape:
            if not result.flags.writeable:
                result = result.copy()
            result[nd] = 0
        return result
    if isinstance(result, (tuple, list)):
        return type(result)(restore_nodata(r, nd) for r in result)
    return result


def keeps_nodata(fn):
    """
    For an engine's public entry point, whose first argument is the image: the
    engine is handed fill_nodata's image and its result gets the 0.0 pixels
    back. A frame nodata_mask returns None for goes through untouched.
    """
    first = next(iter(inspect.signature(fn).parameters))

    @functools.wraps(fn)
    def run(*args, **kwargs):
        if args:
            img = args[0]
        elif first in kwargs:
            img = kwargs[first]
        else:
            return fn(*args, **kwargs)
        filled, nd = fill_nodata(img)
        if nd is None:
            return fn(*args, **kwargs)
        msg = f"Cosmic Clarity: {int(np.count_nonzero(nd)):,} no-data pixels (0.0) kept out of the stretch."
        cb = kwargs.get("status_cb")
        try:
            (cb if callable(cb) else print)(msg)
        except Exception:
            pass
        if args:
            args = (filled,) + tuple(args[1:])
        else:
            kwargs = dict(kwargs)
            kwargs[first] = filled
        return restore_nodata(fn(*args, **kwargs), nd)

    return run
