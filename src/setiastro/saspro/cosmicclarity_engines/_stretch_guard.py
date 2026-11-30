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
