# src/setiastro/saspro/stacking_dark_level.py
# SetiAstro Suite Pro - Copyright (c) Franklin Marek / www.setiastro.com
# Licensed under the GNU General Public License v3.0 (GPLv3)
"""Dark level estimate: the master dark Auto gives frames when no loaded master
matches their exposure, gain and offset (Frank, 2026-12-08).

Gain numbers mean different things from one camera maker to the next, even for
the same sensor, so ranking masters by the nearest gain is a guess. Instead
each master dark's level (its median) is measured, and a straight line

    level = a + b * exposure          (b = dark current per second)

through those points says what level a dark at the frames' own exposure and
gain would have. Auto gives the frames the master closest to that level.

Which points make the line:
  "same"   two or more exposures at the frames' gain and offset: their line.
  "slope"  one exposure at the frames' gain: its level, with the slope measured
           from the other gains' masters (each gain keeps its own level; the
           slope is fitted within each gain and pooled).
  "all"    no master at the frames' gain, or no gain has two exposures: one
           line through every master.
Fewer than two exposures in all: no estimate, and Auto ranks by the headers.
A slope below zero (darks do not get darker with time) counts as zero.
"""
from __future__ import annotations


def _line(points):
    """Least-squares (a, b) of level = a + b * t, or None without two exposures."""
    pts = [(float(t), float(v)) for t, v in points]
    if len({t for t, _ in pts}) < 2:
        return None
    n = len(pts)
    mt = sum(t for t, _ in pts) / n
    mv = sum(v for _, v in pts) / n
    sxx = sum((t - mt) ** 2 for t, _ in pts)
    sxy = sum((t - mt) * (v - mv) for t, v in pts)
    b = sxy / sxx
    return mv - b * mt, b


def _flat_if_falling(points, a, b):
    """A falling line is noise or mixed offsets: use the points' mean level."""
    if b >= 0:
        return a, b
    return sum(float(v) for _, v in points) / len(points), 0.0


def estimate_level(points, exposure):
    """The level a master dark at `exposure` would have.

    points: (exposure_s, level, group, same) per measured master; group is any
    hashable naming the gain / offset it was shot at, same says that is the
    frames' own. Returns (level, slope, how) with how "same", "slope" or "all",
    or None when the masters hold fewer than two exposures."""
    pts = [(float(t), float(v), g, bool(s)) for t, v, g, s in points]
    if not pts:
        return None
    t0 = float(exposure)

    same = [(t, v) for t, v, _g, s in pts if s]
    fit = _line(same)
    if fit is not None:
        a, b = _flat_if_falling(same, *fit)
        return a + b * t0, b, "same"

    if same:
        groups = {}
        for t, v, g, _s in pts:
            groups.setdefault(g, []).append((t, v))
        sxx = sxy = 0.0
        for gp in groups.values():
            if len({t for t, _ in gp}) < 2:
                continue
            mt = sum(t for t, _ in gp) / len(gp)
            mv = sum(v for _, v in gp) / len(gp)
            sxx += sum((t - mt) ** 2 for t, _ in gp)
            sxy += sum((t - mt) * (v - mv) for t, v in gp)
        if sxx > 0:
            b = max(0.0, sxy / sxx)
            mt = sum(t for t, _ in same) / len(same)
            mv = sum(v for _, v in same) / len(same)
            return mv + b * (t0 - mt), b, "slope"

    allp = [(t, v) for t, v, _g, _s in pts]
    fit = _line(allp)
    if fit is None:
        return None
    a, b = _flat_if_falling(allp, *fit)
    return a + b * t0, b, "all"


def closest_to_level(levels, target):
    """Index of the level nearest target (the first on a tie: callers list the
    masters best-first by their header ranking)."""
    best, best_d = None, None
    for i, v in enumerate(levels):
        if v is None:
            continue
        d = abs(float(v) - float(target))
        if best_d is None or d < best_d:
            best, best_d = i, d
    return best
