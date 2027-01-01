# src/setiastro/saspro/cosmicclarity_engines/ai5_star_colour.py
# SetiAstro Suite Pro -- Cosmic Clarity 5: stars keep their colour through AI5 Sharpen.
#
# Copyright (c) 2026 Franklin Marek / SetiAstro
"""
AI5 Sharpen works in the Cosmic Clarity stretch. On a faint linear image a star core at 0.97 and one at 1.00 look
the same there, but they come back as 0.07 and 1.0: the channels of one star leave the net with very different
gains (Frank 2026-12-14, RGB_Combined at 1 / 1 / 1: peach stars came out with white cores and red / magenta halos;
given 0.029 0.034 0.041 -> net 1.0 0.07 1.0 in one core; peak R / G 1.86 -> 5.9 over 112 stars).

  keep_colour(given, out, head, head_given=None, cancelled=None, light=False, mono=False, progress=None, top=None)
      -> (result, note)

Sharpening a star moves light from its wings into its core. The net decides HOW MUCH light each pixel gains or
loses (R + G + B of every pixel stays exactly what the net made); this rule decides its colour:
  * light that leaves a pixel has that pixel's own given colour, so what is left keeps its colour (if the net
    takes more than the pixel had, the rest is taken evenly from the three channels);
  * light that arrives in a pixel has the colour of the light the same star lost, and the star's own colour for
    anything beyond that.
So a star keeps each channel's share of its light, a pixel the net did not change is not changed (halo patterns,
spikes, clipped cores), nothing outside the net's own star layer is touched (nonstellar detail is as the net made
it), and no background has to be exactly right, because only the net's CHANGE is re-coloured.
A star whose colour cannot be measured (too faint, or it depends on how the background is drawn) is left alone.

given: what the Sharpen pass was given, out: what it made (both HWC float32 in the image's own units);
head / head_given: the net's star layer for each (HW, the net's units, largest of the channels); head_given is
None when no Correct pass ran before Sharpen.

Measured on the frame above (crop of 112 stars): peak R / G 1.86 -> 2.11 (net alone 5.86), B / G 0.70 -> 0.79
(1.17); light out / in per channel 1.34 1.27 1.36 (net alone 1.48 0.90 1.43).

light=True (Frank 2026-12-14: "we can try a version that conserves star light ... but the issue is on bright stars
the core can easily clip, so it would have to be only on faint stars"): a star may not gain more light than it
lost. The net's gains are then only ever CUT (by lost / gained, star by star), never raised, so this cannot push a
core into clipping; a star whose brightest pixel is near the ceiling (IN_LO .. IN_HI) is left to the net. That pixel is
read from the image as it came in (top), not from what Sharpen was given: the Correct pass can lift a core of 0.2 - 0.6
to 1.0, and the rule then took the star for a clipped one and left it 1.2 - 1.6 times too bright (NH Astro, 2026-12-30;
limits 0.5 .. 0.8 until then; stars of peak 0.3 - 0.8 on three Ha frames, light out / in the image: 1.59 1.24 1.32 1.34
before, 1.23 1.06 1.05 1.11 now, which is what Correct itself gives them).
R + G + B of a pixel that gains light is then no longer the net's. For linear images only (the caller decides): on
a stretched image a sharpened star's summed values rightly drop. mono=True only changes the note's wording (the
caller hands a mono image over as three equal channels; the colour part then changes nothing).
Measured (light out / in within 14 px, median over the stars of a crop; net alone -> with light=True): Frank's
RGB_Combined 1.32 -> 1.05, NGC 4565 RGB 1.30 -> 1.04, Sh2-132 SHO 1.16 -> 1.02; within 24 px 1.29 -> 1.00 on the
first (the rest is light pulled inwards from 14 - 24 px, not new light). Tried and worse: one balance per mask
patch (more outliers in blends), a floor on the cut, raising gains where a star lost more than it gained (no
change in the medians, and it can clip), conserving against the image before Correct (over-corrects: Correct moves
light further than the star mask reaches).

Things that were tried and are wrong (do not go back to them):
  * scaling only the core's added light per channel: the halo stays magenta, it is wing light;
  * each pixel keeps its own given colour, cores too: a star with a wider halo in one channel changes colour,
    because the brightened core then outweighs the halo;
  * one colour for the whole star: a clipped core loses its clipped colour, a coloured halo its colour;
  * colour by rank of brightness inside the star: halo patterns the net never touched turn grey.

numpy and OpenCV only; no torch, no Qt.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import cv2

THR = 0.004                    # the star layer's own mask threshold (the net's units)
GROW = 2                       # px the star mask is grown by
GROW_ALONE = 6                 # px, when only the output's star layer is known (no Correct pass): the given star is wider
SNR_LO, SNR_HI = 5.0, 12.0     # the star's summed light in its own noise: no rule below, all of it above
AGREE_LO, AGREE_HI = 0.04, 0.12  # share of the star's light that changes channel between two backgrounds: all / none
SIG_L = 1.5                    # px, a faint pixel's given colour is read from this neighbourhood
LOC_LO, LOC_HI = 4.0, 10.0     # that neighbourhood's light in its own noise: below, the star's colour is used instead
PIX_LO, PIX_HI = 6.0, 14.0     # a pixel's own light in pixel noise: above, its colour is read from the pixel alone
IN_LO, IN_HI = 0.8, 0.95       # light=True: a star whose brightest pixel in the picture is above IN_HI is left to the net
SEED_K, SEED_REL = 6.0, 0.15   # a neighbour is its own star when it stands this far (noise; share of the level) above its surroundings
BLOCK, MARGIN = 2048, 256      # a large frame is done in blocks of BLOCK px, each seen with MARGIN px around it
MAX_WORKERS = 4                # blocks at once on any computer ...
MAX_WORKERS_FAST = 12          # ... and up to this many where the cores and the free memory are there
FIRST_BLOCK = 2 * 1024 ** 3    # free memory counted for the step itself (measured: 2.3 GB with one block at a time) ...
BLOCK_BYTES = 512 * 1024 ** 2  # ... and for every block at once (measured: 0.3 GB)


def _smoothstep(x, lo, hi):
    t = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _blur(a, s):
    return cv2.GaussianBlur(a, (0, 0), s, borderType=cv2.BORDER_REFLECT)


def _bg_interp(img, mask, scales=(4.0, 12.0, 36.0, 108.0)):
    """The image's smooth level with the masked pixels interpolated from the unmasked ones around them
    (normalised convolution; a coarser scale only where the finer one has too few real pixels)."""
    v = (~mask).astype(np.float32)
    H, W = mask.shape
    out = np.zeros(img.shape, np.float32)
    wsum = np.zeros((H, W), np.float32)
    est = None
    for s in scales:
        f = max(1, int(round(s / 3.0)))
        if f > 1:
            num = _blur(cv2.resize(img * v[..., None], None, fx=1.0 / f, fy=1.0 / f, interpolation=cv2.INTER_AREA), s / f)
            den = _blur(cv2.resize(v, None, fx=1.0 / f, fy=1.0 / f, interpolation=cv2.INTER_AREA), s / f)
            num = cv2.resize(num, (W, H), interpolation=cv2.INTER_LINEAR)
            den = cv2.resize(den, (W, H), interpolation=cv2.INTER_LINEAR)
        else:
            num = _blur(img * v[..., None], s)
            den = _blur(v, s)
        est = num / np.maximum(den, 1e-6)[..., None]
        add = _smoothstep(den, 0.15, 0.45) * (1.0 - wsum)
        out += est * add[..., None]
        wsum += add
    out += est * (1.0 - wsum)[..., None]
    return out


def _bg_median(img, factors=(4, 8, 16)):
    """Another background: the lowest of three running medians (20, 40 and 80 px windows). No mask."""
    H, W = img.shape[:2]
    best = None
    for f in factors:
        small = cv2.resize(img, None, fx=1.0 / f, fy=1.0 / f, interpolation=cv2.INTER_AREA)
        med = np.dstack([cv2.medianBlur(np.ascontiguousarray(small[..., c]), 5) for c in range(img.shape[2])])
        med = cv2.resize(_blur(med, 1.0), (W, H), interpolation=cv2.INTER_LINEAR)
        best = med if best is None else np.minimum(best, med)
    return best


def _shares(e):
    """Each channel's share of the light (negative light counts as none). Always sums to 1."""
    c = np.clip(e, 0.0, None)
    t = c.sum(-1, keepdims=True)
    return np.where(t > 0, c / np.maximum(t, 1e-30), 1.0 / e.shape[-1])


def _star_cells(mask, d, sig_s):
    """One label per star: each patch of the mask, split between the stars in it (nearest star centre).
    d: the given star light, smoothed. -> (labels HW int32, 0 = not a star; count including 0)."""
    opened = cv2.morphologyEx(d, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    top = d - opened
    seeds = mask & (d >= cv2.dilate(d, np.ones((5, 5), np.uint8))) & (top > SEED_K * sig_s) & (top > SEED_REL * d)
    _, comp = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    if seeds.any():
        _, vor = cv2.distanceTransformWithLabels((~seeds).astype(np.uint8), cv2.DIST_L2, 3,
                                                 labelType=cv2.DIST_LABEL_CCOMP)
    else:
        vor = np.zeros(mask.shape, np.int32)
    key = comp[mask].astype(np.int64) * (int(vor.max()) + 1) + vor[mask]
    uniq, inv = np.unique(key, return_inverse=True)
    lab = np.zeros(mask.shape, np.int32)
    lab[mask] = inv.astype(np.int32) + 1
    return lab, len(uniq) + 1


def _sums(l, v, n):
    """Per-star sums of the rows of v (N or N x 3)."""
    if v.ndim == 1:
        return np.bincount(l, weights=v.astype(np.float64), minlength=n)
    return np.stack([np.bincount(l, weights=v[:, c].astype(np.float64), minlength=n) for c in range(v.shape[1])], 1)


def _maxs(l, v, n):
    """Per-star maximum of v (N)."""
    order = np.argsort(l, kind="stable")
    ls = l[order]
    starts = np.flatnonzero(np.r_[True, ls[1:] != ls[:-1]])
    res = np.zeros(n, v.dtype)
    res[ls[starts]] = np.maximum.reduceat(v[order], starts)
    return res


def _block(given, out, head, head_given, inner=None, light=False, top=None):
    """One block. inner = (y0, y1, x0, x1): the part of it that is kept (stars are counted there only).
    -> (result, or None when nothing changes; (stars, kept, too faint, uncertain background, light held))"""
    none = (None, (0, 0, 0, 0, 0))
    star = head > THR
    grow = GROW_ALONE
    if head_given is not None:
        star = star | (head_given > THR)
        grow = GROW
    if not star.any():
        return none
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1))
    mask = cv2.dilate(star.astype(np.uint8), k) > 0
    m = mask.astype(np.float32)
    Bg = _bg_interp(given, mask)
    eg = given - Bg
    Eg = eg.sum(-1)
    hp = (Eg - _blur(Eg, 2.0))[~mask]
    if hp.size < 100:                                          # no sky to measure the noise on
        return none
    sig = float(1.4826 * np.median(np.abs(hp - np.median(hp)))) / 0.93       # pixel noise of R + G + B
    if not sig > 0:
        return none
    lab, n = _star_cells(mask, _blur(Eg, 1.5), sig / (2.0 * np.sqrt(np.pi) * 1.5))
    idx = np.flatnonzero(mask.ravel())                         # everything below: the mask's pixels only
    l = lab.ravel()[idx]
    eg_m = eg.reshape(-1, 3)[idx]
    em_m = given.reshape(-1, 3)[idx] - _bg_median(given).reshape(-1, 3)[idx]
    area = np.bincount(l, minlength=n).astype(np.float64)
    Sg = _sums(l, eg_m, n)
    cg, cm = _shares(Sg), _shares(_sums(l, em_m, n))
    snr = Sg.sum(1) / (sig * np.sqrt(np.maximum(area, 1.0)))
    agree = 0.5 * np.abs(cg - cm).sum(1)                       # share of the light that changes channel
    bright = _smoothstep(snr, SNR_LO, SNR_HI)
    a_star = bright * (1.0 - _smoothstep(agree, AGREE_LO, AGREE_HI))
    a_star[0] = 0.0
    # the count, for the note: each star once, in the block that keeps its first pixel
    first = np.full(n, -1, np.int64)
    first[l[::-1]] = idx[::-1]
    mine = first >= 0
    if inner is not None:
        fy, fx = np.divmod(np.maximum(first, 0), mask.shape[1])
        mine &= (fy >= inner[0]) & (fy < inner[1]) & (fx >= inner[2]) & (fx < inner[3])
    live = a_star > 0.5
    counts = (int(mine.sum()), int((mine & live).sum()), int((mine & (bright <= 0.5)).sum()),
              int((mine & (bright > 0.5) & ~live).sum()), 0)
    if not (a_star > 0).any():
        return None, counts

    Bo = _bg_interp(out, mask)
    d = (out.reshape(-1, 3)[idx] - Bo.reshape(-1, 3)[idx]) - eg_m      # what the net did to the star light
    dE = d.sum(1)
    c_star = cg.astype(np.float32)[l]
    # light a pixel loses has the pixel's own given colour: read from the pixel itself where it is bright, from its
    # neighbourhood where it is fainter, and the star's colour where neither can be read
    egs_m = _blur(eg * m[..., None], SIG_L).reshape(-1, 3)[idx]
    Eg_m, Egs_m = eg_m.sum(1), egs_m.sum(1)
    conf = _smoothstep(Egs_m / (sig / (2.0 * np.sqrt(np.pi) * SIG_L)), LOC_LO, LOC_HI)[:, None]
    wp = _smoothstep(Eg_m / sig, PIX_LO, PIX_HI)[:, None]
    k_loss = wp * _shares(eg_m).astype(np.float32) + (1.0 - wp) * (conf * _shares(egs_m).astype(np.float32)
                                                                     + (1.0 - conf) * c_star)
    own = np.clip(wp[:, 0] * Eg_m + (1.0 - wp[:, 0]) * Egs_m, 0.0, None)   # the light the pixel has to give
    lost = np.clip(-dE, 0.0, None)
    took = np.minimum(lost, own)
    rem = took[:, None] * k_loss + ((lost - took) / 3.0)[:, None]          # past its own light: evenly (no colour)
    # light a pixel gains has the colour of what its star lost, then the star's own colour for any extra
    R, G, Rc = _sums(l, lost, n), _sums(l, np.clip(dE, 0.0, None), n), _sums(l, rem, n)
    most = np.maximum(G, R)
    extra = np.clip(G - R, 0.0, None)                          # light the star gained beyond what it lost
    if light:                                                  # ... is not kept: its gains are cut to its losses
        pk = given.reshape(-1, 3)[idx].max(1) if top is None else top.reshape(-1)[idx]
        wl = bright * (1.0 - _smoothstep(_maxs(l, pk, n), IN_LO, IN_HI))
        wl[0] = 0.0
        counts = counts[:4] + (int((mine & live & (wl > 0.5) & (extra > 0)).sum()),)
        extra = extra * (1.0 - wl)
    k_gain = (Rc + extra[:, None] * cg) / np.maximum(most, 1e-30)[:, None]
    k_gain[most <= 0] = cg[most <= 0]
    new = np.where((dE < 0)[:, None], -rem, k_gain.astype(np.float32)[l] * dE[:, None])   # the re-coloured change
    alpha = a_star.astype(np.float32)[lab]
    # fades in from the mask's edge; softens the edge between two stars, never reaches into a star left alone
    alpha = np.minimum(_blur(alpha, 1.0), alpha) * (_blur(m, 1.5) * m)
    res = out.copy()
    r = res.reshape(-1, 3)
    r[idx] = np.clip(r[idx] + alpha.ravel()[idx][:, None] * (new - d), 0.0, 1.0)
    return res, counts


def _workers(n_jobs):
    """How many blocks run at once. The blocks do not depend on each other, so the result is the same for any
    number (Frank 12-15, a 62-megapixel frame: 31 s of a 51 s wait after the last tile was this rule on 4 threads
    of 36)."""
    cpu = (os.cpu_count() or 2) // 2
    w = max(1, min(MAX_WORKERS, n_jobs, cpu))
    try:                                                       # (RAM, or what Windows still promises when that is less)
        from setiastro.saspro.cosmicclarity_engines.ai5_blocks import free_memory
        free = free_memory()
        w = max(1, min(MAX_WORKERS_FAST, n_jobs, cpu, (free - FIRST_BLOCK) // BLOCK_BYTES))    # little memory left: fewer than usual
    except Exception:
        pass
    return int(w)


def _note(c, light=False, mono=False):
    if not c[0]:
        return "no stars found"
    why = f"({c[2]} too faint to measure, {c[3]} on a background that is not certain)"
    if mono:
        return f"{c[4]} of {c[0]} stars held to the light they lost; {c[1]} could be measured {why}"
    note = f"{c[1]} of {c[0]} stars keep the colour they were given {why}"
    return note + (f"; star light: {c[4]} of them held to the light they lost" if light else "")


def keep_colour(given, out, head, head_given=None, cancelled=None, light=False, mono=False, progress=None, top=None,
                cells=None):
    """-> (result HWC float32, note). `out` itself comes back when there is nothing to do.
    progress: called as progress(blocks done, blocks) on a frame large enough to be worked in blocks.
    top: HW, the brightest channel of the image as it came in, for light=True (None = read from `given`).
    cells: [(y0, y1, x0, x1)]: only these parts are worked, each as one block (a piece of a larger frame, ai5_blocks)."""
    out = np.ascontiguousarray(out, np.float32)
    given = np.ascontiguousarray(given, np.float32)
    if (out.ndim != 3 or out.shape[2] != 3 or given.shape != out.shape or head is None
            or head.shape != out.shape[:2] or (head_given is not None and head_given.shape != head.shape)):
        return out, "not a colour image with a star layer: nothing done"
    if cancelled is not None and cancelled():
        return out, "cancelled"
    H, W = head.shape
    top = None if top is None or np.shape(top) != (H, W) else np.ascontiguousarray(top, np.float32)
    if cells is None and H <= BLOCK + 2 * MARGIN and W <= BLOCK + 2 * MARGIN:
        res, c = _block(given, out, np.ascontiguousarray(head, np.float32),
                        None if head_given is None else np.ascontiguousarray(head_given, np.float32), None, light, top)
        return (out if res is None else res), _note(c, light, mono)

    jobs = (list(cells) if cells is not None else
            [(y, min(y + BLOCK, H), x, min(x + BLOCK, W)) for y in range(0, H, BLOCK) for x in range(0, W, BLOCK)])
    res = out.copy()

    def work(job):
        if cancelled is not None and cancelled():
            return (0, 0, 0, 0, 0)
        y0, y1, x0, x1 = job
        a0, a1, b0, b1 = max(0, y0 - MARGIN), min(H, y1 + MARGIN), max(0, x0 - MARGIN), min(W, x1 + MARGIN)
        r, c = _block(np.ascontiguousarray(given[a0:a1, b0:b1]), np.ascontiguousarray(out[a0:a1, b0:b1]),
                      np.ascontiguousarray(head[a0:a1, b0:b1], np.float32),
                      None if head_given is None else np.ascontiguousarray(head_given[a0:a1, b0:b1], np.float32),
                      (y0 - a0, y1 - a0, x0 - b0, x1 - b0), light,
                      None if top is None else np.ascontiguousarray(top[a0:a1, b0:b1]))
        if r is not None:
            res[y0:y1, x0:x1] = r[y0 - a0:y1 - a0, x0 - b0:x1 - b0]
        return c

    workers = _workers(len(jobs))
    old = cv2.getNumThreads()
    try:                                                       # the pool owns the cores (cv2 releases the GIL)
        cv2.setNumThreads(1)
        with ThreadPoolExecutor(max_workers=workers) as ex:
            cs = []
            for f in as_completed([ex.submit(work, j) for j in jobs]):   # as they finish, for the count
                cs.append(f.result())
                if progress is not None:
                    progress(len(cs), len(jobs))
    finally:
        cv2.setNumThreads(old)
    if cancelled is not None and cancelled():
        return out, "cancelled"
    return res, _note(tuple(int(sum(c[i] for c in cs)) for i in range(5)), light, mono)
