# src/setiastro/saspro/cosmicclarity_engines/ai5_cores.py
# SetiAstro Suite Pro -- Cosmic Clarity 5: bright star cores a pass left uneven are run again.
#
# Copyright (c) 2026 Franklin Marek / SetiAstro
"""
Cosmic Clarity 5: bright star cores a pass left uneven, run again at a darker stretch.

  mend(s_in, s_out, x0, meds, used, run, ...) -> (s_out with those stars mended, note)

Why. A linear image goes to the nets with its sky stretched to 0.25. On a dark-sky master a bright star then sits at
0.98 - 1.0: its core is a flat white patch to the net, and the un-stretch multiplies the net's last 0.001 there by up
to 1000. The core comes back with holes and hot pixels (NH Astro, 2026-12-30: 0.28 0.55 0.59 0.32 became 0.27 0.47
0.21 0.44). Measured with the released Correct net on three whole Ha frames, stars of peak 0.3 - 0.8: 77 of 146, 22 of
179 and 14 of 132 had a pixel that outshone a brighter one of the picture by more than 1.3 times. With the sky at 0.02
instead the same net gives 11, 1 and 2, but it treats faint halos worse there. So the engine's own stretch stays, and
only stars that came out uneven are run again, in small windows at the darker stretch (the bright-star pass tried in
the debug dialog on 12-17 ran the whole frame twice). On those frames 14, 3 and 1 stars are left, for 0 - 3 s more on a graphics
card and 0.1 - 0.2 % of the pixels changed.

A star is uneven when, in its core (above half its peak, any channel the stretch flattened), a pixel outshines one that
was brighter in the picture by more than ORDER, or its peak grew by more than PEAK. The Sharpen net raises peaks by
design, so after it the light of the star's whole flattened patch is read instead (SWELL): a clipped star came out as a
flat disc with a ragged edge, its flanks lifted to white, with twice its light.

The darker run's star is taken where it is the more even of the two, or lies nearer to the picture (on the steep flank of
a large star the first measure counts small differences, and refused a second run that was right). The seam lies in the
star's own flank, feathered. All other pixels are untouched, bit for bit.
"""
from __future__ import annotations

import cv2
import numpy as np

SKY, SKY0 = 0.02, 0.25         # the sky level of the second run, and of the engine's own stretch
FLAT = 0.96                    # at the engine's stretch: above this a core counts as flattened
ORDER, PEAK = 1.25, 1.5        # see above
SWELL = 1.4                    # the Sharpen pass: the light of the star's flattened patch grew by more than this
WIN, HALO = 256, 48            # px: the second run's windows, and the image kept around a star inside one
SHARE = 0.5                    # the windows cover at most this share of the frame, the brightest stars go first (four windows always)
MAX_BOX = 120                  # px: a larger flat patch is not a star core


def _stretch(v, m, t):
    return ((m - 1.0) * t * v) / (m * (t + v - 1.0) - t * v) if m else v


def _unstretch(v, m, t):
    return ((t - 1.0) * m * v) / (t * (m + v - 1.0) - m * v) if m else v


def _each(f, a, ms, t):
    a = np.asarray(a, np.float64)
    return np.stack([f(a[..., c], float(ms[c]), t) for c in range(3)], -1)


def _uneven(given, got, core, patch=None):
    """How uneven a core came out: 1 = at the limit. given, got: one channel in the image's own units. patch: the
    Sharpen pass, the star's flattened pixels, its swelling is read from them."""
    a, b = given[core], got[core]
    if patch is not None:                                      # a higher peak is its job; a flank lifted to white is not
        grew = (float(got[patch].sum()) / max(float(given[patch].sum()), 1e-9) - 1.0) / (SWELL - 1.0)
    else:
        grew = (float(b.max()) / max(float(a.max()), 1e-9) - 1.0) / (PEAK - 1.0)
    b = b[np.argsort(-a, kind="stable")]                       # the result, from the picture's brightest pixel down
    order = float((b / np.maximum(np.minimum.accumulate(b), 1e-9)).max())
    return max((order - 1.0) / (ORDER - 1.0), grew)


def _score(q_in, q_out, lab, chans, sharpen=False):
    """The worst channel of one star. q_in, q_out: its box in own units; lab: its flattened pixels."""
    worst = 0.0
    for c in chans:
        g = q_in[..., c]
        core = lab & (g > 0.5 * g[lab].max())
        if core.sum() >= 2:
            worst = max(worst, _uneven(g, q_out[..., c], core, lab if sharpen else None))
    return worst


def _strays(q_in, q_out, lab, chans):
    """How far a result lies from the picture over the star's flattened pixels, as a share of their light."""
    d = sum(float(np.abs(q_out[..., c][lab] - q_in[..., c][lab]).sum()) for c in chans)
    return d / max(sum(float(q_in[..., c][lab].sum()) for c in chans), 1e-9)


def find(s_in, s_out, used, mono=False, sharpen=False):
    """The stars whose core came out uneven: (score, peak, box y0, y1, x0, x1, label), brightest first; and the
    label image. s_in, s_out: what the net was given and gave, both at the engine's stretch."""
    top = s_in[..., 0] if mono else s_in.max(2)
    n, lab, st, _ = cv2.connectedComponentsWithStats((top > FLAT).astype(np.uint8), connectivity=8)
    H, W = top.shape
    out = []
    for j in range(1, n):
        x, y, w, h, area = (int(v) for v in st[j])
        if area < 2 or w > MAX_BOX or h > MAX_BOX:
            continue
        b = (max(0, y - 1), min(H, y + h + 1), max(0, x - 1), min(W, x + w + 1))
        q = np.s_[b[0]:b[1], b[2]:b[3]]
        m = lab[q] == j
        chans = (0,) if mono else [c for c in range(3) if float(s_in[q][..., c][m].max()) > FLAT]
        g = _each(_unstretch, s_in[q], used, SKY0)
        sc = _score(g, _each(_unstretch, s_out[q], used, SKY0), m, chans, sharpen)
        if sc > 1.0:
            out.append((sc, float(top[q][m].max()), *b, j))
    out.sort(key=lambda r: -r[1])
    return out, lab, n - 1


def mend(s_in, s_out, plane, meds, used, run, tile=None, batch=1, mono=False, cancelled=None,
         sharpen=False, dark=None, at=None):
    """s_in, s_out: HW3 at the engine's stretch (SKY0, medians `used`); plane(c): one channel of the image less its
    minimum, own units, for the darker stretch's own limit; meds: its channel medians. run(list of T x T x 3 windows) -> list of results.
    tile: the only window size the net takes (an ONNX twin), else WIN. sharpen: the pass is the Sharpen net.
    dark, at: for a block of a larger frame (ai5_blocks): that frame's medians for the darker stretch, and (row, column of
    the block in it, its height, width), so the windows lie where they would lie in the frame."""
    from setiastro.saspro.cosmicclarity_engines._stretch_guard import stretch_median
    stars, lab, n_flat = find(s_in, s_out, used, mono, sharpen)
    if not stars:
        return s_out, ""
    H, W = s_in.shape[:2]
    T = int(tile or WIN)
    step = T - 2 * HALO
    oy, ox, fh, fw = at or (0, 0, H, W)
    cells = {}                                                 # window -> its stars; the brightest star's window first
    for r in stars:
        cy, cx = (r[2] + r[3]) // 2, (r[4] + r[5]) // 2
        cells.setdefault(((cy + oy) // step, (cx + ox) // step), []).append(r)
    cap = max(4, int(np.ceil(SHARE * H * W / (T * T))))
    todo = list(cells.items())[:cap]
    if dark is None:
        dark = [float(m) and stretch_median(plane(0 if mono else c), float(m), SKY) for c, m in enumerate(meds[:3])]
    res = s_out.copy()
    done = 0
    for k in range(0, len(todo), max(1, int(batch))):
        if cancelled is not None and cancelled():
            return s_out, ""
        part, wins = todo[k:k + max(1, int(batch))], []
        for (gy, gx), _ in part:
            y0, x_0 = (max(0, min(max(0, min(g * step - HALO, F - T)) - o, L - T)) for g, F, o, L in ((gy, fh, oy, H), (gx, fw, ox, W)))
            w = _each(_stretch, _each(_unstretch, s_in[y0:y0 + T, x_0:x_0 + T], used, SKY0), dark, SKY)
            h_, w_ = w.shape[:2]
            if (h_, w_) != (T, T):                             # an image smaller than one window
                w = np.pad(w, ((0, T - h_), (0, T - w_), (0, 0)), mode="edge")
            wins.append((np.clip(w, 0.0, 1.0).astype(np.float32), y0, x_0))
        got = run([w[0] for w in wins])
        for (_, group), (_, y0, x_0), y in zip(part, wins, got):
            y = _each(_unstretch, y, dark, SKY)
            for (sc, _, a0, a1, b0, b1, j) in group:
                p0, p1, q0, q1 = max(0, a0 - 4), min(H, a1 + 4), max(0, b0 - 4), min(W, b1 + 4)
                if p0 < y0 or q0 < x_0 or p1 > y0 + T or q1 > x_0 + T:
                    continue
                q = np.s_[p0:p1, q0:q1]
                m = lab[q] == j
                new = y[p0 - y0:p1 - y0, q0 - x_0:q1 - x_0]
                chans = (0,) if mono else [c for c in range(3) if float(s_in[q][..., c][m].max()) > FLAT]
                pic, old = (_each(_unstretch, v[q], used, SKY0) for v in (s_in, res))
                if not (_score(pic, new, m, chans, sharpen) < sc
                        or _strays(pic, new, m, chans) < _strays(pic, old, m, chans)):
                    continue                                   # not better: the first run's star stays
                f = cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32)
                f = np.maximum(cv2.GaussianBlur(f, (0, 0), 1.0), m)[..., None]
                mix = np.clip(_each(_stretch, old + f * (new - old), used, SKY0), 0.0, 1.0)
                res[q] = np.where(f > 1e-3, mix, res[q])
                done += 1
    return res, f"{done} of {n_flat} bright star cores run again at a darker stretch"
