# src/setiastro/saspro/imageops/stretch_match.py
"""
Statistical Stretch, "Match to reference": stretch an image so that the result sits next
to another picture. No widget, no QApplication: the dialog, presets, the command line and
scripts all run this code (through tool_cores/stat_stretch.py).

  "background"  The plain stretch runs first, with every setting the user chose. Then the
                sky of the result is moved onto the sky of the reference, channel by
                channel, with Background Neutralization's own line: it turns around white,
                so highlights stay where the stretch put them. See _move_sky.
  "statistics"  The stretch itself is solved from the reference. Before curves / highlight
                compression, Statistical Stretch is one line in odds, odds(y) = y / (1 - y):

                    odds(y) = k * (x - b) / (1 - x)      b = black point,  k = strength

                b and k are fitted so the brightness percentiles of the result follow
                those of the reference. No setting is used but Linked channels, which for
                a colour image says whose colours to keep.

Why not a free curve through the percentile pairs (histogram matching)? It was measured
on real SHO masters: local contrast went up to 3-14 x the plain stretch in one place
(noise) and to 0 in another (a bright glow became a flat grey plate). Two parameters
cannot do either.

Percentiles are taken from local medians (4 x 4 blocks, then 5 x 5 blocks), not from
pixels: stars and pixel noise drop out, so a starless and a starry image, or a noisy O III
and a clean Ha, are compared by what is in the sky and in the nebula. 0.0 is no-data and
never counts.

How hard the reference was cut at black is copied too (BLACK_SHARE_V1). Percentiles of
local medians do not show it: a picture with 5 % of its pixels at 0 and one with none can
have the same ones. From _BLACK_FULL of the reference's pixels at black, b is the level that
puts the same share of this image's pixels at black, and only k is fitted. Up to _BLACK_FROM
b keeps clear of the sky's noise: an ordinary stretch leaves that much in a dark nebula, and
copying it onto a noisier image was measured to move the midtones away from the reference.
In between b goes from one to the other.
"""
from __future__ import annotations

import numpy as np

from setiastro.saspro.ops.tool_context import ToolFailed

MODES = ("off", "background", "statistics")

PERCENTILES = (0.1, 1.0, 5.0, 25.0, 50.0, 75.0, 95.0, 99.0, 99.9)
# the two ends count less: a handful of blocks decides them
_WEIGHTS = (0.3, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.7, 0.3)
_SKY_WEIGHT = 4.0       # "statistics": the sky patch counts as this many percentiles
_GUARD_SIGMA = 2.0      # "statistics": the black point stays this many noise sigmas below the sky
_BLACK_FROM = 0.005     # "statistics": up to this share of black pixels the reference was not cut hard,
_BLACK_FULL = 0.02      # and from this share on the same share of the result is black
_BLOCK = 4
_SHORT_SIDE = 1536      # the statistics use a subsample of about this many rows / columns
FLOOR = 1.0 / 65535.0   # real pixels at or below the black point: black, but not "no data"
_SKY_MIN = 0.002        # a reference sky darker than this cannot be aimed at
DARK_SKY = 0.02         # below this the reference's sky counts as crushed / not stretched


def normalize_mode(value) -> str:
    """'off' / 'background' / 'statistics' from whatever a preset holds."""
    v = str(value or "off").strip().lower()
    if v in ("", "none", "false", "0", "no"):
        return "off"
    if v not in MODES:
        raise ToolFailed(f"Statistical Stretch: unknown match mode {value!r} (use {', '.join(MODES)}).")
    return v


def _odds(y):
    y = np.clip(y, 1e-6, 1.0 - 1e-6)
    return y / (1.0 - y)


def _un_odds(o):
    o = np.maximum(o, 0.0)
    return o / (1.0 + o)


def _curve(x, b, k):
    """The stretch before curves / highlight compression."""
    x = np.asarray(x, dtype=np.float64)
    return _un_odds(k * np.maximum(x - b, 0.0) / np.maximum(1.0 - x, 1e-9))


# --------------------------------------------------------------------------------------
# what one image looks like
# --------------------------------------------------------------------------------------
class Look:
    """
    The statistics of one image: a regular subsample of it, the medians of its 4 x 4 blocks
    and a star-free map of those (`calm`), per plane ("lum" = mean of the channels,
    0 / 1 / 2 = a channel). Holds no reference to the image.
    """

    def __init__(self, img: np.ndarray):
        a = np.asarray(img)
        if a.ndim == 3 and a.shape[2] == 1:
            a = a[..., 0]
        if a.ndim == 3 and a.shape[2] > 3:
            a = a[..., :3]
        if a.ndim not in (2, 3) or min(a.shape[:2]) < 1 or (a.ndim == 3 and a.shape[2] != 3):
            raise ToolFailed(f"Match to reference needs a mono or RGB image, not one of shape {np.shape(img)}.")
        self.shape = (int(a.shape[0]), int(a.shape[1]))
        self.step = max(1, min(self.shape) // _SHORT_SIDE)
        short = min(self.shape) // self.step
        self.block = _BLOCK if short >= 40 * _BLOCK else 2 if short >= 80 else 1
        s = np.array(a[::self.step, ::self.step], dtype=np.float32, order="C", copy=True)
        good = np.isfinite(s)
        data = (good & (s != 0.0))
        if s.ndim == 3:
            data = data.any(axis=2) & good.all(axis=2)
        s[~good] = 0.0
        self.samples = s
        self.mono = s.ndim == 2
        self.hole = self._no_data_regions(~data)
        if self.hole.any():
            # a dark patch of a stretched picture can be solid 0 too: black sky, not a hole
            from setiastro.saspro.imageops.black_sky import cut_sky
            self.hole &= ~cut_sky(s, data)
        self.data = data
        self._planes: dict = {}
        f = self.block
        self.map_shape = (s.shape[0] // f, s.shape[1] // f)
        self.ok = ~self._blocks(self.hole).any(axis=2)
        if not self.ok.any():
            raise ToolFailed("Match to reference: one of the two images has no pixels with data.")
        # where a block's neighbours have data too, so `calm` is not made of filled-in ones
        self.calm_ok = self.ok
        if self._smooths() and not self.ok.all():
            import cv2
            inner = cv2.erode(self.ok.astype(np.uint8), np.ones((5, 5), np.uint8), borderValue=1).astype(bool)
            if inner.any():
                self.calm_ok = inner

    @staticmethod
    def _no_data_regions(zero: np.ndarray) -> np.ndarray:
        """Zeros that form an area (a border, a missing panel). A lone 0.0 inside the
        picture is a pixel some earlier step clipped to black, and it counts as black."""
        if not zero.any() or min(zero.shape) < 5:
            return zero
        import cv2
        return cv2.morphologyEx(zero.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8),
                                borderType=cv2.BORDER_REPLICATE).astype(bool)

    def _blocks(self, a: np.ndarray) -> np.ndarray:
        """(rows, columns, samples of the block) of a 2-D array."""
        f, (h, w) = self.block, self.map_shape
        return a[:h * f, :w * f].reshape(h, f, w, f).transpose(0, 2, 1, 3).reshape(h, w, f * f)

    def _smooths(self) -> bool:
        return min(self.map_shape) >= 15

    def block_medians(self, plane2d: np.ndarray) -> np.ndarray:
        if self.block == 1:
            return plane2d
        return np.median(self._blocks(plane2d), axis=2).astype(np.float32)

    def calm(self, medians: np.ndarray) -> np.ndarray:
        """The block medians without stars: each the median of the 5 x 5 blocks around it."""
        if not self._smooths():
            return medians
        import cv2
        m = np.where(self.ok, medians, np.median(medians[self.ok])).astype(np.float32)
        return cv2.medianBlur(m, 5)

    def plane(self, name) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(subsample, block medians, calm map) of one plane, all 2-D."""
        got = self._planes.get(name)
        if got is not None:
            return got
        s = self.samples
        if self.mono:
            p = s
        elif name == "lum":
            p = s.mean(axis=2, dtype=np.float32)
        else:
            p = np.ascontiguousarray(s[..., int(name)])
        m = self.block_medians(p)
        got = (p, m, self.calm(m))
        self._planes[name] = got
        return got

    def _values(self, names, where) -> np.ndarray:
        """Every sample of the planes `names` (one number per channel, not their mean) at the
        real pixels inside `where` (a mask, or None for all)."""
        real = ~self.hole if where is None else ~self.hole & where
        if self.mono:
            return self.samples[real]
        chans = [n for n in names if n in (0, 1, 2)] or [0, 1, 2]
        return self.samples[real][:, chans].ravel()

    def black_share(self, names, where=None) -> float:
        """The share of the real pixels that are black: 0, or the darkest 16-bit step."""
        v = self._values(names, where)
        return float(np.count_nonzero(v <= 1.01 * FLOOR)) / max(v.size, 1)

    def level_of_share(self, names, share: float, where=None) -> float:
        """The level with this share of the real pixels at or below it."""
        v = self._values(names, where)
        return float(np.partition(v, i := min(int(share * v.size), v.size - 1))[i]) if v.size else 0.0

    def in_box(self, plane2d: np.ndarray, box) -> np.ndarray:
        """The subsample's pixels inside a box of the block map, no-data left out."""
        y0, y1, x0, x1 = (v * self.block for v in box)
        return plane2d[y0:y1, x0:x1][~self.hole[y0:y1, x0:x1]]


_NOWHERE = 9.0      # the height of a block without data


def _height(m: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """
    How far each block is above the image's dark end: 0 = its 1st percentile, 1 = its 75th.
    Averaged over 5 x 5 blocks first, so that in an empty sky the noise does not decide where
    the sky is. Heights, not ranks: over a flat sky ranks are nothing but noise, and a faint
    glow in the other image would hardly count.
    """
    v = m[ok]
    if min(m.shape) >= 15:
        import cv2
        m = cv2.blur(np.where(ok, m, np.median(v)).astype(np.float32), (5, 5))
        v = m[ok]
    lo, hi = np.percentile(v, (1.0, 75.0))
    out = np.full(m.shape, _NOWHERE, dtype=np.float32)
    out[ok] = np.clip((v - lo) / max(hi - lo, 1e-9), 0.0, _NOWHERE - 1.0)
    return out


def _dark_box(height: np.ndarray):
    """Background Neutralization's automatic sample box, on a map of block heights."""
    from setiastro.saspro.tool_cores.background_neutral import auto_rect_box
    h, w = height.shape
    if min(h, w) < 30:                                  # too small for the 10 x 10 tile search
        return (0, h, 0, w)
    box = int(np.clip(round(0.04 * min(h, w)), 10, 50))
    x, y, bw, bh = auto_rect_box(np.repeat(height[..., None], 3, axis=2), box=box,
                                 margin=max(1, min(h, w) // 40))
    return (y, y + bh, x, x + bw)


def find_sky(target: Look, ref: Look):
    """
    (box in the target, box in the reference, True when both are the same place).
    Two images of the same size are taken to be registered: the sky is then a patch
    that is dark in BOTH, so a faint glow in one of them does not count as sky.
    """
    ht = _height(target.plane("lum")[2], target.ok)
    hr = _height(ref.plane("lum")[2], ref.ok)
    if target.shape == ref.shape:
        both = np.maximum(ht, hr)
        b = _dark_box(both)
        here = np.s_[b[0]:b[1], b[2]:b[3]]
        # dark enough in both: below the median of each (their dark areas may not overlap)
        if all(np.median(h[here]) <= np.median(h[ok]) for h, ok in ((ht, target.ok), (hr, ref.ok))):
            return b, b, True
    return _dark_box(ht), _dark_box(hr), False


class _Plane:
    """The numbers the solvers use, for one plane of the target."""

    def __init__(self, look: Look, name, box, ok):
        s, m, calm = look.plane(name)
        inside = look.in_box(s, box)
        if inside.size == 0:
            inside = s[~look.hole]
        self.sky = float(np.median(inside))
        # pixel noise: what is left of the pixels once the local (block) level is gone
        f = look.block
        y0, y1, x0, x1 = box
        if f > 1:
            res = look._blocks(s)[y0:y1, x0:x1] - m[y0:y1, x0:x1, None]
            res = res[look.ok[y0:y1, x0:x1]]
        else:
            res = inside - self.sky
        self.noise = 1.4826 * float(np.median(np.abs(res))) if res.size else 0.0
        self.median = float(np.median(s[~look.hole]))
        self.pct = np.percentile(calm[ok], PERCENTILES)

    def black_guard(self, sigmas: float) -> float:
        """The highest black point that keeps the sky's own noise off zero."""
        return self.sky - max(sigmas * self.noise, 1e-3 * abs(self.sky), 1e-7)


# --------------------------------------------------------------------------------------
# the two rules
# --------------------------------------------------------------------------------------
def _move_sky(out: np.ndarray, src: np.ndarray, sky, aim) -> None:
    """
    Move the sky of a stretched image, per channel and in place, from `sky` to `aim`.

    At the sky level and above it is the line Background Neutralization uses,
        y' = 1 - (1 - y) * g,     g = (1 - aim) / (1 - sky)
    white stays white, and everything else moves less the brighter it is. Where the sky
    goes down that line would push its darker half below 0 and clip the noise, so below the
    sky it carries on as a power curve that reaches 0 only at 0 and has the same slope at
    the sky: y' = aim * (y / sky) ** (g * sky / aim). Where the sky goes up nothing can
    clip, and the line is used throughout.
    0.0 is no-data and stays 0.0.
    """
    from setiastro.saspro.widgets.image_utils import run_row_blocks
    planes = [out] if out.ndim == 2 else [out[..., c] for c in range(out.shape[2])]
    source = np.asarray(src).reshape(out.shape)
    sources = [source] if out.ndim == 2 else [source[..., c] for c in range(out.shape[2])]
    for y, x, s, t in zip(planes, sources, (float(v) for v in sky), (float(v) for v in aim)):
        s = min(max(s, 0.0), 1.0 - 1e-6)
        g = (1.0 - t) / (1.0 - s)
        down = t < s

        def _rows(r0, r1, y=y, x=x, s=s, t=t, g=g, down=down):
            a = y[r0:r1]
            v = 1.0 - (1.0 - a) * np.float32(g)
            if down:
                low = a < s
                v[low] = np.float32(t) * np.power(np.maximum(a[low], 0.0) / np.float32(s), np.float32(g * s / t))
            else:
                v[x[r0:r1] == 0.0] = 0.0
            np.clip(v, 0.0, 1.0, out=v)
            a[...] = v

        run_row_blocks(y.shape[0], _rows)


def _statistics_curve(pl: _Plane, want: np.ndarray, sky: float, ceiling: float | None = None,
                      black: float | None = None) -> tuple[float, float]:
    """
    (b, k) whose curve takes this plane's percentiles closest to `want`, the sky patch
    included. Robust (large misses count linearly): one end of the histogram with something
    the other picture does not have, a glow or a bright core, cannot drag the rest along.
    A grid search that zooms in; always the same answer for the same images.
    `black` = a black point that is already decided: only k is fitted then.
    """
    x = np.append(pl.pct, pl.sky)
    y = np.append(np.asarray(want, dtype=np.float64), sky)
    w = np.append(_WEIGHTS, _SKY_WEIGHT)
    top = pl.black_guard(_GUARD_SIGMA) if ceiling is None else min(pl.black_guard(_GUARD_SIGMA), ceiling)
    span = max(float(pl.pct[7] - pl.pct[1]), 4.0 * pl.noise, 1e-6)
    # d = distance from the sky down to the black point, never less than the guard and
    # never below 0.0 (b >= 0 is what keeps 0.0 pixels at 0.0)
    d_hi = max(pl.sky, 2e-9)
    d_lo = min(max(pl.sky - top, 1e-9), d_hi * 0.999)
    lo, hi = np.log(max(d_lo, min(1e-4 * span, d_hi * 0.5), 1e-9)), np.log(d_hi)

    def cost(b, k):
        r = (_curve(x, b[..., None], k[..., None]) - y) / 0.02
        return (w * (np.sqrt(1.0 + r * r) - 1.0)).sum(axis=-1)

    j = int(np.argmin(np.abs(y[:9] - 0.35)))            # start strengths from a mid-tone pair
    if black is not None:
        k0, dk = float(np.log(_odds(y[j]) * (1.0 - x[j]) / max(x[j] - black, 1e-3 * span))), 0.25
        for z in range(8):
            lk = k0 + dk * np.arange(-20, 21)
            k0, dk = float(lk[int(np.argmin(cost(np.full(lk.shape, black), np.exp(lk))))]), dk / 5.0
        return float(black), float(np.exp(k0))

    grid = np.linspace(lo, hi, 41)
    mid = np.log(_odds(y[j])[()] * (1.0 - x[j]) / np.maximum(x[j] - (pl.sky - np.exp(grid)), 1e-3 * span))
    dg, dk = (hi - lo) / 40.0, 0.25
    lk = mid[:, None] + dk * np.arange(-20, 21)[None]
    for z in range(8):
        d = np.exp(grid)
        b = np.maximum(pl.sky - d, 0.0)
        c = cost(np.repeat(b[:, None], lk.shape[1], axis=1), np.exp(lk))
        i, n = np.unravel_index(int(np.argmin(c)), c.shape)
        g0, k0 = grid[i], lk[i, n]
        dg, dk = dg / 5.0, dk / 5.0
        grid = np.clip(g0 + dg * np.arange(-10, 11), lo, hi)
        lk = np.repeat((k0 + dk * np.arange(-20, 21))[None], grid.size, axis=0)
    return float(max(pl.sky - np.exp(g0), 0.0)), float(np.exp(k0))


# --------------------------------------------------------------------------------------
# running it
# --------------------------------------------------------------------------------------
def _levels(kind: str, curves: dict, planes: dict) -> tuple[dict, float]:
    """(levels for imageops.stretch, the median the result will have)."""
    med = [float(_curve(planes[n].median, *curves[n])) for n in curves]
    t = float(np.clip(np.mean(med), 0.001, 0.99))
    ot = float(_odds(t))
    # the stretch takes "this rescaled level goes to t": for strength k that level has odds t / k
    pair = {n: (b, float(_un_odds(ot / k))) for n, (b, k) in curves.items()}
    if kind == "unlinked":
        return {"unlinked": (np.array([pair[c][0] for c in range(3)], dtype=np.float32),
                             np.array([pair[c][1] for c in range(3)], dtype=np.float32))}, t
    return pair, t


def match_stretch(img: np.ndarray, reference: np.ndarray, p: dict, mode: str, *,
                  info: dict | None = None, target_look: Look | None = None,
                  reference_look: Look | None = None) -> np.ndarray:
    """
    Stretch `img` so that it matches `reference`. `p` = the resolved Statistical Stretch
    parameters. `info["match"]` receives the solved numbers. A `Look` made earlier from the
    same image can be handed in (the dialog keeps them between previews).
    """
    mode = normalize_mode(mode)
    if mode == "off":
        raise ValueError("match_stretch: nothing to match")
    a = target_look or Look(img)
    r = reference_look or Look(reference)
    where = find_sky(a, r)
    return (_background if mode == "background" else _statistics)(img, p, a, r, where, {} if info is None else info)


def _reference_sky(r: Look, box, names) -> list:
    """The sky of the reference for each plane of the target: the same channel, or the
    brightness where the reference or the target has no channels to compare."""
    out = []
    for n in names:
        s = r.plane(n if n in (0, 1, 2) and not r.mono else "lum")[0]
        inside = r.in_box(s, box)
        out.append(float(np.median(inside if inside.size else s[~r.hole])))
    return out


def _note(mode, a: Look, r: Look, where, names, **more) -> dict:
    """What both modes report: where the sky was measured, and the numbers in `more`."""
    box, _, same = where
    f = a.step * a.block
    return dict(mode=mode, planes=["RGB"[n] if n in (0, 1, 2) else str(n) for n in names],
                sky_box=[int(box[2] * f), int(box[0] * f), int((box[3] - box[2]) * f), int((box[1] - box[0]) * f)],
                same_place=bool(same), same_size=bool(a.shape == r.shape), **more)


def _background(img, p: dict, a: Look, r: Look, where, info: dict) -> np.ndarray:
    """The stretch as the user set it, then its sky moved onto the reference's."""
    from setiastro.saspro.tool_cores.stat_stretch import stat_stretch_array
    out = np.array(stat_stretch_array(img, p, info=info), dtype=np.float32)
    names = ["mono"] if a.mono else [0, 1, 2]
    want = _reference_sky(r, where[1], names)
    before = _measure(out, a, where[0], names)
    _move_sky(out, img, before, [max(v, _SKY_MIN) for v in want])
    black = _floor_real_pixels(out, img)
    info["match"] = _note(
        "background", a, r, where, names,
        reference_sky=[round(v, 5) for v in want], stretched_sky=[round(v, 5) for v in before],
        result_sky=[round(v, 5) for v in _measure(out, a, where[0], names)],
        result_median=round(float(np.median(out[::a.step, ::a.step][~a.hole])), 5), black_share=round(black, 6))
    return out


def _statistics(img, p: dict, a: Look, r: Look, where, info: dict) -> np.ndarray:
    """The stretch whose brightness percentiles follow the reference's."""
    from setiastro.saspro.tool_cores.stat_stretch import stat_stretch_array
    q = dict(p, luma_only=False, normalize=False, apply_curves=False, hdr_compress=False, no_black_clip=False)
    kind = "mono" if a.mono else "linked" if p["linked"] else "unlinked"
    box = where[0]
    ok_a, ok_r = a.calm_ok, r.calm_ok
    real = None                                         # where both have data, pixel by pixel
    if a.shape == r.shape and (ok_a & ok_r).any():      # registered: the same places in both
        ok_a = ok_r = ok_a & ok_r
        real = ~(a.hole | r.hole)
    names = [0, 1, 2] if kind == "unlinked" else [kind]
    planes = {n: _Plane(a, n if n in (0, 1, 2) else "lum", box, ok_a) for n in names}
    want = dict(zip(names, _reference_sky(r, where[1], names)))
    pct = {n: np.percentile(r.plane(n if n in (0, 1, 2) and not r.mono else "lum")[2][ok_r], PERCENTILES) for n in names}
    # one black point for three channels: keep it below the darkest channel's sky too
    ceiling = (min(_Plane(a, c, box, ok_a).black_guard(_GUARD_SIGMA) for c in range(3)) if kind == "linked" else None)
    goal = {n: (pct[n], want[n]) for n in names}
    # BLACK_SHARE_V1: as much of this image at black as the reference has there
    share = {n: r.black_share([n], real) for n in names}
    hard = {n: float(np.clip((share[n] - _BLACK_FROM) / (_BLACK_FULL - _BLACK_FROM), 0.0, 1.0)) for n in names}
    level = {n: a.level_of_share([n], share[n], real) if hard[n] else 0.0 for n in names}

    def _solve(n):
        b, k = _statistics_curve(planes[n], *goal[n], ceiling) if hard[n] < 1.0 else (0.0, 1.0)
        if hard[n]:
            b, k = _statistics_curve(planes[n], *goal[n], ceiling, b + hard[n] * (level[n] - b))
        return b, k

    curves = {n: _solve(n) for n in names}
    if kind == "linked":
        # the fit knows the curve of the mean; the mean of the stretched colours is a
        # little different, so look at that and aim again
        blocks = np.stack([a.plane(c)[2] for c in range(3)], axis=2)
        sky_px = _sky_pixels(a, box)
        for _ in range(3):
            lv, t = _levels(kind, curves, planes)
            run = lambda px: stat_stretch_array(px, dict(q, target_median=t), levels=lv).mean(axis=2)   # noqa: E731
            got, got_sky = np.percentile(run(blocks)[ok_a], PERCENTILES), float(np.median(run(sky_px)))
            (g, s), n = goal[kind], kind
            goal[n] = (_un_odds(_odds(g) * _odds(pct[n]) / _odds(got)),
                       float(_un_odds(_odds(s) * _odds(want[n]) / _odds(got_sky))))
            curves[n] = _solve(n)

    lv, t = _levels(kind, curves, planes)
    out = stat_stretch_array(img, dict(q, target_median=t), info=info, levels=lv)
    floored = _floor_real_pixels(out, img)
    info["match"] = _note(
        "statistics", a, r, where, names,
        reference_sky=[round(want[n], 5) for n in names], result_sky=[round(v, 5) for v in _measure(out, a, box, names)],
        black_point=[float(curves[n][0]) for n in names], strength=[float(curves[n][1]) for n in names],
        linear_sky=[planes[n].sky for n in names], sky_noise=[planes[n].noise for n in names],
        result_median=round(t, 5), black_share=round(floored, 6),
        reference_black_share=round(float(np.mean([share[n] for n in names])), 6),
        black_copied=max(hard.values()), percentiles=list(PERCENTILES),
        image_values=[[float(v) for v in planes[n].pct] for n in names],        # before the stretch
        reference_values=[[round(float(v), 5) for v in pct[n]] for n in names],
        result_values=_result_percentiles(out, a, ok_a, kind))
    return out


def _sky_pixels(a: Look, box) -> np.ndarray:
    """The sky patch of a colour image as a tiny two-column image for the solver."""
    px = a.in_box(a.samples, box)
    if px.shape[0] == 0:
        px = a.samples[~a.hole]
    px = px[::max(1, px.shape[0] // 6000)]
    if px.shape[0] % 2:
        px = np.concatenate([px, px[-1:]])
    if px.shape[0] < 4:
        px = np.concatenate([px, px])
    return px.reshape(-1, 2, 3)


def _measure(out: np.ndarray, a: Look, box, names) -> list:
    """The sky of the stretched picture per plane, at the pixels the target's sky came from."""
    f, s = a.block, a.step
    y0, y1, x0, x1 = (v * f for v in box)
    hole = a.hole[y0:y1, x0:x1]
    o = out[::s, ::s][y0:y1, x0:x1][~hole]
    if o.shape[0] == 0:
        o = out[::s, ::s][~a.hole]
    if len(names) == 3:
        return [float(np.median(o[:, c])) for c in range(3)]
    return [float(np.median(o if o.ndim == 1 else o.mean(axis=1)))]


def _result_percentiles(out: np.ndarray, a: Look, ok, kind: str) -> list:
    o = out[::a.step, ::a.step]
    if o.ndim == 3 and kind != "unlinked":
        o = o.mean(axis=2, dtype=np.float32)
    rows = [o] if o.ndim == 2 else [o[..., c] for c in range(3)]
    return [[round(float(v), 5) for v in np.percentile(a.calm(a.block_medians(c))[ok], PERCENTILES)] for c in rows]


def _floor_real_pixels(out: np.ndarray, img: np.ndarray) -> float:
    """0.0 means no data, so a real pixel at or below the black point becomes the darkest
    16-bit step instead, and nothing real is darker. In place. Returns the share of such values."""
    from setiastro.saspro.widgets.image_utils import run_row_blocks
    src = np.asarray(img)
    if src.shape != out.shape:
        src = src.reshape(out.shape)
    n = []

    def _rows(r0, r1):
        o = out[r0:r1]
        m = (o < FLOOR) & (src[r0:r1] > 0.0)
        c = int(np.count_nonzero(m))
        if c:
            o[m] = FLOOR
            n.append(c)

    run_row_blocks(out.shape[0], _rows)
    return float(sum(n)) / max(out.size, 1)
