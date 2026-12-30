# src/setiastro/saspro/imageops/stretch_match.py
"""
Statistical Stretch, "Match to reference": solve the stretch so that the result sits
next to another picture. No widget, no QApplication: the dialog, presets, the command
line and scripts all run this code (through tool_cores/stat_stretch.py).

The curve stays the tool's own. Before curves / highlight compression, Statistical Stretch
is one line in odds, odds(y) = y / (1 - y):

    odds(y) = k * (x - b) / (1 - x)          b = black point,  k = strength

so everything the plain rule chooses (Target median, Black point sigma) comes down to the
two numbers b and k. Matching only chooses other values for them:

  "background"  The sky of the result lands on the sky of the reference. The user's
                settings keep deciding how strong the stretch is. One unknown, solved
                through the real stretch, so curves, highlight compression and
                luminance-only are all accounted for.
  "statistics"  b and k are fitted so the brightness percentiles of the result follow
                those of the reference; Target median, Black point sigma, curves and
                highlight compression are not used.

"Normalize" is ignored in both: it divides by the one brightest pixel, which would move
the sky away from the reference again.

Why not a free curve through the percentile pairs (histogram matching)? It was measured
on real SHO masters: local contrast went up to 3-14 x the plain stretch in one place
(noise) and to 0 in another (a bright glow became a flat grey plate). Two parameters
cannot do either.

Percentiles are taken from local medians (4 x 4 blocks, then 5 x 5 blocks), not from
pixels: stars and pixel noise drop out, so a starless and a starry image, or a noisy O III
and a clean Ha, are compared by what is in the sky and in the nebula. 0.0 is no-data and
never counts.
"""
from __future__ import annotations

import numpy as np

from setiastro.saspro.ops.tool_context import ToolFailed

MODES = ("off", "background", "statistics")

PERCENTILES = (0.1, 1.0, 5.0, 25.0, 50.0, 75.0, 95.0, 99.0, 99.9)
# the two ends count less: a handful of blocks decides them
_WEIGHTS = (0.3, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.7, 0.3)
_SKY_WEIGHT = 4.0       # "statistics": the sky patch counts as this many percentiles
_CONTRAST_MIX = 0.5     # "background": see _background_curve (0 = keep the distance to black, 1 = the contrast)
_GUARD_SIGMA = 2.0      # the black point stays this many noise sigmas below the sky
_LOWER_HALF = 0.59      # the tool's lower-half noise estimate / the real sigma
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
    0 / 1 / 2 = a channel, ("luma", mode) = the luminance a luminance-only stretch works on).
    Holds no reference to the image.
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
        elif isinstance(name, tuple):
            from setiastro.saspro.imageops.stretch import _estimate_noise_sigma_per_channel
            from setiastro.saspro.luminancerecombine import compute_luminance, resolve_luma_profile_weights
            method, w, _ = resolve_luma_profile_weights(name[1])
            ns = _estimate_noise_sigma_per_channel(s) if method == "snr" else None
            p = compute_luminance(s, method=method, weights=w, noise_sigma=ns)
        else:
            p = np.ascontiguousarray(s[..., int(name)])
        m = self.block_medians(p)
        got = (p, m, self.calm(m))
        self._planes[name] = got
        return got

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
        from setiastro.saspro.imageops.stretch import _robust_sigma_lower_half_fast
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
        self.tool_noise = float(_robust_sigma_lower_half_fast(inside))
        v = s[~look.hole]
        self.median = float(np.median(v))
        self.frame_noise = float(_robust_sigma_lower_half_fast(v))
        real = v[v > 0.0]
        self.minimum = float(real.min()) if real.size else 0.0
        self.pct = np.percentile(calm[ok], PERCENTILES)

    def black_guard(self, sigmas: float) -> float:
        """The highest black point that keeps the sky's own noise off zero."""
        return self.sky - max(sigmas * self.noise, 1e-3 * abs(self.sky), 1e-7)


# --------------------------------------------------------------------------------------
# the two rules
# --------------------------------------------------------------------------------------
def _noise_limit(pl: _Plane, p: dict) -> float:
    """The highest black point "background" uses. A Black point sigma below the default
    range is the user asking to clip more of the noise, so it lowers the guard with it."""
    return pl.black_guard(min(_GUARD_SIGMA, _LOWER_HALF * float(p["blackpoint_sigma"])))


def _background_curve(pl: _Plane, p: dict, sky: float, ceiling: float | None = None) -> tuple[float, float]:
    """
    (b, k) that put this plane's sky on `sky`. With the sky fixed one number is still
    free, the strength. Two answers use the user's settings directly:
      * the contrast the plain stretch has (Target median and Black point sigma), or
      * the distance from the sky to black the plain stretch has (Black point sigma).
    They agree when the plain stretch already lands on the reference. Otherwise the first
    clips sky noise when the sky has to come down a long way, and the second flattens the
    faint signal; half way between them (in log strength) does neither.
    """
    sig = float(p["blackpoint_sigma"])
    plain_b = pl.minimum if p["no_black_clip"] else max(pl.minimum, pl.median - sig * pl.frame_noise)
    o = float(_odds(sky))
    k_contrast = float(_odds(p["target_median"])) * (1.0 - pl.median) / max(pl.median - plain_b, 1e-7)
    near_b = min(plain_b, max(pl.minimum, pl.sky - sig * max(pl.tool_noise, 0.25 * pl.frame_noise)))
    k_distance = o * (1.0 - pl.sky) / max(pl.sky - near_b, 1e-7)
    k = float(k_contrast ** _CONTRAST_MIX * k_distance ** (1.0 - _CONTRAST_MIX))
    b = pl.sky - o * (1.0 - pl.sky) / k
    top = _noise_limit(pl, p)
    if ceiling is not None:
        top = min(top, ceiling)
    if p["no_black_clip"]:
        top = min(top, pl.minimum)
    b = max(0.0, min(b, top))
    return b, o * (1.0 - pl.sky) / max(pl.sky - b, 1e-9)


def _statistics_curve(pl: _Plane, want: np.ndarray, sky: float, ceiling: float | None = None) -> tuple[float, float]:
    """
    (b, k) whose curve takes this plane's percentiles closest to `want`, the sky patch
    included. Robust (large misses count linearly): one end of the histogram with something
    the other picture does not have, a glow or a bright core, cannot drag the rest along.
    A grid search that zooms in; always the same answer for the same images.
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

    grid = np.linspace(lo, hi, 41)
    j = int(np.argmin(np.abs(y[:9] - 0.35)))            # start strengths from a mid-tone pair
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
    med = [float(_curve(planes[n].median, *curves[n])) for n in curves if n != "luma"]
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
    from setiastro.saspro.tool_cores.stat_stretch import stat_stretch_array
    a = target_look or Look(img)
    r = reference_look or Look(reference)
    colour = not a.mono
    kind = ("mono" if not colour else "luma" if p["luma_only"] else "linked" if p["linked"] else "unlinked")
    box_a, box_r, same = find_sky(a, r)
    ok_a, ok_r = a.calm_ok, r.calm_ok
    if a.shape == r.shape and (ok_a & ok_r).any():      # registered: the same places in both
        ok_a = ok_r = ok_a & ok_r

    # which plane of the reference each plane of the target is compared with
    if kind == "unlinked":
        names = {c: (c if not r.mono else "lum") for c in range(3)}
    elif kind == "luma":
        names = {"linked": "lum", "luma": "lum"}
    else:
        names = {kind: "lum"}
    planes = {n: _Plane(a, {"mono": "lum", "linked": "lum", "luma": ("luma", p["luma_mode"])}.get(n, n), box_a, ok_a)
              for n in names}
    ref_sky, ref_pct = {}, {}
    for n in set(names.values()):
        s, _, calm = r.plane(n)
        inside = r.in_box(s, box_r)
        ref_sky[n] = float(np.median(inside if inside.size else s[~r.hole]))
        ref_pct[n] = np.percentile(calm[ok_r], PERCENTILES)
    want = {n: ref_sky[v] for n, v in names.items()}
    aim = {n: max(v, _SKY_MIN) for n, v in want.items()}

    q = dict(p, normalize=False)
    ceiling = None
    if kind in ("linked", "luma"):
        # one black point for three channels: keep it below the darkest channel's sky too
        ceiling = min(_Plane(a, c, box_a, ok_a).black_guard(_GUARD_SIGMA) for c in range(3))
    cap = {n: ceiling if n == "linked" else None for n in names}
    sky_px = _sky_pixels(a, box_a)

    def sky_after(curves):
        lv, t = _levels(kind, curves, planes)
        o = stat_stretch_array(sky_px, dict(q, target_median=t), levels=lv)
        if kind == "unlinked":
            return {c: float(np.median(o[..., c])) for c in range(3)}
        v = float(np.median(o if o.ndim == 2 else o.mean(axis=2)))
        return {n: v for n in names}

    if mode == "background":
        def curves_at(level):
            return {n: _background_curve(pl, p, level[n], cap[n]) for n, pl in planes.items()}
        curves = curves_at(_solve_level(aim, lambda level: sky_after(curves_at(level))))
    else:
        q.update(apply_curves=False, hdr_compress=False)
        goal = {n: (ref_pct[names[n]], want[n]) for n in names}
        curves = {n: _statistics_curve(pl, *goal[n], cap[n]) for n, pl in planes.items()}
        if kind in ("linked", "luma"):
            # the fit knows the curve of the luminance; the luminance of the stretched
            # colours is a little different, so look at that and aim again
            blocks = np.stack([a.plane(c)[2] for c in range(3)], axis=2)
            for _ in range(3):
                lv, t = _levels(kind, curves, planes)
                o = stat_stretch_array(blocks, dict(q, target_median=t), levels=lv).mean(axis=2)
                got, got_sky = np.percentile(o[ok_a], PERCENTILES), sky_after(curves)
                goal = {n: (_un_odds(_odds(g) * _odds(ref_pct[names[n]]) / _odds(got)),
                            float(_un_odds(_odds(s) * _odds(want[n]) / _odds(got_sky[n]))))
                        for n, (g, s) in goal.items()}
                curves = {n: _statistics_curve(pl, *goal[n], cap[n]) for n, pl in planes.items()}

    lv, t = _levels(kind, curves, planes)
    call: dict = {}
    out = stat_stretch_array(img, dict(q, target_median=t), info=call, levels=lv)
    black = _floor_real_pixels(out, img)
    if info is not None:
        got = _measure(out, a, box_a, kind)
        keys = list(names)
        f = a.step * a.block
        info["calls"] = call.get("calls", [])
        info["match"] = dict(
            mode=mode, planes=[str(n) if n not in (0, 1, 2) else "RGB"[n] for n in keys],
            reference_sky=[round(want[n], 5) for n in keys], result_sky=[round(got[n], 5) for n in keys],
            black_point=[float(curves[n][0]) for n in keys], strength=[float(curves[n][1]) for n in keys],
            linear_sky=[planes[n].sky for n in keys], sky_noise=[planes[n].noise for n in keys],
            result_median=round(t, 5), black_share=round(black, 6),
            # "background": any stronger and the sky's own noise would turn black
            at_noise_limit=bool(mode == "background" and not p["no_black_clip"] and any(
                curves[n][0] >= _noise_limit(planes[n], p) - 1e-9 for n in keys)),
            sky_box=[int(box_a[2] * f), int(box_a[0] * f), int((box_a[3] - box_a[2]) * f), int((box_a[1] - box_a[0]) * f)],
            same_place=bool(same), same_size=bool(a.shape == r.shape),
            percentiles=list(PERCENTILES),
            reference_values=[[round(float(v), 5) for v in ref_pct[names[n]]] for n in keys],
            result_values=_result_percentiles(out, a, ok_a, kind),
        )
    return out


def _solve_level(aim: dict, sky_after) -> dict:
    """The level each sky must have before curves / highlight compression / the luminance
    blend so that it ends on `aim`. Steps in log odds; bracketed, so it cannot run away."""
    u = lambda v: float(np.log(_odds(v)))                               # noqa: E731
    goal = {n: u(v) for n, v in aim.items()}
    t = dict(goal)
    lo, hi = {n: -14.0 for n in aim}, {n: 8.0 for n in aim}
    best, best_err = dict(t), np.inf
    for _ in range(24):
        got = sky_after({n: float(_un_odds(np.exp(v))) for n, v in t.items()})
        err = max(abs(got[n] - aim[n]) for n in aim)
        if err < best_err:
            best, best_err = dict(t), err
        if err < 1e-4:
            break
        for n in aim:
            miss = goal[n] - u(max(got[n], 1e-6))
            if miss > 0:
                lo[n] = max(lo[n], t[n])
            else:
                hi[n] = min(hi[n], t[n])
            step = t[n] + miss
            t[n] = step if lo[n] < step < hi[n] else 0.5 * (lo[n] + hi[n])
    return {n: float(_un_odds(np.exp(v))) for n, v in best.items()}


def _sky_pixels(a: Look, box) -> np.ndarray:
    """The sky patch as a tiny two-column image for the solver."""
    px = a.in_box(a.samples, box)
    if px.shape[0] == 0:
        px = a.samples[~a.hole]
    px = px[::max(1, px.shape[0] // 6000)]
    if px.shape[0] % 2:
        px = np.concatenate([px, px[-1:]])
    if px.shape[0] < 4:
        px = np.concatenate([px, px])
    return px.reshape(-1, 2) if a.mono else px.reshape(-1, 2, 3)


def _measure(out: np.ndarray, a: Look, box, kind: str) -> dict:
    """The sky of the stretched picture, at the same pixels the target's sky came from."""
    f, s = a.block, a.step
    y0, y1, x0, x1 = (v * f for v in box)
    hole = a.hole[y0:y1, x0:x1]
    o = out[::s, ::s][y0:y1, x0:x1][~hole]
    if o.shape[0] == 0:
        return {n: 0.0 for n in ((0, 1, 2) if kind == "unlinked" else ("linked", "luma", "mono"))}
    if kind == "unlinked":
        return {c: float(np.median(o[:, c])) for c in range(3)}
    v = float(np.median(o if o.ndim == 1 else o.mean(axis=1)))
    return {"linked": v, "luma": v, "mono": v}


def _result_percentiles(out: np.ndarray, a: Look, ok, kind: str) -> list:
    o = out[::a.step, ::a.step]
    if o.ndim == 3 and kind != "unlinked":
        o = o.mean(axis=2, dtype=np.float32)
    rows = [o] if o.ndim == 2 else [o[..., c] for c in range(3)]
    r = [[round(float(v), 5) for v in np.percentile(a.calm(a.block_medians(c))[ok], PERCENTILES)] for c in rows]
    return r * 2 if kind == "luma" else r


def _floor_real_pixels(out: np.ndarray, img: np.ndarray) -> float:
    """0.0 means no data, so a real pixel at or below the black point becomes the
    darkest 16-bit step instead. In place. Returns the share of such values."""
    from setiastro.saspro.widgets.image_utils import run_row_blocks
    src = np.asarray(img)
    if src.shape != out.shape:
        src = src.reshape(out.shape)
    n = []

    def _rows(r0, r1):
        o = out[r0:r1]
        m = (o <= 0.0) & (src[r0:r1] > 0.0)
        c = int(np.count_nonzero(m))
        if c:
            o[m] = FLOOR
            n.append(c)

    run_row_blocks(out.shape[0], _rows)
    return float(sum(n)) / max(out.size, 1)
