# src/setiastro/saspro/tool_cores/_rgb_align_engine.py
"""
The RGB Align maths, with no thread and no widget: star detection, the transform
fits, the warps. `RGBAligner.align()` is the whole job. The tool core
(tool_cores/rgb_align.py) calls it; the dialog's RGBAlignWorker is this class
plus a QThread, signals and translated progress text.

Kept apart from the core so `--help` and the registry do not import SEP,
astroalign or OpenCV.
"""
from __future__ import annotations

import os

import numpy as np

from setiastro.saspro import astroalign
from setiastro.saspro.tool_cores import _channel_stars as _cs
from setiastro.saspro.sep_tiled import (
    ensure_pixstack, extract_small_first, waterfall_extract, STAR_LADDER,
)
import sep
sep.set_extract_pixstack(20000000)

import cv2

# try to reuse poly from star_alignment if present
try:
    from setiastro.saspro.star_alignment import PolynomialTransform
except Exception:
    PolynomialTransform = None

# the ring-free Lanczos of the stacking registration (see `_antiring`)
try:
    from setiastro.saspro.star_alignment import _warp_antiring, _build_antiring_mask
except Exception:
    _warp_antiring = None
    _build_antiring_mask = None


def _antiring(warp, ref: np.ndarray | None = None) -> np.ndarray:
    """One channel resampled with Lanczos-4 that does not ring beside stars.

    `warp(interp)` is the warp with the given cv2 interpolation flag.

    Plain Lanczos has negative side lobes. Beside a tight or clipped star they left
    single dark or bright pixels in the moved channel (cyan / yellow dots once the
    channels are back together) and now and then a negative pixel. This is the cure
    the stacking registration uses (`star_alignment._warp_antiring`): Lanczos held
    inside the local range of the bilinear warp, and the bilinear warp itself inside
    grown, feathered discs round bright stars.

    `ref`: a channel that is already on the output grid (green). The discs are then
    found in the brighter of it and this channel, so a star that is faint in this
    channel is covered too.

    For the star-matching models only. The planetary shifts keep plain Lanczos: a
    planet's disc would count as one huge bright star and come out bilinear, softer
    in red and blue than in the green that is never resampled.

    The price, measured 2026-12-26: bilinear spreads a star a little, and green is not
    resampled. On 2 px wide stars moved half a pixel the red peak drops about 10 %
    (its total light is kept); on stars 3 px and wider 1 - 3 %.
    """
    if _warp_antiring is None:
        return warp(cv2.INTER_LANCZOS4)
    lo = warp(cv2.INTER_LINEAR)
    try:
        seen = lo if ref is None or ref.shape != lo.shape else np.maximum(lo, ref)
        # sat_frac=0 and, below, ceiling=True: this tool keeps the 3 sigma disc and
        # the full envelope clamp it was tuned and checked with (2026-12-26); the
        # Stacking Suite's saturation rule and lower-limit-only clamp are not used here.
        mask = _build_antiring_mask(seen, sat_frac=0.0)
    except Exception:
        return warp(cv2.INTER_LANCZOS4)
    # _warp_antiring floors its result at zero. An image that holds values below zero
    # keeps them: lift both warps by the bilinear warp's own minimum, put it back after.
    low = min(float(lo.min()), 0.0)
    if low < 0.0:
        out = _warp_antiring(lambda: warp(cv2.INTER_LANCZOS4) - low, lambda: lo - low, ref_mask=mask,
                             ceiling=True)
        out += low
    else:
        out = _warp_antiring(lambda: warp(cv2.INTER_LANCZOS4), lambda: lo, ref_mask=mask,
                             ceiling=True)
    return out.astype(lo.dtype, copy=False)


def _translate_channel(ch: np.ndarray, dx: float, dy: float) -> np.ndarray:
    if cv2 is None:
        return ch
    H, W = ch.shape[:2]
    A = np.array([[1, 0, dx],
                [0, 1, dy]], dtype=np.float32)
    return cv2.warpAffine(
        ch, A, (W, H),
        flags=cv2.INTER_LANCZOS4,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )

def _planet_centroid(ch: np.ndarray, signal_floor: float = 0.05):
    """
    Return (cx, cy, effective_area) of the planet disc using an
    intensity-weighted centroid (centre of mass) over all pixels
    above `signal_floor` (fraction of the channel's own max).
 
    This is the same approach used in the planetary stacker — far more
    robust than Otsu thresholding because it:
      • Handles limb darkening naturally (bright limb still dominates)
      • Is not fooled by hot pixels (they add negligible mass)
      • Degrades gracefully when the planet fills most of the frame
      • Requires no morphological cleanup
 
    Returns None if too few signal pixels are found.
    """
    img = np.asarray(ch, dtype=np.float32)
 
    # Normalise to [0, 1] robustly
    ch_max = float(np.percentile(img, 99.5))
    ch_min = float(np.percentile(img,  0.5))
    if ch_max <= ch_min + 1e-9:
        return None
 
    norm = np.clip((img - ch_min) / (ch_max - ch_min), 0.0, 1.0)
 
    # Signal mask — pixels that are part of the planet
    mask = norm > signal_floor
    n_sig = int(np.count_nonzero(mask))
    if n_sig < 16:
        return None
 
    # Intensity-weighted centroid
    weights = norm * mask          # zero outside disc, brightness inside
    total_w = float(weights.sum())
    if total_w < 1e-9:
        return None
 
    h, w = img.shape[:2]
    cx = float((weights.sum(axis=0, dtype=np.float64) * np.arange(w)).sum() / total_w)
    cy = float((weights.sum(axis=1, dtype=np.float64) * np.arange(h)).sum() / total_w)
 
    return (cx, cy, float(n_sig))



# ─────────────────────────────────────────────────────────────────────

class RGBAlignCancelled(RuntimeError):
    """The user cancelled an alignment or trial run."""


class RGBAligner:
    """The alignment maths: plain Python, no thread, no widget. RGBAlignWorker adds the
    Qt thread and signals around it for the dialog; the tool core calls it directly."""
    EDGE_FRAC = 0.55      # 55% of max radius
    MIN_EDGE_PTS = 6      # want at least 6 out there
    EDGE_INNER_FRAC = 0.38   # toss center 38% radius
    MATCH_MAX_DIST = 10.0    # px, generous for CA
    MIN_MATCHES = 6

    # Every star model first pairs the brightest clean stars of each part of the
    # frame directly (_channel_stars; `_direct_pairs`): under a second on 26 MP and
    # no slower on a dense field. The two SEP searches below are for frames with
    # fewer than MIN_DIRECT_PAIRS such pairs, or whose channels do not line up.
    MIN_DIRECT_PAIRS = 40
    MIN_AGREEING = 0.6        # share of the pairs one homography must explain within 2.5 px
    WARP_TOGETHER_MAX = 80_000_000   # pixels: above this, red and blue are warped one at a time (memory)

    # EDGE's SEP detection steps sigma down this ladder and stops at the first
    # sigma that finds TARGET_STARS in green or TARGET_EDGE_MATCHES edge pairs.
    # The user's sigma is the floor. A fixed low sigma on a deep stack ran for
    # many minutes; a few hundred bright stars are plenty for a CA fit.
    SIGMA_LADDER = (100.0, 50.0, 20.0, 10.0, 5.0, 3.0)
    TARGET_STARS = 500
    TARGET_EDGE_MATCHES = 100
    # SEP holds the GIL for a whole extract() call, so one full-frame call froze
    # the GUI even from this thread (67 s at sigma 1 on a 9 MP frame). A sparse
    # rung is one call; a dense one goes tile by tile, which releases the GIL
    # between tiles and gives Cancel somewhere to land. On a 3008x3008 frame with
    # the GUI process's 20M pixel stack, one call held the GIL 0.8 s at 65k
    # pixels over threshold, 1.8 s at 114k, 4.1 s at 198k and 69 s at 1.76M.
    # Every call also pays ~0.2 s to allocate that stack, so tiles are not free.
    # sep_tiled.extract_strips was tried for the dense case and rejected: its
    # adaptive margin grows toward the whole frame when nebulosity crosses the
    # cuts (122 s, with one 40 s call, at sigma 1 on the same frame).
    ONE_CALL_MAX_ABOVE = 100_000
    DETECT_TILE = 768
    DETECT_PAD = 32       # overlap; each star is kept by the tile owning its centroid

    # Homography / Affine / Poly (and EDGE's fallback) fit the brightest
    # control points with astroalign. The GPU detector finds them in well under
    # a second. Its SEP fallback used a fixed sigma 5 (3 on the second pass):
    # ~40k sources on a 6248x4176 Ha master, 134 s with the GIL held 74 s per
    # pair (345 s / 189 s on the sigma-3 pass). The matcher only uses the
    # brightest max_control_points, so SEP steps down sep_tiled.STAR_LADDER
    # and stops at the first sigma that finds CP_TARGET_FACTOR times that many.
    CP_TARGET_FACTOR = 2


    def __init__(self, img: np.ndarray, model: str, sep_sigma: float = 3.0,
                 planet_floor: float = 0.05, *, trial: bool = False):
        self.img = img
        self.model = model
        self.sep_sigma = float(sep_sigma)
        self.planet_floor = float(planet_floor)
        self.trial = bool(trial)
        self.progress_cb = None      # (percent, message) -> None
        self.translate = None        # template -> translated template (the shortcut path's status text)


        self.r_xform = None
        self.b_xform = None
        self.r_pairs = None
        self.b_pairs = None

        self._cancel = False
        self._stage_pct = 0
        self._bkg_cache: dict = {}   # id(channel) -> (channel, background-subtracted, global rms)
        self._det_cache: dict = {}   # (id(channel), sigma) -> (channel, (N,2) points brightest first)
        self.waterfall: dict = {}    # label -> {"rungs": [(sigma, n_green, n_src, n_match)], "sigma": used}
        self.tile_failures = 0
        self._cp_cache: dict = {}    # (id(channel), backend, sigma, area, cp) -> (channel, points, sigma used)
        self._pk_cache: dict = {}    # id(channel) -> (channel, copy to measure on, _channel_stars.Peaks)
        self.detect_notes: dict = {} # label -> how the star pairs were found

    def cancel(self):
        self._cancel = True

    def _check_cancel(self):
        if self._cancel or self._interrupted():
            raise RGBAlignCancelled("Cancelled.")

    def _progress(self, pct: int, template: str, *args):
        """Progress report; the Qt worker translates `template` and emits it."""
        cb = self.progress_cb
        if cb is not None:
            if self.translate is not None:
                template = self.translate(template)
            cb(int(pct), template.format(*args) if args else template)

    def _interrupted(self) -> bool:
        return False

    def align(self) -> np.ndarray:
        """Register R and B onto G. Raises RGBAlignCancelled, or whatever the fit raised."""
        self._progress(5, "Preparing channels…")
        R, G, B = self._channels()
        # R → G
        self._stage_pct = 15
        self._progress(15, "Aligning Red → Green…")
        kind_R, X_R, (r_src, r_dst) = self._estimate_transform(R, G, self.model, label="Red")
        self._check_cancel()
        self.r_xform = (kind_R, X_R)
        self.r_pairs = (r_src, r_dst)
        self._progress(35, "Red transform = {0}", kind_R)

        # B → G
        self._check_cancel()
        self._stage_pct = 55
        self._progress(55, "Aligning Blue → Green…")
        kind_B, X_B, (b_src, b_dst) = self._estimate_transform(B, G, self.model, label="Blue")
        self._check_cancel()
        self.b_xform = (kind_B, X_B)
        self.b_pairs = (b_src, b_dst)
        self._progress(75, "Blue transform = {0}", kind_B)
        self._bkg_cache.clear()     # frame-size arrays the warps have no use for
        self._pk_cache.clear()
        R_aligned, B_aligned = self._warp_both((R, kind_R, X_R), (B, kind_B, X_B), G)

        out = np.stack([R_aligned, G, B_aligned], axis=2).astype(self.img.dtype, copy=False)
        self._check_cancel()
        self._progress(100, "Done.")
        return out

    def _warp_both(self, red, blue, G):
        """Red and blue warped onto green, side by side unless the frame is huge."""
        def one(job):
            ch, kind, X = job
            return self._warp_channel(ch, kind, X, G.shape, ref=G)
        if G.size > self.WARP_TOGETHER_MAX:
            r = one(red)
            self._check_cancel()
            return r, one(blue)
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=2) as pool:
            return tuple(pool.map(one, (red, blue)))

    def _channels(self):
        R = np.ascontiguousarray(self.img[..., 0].astype(np.float32, copy=False))
        G = np.ascontiguousarray(self.img[..., 1].astype(np.float32, copy=False))
        B = np.ascontiguousarray(self.img[..., 2].astype(np.float32, copy=False))
        return R, G, B

    def waterfall_lines(self) -> list:
        lines = []
        for label, info in self.waterfall.items():
            rungs = info.get("rungs") or []
            if not rungs:
                continue
            used = info.get("sigma")
            lines.append(f"{label} → Green star detection (σ waterfall):")
            for sigma, n_ref, n_src, n_match in rungs:
                mark = "   ← used" if used is not None and sigma == used else ""
                lines.append(f"  σ={sigma:g}: {n_ref} green stars, {n_src} {label.lower()} stars, "
                             f"{n_match} edge matches{mark}")
            if used is None:
                lines.append(f"  fewer than {self.MIN_MATCHES} edge matches at every σ: EDGE falls back to astroalign")
        lines.extend(self.detect_notes.values())
        if self.tile_failures:
            lines.append(f"({self.tile_failures} detection tile(s) failed and were skipped)")
        return lines

    def _pts_too_central(self, pts: np.ndarray | None, shape) -> bool:
        """
        Return True if the matched points are all bunched near the center.
        pts: (N, 2) in x,y
        shape: (H, W)
        """
        if pts is None or len(pts) == 0:
            return True
        h, w = shape[:2]
        cx, cy = w * 0.5, h * 0.5
        # distance of each point from center
        r = np.hypot(pts[:, 0] - cx, pts[:, 1] - cy)
        rmax = np.hypot(cx, cy)  # radius to corner
        edge_mask = r > (self.EDGE_FRAC * rmax)
        return edge_mask.sum() < self.MIN_EDGE_PTS

    def _sigma_ladder(self) -> list:
        floor = max(0.5, float(self.sep_sigma))
        rungs = [sg for sg in self.SIGMA_LADDER if sg >= floor]
        if not rungs or rungs[-1] > floor:
            rungs.append(floor)      # a floor between or below the rungs ends the ladder
        return rungs

    def _background_sub(self, img: np.ndarray):
        hit = self._bkg_cache.get(id(img))
        if hit is not None and hit[0] is img:
            return hit[1], hit[2]
        data = np.ascontiguousarray(img, dtype=np.float32)
        bkg = sep.Background(data)
        sub = np.ascontiguousarray(data - bkg, dtype=np.float32)
        rms = float(bkg.globalrms)
        self._bkg_cache[id(img)] = (img, sub, rms)
        return sub, rms

    def _detect_tiled(self, img: np.ndarray, sigma: float):
        """SEP detection: (N,2) x,y points, brightest peak first, or None.

        One full-frame call when the rung is sparse, tile by tile when it is
        dense (ONE_CALL_MAX_ABOVE). Same background and threshold either way
        (global background model and rms); tiles overlap by DETECT_PAD and each
        star is kept only by the tile whose core holds its centroid."""
        key = (id(img), float(sigma))
        hit = self._det_cache.get(key)
        if hit is not None and hit[0] is img:
            return hit[1]
        sub, rms = self._background_sub(img)
        self._check_cancel()
        if int(np.count_nonzero(sub > float(sigma) * rms)) <= self.ONE_CALL_MAX_ABOVE:
            objs = extract_small_first(sep, sub, float(sigma), err=rms)
            pts = None
            if objs is not None and len(objs):
                order = np.argsort(objs["peak"])[::-1]
                pts = np.stack([objs["x"][order], objs["y"][order]], axis=1)
            self._det_cache[key] = (img, pts)
            return pts
        H, W = sub.shape[:2]
        T, P = int(self.DETECT_TILE), int(self.DETECT_PAD)
        xs, ys, pk = [], [], []
        for y0 in range(0, H, T):
            for x0 in range(0, W, T):
                self._check_cancel()
                y1, x1 = min(y0 + T, H), min(x0 + T, W)
                py0, px0 = max(0, y0 - P), max(0, x0 - P)
                tile = np.ascontiguousarray(sub[py0:min(H, y1 + P), px0:min(W, x1 + P)])
                try:
                    ensure_pixstack(sep, tile.size)     # only ever raises it (see sep_tiled)
                    objs = sep.extract(tile, float(sigma), err=rms)
                except Exception:
                    self.tile_failures += 1      # e.g. deblending overflow in a dense tile
                    continue
                if objs is None or len(objs) == 0:
                    continue
                ox = objs["x"] + px0
                oy = objs["y"] + py0
                lox = -np.inf if x0 == 0 else x0 - 0.5
                hix = np.inf if x1 >= W else x1 - 0.5
                loy = -np.inf if y0 == 0 else y0 - 0.5
                hiy = np.inf if y1 >= H else y1 - 0.5
                own = (ox >= lox) & (ox < hix) & (oy >= loy) & (oy < hiy)
                if own.any():
                    xs.append(ox[own])
                    ys.append(oy[own])
                    pk.append(objs["peak"][own])
        if not xs:
            pts = None
        else:
            x = np.concatenate(xs)
            y = np.concatenate(ys)
            order = np.argsort(np.concatenate(pk))[::-1]
            pts = np.stack([x[order], y[order]], axis=1)
        self._det_cache[key] = (img, pts)
        return pts

    def _sep_detect_points(self, img: np.ndarray):
        """Return (N,2) points from SEP, brightest first, at the user sigma."""
        if sep is None:
            return None
        return self._detect_tiled(img, self.sep_sigma)

    def _filter_edge_ring(self, pts: np.ndarray, shape, inner_frac=EDGE_INNER_FRAC):
        """Keep only points outside inner_frac * Rmax."""
        if pts is None or pts.size == 0:
            return None
        h, w = shape[:2]
        cx, cy = w * 0.5, h * 0.5
        r = np.hypot(pts[:,0] - cx, pts[:,1] - cy)
        rmax = np.hypot(cx, cy)
        mask = r >= (inner_frac * rmax)
        pts_edge = pts[mask]
        return pts_edge if pts_edge.size else None

    def _match_edge(self, src_pts, ref_pts, shape):
        """Keep REF's edge ring, then nearest-neighbour match into SRC within MATCH_MAX_DIST."""
        if ref_pts is None or src_pts is None:
            return None, None
        ref_edge = self._filter_edge_ring(ref_pts, shape)
        if ref_edge is None:
            return None, None
        src_arr = np.asarray(src_pts, dtype=np.float32)
        ref_arr = np.asarray(ref_edge, dtype=np.float32)
        try:
            from scipy.spatial import cKDTree
        except ImportError:
            cKDTree = None
        if cKDTree is not None:
            # Same nearest neighbour as the old per-star argmin loop, which was
            # O(N^2) and took tens of seconds once N reached the tens of thousands.
            dist, j = cKDTree(src_arr).query(ref_arr, k=1)
            ok = dist <= self.MATCH_MAX_DIST
            return src_arr[j[ok]], ref_arr[ok]
        pairs_src, pairs_dst = [], []
        for (x_ref, y_ref) in ref_arr:
            dxy = src_arr - np.array([x_ref, y_ref], dtype=np.float32)
            dist = np.hypot(dxy[:, 0], dxy[:, 1])
            jj = int(np.argmin(dist))
            if dist[jj] <= self.MATCH_MAX_DIST:
                pairs_src.append(src_arr[jj])
                pairs_dst.append([x_ref, y_ref])
        return (np.array(pairs_src, dtype=np.float32).reshape(-1, 2),
                np.array(pairs_dst, dtype=np.float32).reshape(-1, 2))

    # ───── the direct way: brightest clean stars, no SEP ─────
    def _peaks(self, img: np.ndarray):
        """(the channel to measure stars on, the stars in it)."""
        hit = self._pk_cache.get(id(img))
        if hit is not None and hit[0] is img:
            return hit[1], hit[2]
        self._check_cancel()
        meas = _cs.for_measuring(img)
        pk = _cs.find_peaks(meas)
        self._pk_cache[id(img)] = (img, meas, pk)
        return meas, pk

    def _agreeing_pairs(self, src, ref, inner: float, guess=None):
        """(src_xy, ref_xy, 3x3, median residual) when one homography explains the
        pairs and they reach round the frame, else None."""
        (s_im, sp), (r_im, rp) = self._peaks(src), self._peaks(ref)
        far = self.MATCH_MAX_DIST if guess is None else 3.0
        s, d = _cs.match(s_im, r_im, sp, rp, inner=inner, guess=guess, max_dist=far)
        if len(s) < self.MIN_DIRECT_PAIRS:      # nearly every star clipped: take those too
            s, d = _cs.match(s_im, r_im, sp, rp, inner=inner, guess=guess, max_dist=far, clipped_too=True)
        if len(s) < self.MIN_DIRECT_PAIRS:
            return None
        fit = _cs.fit_homography(s, d)
        if fit is None:
            return None
        M, _, med = fit
        # Channels that sit further apart than the match distance still give pairs
        # (some star is always near), but those pairs do not agree on a move.
        ok = np.hypot(*(_cs._apply_h(M, s) - d).T) <= 2.5
        if ok.sum() < max(self.MIN_DIRECT_PAIRS, self.MIN_AGREEING * len(s)):
            return None
        s, d = s[ok], d[ok]
        h, w = ref.shape[:2]
        quadrant = (d[:, 0] > w * 0.5).astype(int) + 2 * (d[:, 1] > h * 0.5)
        if (np.bincount(quadrant, minlength=4) >= 3).sum() < 3 or self._pts_too_central(d, ref.shape):
            return None
        return s, d, M, med

    def _direct_pairs(self, src, ref, label: str = "", inner: float = 0.0):
        """Star pairs without SEP: (src_xy, ref_xy, 3x3 fit), or None when the frame
        has too few clean stars for it or they do not agree."""
        name = label or f"Channel {len(self.detect_notes) + 1}"
        try:
            sp, rp = self._peaks(src)[1], self._peaks(ref)[1]
            if min(len(sp), len(rp)) < self.MIN_DIRECT_PAIRS:
                return None
            found = self._agreeing_pairs(src, ref, inner)
            for cp in (50, 120) if found is None else ():
                # further apart than MATCH_MAX_DIST (channels stacked apart, say):
                # a rough fit from the brightest stars first, then the same pairing
                self._check_cancel()
                try:
                    rough, _ = astroalign.find_transform(sp.brightest(cp), rp.brightest(cp), max_control_points=cp)
                except Exception:
                    continue
                found = self._agreeing_pairs(src, ref, inner, guess=np.asarray(rough.params, np.float64))
                if found is not None:
                    break
        except RGBAlignCancelled:
            raise
        except Exception as e:      # any surprise here: the SEP search still runs
            print(f"[RGBAlign] direct star pairing failed ({e}); using SEP")
            return None
        if found is None:
            return None
        s, d, M, med = found
        self.detect_notes[name] = (f"{name} → Green: {len(s)} star pairs (the brightest clean stars of each "
                                   f"part of the frame), median error after the fit {med:.3f} px")
        return s, d, M

    def _pair_edge_points(self, src_img, ref_img, shape, label: str = ""):
        """EDGE pairs: the direct way, else via the SEP sigma waterfall.

        At each sigma: detect in BOTH images, keep the edge ring in REF, NN-match
        into SRC. Stop at the first sigma reaching TARGET_STARS green stars or
        TARGET_EDGE_MATCHES pairs (with at least MIN_MATCHES to fit). Returns the
        pairs from the best sigma tried, or (None, None) if none had MIN_MATCHES."""
        direct = self._direct_pairs(src_img, ref_img, label, inner=self.EDGE_INNER_FRAC)
        if direct is not None:
            return direct[0], direct[1]
        name = label or f"Channel {len(self.waterfall) + 1}"
        rungs = []
        best = (None, None, None, -1)      # src_xy, dst_xy, sigma, n_match
        for sigma in self._sigma_ladder():
            self._check_cancel()
            self._progress(self._stage_pct, "Aligning {0} → Green: detecting stars at σ={1:g}…", name, sigma)
            ref_pts = self._detect_tiled(ref_img, sigma)
            src_pts = self._detect_tiled(src_img, sigma)
            n_ref = 0 if ref_pts is None else len(ref_pts)
            n_src = 0 if src_pts is None else len(src_pts)
            s_xy, d_xy = self._match_edge(src_pts, ref_pts, shape)
            n_match = 0 if s_xy is None else len(s_xy)
            rungs.append((float(sigma), n_ref, n_src, n_match))
            if n_match >= best[3]:
                best = (s_xy, d_xy, float(sigma), n_match)
            if n_match >= self.MIN_MATCHES and (n_ref >= self.TARGET_STARS
                                                 or n_match >= self.TARGET_EDGE_MATCHES):
                break
        ok = best[3] >= self.MIN_MATCHES
        self.waterfall[name] = {"rungs": rungs, "sigma": best[2] if ok else None}
        if not ok:
            return None, None
        return best[0], best[1]


    def _planet_centroid(self, ch: np.ndarray, signal_floor: float = 0.05):
        """
        Intensity-weighted centroid over pixels above signal_floor.
        The module-level function, as a method the worker can call.
        """
        return _planet_centroid(ch, signal_floor)

    def _estimate_translation_by_centroid(
        self,
        src: np.ndarray,
        ref: np.ndarray,
        refine_ssd: bool = True,
        ssd_radius: int = 8,
    ):
        """
        Estimate the (dx, dy) shift to align src to ref using:
 
          Pass 1 — Intensity-weighted centroid.
                   Find the planet centre in each channel and compute
                   the shift that moves src's centroid onto ref's centroid.
                   This handles the bulk of atmospheric dispersion.
 
          Pass 2 — SSD gradient refinement (optional, default on).
                   Apply the centroid shift to src, then minimise the
                   Sum of Squared Differences between the gradient images
                   of the shifted src and ref over a small search window.
                   The grey-world hypothesis means that when R, G, B are
                   properly aligned their spatial structure is identical,
                   so the minimum SSD gives the true sub-pixel alignment.
 
        Returns:
            (dx, dy, src_info, ref_info)  or  None if centroid fails.
 
        src_info / ref_info are (cx, cy, n_sig) tuples for diagnostics.
        """
        c_src = self._planet_centroid(src, signal_floor=self.planet_floor)
        c_ref = self._planet_centroid(ref, signal_floor=self.planet_floor)
 
        if c_src is None or c_ref is None:
            return None
 
        sx, sy, sa = c_src
        rx, ry, ra = c_ref
 
        # Centroid shift (coarse)
        dx = rx - sx
        dy = ry - sy
 
        # ── SSD refinement ────────────────────────────────────────────────
        # Apply the centroid shift to src, then find the residual shift
        # that minimises the gradient SSD in a small window around (0,0).
        if refine_ssd and cv2 is not None:
            try:
                # Shift src by the coarse estimate
                H, W = src.shape[:2]
                M_coarse = np.array([[1, 0, dx],
                                     [0, 1, dy]], dtype=np.float32)
                src_shifted = cv2.warpAffine(
                    src.astype(np.float32, copy=False),
                    M_coarse, (W, H),
                    flags=cv2.INTER_LANCZOS4,
                    borderMode=cv2.BORDER_REPLICATE,
                )
 
                # Gradient images (Sobel) — captures structure, not brightness
                def _grad(im):
                    gx = cv2.Sobel(im, cv2.CV_32F, 1, 0, ksize=3)
                    gy = cv2.Sobel(im, cv2.CV_32F, 0, 1, ksize=3)
                    g  = cv2.magnitude(gx, gy)
                    g -= float(g.mean())
                    s  = float(g.std()) + 1e-6
                    return (g / s).astype(np.float32)
 
                ref_g = _grad(ref.astype(np.float32, copy=False))
                src_g = _grad(src_shifted)
 
                # Crop centre 80% to avoid border artifacts from warpAffine
                cfy = max(8, int(H * 0.10))
                cfx = max(8, int(W * 0.10))
                ref_gc = ref_g[cfy:H-cfy, cfx:W-cfx]
                src_gc = src_g[cfy:H-cfy, cfx:W-cfx]
 
                # Brute-force SSD scan over [-ssd_radius, +ssd_radius]
                r = int(ssd_radius)
                best_ssd = float("inf")
                best_ddx = 0
                best_ddy = 0
 
                ch_, cw_ = ref_gc.shape[:2]

                def _ssd(ddx_, ddy_):
                    """Mean squared difference over the overlap, or None without one."""
                    x0r = max(0,  ddx_);  x1r = min(cw_,  cw_ + ddx_)
                    y0r = max(0,  ddy_);  y1r = min(ch_,  ch_ + ddy_)
                    x0s = max(0, -ddx_);  x1s = min(cw_, cw_  - ddx_)
                    y0s = max(0, -ddy_);  y1s = min(ch_, ch_  - ddy_)
                    rr = ref_gc[y0r:y1r, x0r:x1r]
                    ss = src_gc[y0s:y1s, x0s:x1s]
                    if rr.size == 0:
                        return None
                    return float(cv2.norm(rr, ss, cv2.NORM_L2SQR)) / rr.size

                # cv2.norm releases the GIL: the 289 shifts run side by side
                from concurrent.futures import ThreadPoolExecutor
                shifts = [(ddx, ddy) for ddy in range(-r, r + 1) for ddx in range(-r, r + 1)]
                self._check_cancel()
                with ThreadPoolExecutor(max_workers=max(1, min(8, (os.cpu_count() or 2) - 1))) as pool:
                    scores = list(pool.map(lambda q: _ssd(*q), shifts))
                self._check_cancel()
                for (ddx, ddy), ssd in zip(shifts, scores):
                    if ssd is not None and ssd < best_ssd:
                        best_ssd = ssd
                        best_ddx = ddx
                        best_ddy = ddy
 
                # Subpixel quadratic polish (separable)
                def _quad_min(vm, v0, vp):
                    denom = vm - 2.0 * v0 + vp
                    if abs(denom) < 1e-12:
                        return 0.0
                    return float(np.clip(0.5 * (vm - vp) / denom, -0.75, 0.75))
 
                def _ssd_at(ddx_, ddy_):
                    v = _ssd(ddx_, ddy_)
                    return best_ssd if v is None else v
 
                sub_x = 0.0
                sub_y = 0.0
                if abs(best_ddx - 1) <= r:
                    sub_x = _quad_min(
                        _ssd_at(best_ddx - 1, best_ddy),
                        best_ssd,
                        _ssd_at(best_ddx + 1, best_ddy),
                    )
                if abs(best_ddy - 1) <= r:
                    sub_y = _quad_min(
                        _ssd_at(best_ddx, best_ddy - 1),
                        best_ssd,
                        _ssd_at(best_ddx, best_ddy + 1),
                    )
 
                dx += float(best_ddx) + sub_x
                dy += float(best_ddy) + sub_y
 
            except RGBAlignCancelled:
                raise
            except Exception as e:
                # SSD refinement is best-effort; fall back to centroid-only
                print(f"[RGBAlign] SSD refinement failed (using centroid only): {e}")
 
        return (dx, dy, c_src, c_ref)



    # ───── helpers (basically mini versions of your big star alignment logic) ─────
    def _control_points(self, img: np.ndarray, backend: str, sigma: float, area: int, cp: int):
        """Stars for astroalign: ((N,2) x,y brightest first or None, sigma used).

        "gpu": astroalign's GPU detector at `sigma` (None when it is switched
        off or unavailable). "sep": the SEP waterfall, STAR_LADDER down to
        `sigma`, stopping at CP_TARGET_FACTOR * cp stars."""
        key = (id(img), backend, float(sigma), int(area), int(cp))
        hit = self._cp_cache.get(key)
        if hit is not None and hit[0] is img:
            return hit[1], hit[2]
        self._check_cancel()
        pts, used = None, None
        if backend == "gpu":
            pts = astroalign._find_sources(img, detection_sigma=sigma, min_area=area,
                                           backend="gpu", max_stars=cp)
            used = float(sigma)
        else:
            ladder = [r for r in STAR_LADDER if r[0] >= sigma]
            if not ladder or ladder[-1][0] > sigma:
                ladder.append((float(sigma), int(area)))
            r = waterfall_extract(sep, img, self.CP_TARGET_FACTOR * int(cp), ladder=ladder)
            if r is not None and len(r["cat"]):
                cat = r["cat"]
                order = np.argsort(-np.asarray(cat["flux"]))
                pts = np.stack([cat["x"][order], cat["y"][order]], axis=1).astype(np.float64)
                used = float(r["sigma"])
        self._cp_cache[key] = (img, pts, used)
        return pts, used

    def _astroalign_transform(self, src, ref, cp: int, sigma: float, area: int, label: str):
        """astroalign.find_transform on detected control points, in the order
        its own "auto" detector uses: GPU first; SEP when the GPU detector is
        off, finds fewer than 3 stars, or its match fails.
        Returns (tform, (src_pts, dst_pts), note)."""
        name = label or "Channel"
        err = None
        for backend in ("gpu", "sep"):
            self._check_cancel()
            if backend == "sep":
                self._progress(self._stage_pct, "Aligning {0} → Green: detecting stars (SEP, σ waterfall to {1:g})…", name, sigma)
            s_pts, s_sig = self._control_points(src, backend, sigma, area, cp)
            r_pts, r_sig = self._control_points(ref, backend, sigma, area, cp)
            if s_pts is None or r_pts is None or len(s_pts) < 3 or len(r_pts) < 3:
                continue
            try:
                tform, (sp, dp) = astroalign.find_transform(s_pts, r_pts, max_control_points=cp)
            except Exception as e:
                err = e
                continue
            if backend == "gpu":
                note = f"{name} → Green: GPU star detection at σ={sigma:g}, {len(sp)} matched stars"
            else:
                note = (f"{name} → Green: SEP star detection, σ={s_sig:g} ({name.lower()}) / "
                        f"σ={r_sig:g} (green), {len(sp)} matched stars")
            return tform, (sp, dp), note
        if err is not None:
            raise err
        raise ValueError(f"Too few stars to align {name} to Green.")

    def _estimate_transform(self, src: np.ndarray, ref: np.ndarray, model: str, label: str = ""):
        H, W = ref.shape[:2]

        # ── Planet centroid ADC mode ─────────────────────────────
        if model == "planet-centroid":
            t = self._estimate_translation_by_centroid(src, ref, refine_ssd=True, ssd_radius=8)
            if t is None:
                # fall through to astroalign if centroid fails
                pass
            else:
                dx, dy, src_info, ref_info = t
                # src_info / ref_info are (cx, cy, n_sig) tuples
                src_xy = np.array([[src_info[0], src_info[1]]], dtype=np.float32)
                dst_xy = np.array([[ref_info[0], ref_info[1]]], dtype=np.float32)
                X = (float(dx), float(dy))
                return ("translate", X, (src_xy, dst_xy))

        # ── 0) edge-only, SEP-based path ─────────────────────────────
        if model == "edge-sep":
            src_xy, dst_xy = self._pair_edge_points(src, ref, (H, W), label=label)
            if src_xy is not None and dst_xy is not None and len(src_xy) >= self.MIN_DIRECT_PAIRS:
                fit = _cs.fit_homography(np.asarray(src_xy, np.float64), np.asarray(dst_xy, np.float64))
                if fit is not None:
                    M, keep, _ = fit
                    return ("homography", M, (src_xy[keep], dst_xy[keep]))
            if src_xy is not None and dst_xy is not None and cv2 is not None:
                # 0a) try homography first (better for corner warp)
                Hh, inliers = cv2.findHomography(
                    src_xy, dst_xy,
                    method=cv2.RANSAC,
                    ransacReprojThreshold=2.5,
                    maxIters=2000,
                    confidence=0.999,
                )
                if Hh is not None:
                    return ("homography", Hh, (src_xy, dst_xy))

                # 0b) fallback → affine
                A, inliers = cv2.estimateAffine2D(
                    src_xy, dst_xy,
                    method=cv2.RANSAC,
                    ransacReprojThreshold=2.5,
                    maxIters=2000,
                    confidence=0.999,
                )
                if A is not None:
                    return ("affine", A, (src_xy, dst_xy))
            # if SEP failed or cv2 missing → fall through to astroalign normal path

        # ─────────────────────────────────────────────────────────────
        # Homography / Affine / Poly on the direct pairs of the whole frame
        # ─────────────────────────────────────────────────────────────
        elif model in ("homography", "affine", "poly3", "poly4"):
            direct = self._direct_pairs(src, ref, label)
            if direct is not None:
                s, d, M = direct
                if model == "homography":
                    keep = _cs._clip(np.hypot(*(_cs._apply_h(M, s) - d).T), np.ones(len(s), bool))
                    return ("homography", M, (s[keep], d[keep]))
                if model == "affine":
                    A, keep, _ = _cs.fit_affine(s, d)
                    return ("affine", A, (s[keep], d[keep]))
                order = 3 if model == "poly3" else 4
                if len(s) >= 4 * (order + 1) * (order + 2):      # 8 pairs per coefficient
                    P, keep, _ = _cs.fit_poly(d, s, order, (W, H))
                    return (model, self._poly_warp(P, (W, H)), (s[keep], d[keep]))

        # ─────────────────────────────────────────────────────────────
        # 1) astroalign normal pass
        # ─────────────────────────────────────────────────────────────
        src = np.ascontiguousarray(src)
        ref = np.ascontiguousarray(ref)
        tform, (src_pts, dst_pts), note = self._astroalign_transform(src, ref, 50, 5.0, 5, label)

        # 2) 'hungry' pass if too central
        if self._pts_too_central(dst_pts, ref.shape):
            tform2, (src_pts2, dst_pts2), note2 = self._astroalign_transform(src, ref, 120, 3.0, 3, label)
            if not self._pts_too_central(dst_pts2, ref.shape):
                tform, src_pts, dst_pts, note = tform2, src_pts2, dst_pts2, note2
        self.detect_notes[label or f"Channel {len(self.detect_notes) + 1}"] = note

        # 3) original branching
        P = np.asarray(tform.params, dtype=np.float64)
        src_xy = np.asarray(src_pts, dtype=np.float32)
        dst_xy = np.asarray(dst_pts, dtype=np.float32)

        # affine
        if model == "affine":
            if cv2 is None:
                return ("affine", P[0:2, :], (src_xy, dst_xy))
            A, _ = cv2.estimateAffine2D(
                src_xy, dst_xy, method=cv2.RANSAC, ransacReprojThreshold=3.0
            )
            if A is None:
                return ("affine", P[0:2, :], (src_xy, dst_xy))
            return ("affine", A, (src_xy, dst_xy))

        # homography
        if model == "homography":
            if cv2 is None:
                if P.shape == (3, 3):
                    return ("homography", P, (src_xy, dst_xy))
                A3 = np.vstack([P[0:2, :], [0, 0, 1]])
                return ("homography", A3, (src_xy, dst_xy))
            Hh, _ = cv2.findHomography(
                src_xy, dst_xy, method=cv2.RANSAC, ransacReprojThreshold=3.0
            )
            if Hh is None:
                if P.shape == (3, 3):
                    return ("homography", P, (src_xy, dst_xy))
                A3 = np.vstack([P[0:2, :], [0, 0, 1]])
                return ("homography", A3, (src_xy, dst_xy))
            return ("homography", Hh, (src_xy, dst_xy))

        # poly3 / poly4
        if model in ("poly3", "poly4") and PolynomialTransform is not None and cv2 is not None:
            order = 3 if model == "poly3" else 4
            scale_vec = np.array([W, H], dtype=np.float32)
            src_n = src_xy / scale_vec
            dst_n = dst_xy / scale_vec

            t_poly = PolynomialTransform()
            ok = t_poly.estimate(dst_n, src_n, order=order)  # dst → src
            if not ok:
                Hh, _ = cv2.findHomography(
                    src_xy, dst_xy, method=cv2.RANSAC, ransacReprojThreshold=3.0
                )
                return ("homography", Hh, (src_xy, dst_xy))

            return (model, self._poly_warp(t_poly.params, (W, H)), (src_xy, dst_xy))

        # fallback → homography
        if cv2 is None:
            if P.shape == (3, 3):
                return ("homography", P, (src_xy, dst_xy))
            A3 = np.vstack([P[0:2, :], [0, 0, 1]])
            return ("homography", A3, (src_xy, dst_xy))

        Hh, _ = cv2.findHomography(
            src_xy, dst_xy, method=cv2.RANSAC, ransacReprojThreshold=3.0
        )
        return ("homography", Hh, (src_xy, dst_xy))



    @staticmethod
    def _poly_warp(params, scale):
        """The warp callable of a polynomial fit (`_warp_channel` calls it)."""
        maps: dict = {}     # the anti-ring warp asks twice (Lanczos, bilinear): one map for both

        def _warp_poly(img: np.ndarray, out_shape: tuple[int, int], interp: int = cv2.INTER_LANCZOS4):
            key = (int(out_shape[0]), int(out_shape[1]))
            if key not in maps:
                maps[key] = _cs.poly_maps(params, key, scale)
            map_x, map_y = maps[key]
            return cv2.remap(
                img, map_x, map_y,
                interpolation=interp,
                borderMode=cv2.BORDER_CONSTANT, borderValue=0
            )

        _warp_poly.maps = maps      # _warp_channel empties it: two frame-size maps per channel
        return _warp_poly

    def _pick_edge_stars_with_sep(self, img, tiles=(3,3), per_tile=2):
        if sep is None:
            return []
        data = img.astype(np.float32, copy=False)
        bkg = sep.Background(data)
        data_sub = data - bkg
        objs = sep.extract(data_sub, 1.5, err=bkg.globalrms)
        H, W = data.shape[:2]
        th, tw = H // tiles[0], W // tiles[1]
        picked = []
        for ty in range(tiles[0]):
            for tx in range(tiles[1]):
                y0, y1 = ty*th, min((ty+1)*th, H)
                x0, x1 = tx*tw, min((tx+1)*tw, W)
                box = objs[
                    (objs['y'] >= y0) & (objs['y'] < y1) &
                    (objs['x'] >= x0) & (objs['x'] < x1)
                ]
                if len(box) == 0:
                    continue
                # brightest first
                box = box[np.argsort(box['peak'])][::-1][:per_tile]
                for o in box:
                    picked.append((float(o['x']), float(o['y'])))
        return picked


    def _warp_channel(self, ch: np.ndarray, kind: str, X, ref_shape, ref: np.ndarray | None = None):
        H, W = ref_shape[:2]

        if kind == "translate":
            # the planetary shift: plain Lanczos on purpose (see `_antiring`)
            dx, dy = X
            A = np.array([[1, 0, dx],
                        [0, 1, dy]], dtype=np.float32)
            return cv2.warpAffine(
                ch, A, (W, H),
                flags=cv2.INTER_LANCZOS4,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0
            )
        if kind == "affine":
            # Just assume cv2 is available (standard dependency) for perf
            A = np.asarray(X, dtype=np.float32).reshape(2, 3)
            return _antiring(lambda interp: cv2.warpAffine(
                ch, A, (W, H), flags=interp, borderMode=cv2.BORDER_CONSTANT, borderValue=0), ref)

        if kind == "homography":
            Hm = np.asarray(X, dtype=np.float32).reshape(3, 3)
            return _antiring(lambda interp: cv2.warpPerspective(
                ch, Hm, (W, H), flags=interp, borderMode=cv2.BORDER_CONSTANT, borderValue=0), ref)

        if kind.startswith("poly"):
            try:
                return _antiring(lambda interp: X(ch, (H, W), interp), ref)
            finally:
                kept = getattr(X, "maps", None)
                if kept is not None:
                    kept.clear()

        return ch


# ─────────────────────────────────────────────────────────────────────
