# src/setiastro/saspro/tool_cores/_channel_stars.py
# SetiAstro Suite Pro  ·  Franklin Marek  ·  www.setiastro.com
"""
Star pairs between two channels of one image, for RGB Align: the brightest clean
stars of every part of the frame, measured the same way in both channels.

Why not SEP. A colour fit needs a few hundred good stars, and a deep stack of a
dense field holds ten thousand of them above 100 sigma, the top of the old
waterfall. SEP catalogues them all, and each sep.extract call also allocates the
process-wide pixel stack (~0.28 s at the 20M every star tool sets), so a dense
26 MP master took 21 s, a 51 MP one 86 s and a user's 26 MP NGC 884 master 115 s
(2026-12-30). Local maxima plus a windowed centroid on the stars that are used
take 0.7 s and 1.0 s on the first two, whatever the field holds.

Accuracy, measured the same day: green moved by a known lens colour (0.4 px and
3 px at the corner, plus a shift) with fresh noise added. The fitted move was
within 0.004 px of the truth over the whole frame.

Imports numpy and cv2 only (scipy inside match).
"""
from __future__ import annotations

import numpy as np

REACH = 10              # px: a star here is the brightest thing within this distance
DETECT_SIGMA = 12.0     # peak above the sky, in sigma of the sky noise
PEAK_SIGMA = 8.0        # and above its own local background, in both channels
WANT_PAIRS = 1500
GRID = (8, 12)          # rows, columns: the brightest stars of each cell are used
MATCH_PX = 10.0         # how far apart the two channels may be without a rough fit first
BIN_ABOVE = 4_000_000   # pixels: find stars on a 2x2 binned copy above this
STRETCHED_RANGE = 150.0 # brightest pixel this many sigma above the sky or less: stretched
UNSTRETCHED_SKY = 0.001 # sky level (of the full range) the un-stretched copy is taken to


class Peaks:
    """Star positions in one channel (whole pixels, x y), with their brightness.
    `clipped`: as bright as the channel gets, so the star's top is probably cut off."""
    __slots__ = ("xy", "flux", "sigma", "clipped")

    def __init__(self, xy, flux, sigma, clipped):
        self.xy, self.flux, self.sigma, self.clipped = xy, flux, float(sigma), clipped

    def __len__(self):
        return len(self.xy)

    def brightest(self, n: int) -> np.ndarray:
        return self.xy[np.argsort(-self.flux)[:int(n)]].astype(np.float64)


def _sky(v: np.ndarray):
    """(median, robust sigma) of the pixels that hold data."""
    v = v[(v != 0.0) & np.isfinite(v)]
    if v.size < 1000:
        return 0.0, 0.0
    med = float(np.median(v))
    return med, 1.4826 * float(np.median(np.abs(v - med)))


def for_measuring(ch: np.ndarray) -> np.ndarray:
    """The channel to find and measure stars on: itself when linear, an un-stretched
    copy when stretched. Never used for pixels of the result.

    A stretch flattens a star's core and lifts its wings, so the brightest stars of a
    stretched image give poor centres. Measured 2026-12-30 on NGC 6819, stretched to a
    sky of 0.25, against the fit of the same data when linear: red was 0.43 px off as
    it is, 0.07 px with SEP's fainter stars and 0.014 px on this copy. The exact curve
    of the original stretch is not needed: undoing most of it is enough."""
    s = ch[::5, ::5]
    med, sig = _sky(s)
    v = s[(s != 0.0) & np.isfinite(s)]
    if not sig > 0.0:
        return ch
    top = float(np.nanmax(ch))
    lo = max(float(v.min()), med - 5.0 * sig)
    if not np.isfinite(top) or not lo < med < top:
        return ch
    m = (med - lo) / (top - lo)
    if (top - med) >= STRETCHED_RANGE * sig or m <= UNSTRETCHED_SKY:
        return ch
    # the midtones curve that takes the sky from m to UNSTRETCHED_SKY
    t = UNSTRETCHED_SKY
    k = m * (t - 1.0) / (2.0 * t * m - t - m)
    x = (ch - np.float32(lo)) / np.float32(top - lo)
    np.clip(x, 0.0, 1.0, out=x)
    out = np.float32(k - 1.0) * x / (np.float32(2.0 * k - 1.0) * x - np.float32(k))
    out += np.float32(1e-6)         # 0.0 means no data
    out[(ch == 0.0) | ~np.isfinite(ch)] = 0.0
    return out


def find_peaks(ch: np.ndarray, sigma: float = DETECT_SIGMA) -> Peaks:
    """Local maxima above `sigma`, each the brightest within REACH px."""
    import cv2
    H, W = ch.shape[:2]
    none = Peaks(np.zeros((0, 2), np.int64), np.zeros(0, np.float32), 0.0, np.zeros(0, bool))
    b = 2 if H * W > BIN_ABOVE else 1
    if min(H, W) < 6 * REACH:
        return none
    s = cv2.resize(ch, (W // b, H // b), interpolation=cv2.INTER_AREA) if b > 1 else ch
    if not cv2.checkRange(s):
        s = np.nan_to_num(s, nan=0.0, posinf=0.0, neginf=0.0)
    med, sig = _sky(s[::4, ::4])
    if not sig > 0.0:
        return none
    sm = cv2.GaussianBlur(s, (0, 0), 1.2 / b)
    k = REACH // b
    top = cv2.dilate(sm, np.ones((2 * k + 1, 2 * k + 1), np.uint8))
    pk = (sm >= top) & (sm > med + float(sigma) * sig)
    m = (REACH + 2) // b + 1
    pk[:m, :] = False
    pk[-m:, :] = False
    pk[:, :m] = False
    pk[:, -m:] = False
    ys, xs = np.nonzero(pk)
    flux = sm[ys, xs] - med
    if b > 1:       # the brightest full-resolution pixel of each 2x2 block
        ys, xs = ys * b, xs * b
        blk = np.nan_to_num(np.stack([ch[ys, xs], ch[ys, xs + 1], ch[ys + 1, xs], ch[ys + 1, xs + 1]], 1))
        j = np.argmax(blk, axis=1)
        ys, xs = ys + j // 2, xs + j % 2
    val = np.nan_to_num(ch[ys, xs])
    clipped = val >= med + 0.97 * (float(val.max()) - med) if val.size else np.zeros(0, bool)
    return Peaks(np.stack([xs, ys], 1), flux, sig, clipped)


def _cutouts(ch, xy, box):
    """(cut-outs less their own local background, distance grid, True where all is data)."""
    H, W = ch.shape[:2]
    off = np.arange(-box, box + 1)
    x, y = xy[:, 0], xy[:, 1]
    inside = (x >= box) & (x < W - box) & (y >= box) & (y < H - box)
    x, y = np.clip(x, box, W - box - 1), np.clip(y, box, H - box - 1)
    cut = ch[y[:, None, None] + off[None, :, None], x[:, None, None] + off[None, None, :]].astype(np.float32)
    ok = inside & (np.isfinite(cut) & (cut != 0.0)).all(axis=(1, 2))
    cut = np.nan_to_num(cut, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    f = off.astype(np.float32)
    rr = np.hypot(f[:, None], f[None, :])
    cut -= np.median(cut[:, rr >= box - 1.5], axis=1)[:, None, None]
    return cut, rr, ok


def star_width(ch: np.ndarray, xy: np.ndarray) -> float:
    """Gaussian sigma (px) of the stars at xy, from the area above half maximum:
    a neighbour is fainter than the star, so it hardly counts."""
    cs, rr, ok = _cutouts(ch, xy, 16)
    if not ok.any():
        return 1.5
    cs = cs[ok]
    n = ((cs >= 0.5 * cs[:, 14:19, 14:19].max(axis=(1, 2))[:, None, None]) & (rr <= 12)).sum(axis=(1, 2))
    return float(np.clip(2.0 * np.sqrt(np.median(n) / np.pi) / 2.3548, 0.7, 6.0))


def star_centres(ch: np.ndarray, xy: np.ndarray, width: float, clipped_too: bool = False):
    """Gaussian-windowed centroids of the stars at xy (whole pixels).

    Returns (centres (N,2) float64, clean (N,) bool, peak (N,)). Not clean: near the
    border or no-data, or clipped (a flat top of more pixels than its width allows)."""
    box = int(np.clip(np.ceil(3.2 * width), 10, 20))
    cs, rr, ok = _cutouts(ch, xy, box)
    peak = cs.max(axis=(1, 2))
    flat = (cs >= 0.98 * peak[:, None, None]).sum(axis=(1, 2))
    ok &= (peak > 0.0) & (clipped_too | (flat <= 3 + np.pi * 0.0404 * width * width))

    pos = np.clip(cs, 0.0, None) * (rr <= max(3.0, 2.0 * width))
    f = np.arange(-box, box + 1, dtype=np.float32)
    tot = np.maximum(pos.sum(axis=(1, 2)), 1e-12)
    cx = (pos.sum(axis=1) * f).sum(axis=1) / tot
    cy = (pos.sum(axis=2) * f).sum(axis=1) / tot
    q = 2.0 * width * width
    for _ in range(15):
        ax, ay = f[None] - cx[:, None], f[None] - cy[:, None]
        wx, wy = np.exp(-ax * ax / q), np.exp(-ay * ay / q)
        row = np.einsum("nij,nj->ni", cs, wx)
        t = (row * wy).sum(axis=1)
        t = np.where(np.abs(t) < 1e-12, 1e-12, t)
        dx = (np.einsum("nij,nj->ni", cs, wx * ax) * wy).sum(axis=1) / t
        dy = (row * wy * ay).sum(axis=1) / t
        cx = np.clip(cx + 2.0 * dx, 1.0 - box, box - 1.0)
        cy = np.clip(cy + 2.0 * dy, 1.0 - box, box - 1.0)
        if len(dx) and max(float(np.abs(dx).max()), float(np.abs(dy).max())) < 1e-3:
            break
    return np.stack([xy[:, 0] + cx, xy[:, 1] + cy], axis=1).astype(np.float64), ok, peak


def _apply_h(M, p):
    q = np.c_[p, np.ones(len(p))] @ np.asarray(M, np.float64).T
    return q[:, :2] / q[:, 2:3]


def match(src: np.ndarray, ref: np.ndarray, src_pk: Peaks, ref_pk: Peaks, *,
          inner: float = 0.0, guess=None, max_dist: float = MATCH_PX, want: int = WANT_PAIRS,
          clipped_too: bool = False):
    """Star pairs (src_xy, ref_xy), both (N,2) float64.

    `inner`: leave out the stars within this fraction of the centre-to-corner
    distance. `guess`: a 3x3 matrix src -> ref for channels that sit further apart
    than `max_dist`. `clipped_too`: take stars with cut-off or flattened tops as well
    (a hard-stretched image has few others); their centres are less exact."""
    from scipy.spatial import cKDTree
    empty = np.zeros((0, 2)), np.zeros((0, 2))
    if not len(src_pk) or not len(ref_pk):
        return empty
    H, W = ref.shape[:2]
    rp, rf, sp, use = ref_pk.xy, ref_pk.flux, src_pk.xy, ~ref_pk.clipped | clipped_too
    rp, rf = rp[use], rf[use]
    if inner > 0.0:
        ring = np.hypot(rp[:, 0] - W * 0.5, rp[:, 1] - H * 0.5) >= inner * np.hypot(W * 0.5, H * 0.5)
        rp, rf = rp[ring], rf[ring]
    where = sp.astype(np.float64) if guess is None else _apply_h(guess, sp)
    if not len(rp):
        return empty
    d, j = cKDTree(where).query(rp, k=1)
    near = (d <= max_dist) & (~src_pk.clipped[j] | clipped_too)
    rp, rf, j = rp[near], rf[near], j[near]
    if not len(rp):
        return empty
    # the brightest of each cell, so a cluster core does not take the whole list
    cell = (rp[:, 1] * GRID[0] // H) * GRID[1] + rp[:, 0] * GRID[1] // W
    o = np.lexsort((-rf, cell))
    c = cell[o]
    rank = np.arange(len(o)) - np.searchsorted(c, c)
    per = max(4, int(np.ceil(2 * want / len(np.unique(c)))))
    out_s, out_r, width, n, lo = [], [], None, 0, 0
    while n < want // 2 and lo <= rank.max():     # fainter stars only when the bright ones do not do
        b = o[(rank >= lo) & (rank < lo + per)]
        lo += per
        if width is None:
            width = star_width(ref, rp[b[np.argsort(-rf[b])[:100]]])
        r_xy, r_ok, r_top = star_centres(ref, rp[b], width, clipped_too)
        s_xy, s_ok, s_top = star_centres(src, sp[j[b]], width, clipped_too)
        ok = r_ok & s_ok & (r_top > PEAK_SIGMA * ref_pk.sigma) & (s_top > PEAK_SIGMA * src_pk.sigma)
        out_s.append(s_xy[ok])
        out_r.append(r_xy[ok])
        n += int(ok.sum())
    return np.concatenate(out_s), np.concatenate(out_r)


def _clip(residual, keep):
    """Pairs to keep. Loose on purpose: a lens's colour grows faster than linearly
    toward the corners, so a homography misses the corner stars by a little, and a
    tight cut would drop exactly the stars the fit is for."""
    return residual < max(5.0 * 1.4826 * float(np.median(residual[keep])), 0.25)


def fit_homography(src: np.ndarray, dst: np.ndarray):
    """(3x3 src -> dst, kept, median residual px), or None. RANSAC, then least
    squares on the pairs that agree with it."""
    import cv2
    if len(src) < 8:
        return None
    M, inl = cv2.findHomography(src, dst, method=cv2.RANSAC, ransacReprojThreshold=2.5,
                                maxIters=2000, confidence=0.999)
    if M is None or inl is None:
        return None
    keep = inl.ravel().astype(bool)
    if keep.sum() < 8:
        return None
    r = np.hypot(*(_apply_h(M, src) - dst).T)
    for _ in range(4):
        new = _clip(r, keep)
        if new.sum() < 8:
            break
        M2, _ = cv2.findHomography(src[new], dst[new], 0)
        if M2 is None:
            break
        done = np.array_equal(new, keep)
        M, keep = M2, new
        r = np.hypot(*(_apply_h(M, src) - dst).T)
        if done:
            break
    return M, keep, float(np.median(r[keep]))


def fit_affine(src: np.ndarray, dst: np.ndarray):
    """(2x3 src -> dst, kept, median residual px): least squares with clipping."""
    keep = np.ones(len(src), bool)
    A = np.c_[src, np.ones(len(src))]
    for _ in range(6):
        X, *_ = np.linalg.lstsq(A[keep], dst[keep], rcond=None)
        r = np.hypot(*(A @ X - dst).T)
        new = _clip(r, keep)
        if new.sum() < 6 or np.array_equal(new, keep):
            break
        keep = new
    return X.T.copy(), keep, float(np.median(r[keep]))


def fit_poly(dst: np.ndarray, src: np.ndarray, order: int, scale):
    """The inverse map dst -> src as polynomials of positions divided by `scale`,
    in skimage's PolynomialTransform coefficient order: (2 x terms, kept, median
    residual px). Least squares with clipping."""
    p = dst / np.asarray(scale, np.float64)
    q = src / np.asarray(scale, np.float64)
    A = np.stack([p[:, 0] ** (j - i) * p[:, 1] ** i for j in range(order + 1) for i in range(j + 1)], axis=1)
    keep = np.ones(len(p), bool)
    for _ in range(6):
        X, *_ = np.linalg.lstsq(A[keep], q[keep], rcond=None)
        r = np.hypot(*((A @ X - q) * np.asarray(scale, np.float64)).T)
        new = _clip(r, keep)
        if new.sum() < 3 * A.shape[1] or np.array_equal(new, keep):
            break
        keep = new
    return X.T.copy(), keep, float(np.median(r[keep]))


def poly_maps(params: np.ndarray, shape, scale):
    """(map_x, map_y) float32 for cv2.remap from PolynomialTransform coefficients.

    Row by row the polynomial in x has fixed coefficients, so it is evaluated by
    Horner's rule over blocks of rows. skimage evaluates every power of every pixel
    (18 s on 26 MP; this takes under one). No matrix product on purpose: BLAS calls
    from two threads at once corrupt results on macOS."""
    H, W = int(shape[0]), int(shape[1])
    P = np.asarray(params, np.float64)
    n = P.shape[1]
    order = int(round((-3.0 + np.sqrt(9.0 - 4.0 * (2 - 2 * n))) / 2.0))
    x = np.arange(W, dtype=np.float64) / float(scale[0])
    y = np.arange(H, dtype=np.float64) / float(scale[1])
    out = []
    for ax in range(2):
        by_x = [np.zeros(H) for _ in range(order + 1)]     # coefficient of x**k at every row
        i_term = 0
        for j in range(order + 1):
            for i in range(j + 1):
                by_x[j - i] += P[ax, i_term] * y ** i
                i_term += 1
        m = np.empty((H, W), np.float32)
        for r0 in range(0, H, 128):
            r1 = min(H, r0 + 128)
            v = np.repeat(by_x[order][r0:r1, None], W, axis=1)
            for k in range(order - 1, -1, -1):
                v *= x
                v += by_x[k][r0:r1, None]
            v *= float(scale[ax])
            m[r0:r1] = v
        out.append(m)
    return out[0], out[1]
