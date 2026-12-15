#src/setiastro/saspro/gaia_blind_wide.py
#!/usr/bin/env python3
# ======================================================
#  gaia_blind_wide.py  —  blind plate solving for camera-lens fields
#
#  A rectilinear lens is a gnomonic projection about the FRAME CENTRE. Every
#  index quad was projected about its OWN A-B midpoint (gaia_quad_builder). On
#  a telescope field the two agree everywhere; on a 100-degree field they agree
#  only near the centre, because off-axis a TAN frame stretches the sky by
#  1/cos^2 radially and 1/cos tangentially, and a quad code is similarity-
#  invariant, not affine-invariant. So the flat-frame solver finds no match
#  however wide the index quads are: measured on a 17 mm frame (103 x 87 deg),
#  layers 7-9 and a trial 34-degree layer 10 gave no solve or no code matches
#  at all, while a 27-degree centre crop solved at once.
#
#  The fix is to measure the image the way the index was measured. For a
#  trial focal length f (pixels), pixel (x, y) is the direction
#  (x - cx, y - cy, f) from the camera. Quads are formed on those directions
#  with the builder's own rules (angular |AB| window, C and D the two
#  brightest inside the AB circle on the sphere) and coded after the builder's
#  own projection about the A-B midpoint, so a quad anywhere in the frame codes
#  the same as its index twin. A ladder of trial focal lengths covers fields
#  from about 30 to 140 degrees across the diagonal; each matched quad then
#  pins f itself (its A-B angle on the camera must equal the one on the sky).
#
#  Verification projects HYG stars (bundled; Hipparcos-complete to about V 8,
#  and unlike Gaia it HAS the naked-eye giants a wide frame is built from)
#  through the full rectilinear model, so it holds across the whole frame.
#
#  The pass finishes the job itself: a fit of rotation, focal length, optical
#  centre and radial distortion (k1, k2) to several hundred stars, written as a
#  TAN-SIP WCS. The seeded Gaia refinement cannot converge on a frame this wide
#  (measured: 11,731" RMS on 13 stars from a correct seed), so a wide solution
#  goes out complete rather than as a seed.
#
#  Written by Franklin Marek
#  www.setiastro.com
# ======================================================

from __future__ import annotations

import math
import time
from typing import Callable, Dict, List, Optional

import numpy as np

from setiastro.saspro.quad_core import quad_codes, mirror_codes, log_odds
from setiastro.saspro.gaia_quad_builder import _gnomonic, _radec_to_xyz
from setiastro.saspro.gaia_quad_index import BIN_TOL

ARCSEC = 206264.806247
LOG_ODDS_ACCEPT = math.log(1e9)        # same odds-to-solve as the flat solver

#: Trial fields, as the angle from the frame centre to a corner. 15 deg is a
#: 30-degree diagonal, where a flat frame starts to bend codes past their
#: tolerance; 70 deg is a 140-degree diagonal, about the widest rectilinear
#: lens made. Fisheyes are not rectilinear and are out of scope.
HALF_DIAG_MIN_DEG = 15.0
HALF_DIAG_MAX_DEG = 70.0
#: Focal-length ladder step. A wrong f bends a quad at angle t off-axis by
#: about eps*sin^2(t); 6 % keeps that inside the code tolerance for the quads
#: that matter, and the matched quad corrects f afterwards.
F_STEP = 0.06
#: A long side narrower than this is left to the flat-frame solver when the
#: header's pixel scale says so; it is faster there and just as reliable.
WIDE_MIN_FIELD_DEG = 30.0


# ─────────────────────────────────────────────────────────────────────────────
#  HYG
# ─────────────────────────────────────────────────────────────────────────────

_HYG = None


def _hyg():
    """(xyz, mag), brightest first, from the sky chart's bundled HYG table."""
    global _HYG
    if _HYG is None:
        from pathlib import Path
        from setiastro.saspro.resources import get_data_path
        z = np.load(Path(get_data_path("data/skychart")) / "stars_hyg.npz",
                    allow_pickle=False)
        ra = np.asarray(z["ra"], np.float64)
        dec = np.asarray(z["dec"], np.float64)
        mag = np.asarray(z["mag"], np.float64)
        ok = np.isfinite(ra) & np.isfinite(dec) & np.isfinite(mag)
        o = np.argsort(mag[ok], kind="stable")
        _HYG = (_radec_to_xyz(ra[ok][o], dec[ok][o]), mag[ok][o],
                ra[ok][o], dec[ok][o])
    return _HYG


# ─────────────────────────────────────────────────────────────────────────────
#  Camera model
# ─────────────────────────────────────────────────────────────────────────────

class LensModel:
    """
    Sky to pixel for a rectilinear lens:

        c   = R^T s                       (sky unit vector -> camera frame)
        xi  = c_x / c_z,  eta = c_y / c_z (ideal tangent plane, x mirrored
                                           when the frame is flipped)
        D   = 1 + k1 rho^2 + k2 rho^4,    rho^2 = xi^2 + eta^2
        x   = cx + f D xi,  y = cy + f D eta

    R maps camera to sky; R @ (0, 0, 1) is the optical axis on the sky.
    """

    def __init__(self, R, f, cx, cy, flip, k1=0.0, k2=0.0):
        self.R = np.asarray(R, np.float64)
        self.f = float(f)
        self.cx, self.cy = float(cx), float(cy)
        self.flip = bool(flip)
        self.k1, self.k2 = float(k1), float(k2)

    def copy(self):
        return LensModel(self.R.copy(), self.f, self.cx, self.cy, self.flip,
                         self.k1, self.k2)

    def ideal(self, xyz):
        """Tangent-plane coords of sky vectors; z for the in-front test."""
        c = np.asarray(xyz, np.float64) @ self.R
        z = c[:, 2]
        zz = np.where(z > 1e-9, z, 1e-9)
        xi = c[:, 0] / zz
        if self.flip:
            xi = -xi
        return xi, c[:, 1] / zz, z

    def distort(self, xi, eta):
        r2 = xi * xi + eta * eta
        d = 1.0 + self.k1 * r2 + self.k2 * r2 * r2
        return np.column_stack([self.cx + self.f * d * xi,
                                self.cy + self.f * d * eta])

    def to_pixel(self, xyz):
        xi, eta, z = self.ideal(xyz)
        return self.distort(xi, eta), z

    def corner_rho(self, w, h):
        """Ideal-plane radius of the farthest frame corner (undistorted)."""
        dx = max(abs(self.cx), abs(w - 1 - self.cx))
        dy = max(abs(self.cy), abs(h - 1 - self.cy))
        return math.hypot(dx, dy) / self.f

    def monotone(self, rho_max):
        """True if rho * D(rho) keeps rising out to rho_max: no fold-back."""
        r = np.linspace(0.0, rho_max, 200)
        g = 1.0 + 3.0 * self.k1 * r ** 2 + 5.0 * self.k2 * r ** 4
        return bool(np.all(g > 0.2))

    def axis_radec(self):
        a = self.R @ np.array([0.0, 0.0, 1.0])
        return (math.degrees(math.atan2(a[1], a[0])) % 360.0,
                math.degrees(math.asin(max(-1.0, min(1.0, a[2])))))


def _cam_vectors(xy, f, cx, cy):
    v = np.column_stack([xy[:, 0] - cx, xy[:, 1] - cy, np.full(len(xy), float(f))])
    return v / np.linalg.norm(v, axis=1)[:, None]


def _kabsch(cam, sky):
    """Rotation R with sky ~ R @ cam, least squares over row vectors."""
    U, _, Vt = np.linalg.svd(cam.T @ sky)
    d = np.sign(np.linalg.det(Vt.T @ U.T)) or 1.0
    return Vt.T @ np.diag([1.0, 1.0, d]) @ U.T


def _in_frame(xy, z, w, h, pad=0.0):
    return ((z > 0.05) & (xy[:, 0] >= -pad) & (xy[:, 0] < w + pad)
            & (xy[:, 1] >= -pad) & (xy[:, 1] < h + pad))


def _project_hyg(model, w, h, n_want):
    """
    The brightest ~n_want HYG stars that land in the frame (pixels, ids).
    Projects only to V 6.5 unless the frame needs more, which keeps a
    candidate check at a few milliseconds instead of projecting 80k stars.

    Only stars inside the frame's own angular extent are distorted: k1, k2
    are fitted out to the corners and mean nothing beyond, where a negative
    k2 turns D negative and folds stars from 80 degrees off-axis back into
    the frame (seen on a 35-degree crop, where they then steered the fit).
    """
    xyz, mag, _, _ = _hyg()
    rho_max = 1.15 * model.corner_rho(w, h)
    for cap in (6.5, 9.0):
        lim = int(np.searchsorted(mag, cap, side="right"))
        xi, eta, z = model.ideal(xyz[:lim])
        near = np.nonzero((z > 0.05) & (xi * xi + eta * eta <= rho_max * rho_max))[0]
        xy = model.distort(xi[near], eta[near])
        inb = _in_frame(xy, z[near], w, h)
        ids, xy = near[inb], xy[inb]
        if len(ids) >= n_want:
            break
    n = max(1, int(n_want))
    return xy[:n], ids[:n]


# ─────────────────────────────────────────────────────────────────────────────
#  Quads on the sphere
# ─────────────────────────────────────────────────────────────────────────────

def _sphere_quads(v, q_lo, q_hi, max_b_per_a=4):
    """
    gaia_quad_builder's quad rule over camera directions (brightest first):
    each A pairs with its brightest fainter B at an angle in [q_lo, q_hi];
    C and D are the two brightest stars inside the circle with AB as diameter,
    measured on the sphere.
    """
    n = len(v)
    empty = np.zeros((0, 4), np.int64)
    if n < 4:
        return empty
    ang = np.arccos(np.clip(v @ v.T, -1.0, 1.0))
    ia, ib = np.triu_indices(n, 1)               # A ascending, then B ascending
    sel = (ang[ia, ib] >= q_lo) & (ang[ia, ib] <= q_hi)
    A, B = ia[sel], ib[sel]
    if len(A) == 0:
        return empty
    mid = v[A] + v[B]
    mid /= np.linalg.norm(mid, axis=1)[:, None]
    rows = np.arange(len(A))
    inside = (mid @ v.T) >= np.cos(0.5 * ang[A, B])[:, None] - 1e-12
    inside[rows, A] = False
    inside[rows, B] = False
    ok = inside.sum(axis=1) >= 2
    c = np.argmax(inside, axis=1)                # brightest inside
    inside[rows, c] = False
    d = np.argmax(inside, axis=1)                # next brightest
    A, B, c, d = A[ok], B[ok], c[ok], d[ok]
    if len(A) == 0:
        return empty
    # the first max_b_per_a valid B for each A (brightest B first)
    start = np.r_[0, np.flatnonzero(np.diff(A)) + 1]
    rank = np.arange(len(A)) - np.repeat(start, np.diff(np.r_[start, len(A)]))
    keep = rank < max_b_per_a
    return np.column_stack([A[keep], B[keep], c[keep], d[keep]]).astype(np.int64)


def _f_ladder(img_w, img_h, f_hint=None):
    half_diag = 0.5 * math.hypot(img_w, img_h)
    if f_hint:
        return [float(f_hint) * s for s in (1.0, 0.94, 1.06, 0.88, 1.12)]
    f_hi = half_diag / math.tan(math.radians(HALF_DIAG_MIN_DEG))
    f_lo = half_diag / math.tan(math.radians(HALF_DIAG_MAX_DEG))
    out, f = [], f_hi
    while f >= f_lo:
        out.append(f)
        f *= (1.0 - F_STEP)
    return out


def _f_for_angle(dxy_a, dxy_b, target, f0):
    """Focal length at which two pixel offsets subtend `target` radians."""
    a = np.array([dxy_a[0], dxy_a[1], 0.0])
    b = np.array([dxy_b[0], dxy_b[1], 0.0])

    def ang(f):
        va, vb = a.copy(), b.copy()
        va[2] = vb[2] = f
        c = va @ vb / (np.linalg.norm(va) * np.linalg.norm(vb))
        return math.acos(max(-1.0, min(1.0, c)))

    f = float(f0)
    for _ in range(8):                         # secant on a monotone function
        g0 = ang(f) - target
        f1 = f * 1.01
        g1 = ang(f1) - target
        if abs(g1 - g0) < 1e-15:
            break
        f_new = f - g0 * (f1 - f) / (g1 - g0)
        if not np.isfinite(f_new) or f_new <= 0:
            break
        if abs(f_new - f) < 1e-3 * f:
            f = f_new
            break
        f = f_new
    return f


# ─────────────────────────────────────────────────────────────────────────────
#  Verification
# ─────────────────────────────────────────────────────────────────────────────

def _match(det, cat_xy, radius):
    """Mutual nearest neighbours within radius: (det idx, cat idx, dist)."""
    from scipy.spatial import cKDTree
    if len(cat_xy) == 0 or len(det) == 0:
        return (np.zeros(0, np.int64),) * 2 + (np.zeros(0),)
    d, j = cKDTree(cat_xy).query(det, k=1, distance_upper_bound=radius)
    ok = np.isfinite(d)
    di = np.nonzero(ok)[0]
    cj = j[ok]
    _, back = cKDTree(det).query(cat_xy[cj], k=1)
    keep = back == di
    return di[keep], cj[keep], d[ok][keep]


def _polish(model, det, w, h, sigma, rounds=3):
    """Refit R and f to the stars a candidate already matches (no distortion)."""
    xyz = _hyg()[0]
    m = model.copy()
    n_cat = max(30, 3 * len(det))
    for _ in range(rounds):
        cat_xy, ids = _project_hyg(m, w, h, n_cat)
        di, cj, _ = _match(det, cat_xy, 3.0 * sigma)
        if len(di) < 6:
            break
        sky = xyz[ids[cj]]
        cam = _cam_vectors(det[di], m.f, m.cx, m.cy)
        if m.flip:
            cam[:, 0] = -cam[:, 0]
        m.R = _kabsch(cam, sky)
        xi, eta, _ = m.ideal(sky)                  # f is linear given R
        dx = det[di, 0] - m.cx
        dy = det[di, 1] - m.cy
        den = float((xi * xi + eta * eta).sum())
        if den > 0:
            f_new = float((dx * xi + dy * eta).sum()) / den
            if np.isfinite(f_new) and 0.5 * m.f < f_new < 2.0 * m.f:
                m.f = f_new
    return m


def _score(model, det, w, h, sigma):
    cat_xy, _ = _project_hyg(model, w, h, max(30, 3 * len(det)))
    if len(cat_xy) < 10:
        return -np.inf, 0
    return log_odds(det, cat_xy, sigma, float(w * h), eps=0.35)


# ─────────────────────────────────────────────────────────────────────────────
#  Blind pass
# ─────────────────────────────────────────────────────────────────────────────

def solve_wide(det_xy: np.ndarray, img_w: int, img_h: int, layers: List,
               f_hint: Optional[float] = None, max_stars: int = 100,
               max_verify: int = 40, max_verify_total: int = 240,
               min_match: int = 12,
               status_cb: Optional[Callable[[str], None]] = None) -> Dict:
    """
    Blind solve of a wide rectilinear frame. `det_xy` brightest first.
    Returns {'ok', 'model' (LensModel), 'log_odds', 'n_match', 'layer',
    'error'}.
    """
    def say(m):
        if status_cb:
            status_cb(m)

    det = np.asarray(det_xy, np.float64)[:max_stars, :2]
    if len(det) < 12:
        return dict(ok=False, error=f"only {len(det)} stars detected")
    w, h = int(img_w), int(img_h)
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    diag = math.hypot(w, h)
    sigma = max(2.0, 0.004 * diag)              # lens distortion is not fitted yet
    ladder = _f_ladder(w, h, f_hint)
    _hyg()                                      # load now, not inside the timing
    t0 = time.perf_counter()
    say(f"Blind (wide field): {len(det)} brightest stars on the sphere, "
        f"{len(ladder)} trial focal lengths"
        + (" around the header's pixel scale" if f_hint else
           f" covering {2 * HALF_DIAG_MIN_DEG:.0f}°–{2 * HALF_DIAG_MAX_DEG:.0f}° "
           f"diagonals"))

    best_lo = -np.inf
    n_verified = 0
    for fi, f in enumerate(ladder, 1):
        v = _cam_vectors(det, f, cx, cy)
        d_ang = 2.0 * math.atan(0.5 * diag / f)          # diagonal, radians
        cands = []
        for layer in layers:
            q_lo = math.radians(layer.q_lo_arcmin / 60.0)
            q_hi = math.radians(layer.q_hi_arcmin / 60.0)
            if q_hi < 0.04 * d_ang or q_lo > 0.60 * d_ang:
                continue
            fq = _sphere_quads(v, q_lo, q_hi)
            if len(fq) == 0:
                continue
            mids = v[fq[:, 0]] + v[fq[:, 1]]
            mids /= np.linalg.norm(mids, axis=1)[:, None]
            pts = _gnomonic(v[fq], mids)                 # the builder's projection
            m4 = len(pts)
            code, idx, good, ab = quad_codes(pts.reshape(-1, 2),
                                             np.arange(4 * m4).reshape(m4, 4))
            if not good.any():
                continue
            code, idx, ab = code[good], idx[good], ab[good]
            qn = np.nonzero(good)[0]
            # Centroid noise plus a little for the lens: about 1.5 px of code
            # error over a baseline of |AB| * f pixels.
            tol = np.clip(4.5 / np.maximum(ab * f, 1.0), 0.004, BIN_TOL)
            mcode, midx = mirror_codes(code, idx)
            for flip, qc, qidx in ((False, code, idx), (True, mcode, midx)):
                qi, ci = layer.query(qc, tol)
                if len(qi) == 0:
                    continue
                ra_a, dec_a, ra_b, dec_b = layer.quad_ab(ci)
                sa = _radec_to_xyz(np.atleast_1d(ra_a), np.atleast_1d(dec_a))
                sb = _radec_to_xyz(np.atleast_1d(ra_b), np.atleast_1d(dec_b))
                for t, q in enumerate(qi):
                    quad = fq[qn[q]]
                    ia = int(quad[qidx[q, 0] % 4])
                    ib = int(quad[qidx[q, 1] % 4])
                    ang_s = math.acos(max(-1.0, min(1.0, float(sa[t] @ sb[t]))))
                    ang_c = math.acos(max(-1.0, min(1.0, float(v[ia] @ v[ib]))))
                    if ang_s <= 0 or abs(ang_c / ang_s - 1.0) > 0.12:
                        continue
                    f_c = _f_for_angle(det[ia] - (cx, cy), det[ib] - (cx, cy),
                                       ang_s, f)
                    va = _cam_vectors(det[[ia, ib]], f_c, cx, cy)
                    if flip:
                        va[:, 0] = -va[:, 0]
                    cam3 = np.stack([va[0], va[1], np.cross(va[0], va[1])])
                    sky3 = np.stack([sa[t], sb[t], np.cross(sa[t], sb[t])])
                    R = _kabsch(cam3, sky3)
                    cands.append((LensModel(R, f_c, cx, cy, flip),
                                  float(ab[q]), int(layer.layer_index)))
        if not cands:
            continue

        # True candidates agree on where the axis points and on f.
        ax = np.array([c[0].R[:, 2] for c in cands])
        fs = np.array([c[0].f for c in cands])
        agree = ((ax @ ax.T > math.cos(math.radians(2.0)))
                 & (np.abs(fs[:, None] / fs[None, :] - 1.0) < 0.05)).sum(1)
        order = np.lexsort((-np.array([c[1] for c in cands]), -agree))
        for k in order[:max_verify]:
            if n_verified >= max_verify_total:
                break
            model, _, lidx = cands[k]
            n_verified += 1
            m = _polish(model, det, w, h, sigma)
            lo, nm = _score(m, det, w, h, sigma)
            best_lo = max(best_lo, lo)
            if lo > LOG_ODDS_ACCEPT and nm >= min_match:
                ra0, dec0 = m.axis_radec()
                say(f"Blind (wide field): SOLVED on layer {lidx} — axis RA "
                    f"{ra0:.3f}° Dec {dec0:+.3f}°, focal length {m.f:.0f} px "
                    f"({ARCSEC / m.f:.2f}\"/px at the centre, "
                    f"{math.degrees(2 * math.atan(0.5 * diag / m.f)):.0f}° "
                    f"diagonal), {'mirrored' if m.flip else 'normal'} parity, "
                    f"{nm} of {len(det)} stars matched, log-odds {lo:,.0f} "
                    f"({n_verified} candidates, "
                    f"{time.perf_counter() - t0:.1f}s)")
                return dict(ok=True, model=m, log_odds=float(lo),
                            n_match=int(nm), layer=lidx, error="")
    say(f"Blind (wide field): no match over {len(ladder)} trial focal "
        f"lengths ({n_verified} candidates verified, best log-odds "
        f"{best_lo:,.0f}, {time.perf_counter() - t0:.1f}s)")
    return dict(ok=False, error=(f"wide-field pass found no match (best "
                                 f"log-odds {best_lo:,.0f})"))


# ─────────────────────────────────────────────────────────────────────────────
#  Lens fit
# ─────────────────────────────────────────────────────────────────────────────

def detect_deep(gray: np.ndarray, want: int = 1200) -> np.ndarray:
    """
    Many stars, spread over the whole frame, for the distortion fit.

    Detected on a block-mean copy no longer than ~4200 px and scaled back:
    a lens frame has stars to spare, centroids from a 2x2 bin are good to a
    fraction of a full pixel, and the full 51 MP extraction took 89 s.
    """
    from setiastro.saspro.star_alignment import _detect_stars_uniform
    g = np.asarray(gray, np.float32)
    b = max(1, int(math.ceil(max(g.shape[:2]) / 4200.0)))
    if b > 1:
        h2, w2 = g.shape[0] // b, g.shape[1] // b
        g = g[:h2 * b, :w2 * b].reshape(h2, b, w2, b).mean(axis=(1, 3), dtype=np.float32)
    best = None
    for s in (25.0, 15.0, 10.0, 6.0):
        try:
            c = _detect_stars_uniform(g, det_sigma=s, minarea=3 if b > 1 else 5,
                                      grid=(6, 8), max_per_cell=max(10, want // 40),
                                      max_total=want)
        except Exception:
            continue
        if c is None or len(c) == 0:
            continue
        best = c
        if len(c) >= 0.6 * want:
            break
    if best is None:
        return np.zeros((0, 2), np.float64)
    xy = np.asarray(best, np.float64)[:, :2]
    return xy * b + (b - 1) / 2.0            # binned pixel centre -> full pixel


def _rotvec_matrix(r):
    th = float(np.linalg.norm(r))
    if th < 1e-15:
        return np.eye(3)
    k = r / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * (K @ K)


def fit_lens(model: LensModel, det: np.ndarray, img_w: int, img_h: int,
             status_cb: Optional[Callable[[str], None]] = None) -> Dict:
    """
    Rotation, focal length, optical centre and k1, k2, fitted to `det` against
    HYG with a shrinking match radius. Returns {'ok', 'model', 'det', 'sky',
    'rms_px', 'n', 'error'}; det/sky are the final matched pairs.
    """
    from scipy.optimize import least_squares

    def say(m):
        if status_cb:
            status_cb(m)

    w, h = int(img_w), int(img_h)
    diag = math.hypot(w, h)
    det = np.asarray(det, np.float64)
    xyz = _hyg()[0]
    radii = [max(6.0, 0.006 * diag), max(4.0, 0.003 * diag),
             max(3.0, 0.0015 * diag), max(3.0, 0.0008 * diag),
             max(3.0, 0.0008 * diag)]

    def run(allow_k):
        m = model.copy()
        di = cj = ids = None
        for r_i, radius in enumerate(radii):
            cat_xy, ids = _project_hyg(m, w, h, max(60, int(1.5 * len(det))))
            di, cj, _ = _match(det, cat_xy, radius)
            if len(di) < 12:
                return None, f"only {len(di)} stars matched for the lens fit"
            sky = xyz[ids[cj]]
            pix = det[di]
            # distortion once the pose holds, and only with stars to pin it
            free_k = allow_k and r_i >= 1 and len(di) >= 40
            R0, base = m.R.copy(), m

            def unpack(p, base=base, R0=R0, free_k=free_k):
                mm = base.copy()
                mm.R = R0 @ _rotvec_matrix(p[0:3])
                mm.f = base.f * math.exp(p[3])
                mm.cx, mm.cy = base.cx + p[4], base.cy + p[5]
                if free_k:
                    mm.k1, mm.k2 = p[6], p[7]
                return mm

            def resid(p, sky=sky, pix=pix, unpack=unpack):
                xy, _ = unpack(p).to_pixel(sky)
                return (xy - pix).ravel()

            p0 = [0.0] * 6 + ([m.k1, m.k2] if free_k else [])
            sol = least_squares(resid, np.array(p0, np.float64), loss="soft_l1",
                                f_scale=max(1.0, 0.3 * radius), x_scale="jac",
                                max_nfev=200)
            m = unpack(sol.x)
        return (m, di, cj, ids), ""

    out, err = run(True)
    if out is not None and not out[0].monotone(1.05 * out[0].corner_rho(w, h)):
        say("Blind (wide field): the distortion fit folds back inside the frame; "
            "refitting without it")
        out, err = run(False)
    if out is None:
        return dict(ok=False, error=err)
    m, di, cj, ids = out

    xy, _ = m.to_pixel(xyz[ids[cj]])
    res = np.hypot(*(xy - det[di]).T)
    keep = res < max(3.0, 4.0 * float(np.median(res)) + 1.0)
    rms = float(np.sqrt(np.mean(res[keep] ** 2)))
    say(f"Blind (wide field): lens fit — {int(keep.sum())} stars, RMS "
        f"{rms:.2f} px, focal length {m.f:.1f} px, optical centre offset "
        f"({m.cx - (w - 1) / 2.0:+.1f}, {m.cy - (h - 1) / 2.0:+.1f}) px, "
        f"k1 {m.k1:+.4f}, k2 {m.k2:+.4f}")
    return dict(ok=True, model=m, det=det[di][keep], sky=xyz[ids[cj]][keep],
                rms_px=rms, n=int(keep.sum()), error="")


# ─────────────────────────────────────────────────────────────────────────────
#  TAN-SIP
# ─────────────────────────────────────────────────────────────────────────────

def _sip_terms(order):
    return [(p, q) for p in range(order + 1) for q in range(order + 1 - p)
            if p + q >= 2]


def _fit_poly(u, v, target, order, s):
    """Least squares of target over u^p v^q (2 <= p+q <= order), in units of s."""
    terms = _sip_terms(order)
    un, vn = u / s, v / s
    A = np.column_stack([un ** p * vn ** q for p, q in terms])
    c, *_ = np.linalg.lstsq(A, target / s, rcond=None)
    return {t: float(ci) * s / s ** (t[0] + t[1]) for t, ci in zip(terms, c)}


def model_to_header(m: LensModel, img_w: int, img_h: int):
    """
    The lens model as a FITS TAN-SIP header. CRPIX is the optical centre and
    CRVAL the optical axis, so TAN carries the projection exactly and SIP only
    the radial distortion: AP/BP (ideal -> pixel) are exact at order 5 for
    k1, k2; A/B (pixel -> ideal) are fitted to the inverse on a grid, at
    order 7 or 9 when a lower order cannot follow it to a quarter pixel.
    Returns (header, max SIP error in px).
    """
    best = None
    for order in (5, 7, 9):
        hdr, err = _model_to_header(m, img_w, img_h, order)
        if best is None or err < best[1]:
            best = (hdr, err)
        if err <= 0.25:
            break
    return best


def _model_to_header(m: LensModel, img_w: int, img_h: int, order: int):
    from astropy.io.fits import Header

    w, h = int(img_w), int(img_h)
    sgn = -1.0 if m.flip else 1.0
    ra0, dec0 = m.axis_radec()
    n0 = m.R[:, 2]
    east = np.cross([0.0, 0.0, 1.0], n0)
    if np.linalg.norm(east) < 1e-12:
        east = np.array([1.0, 0.0, 0.0])
    east /= np.linalg.norm(east)
    north = np.cross(n0, east)
    ex, ey = m.R[:, 0], m.R[:, 1]
    # ideal (xi, eta) = (sgn*u', v')/f ; sky tangent = M @ (cam x, cam y)
    M = np.array([[east @ ex, east @ ey], [north @ ex, north @ ey]])
    CD = math.degrees(1.0) / m.f * (M @ np.diag([sgn, 1.0]))

    # grid over the frame, offsets from the optical centre (0-based pixels)
    gx, gy = np.meshgrid(np.linspace(0, w - 1, 48), np.linspace(0, h - 1, 36))
    u = gx.ravel() - m.cx
    v = gy.ravel() - m.cy
    # pixel -> ideal: solve rho = |(u, v)| / (f D(rho))
    r_pix = np.hypot(u, v) / m.f
    rho = r_pix.copy()
    for _ in range(30):
        d = 1.0 + m.k1 * rho ** 2 + m.k2 * rho ** 4
        rho = r_pix / d
    d = 1.0 + m.k1 * rho ** 2 + m.k2 * rho ** 4
    up, vp = u / d, v / d                         # undistorted pixel offsets
    s = 0.5 * max(w, h)
    A = _fit_poly(u, v, up - u, order, s)
    B = _fit_poly(u, v, vp - v, order, s)
    # ideal -> pixel (inverse), on the ideal grid
    rr = np.hypot(up, vp) / m.f
    dd = 1.0 + m.k1 * rr ** 2 + m.k2 * rr ** 4
    AP = _fit_poly(up, vp, up * dd - up, order, s)
    BP = _fit_poly(up, vp, vp * dd - vp, order, s)

    def ev(c, a, b):
        return sum(val * a ** p * b ** q for (p, q), val in c.items())
    err = float(np.max(np.hypot(u + ev(A, u, v) - up, v + ev(B, u, v) - vp)))
    err = max(err, float(np.max(np.hypot(up + ev(AP, up, vp) - u,
                                         vp + ev(BP, up, vp) - v))))

    hdr = Header()
    hdr["CTYPE1"], hdr["CTYPE2"] = "RA---TAN-SIP", "DEC--TAN-SIP"
    hdr["CRPIX1"], hdr["CRPIX2"] = m.cx + 1.0, m.cy + 1.0
    hdr["CRVAL1"], hdr["CRVAL2"] = float(ra0), float(dec0)
    hdr["CD1_1"], hdr["CD1_2"] = float(CD[0, 0]), float(CD[0, 1])
    hdr["CD2_1"], hdr["CD2_2"] = float(CD[1, 0]), float(CD[1, 1])
    hdr["RADESYS"] = "ICRS"
    hdr["WCSAXES"] = 2
    for name, coefs in (("A", A), ("B", B), ("AP", AP), ("BP", BP)):
        hdr[f"{name}_ORDER"] = order
        for (p, q), val in coefs.items():
            hdr[f"{name}_{p}_{q}"] = val
    return hdr, err


def wcs_residuals_arcsec(hdr, det_xy, sky_xyz):
    """Separation between each detection through the WCS and its star."""
    from astropy.wcs import WCS
    wcs = WCS(hdr, relax=True)
    ra, dec = wcs.all_pix2world(det_xy[:, 0], det_xy[:, 1], 0)
    p = _radec_to_xyz(np.asarray(ra), np.asarray(dec))
    c = np.clip((p * sky_xyz).sum(1), -1.0, 1.0)
    return np.degrees(np.arccos(c)) * 3600.0


# ─────────────────────────────────────────────────────────────────────────────
#  Entry point
# ─────────────────────────────────────────────────────────────────────────────

#: The lens fit passes when its RMS through the written WCS is within this
#: many pixels -- the same 2 px plate_solver's own quality gate allows. A fit
#: that misses it goes out seed-grade, so the binned retries get their turn.
WIDE_GATE_PX = 2.0
WIDE_MIN_STARS = 20


def wide_solution(gray: np.ndarray, det_bright: np.ndarray, layers: List,
                  scale_hint_arcsec: Optional[float] = None,
                  status_cb: Optional[Callable[[str], None]] = None):
    """
    The whole wide-field solve on a stretched gray frame: blind match, lens
    fit, TAN-SIP header. Returns (True, Header) or (False, reason).

    The header is a SOLUTION, not a seed, and BLNDWIDE says so: plate_solver
    hands it out as it is, because its seeded refinement cannot converge on a
    field this wide. When the lens fit fails or misses the gate, the header
    still carries the verified placement but is marked SOLVSRC='quad-seed',
    like the flat solver's own fallback, so the binned retries run.
    """
    def say(m):
        if status_cb:
            status_cb(m)

    h, w = gray.shape[:2]
    det_bright = np.asarray(det_bright, np.float64)
    f_hint = (ARCSEC / float(scale_hint_arcsec)) if scale_hint_arcsec else None
    res = solve_wide(det_bright[:, :2], w, h, layers, f_hint=f_hint,
                     status_cb=status_cb)
    if not res["ok"] and f_hint is not None:
        say("Blind (wide field): nothing near the header's pixel scale; "
            "trying every focal length")
        res = solve_wide(det_bright[:, :2], w, h, layers, status_cb=status_cb)
    if not res["ok"]:
        return False, res["error"]

    model = res["model"]
    say("Blind (wide field): fitting the lens to the whole frame…")
    fit = dict(ok=False, error="not run")
    try:
        deep = detect_deep(gray, want=1200)
        fit = fit_lens(model, deep, w, h, status_cb=status_cb)
    except Exception as e:                       # keep the placement
        fit = dict(ok=False, error=f"{type(e).__name__}: {e}")

    full = False
    why = ""
    hdr, sip_err = model_to_header(fit["model"] if fit["ok"] else model, w, h)
    if fit["ok"]:
        r = wcs_residuals_arcsec(hdr, fit["det"], fit["sky"])
        rms = float(np.sqrt(np.mean(r ** 2)))
        p95 = float(np.percentile(r, 95))
        scale_c = ARCSEC / fit["model"].f
        hdr["SOLVRMS"] = (round(rms, 3), "Astrometric fit RMS vs HYG [arcsec]")
        hdr["SOLVP95"] = (round(p95, 3), "95th percentile fit residual [arcsec]")
        hdr["SOLVNSTR"] = (int(len(r)), "Number of stars in astrometric fit")
        full = (len(r) >= WIDE_MIN_STARS and rms <= WIDE_GATE_PX * scale_c)
        if not full:
            why = (f"lens fit {rms:.1f}\" RMS ({rms / scale_c:.2f} px) on "
                   f"{len(r)} stars misses the {WIDE_GATE_PX:.0f} px / "
                   f"{WIDE_MIN_STARS}-star gate")
        else:
            say(f"Blind (wide field): solution — {len(r)} stars, RMS "
                f"{rms:.1f}\" ({rms / scale_c:.2f} px), p95 {p95:.1f}\", SIP "
                f"order {hdr['A_ORDER']}")
    else:
        why = f"lens fit failed: {fit['error']}"

    hdr["BLNDWIDE"] = (True, "Wide-field lens solve: a solution, not a seed")
    hdr["BLNDODDS"] = (round(res["log_odds"], 1),
                       "Blind solve log-odds vs background")
    hdr["BLNDLAYR"] = (int(res["layer"]), "Quad index layer that matched")
    hdr["BLNDPAR"] = ("flipped" if model.flip else "normal",
                      "Quad match parity (normal|flipped)")
    if not full:
        say(f"Blind (wide field): placement only — {why}")
        hdr["SOLVSRC"] = ("quad-seed", "Verified placement; no distortion fit")
        hdr.add_history(f"SASpro: wide-field placement only; {why}")
    return True, hdr
