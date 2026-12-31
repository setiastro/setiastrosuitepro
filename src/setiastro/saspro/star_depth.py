# src/setiastro/saspro/star_depth.py — depth for the stars of a stars-only image
# =============================================================================
#
#  Nebula Flythrough's stars layer used to be one flat picture: every star moved
#  alike. Here each star gets its own distance and its own motion:
#
#      find_stars()       the stars of a stars-only image
#      gaia_distances()   their distances, from Gaia parallaxes, through the image's WCS
#      random_distances() believable distances where Gaia has none
#      StarScene          every star cut out of the image, drawn at its own place and size
#
#  The cut-outs and what is left over (faint glow) add up to the original image exactly,
#  so the first frame is the photo itself.
#
#  Written by Franklin Marek  |  www.setiastro.com
#
# =============================================================================
from __future__ import annotations

import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import cv2
import numpy as np
from numba import njit

LY_PER_PC = 3.26156
_FLOOR = 0.0015         # light below this (of 1.0) belongs to no star
_DISK_LENGTH_KPC = 1.35 # scale length of the distance prior (Bailer-Jones 2015)


# ---------------------------------------------------------------------------
# Finding the stars
# ---------------------------------------------------------------------------

@njit(nogil=True, cache=True)
def _measure(R, xs, ys, r_cap, floor, least, prof, prof_n, spread):
    """For each star, brightest first: its brightness by distance from the centre (the 75th
    percentile of each ring, so a neighbour does not count but a lopsided star does), less what it
    sits on, falling outwards. Its light is then taken out of R, so that a bump on the glow of a big
    star is not mistaken for a star of its own. A star less than least[k] high in R is left alone.
    prof: (stars, r_cap + 2); prof_n: the rings used; spread: how much of a ring just outside the
    star is nearly as bright as its centre (a knot on a ridge, such as a spike, has a lot)."""
    H, W = R.shape
    ring = np.empty(128, np.float32)
    for k in range(xs.size):
        cx, cy = int(xs[k]), int(ys[k])
        top = float(R[cy, cx])
        if top <= least[k]:
            continue
        last = top
        prof[k, 0] = top
        n_used = r_cap
        base = held = 0.0
        flats = first = 0
        for r in range(1, r_cap + 1):
            n = min(128, max(8, int(6.2832 * r)))
            m = 0
            for i in range(n):
                a = 6.283185307 * i / n
                x = int(cx + r * math.cos(a) + 0.5)
                y = int(cy + r * math.sin(a) + 0.5)
                if 0 <= x < W and 0 <= y < H:
                    ring[m] = R[y, x]
                    m += 1
            if m == 0:
                n_used = r
                break
            s = np.sort(ring[:m])
            v = min(last, float(s[min(m - 1, int(0.75 * m))]))
            prof[k, r] = v
            last = v
            if v < floor:
                n_used = r
                break
            if top > 0.5 and v > 0.97 * top:
                continue                # still on the flat top of a clipped star
            if r >= 4:
                back = prof[k, r - 3]
                # flat: the star has ended on something brighter. The halo of a bright star falls
                # slowly and is still its own, and a neighbour can hold a few of its rings up.
                if (back - v) / (3.0 * back) < min(0.02, 0.5 / r) * (0.25 if top > 0.8 else 1.0):
                    if flats == 0:
                        first, held = r - 1, v
                    flats += 1
                    if flats > (4 + r // 5 if top > 0.8 else 0):
                        n_used, base = first, held
                        break
                else:
                    flats = 0
        if last > 0.97 * top:           # never fell: no star
            base = top
        if top - base <= least[k]:
            for r in range(n_used + 1):
                prof[k, r] = 0.0
            continue
        for r in range(n_used + 1):
            prof[k, r] = max(0.0, prof[k, r] - base)
            if n_used == r_cap:         # a halo larger than that ends softly
                prof[k, r] *= min(1.0, 2.5 * (r_cap - r) / r_cap)
        prof_n[k] = n_used
        r = 1
        while r < n_used and prof[k, r] > 0.35 * prof[k, 0]:
            r += 1
        r = max(5, r + 2)
        hot = 0
        for i in range(64):
            a = 6.283185307 * i / 64
            x, y = int(cx + r * math.cos(a) + 0.5), int(cy + r * math.sin(a) + 0.5)
            if 0 <= x < W and 0 <= y < H and R[y, x] - base > 0.7 * prof[k, 0]:
                hot += 1
        spread[k] = hot / 64.0
        for y in range(max(0, cy - n_used), min(H, cy + n_used + 1)):
            for x in range(max(0, cx - n_used), min(W, cx + n_used + 1)):
                d = math.sqrt((x - cx) ** 2 + (y - cy) ** 2)
                i = int(d)
                if i < n_used:
                    f = d - i
                    R[y, x] = max(0.0, R[y, x] - prof[k, i] * (1.0 - f) - prof[k, i + 1] * f)


def _reach(h, w) -> int:
    """The largest round star, in pixels."""
    return int(min(220, max(12, 0.09 * max(h, w))))


def _light(img: np.ndarray) -> np.ndarray:
    return img if img.ndim == 2 else img.max(axis=2)


def find_stars(img: np.ndarray, max_stars: int = 60000) -> dict:
    """The stars of a stars-only image (float32, 0-1), brightest first:
    {"x", "y" (pixels), "peak", "flux"}."""
    L = np.ascontiguousarray(_light(img), dtype=np.float32)
    s = cv2.GaussianBlur(L, (0, 0), 1.2)
    small = s[::4, ::4]
    noise = 1.4826 * float(np.median(np.abs(small - np.median(small))))
    limit = max(0.012, float(np.median(small)) + 5.0 * noise)
    # wider blurs break the tie on a clipped, flat core: one peak in its middle
    key = s + 2e-2 * cv2.GaussianBlur(L, (0, 0), 4.0) + 1e-2 * cv2.GaussianBlur(L, (0, 0), 14.0)
    top = cv2.dilate(key, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    ys, xs = np.nonzero((key >= top) & (s > limit))
    order = np.argsort(-key[ys, xs], kind="stable")[:4 * max_stars]
    xs, ys = xs[order].astype(np.float32), ys[order].astype(np.float32)
    n = xs.size
    if n == 0:
        return dict(x=xs, y=ys, peak=xs, flux=xs)
    peak = s[ys.astype(np.int64), xs.astype(np.int64)]
    r_cap = _reach(*L.shape)
    prof, used, spread = np.zeros((n, r_cap + 2), np.float32), np.zeros(n, np.int64), np.zeros(n, np.float32)
    # a bump on a bigger star's glow is no star, nor is a knot on a spike
    _measure(s, xs, ys, r_cap, _FLOOR, np.maximum(limit, 0.3 * peak), prof, used, spread)
    good = (prof[:, 0] > 0) & ((spread < 0.12) | (prof[:, 0] > 0.8))
    xs, ys, peak, prof = xs[good], ys[good], peak[good], prof[good]
    r = np.arange(r_cap + 2, dtype=np.float32)
    flux = (prof * (2 * np.pi * r + 1)).sum(axis=1)
    order = np.argsort(-flux, kind="stable")[:max_stars]
    return dict(x=xs[order], y=ys[order], peak=peak[order], flux=flux[order])


# ---------------------------------------------------------------------------
# Distances
# ---------------------------------------------------------------------------

@dataclass
class StarField:
    """The stars of one image and how far each is, relative to the subject (1.0), which the camera
    flies towards. The subject's distance is taken as the median of the 100 brightest stars: in a
    typical image most stars are faint ones far behind it."""
    x: np.ndarray                   # fractions of the width / height, so they fit any size of the image
    y: np.ndarray
    rel: np.ndarray                 # distance / subject's distance
    source: str = "random"          # "gaia" or "random"
    n_gaia: int = 0                 # stars with a Gaia distance; the others were drawn
    subject_ly: float = 0.0
    near_ly: float = 0.0
    far_ly: float = 0.0
    problem: str = ""               # why Gaia was not used: "", "no_wcs", "no_catalogue", "no_match"
    detail: str = field(default="", repr=False)

    def subject_rel(self, ly: float) -> float:
        """A distance the user gave for the subject (0 = none), relative to the one found here."""
        return float(ly) / self.subject_ly if ly > 0 and self.source == "gaia" and self.subject_ly > 0 else 1.0


def distance_pc(parallax, error=None, gmag=None) -> np.ndarray:
    """The most likely distance for each parallax (mas), NaN where there is none. 1 / parallax
    breaks down for the faint, far stars that fill most images (it is even negative for some), so
    this is the mode of the posterior with an exponentially thinning disk (Bailer-Jones 2015).
    DR3 libraries hold no error: the typical one for the star's brightness is used."""
    plx = np.asarray(parallax, np.float64)
    g = np.full(plx.shape, 18.0) if gmag is None else np.asarray(gmag, np.float64)
    usual = np.interp(np.where(np.isfinite(g), g, 18.0), [13, 15, 16, 17, 18, 19, 20, 21],
                      [0.02, 0.03, 0.045, 0.07, 0.12, 0.25, 0.5, 1.3])
    err = usual if error is None else np.asarray(error, np.float64)
    err = np.maximum(np.where(np.isfinite(err) & (err > 0), err, usual), 0.02)
    out = np.full(plx.shape, np.nan)
    d = np.geomspace(0.002, 30.0, 900)              # kpc, 1 % steps
    prior = 2 * np.log(d) - d / _DISK_LENGTH_KPC
    idx = np.nonzero(np.isfinite(plx))[0]
    for i in range(0, idx.size, 4000):
        j = idx[i:i + 4000]
        lp = prior - 0.5 * ((plx[j, None] - 1.0 / d) / err[j, None]) ** 2
        out[j] = 1000.0 * d[np.argmax(lp, axis=1)]
    return out


def _of_bright(values, flux) -> float:
    """The median of the 100 brightest stars."""
    return float(np.median(values[np.argsort(-flux, kind="stable")[:100]]))


def random_distances(flux, rng, slope=-0.2, scatter=0.7) -> np.ndarray:
    """Relative distances drawn like a real field's: a wide spread, brighter stars nearer on average."""
    lf = np.log(np.maximum(np.asarray(flux, np.float64), 1e-6))
    ln = slope * (lf - np.median(lf)) + rng.normal(0.0, scatter, lf.size) if lf.size else lf
    d = np.exp(ln)
    return np.clip(d / _of_bright(d, flux) if d.size else d, 0.05, 20.0).astype(np.float32)


def _sky_box(wcs, w, h):
    """(ra_lo, ra_hi, dec_lo, dec_hi, ra0, dec0, radius) in degrees; ra_lo > ra_hi across RA 0."""
    t = np.linspace(0, 1, 9)
    ex = np.concatenate([t * (w - 1), t * (w - 1), 0 * t, 0 * t + w - 1, [0.5 * (w - 1)]])
    ey = np.concatenate([0 * t, 0 * t + h - 1, t * (h - 1), t * (h - 1), [0.5 * (h - 1)]])
    ra, dec = (np.asarray(v, float) for v in wcs.all_pix2world(ex, ey, 0))
    if not (np.isfinite(ra).all() and np.isfinite(dec).all()):
        raise ValueError("the plate solution gives no sky positions")
    ra0, dec0 = float(ra[-1]), float(dec[-1])
    dra = (ra - ra0 + 180.0) % 360.0 - 180.0
    c = np.cos(np.radians(dec)) * math.cos(math.radians(dec0)) * np.cos(np.radians(dra)) + \
        np.sin(np.radians(dec)) * math.sin(math.radians(dec0))
    radius = float(np.degrees(np.arccos(np.clip(c, -1, 1))).max())
    lo, hi = max(-90.0, dec0 - radius), min(90.0, dec0 + radius)
    if hi > 88.0 or lo < -88.0 or radius > 45:
        return 0.0, 360.0, lo, hi, ra0, dec0, radius
    pad = 0.002
    return (ra0 + dra.min() - pad) % 360.0, (ra0 + dra.max() + pad) % 360.0, \
        float(dec.min()) - pad, float(dec.max()) + pad, ra0, dec0, radius


def _from_library(box, mag):
    """(ra, dec, parallax, error, G, pmra, pmdec, epoch) from the installed Gaia astrometric library."""
    from setiastro.saspro.gaia_database import get_astro_library
    lib = get_astro_library()
    if not lib.installed_bands():
        return None
    rows = lib.find_stars_in_box(*box[:4], max_mag=mag)
    cols = ("ra", "dec", "parallax", "parallax_error", "gmag", "pmra", "pmdec", "ref_epoch")
    return np.array([[np.nan if getattr(s, c) is None else getattr(s, c) for c in cols] for s in rows],
                    np.float64).reshape(-1, len(cols))


def _from_esa(box, enough):
    """The same columns from the Gaia archive (DR3), as deep as it takes for `enough` stars."""
    import requests
    ra, dec, radius = box[4], box[5], min(box[6], 5.0)
    got = np.zeros((0, 8))
    for mag in (15, 17):
        q = (f"SELECT TOP 40000 ra, dec, parallax, parallax_error, phot_g_mean_mag, pmra, pmdec "
             f"FROM gaiadr3.gaia_source WHERE 1 = CONTAINS(POINT(ra, dec), CIRCLE({ra:.5f}, {dec:.5f}, {radius:.4f})) "
             f"AND phot_g_mean_mag < {mag}")
        try:
            for pause in (1.0, 2.0, 3.0, 5.0, None):    # a 503 when busy, and an answer a moment later
                r = requests.post("https://gea.esac.esa.int/tap-server/tap/sync", timeout=(10, 40),
                                  data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": q})
                if r.status_code < 500 or pause is None:
                    break
                time.sleep(pause)
            r.raise_for_status()
        except requests.RequestException:
            if len(got):
                break                   # the brighter ones are better than none
            raise
        a = np.array([[float(v) if v not in ("", "null") else np.nan for v in ln.split(",")]
                      for ln in r.text.strip().splitlines()[1:]], np.float64).reshape(-1, 7)
        got = np.column_stack([a, np.full(len(a), 2016.0)])
        if len(got) >= enough:
            break
    return got


def _from_vizier(box, rows, status=None):
    """The same columns for the brightest `rows` stars, from Gaia DR3 at VizieR."""
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    from setiastro.saspro import cds_health
    names = ["RA_ICRS", "DE_ICRS", "Plx", "e_Plx", "Gmag", "pmRA", "pmDE"]
    centre, radius = SkyCoord(box[4], box[5], unit="deg"), min(box[6], 5.0) * u.deg

    def run(host):
        v = cds_health.vizier_client(host, columns=names[:4] + ["+Gmag"] + names[5:], row_limit=int(rows), timeout=60)
        return v.query_region(centre, radius=radius, catalog="I/355/gaiadr3")
    res, _host = cds_health.query_vizier(run, context="I/355/gaiadr3", require_rows=True, timeout=60.0, status_cb=status)
    t = res[0]
    a = [np.ma.filled(np.ma.asarray(t[c], dtype=np.float64), np.nan) for c in names]
    return np.column_stack(a + [np.full(len(t), 2016.0)])


def _match(sx, sy, gx, gy, gmag, tol):
    """For each star the brightest Gaia source within tol pixels, or -1."""
    from scipy.spatial import cKDTree
    near = cKDTree(np.column_stack([gx, gy])).query_ball_point(np.column_stack([sx, sy]), tol)
    g = np.where(np.isfinite(gmag), gmag, 99.0)
    return np.array([min(c, key=g.__getitem__) if c else -1 for c in near], np.int64)


def _settle(sx, sy, gx, gy, gmag, reach):
    """The catalogue's pixel positions moved onto the stars: a plate solution can sit a few pixels off
    (one made before a crop, a drizzle or a distortion). Found from the brightest of both."""
    from scipy.spatial import cKDTree
    b = np.argsort(np.where(np.isfinite(gmag), gmag, 99.0), kind="stable")[:600]
    n = min(sx.size, 900)
    tree = cKDTree(np.column_stack([sx[:n], sy[:n]]))
    near = tree.query_ball_point(np.column_stack([gx[b], gy[b]]), reach)
    gi = np.repeat(b, [len(c) for c in near])
    si = np.array([i for c in near for i in c], np.int64)
    if si.size < 8:
        return gx, gy
    move = np.column_stack([sx[si] - gx[gi], sy[si] - gy[gi]])
    # the offset most pairs agree on; wrong pairs scatter all over
    close = cKDTree(move)
    votes = np.array([len(c) for c in close.query_ball_point(move, 1.5)])
    m = np.median(move[close.query_ball_point(move[votes.argmax()], 1.5)], axis=0)
    gx, gy = gx + m[0], gy + m[1]
    for tol in (4.0, 2.5):              # then a little scale, turn and shear
        d, i = tree.query(np.column_stack([gx[b], gy[b]]), distance_upper_bound=tol)
        ok = np.isfinite(d)
        if ok.sum() < 30:
            break
        c0, c1 = gx[b].mean(), gy[b].mean()
        A = np.column_stack([gx[b][ok] - c0, gy[b][ok] - c1, np.ones(ok.sum())])
        px, py = (np.linalg.lstsq(A, v[i[ok]], rcond=None)[0] for v in (sx, sy))
        if max(abs(px[0] - 1), abs(px[1]), abs(py[0]), abs(py[1] - 1)) > 0.01:
            break
        u, v = gx - c0, gy - c1
        gx, gy = px[0] * u + px[1] * v + px[2], py[0] * u + py[1] * v + py[2]
    return gx, gy


def gaia_distances(stars: dict, wcs, w: int, h: int, year: float | None = None, status=None, online=True):
    """({"pc": distance per star, NaN without}, problem, detail). problem: "" when Gaia fits the image."""
    n = stars["x"].size
    try:
        box = _sky_box(wcs, w, h)
    except Exception as e:
        return None, "no_wcs", str(e)
    cat, detail = None, ""

    def place(c):
        ra, dec = c[:, 0].copy(), c[:, 1].copy()
        if year:                        # proper motion to the date of the photo
            dt = np.nan_to_num(year - c[:, 7])
            dec += np.nan_to_num(c[:, 6]) * dt / 3.6e6
            ra += np.nan_to_num(c[:, 5]) * dt / 3.6e6 / np.maximum(0.01, np.cos(np.radians(dec)))
        x, y = wcs.all_world2pix(ra, dec, 0, quiet=True)
        ok = np.isfinite(x) & np.isfinite(y) & (x > -20) & (y > -20) & (x < w + 20) & (y < h + 20)
        return np.asarray(x)[ok], np.asarray(y)[ok], c[ok]

    try:
        for mag in (13.0, 15.0, 16.5, 18.0, 19.5):      # as deep as the image goes, no deeper
            got = _from_library(box, mag)
            if got is None:
                break
            cat = place(got)
            if cat[0].size >= 1.3 * n or cat[0].size > 80000:
                break
    except Exception as e:
        detail = str(e)
    if (cat is None or cat[0].size < 10) and online:      # the archive itself, or a copy at VizieR
        many = min(20000, max(500, 4 * n))
        for ask in (lambda: _from_esa(box, 1.3 * n), lambda: _from_vizier(box, many, status)):
            try:
                cat = place(ask())
                if cat[0].size >= 10:
                    break
            except Exception as e:
                detail = str(e)
    if cat is None or cat[0].size < 10:
        return None, "no_catalogue", detail
    gx, gy, c = cat
    tol = max(2.5, w / 2000.0)
    sx, sy, mag = stars["x"].astype(np.float64), stars["y"].astype(np.float64), c[:, 4]
    gx, gy = _settle(sx, sy, gx, gy, mag, max(12.0, w / 150.0))
    # Does the solution belong to this image? The brightest stars against the brightest of the
    # catalogue, and the same with the catalogue shifted aside, which is what chance alone gives.
    k = min(n, 800)
    top = np.argsort(np.where(np.isfinite(mag), mag, 99.0), kind="stable")[:2 * k]
    off = 9.0 * tol

    def share_at(dx, dy):
        return float((_match(sx[:k], sy[:k], gx[top] + dx, gy[top] + dy, mag[top], tol) >= 0).mean())
    share, chance = share_at(0, 0), max(share_at(off, off), share_at(-off, off))
    if share * k < 8 or share < 0.25 or share < 2.0 * chance:
        return None, "no_match", f"{share:.0%} of the brightest stars match, {chance:.0%} by chance"
    hit = _match(sx, sy, gx, gy, mag, tol)
    pc = np.full(n, np.nan)
    d = distance_pc(c[:, 2], c[:, 3], c[:, 4])
    pc[hit >= 0] = d[hit[hit >= 0]]
    return {"pc": pc}, "", f"{share:.0%} of the brightest stars match, {chance:.0%} by chance"


def build_field(img: np.ndarray, wcs=None, year: float | None = None, use_gaia=True, status=None,
                online=True) -> StarField:
    """Find the stars of a stars-only image and give each a distance: Gaia's where the plate solution
    leads to one, a drawn one elsewhere. The same image always gets the same distances."""
    h, w = img.shape[:2]
    st = find_stars(img)
    n = st["x"].size
    rng = np.random.default_rng(20261231)
    x, y = (st["x"] + 0.5) / w, (st["y"] + 0.5) / h
    if n and use_gaia and wcs is not None:
        got, problem, detail = gaia_distances(st, wcs, w, h, year, status, online)
        if got is not None and np.isfinite(got["pc"]).sum() >= 8:
            pc = got["pc"]
            have = np.isfinite(pc)
            subject = _of_bright(pc[have], st["flux"][have])
            ln, lf = np.log(pc[have] / subject), np.log(np.maximum(st["flux"], 1e-6))
            # the stars without a distance get one drawn from those like them in brightness
            a, b = np.polyfit(lf[have], ln, 1) if have.sum() >= 30 else (0.0, 0.0)
            a = float(np.clip(a, -0.5, 0.0))
            b = float(np.median(ln - a * lf[have]))
            left = ln - (a * lf[have] + b)
            fill = a * lf + b + rng.choice(left, n)
            rel = np.exp(np.where(have, np.log(np.where(have, pc, 1.0) / subject), fill))
            near, far = np.percentile(pc[have], [2, 98])
            return StarField(x, y, np.clip(rel, 0.005, 500.0).astype(np.float32), "gaia", int(have.sum()),
                             subject * LY_PER_PC, float(near) * LY_PER_PC, float(far) * LY_PER_PC, "", detail)
    else:
        problem, detail = ("no_wcs", "") if use_gaia else ("", "")
    return StarField(x, y, random_distances(st["flux"], rng), "random", problem=problem, detail=detail)


# ---------------------------------------------------------------------------
# The scene
# ---------------------------------------------------------------------------

@njit(nogil=True, cache=True)
def _find_spikes(R, cx, cy, r0, r_cap, floor, lines):
    """A star's diffraction spikes, up to 4 lines through its centre: lines[j] = (cos, sin, length, width).
    A spike is a narrow ridge that leaves the core on BOTH opposite sides without a break and never
    gets much brighter outwards. A neighbour does neither, a glow is not narrow.
    R: what is left of the image once every star's round light is gone."""
    H, W = R.shape
    n = max(120, int(3.1416 * min(r_cap, 3 * r0 + 40)))
    reach = np.zeros(n, np.int64)
    off = max(5, r0 // 4)
    for i in range(n):
        a = 3.14159265 * i / n
        ux, uy = math.cos(a), math.sin(a)
        low, dark, last = 1e9, 0, 0
        for r in range(r0 + 1, r_cap + 1):
            v = 1e9
            for side in (-1, 1):
                fx, fy = cx + side * r * ux, cy + side * r * uy
                x, y = int(fx + 0.5), int(fy + 0.5)
                if not (0 <= x < W and 0 <= y < H):
                    v = -1.0
                    break
                beside = 0.0
                for q in (-off, off):
                    xq, yq = int(fx - q * uy + 0.5), int(fy + q * ux + 0.5)
                    if 0 <= xq < W and 0 <= yq < H:
                        beside += 0.5 * R[yq, xq]
                v = min(v, R[y, x] if R[y, x] > 1.5 * beside else 0.0)
            if v < 0.0:
                break
            if v < floor or v > 2.0 * low + 0.02:
                dark += 1
                if dark > 2:
                    break
                continue
            dark, last = 0, r
            low = min(low, v)
        reach[i] = last
    found = 0
    for j in range(4):
        i = int(np.argmax(reach))
        if reach[i] < r0 + 6 or reach[i] < 0.25 * lines[0, 2]:
            break
        lines[j, 0], lines[j, 1] = math.cos(3.14159265 * i / n), math.sin(3.14159265 * i / n)
        lines[j, 2], lines[j, 3] = reach[i] + 6, off + 1
        found += 1
        for q in range(-(n // 15), n // 15 + 1):    # 12 degrees to either side
            reach[(i + q) % n] = 0
    return found


@njit(nogil=True, cache=True)
def _claim(R, k, xs, ys, rad, prof, prof_n, lines, n_lines, x, y):
    """How much of pixel (x, y) star k claims: its round light, and on its spikes the rest (R) as far
    as it is the same on the opposite side."""
    cx, cy = xs[k], ys[k]
    dx, dy = x - cx, y - cy
    r = math.sqrt(dx * dx + dy * dy)
    if r > rad[k]:
        return 0.0
    v = 0.0
    i = int(r)
    if i < prof_n[k]:
        f = r - i
        v = prof[k, i] * (1.0 - f) + prof[k, i + 1] * f
    near = 0.0
    for j in range(n_lines[k]):
        ux, uy, length = lines[k, j, 0], lines[k, j, 1], lines[k, j, 2]
        near = max(near, min(1.0, 0.1 * (length - abs(dx * ux + dy * uy)), 0.5 * (lines[k, j, 3] - abs(dx * uy - dy * ux))))
    if near > 0.0:
        H, W = R.shape
        x2, y2 = int(2 * cx - x + 0.5), int(2 * cy - y + 0.5)
        if 0 <= x2 < W and 0 <= y2 < H:
            v += near * min(R[y, x], R[y2, x2])
    return v


@njit(nogil=True, cache=True)
def _add_claims(R, xs, ys, rad, prof, prof_n, lines, n_lines, total):
    H, W = R.shape
    for k in range(xs.size):
        cx, cy, r = int(xs[k]), int(ys[k]), rad[k]
        for y in range(max(0, cy - r), min(H, cy + r + 1)):
            for x in range(max(0, cx - r), min(W, cx + r + 1)):
                total[y, x] += _claim(R, k, xs, ys, rad, prof, prof_n, lines, n_lines, x, y)


@njit(nogil=True, cache=True)
def _cut_out(img, R, total, xs, ys, rad, prof, prof_n, lines, n_lines, start, data, rest, floor):
    """Share every pixel's light among the stars that claim it; `rest` keeps what is beyond that.
    Close to its core a star may take far more than it claims (a lopsided star, or a second one it
    blends with, goes with it), further out only half as much again, so its glow fades softly."""
    H, W = R.shape
    for k in range(xs.size):
        cx, cy, r = int(xs[k]), int(ys[k]), rad[k]
        side = 2 * r + 1
        core = 1
        while core < prof_n[k] and prof[k, core] > 0.05 * prof[k, 0]:
            core += 1
        for y in range(max(0, cy - r), min(H, cy + r + 1)):
            for x in range(max(0, cx - r), min(W, cx + r + 1)):
                c = _claim(R, k, xs, ys, rad, prof, prof_n, lines, n_lines, x, y)
                if c <= 0.0:
                    continue
                bright = max(img[y, x, 0], img[y, x, 1], img[y, x, 2])
                far = math.sqrt((x - cx) ** 2 + (y - cy) ** 2) / core
                more = 1.5 + 6.5 * min(1.0, max(0.0, 2.0 - far))
                share = c / max(total[y, x] + floor, bright / more)
                at = start[k] + (y - cy + r) * side + (x - cx + r)
                for ch in range(3):
                    v = img[y, x, ch] * share
                    data[at, ch] = v
                    rest[y, x, ch] -= v


@njit(nogil=True, cache=True)
def _draw_band(out, y0, y1, px, py, sx, sy, gain, which, rad, start, data, least):
    """Add the stars to rows y0..y1 of `out`, each output pixel the mean of sub-samples."""
    out_w = out.shape[1]
    for q in range(px.size):
        k = which[q]
        r = rad[k]
        side = 2 * r + 1
        rx, ry = (r + 1) * sx[q], (r + 1) * sy[q]
        ya, yb = max(y0, int(math.floor(py[q] - ry))), min(y1, int(math.ceil(py[q] + ry)) + 1)
        if ya >= yb:
            continue
        xa, xb = max(0, int(math.floor(px[q] - rx))), min(out_w, int(math.ceil(px[q] + rx)) + 1)
        nx = min(8, max(least, int(math.ceil(1.0 / sx[q]))))
        ny = min(8, max(least, int(math.ceil(1.0 / sy[q]))))
        g = gain[q] / (nx * ny)
        s0 = start[k]
        for y in range(ya, yb):
            for x in range(xa, xb):
                a = b = c = 0.0
                for j in range(ny):
                    v = (y + (j + 0.5) / ny - py[q]) / sy[q] + r
                    if v <= -1.0 or v >= side:
                        continue
                    iv = int(math.floor(v))
                    fv = v - iv
                    for i in range(nx):
                        u = (x + (i + 0.5) / nx - px[q]) / sx[q] + r
                        if u <= -1.0 or u >= side:
                            continue
                        iu = int(math.floor(u))
                        fu = u - iu
                        for dj in range(2):
                            jj = iv + dj
                            if jj < 0 or jj >= side:
                                continue
                            wy = fv if dj else 1.0 - fv
                            for di in range(2):
                                ii = iu + di
                                if ii < 0 or ii >= side:
                                    continue
                                wt = wy * (fu if di else 1.0 - fu)
                                at = s0 + jj * side + ii
                                a += wt * data[at, 0]
                                b += wt * data[at, 1]
                                c += wt * data[at, 2]
                out[y, x, 0] += a * g
                out[y, x, 1] += b * g
                out[y, x, 2] += c * g


class StarScene:
    """A stars-only image (H x W x 3 float32) taken apart into its stars, by a StarField.

    `rest` is what belongs to no star: the caller draws it as the flat layer it always was,
    and draw() adds the stars. With strength 0 the two together are that flat layer."""

    def __init__(self, img: np.ndarray, fld: StarField):
        img = np.ascontiguousarray(img, dtype=np.float32)
        self.h, self.w = h, w = img.shape[:2]
        L = np.array(img.max(axis=2), order="C")      # _measure takes the stars out of it
        xs = np.clip(np.floor(fld.x * w), 0, w - 1).astype(np.float32)
        ys = np.clip(np.floor(fld.y * h), 0, h - 1).astype(np.float32)
        cap = _reach(h, w)
        n = xs.size
        prof, used, spread = np.zeros((n, cap + 2), np.float32), np.zeros(n, np.int64), np.zeros(n, np.float32)
        _measure(L, xs, ys, cap, _FLOOR, np.full(n, _FLOOR), prof, used, spread)
        rad = np.maximum(2, used).astype(np.int64)
        lines, n_lines = np.zeros((n, 4, 4), np.float32), np.zeros(n, np.int64)
        far = int(min(700, max(24, 0.15 * max(h, w))))
        for k in np.nonzero((prof[:, 0] > 0.6) & (used >= 5))[0]:
            half = int((prof[k] > 0.2 * prof[k, 0]).sum())      # spikes start inside the halo
            n_lines[k] = _find_spikes(L, xs[k], ys[k], half, far, 4 * _FLOOR, lines[k])
            rad[k] = max(rad[k], int(lines[k, :, 2].max()))
        total = np.zeros((h, w), np.float32)
        _add_claims(L, xs, ys, rad, prof, used, lines, n_lines, total)
        size = (2 * rad + 1) ** 2
        start = np.concatenate([[0], np.cumsum(size)]).astype(np.int64)
        data, rest = np.zeros((int(start[-1]), 3), np.float32), img.copy()
        _cut_out(img, L, total, xs, ys, rad, prof, used, lines, n_lines, start, data, rest, np.float32(_FLOOR))
        self.x, self.y, self.rad, self.start, self.data, self.spikes = xs, ys, rad, start, data, n_lines
        self.rel = np.asarray(fld.rel, np.float64)
        self.rest = np.maximum(rest, 0.0, out=rest)

    def place(self, zoom, zoom_wide, cx, cy, out_h, out_w, strength, subject=1.0):
        """Where and how large every star in view is now: (px, py, sx, sy, gain, index).

        The camera has flown from the photo (zoom_wide, the widest view of the move) to `zoom`, that
        is a share f = 1 - zoom_wide / zoom of the way to the subject. A star `rel` times as far
        is then magnified by zoom_wide / (1 - f / rel): near ones rush outward and are passed, far
        ones hardly move. strength raises rel to a power: 0 is flat, 1 the distances as they are.
        subject: the subject's distance, if not the field's own guess (1)."""
        f = 1.0 - zoom_wide / max(zoom, 1e-6)
        g = 1.0 - f / np.power(self.rel / subject, strength)
        ahead = g > 0.03
        m = zoom_wide / np.maximum(g, 0.03)
        size = np.where(m <= zoom, m, zoom * np.minimum(np.sqrt(m / zoom), 2.5))
        gain = np.clip((g - 0.03) / 0.09, 0.0, 1.0)     # fades out as the camera passes it
        kx, ky = out_w / self.w, out_h / self.h
        got = []
        for ox in (-self.w, 0, self.w):                 # the layers wrap around at their edges
            for oy in (-self.h, 0, self.h):
                px = ((self.x + ox - cx * self.w) * m / self.w + 0.5) * out_w
                py = ((self.y + oy - cy * self.h) * m / self.h + 0.5) * out_h
                rx, ry = (self.rad + 1) * size * kx, (self.rad + 1) * size * ky
                see = np.nonzero(ahead & (gain > 0) & (px + rx > 0) & (px - rx < out_w) & (py + ry > 0) & (py - ry < out_h))[0]
                if see.size:
                    got.append((px[see], py[see], size[see] * kx, size[see] * ky, gain[see], see))
        if not got:
            z = np.zeros(0)
            return z, z, z, z, z, np.zeros(0, np.int64)
        return tuple(np.concatenate(c) for c in zip(*got))

    def draw(self, out: np.ndarray, zoom, zoom_wide, cx, cy, strength, subject=1.0,
             supersample=2) -> np.ndarray:
        """Add the stars to `out` (float32 H x W x 3) in place."""
        out_h, out_w = out.shape[:2]
        args = self.place(float(zoom), float(zoom_wide), cx, cy, out_h, out_w, float(strength),
                          float(subject))
        if args[0].size:
            workers = max(1, min(16, (os.cpu_count() or 4) - 2))
            edges = np.linspace(0, out_h, 2 * workers + 1).astype(int)
            with ThreadPoolExecutor(workers) as pool:
                list(pool.map(lambda b: _draw_band(out, b[0], b[1], *args, self.rad, self.start, self.data,
                                                   int(supersample)), zip(edges[:-1], edges[1:])))
        return np.clip(out, 0.0, 1.0, out=out)
