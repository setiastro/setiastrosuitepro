# ============================================================================
#  SetiAstro Suite Pro
#  Copyright (c) 2026 Franklin Marek
#  Licensed under the GNU General Public License v3.0
#  galaxy_protect.py: catalogued galaxies are kept out of star removal
# ============================================================================
"""Dark Star's "Protect catalogued galaxies".

A small galaxy looks like a star to a star remover. For a plate-solved image HyperLEDA says which of them are galaxies.
Shield.take() measures each one's light in the image (cosmicclarity_engines.galaxy_light) and hands out the image without
it; the star remover runs on that; Shield.put_back() adds the light to the starless image. It needs no second pass and
works with any star remover.

The galaxies come from the list beside the AI models (galaxy_catalogue). Gaia's stars come from the installed Gaia library,
else from VizieR, once per field: they tell a star that sits on a galaxy from the galaxy's core, and show whether the
plate solution fits the image.

Nothing here can stop a star removal: without a plate solution, the list or a match, take() says why in one line and
hands back the image it was given. Everything after Shield() runs in the tool's worker thread."""
from __future__ import annotations

import math
import os
import re
import tempfile
import threading
import time

import numpy as np

DEFAULT_SIZE = 14.0         # arcsec: the diameter of a galaxy that HyperLEDA lists without one
LARGEST = 180.0             # arcsec: a larger galaxy is no star to anyone
SMALLEST_PX = 4.0           # a galaxy smaller than this on the image cannot be told from a star
WIDEST = 10.0               # deg: the largest field radius that is asked for
MAX_STARS = 40000
FAINTEST = 18.5             # Gaia G
CLIPPED = 0.98              # a star this bright counts as saturated
DENSEST = 0.8               # galaxy light above this does not enlarge the rest (and its noise) any further
STARS_WAIT = 20.0           # s, for Gaia's stars from VizieR
KEEP_FILES = 300


class Unusable(RuntimeError):
    """Why the galaxies of an image cannot be protected."""


# ---------------------------------------------------------------------------------------------------------------------
# The saved fields
# ---------------------------------------------------------------------------------------------------------------------
def cache_dir() -> str:
    from PyQt6.QtCore import QStandardPaths
    base = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.AppDataLocation)
    d = os.path.join(base or os.path.join(os.path.expanduser("~"), ".saspro"), "galaxy_fields")
    os.makedirs(d, exist_ok=True)
    return d


def _separation(ra1, dec1, ra2, dec2):
    a, b, c, d = (np.radians(np.asarray(v, float)) for v in (ra1, dec1, ra2, dec2))
    h = np.sin((d - b) / 2) ** 2 + np.cos(b) * np.cos(d) * np.sin((c - a) / 2) ** 2
    return np.degrees(2 * np.arcsin(np.sqrt(np.clip(h, 0, 1))))


_NAME = re.compile(r"^gaia_(\d+\.\d+)_([+-]\d+\.\d+)_(\d+\.\d+)_(\d+\.\d+)\.npz$")


def _saved(ra, dec, radius, faintest):
    """The stars of a saved field that covers this one, or None."""
    d, best = cache_dir(), None
    for n in os.listdir(d):
        m = _NAME.match(n)
        if not m:
            continue
        r, dd, rad, mag = (float(v) for v in m.groups())
        if mag >= faintest - 0.01 and _separation(ra, dec, r, dd) + radius <= rad + 1e-3 and (best is None or rad < best[0]):
            best = (rad, n)
    if best is None:
        return None
    p = os.path.join(d, best[1])
    try:
        with np.load(p, allow_pickle=False) as z:
            rows = z["rows"]
        os.utime(p)                                     # the ones used last are kept
        return rows if rows.ndim == 2 else None
    except Exception:
        try:
            os.remove(p)                                # a damaged file: fetch the field again
        except OSError:
            pass
        return None


def _save(ra, dec, radius, faintest, rows):
    try:
        d = cache_dir()
        fd, tmp = tempfile.mkstemp(dir=d, suffix=".part")
        with os.fdopen(fd, "wb") as f:
            np.savez_compressed(f, rows=rows)
        os.replace(tmp, os.path.join(d, "gaia_%.3f_%+.3f_%.3f_%.2f.npz" % (ra, dec, radius, faintest)))
        old = sorted((os.path.join(d, n) for n in os.listdir(d) if _NAME.match(n)), key=os.path.getmtime)
        for p in old[:-KEEP_FILES]:
            os.remove(p)
    except Exception as e:
        print(f"[Galaxy protection] this field's stars could not be saved: {e}")


# ---------------------------------------------------------------------------------------------------------------------
# The catalogues
# ---------------------------------------------------------------------------------------------------------------------
def _column(t, name):
    return np.ma.filled(np.ma.asarray(t[name], dtype=np.float64), np.nan)


def _vizier(catalog, columns, ra, dec, radius, rows, filters):
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    from setiastro.saspro import cds_health

    def run(host):
        v = cds_health.vizier_client(host, columns=columns, row_limit=rows, timeout=45, column_filters=filters)
        return v.query_region(SkyCoord(ra, dec, unit="deg"), radius=radius * u.deg, catalog=catalog)
    res, _host = cds_health.query_vizier(run, context=catalog, require_rows=True, timeout=45.0)
    return res[0] if res is not None and len(res) else None


def _library_stars(ra, dec, radius, faintest):
    """The installed Gaia library's stars, and how faint it goes without a gap (0: not installed)."""
    from setiastro.saspro.gaia_database import get_astro_library
    lib = get_astro_library()
    depth = 0.0
    for a, b in sorted((0.0, float(m.group(1))) if m.group(1) else (float(m.group(2)) / 10, float(m.group(3)) / 10)
                       for m in (re.search(r"_(?:lt(\d+)|(\d+)_(\d+))\.sqlite$", n) for n in lib.installed_bands()) if m):
        if a <= depth + 0.01:
            depth = max(depth, b)
    if depth <= 0:
        return None, 0.0
    d = radius / max(math.cos(math.radians(min(abs(dec) + radius, 89.9))), 1e-3)
    ra_box = (0.0, 360.0) if d >= 180 else ((ra - d) % 360, (ra + d) % 360)
    got = lib.find_stars_in_box(*ra_box, max(-90.0, dec - radius), min(90.0, dec + radius), max_mag=faintest)
    nan = float("nan")
    rows = np.array([[nan if v is None else v for v in (s.ra, s.dec, s.gmag, s.parallax, s.parallax_error, s.ruwe)]
                     for s in got], np.float64).reshape(-1, 6)
    return rows[_separation(rows[:, 0], rows[:, 1], ra, dec) <= radius], depth


def _gaia(ra, dec, radius):
    """Gaia's stars -> rows of ra, dec, G, parallax, its error, ruwe. None: no stars to be had."""
    from setiastro.saspro.gaia_database import mag_limit_for_field
    faintest = min(FAINTEST, mag_limit_for_field(math.pi * radius ** 2, target_stars=20000))
    mine, depth = None, 0.0
    try:
        mine, depth = _library_stars(ra, dec, radius, faintest)
    except Exception as e:
        print(f"[Galaxy protection] the Gaia library could not be read: {e}")
    if mine is not None and depth >= min(faintest, 17.0):
        return mine
    got = _saved(ra, dec, radius, faintest)
    if got is not None:
        return got
    try:
        r = radius * 1.05 + 0.02
        names = ["RA_ICRS", "DE_ICRS", "Gmag", "Plx", "e_Plx", "RUWE"]
        t = _vizier("I/355/gaiadr3", names[:2] + ["+Gmag"] + names[3:], ra, dec, r, MAX_STARS, {"Gmag": "<%.2f" % faintest})
        if t is not None:
            rows = np.column_stack([_column(t, n) for n in names])
            _save(ra, dec, r, faintest, rows)
            return rows
    except Exception as e:
        print(f"[Galaxy protection] no Gaia stars from VizieR: {type(e).__name__}: {e}")
    return mine if mine is not None and len(mine) else None


def _stars(ra, dec, radius, cancelled=lambda: False, wait=STARS_WAIT):
    """_gaia() in a thread of its own, so that a server that hangs cannot hold the run: the stars only refine the
    galaxies. A late answer is still saved for the next run."""
    out = []

    def get():
        try:
            out.append(_gaia(ra, dec, radius))
        except Exception as e:                          # noqa: BLE001
            print(f"[Galaxy protection] no Gaia stars: {type(e).__name__}: {e}")
            out.append(None)
    threading.Thread(target=get, name="galaxy-gaia", daemon=True).start()
    end = time.monotonic() + wait
    while not out and time.monotonic() < end and not cancelled():
        time.sleep(0.05)
    return out[0] if out else None


# ---------------------------------------------------------------------------------------------------------------------
# From the sky to the image
# ---------------------------------------------------------------------------------------------------------------------
def doc_headers(doc) -> list:
    """Copies of every header a document carries, the ones most likely to hold its plate solution first."""
    try:
        meta = getattr(doc, "metadata", None) or {}
        got = [meta.get(k) for k in ("original_header", "header", "fits_header", "wcs_header")]
    except Exception:
        got = []
    out = []
    for h in got:
        if h:
            try:
                out.append(h.copy() if hasattr(h, "copy") else h)
            except Exception:
                pass
    return out


def _wcs(headers):
    from setiastro.saspro.star_alignment import _wcs_from_header
    for h in headers:
        try:
            w = _wcs_from_header(h)
        except Exception:
            w = None
        if w is not None and w.has_celestial:
            return w.celestial if w.naxis > 2 else w
    return None


def _field(wcs, shape):
    """Centre and radius of the image on the sky (deg), arcsec per px."""
    from astropy.wcs.utils import proj_plane_pixel_scales
    H, W = shape
    y, x = (v.ravel() for v in np.mgrid[0:H - 1:5j, 0:W - 1:5j])
    ra, dec = wcs.all_pix2world(x, y, 0)
    ra0, dec0 = (float(v) for v in wcs.all_pix2world((W - 1) / 2, (H - 1) / 2, 0))
    radius = float(np.max(_separation(ra, dec, ra0, dec0)))
    px = float(np.mean(proj_plane_pixel_scales(wcs))) * 3600
    if not (math.isfinite(radius) and radius > 0 and math.isfinite(px) and px > 0):
        raise Unusable("this image's plate solution cannot be used")
    return ra0 % 360, dec0, radius, px


def _to_px(wcs, ra, dec):
    x, y = wcs.all_world2pix(ra, dec, 0, quiet=True)
    return np.asarray(x, float), np.asarray(y, float)


def galaxies_in_image(wcs, rows, shape, px):
    """HyperLEDA's rows as galaxy_light() wants them: the ones on the image that a star remover may take for stars."""
    H, W = shape
    size = np.where(np.isfinite(rows[:, 2]), rows[:, 2], DEFAULT_SIZE)
    rows, size = (v[(size <= LARGEST) & (size >= SMALLEST_PX * px)] for v in (rows, size))
    if not len(rows):
        return []
    ra, dec = rows[:, 0], np.clip(rows[:, 1], -89.99, 89.99)
    x, y = _to_px(wcs, ra, dec)
    # the position angle (north through east) as an angle in the image: a 5 arcsec step along it, projected
    pa, d = np.radians(np.nan_to_num(rows[:, 4])), 5 / 3600.0
    x2, y2 = _to_px(wcs, ra + d * np.sin(pa) / np.cos(np.radians(dec)), dec + d * np.cos(pa))
    th = np.arctan2(y2 - y, x2 - x)
    q = np.where(np.isfinite(rows[:, 2]) & np.isfinite(rows[:, 3]), rows[:, 3], 1.0)
    ok = (x > 4) & (y > 4) & (x < W - 5) & (y < H - 5) & np.isfinite(th)
    return [dict(name="PGC %d" % rows[i, 5] if np.isfinite(rows[i, 5]) else "", x=float(x[i]), y=float(y[i]),
                 a=size[i] / 2 / px, q=float(np.clip(q[i], 0.2, 1)), th=float(th[i]),
                 snap=max(2.5, min(10.0, 0.13 * size[i])) / px, px=px, D=float(size[i])) for i in np.nonzero(ok)[0]]


def stars_in_image(wcs, rows, shape):
    """Gaia's rows as galaxy_light() wants them: x, y, G, and whether it is certainly a star (a parallax says so)."""
    H, W = shape
    rows = rows[np.isfinite(rows[:, 2])]
    x, y = _to_px(wcs, rows[:, 0], rows[:, 1])
    k = (x > -20) & (y > -20) & (x < W + 20) & (y < H + 20)
    g, plx, err, ruwe = rows[k, 2:6].T
    # (Gaia DR3 libraries hold no parallax error: its usual size for the magnitude)
    err = np.where(np.isfinite(err), err, 0.025 * 10 ** (0.2 * np.maximum(g - 14, 0)))
    return x[k], y[k], g, (np.nan_to_num(plx) > 5 * err) & (np.where(np.isfinite(ruwe), ruwe, 9.0) < 1.4)


def fits_image(img, stars, px) -> bool:
    """Whether the image has stars where the plate solution puts Gaia's: a solution can be left over from before a crop,
    a flip or another image. True as well when there are too few stars to tell."""
    import cv2
    x, y, g, _sure = stars
    L = img if img.ndim == 2 else img.sum(-1, dtype=np.float32)
    H, W = L.shape
    r = max(2, int(math.ceil(3.0 / px)))
    far = 12 * r
    k = np.nonzero((x > far + r) & (y > far + r) & (x < W - far - r - 1) & (y < H - far - r - 1))[0]
    k = k[np.argsort(g[k])][:300]
    if len(k) < 10:
        return True
    s = L[::4, ::4]
    s = s[s != 0]
    med = np.median(s)
    B = cv2.GaussianBlur(L, (0, 0), 1.0)
    top = (B >= cv2.dilate(B, np.ones((3, 3), np.uint8)) - 1e-12) & (B > med + 4 * 1.4826 * np.median(np.abs(s - med)))
    near = cv2.dilate(top.astype(np.uint8), np.ones((2 * r + 1, 2 * r + 1), np.uint8)) > 0
    xi, yi = np.round(x[k]).astype(int), np.round(y[k]).astype(int)
    here = near[yi, xi].mean()
    chance = np.mean([near[yi + j * far, xi + i * far].mean() for j in (-1, 0, 1) for i in (-1, 0, 1) if i or j])
    return bool(here > 0.3 and here > chance + 0.25 * (1 - chance))


# ---------------------------------------------------------------------------------------------------------------------
# One run of a star remover
# ---------------------------------------------------------------------------------------------------------------------
class Shield:
    """The galaxies of one image, for one run. pad: the mirrored border the image will have when take() gets it."""

    def __init__(self, doc=None, *, headers=None, pad=0):
        self.headers = doc_headers(doc) if headers is None else list(headers)
        self.pad = int(pad)
        self.light = None                               # what take() took off, with the border; None: nothing
        self.room = None                                # what the rest was divided by, see _room()
        self.given = None
        self.galaxies = []

    def take(self, x, say=print, cancelled=lambda: False):
        """x (float32, 0..1, H x W or H x W x C) without the galaxies' light; x itself where nothing can be done."""
        try:
            light, room, line = self._light(x, say, cancelled)
        except Unusable as e:
            light, room, line = None, None, f"not used: {e}."
        except Exception as e:
            light, room, line = None, None, f"not used: {type(e).__name__}: {e}"
        if cancelled():
            return x
        say("Galaxy protection: " + line)
        if light is None:
            return x
        self.light, self.given, self.room = light, x, room
        return (x - light) / room

    def _room(self, img, light):
        """1, and 1 - light on a galaxy with a clipped star: there the light is unscreened, not subtracted, and the star
        stays at 1. As a flat top at 0.7 the star removers did not know it for a star. The other galaxies keep the plain
        difference: unscreening enlarges what is left of their cores, and that then looks like a star."""
        a, b = (v.reshape(v.shape[:2] + (-1,)) for v in (img, light))
        top = ((a >= CLIPPED) & (a - b > 0.1)).any(-1)
        own = np.zeros_like(b)
        for g in self.galaxies:
            y0, y1, x0, x1 = g["box"]
            part = g.pop("light")
            if (top[y0:y1, x0:x1] & (part.max(-1) > 0.02)).sum() >= 4:
                own[y0:y1, x0:x1] += part
        return (1.0 - np.minimum(np.minimum(own, b), DENSEST)).reshape(light.shape)

    def _light(self, x, say, cancelled):
        p = self.pad
        img = np.asarray(x[p:x.shape[0] - p, p:x.shape[1] - p] if p else x, np.float32)
        wcs = _wcs(self.headers)
        if wcs is None:
            raise Unusable("this image has no plate solution")
        ra, dec, radius, px = _field(wcs, img.shape[:2])
        if radius > WIDEST:
            raise Unusable("the field is too wide")
        from setiastro.saspro import galaxy_catalogue
        rows = galaxy_catalogue.cone(ra, dec, radius) if galaxy_catalogue.ensure(say, cancelled) else None
        if cancelled():
            return None, None, ""
        if rows is None:
            raise Unusable("the galaxy list is not on this computer and could not be downloaded")
        t = time.monotonic()
        gal = galaxies_in_image(wcs, rows, img.shape[:2], px) if len(rows) else []
        if not gal:
            return None, None, "HyperLEDA lists no small galaxies in this image."
        sky = _stars(ra, dec, radius, cancelled)
        if cancelled():
            return None, None, ""
        stars = stars_in_image(wcs, sky, img.shape[:2]) if sky is not None and len(sky) else None
        if stars is not None and not fits_image(img, stars, px):
            raise Unusable("the plate solution does not match the stars in this image. Plate solve it again")
        from setiastro.saspro.cosmicclarity_engines.galaxy_light import galaxy_light
        light, used, _facts = galaxy_light(img, gal, stars, stop=cancelled)
        self.galaxies = [g for g in used if "fit" in g]
        n = len(self.galaxies)
        if not n:
            return None, None, f"none of HyperLEDA's {len(gal)} galaxies in this image stands out from the sky."
        # Never below the image's own darkest value (0 = no data stays 0): a star remover may measure that one.
        light = np.minimum(light, np.maximum(img - img.min(axis=(0, 1)), 0))
        room = self._room(img, light)
        if p:
            light, room = (np.pad(v, ((p, p), (p, p)) + ((0, 0),) * (v.ndim - 2), mode="reflect") for v in (light, room))
        return light, room, (f"{n} of HyperLEDA's {len(gal)} small galaxies in this image kept out of star "
                             f"removal ({time.monotonic() - t:.1f} s).")

    def put_back(self, starless):
        """The galaxies' light added to the starless version of what take() returned; never above the image."""
        if self.light is None:
            return starless
        s = np.asarray(starless, np.float32)
        v = (self.light, self.given, self.room)
        if v[0].size == s.size:
            light, given, room = (a.reshape(s.shape) for a in v)
        else:                                           # a mono image that came back with three equal channels
            light, given, room = (a.reshape(a.shape[:2] + (1,)) for a in v)
        rest = s * room
        return np.where(light > 0, np.minimum(rest + light, np.maximum(given, rest)), s).astype(np.float32, copy=False)
