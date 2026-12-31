# src/setiastro/saspro/gaia_dust.py
# SetiAstro Suite Pro  ·  Franklin Marek  ·  www.setiastro.com
"""
Gaia's own dust estimate for single stars: A_G (how much the dust dims the star
in G) and E(BP-RP) (how much it reddens it), from the ESA Gaia archive. Used by
the H-R diagram's "Correct for dust". No Qt here.

The numbers are GSP-Phot's (Andrae et al. 2023, A&A 674, A27, for DR3): each
star's BP/RP spectrum, G and parallax fitted with models of normal stars. About
a quarter of DR3 and half of DR4 have one. The local libraries don't carry it,
so it is asked for online.

The archive is asked for exactly the stars given, not for the whole field: the
top bits of a Gaia source_id are the star's HEALPix level-12 pixel (0.86' wide),
so "source_id BETWEEN" the ends of those pixels reads the table's primary key.
What is sent is those pixel numbers and a faint limit, nothing else.
"""
from __future__ import annotations

import csv
import io
import math
import time
import urllib.error

import numpy as np

TAP_URL = "https://gea.esac.esa.int/tap-server/tap/sync"
CHUNK = 250                      # stars per query
MAXREC = 20000                   # rows per answer; a fuller one is asked again in halves
_WAITS = (0.0, 2.0, 5.0, 10.0)   # the archive answers 429 / 503 to bursts

# release -> table, A_G column, E(BP-RP) column
_RELEASES = (("DR4", "gaiadr4.gaia_source", "ag", "ebpminrp"),
             ("DR3", "gaiadr3.gaia_source", "ag_gspphot", "ebpminrp_gspphot"))

_cache: dict = {}                # (ra, dec to 0.1") -> fetch()'s answer, this session


class DustUnavailable(RuntimeError):
    """The archive could not be reached or would not answer."""


def _key(ra, dec):
    return round(float(ra) * 36000.0), round(float(dec) * 36000.0)


def _pixels(ra, dec, radius_arcsec=3.0) -> set:
    """Level-12 pixels within radius of each position (its own, and a
    neighbour's when it lies by an edge)."""
    from setiastro.saspro.skychart_engine import healpix_nest
    ra, dec = np.radians(np.asarray(ra, float)), np.radians(np.asarray(dec, float))
    r = math.radians(radius_arcsec / 3600.0)
    out = set()
    for a in (None, *np.arange(8) * math.pi / 4.0):
        dx, dy = (0.0, 0.0) if a is None else (r * math.cos(a), r * math.sin(a))
        d = np.clip(dec + dy, -math.pi / 2, math.pi / 2)
        lon = (ra + dx / np.maximum(np.cos(d), 1e-9)) % (2.0 * math.pi)
        out.update(int(p) for p in np.atleast_1d(healpix_nest(4096, lon, d)))
    return out


def _where(pixels) -> str:
    """The pixels as source_id ranges, neighbours joined."""
    runs = []
    for p in sorted(pixels):
        if runs and p == runs[-1][1] + 1:
            runs[-1][1] = p
        else:
            runs.append([p, p])
    return " OR ".join(f"source_id BETWEEN {a << 35} AND {((b + 1) << 35) - 1}" for a, b in runs)


def _ask(rel, pixels, g_max, timeout, cancelled):
    """Rows (ra, dec, G, A_G, E, BP-RP) for the pixels, brighter than g_max."""
    from setiastro.saspro.wimi_sources import _http
    _name, table, ag, e = rel
    adql = (f"SELECT ra, dec, phot_g_mean_mag, {ag}, {e}, bp_rp FROM {table} "
            f"WHERE ({_where(pixels)}) AND phot_g_mean_mag < {g_max:.2f} "
            f"AND {ag} IS NOT NULL AND {e} IS NOT NULL AND bp_rp IS NOT NULL")
    last = None
    for wait in _WAITS:
        t_end = time.monotonic() + wait
        while time.monotonic() < t_end:
            if cancelled():
                return []
            time.sleep(0.1)
        if cancelled():
            return []
        try:
            body = _http(TAP_URL, {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv",
                                   "MAXREC": str(MAXREC), "QUERY": adql}, timeout=timeout)
        except urllib.error.HTTPError as err:
            last = err
            if err.code in (429, 500, 502, 503, 504):
                continue
            raise
        except OSError as err:                   # no network, a time-out
            last = err
            continue
        rows = [r for r in csv.reader(io.StringIO(body.decode("utf-8", "replace"))) if r]
        if not rows or rows[0][0].strip().lower() != "ra":
            raise RuntimeError("unexpected answer: " + body[:200].decode("utf-8", "replace"))
        if len(rows) - 1 >= MAXREC and len(pixels) > 1:
            px = sorted(pixels)
            half = len(px) // 2
            return (_ask(rel, px[:half], g_max, timeout, cancelled)
                    + _ask(rel, px[half:], g_max, timeout, cancelled))
        return [tuple(float(v) for v in r[:6]) for r in rows[1:] if all(r[:6])]
    raise DustUnavailable(str(last))


def fetch(stars, cancelled=lambda: False, progress=lambda done, total: None, timeout=40.0):
    """[(ra, dec, G or None), ...] -> [(A_G, E(BP-RP), release, G, BP-RP) or None, ...],
    G and BP-RP as Gaia observed them.

    DR4 first; the first query it will not run sends everything to DR3, so one
    diagram never mixes two releases' estimates. A star is matched within 3",
    and its G has to agree within 0.5 mag where it is known. Raises
    DustUnavailable when neither release answers."""
    out = [None] * len(stars)
    todo = []
    for i, (ra, dec, _g) in enumerate(stars):
        k = _key(ra, dec)
        if k in _cache:
            out[i] = _cache[k]
        else:
            todo.append(i)
    # neighbours on the sky go in one query: their pixels join into fewer ranges
    todo.sort(key=lambda i: (round(stars[i][1] * 4), stars[i][0]))
    total = len(todo)
    if not total:
        return out

    last = None
    for rel in _RELEASES:
        got = {}
        try:
            for s in range(0, total, CHUNK):
                if cancelled():
                    return out
                progress(s, total)
                part = todo[s:s + CHUNK]
                ra = np.array([stars[i][0] for i in part], float)
                dec = np.array([stars[i][1] for i in part], float)
                gs = [stars[i][2] for i in part]
                g_max = 21.5 if any(g is None for g in gs) else max(gs) + 0.5
                rows = np.array(_ask(rel, _pixels(ra, dec), g_max, timeout, cancelled),
                                float).reshape(-1, 6)
                for n, i in enumerate(part):
                    got[i] = _match(rows, ra[n], dec[n], gs[n], rel[0])
        except (DustUnavailable, RuntimeError, urllib.error.HTTPError) as err:
            last = err
            print(f"[HR] dust estimates from Gaia {rel[0]}: {err}")
            continue
        if cancelled():
            return out
        progress(total, total)
        for i, v in got.items():
            out[i] = v
            _cache[_key(stars[i][0], stars[i][1])] = v
        return out
    raise DustUnavailable(str(last))


def _match(rows, ra, dec, g, release):
    if not len(rows):
        return None
    dx = (rows[:, 0] - ra + 180.0) % 360.0 - 180.0
    sep = np.hypot(dx * math.cos(math.radians(dec)), rows[:, 1] - dec) * 3600.0
    ok = sep <= 3.0
    if g is not None:
        ok &= np.abs(rows[:, 2] - g) <= 0.5
    if not ok.any():
        return None
    j = int(np.argmin(np.where(ok, sep, np.inf)))
    return float(rows[j, 3]), float(rows[j, 4]), release, float(rows[j, 2]), float(rows[j, 5])
