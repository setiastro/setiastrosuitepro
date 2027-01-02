# src/setiastro/saspro/planet_moons.py
# Copyright (c) Franklin Marek / SetiAstro (www.setiastro.com). GPLv3.
"""The four large moons of Jupiter and five of Saturn: where they stand beside
the planet, where their shadows fall, and when they cross it, hide behind it or
are eclipsed.

Positions are short sums of periodic terms fitted to JPL's satellite orbits over
2000 to 2046 (data/planets/moons.json): within about 1,000 km, or a minute of
time. Mimas and Iapetus are left out: their orbits swing over longer times than
that fit covers. No Qt here.
"""
from __future__ import annotations

import datetime as _dt
import json
import math
import os
from dataclasses import dataclass
from typing import Optional

import numpy as np

from setiastro.saspro import planet_geometry as G

# key: (English name, radius in km)
MOONS = {
    "jupiter": (("io", "Io", 1821.6), ("europa", "Europa", 1560.8), ("ganymede", "Ganymede", 2631.2),
                ("callisto", "Callisto", 2410.3)),
    "saturn": (("enceladus", "Enceladus", 252.1), ("tethys", "Tethys", 531.1), ("dione", "Dione", 561.4),
               ("rhea", "Rhea", 763.8), ("titan", "Titan", 2574.7)),
}
_DATA = None


def _data() -> dict:
    global _DATA
    if _DATA is None:
        from setiastro.saspro.resources import get_data_path
        with open(get_data_path(os.path.join("data", "planets", "moons.json")), encoding="utf-8") as f:
            _DATA = json.load(f)
    return _DATA


def valid(when: _dt.datetime) -> bool:
    a, b = _data()["years"]
    return a <= when.year < b


def offsets_km(moon: str, d) -> np.ndarray:
    """(N, 3) positions in the planet's node frame for TDB days since J2000."""
    m = _data()[moon]
    d = np.atleast_1d(np.asarray(d, np.float64))
    w = 2.0 * np.pi
    ph = w * np.outer(d, m["f"]) + np.asarray(m["p"])
    a = np.asarray(m["a"])
    z = (np.cos(w * np.outer(d, m["fz"]) + np.asarray(m["pz"])) * np.asarray(m["az"])).sum(1)
    return np.stack([(np.cos(ph) * a).sum(1), (np.sin(ph) * a).sum(1), z], -1)


@dataclass
class MoonTrack:
    """One satellite over the times of a ViewSeries."""
    key: str
    name: str
    radius: float                 # planet equatorial radii
    pos: np.ndarray               # (N, 3) node frame, equatorial radii
    sky: np.ndarray               # (N, 2) right (planetary east) and up (north) on the sky, equatorial radii
    depth: np.ndarray             # + nearer than the planet
    rho: np.ndarray               # distance from the disk centre, 1 = on the limb
    rho_sun: np.ndarray           # the same seen from the Sun
    depth_sun: np.ndarray
    shadow: np.ndarray            # (N, 3) where its shadow falls on the globe, nan if it misses


def _flat_rho(pos, direction, q):
    """How far a line through pos along `direction` passes from the globe's
    centre, 1 when it grazes the limb, and how far pos lies along direction."""
    iz = np.array([1.0, 1.0, 1.0 / q])
    p, u = pos * iz, direction * iz
    n = np.linalg.norm(u, axis=-1, keepdims=True)
    u = u / n
    along = np.sum(p * u, -1)
    return np.sqrt(np.maximum(0.0, np.sum(p * p, -1) - along ** 2)), along


def tracks(series: G.ViewSeries) -> list:
    """Every satellite of the planet over a ViewSeries."""
    body = series.body
    out = []
    O = series.O
    D = np.linalg.norm(O, axis=1, keepdims=True)
    d = -O / D
    up = np.array([0.0, 0.0, 1.0]) - d[:, 2:3] * d
    up = up / np.linalg.norm(up, axis=1, keepdims=True)
    right = np.cross(d, up)
    S = series.S
    for key, name, rad in MOONS.get(series.key, ()):
        p = offsets_km(key, series.d_emit)
        # its own light time: nearer than the planet means seen later in its orbit
        lag = np.sum(p * -d, 1) / G.C_KM_S / 86400.0
        p = offsets_km(key, series.d_emit + lag) / body.re
        v = p - O
        z = np.sum(v * d, 1)
        sc = D[:, 0] / z
        sky = np.stack([np.sum(v * right, 1) * sc, np.sum(v * up, 1) * sc], -1)
        to_obs = O - p
        rho, along = _flat_rho(p, to_obs / np.linalg.norm(to_obs, axis=1, keepdims=True), body.q)
        rs, als = _flat_rho(p, S, body.q)
        # the shadow: from the moon away from the Sun onto the spheroid
        iz = np.array([1.0, 1.0, 1.0 / body.q])
        o, u = p * iz, -S * iz
        A, B, C = np.sum(u * u, 1), np.sum(o * u, 1), np.sum(o * o, 1) - 1.0
        disc = B * B - A * C
        with np.errstate(invalid="ignore"):
            t = (-B - np.sqrt(disc)) / A
        hit = np.isfinite(t) & (t > 0)
        sh = np.where(hit[:, None], p - S * np.where(hit, t, 0.0)[:, None], np.nan)
        out.append(MoonTrack(key, name, rad / body.re, p, sky, np.sum(p * -d, 1), rho, rs, als, sh))
    return out


@dataclass
class Event:
    utc: _dt.datetime
    moon: str                     # English name
    kind: str                     # transit, shadow, occultation, eclipse
    begins: bool
    altitude: Optional[float] = None
    sun_altitude: Optional[float] = None


def _states(series, m: MoonTrack) -> dict:
    """What each satellite is doing at every instant, as seen from the observer."""
    P = m.shadow
    nrm = P * np.array([1.0, 1.0, 1.0 / series.body.q ** 2])
    with np.errstate(invalid="ignore"):
        shadow = np.nan_to_num(np.sum(nrm * (series.O - P), -1), nan=-1.0) > 0
    return {"transit": (m.rho < 1.0) & (m.depth > 0), "occultation": (m.rho < 1.0) & (m.depth < 0),
            "shadow": shadow, "eclipse": (m.rho_sun < 1.0) & (m.depth_sun < 0)}


def events(key: str, start, hours: float, site=None, step_min: float = 4.0) -> list:
    """Satellite events in a span, each timed when the satellite's (or its
    shadow's) centre crosses the limb or the shadow's edge. An end hidden by the
    planet, like an eclipse that ends while the moon is behind it, is left out."""
    if key not in MOONS:
        return []
    start = G._naive_utc(start)
    n = int(math.ceil(hours * 60.0 / step_min)) + 1
    coarse = [step_min * i for i in range(n)]
    ut = lambda m: start + _dt.timedelta(minutes=m)
    s = G.ViewSeries(key, [ut(m) for m in coarse])
    found = []                                                # (moon index, kind, coarse index)
    for i, m in enumerate(tracks(s)):
        for kind, st in _states(s, m).items():
            found += [(i, kind, int(j)) for j in np.nonzero(st[:-1] != st[1:])[0]]
    if not found:
        return []
    # once more between the two samples of every change, all in one go
    sub = 9
    t2 = [coarse[j] + step_min * k / (sub - 1) for _i, _k, j in found for k in range(sub)]
    s2 = G.ViewSeries(key, [ut(m) for m in t2])
    st2 = [_states(s2, m) for m in tracks(s2)]
    names = [m[1] for m in MOONS[key]]
    out = []
    for e, (i, kind, _j) in enumerate(found):
        w = slice(e * sub, (e + 1) * sub)
        st = st2[i][kind][w]
        c = np.nonzero(st[:-1] != st[1:])[0]
        if len(c) == 0:
            continue
        other = {"occultation": "eclipse", "eclipse": "occultation"}.get(kind)
        c = int(c[0])
        if other is not None and st2[i][other][w][c] and st2[i][other][w][c + 1]:
            continue                                          # already out of sight for the other reason
        out.append(Event(ut(t2[e * sub + c] + 0.5 * step_min / (sub - 1)), names[i], kind, bool(st[c + 1])))
    out.sort(key=lambda e: e.utc)
    if site is not None and out:
        v = G.ViewSeries(key, [e.utc for e in out], site)
        for e, a, b in zip(out, v.altitude(), v.altitude("sun")):
            e.altitude, e.sun_altitude = float(a), float(b)
    return out
