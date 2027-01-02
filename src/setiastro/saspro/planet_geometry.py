# src/setiastro/saspro/planet_geometry.py
# Copyright (c) Franklin Marek / SetiAstro (www.setiastro.com). GPLv3.
"""Where a planet is and which way it faces: central meridians, tilt, size,
phase, brightness, rise and set, and the camera model that turns an image
pixel into a longitude and latitude.

No Qt here. Everything works offline: positions come from astropy's built-in
ephemeris, rotation from the IAU Working Group on Cartographic Coordinates and
Rotational Elements (Archinal et al. 2018), magnitudes from Mallama & Hilton
(2018). Checked against JPL Horizons, see docs/planet_maps.html.

Frames. The "node frame" of a planet has z along its north pole and x along
the node of its equator on the ICRF equator. It does not turn with the planet,
so a surface point of longitude L sits at the angle W(t) - L (longitudes
counted west) or W(t) + L (counted east), with W from the chosen rotation
system. Lengths are in equatorial radii.
"""
from __future__ import annotations

import contextlib
import datetime as _dt
import math
import threading
import warnings
from dataclasses import dataclass
from typing import Optional

import numpy as np

C_KM_S = 299792.458
AU_KM = 149597870.7
_R = math.pi / 180.0


@dataclass(frozen=True)
class Body:
    key: str
    name: str                     # English; the dialog translates it
    re: float                     # equatorial radius, km
    rp: float                     # polar radius, km
    east_positive: bool           # longitudes increase eastward (else westward)
    systems: tuple                # ids of its rotation systems, the default first
    spins: tuple                  # rotation choices for derotating, the default first
    rings: bool = False

    @property
    def q(self) -> float:
        return self.rp / self.re


BODIES = {b.key: b for b in (
    Body("mercury", "Mercury", 2440.53, 2438.26, False, ("",), ("",)),
    Body("venus", "Venus", 6051.8, 6051.8, True, ("",), ("",)),
    Body("mars", "Mars", 3396.19, 3376.20, False, ("",), ("",)),
    Body("jupiter", "Jupiter", 71492.0, 66854.0, False, ("II", "I", "III"), ("belts", "I", "II", "III")),
    Body("saturn", "Saturn", 60268.0, 54364.0, False, ("III", "I", "II"), ("belts", "I", "II", "III"), True),
    Body("uranus", "Uranus", 25559.0, 24973.0, True, ("",), ("",)),
    Body("neptune", "Neptune", 24764.0, 24341.0, False, ("",), ("",)),
    Body("sun", "Sun", 695700.0, 695700.0, True, ("",), ("belts", "")),
    Body("moon", "Moon", 1737.4, 1737.4, True, ("",), ("",)),
)}
PLANET_KEYS = ("mercury", "venus", "mars", "jupiter", "saturn", "uranus", "neptune")

# W0 (deg) and rate (deg/day) of the rotation systems with a fixed rate
_SPIN = {
    ("jupiter", "I"): (67.10, 877.900),
    ("jupiter", "II"): (43.30, 870.270),
    ("jupiter", "III"): (284.95, 870.5360000),
    ("saturn", "I"): (227.2037, 844.3000000),
    ("saturn", "II"): (104.9054, 812.0000000),
    ("saturn", "III"): (38.90, 810.7939024),
    ("venus", ""): (160.20, -1.4813688),
    ("uranus", ""): (203.81, -501.1600928),
    ("sun", ""): (84.176, 14.1844000),
}
# Rings of Saturn: inner and outer radius in equatorial radii
RINGS = {"C": (74658 / 60268, 92000 / 60268), "B": (92000 / 60268, 117580 / 60268),
         "Cassini": (117580 / 60268, 122170 / 60268), "A": (122170 / 60268, 136775 / 60268)}
RING_IN, RING_OUT = RINGS["C"][0], RINGS["A"][1]


def _sin(x):
    return np.sin(np.radians(x))


def _cos(x):
    return np.cos(np.radians(x))


def _pole_and_w(key: str, d):
    """North pole RA, Dec (deg, ICRF) and {system: W (deg)} for TDB days d
    since J2000 (array)."""
    d = np.asarray(d, np.float64)
    T = d / 36525.0
    one = np.ones_like(d)
    w = {}
    if key == "sun":
        a, e = 286.13 * one, 63.87 * one
    elif key == "mercury":
        a, e = 281.0103 - 0.0328 * T, 61.4155 - 0.0049 * T
        w[""] = (329.5988 + 6.1385108 * d + 0.01067257 * _sin(174.7910857 + 4.092335 * d)
                 - 0.00112309 * _sin(349.5821714 + 8.184670 * d) - 0.00011040 * _sin(164.3732571 + 12.277005 * d)
                 - 0.00002539 * _sin(339.1643429 + 16.369340 * d) - 0.00000571 * _sin(153.9554286 + 20.461675 * d))
    elif key == "venus":
        a, e = 272.76 * one, 67.16 * one
    elif key == "mars":
        a = (317.269202 - 0.10927547 * T + 0.000068 * _sin(198.991226 + 19139.4819985 * T)
             + 0.000238 * _sin(226.292679 + 38280.8511281 * T) + 0.000052 * _sin(249.663391 + 57420.7251593 * T)
             + 0.000009 * _sin(266.183510 + 76560.6367950 * T) + 0.419057 * _sin(79.398797 + 0.5042615 * T))
        e = (54.432516 - 0.05827105 * T + 0.000051 * _cos(122.433576 + 19139.9407476 * T)
             + 0.000141 * _cos(43.058401 + 38280.8753272 * T) + 0.000031 * _cos(57.663379 + 57420.7517205 * T)
             + 0.000005 * _cos(79.476401 + 76560.6495004 * T) + 1.591274 * _cos(166.325722 + 0.5042615 * T))
        w[""] = (176.049863 + 350.891982443297 * d + 0.000145 * _sin(129.071773 + 19140.0328244 * T)
                 + 0.000157 * _sin(36.352167 + 38281.0473591 * T) + 0.000040 * _sin(56.668646 + 57420.9295360 * T)
                 + 0.000001 * _sin(67.364003 + 76560.2552215 * T) + 0.000001 * _sin(104.792680 + 95700.4387578 * T)
                 + 0.584542 * _sin(95.391654 + 0.5042615 * T))
    elif key == "jupiter":
        a, e = 268.056595 - 0.006499 * T, 64.495303 + 0.002413 * T
        for c0, c1, da, de in ((99.360714, 4850.4046, 0.000117, 0.000050),
                               (175.895369, 1191.9605, 0.000938, 0.000404),
                               (300.323162, 262.5475, 0.001432, 0.000617),
                               (114.012305, 6070.2476, 0.000030, -0.000013),
                               (49.511251, 64.3000, 0.002150, 0.000926)):
            a = a + da * _sin(c0 + c1 * T)
            e = e + de * _cos(c0 + c1 * T)
    elif key == "saturn":
        a, e = 40.589 - 0.036 * T, 83.537 - 0.004 * T
    elif key == "uranus":
        a, e = 257.311 * one, -15.175 * one
    elif key == "neptune":
        N = 357.85 + 52.316 * T
        a, e = 299.36 + 0.70 * _sin(N), 43.46 - 0.51 * _cos(N)
        w[""] = 249.978 + 541.1397757 * d - 0.48 * _sin(N)
    else:
        raise KeyError(key)
    for (k, s), (w0, rate) in _SPIN.items():
        if k == key:
            w[s] = w0 + rate * d
    return a, e, w


def spin_rate(key: str, spin: str, lat_graphic_deg):
    """Rotation rate in deg/day (sidereal, positive in the sense W grows) at a
    planetographic latitude. `spin` is one of Body.spins: a system id, or
    "belts" for what the clouds (or the Sun's surface) really do:
    Jupiter and Saturn turn faster in the equatorial zone."""
    lat = np.asarray(lat_graphic_deg, np.float64)
    if spin != "belts":
        if (key, spin) in _SPIN:
            return np.full_like(lat, _SPIN[(key, spin)][1])
        rate = {"mercury": 6.1385108, "mars": 350.891982443297, "neptune": 541.1397757, "moon": 13.17635815}[key]
        return np.full_like(lat, rate)
    if key == "sun":                                    # Snodgrass & Ulrich (1990), sunspots and features
        s2 = np.sin(np.radians(lat)) ** 2
        return 14.713 - 2.396 * s2 - 1.787 * s2 * s2
    edge, fast, slow = {"jupiter": (9.0, 877.900, 870.270), "saturn": (15.0, 844.3, 810.7939024)}[key]
    f = 1.0 / (1.0 + np.exp((np.abs(lat) - edge) / 0.35))   # the jets are about 2 deg wide
    return slow + (fast - slow) * f


def _naive_utc(when) -> _dt.datetime:
    if isinstance(when, str):
        when = _dt.datetime.fromisoformat(when.replace("Z", "+00:00"))
    if when.tzinfo is not None:
        when = when.astimezone(_dt.timezone.utc).replace(tzinfo=None)
    return when


def _unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def _dot(a, b):
    return np.sum(a * b, axis=-1)


_LOCK = threading.Lock()
_offline_state = [0, None]


@contextlib.contextmanager
def _offline():
    """No IERS downloads while inside. The switch is global to astropy and the
    window and its workers come here at the same time: the first one in turns
    it, the last one out turns it back."""
    from setiastro.saspro.lunar_relief import _iers_offline
    st = _offline_state
    with _LOCK:
        if st[0] == 0:
            st[1] = _iers_offline()
            st[1].__enter__()
        st[0] += 1
    try:
        yield
    finally:
        with _LOCK:
            st[0] -= 1
            if st[0] == 0:
                st[1].__exit__(None, None, None)
                st[1] = None


def _spherical(v):
    u = _unit(v)
    return np.degrees(np.arctan2(u[..., 1], u[..., 0])) % 360.0, np.degrees(np.arcsin(np.clip(u[..., 2], -1, 1)))


class ViewSeries:
    """The apparent disk of one body at N instants (arrays over time). Index it
    to get a PlanetView."""

    def __init__(self, key: str, utc: list, site=None):
        import erfa
        from astropy.coordinates import get_body_barycentric
        import astropy.units as u
        from astropy.time import Time, TimeDelta

        b = BODIES[key]
        self.body, self.key = b, key
        self.utc = [_naive_utc(t) for t in utc]
        self.site = None if site is None else (float(site[0]), float(site[1]), float(site[2]) if len(site) > 2 else 0.0)
        with _offline(), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            t = Time(self.utc, scale="utc")

            def bary(n, tt):
                return np.moveaxis(get_body_barycentric(n, tt, ephemeris="builtin").xyz.to_value(u.km), 0, -1)

            earth = bary("earth", t)
            tt1, tt2 = np.asarray(t.tt.jd1), np.asarray(t.tt.jd2)
            ut1, ut2 = np.asarray(t.utc.jd1), np.asarray(t.utc.jd2)     # UT1 = UTC within 1 s: 0.004 deg of turn
            npb = np.asarray(erfa.pnm06a(tt1, tt2)).reshape(-1, 3, 3)   # GCRS -> true equator of date
            self.gast = np.degrees(np.asarray(erfa.gst06a(ut1, ut2, tt1, tt2))).reshape(-1)
            obs = earth
            if self.site is not None:
                obs = earth + self._site_gcrs(npb)
            pos = bary(key, t)
            for _ in range(2):
                te = t - TimeDelta(np.linalg.norm(pos - obs, axis=-1) / C_KM_S, format="sec")
                pos = bary(key, te)
            sun = bary("sun", te) if key != "sun" else pos
            sun_now = bary("sun", t)
            d = (np.asarray(te.tdb.jd1) - 2451545.0) + np.asarray(te.tdb.jd2)
        self.d_emit = d
        self.dist_km = np.linalg.norm(pos - obs, axis=-1)
        self.dist_au = self.dist_km / AU_KM
        self.sun_au = np.linalg.norm(pos - sun, axis=-1) / AU_KM
        self.light_min = self.dist_km / C_KM_S / 60.0
        los = _unit(pos - obs)
        n = len(self.utc)

        # node frame (rows: node, across, pole), and {system: W}
        if key == "moon":
            from setiastro.saspro.lunar_relief import iau_moon_rotation
            M = np.stack([np.asarray(iau_moon_rotation(2451545.0 + float(x))) for x in d])
            self.W = {"": np.zeros(n)}                  # that frame already turns with the Moon
        else:
            a, e, W = _pole_and_w(key, d)
            pole = np.stack([_cos(e) * _cos(a), _cos(e) * _sin(a), _sin(e)], -1)
            node = np.stack([-_sin(a), _cos(a), np.zeros_like(a)], -1)
            M = np.stack([node, np.cross(pole, node), pole], 1)
            self.W = {s: np.broadcast_to(w, (n,)) for s, w in W.items()}
        self.M = M
        pole = M[:, 2]
        self.O = np.einsum("nij,nj->ni", M, obs - pos) / b.re            # observer, equatorial radii
        self.S = (np.einsum("nij,nj->ni", M, _unit(sun - pos + 1e-30)) if key != "sun"
                  else np.zeros((n, 3)))
        self.S_dist = np.linalg.norm(sun - pos, axis=-1) / b.re

        # sky directions of date
        ncp = npb[:, 2]
        east = _unit(np.cross(ncp, los))
        north = np.cross(los, east)
        self.pole_pa = np.degrees(np.arctan2(_dot(pole, east), _dot(pole, north))) % 360.0
        ap = np.einsum("nij,nj->ni", npb, self._aberrated(los, earth, t, key))
        self.ra, self.dec = _spherical(ap)
        los_sun = _unit(sun_now - obs)
        self.sun_ra, self.sun_dec = _spherical(np.einsum("nij,nj->ni", npb, los_sun))
        self.elong = np.degrees(np.arccos(np.clip(_dot(los, los_sun), -1, 1)))
        # + = east of the Sun (evening sky)
        self.elong_east = _dot(np.cross(los_sun, los), ncp) > 0
        if key == "sun":
            self.phase = np.zeros(n)
            self.sun_pa = np.zeros(n)
        else:
            to_sun = _unit(sun - pos)
            self.phase = np.degrees(np.arccos(np.clip(_dot(to_sun, -los), -1, 1)))
            self.sun_pa = np.degrees(np.arctan2(_dot(to_sun, east), _dot(to_sun, north))) % 360.0
        self.illum = 0.5 * (1.0 + _cos(self.phase))
        self.sub_lat_c, self.sub_lat_g, self.cm = self._sub(self.O)
        self.sun_lat_c, self.sun_lat_g, self.sun_lon = (self._sub(self.S) if key != "sun" else
                                                        (np.zeros(n), np.zeros(n), dict(self.cm)))
        self.diam_eq = 2.0 * np.degrees(np.arcsin(b.re / self.dist_km)) * 3600.0
        cb = _cos(self.sub_lat_c)
        self.diam_pol = self.diam_eq * np.sqrt(1.0 - (1.0 - b.q ** 2) * cb ** 2)
        self.mag = self._magnitude()

    def _site_gcrs(self, npb):
        import erfa
        la, lo, h = self.site
        xyz = np.asarray(erfa.gd2gc(1, math.radians(lo), math.radians(la), h)) / 1000.0
        g = np.radians(self.gast)
        x = np.cos(g) * xyz[0] - np.sin(g) * xyz[1]
        y = np.sin(g) * xyz[0] + np.cos(g) * xyz[1]
        tod = np.stack([x, y, np.full_like(x, xyz[2])], -1)
        return np.einsum("nji,nj->ni", npb, tod)

    @staticmethod
    def _aberrated(los, earth, t, key):
        """Apparent direction: the light-time direction plus annual aberration."""
        from astropy.coordinates import get_body_barycentric_posvel
        import astropy.units as u
        try:
            with _offline(), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                _p, v = get_body_barycentric_posvel("earth", t, ephemeris="builtin")
                vel = np.moveaxis(v.xyz.to_value(u.km / u.s), 0, -1)
            return _unit(los + vel / C_KM_S)
        except Exception:
            return los

    def _sub(self, v):
        """Planetocentric and planetographic latitude and {system: longitude}
        of the point below a direction given in the node frame."""
        u = _unit(v)
        lat = np.arcsin(np.clip(u[:, 2], -1, 1))
        # the point whose vertical passes near the observer: for a distant observer
        # the sub-observer planetographic latitude is atan(tan(lat)/q^2)
        g = np.arctan2(np.sin(lat), np.cos(lat) * self.body.q ** 2)
        ang = np.degrees(np.arctan2(u[:, 1], u[:, 0]))
        return np.degrees(lat), np.degrees(g), {s: self.lon_from_angle(ang, w) for s, w in self.W.items()}

    def lon_from_angle(self, ang_deg, w):
        return ((ang_deg - w) if self.body.east_positive else (w - ang_deg)) % 360.0

    def _magnitude(self):
        """Apparent V magnitude (Mallama & Hilton 2018); nan where undefined."""
        a = self.phase
        with np.errstate(divide="ignore", invalid="ignore"):
            d5 = 5.0 * np.log10(np.maximum(self.sun_au, 1e-12) * self.dist_au)
        k = self.key
        if k == "mercury":
            v = np.polyval([-3.0334e-12, 1.6893e-9, -3.4265e-7, 3.3644e-5, -1.6336e-3, 6.3280e-2, -0.613], a)
        elif k == "venus":
            v = np.where(a < 163.7, np.polyval([8.938e-9, -2.814e-6, 3.687e-4, -1.044e-3, -4.384], a),
                         236.05828 - 2.81914 * a + 8.39034e-3 * a * a)
        elif k == "mars":
            v = np.where(a <= 50.0, -1.601 + 0.02267 * a - 0.0001302 * a * a,
                         -0.367 - 0.02573 * a + 0.0003445 * a * a)
        elif k == "jupiter":
            v = -9.395 - 3.7e-4 * a + 6.16e-4 * a * a
        elif k == "saturn":
            b1, b2 = self.sub_lat_c, self.sun_lat_c
            beta = np.sqrt(np.maximum(0.0, _sin(b1) * _sin(b2)))      # rings seen on the lit side only
            v = -8.914 - 1.825 * beta + 0.026 * a - 0.378 * beta * np.exp(-2.25 * a)
        elif k == "uranus":
            v = (-7.110 - 8.4e-4 * 0.5 * (np.abs(self.sub_lat_g) + np.abs(self.sun_lat_g))
                 + 6.587e-3 * a + 1.045e-4 * a * a)
        elif k == "neptune":
            v = -7.00 + 7.944e-3 * a + 9.617e-5 * a * a
        elif k == "sun":
            return -26.76 + 5.0 * np.log10(self.dist_au)
        else:                                                         # Moon: Allen's phase curve
            v = 0.21 + 0.026 * a + 4.0e-9 * a ** 4
        return v + d5

    def altitude(self, which="body"):
        """Altitude above the site's horizon in degrees, without refraction;
        None without a site. which: "body" or "sun"."""
        if self.site is None:
            return None
        ra, dec = (self.ra, self.dec) if which == "body" else (self.sun_ra, self.sun_dec)
        la, lo, _h = self.site
        ha = self.gast + lo - ra
        return np.degrees(np.arcsin(np.clip(_sin(la) * _sin(dec) + _cos(la) * _cos(dec) * _cos(ha), -1, 1)))

    def azimuth(self):
        if self.site is None:
            return None
        la, lo, _h = self.site
        ha = self.gast + lo - self.ra
        return np.degrees(np.arctan2(-_cos(self.dec) * _sin(ha),
                                     _sin(self.dec) * _cos(la) - _cos(self.dec) * _cos(ha) * _sin(la))) % 360.0

    def parallactic_angle(self):
        """Position angle of the zenith at the body (deg): how an alt-azimuth
        camera is turned against the sky."""
        if self.site is None:
            return None
        la, lo, _h = self.site
        ha = self.gast + lo - self.ra
        return np.degrees(np.arctan2(_sin(ha), np.tan(np.radians(la)) * _cos(self.dec) - _sin(self.dec) * _cos(ha)))

    def __len__(self):
        return len(self.utc)

    def __getitem__(self, i) -> "PlanetView":
        return PlanetView(self, int(i) % len(self.utc))


class PlanetView:
    """One instant of a ViewSeries, with scalar attributes of the same names."""
    _DICTS = ("cm", "sun_lon", "W")

    def __init__(self, series: ViewSeries, i: int):
        self._s, self._i = series, i

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        v = getattr(self._s, name)
        if name in self._DICTS:
            return {k: float(a[self._i]) for k, a in v.items()}
        if isinstance(v, np.ndarray) and len(v) == len(self._s.utc):
            x = v[self._i]
            return x if np.ndim(x) else (bool(x) if v.dtype == bool else float(x))
        if name == "utc":
            return v[self._i]
        return v

    def altitude(self, which="body"):
        a = self._s.altitude(which)
        return None if a is None else float(a[self._i])

    def azimuth(self):
        a = self._s.azimuth()
        return None if a is None else float(a[self._i])

    def parallactic_angle(self):
        a = self._s.parallactic_angle()
        return None if a is None else float(a[self._i])


def planet_view(key: str, when, site=None) -> PlanetView:
    return ViewSeries(key, [when], site)[0]


# ---------------------------------------------------------------------------
# camera
# ---------------------------------------------------------------------------

@dataclass
class DiskFrame:
    """Where the planet sits in an image: centre and equatorial radius in
    pixels, the direction of planetary north (degrees clockwise from up on the
    screen), and whether the image is a mirror image of the sky."""
    cx: float
    cy: float
    r: float
    north: float = 0.0
    mirror: bool = False

    def copy(self, **kw) -> "DiskFrame":
        d = dict(cx=self.cx, cy=self.cy, r=self.r, north=self.north, mirror=self.mirror)
        d.update(kw)
        return DiskFrame(**d)

    def to_dict(self) -> dict:
        return dict(cx=float(self.cx), cy=float(self.cy), r=float(self.r), north=float(self.north),
                    mirror=bool(self.mirror))


class DiskCamera:
    """Pixels <-> the surface of the planet, for one view and one DiskFrame.
    Perspective is exact; the globe is a spheroid."""

    def __init__(self, view: PlanetView, frame: DiskFrame):
        self.view, self.frame = view, frame
        self.body = view.body
        O = np.asarray(view.O, np.float64)
        self.O = O
        self.D = float(np.linalg.norm(O))
        self.d = -O / self.D
        z = np.array([0.0, 0.0, 1.0])
        up = z - (z @ self.d) * self.d
        nrm = float(np.linalg.norm(up))
        self.up = up / nrm if nrm > 1e-9 else np.array([1.0, 0.0, 0.0])
        self.right = np.cross(self.d, self.up)
        self.k = float(frame.r) / math.tan(math.asin(min(1.0, 1.0 / self.D)))
        self.m = -1.0 if frame.mirror else 1.0
        th = math.radians(frame.north)
        self._R = (math.cos(th), math.sin(th))
        self._N = (math.sin(th), -math.cos(th))
        S = np.asarray(view.S, np.float64)
        self.S = S if np.any(S) else O / self.D

    # body (node frame) -> pixel
    def project(self, X):
        """Points (..., 3) in equatorial radii -> x, y (px), depth toward the
        observer (equatorial radii, positive in front of the centre)."""
        v = np.asarray(X, np.float64) - self.O
        z = v @ self.d
        a = self.m * self.k * (v @ self.right) / z
        b = self.k * (v @ self.up) / z
        f = self.frame
        return f.cx + a * self._R[0] + b * self._N[0], f.cy + a * self._R[1] + b * self._N[1], self.D - z

    def _plane(self, x, y):
        f = self.frame
        dx, dy = np.asarray(x, np.float64) - f.cx, np.asarray(y, np.float64) - f.cy
        a = (dx * self._R[0] + dy * self._R[1]) * self.m / self.k
        b = (dx * self._N[0] + dy * self._N[1]) / self.k
        return a, b

    def surface(self, x, y):
        """Pixels -> surface points (..., 3) in the node frame (nan off the disk)."""
        a, b = self._plane(x, y)
        q = self.body.q
        iz = np.array([1.0, 1.0, 1.0 / q])
        o = self.O * iz
        dr = (self.d + a[..., None] * self.right + b[..., None] * self.up) * iz
        A = _dot(dr, dr)
        B = dr @ o
        disc = B * B - A * (o @ o - 1.0)
        with np.errstate(invalid="ignore"):
            t = (-B - np.sqrt(disc)) / A
        P = o + t[..., None] * dr
        P[..., 2] *= q
        return P

    def ring_plane(self, x, y):
        """Pixels -> (radius in equatorial radii, True where the ring plane is
        nearer than the globe's centre plane) on the equator plane."""
        a, b = self._plane(x, y)
        dr = self.d + a[..., None] * self.right + b[..., None] * self.up
        with np.errstate(divide="ignore", invalid="ignore"):
            t = -self.O[2] / dr[..., 2]
            P = self.O + t[..., None] * dr
            rad = np.hypot(P[..., 0], P[..., 1])
            front = (P @ -self.d) > 0
        rad = np.where(t > 0, rad, np.inf)
        return rad, front

    def mu(self, P):
        """(cos emission, cos incidence) at surface points."""
        q = self.body.q
        n = _unit(P * np.array([1.0, 1.0, 1.0 / (q * q)]))
        to_obs = _unit(self.O - P)
        return _dot(n, to_obs), n @ self.S

    def visible(self, P):
        q = self.body.q
        return _dot(P * np.array([1.0, 1.0, 1.0 / (q * q)]), self.O - P) > 0


def latitudes(P, q):
    """Surface points -> planetocentric and planetographic latitude (deg)."""
    rho = np.hypot(P[..., 0], P[..., 1])
    return np.degrees(np.arctan2(P[..., 2], rho)), np.degrees(np.arctan2(P[..., 2], q * q * rho))


def graphic_to_centric(lat, q):
    lat = np.radians(np.asarray(lat, np.float64))
    return np.degrees(np.arctan2(q * q * np.sin(lat), np.cos(lat)))


def centric_to_graphic(lat, q):
    lat = np.radians(np.asarray(lat, np.float64))
    return np.degrees(np.arctan2(np.sin(lat), q * q * np.cos(lat)))


def surface_points(lat_graphic, angle_deg, q):
    """Planetographic latitude and node-frame angle -> points on the spheroid."""
    la = np.radians(np.asarray(lat_graphic, np.float64))
    beta = np.arctan2(q * np.sin(la), np.cos(la))             # parametric latitude
    an = np.radians(np.asarray(angle_deg, np.float64))
    cb = np.cos(beta)
    return np.stack(np.broadcast_arrays(cb * np.cos(an), cb * np.sin(an), q * np.sin(beta)), -1)


def angle_of_lon(view: PlanetView, system: str, lon_deg):
    """Longitude in a system -> node-frame angle at this view's instant."""
    w = view.W[system]
    lon = np.asarray(lon_deg, np.float64)
    return (w + lon) if view.body.east_positive else (w - lon)


def lonlat(view: PlanetView, P, system: str):
    """Surface points -> longitude in `system` and planetographic latitude."""
    ang = np.degrees(np.arctan2(P[..., 1], P[..., 0]))
    _c, g = latitudes(P, view.body.q)
    w = view.W[system]
    return ((ang - w) if view.body.east_positive else (w - ang)) % 360.0, g


def surface_distance_km(body: Body, lat1, lon1, lat2, lon2) -> float:
    """Distance along the surface between two planetographic positions (km),
    summed along the straight line through the globe projected on the spheroid."""
    q = body.q
    s = -1.0 if not body.east_positive else 1.0
    a = surface_points(lat1, s * lon1, q)
    b = surface_points(lat2, s * lon2, q)
    iz = np.array([1.0, 1.0, 1.0 / q])
    a, b = a * iz, b * iz                                     # on the unit sphere
    w = math.acos(float(np.clip(a @ b, -1, 1)))
    if w < 1e-12:
        return 0.0
    t = np.linspace(0.0, 1.0, 201)[:, None]
    p = (np.sin((1 - t) * w) * a + np.sin(t * w) * b) / math.sin(w) if w < math.pi - 1e-6 else (1 - t) * a + t * b
    p = _unit(p) / iz
    return float(np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1))) * body.re


# ---------------------------------------------------------------------------
# planning
# ---------------------------------------------------------------------------

@dataclass
class Passage:
    """A longitude crossing the central meridian."""
    utc: _dt.datetime
    altitude: Optional[float]
    sun_altitude: Optional[float]
    diam: float
    lat_sub: float
    lon: float = 0.0


def _crossings(y, level=0.0):
    """Indices i where y goes through `level` between i and i+1, and the fraction."""
    a, b = y[:-1] - level, y[1:] - level
    i = np.nonzero((a == 0) | (a * b < 0))[0]
    return i, a[i] / (a[i] - b[i])


def cm_passages(key: str, system: str, lon_deg: float, start, days: float, site=None, *,
                drift_per_day: float = 0.0, drift_epoch=None) -> list:
    """Every time the longitude crosses the central meridian in [start,
    start+days]. drift_per_day moves the longitude (deg/day, from drift_epoch),
    for a feature that wanders in its system, like the Great Red Spot."""
    start = _naive_utc(start)
    step_h = 6.0
    n = int(math.ceil(days * 24.0 / step_h)) + 2
    times = [start + _dt.timedelta(hours=step_h * i) for i in range(n)]
    s = ViewSeries(key, times)
    sgn = 1.0 if s.body.east_positive else -1.0
    # unwrapped central meridian: the node-frame angle of the sub-Earth point is
    # nearly constant, W grows at a known rate
    ang = np.degrees(np.unwrap(np.arctan2(s.O[:, 1], s.O[:, 0])))
    cm = sgn * (ang - s.W[system])                              # unwrapped, mod 360 the longitude
    ep = _naive_utc(drift_epoch) if drift_epoch is not None else start
    hrs = np.array([(t - start).total_seconds() / 3600.0 for t in times])
    off = np.array([(t - ep).total_seconds() / 86400.0 for t in times])
    y = cm - (lon_deg + drift_per_day * off)
    lo, hi = float(y.min()), float(y.max())
    out_h = []
    for m in range(int(math.floor(lo / 360.0)), int(math.ceil(hi / 360.0)) + 1):
        i, f = _crossings(y, 360.0 * m)
        out_h.extend((hrs[i] + f * step_h).tolist())
    out_h = sorted(h for h in out_h if 0.0 <= h <= days * 24.0)
    if not out_h:
        return []
    ut = [start + _dt.timedelta(hours=h) for h in out_h]
    v = ViewSeries(key, ut, site)
    alt, sal = v.altitude(), v.altitude("sun")
    return [Passage(t, None if alt is None else float(alt[j]), None if sal is None else float(sal[j]),
                    float(v.diam_eq[j]), float(v.sub_lat_g[j]),
                    (lon_deg + drift_per_day * (t - ep).total_seconds() / 86400.0) % 360.0)
            for j, t in enumerate(ut)]


def rise_transit_set(key: str, day_start, site) -> dict:
    """Rise, highest point and set in the 24 h after day_start (UTC), or None
    each. Refraction and the standard -0.566 deg horizon are allowed for."""
    start = _naive_utc(day_start)
    times = [start + _dt.timedelta(minutes=10 * i) for i in range(145)]
    s = ViewSeries(key, times, site)
    alt = s.altitude()
    h0 = -0.566 if key not in ("sun", "moon") else -0.833
    i, f = _crossings(alt, h0)
    out = {"rise": None, "set": None, "alt_max": None, "transit": None, "always_up": bool(np.all(alt > h0)),
           "never_up": bool(np.all(alt < h0))}
    for j, g in zip(i, f):
        t = start + _dt.timedelta(minutes=10 * (float(j) + float(g)))
        k = "rise" if alt[j + 1] > alt[j] else "set"
        if out[k] is None:
            out[k] = t
    j = int(np.argmax(alt))
    if 0 < j < len(alt) - 1:
        a, b, c = alt[j - 1], alt[j], alt[j + 1]
        den = a - 2 * b + c
        g = 0.5 * (a - c) / den if den else 0.0
        out["transit"] = start + _dt.timedelta(minutes=10 * (j + float(g)))
        out["alt_max"] = float(b - 0.25 * (a - c) * g)
    else:
        out["transit"], out["alt_max"] = times[j], float(alt[j])
    return out


def mars_season(view: PlanetView) -> Optional[float]:
    """Areocentric longitude of the Sun (deg): 0 = northern spring equinox."""
    if view.key != "mars":
        return None
    d = view.d_emit
    M = 19.3871 + 0.52402073 * d                              # Allison & McEwen (2000)
    a = 270.3871 + 0.524038496 * d
    pbs = sum(A * math.cos(_R * (0.985626 * d / tau + phi)) for A, tau, phi in (
        (0.0071, 2.2353, 49.409), (0.0057, 2.7543, 168.173), (0.0039, 1.1177, 191.837), (0.0037, 15.7866, 21.736),
        (0.0021, 2.1354, 15.704), (0.0020, 2.4694, 95.528), (0.0018, 32.8493, 49.095)))
    nu = ((10.691 + 3.0e-7 * d) * math.sin(_R * M) + 0.623 * math.sin(2 * _R * M) + 0.050 * math.sin(3 * _R * M)
          + 0.005 * math.sin(4 * _R * M) + 0.0005 * math.sin(5 * _R * M) + pbs)
    return (a + nu) % 360.0
