# src/setiastro/saspro/halo_blaster_core.py
"""
Halo Blaster - measured removal of star halos (core algorithm, no Qt).

The user marks an ellipse around a halo.  The halo is *measured* in elliptical
rings around that marking: a tilted-plane background is fitted in the outer
annulus, the excess over that background is taken ring by ring (median, also
per azimuthal sector), the star at the marker is optionally modelled (Moffat core, elliptical off
axis, with an aureole) and taken out of the measurement, and a smooth non-negative
curve (sum of Gaussian bumps, robust NNLS) is fitted through the rings.

That measured radial model is then either

* subtracted from the image (``method="subtract"``): ``out = x - strength*model``
  (per-channel amplitude, faint outer tail optionally kept, optional texture
  reduction of the mottling left inside the halo), or
* used as a blend mask with a midtones transfer function
  (``method="midtones"``): ``out = x + (mtf(x, m) - x) * mask``, the mask being
  either a feathered ellipse or the measured profile itself.

Everything works on float32 images in [0, 1], shaped (H, W) or (H, W, C).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict
from typing import Optional

import numpy as np
from scipy import ndimage
from scipy.special import erfc as _erfc

# --------------------------------------------------------------------------
# Public parameter ranges / defaults
# --------------------------------------------------------------------------
DEFAULT_SIGMA = 8.0
MAX_SIGMA = 250.0
MAX_STRENGTH = 1.2
DEFAULT_STAR_RADIUS = 16.0
MAX_STAR_RADIUS = 2000.0
DEFAULT_STAR_SIGMA = 2.0
MAX_STAR_SIGMA = 100.0
MIN_EXTENT = 1.5
MAX_EXTENT = 4.0
OVERSHOOT = 1.0            # the ellipse box may extend this many image sizes outside
STAR_GROW = 2.5            # star hole is grown by this many feather sigmas
MIN_CONV_SIGMA = 0.1

# radial profile
RHO_MAX = 2.0
BINS = 72
ANN_IN = 1.45
ANN_OUT = 2.0
SECTORS = 32
MAX_SAMPLES = 90_000
MAX_FIT_PTS = 20_000
MIN_CELL = 4
AZ_FIT_MIN = 0.35
AZ_FIT_MIN_MODELLED = 0.12
AZ_BLEND = 0.15
AZ_H_MIN, AZ_H_MAX, AZ_H_STEP = 0.8, 1.25, 0.015
AZ_G_MAX = 3.0
AZ_MIN_PTS = 8
AZ_Q_FLOOR = 0.05
AZ_MIN_RATIOS = 5
CHAN_G_MAX = 4.0
TAIL_TAPER = 0.88
TAIL_WARN = 0.25
TAIL_KNEE = 0.1
GLOW_BETA = 3.0
GLOW_SLOPE_MAX = 3.0
GLOW_FLOOR = 0.5
STAR_LIKE_OUT = 0.7
STAR_LIKE_INDEX = 2.0
STAR_LIKE_FLOOR = 3.0
STAR_LIKE_SPAN = 6
STAR_LIKE_FROM = 1.15
LEAN_MIN_RHO = 0.06
LEAN_WEDGE = 1.05
LEAN_RATIO = 1.0
WING_MIN_SHIFT = 2.0
WING_STEP = 1.08
WING_SECTORS = 8
WING_FADE_IN = 2.0
WING_ROUNDS = 8
WING_SETTLE = 0.1
KNEE_FROM, KNEE_TO = 0.7, 1.3
KNEE_RUN = 0.2
KNEE_EDGE = 0.25
KNEE_DROP = 0.5
SKIRT_WARN = 0.75
FRAME_MAX_SHIFT = 2.0
FRAME_IN_MULT = 1.25
FRAME_IN_MAX = 0.5
FRAME_OUT_MULT = 2.5
FRAME_RAMP_SHIFTS = 2.0
SKIRT_SHARE = 0.12

# smooth ring fit
RF_STEP = 0.05
RF_WIDTH = 0.95
RF_REACH = 1.3
RF_TAIL_AT = (0.8, 1.0)
RF_TAIL_WIDTH = (0.3, 0.6)
RF_PASSES = 6
RF_TUKEY_C = 4.0
RF_MIN_BINS = 24
RF_ALPHA_SMOOTH = 0.01
RF_ALPHA_RIDGE = 2e-4
RF_TAIL_RIDGE = 1e-3
RF_WEIGHT_CAP = 4.0
RF_NNLS_CEILING = 300
RF_EDGE_AT = (1.05, 1.15, 1.3)
RF_ALPHA_EDGE = 0.25
RF_SIGNAL_K = 3.0
RF_SIGNAL_BAND = 0.25
RF_SIGNAL_PAD = 0.15
RF_MEDIAN_SIGMA = 1.2533
RF_TAIL_FLOOR = 0.02
RF_NOISE_FLOOR = 0.2
RF_OFFSET_MAX = 1.5
RF_EDGE_SIGMAS = 2.563
RF_RIM_SPAN = 3.0
RF_RIM_DETAIL = 3.0
RF_RIM_FINE = 48
RF_RIM_RESOLVE = 2.2
RF_RIM_PIN = 8.0
RF_RIM_MARGIN = 0.8
RF_RIM_DROP = 0.5
RF_RIM_SNR = 10.0
RF_RIM_SETTLE = 4.0
RF_RIM_TRIES = 6
RF_RIM_SMOOTH = 0.03

# star (Moffat) fit
SF_START_RADIUS = 34.0
SF_MAX_RADIUS = 160.0
SF_GROW_STEPS = 3
SF_HALO_CAP = 0.5
SF_BINS = 36
SF_BIN_PX = 0.9
SF_MIN_BINS = 9
SF_BETA_MIN, SF_BETA_MAX, SF_BETA_STEPS = 1.4, 8.0, 20
SF_ALPHA_MIN, SF_ALPHA_STEPS, SF_ALPHA_FRAC = 0.6, 28, 0.35
SF_SPAN_MULT = 2.0
SF_SPAN_LOOK, SF_SPAN_LOOK2 = 1.5, 2.5
SF_SPAN_NOISE = 4.0
SF_SPAN_FRAC = 0.01
SF_MIN_SPAN_PX = 6.0
SF_REACH_SPAN = 3.0
SF_CENTROID_R = 6.0
SF_CENTROID_IT = 3
SF_MAX_SHIFT = 4.0
SF_MIN_SNR = 8.0
SF_FLAT_TOL = 0.02
SF_TRUST_NOISE = 30.0
SF_FLOOR_NOISE = 0.25
SF_TAPER = 0.8
SF_MAX_RESIDUAL = 0.12
SF_CORE_MAX = 1.5
SF_CORE_MAX_SAT = 3.0
SF_AMP_SPAN = 4.0

# texture reduction
TX_FIRST, TX_LAST = 2, 5            # a trous layers 2..5  ->  4..32 px details
TX_FULL_RHO, TX_FADE_RHO, TX_CORE_RHO = 1.1, 1.45, 1.0
TX_PAD = 64
TX_STAR_K = 5.0
TX_STAR_GROW = 4
TX_CORE_RADII = 3.0
TX_CORE_FADE = 16.0
TX_CORE_SEARCH = 0.5
TX_CORE_FILL = 0.5
TX_LOCAL = 2
TX_MAX_HOLE = 4096
TX_CALIB_MIN, TX_CALIB_MAX = 0.5, 2.0
TX_PASSES = 3
TX_RINGS_PER_PX = 2
# Reduce texture's neighbourhood is the ellipse × reach (+ pad), clipped to
# the image — not a fixed megapixel cap. Peak working set is roughly:
#   channels×(1 + n_layers) float32  (crop + à trous 4..32 px)
#   + n_layers float32 model + ~8 scratch planes
# ≈ 180 B/px RGB, ≈ 100 B/px mono. HaloHalo hard-capped at 4 MP for JS;
# here the budget is half of currently free RAM (see texture_pixel_budget).
TX_BYTES_PER_PX_RGB = 180
TX_BYTES_PER_PX_MONO = 100
TX_RAM_FRACTION = 0.5
TX_MIN_PIXELS = 4_000_000          # never refuse below HaloHalo's old cap
TX_MIN_SCALE = 0.25                # low-RAM fallback: never go below 1/4 res
TX_MAX_STAT_SAMPLES = 40_000
TX_MIN_STAT_SAMPLES = 200

# auto fit
AF_ROI_RHO = 2.05
AF_ANN_IN, AF_ANN_OUT = 1.45, 2.05
AF_RHO_MAX = 1.6
AF_SECTORS = 16
AF_MAX_SAMPLES = 400_000
AF_SIGMA_INNER = 0.45
AF_INTERIOR_RHO = 0.5
AF_RIM_KSCATTER = 5.0
AF_EDGE_FRACTION = 0.06
AF_RIM_ZONE = 1.15
AF_RIM_RECENTER = 0.25
AF_RIM_RECENTER_MIN = 10
AF_RIM_RECENTER_SPREAD = 0.35
AF_RIM_GROW_AT = 1.2
AF_CENTROID_KGATE = 2.5
AF_CENTROID_BODY_OUT = 0.9
AF_CENTROID_BODY_NS = 8
AF_CENTROID_BODY_Q = 0.25
AF_BODY_KSIG = 5.0
AF_STAR_KSURFACE = 5.0
AF_STAR_FRACTION = 0.15
AF_STAR_SURFACE_IN = 0.5
AF_STRENGTH_STAR_PAD = 1.5
AF_STRENGTH_KLEVEL = 10.0
AF_STRENGTH_KMARGIN = 1.8
AF_STRENGTH_MIN_RATIO = 0.25
AF_STRENGTH_MIN_CELL = 8
AF_STRENGTH_MIN_SECTORS = 10
AF_STRENGTH_MIN_BINS = 4
AF_EDGE_SETTLE = 4.0
AF_EDGE_SNR = 10.0
AF_EDGE_DROP = 0.5
AF_EDGE_TRIES = 8
AF_GLOW_EDGE_NEAR = 0.15
AF_GLOW_TRIGGER = 0.25
AF_GLOW_SECTORS = 16
AF_GLOW_ORDER = 1
AF_GLOW_EXPLAIN = 0.5
AF_GLOW_BAND_OUT = 1.25
AF_GLOW_SKY_IN = 1.3
AF_GLOW_SKY_OUT = 1.6
AF_GLOW_PASSES = 6
AF_GLOW_SETTLED = 0.05
AF_GLOW_START = 1.4
AF_STAR_FIELD_OFFSET = 0.75
AF_STAR_GEOMETRY_TOL = 0.24
AF_STAR_GEOMETRY_MIN = 3.0
AF_STAR_GEOMETRY_W = 0.65
AF_STAR_ON_AXIS = 0.02
NOTE_STRENGTH_GLOW = ("beside the star's glow the halo's directions cannot be compared fairly - the subtraction "
                      "strength was left unchanged.")
NOTE_GLOW = ("the light centred on the star is the star's own glow, not the halo - the halo was found with that "
             "glow taken out, off the star's centre. Check where it ended up.")

NOTE_STRENGTH_FEW = ("too little of the halo could be compared direction by direction - "
                     "the subtraction strength was left unchanged.")
NOTE_STRENGTH_BAD = ("some directions of this halo carry almost none of it, so no one strength fits "
                     "a single radial model - the subtraction strength was left unchanged. "
                     "Follow rim (azimuthal) is the model that can follow this.")
NOTE_STRENGTH_UNEVEN = ("the halo is uneven around its rim, so a full subtraction of the median model "
                        "would take its thinnest side below the background - Strength was fitted "
                        "below 1 to match the thinnest side.")


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------
def _jround(x: float) -> int:
    """JavaScript-like Math.round (half up)."""
    return int(math.floor(x + 0.5))


def as3d(img: np.ndarray) -> np.ndarray:
    a = np.asarray(img, dtype=np.float32)
    if a.ndim == 2:
        a = a[:, :, None]
    return a


def mtf(x, m):
    """PixInsight midtones transfer function."""
    x = np.asarray(x, dtype=np.float64)
    if abs(m - 0.5) < 1e-12:
        return np.clip(x, 0.0, 1.0)
    den = (2.0 * m - 1.0) * x - m
    with np.errstate(divide="ignore", invalid="ignore"):
        y = np.where(np.abs(den) > 1e-15, (m - 1.0) * x / den, 0.0)
    y = np.where(x <= 0, 0.0, np.where(x >= 1, 1.0, y))
    return y


def solve_midtone(x: float, target: float) -> float:
    """Midtones balance m such that mtf(x, m) == target."""
    d = 2 * x * target - x - target
    if abs(d) < 1e-12:
        return 0.5
    return x * (target - 1) / d


def _median(a) -> float:
    a = np.asarray(a, dtype=np.float64)
    return float(np.median(a)) if a.size else 0.0


def _quantile(a, q) -> float:
    a = np.sort(np.asarray(a, dtype=np.float64))
    n = a.size
    if n < 1:
        return 0.0
    return float(a[min(n - 1, max(0, _jround(q * (n - 1))))])


def _thin(idx: np.ndarray, maxn: int) -> np.ndarray:
    n = idx.size
    if n <= maxn:
        return idx
    pos = np.floor(np.arange(0, n, n / maxn)).astype(np.int64)
    return idx[pos[pos < n]]


def _mad_sigma(a) -> float:
    a = np.asarray(a, dtype=np.float64)
    if a.size == 0:
        return 0.0
    m = np.median(a)
    return float(1.4826 * np.median(np.abs(a - m)))


def _group_median(keys: np.ndarray, vals: np.ndarray, n: int):
    """Median of ``vals`` per integer key in [0, n). Returns (median, count)."""
    keys = np.asarray(keys, dtype=np.int64)
    vals = np.asarray(vals, dtype=np.float64)
    med = np.zeros(n, dtype=np.float64)
    if keys.size == 0:
        return med, np.zeros(n, dtype=np.int64)
    order = np.lexsort((vals, keys))
    sv = vals[order]
    counts = np.bincount(keys, minlength=n)[:n]
    starts = np.concatenate(([0], np.cumsum(counts)[:-1]))
    ok = counts > 0
    lo = starts + (counts - 1) // 2
    hi = starts + counts // 2
    med[ok] = 0.5 * (sv[lo[ok]] + sv[hi[ok]])
    return med, counts


def _smooth_profile(t):
    """3-point median smoothing that keeps gaps (None) as gaps."""
    n = len(t)
    out = [None] * n
    for i in range(n):
        s = t[i]
        if s is None:
            continue
        o = t[i - 1] if i > 0 and t[i - 1] is not None else s
        r = t[i + 1] if i < n - 1 and t[i + 1] is not None else s
        out[i] = max(min(s, o), min(max(s, o), r))
    return out


# --------------------------------------------------------------------------
# Selection (ellipse + star marker)
# --------------------------------------------------------------------------
class HaloSelection:
    """Bounding box L,R,T,B (integer image pixels) + rotation phi + star offset.

    The star offset is expressed along the ellipse's own axes as a fraction of
    the semi-axes (-1..1), so it rotates and scales with the ellipse.
    """

    def __init__(self):
        self.L = 0
        self.R = 0
        self.T = 0
        self.B = 0
        self.phi = 0.0
        self.star_off_x = 0.0
        self.star_off_y = 0.0
        self.circular = True

    # -- copy / serialisation
    def clear(self):
        self.L = self.R = self.T = self.B = 0
        self.phi = 0.0
        self.star_off_x = self.star_off_y = 0.0

    def clone(self) -> "HaloSelection":
        s = HaloSelection()
        s.__dict__.update(self.__dict__)
        return s

    def to_dict(self) -> dict:
        return dict(self.__dict__)

    @classmethod
    def from_dict(cls, d: dict) -> "HaloSelection":
        s = cls()
        for k, v in (d or {}).items():
            if k in s.__dict__:
                setattr(s, k, v)
        return s

    # -- geometry
    def is_defined(self) -> bool:
        return (self.R - self.L) >= 1 and (self.B - self.T) >= 1

    def center_x(self) -> float:
        return (self.L + self.R) / 2.0

    def center_y(self) -> float:
        return (self.T + self.B) / 2.0

    def semi_x(self) -> float:
        return (self.R - self.L) / 2.0

    def semi_y(self) -> float:
        return (self.B - self.T) / 2.0

    def angle_degrees(self) -> float:
        return math.degrees(self.phi)

    def set_angle_degrees(self, deg: float):
        e = math.fmod(deg, 180.0)
        if e >= 90:
            e -= 180
        elif e < -90:
            e += 180
        self.phi = math.radians(e)

    def set_circular(self, on: bool):
        self.circular = bool(on)
        self.apply_circle("max")

    def apply_circle(self, which: str):
        if not self.circular:
            return
        a, b = self.semi_x(), self.semi_y()
        r = a if which == "a" else b if which == "b" else max(a, b)
        cx, cy = self.center_x(), self.center_y()
        n = _jround(2 * r)
        self.L = _jround(cx - n / 2)
        self.R = self.L + n
        self.T = _jround(cy - n / 2)
        self.B = self.T + n

    def set_bounds(self, x0, x1, y0, y1):
        self.L = _jround(min(x0, x1))
        self.R = _jround(max(x0, x1))
        self.T = _jround(min(y0, y1))
        self.B = _jround(max(y0, y1))
        self.apply_circle("max")

    def set_bounds_from_anchor(self, ax, ay, x, y):
        if self.circular:
            dx, dy = x - ax, y - ay
            n = max(abs(dx), abs(dy))
            x = ax + (-n if dx < 0 else n)
            y = ay + (-n if dy < 0 else n)
        self.set_bounds(ax, x, ay, y)

    def set_left(self, v):
        self.L = min(_jround(v), self.R)
        self.apply_circle("a")

    def set_right(self, v):
        self.R = max(_jround(v), self.L)
        self.apply_circle("a")

    def set_top(self, v):
        self.T = min(_jround(v), self.B)
        self.apply_circle("b")

    def set_bottom(self, v):
        self.B = max(_jround(v), self.T)
        self.apply_circle("b")

    def move_to(self, left, top):
        w, h = self.R - self.L, self.B - self.T
        self.L = _jround(left)
        self.R = self.L + w
        self.T = _jround(top)
        self.B = self.T + h

    def star_x(self) -> float:
        c, s = math.cos(self.phi), math.sin(self.phi)
        return self.center_x() + self.star_off_x * self.semi_x() * c - self.star_off_y * self.semi_y() * s

    def star_y(self) -> float:
        c, s = math.cos(self.phi), math.sin(self.phi)
        return self.center_y() + self.star_off_x * self.semi_x() * s + self.star_off_y * self.semi_y() * c

    def set_star_offset(self, ox, oy):
        self.star_off_x = max(-1.0, min(1.0, float(ox)))
        self.star_off_y = max(-1.0, min(1.0, float(oy)))

    def set_star_position(self, x, y):
        a, b = self.semi_x(), self.semi_y()
        if a < 0.5 or b < 0.5:
            return
        dx, dy = x - self.center_x(), y - self.center_y()
        c, s = math.cos(self.phi), math.sin(self.phi)
        self.set_star_offset((dx * c + dy * s) / a, (dy * c - dx * s) / b)

    def contains(self, x, y) -> bool:
        if not self.is_defined():
            return False
        c, s = math.cos(self.phi), math.sin(self.phi)
        dx, dy = x - self.center_x(), y - self.center_y()
        u = (dx * c + dy * s) / self.semi_x()
        v = (dy * c - dx * s) / self.semi_y()
        return u * u + v * v < 1

    def axis_points(self):
        c, s = math.cos(self.phi), math.sin(self.phi)
        cx, cy = self.center_x(), self.center_y()
        a, b = self.semi_x(), self.semi_y()
        return [
            ("left", cx - a * c, cy - a * s),
            ("right", cx + a * c, cy + a * s),
            ("top", cx + b * s, cy - b * c),
            ("bottom", cx - b * s, cy + b * c),
        ]

    def _nearest_axis_end(self, axis, x, y):
        pts = self.axis_points()
        p, q = (pts[2], pts[3]) if axis == "b" else (pts[0], pts[1])
        dp = (p[1] - x) ** 2 + (p[2] - y) ** 2
        dq = (q[1] - x) ** 2 + (q[2] - y) ** 2
        return p[0] if dp <= dq else q[0]

    def set_axis_from_point(self, handle: str, x: float, y: float, keep_angle: bool) -> str:
        """Drag an axis end: the opposite end stays put. Without ``keep_angle``
        the ellipse also rotates to follow the pointer (Shift keeps the angle)."""
        axis = "b" if handle in ("top", "bottom", "b") else "a"
        name = "right" if handle == "a" else "bottom" if handle == "b" else handle
        sign = -1 if name in ("left", "top") else 1
        cx, cy = self.center_x(), self.center_y()
        a, b = self.semi_x(), self.semi_y()
        if self.circular:
            r = max(1, _jround(math.hypot(x - cx, y - cy)))
            self.L, self.R = _jround(cx - r), _jround(cx + r)
            self.T, self.B = _jround(cy - r), _jround(cy + r)
            self.apply_circle(axis)
            return name
        c, s = math.cos(self.phi), math.sin(self.phi)
        dx_ax, dy_ax = (c, s) if axis == "a" else (-s, c)
        semi = a if axis == "a" else b
        ox = cx - sign * dx_ax * semi          # fixed opposite end
        oy = cy - sign * dy_ax * semi
        vx, vy = x - ox, y - oy
        if keep_angle:
            ux, uy = sign * dx_ax, sign * dy_ax
            length = vx * ux + vy * uy
        else:
            length = math.hypot(vx, vy)
            if length < 1e-6:
                return name
            ux, uy = vx / length, vy / length
            ang = math.degrees(math.atan2(vy, vx))
            self.set_angle_degrees(ang if axis == "a" else ang + 90)
        length = max(2, _jround(length))
        ncx = ox + ux * length / 2
        ncy = oy + uy * length / 2
        w = length if axis == "a" else max(2, _jround(2 * a))
        h = length if axis == "b" else max(2, _jround(2 * b))
        self.L = _jround(ncx - w / 2)
        self.R = self.L + w
        self.T = _jround(ncy - h / 2)
        self.B = self.T + h
        return self._nearest_axis_end(axis, ox + ux * length, oy + uy * length)

    def extent_x(self) -> float:
        c, s = math.cos(self.phi), math.sin(self.phi)
        a, b = self.semi_x(), self.semi_y()
        return math.sqrt((a * c) ** 2 + (b * s) ** 2)

    def extent_y(self) -> float:
        c, s = math.cos(self.phi), math.sin(self.phi)
        a, b = self.semi_x(), self.semi_y()
        return math.sqrt((a * s) ** 2 + (b * c) ** 2)

    def elliptic_uv(self, X, Y):
        """Coordinates along the ellipse's axes, in semi-axis units."""
        c, s = math.cos(self.phi), math.sin(self.phi)
        dx = X - self.center_x()
        dy = Y - self.center_y()
        return (dx * c + dy * s) / self.semi_x(), (dy * c - dx * s) / self.semi_y()

    def elliptic(self, X, Y):
        """(rho, theta) of points in the ellipse's normalised frame."""
        c, s = math.cos(self.phi), math.sin(self.phi)
        dx = X - self.center_x()
        dy = Y - self.center_y()
        u = (dx * c + dy * s) / self.semi_x()
        v = (dy * c - dx * s) / self.semi_y()
        return np.sqrt(u * u + v * v), np.arctan2(v, u)

    def describe(self) -> str:
        if not self.is_defined():
            return ""
        if self.circular:
            return "center ({:.0f}, {:.0f})   radius {:.0f} px (circle)".format(
                self.center_x(), self.center_y(), self.semi_x())
        t = "center ({:.0f}, {:.0f})   semi-axes {:.0f} x {:.0f} px".format(
            self.center_x(), self.center_y(), self.semi_x(), self.semi_y())
        if abs(self.angle_degrees()) >= 0.5:
            t += "   at {:.0f}°".format(self.angle_degrees())
        return t


# --------------------------------------------------------------------------
# Settings
# --------------------------------------------------------------------------
@dataclass
class HaloSettings:
    sigma: float = DEFAULT_SIGMA            # ellipse mask feathering (midtones mode)
    method: str = "subtract"                # "subtract" | "midtones"
    strength: float = 0.8
    tail: float = 1.0
    midtones: list = field(default_factory=lambda: [0.5])
    linked: bool = True
    star_model: bool = True
    star_protection: bool = False
    star_radius: float = DEFAULT_STAR_RADIUS
    star_sigma: float = DEFAULT_STAR_SIGMA
    profile_mask: bool = False
    azimuthal: bool = False
    ring_fit: bool = True
    sharp_rim: bool = False
    extent: float = RHO_MAX
    texture: bool = False
    texture_amount: float = 1.0

    @property
    def subtracts(self) -> bool:
        return self.method == "subtract"

    @property
    def texturing(self) -> bool:
        return self.subtracts and self.texture and self.texture_amount > 0

    def glow_radius(self) -> float:
        return self.star_radius if self.star_model else 0.0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "HaloSettings":
        s = cls()
        for k, v in (d or {}).items():
            if hasattr(s, k):
                setattr(s, k, v)
        s.strength = float(max(0.0, min(MAX_STRENGTH, s.strength)))
        s.tail = float(max(0.0, min(1.0, s.tail)))
        s.extent = float(max(MIN_EXTENT, min(MAX_EXTENT, s.extent)))
        s.texture_amount = float(max(0.0, min(1.0, s.texture_amount)))
        if not isinstance(s.midtones, (list, tuple)) or not s.midtones:
            s.midtones = [0.5]
        s.midtones = [float(m) for m in s.midtones]
        if s.method not in ("subtract", "midtones"):
            s.method = "subtract"
        return s


# --------------------------------------------------------------------------
# Robust background plane
# --------------------------------------------------------------------------
@dataclass
class Plane:
    p0: float
    p1: float
    p2: float
    cx: float
    cy: float
    noise: float
    count: int

    def __call__(self, x, y):
        return self.p0 + self.p1 * (x - self.cx) + self.p2 * (y - self.cy)


def fit_plane(x, y, v, cx, cy) -> Optional[Plane]:
    x = np.asarray(x, np.float64)
    y = np.asarray(y, np.float64)
    v = np.asarray(v, np.float64)
    idx = np.arange(v.size)
    for it in range(4):
        n = idx.size
        if n < 16:
            return None
        A = np.column_stack([np.ones(n), x[idx] - cx, y[idx] - cy])
        try:
            coef, *_ = np.linalg.lstsq(A, v[idx], rcond=None)
        except np.linalg.LinAlgError:
            return None
        res = v[idx] - A @ coef
        med = np.median(res)
        mad = 1.4826 * np.median(np.abs(res - med))
        if it == 3 or mad <= 0:
            return Plane(float(coef[0]), float(coef[1]), float(coef[2]), cx, cy, float(mad), n)
        keep = np.abs(res - med) <= 2.5 * mad
        if keep.all():
            return Plane(float(coef[0]), float(coef[1]), float(coef[2]), cx, cy, float(mad), n)
        idx = idx[keep]
    return None


# --------------------------------------------------------------------------
# Smooth ring fit (sum of Gaussian bumps, non-negative, robust)
# --------------------------------------------------------------------------
@dataclass
class _Basis:
    centre: np.ndarray
    width: np.ndarray
    broad: np.ndarray
    narrow: int
    fine_from: int
    fine_to: int
    fine_step: float

    @property
    def n(self):
        return self.centre.size

    def bumps(self, rho):
        rho = np.asarray(rho, np.float64)
        z = (rho[..., None] - self.centre) / self.width
        return np.exp(-0.5 * z * z)


@dataclass
class RingFitResult:
    A: np.ndarray
    basis: _Basis
    offset: float
    rejected: int
    rim: Optional[dict] = None
    rim_available: Optional[dict] = None
    peak: float = 0.0
    peak_at: float = 0.0
    reach: float = 0.0

    def evaluate(self, rho):
        v = self.basis.bumps(rho) @ self.A
        return np.maximum(v, 0.0)


def _rf_basis(rho_max, rim, cap) -> _Basis:
    step = RF_STEP
    reach = RF_REACH * rho_max
    lim = cap if (cap is not None and 0 < cap < reach) else reach
    u = _jround(lim / step) + 1
    centre = [t * step for t in range(u)]
    width = [RF_WIDTH * step] * u
    broad = [False] * u
    narrow = u
    fine_from = fine_to = u
    fine_step = 0.0
    if rim is not None and 0 < rim["detail"] < step:
        lo = max(0.0, rim["at"] - RF_RIM_SPAN * rim["width"])
        hi = min(lim, rim["at"] + RF_RIM_SPAN * rim["width"])
        p = max(rim["detail"], (hi - lo) / RF_RIM_FINE)
        if hi - lo > p:
            e = int(math.floor((hi - lo) / p))
            for i in range(e + 1):
                centre.append(lo + i * p)
                width.append(RF_WIDTH * p)
                broad.append(False)
            fine_to = len(centre)
            fine_step = p
    for at, w in zip(RF_TAIL_AT, RF_TAIL_WIDTH):
        centre.append(at * rho_max)
        width.append(w * rho_max)
        broad.append(True)
    return _Basis(np.array(centre), np.array(width), np.array(broad), narrow,
                  fine_from, fine_to, fine_step)


def _solve_nonneg(N, rhs, h, l):
    """Active-set solve of the normal equations with the first ``l`` unknowns >= 0."""
    active = np.ones(h, dtype=bool)
    for _ in range(min(l + 2, RF_NNLS_CEILING)):
        ids = np.nonzero(active)[0]
        if ids.size < 1:
            return None
        sub = N[np.ix_(ids, ids)]
        try:
            Lc = np.linalg.cholesky(sub)
        except np.linalg.LinAlgError:
            return None
        z = np.linalg.solve(Lc, rhs[ids])
        sol = np.linalg.solve(Lc.T, z)
        out = np.zeros(h)
        out[ids] = sol
        neg = np.where(active[:l] & (out[:l] < 0), -out[:l], -1.0)
        f = int(np.argmax(neg))
        if neg[f] <= 0:
            return out
        active[f] = False
    return None


def _rf_attempt(rows, rho, exc, cnt, noise, rho_max, basis: _Basis) -> Optional[RingFitResult]:
    l = basis.n
    h = l + 1
    u = rows.size
    X = np.empty((u, h))
    X[:, :l] = basis.bumps(rho[rows])
    X[:, l] = 1.0
    y = exc[rows]
    c = cnt[rows].astype(np.float64)
    m = np.median(c)
    if not m > 0:
        m = 1.0
    d = np.clip(np.sqrt(c / m), 1.0 / RF_WEIGHT_CAP, RF_WEIGHT_CAP)
    M = np.ones(u)
    A = None
    w0 = 0.0
    rejected = 0
    bump_edges = [basis.bumps(np.array([e * rho_max]))[0] for e in RF_EDGE_AT]
    for _ in range(RF_PASSES):
        w2 = (d * M) ** 2
        N = (X * w2[:, None]).T @ X
        rhs = X.T @ (w2 * y)
        lam = np.trace(N[:l, :l]) / l
        if not lam > 0:
            return None
        ridge = np.where(basis.broad, RF_TAIL_RIDGE, RF_ALPHA_RIDGE)
        N[np.arange(l), np.arange(l)] += lam * ridge
        ae = lam * RF_ALPHA_EDGE
        for s in bump_edges:
            N[:l, :l] += ae * np.outer(s, s)
        rs = lam * RF_ALPHA_SMOOTH
        for e in range(1, basis.narrow - 1):
            ii = [e - 1, e, e + 1]
            k = np.array([1.0, -2.0, 1.0])
            N[np.ix_(ii, ii)] += rs * np.outer(k, k)
        if basis.fine_from + 2 < basis.fine_to:
            ratio = RF_STEP / basis.fine_step
            fs = rs * ratio ** 3 * RF_RIM_SMOOTH
            for e in range(basis.fine_from + 1, basis.fine_to - 1):
                ii = [e - 1, e, e + 1]
                k = np.array([1.0, -2.0, 1.0])
                N[np.ix_(ii, ii)] += fs * np.outer(k, k)
            pin = fs * RF_RIM_PIN
            N[basis.fine_from, basis.fine_from] += pin
            N[basis.fine_to - 1, basis.fine_to - 1] += pin
        p = _solve_nonneg(N, rhs, h, l)
        if p is None:
            return None
        A = p[:l]
        w0 = float(p[l])
        res = y - (w0 + X[:, :l] @ A)
        T = np.median(np.abs(res))
        S = max(1.4826 * T, 0.5 * noise if noise > 0 else 1e-9)
        e = res / (RF_TUKEY_C * S)
        bad = e * e >= 1
        M = np.where(bad, 0.0, (1 - e * e) ** 2)
        rejected = int(bad.sum())
    R = RingFitResult(A=A, basis=basis, offset=w0, rejected=rejected)
    Hmax = RF_REACH * rho_max
    grid = Hmax * np.arange(401) / 400.0
    ev = R.evaluate(grid)
    k = int(np.argmax(ev))
    T = float(ev[k])
    if not T > 0:
        return None
    pk_at = float(grid[k])
    F = max(RF_TAIL_FLOOR * T, RF_NOISE_FLOOR * noise)
    yreach = Hmax
    below = np.nonzero((grid >= pk_at) & (ev < F))[0]
    if below.size:
        yreach = float(grid[below[0]])
    R.peak = T
    R.peak_at = pk_at
    R.reach = max(rho_max, yreach)
    if abs(w0) > RF_OFFSET_MAX * T or float(R.evaluate(np.array([Hmax]))[0]) > 4 * F:
        return None
    return R


def _rf_rim(rows, rho, exc, cnt, noise):
    n = rows.size
    if n < 8 or not noise > 0:
        return None
    dr = float(np.median(np.diff(rho[rows])))
    if not dr > 0:
        return None
    tail = exc[rows[int(math.floor(0.75 * n)):]]
    if tail.size < 3:
        return None
    hlev = float(np.median(tail))

    def slope(a):
        s = rho[rows[a + 1]] - rho[rows[a - 1]]
        return (exc[rows[a - 1]] - exc[rows[a + 1]]) / s if s > 0 else 0.0

    cands = [(a, slope(a)) for a in range(1, n - 1)]
    cands = [c for c in cands if c[1] > 0]
    if not cands:
        return None
    cands.sort(key=lambda c: -c[1])
    floor_w = RF_EDGE_SIGMAS * RF_WIDTH * RF_STEP
    used = np.zeros(n, dtype=bool)
    tries = 0
    for at, sl in cands:
        if tries >= RF_RIM_TRIES:
            break
        if used[at]:
            continue
        tries += 1
        m = g = at
        while m - 1 >= 1 and slope(m - 1) >= 0.5 * sl:
            m -= 1
        while g + 1 <= n - 2 and slope(g + 1) >= 0.5 * sl:
            g += 1
        used[max(0, m - 1):min(n - 1, g + 1) + 1] = True
        if g <= m:
            continue
        top = exc[rows[m - 1]]
        bot = exc[rows[g + 1]]
        drop = top - bot
        span = max(3, 2 * (g - m + 1))
        after = exc[rows[g + 1:min(n, g + span + 1)]]
        settle = float(np.median(after)) if after.size >= 3 else bot
        if settle - hlev > RF_RIM_SETTLE * noise:
            continue
        cm = float(np.median(cnt[rows[m - 1:g + 2]]))
        P = 1.253 * noise / math.sqrt(cm) if cm > 0 else noise
        if drop < RF_RIM_SNR * P:
            continue
        Hm = max(top, float(np.max(exc[rows[m - 1:]])))
        if drop < RF_RIM_DROP * (Hm - hlev):
            continue
        width = drop / sl
        if not width < RF_RIM_MARGIN * floor_w:
            continue
        if width < RF_RIM_RESOLVE * dr:
            continue
        detail = max(width / RF_RIM_DETAIL, dr)
        if not detail >= RF_STEP:
            return dict(at=float(rho[rows[at]]), width=float(width), drop=float(drop),
                        detail=float(detail), floor=floor_w)
    return None


def _rf_signal_end(rows, rho, exc, cnt, noise):
    o = rows.size
    if o < RF_MIN_BINS or not noise > 0:
        return -1.0
    sig = RF_MEDIAN_SIGMA * noise / np.sqrt(np.maximum(cnt[rows].astype(np.float64), 1.0))
    w = 1.0 / (sig * sig)
    lo = max(0, o - max(6, _jround(RF_SIGNAL_BAND * o)))
    wb = w[lo:]
    rb = rho[rows[lo:]]
    eb = exc[rows[lo:]]
    l = wb.sum()
    if not l > 0:
        return -1.0
    hsum = (wb * rb).sum()
    usum = (wb * eb).sum()
    csum = (wb * rb * rb).sum()
    fsum = (wb * rb * eb).sum()
    det = l * csum - hsum * hsum
    if det > 0:
        sl = (l * fsum - hsum * usum) / det
        se = math.sqrt(l / det)
        if sl < -RF_SIGNAL_K * se:
            return math.inf
    p = usum / l
    mvar = 1.0 / l
    g = 0.0
    Msum = 0.0
    for a in range(o - 1, -1, -1):
        g += w[a]
        Msum += w[a] * (exc[rows[a]] - p)
        if Msum / g > RF_SIGNAL_K * math.sqrt(1.0 / g + mvar):
            return float(rho[rows[a]])
    return -1.0


def ring_fit(rho, exc, valid, cnt, noise, rho_max, sharp_rim=False) -> Optional[RingFitResult]:
    rows = np.nonzero(valid & (rho <= rho_max))[0]
    if rows.size < RF_MIN_BINS:
        return None
    end = _rf_signal_end(rows, rho, exc, cnt, noise)
    if end < 0:
        return None
    cap = end + RF_SIGNAL_PAD
    c = _rf_attempt(rows, rho, exc, cnt, noise, rho_max, _rf_basis(rho_max, None, cap))
    if c is None:
        return None
    rim = _rf_rim(rows, rho, exc, cnt, noise)
    if rim is None:
        return c
    if not sharp_rim:
        c.rim_available = rim
        return c
    d = _rf_attempt(rows, rho, exc, cnt, noise, rho_max, _rf_basis(rho_max, rim, cap))
    if d is None:
        c.rim_available = rim
        return c
    d.rim = rim
    return d


# --------------------------------------------------------------------------
# Star fit: Moffat core (optionally elliptical), joint core+aureole scan,
# and a second (aureole) component fitted once the halo has been measured.
# --------------------------------------------------------------------------
SF_Q_MIN, SF_Q_STEPS, SF_Q_REFINE = 0.35, 14, 4
SF_ON_AXIS = 0.02
SF_Q_SECTORS = 8
SF_AUR_MIN_MULT, SF_AUR_MAX_MULT = 2.0, 8.0
SF_AUR_MAX_FRAC = 0.35
SF_AUR_STEPS = 9
SF_AUR_BETAS = (0.7, 0.9, 1.2, 1.6, 2.2)
SF_AUR_MIN_BINS = 8
SF_AUR_GAIN = 0.25
SF_AUR_MAX_A = 0.5
SF_AUR_MIN_SNR = 1.0
SF_AUR_LOOK = 1.0
SF_AUR_CORE_SWING = 2.0
SF_JOINT_BETA_MAX = 7.0


def _moffat(r, alpha, beta):
    return np.power(1.0 + (np.asarray(r, np.float64) / alpha) ** 2, -beta)


def _star_radius_of(star, X, Y):
    """Elliptical distance from the star centre (q = minor/major, phi = major axis)."""
    dx = X - star["x"]
    dy = Y - star["y"]
    q = star.get("q", 1.0) or 1.0
    if q >= 0.9999:
        return np.hypot(dx, dy)
    c, s = math.cos(star.get("phi", 0.0)), math.sin(star.get("phi", 0.0))
    u = dx * c + dy * s
    v = dy * c - dx * s
    return np.sqrt(u * u + v * v / (q * q))


def star_value(star: Optional[dict], X, Y):
    """Moffat core (+ aureole) with a cosine taper to zero at the star's reach."""
    if star is None:
        return np.zeros(np.broadcast(X, Y).shape)
    n = _star_radius_of(star, X, Y)
    v = star["A"] * _moffat(n, star["alpha"], star["beta"])
    if star.get("aurA", 0) > 0:
        v = v + star["aurA"] * _moffat(n, star["aurAlpha"], star["aurBeta"])
    hcut = SF_TAPER * star["reach"]
    t = np.clip((n - hcut) / max(star["reach"] - hcut, 1e-9), 0.0, 1.0)
    v = np.where(n > hcut, v * 0.5 * (1 + np.cos(np.pi * t)), v)
    return np.where(n >= star["reach"], 0.0, v)


def _star_radius_where(star, level):
    def f(r):
        v = star["A"] * _moffat(r, star["alpha"], star["beta"])
        if star.get("aurA", 0) > 0:
            v += star["aurA"] * _moffat(r, star["aurAlpha"], star["aurBeta"])
        return float(v)
    if not (level > 0 and f(0.0) > level):
        return 0.0
    hi = SF_MAX_RADIUS
    if f(hi) >= level:
        return hi
    lo = 0.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if f(mid) >= level:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _read_box(img3, x, y, r):
    H, W, C = img3.shape
    x0 = max(0, int(math.floor(x - r)))
    x1 = min(W, int(math.ceil(x + r)) + 1)
    y0 = max(0, int(math.floor(y - r)))
    y1 = min(H, int(math.ceil(y + r)) + 1)
    if x1 - x0 < 5 or y1 - y0 < 5:
        return None
    sub = img3[y0:y1, x0:x1, :min(3, C)].astype(np.float64)
    return dict(x0=x0, y0=y0, w=x1 - x0, h=y1 - y0, data=sub.mean(axis=2), top=sub.max(axis=2))


def _refine_center(box, x, y, max_shift):
    r = SF_CENTROID_R
    ox, oy = x, y
    data = box["data"]
    for _ in range(SF_CENTROID_IT):
        i0 = max(0, int(math.floor(ox - r)) - box["x0"])
        i1 = min(box["w"], int(math.ceil(ox + r)) - box["x0"] + 1)
        j0 = max(0, int(math.floor(oy - r)) - box["y0"])
        j1 = min(box["h"], int(math.ceil(oy + r)) - box["y0"] + 1)
        if i1 - i0 < 3 or j1 - j0 < 3:
            return None
        sub = data[j0:j1, i0:i1]
        low = sub.min()
        yy, xx = np.mgrid[j0:j1, i0:i1]
        xx = xx + box["x0"]
        yy = yy + box["y0"]
        inside = (xx - ox) ** 2 + (yy - oy) ** 2 <= r * r
        w = np.where(inside, np.maximum(sub - low, 0.0), 0.0)
        s = w.sum()
        if not s > 0:
            return None
        nx, ny = (w * xx).sum() / s, (w * yy).sum() / s
        done = abs(nx - ox) < 0.05 and abs(ny - oy) < 0.05
        ox, oy = nx, ny
        if done:
            break
    cc = _contour_center(box, ox, oy, r)
    if cc is not None:
        ox, oy = cc
    if math.hypot(ox - x, oy - y) > max_shift:
        return None
    return ox, oy


def _contour_center(box, x, y, r):
    """Centroid of the half-maximum contour (flood fill from the brightest
    pixel); None if the contour touches the box edge or is too small."""
    data = box["data"]
    h, w = data.shape
    border = np.concatenate([data[0], data[-1], data[1:-1, 0], data[1:-1, -1]])
    med = float(np.sort(border)[border.size >> 1])
    i0 = max(0, int(math.floor(x - r)) - box["x0"])
    i1 = min(w - 1, int(math.ceil(x + r)) - box["x0"])
    j0 = max(0, int(math.floor(y - r)) - box["y0"])
    j1 = min(h - 1, int(math.ceil(y + r)) - box["y0"])
    if i1 < i0 or j1 < j0:
        return None
    yy, xx = np.mgrid[j0:j1 + 1, i0:i1 + 1]
    inside = (xx + box["x0"] - x) ** 2 + (yy + box["y0"] - y) ** 2 <= r * r
    sub = np.where(inside, data[j0:j1 + 1, i0:i1 + 1], -np.inf)
    k = int(np.argmax(sub))
    peak = float(sub.flat[k])
    if not peak > med:
        return None
    pj, pi = np.unravel_index(k, sub.shape)
    pj += j0
    pi += i0
    level = med + 0.5 * (peak - med)
    lab, _ = ndimage.label(data >= level)
    comp = lab == lab[pj, pi]
    if comp[0, :].any() or comp[-1, :].any() or comp[:, 0].any() or comp[:, -1].any():
        return None
    e = np.where(comp, data - level, 0.0)
    s = e.sum()
    if int(comp.sum()) <= math.pi * r * r or not s > 0:
        return None
    yy, xx = np.mgrid[0:h, 0:w]
    return float((e * (xx + box["x0"])).sum() / s), float((e * (yy + box["y0"])).sum() / s)


def _star_profile(box, values, x, y, radius, geom=None):
    """Radial (or elliptical, ``geom={'q','phi'}``) median profile around the star."""
    if not radius > 0:
        return None
    n = int(min(SF_BINS, max(SF_MIN_BINS, _jround(radius / SF_BIN_PX))))
    bw = radius / n
    q = geom["q"] if (geom is not None and geom.get("q", 0) > 0) else 1.0
    phi = geom["phi"] if geom is not None else 0.0
    c, s = math.cos(phi), math.sin(phi)
    yy, xx = np.mgrid[0:box["h"], 0:box["w"]]
    dx = (xx + box["x0"] - x).ravel()
    dy = (yy + box["y0"] - y).ravel()
    u = dx * c + dy * s
    v = dy * c - dx * s
    d = np.sqrt(u * u + v * v / (q * q))
    k = np.floor(d / bw).astype(np.int64)
    ok = (k >= 0) & (k < n)
    med_v, cnt = _group_median(k[ok], values.ravel()[ok], n)
    med_r, _ = _group_median(k[ok], d[ok], n)
    good = cnt > 0
    if good.sum() < SF_MIN_BINS:
        return None
    first = int(np.argmax(good))
    last = int(n - 1 - np.argmax(good[::-1]))
    if last <= first:
        return None
    rs = np.where(good, med_r, (np.arange(n) + 0.5) * bw)
    return dict(rs=rs, vs=np.where(good, med_v, np.nan), ws=np.sqrt(cnt.astype(np.float64)),
                good=good, bw=bw, first=first, last=last, bins=n)


def _flat_top(prof, height):
    vs, rs = prof["vs"], prof["rs"]
    peak = vs[prof["first"]]
    a = 0.0
    for s in range(prof["first"] + 1, prof["bins"]):
        if not prof["good"][s]:
            continue
        if peak - vs[s] > SF_FLAT_TOL * height:
            break
        a = rs[s]
    return a


def _span_of(prof, thr):
    vs, rs, good = prof["vs"], prof["rs"], prof["good"]
    last = prof["last"]
    for i in range(last, prof["first"] - 1, -1):
        if not good[i]:
            continue
        lo, hi = SF_SPAN_LOOK * rs[i], SF_SPAN_LOOK2 * rs[i]
        seg_r = rs[i + 1:last + 1]
        sel = good[i + 1:last + 1] & (seg_r >= lo) & (seg_r <= hi)
        o = vs[i + 1:last + 1][sel]
        ref = float(np.median(o)) if o.size else vs[last]
        if vs[i] - ref > thr:
            return float(rs[i])
    return 0.0


def _alpha_grid(amax):
    return SF_ALPHA_MIN * (amax / SF_ALPHA_MIN) ** (np.arange(SF_ALPHA_STEPS) / (SF_ALPHA_STEPS - 1))


def _beta_grid():
    return SF_BETA_MIN + (SF_BETA_MAX - SF_BETA_MIN) * np.arange(SF_BETA_STEPS) / (SF_BETA_STEPS - 1)


def _star_scan(prof, rmin, amax):
    """Grid search of a Moffat core + pedestal; amplitude/pedestal by weighted LS."""
    rows = np.nonzero(prof["good"] & (prof["rs"] >= rmin))[0]
    if rows.size < SF_MIN_BINS or not amax > SF_ALPHA_MIN:
        return None
    r = prof["rs"][rows]
    v = prof["vs"][rows]
    w = prof["ws"][rows] ** 2
    best = None
    alphas = _alpha_grid(amax)
    for bi, beta in enumerate(_beta_grid()):
        sh = _moffat(r[None, :], alphas[:, None], beta)               # (alpha, rows)
        a00 = (w * sh * sh).sum(axis=1) * (1 + 1e-9)
        a01 = (w * sh).sum(axis=1)
        a11 = w.sum() * (1 + 1e-9)
        b0 = (w * sh * v).sum(axis=1)
        b1 = (w * v).sum()
        det = a00 * a11 - a01 * a01
        with np.errstate(divide="ignore", invalid="ignore"):
            A = (b0 * a11 - a01 * b1) / det
            P = (a00 * b1 - a01 * b0) / det
        ok = (det > 0) & (A > 0)
        if not ok.any():
            continue
        err = (w * (v - (A[:, None] * sh + P[:, None])) ** 2).sum(axis=1)
        err = np.where(ok, err, np.inf)
        ai = int(np.argmin(err))
        if best is None or err[ai] < best["err"]:
            best = dict(err=float(err[ai]), A=float(A[ai]), P=float(P[ai]), alpha=float(alphas[ai]),
                        beta=float(beta), ai=ai, bi=bi, rows=rows, nA=0.0, nAlpha=0.0, nBeta=0.0)
    return best


def _star_scan_joint(prof, rmin, amax):
    """Core + aureole + pedestal, the aureole searched on its own (alpha, beta) grid."""
    rows = np.nonzero(prof["good"] & (prof["rs"] >= rmin) & (prof["ws"] > 0))[0]
    if rows.size < SF_MIN_BINS + 2:
        return None
    r = prof["rs"][rows]
    y = prof["vs"][rows]
    w = prof["ws"][rows] ** 2
    h_ = w.sum()
    u_ = (w * y).sum()
    c_ = (w * y * y).sum()
    nb = len(SF_AUR_BETAS)
    best = None
    alphas = _alpha_grid(amax)
    betas = _beta_grid()
    for ai, alpha in enumerate(alphas):
        lo = SF_AUR_MIN_MULT * alpha
        hi = SF_AUR_MAX_MULT * alpha
        step = (hi / lo) ** (1.0 / (SF_AUR_STEPS - 1))
        n_alpha = np.repeat(lo * step ** np.arange(SF_AUR_STEPS), nb)
        n_beta = np.tile(np.array(SF_AUR_BETAS), SF_AUR_STEPS)
        D = _moffat(r[None, :], n_alpha[:, None], n_beta[:, None])     # (K, rows)
        p_ = (w * D).sum(axis=1)
        m_ = (w * D * D).sum(axis=1)
        g_ = (w * D * y).sum(axis=1)
        for bi, beta in enumerate(betas):
            sh = _moffat(r, alpha, beta)
            R_ = (w * sh).sum()
            T_ = (w * sh * sh).sum()
            P_ = (w * sh * y).sum()
            f_ = (w * sh * D).sum(axis=1)
            K = D.shape[0]
            M = np.empty((K, 3, 3))
            M[:, 0, 0] = T_ * (1 + 1e-9)
            M[:, 0, 1] = M[:, 1, 0] = f_
            M[:, 0, 2] = M[:, 2, 0] = R_
            M[:, 1, 1] = m_ * (1 + 1e-9)
            M[:, 1, 2] = M[:, 2, 1] = p_
            M[:, 2, 2] = h_ * (1 + 1e-9)
            rhs = np.stack([np.full(K, P_), g_, np.full(K, u_)], axis=1)
            try:
                sol = np.linalg.solve(M, rhs[..., None])[..., 0]
            except np.linalg.LinAlgError:
                continue
            F, Yc, B = sol[:, 0], sol[:, 1], sol[:, 2]
            ok = (F > 0) & (Yc > 0)
            if not ok.any():
                continue
            err = (c_ - 2 * (F * P_ + Yc * g_ + B * u_) + F * F * T_ + Yc * Yc * m_ + B * B * h_
                   + 2 * (F * Yc * f_ + F * B * R_ + Yc * B * p_))
            err = np.where(ok, err, np.inf)
            k = int(np.argmin(err))
            if best is None or err[k] < best["err"]:
                best = dict(err=float(err[k]), A=float(F[k]), P=float(B[k]), alpha=float(alpha), beta=float(beta),
                            ai=ai, bi=bi, rows=rows, nA=float(Yc[k]), nAlpha=float(n_alpha[k]),
                            nBeta=float(n_beta[k]))
    return best


def _star_ruler(box, x, y, rin, rout, bins, phi):
    """Pixels of the fit annulus, grouped in (ring, 8 sectors) cells, in the
    frame of the field direction ``phi`` - used to score axis ratios."""
    ns = SF_Q_SECTORS
    bw = rout / bins
    c, s = math.cos(phi), math.sin(phi)
    i0 = max(0, int(math.floor(x - rout)) - box["x0"])
    i1 = min(box["w"], int(math.ceil(x + rout)) - box["x0"] + 1)
    j0 = max(0, int(math.floor(y - rout)) - box["y0"])
    j1 = min(box["h"], int(math.ceil(y + rout)) - box["y0"] + 1)
    yy, xx = np.mgrid[j0:j1, i0:i1]
    dx = (xx + box["x0"] - x).ravel().astype(np.float64)
    dy = (yy + box["y0"] - y).ravel().astype(np.float64)
    d = np.hypot(dx, dy)
    k = np.floor(d / bw).astype(np.int64)
    ok = (d >= rin) & (d < rout) & (k < bins)
    u = dx * c + dy * s
    v = dy * c - dx * s
    ang = np.arctan2(v, u) + math.pi * (1 + 1 / ns)
    ang = np.where(ang >= 2 * math.pi, ang - 2 * math.pi, ang)
    sec = np.minimum(np.floor(ang * ns / (2 * math.pi)).astype(np.int64), ns - 1)
    flat = (yy * box["w"] + xx).ravel()
    return dict(k=flat[ok], cell=(k * ns + sec)[ok], uu=(u * u)[ok], vv=(v * v)[ok], cells=bins * ns)


def _star_score(ruler, box, fit, q):
    q = q if q > 0 else 1.0
    n = np.sqrt(ruler["uu"] + ruler["vv"] / (q * q))
    model = fit["A"] * _moffat(n, fit["alpha"], fit["beta"]) + fit["P"]
    if fit.get("nA", 0) > 0:
        model = model + fit["nA"] * _moffat(n, fit["nAlpha"], fit["nBeta"])
    res = box["data"].ravel()[ruler["k"]] - model
    med, cnt = _group_median(ruler["cell"], res, ruler["cells"])
    return float((cnt * med * med).sum())


def star_fit(img3, x, y, halo_size, noise, report: Optional[dict] = None, min_reach=0.0):
    """Fit the star at (x, y): Moffat core with pedestal on its radial profile
    (saturated core left out), elliptical when the star sits off the optical
    axis, with a joint core+aureole scan when the plain fit runs into the edge
    of its search range. Returns a dict or None (``report['reason']`` says why)."""
    rep = report if report is not None else {}
    rep.update(reason=None, source_detected=False, x=None, y=None, height=0.0, visible_radius=0.0,
               measured_radius=0.0, saturated_to=0.0, alpha=None, beta=None, residual=None, q=1.0, phi=0.0)

    def fail(reason):
        rep["reason"] = reason
        return None

    noise = noise if noise > 0 else 1e-8
    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(halo_size)):
        return fail("invalid-input")
    min_reach = min_reach if (min_reach and min_reach > 0 and math.isfinite(min_reach)) else 0.0
    H, W = img3.shape[:2]

    def field_angle(px, py):
        a, b = px - 0.5 * W, py - 0.5 * H
        return math.atan2(b, a) if a * a + b * b > 0 else 0.0

    def off_axis(px, py):
        return math.hypot(px - 0.5 * W, py - 0.5 * H) > SF_ON_AXIS * max(W, H)

    cap = max(2 * SF_MIN_SPAN_PX, min(SF_MAX_RADIUS, SF_HALO_CAP * halo_size))
    look_max = cap + 8
    look = min(SF_START_RADIUS, look_max)
    box = centre = prof = scan = None
    height = span = meas = sat = core = 0.0
    fit_span = 0.0
    sat_done = False
    amax = 0.0
    geom = dict(q=1.0, phi=0.0)
    it = 0
    while True:
        last = look >= look_max or it >= SF_GROW_STEPS
        scan = None
        box = _read_box(img3, x, y, look + 2)
        if box is None:
            return fail("image-edge")
        centre = _refine_center(box, x, y, max(SF_MAX_SHIFT, min_reach))
        if centre is None:
            return fail("centroid-shift")
        rep["x"], rep["y"] = centre
        geom = dict(q=1.0, phi=field_angle(*centre))
        rep["q"], rep["phi"] = geom["q"], geom["phi"]
        prof = _star_profile(box, box["data"], centre[0], centre[1], look, geom)
        if prof is not None:
            height = float(prof["vs"][prof["first"]] - prof["vs"][prof["last"]])
            if height >= SF_MIN_SNR * noise:
                span = _span_of(prof, max(SF_SPAN_NOISE * noise, SF_SPAN_FRAC * height))
                meas = max(meas, _span_of(prof, SF_SPAN_NOISE * noise))
                rep.update(source_detected=True, height=height,
                           visible_radius=max(rep["visible_radius"], span), measured_radius=meas)
                if not sat_done:
                    tp = _star_profile(box, box["top"], centre[0], centre[1], look, geom) or prof
                    sat = _flat_top(tp, height)
                    core = sat + prof["bw"] if sat > 0 else 0.0
                    sat_done = True
                    rep["saturated_to"] = sat
                amax = SF_ALPHA_FRAC * look
                if amax > SF_ALPHA_MIN:
                    scan = _star_scan(prof, core, amax)
        if scan is not None:
            fit_span = max(SF_MIN_SPAN_PX, SF_SPAN_MULT * span)
            if fit_span <= 0.8 * look or last:
                break
        elif last:
            if prof is None:
                return fail("no-profile")
            if height < SF_MIN_SNR * noise:
                return fail("no-compact-source")
            return fail("no-fit")
        look = min(look_max, 2 * look)
        it += 1

    F = min(look, cap, fit_span)
    if F <= core:
        return fail("fit-span")

    def at_bound(b):
        return (b["ai"] == 0 or b["ai"] >= SF_ALPHA_STEPS - 1 or b["bi"] == 0
                or (b["nA"] > 0 and b["beta"] > SF_JOINT_BETA_MAX))

    bins = int(min(SF_BINS, max(SF_MIN_BINS, _jround(F / SF_BIN_PX))))
    ruler = _star_ruler(box, centre[0], centre[1], core, F, bins, geom["phi"])
    state = dict(prof=None, scan=None, score=math.inf, geom=geom)
    scanner = [_star_scan]

    def try_q(q):
        if not q > 0:
            return
        q = min(q, 1.0)
        g = dict(q=q, phi=geom["phi"])
        pr = _star_profile(box, box["data"], centre[0], centre[1], F, g)
        if pr is None:
            return
        sc = scanner[0](pr, core, amax)
        if sc is None:
            return
        score = _star_score(ruler, box, sc, q)
        if state["scan"] is None or score < state["score"]:
            state.update(prof=pr, scan=sc, score=score, geom=g)

    def search():
        if min_reach > 0 and off_axis(*centre):
            stp = (1 - SF_Q_MIN) / (SF_Q_STEPS - 1)
            for e in range(SF_Q_STEPS):
                try_q(SF_Q_MIN + stp * e)
            if state["scan"] is not None and state["geom"]["q"] <= 1 - 1.5 * stp:
                q0 = state["geom"]["q"]
                for e in range(1, SF_Q_REFINE):
                    try_q(q0 - stp * e / SF_Q_REFINE)
                    try_q(q0 + stp * e / SF_Q_REFINE)
        else:
            pr = _star_profile(box, box["data"], centre[0], centre[1], F, geom)
            state["prof"] = pr
            state["scan"] = scanner[0](pr, core, amax) if pr is not None else None
            state["geom"] = geom

    search()
    if state["scan"] is not None and at_bound(state["scan"]):
        saved = dict(state)
        state.update(prof=None, scan=None, score=math.inf, geom=geom)
        scanner[0] = _star_scan_joint
        search()
        if state["scan"] is None or at_bound(state["scan"]):
            state.update(saved)
    rep["joint"] = state["scan"] is not None and state["scan"]["nA"] > 0
    if state["prof"] is not None and state["scan"] is not None:
        prof, scan = state["prof"], state["scan"]
    geom = state["geom"]
    rep["q"], rep["phi"] = geom["q"], geom["phi"]
    rep["alpha"], rep["beta"] = scan["alpha"], scan["beta"]
    if scan["ai"] == 0 or scan["ai"] >= SF_ALPHA_STEPS - 1:
        return fail("alpha-bound")
    if scan["bi"] == 0:
        return fail("beta-floor")
    if scan["A"] < SF_MIN_SNR * noise:
        return fail("low-amplitude")
    rows = scan["rows"]
    r0 = prof["rs"][rows[0]]
    if scan["A"] * _moffat(r0, scan["alpha"], scan["beta"]) > (SF_CORE_MAX_SAT if sat > 0 else SF_CORE_MAX) * height:
        return fail("core-claim")
    model = scan["A"] * _moffat(prof["rs"][rows], scan["alpha"], scan["beta"]) + scan["P"]
    resid = float(np.sqrt(np.mean((prof["vs"][rows] - model) ** 2))) if rows.size else math.inf
    rep["residual"] = resid / height
    if resid > SF_MAX_RESIDUAL * height:
        return fail("large-residual")

    def radius_at(level):
        if not level > 0 or scan["A"] <= level:
            return 0.0
        e = (scan["A"] / level) ** (1.0 / scan["beta"]) - 1.0
        return scan["alpha"] * math.sqrt(e) if e > 0 else 0.0

    reach = min(SF_REACH_SPAN * max(F, meas), radius_at(SF_FLOOR_NOISE * noise))
    if min_reach > 0:
        reach = max(reach, min_reach)
    reach = min(reach, SF_MAX_RADIUS)
    if not reach > 0:
        return fail("unbounded-reach")
    blind = min(reach, max(sat, radius_at(SF_TRUST_NOISE * noise)))
    return dict(x=centre[0], y=centre[1], A=scan["A"], alpha=scan["alpha"], beta=scan["beta"],
                aurA=0.0, aurAlpha=0.0, aurBeta=0.0, q=geom["q"], phi=geom["phi"], reach=reach,
                blind=blind, saturated_to=sat, fit_to=F, looked_at=look, measured_radius=meas,
                height=height, noise=noise, residual=resid / height)


def star_aureole(img3, star, background, noise, look):
    """Refit the star as core + aureole on the light left once the measured
    halo (``background(x, y)``: plane + halo profile) is taken away."""
    if star is None or not look > 0:
        return None
    look = min(look, SF_MAX_RADIUS)
    rin = max(star["blind"], star["saturated_to"])
    if not (look > 1.5 * rin and look > 3 * star["alpha"]):
        return None
    box = _read_box(img3, star["x"], star["y"], look)
    if box is None:
        return None
    yy, xx = np.mgrid[box["y0"]:box["y0"] + box["h"], box["x0"]:box["x0"] + box["w"]].astype(np.float64)
    resid = box["data"] - background(xx, yy)
    prof = _star_profile(box, resid, star["x"], star["y"], look, dict(q=star["q"], phi=star["phi"]))
    if prof is None:
        return None
    rows = [t for t in range(prof["first"], prof["last"] + 1) if prof["good"][t] and prof["rs"][t] >= rin]
    if len(rows) < SF_AUR_MIN_BINS:
        return None
    rows = np.array(rows)
    r = prof["rs"][rows]
    u = prof["vs"][rows]
    c = _moffat(r, star["alpha"], star["beta"])
    n = rows.size
    # core-only reference fit (gain + pedestal)
    det = (c * c).sum() * n - c.sum() ** 2
    if not abs(det) > 1e-30:
        return None
    g = ((c * u).sum() * n - c.sum() * u.sum()) / det
    p0 = (u.sum() - g * c.sum()) / n
    if not g > 0:
        return None
    rms0 = math.sqrt(((u - g * c - p0) ** 2).mean())
    lo = SF_AUR_MIN_MULT * star["alpha"]
    hi = min(SF_AUR_MAX_FRAC * look, max(SF_AUR_MAX_MULT * star["alpha"], star["measured_radius"]))
    if not hi > lo:
        return None
    step = (hi / lo) ** (1.0 / (SF_AUR_STEPS - 1))
    best = None
    for ai in range(SF_AUR_STEPS):
        aa = lo * step ** ai
        for bi, bb in enumerate(SF_AUR_BETAS):
            m = _moffat(r, aa, bb)
            M = np.array([[(c * c).sum(), (c * m).sum(), c.sum()],
                          [(c * m).sum(), (m * m).sum(), m.sum()],
                          [c.sum(), m.sum(), float(n)]])
            rhs = np.array([(c * u).sum(), (m * u).sum(), u.sum()])
            if not abs(np.linalg.det(M)) > 1e-40:
                continue
            try:
                core_a, aur_a, ped = np.linalg.solve(M, rhs)
            except np.linalg.LinAlgError:
                continue
            if not (aur_a > 0 and core_a > 0 and math.isfinite(aur_a) and math.isfinite(core_a)):
                continue
            rms = math.sqrt(((u - core_a * c - aur_a * m - ped) ** 2).mean())
            if best is None or rms < best["rms"]:
                best = dict(A=aur_a, core=core_a, alpha=aa, beta=bb, ai=ai, bi=bi, rms=rms)
    if best is None:
        return None
    if best["ai"] == 0 or best["ai"] == SF_AUR_STEPS - 1 or best["bi"] == 0:
        return None
    if not best["rms"] < (1 - SF_AUR_GAIN) * rms0:
        return None
    if best["A"] > SF_AUR_MAX_A * best["core"]:
        return None
    if not best["A"] * _moffat(rin, best["alpha"], best["beta"]) > SF_AUR_MIN_SNR * noise:
        return None
    if not (star["A"] / SF_AUR_CORE_SWING < best["core"] < star["A"] * SF_AUR_CORE_SWING):
        return None
    out = dict(star)
    out.update(A=best["core"], aurA=best["A"], aurAlpha=best["alpha"], aurBeta=best["beta"],
               aurFrom=rin, aurTo=look)
    reach = _star_radius_where(out, SF_FLOOR_NOISE * noise)
    out["reach"] = min(SF_MAX_RADIUS, max(min(reach, look), star["reach"]))
    out["blind"] = min(out["reach"], max(star["saturated_to"], star["blind"],
                                         _star_radius_where(out, SF_TRUST_NOISE * noise)))
    return out


def _channel_amplitudes(img3, star):
    C = min(3, img3.shape[2])
    if star is None or C < 2:
        return None
    r = min(star["reach"], max(SF_MIN_SPAN_PX, SF_AMP_SPAN * star["blind"]))
    H, W, _ = img3.shape
    x0 = max(0, int(math.floor(star["x"] - r - 2)))
    x1 = min(W, int(math.ceil(star["x"] + r + 2)) + 1)
    y0 = max(0, int(math.floor(star["y"] - r - 2)))
    y1 = min(H, int(math.ceil(star["y"] + r + 2)) + 1)
    if x1 - x0 < 5 or y1 - y0 < 5:
        return None
    yy, xx = np.mgrid[y0:y1, x0:x1]
    m = star_value(star, xx, yy)
    ok = m > 0
    n = int(ok.sum())
    if n < 24:
        return None
    mv = m[ok]
    out = []
    for c in range(C):
        p = img3[y0:y1, x0:x1, c][ok].astype(np.float64)
        sxx = (mv * mv).sum()
        det = sxx * n - mv.sum() ** 2
        if not abs(det) > 1e-12 * max(1.0, sxx * n):
            return None
        out.append(max(0.0, min(4.0, ((mv * p).sum() * n - mv.sum() * p.sum()) / det)))
    return np.array(out)


# --------------------------------------------------------------------------
# Radial profile measurement
# --------------------------------------------------------------------------
@dataclass
class HaloProfile:
    rho: np.ndarray
    excess: np.ndarray
    valid: np.ndarray
    count: np.ndarray
    excess_sect: np.ndarray       # (sectors, bins)
    valid_sect: np.ndarray
    peak: float
    fit: Optional[RingFitResult]
    star: Optional[dict]
    star_exclusion: Optional[dict]
    star_report: dict
    wing: Optional[dict]
    background: float
    noise: float
    bin_width: float
    rho_max: float
    semi_axis: float
    samples: int
    chan_excess: Optional[np.ndarray]   # (n_samples, C)
    sample_rho: np.ndarray
    sample_theta: np.ndarray
    sample_x: np.ndarray
    sample_y: np.ndarray
    tail_excess: float = 0.0
    tail_rho: float = 0.0
    star_like: bool = False
    star_like_ratio: float = 0.0
    star_like_from: float = 0.0
    star_like_to: float = 0.0
    star_lean: float = 0.0
    star_leaning: bool = False
    star_centred: bool = False
    skirt: Optional[dict] = None
    frame: Optional[dict] = None


def _interp_bins(excess, valid, bw, rho, rho_max):
    """Linear interpolation of a binned profile at sample rho (0 outside)."""
    n = excess.size
    t = rho / bw - 0.5
    e = np.floor(t).astype(np.int64)
    fr = t - e
    ev = np.where(valid, excess, 0.0)
    def at(i):
        ii = np.clip(i, 0, n - 1)
        return np.where((i >= 0) & (i < n) & valid[ii], ev[ii], np.nan)
    s = at(e)
    o = at(e + 1)
    s = np.where(np.isnan(s), 0.0, s)
    o = np.where(np.isnan(o), s, o)
    s = np.where(e < 0, o, s)
    out = s + (o - s) * fr
    return np.where(rho < rho_max, out, 0.0)


def _wing_value(at, vals, d):
    d = np.asarray(d, np.float64)
    out = np.interp(d, at, vals, left=vals[0], right=0.0)
    return np.where(d >= at[-1], 0.0, out)


def _wing_fade(w, d):
    ff, ft = w.get("fade_from"), w.get("fade_to")
    if ft is None or not ft > ff:
        return np.ones_like(np.asarray(d, np.float64))
    t = np.clip((d - ff) / (ft - ff), 0.0, 1.0)
    return 0.5 * (1 - np.cos(np.pi * t))


def wing_at(w, X, Y):
    if w is None:
        return 0.0
    d = np.hypot(X - w["x"], Y - w["y"])
    return _wing_value(w["at"], w["values"], d) * _wing_fade(w, d)


def _low_slope(w):
    k = min(3, len(w["at"]))
    at = np.asarray(w["at"][:k])
    lo = np.asarray(w["low"][:k])
    ok = (lo > 0) & (at > 0)
    if ok.sum() < 2:
        return 0.0
    x = np.log(at[ok])
    y = np.log(lo[ok])
    n = x.size
    det = n * (x * x).sum() - x.sum() ** 2
    if not abs(det) > 1e-12:
        return 0.0
    sl = -(n * (x * y).sum() - x.sum() * y.sum()) / det
    return float(max(0.0, min(GLOW_SLOPE_MAX, sl)))


def _star_like_of(rho, exc, valid, noise, from_rho):
    res = dict(star_like=False, ratio=0.0, index=0.0, from_rho=0.0, to_rho=0.0)
    n = rho.size
    first = -1
    r = -1
    l = -1
    cnt = 0
    for u in range(n):
        if valid[u] and rho[u] <= STAR_LIKE_OUT:
            if first < 0:
                first = u
            if rho[u] >= from_rho:
                if r < 0:
                    r = u
                l = u
                cnt += 1
    if r < 0 or cnt < STAR_LIKE_SPAN:
        return res
    res["from_rho"], res["to_rho"] = float(rho[r]), float(rho[l])
    if not exc[r] > 2 * noise or not exc[l] > STAR_LIKE_FLOOR * noise:
        return res
    for u in range(first, l):
        if valid[u] and valid[u + 1] and exc[u + 1] > exc[u] + noise:
            return res
    res["ratio"] = float(exc[r] / exc[l])
    res["index"] = math.log(res["ratio"]) / math.log(res["to_rho"] / res["from_rho"])
    res["star_like"] = res["index"] > STAR_LIKE_INDEX
    return res


def frame_of(fr, u, v):
    """(rho, theta) in a frame whose inner rings are centred on the star and
    blend back to the ellipse's own centre between rho_in and rho_out."""
    u = np.asarray(u, np.float64)
    v = np.asarray(v, np.float64)
    s = np.hypot(u, v)
    if fr is None:
        return s, np.arctan2(v, u)
    t = np.clip((s - fr["rho_in"]) / max(fr["rho_out"] - fr["rho_in"], 1e-12), 0.0, 1.0)
    o = np.where(s <= fr["rho_in"], 0.0, 0.5 * (1 - np.cos(np.pi * t)))
    inner = s < fr["rho_out"]
    uu = np.where(inner, u - (1 - o) * fr["su"], u)
    vv = np.where(inner, v - (1 - o) * fr["sv"], v)
    return np.hypot(uu, vv), np.arctan2(vv, uu)


def measure(img, sel: HaloSelection, rho_max=None, ring_fit_on=True, star_model=True,
            star_radius=0.0, sharp_rim=False) -> Optional[HaloProfile]:
    """Measure the halo's radial profile under the selection."""
    if not sel.is_defined():
        return None
    img3 = as3d(img)
    H, W, C = img3.shape
    nch = min(3, C)
    r = rho_max if (rho_max is not None and rho_max > 0) else RHO_MAX
    nb = max(24, _jround(BINS * r / RHO_MAX))
    ann_in = r * ANN_IN / ANN_OUT
    a, b = sel.semi_x(), sel.semi_y()
    if a < 2 or b < 2:
        return None
    cx, cy = sel.center_x(), sel.center_y()
    hx = sel.extent_x() * r
    hy = sel.extent_y() * r
    x0 = max(0, int(math.floor(cx - hx)))
    x1 = min(W, int(math.ceil(cx + hx)))
    y0 = max(0, int(math.floor(cy - hy)))
    y1 = min(H, int(math.ceil(cy + hy)))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    tw, th = x1 - x0, y1 - y0
    step = 1
    while math.ceil(tw / step) * math.ceil(th / step) > MAX_SAMPLES:
        step += 1
    xs = np.minimum(x0 + np.arange(math.ceil(tw / step)) * step, x1 - 1)
    ys = np.minimum(y0 + np.arange(math.ceil(th / step)) * step, y1 - 1)
    sub = img3[np.ix_(ys, xs, np.arange(nch))].astype(np.float64)
    XX, YY = np.meshgrid(xs.astype(np.float64), ys.astype(np.float64))
    X = XX.ravel()
    Y = YY.ravel()
    chans = sub.reshape(-1, nch)
    lum = chans.mean(axis=1)
    rho, theta = sel.elliptic(X, Y)
    ann = np.nonzero((rho >= ann_in) & (rho <= r))[0]
    if ann.size < 100:
        return None
    ann_t = _thin(ann, MAX_FIT_PTS)
    plane = fit_plane(X[ann_t], Y[ann_t], lum[ann_t], cx, cy)
    if plane is None:
        return None
    chan_exc = None
    if nch > 1:
        chan_exc = np.empty_like(chans)
        for c in range(nch):
            pc = fit_plane(X[ann_t], Y[ann_t], chans[ann_t, c], cx, cy)
            if pc is None:
                chan_exc = None
                break
            chan_exc[:, c] = chans[:, c] - pc(X, Y)
    noise = plane.noise if plane.noise > 0 else 1e-8
    report: dict = {}
    star = None
    excl = None
    if star_model:
        star = star_fit(img3, sel.star_x(), sel.star_y(), min(a, b), noise, report, star_radius)
        if star is None:
            off = math.hypot(sel.star_off_x, sel.star_off_y) >= 0.05
            det = bool(report.get("source_detected")) and report.get("x") is not None
            if off and det and star_radius > 0:
                rad = max(3 * star_radius, SF_START_RADIUS, SF_REACH_SPAN * report["visible_radius"],
                          report["saturated_to"] + star_radius)
                rad = min(rad, 0.75 * min(a, b), SF_MAX_RADIUS)
                if rad >= 2:
                    excl = dict(x=report["x"], y=report["y"], radius=rad, reason=report.get("reason"))
    base = plane(X, Y)
    Cv = lum.copy()
    u_s, v_s = sel.elliptic_uv(X, Y)
    bw = r / nb
    Q = 2 * math.pi / SECTORS
    rho_c = (np.arange(nb) + 0.5) * bw
    emin = min(a, b)

    def frame_for(st_):
        """Recentre the inner rings on a star that sits slightly off the centre."""
        dx, dy = st_["x"] - cx, st_["y"] - cy
        sh = math.hypot(dx, dy)
        if not (sh > 0 and sh < FRAME_MAX_SHIFT * bw * emin):
            return None
        rin = min(FRAME_IN_MAX, FRAME_IN_MULT * st_["reach"] / emin)
        rout = min(1.0, max(FRAME_OUT_MULT * st_["reach"] / emin, rin + FRAME_RAMP_SHIFTS * sh / emin))
        c_, s_ = math.cos(sel.phi), math.sin(sel.phi)
        return dict(su=(dx * c_ + dy * s_) / a, sv=(dy * c_ - dx * s_) / b, rho_in=rin, rho_out=rout, shift=sh)

    def apply_frame(fr):
        nonlocal rho, theta
        rho, theta = frame_of(fr, u_s, v_s)

    def swap_star(old, new):
        d = (star_value(new, X, Y) if new is not None else 0.0) - (star_value(old, X, Y) if old is not None else 0.0)
        Cv[:] = Cv - d

    def bin_profile(src_, blind_, geom_):
        keep = np.ones(X.size, dtype=bool)
        if blind_ > 0 and src_ is not None:
            dx = X - src_["x"]
            dy = Y - src_["y"]
            d2 = dx * dx + dy * dy
            if geom_ is not None and geom_.get("q", 1.0) < 0.9999:
                c_, s_ = math.cos(geom_["phi"]), math.sin(geom_["phi"])
                uu = dx * c_ + dy * s_
                vv = dy * c_ - dx * s_
                d2 = uu * uu + vv * vv / (geom_["q"] ** 2)
            keep = d2 >= blind_ * blind_
        bi_all = np.floor(rho / bw).astype(np.int64)
        si_all = np.minimum(np.floor((theta + math.pi) / Q).astype(np.int64), SECTORS - 1)
        binned = keep & (bi_all >= 0) & (bi_all < nb)
        val = Cv - base
        med, cnt = _group_median(bi_all[binned], val[binned], nb)
        valid = cnt >= MIN_CELL
        exc = np.where(valid, med, 0.0)
        med2, cnt2 = _group_median(bi_all[binned] * SECTORS + si_all[binned], val[binned], nb * SECTORS)
        vs = (cnt2 >= MIN_CELL).reshape(nb, SECTORS).T.copy()
        es = np.where(vs, med2.reshape(nb, SECTORS).T, 0.0)
        fit = ring_fit(rho_c, exc, valid, cnt, noise, r, sharp_rim) if ring_fit_on else None
        off = fit.offset if fit is not None else 0.0
        if off != 0:
            exc = exc - off
            es = es - off
        pk = float(max(0.0, exc[valid].max())) if valid.any() else 0.0
        return dict(excess=exc, valid=valid, count=cnt, es=es, vs=vs, fit=fit, offset=off, peak=pk)

    frame = frame_for(star) if (star_model and star is not None) else None
    if frame is not None:
        apply_frame(frame)
    src = star if star is not None else excl
    blind = star["blind"] if star is not None else (excl["radius"] if excl is not None else 0.0)
    swap_star(None, star)
    nt = bin_profile(src, blind, star)

    # -- one round of aureole: refit the star on the light left once the halo
    #    just measured (and the background plane) are taken away
    if star_model and star is not None:
        first = star
        prof_now = nt
        fr_now = frame

        def under_star(xx, yy):
            uu, vv = sel.elliptic_uv(xx, yy)
            rr = frame_of(fr_now, uu, vv)[0] if fr_now is not None else np.hypot(uu, vv)
            return plane(xx, yy) + _interp_bins(prof_now["excess"], prof_now["valid"], bw, rr, r)

        look = min(SF_MAX_RADIUS, SF_AUR_LOOK * emin, r * emin)
        aur = star_aureole(img3, first, under_star, noise, look)
        if aur is not None:
            swap_star(star, aur)
            star = aur
            src = star
            blind = star["blind"]
            if frame is not None:
                frame = frame_for(star)
                if frame is not None:
                    apply_frame(frame)
            nt = bin_profile(src, blind, star)

    # -- the star's own glow measured in rings about the star (off-centre stars)
    wing = None
    if star_model and src is not None:
        bw_px = bw * min(a, b)
        shift = math.hypot(src["x"] - cx, src["y"] - cy)
        s_lim = r * min(a, b) - shift
        rings = [max(blind, float(step))]
        while rings[-1] < s_lim:
            t = rings[-1]
            rings.append(t + max(step, (WING_STEP - 1) * t))
        n = len(rings) - 1
        if shift >= WING_MIN_SHIFT * bw_px and n >= 8:
            rings_a = np.array(rings)
            dist = np.hypot(X - src["x"], Y - src["y"])
            inside = (dist * dist >= blind * blind) & (dist >= rings_a[0]) & (dist < rings_a[n])
            ring_idx = np.full(X.size, -1, dtype=np.int64)
            ring_idx[inside] = np.clip(np.searchsorted(rings_a, dist[inside], side="right") - 1, 0, n - 1)
            ang = np.arctan2(Y - src["y"], X - src["x"]) + math.pi
            sec8 = np.minimum(np.floor(ang * WING_SECTORS / (2 * math.pi)).astype(np.int64), WING_SECTORS - 1)
            ri = ring_idx[inside]
            med_d, cnt_d = _group_median(ri, dist[inside], n)
            at = np.where(cnt_d > 0, med_d, 0.5 * (rings_a[:-1] + rings_a[1:]))
            mc, cc = _group_median(ri * WING_SECTORS + sec8[inside], (Cv - base)[inside], n * WING_SECTORS)
            mc = np.where(cc >= MIN_CELL, mc, np.inf).reshape(n, WING_SECTORS)
            cap_r = mc.min(axis=1)
            f = np.zeros(n)
            dsub = np.zeros(X.size)
            for _ in range(WING_ROUNDS):
                halo_at = _interp_bins(nt["excess"], nt["valid"], bw, rho, r)
                resid = Cv + dsub - base - nt["offset"] - halo_at
                mr, cr = _group_median(ri, resid[inside], n)
                vals = [None] * n
                firstv = -1
                for e in range(n):
                    if cr[e] >= MIN_CELL:
                        vals[e] = max(0.0, min(mr[e], cap_r[e] - nt["offset"]))
                        if firstv < 0:
                            firstv = e
                if firstv < 0:
                    break
                for t in range(n):
                    if t <= firstv:
                        vals[t] = vals[firstv]
                    elif vals[t] is None or vals[t] > vals[t - 1]:
                        vals[t] = vals[t - 1]
                vals = np.array(vals, dtype=np.float64)
                s0 = rings_a[0] + TAIL_TAPER * (rings_a[n] - rings_a[0])
                tt = np.clip((at - s0) / max(rings_a[n] - s0, 1e-9), 0.0, 1.0)
                vals = np.where(at > s0, vals * 0.5 * (1 + np.cos(np.pi * tt)), vals)
                change = float(np.max(np.abs(vals - f)))
                f = vals
                wv = _wing_value(at, f, dist)
                Cv -= wv - dsub
                dsub = wv
                nt = bin_profile(src, blind, star)
                if change < WING_SETTLE * noise:
                    break
            if (f > noise).any():
                halo_at = _interp_bins(nt["excess"], nt["valid"], bw, rho, r)
                resid = Cv + dsub - base - nt["offset"] - halo_at
                ns = 2 * WING_SECTORS
                sec16 = np.minimum(np.floor(ang * ns / (2 * math.pi)).astype(np.int64), ns - 1)
                ml, cl = _group_median(ri * ns + sec16[inside], resid[inside], n * ns)
                ml = np.where(cl >= MIN_CELL, ml, np.inf).reshape(n, ns).min(axis=1)
                low = np.where(np.isfinite(ml), np.maximum(0.0, np.minimum(f, ml)), 0.0)
                wing = dict(x=src["x"], y=src["y"], at=at, values=f, low=low, shift=shift,
                            reach=float(rings_a[n]), fade_from=blind, fade_to=WING_FADE_IN * blind)
                wing["low_slope"] = _low_slope(wing)
            elif np.any(dsub != 0):
                Cv += dsub
                nt = bin_profile(src, blind, star)

    if star is not None and chan_exc is not None:
        amps = _channel_amplitudes(img3, star)
        if amps is not None:
            sv = star_value(star, X, Y)
            chan_exc -= amps[None, :nch] * sv[:, None]

    exc, valid = nt["excess"], nt["valid"]
    tail_rho = TAIL_TAPER * r
    tsel = valid & (rho_c >= tail_rho)
    tail_excess = float(np.median(exc[tsel])) if tsel.any() else 0.0
    from_rho = AZ_FIT_MIN
    if star is not None and star["reach"] > 0:
        from_rho = STAR_LIKE_FROM * (math.hypot(sel.star_x() - cx, sel.star_y() - cy) + star["reach"]) / min(a, b)
    sl = _star_like_of(rho_c, exc, valid, noise, from_rho)

    # -- does the measurement lean toward the star?
    lean = 0.0
    leaning = False
    c_, s_ = math.cos(sel.phi), math.sin(sel.phi)
    dx, dy = sel.star_x() - cx, sel.star_y() - cy
    su, sv_ = (dx * c_ + dy * s_) / a, (dy * c_ - dx * s_) / b
    so = math.hypot(su, sv_)
    if so >= LEAN_MIN_RHO:
        sang = math.atan2(sv_, su)
        near, far = [], []
        for k in range(SECTORS):
            ctr = -math.pi + (k + 0.5) * Q
            dd = abs(ctr - sang) % (2 * math.pi)
            if dd > math.pi:
                dd = 2 * math.pi - dd
            on, opp = dd < LEAN_WEDGE, dd > math.pi - LEAN_WEDGE
            if not (on or opp):
                continue
            m = nt["vs"][k] & (rho_c >= 0.5 * so) & (rho_c <= 1.5 * so) & (rho_c <= 1)
            if wing is not None:
                px = cx + a * rho_c * math.cos(ctr) * c_ - b * rho_c * math.sin(ctr) * s_
                py = cy + a * rho_c * math.cos(ctr) * s_ + b * rho_c * math.sin(ctr) * c_
                lim = wing["fade_to"] + bw * max(a, b)
                m &= (px - wing["x"]) ** 2 + (py - wing["y"]) ** 2 >= lim * lim
            (near if on else far).extend(nt["es"][k][m].tolist())
        if len(near) >= MIN_CELL and len(far) >= MIN_CELL:
            mn, mf = _median(near), _median(far)
            lean = (mn - mf) / max(abs(mf), noise)
            leaning = (mn - mf > 2 * noise) and lean > LEAN_RATIO
    sx = star["x"] if star is not None else sel.star_x()
    sy = star["y"] if star is not None else sel.star_y()
    centred = math.hypot(sx - cx, sy - cy) < 0.05 * min(a, b)

    prof = HaloProfile(
        rho=rho_c, excess=exc, valid=valid, count=nt["count"], excess_sect=nt["es"],
        valid_sect=nt["vs"], peak=nt["peak"], fit=nt["fit"], star=star, star_exclusion=excl,
        star_report=report, wing=wing, background=float(plane(cx, cy) + nt["offset"]),
        noise=noise, bin_width=bw, rho_max=r, semi_axis=a, samples=int(X.size),
        chan_excess=chan_exc, sample_rho=rho, sample_theta=theta, sample_x=X, sample_y=Y,
        tail_excess=tail_excess, tail_rho=tail_rho, star_like=sl["star_like"] or leaning,
        star_like_ratio=sl["ratio"], star_like_from=sl["from_rho"], star_like_to=sl["to_rho"],
        star_lean=lean, star_leaning=leaning, star_centred=centred, frame=frame)
    prof.skirt = _skirt_of(prof)
    return prof


# --------------------------------------------------------------------------
# Tables (profile -> model / mask) and their evaluation
# --------------------------------------------------------------------------
@dataclass
class HaloTable:
    rho: np.ndarray
    m: np.ndarray
    m_sect: Optional[np.ndarray]
    bin_width: float
    rho_max: float
    fitted: bool
    fit_offset: float
    fit_rejected: int
    star_modelled: bool
    star_excluded: bool
    star_fallback: bool
    clipped: int
    cell_count: int
    peak: float
    model: bool = True
    midtone: Optional[float] = None
    wing: Optional[dict] = None
    gains: np.ndarray = field(default_factory=lambda: np.array([1.0]))
    tail: float = 1.0
    knee: float = 1 + TAIL_KNEE
    tail_level: float = 0.0
    tail_curve: Optional[np.ndarray] = None
    star_radius: Optional[float] = None
    frame: Optional[dict] = None

    def copy(self) -> "HaloTable":
        import copy as _c
        return _c.copy(self)


def interp_radial(t, bw, rho):
    t = np.asarray(t, np.float64)
    rho = np.asarray(rho, np.float64)
    n = t.size
    a = rho / bw - 0.5
    e = np.clip(np.floor(a).astype(np.int64), 0, max(n - 2, 0))
    fr = a - e
    if n >= 2:
        v = t[e] * (1 - fr) + t[np.minimum(e + 1, n - 1)] * fr
    else:
        v = np.full(a.shape, t[0])
    v = np.where(a <= 0, t[0], v)
    v = np.where(a > n - 1, 0.0, v)
    v = np.where(a == n - 1, t[n - 1], v)
    nT = TAIL_TAPER * (n - 1)
    if n - 1 > nT:
        tap = 0.5 * (1 + np.cos(np.pi * np.clip((a - nT) / (n - 1 - nT), 0, 1)))
        v = np.where((a > nT) & (a > 0), v * tap, v)
    return v


def _interp_rows(tab2d, bw, rho, rows):
    """interp_radial() of row ``rows`` of a 2-D table, vectorised over pixels."""
    n = tab2d.shape[1]
    a = rho / bw - 0.5
    e = np.clip(np.floor(a).astype(np.int64), 0, max(n - 2, 0))
    fr = a - e
    if n >= 2:
        v = tab2d[rows, e] * (1 - fr) + tab2d[rows, np.minimum(e + 1, n - 1)] * fr
    else:
        v = tab2d[rows, 0]
    v = np.where(a <= 0, tab2d[rows, 0], v)
    v = np.where(a > n - 1, 0.0, v)
    v = np.where(a == n - 1, tab2d[rows, n - 1], v)
    nT = TAIL_TAPER * (n - 1)
    if n - 1 > nT:
        tap = 0.5 * (1 + np.cos(np.pi * np.clip((a - nT) / (n - 1 - nT), 0, 1)))
        v = np.where((a > nT) & (a > 0), v * tap, v)
    return v


def mask_at_2d(tb: HaloTable, rho, theta):
    if tb.m_sect is None:
        return interp_radial(tb.m, tb.bin_width, rho)
    ns = tb.m_sect.shape[0]
    rho, theta = np.broadcast_arrays(np.asarray(rho, np.float64), np.asarray(theta, np.float64))
    s = (theta + math.pi) * ns / (2 * math.pi) - 0.5
    o = np.floor(s).astype(np.int64)
    fr = s - o
    o = np.mod(o, ns)
    o2 = np.mod(o + 1, ns)
    return (_interp_rows(tb.m_sect, tb.bin_width, rho, o) * (1 - fr)
            + _interp_rows(tb.m_sect, tb.bin_width, rho, o2) * fr)


def tail_of(tb: HaloTable, rho, val):
    if not (tb.tail is not None and tb.tail < 1):
        return val
    knee = tb.knee if tb.knee is not None else 1 + TAIL_KNEE
    inner = np.minimum(interp_radial(tb.m, tb.bin_width, rho), tb.tail_level)
    outer = interp_radial(tb.tail_curve, tb.bin_width, rho)
    s = np.where(rho < knee, inner, outer)
    out = val - (1 - tb.tail) * np.maximum(0.0, np.minimum(s, val))
    return np.where(val > 0, out, val)


def _dim_glow(w, d):
    at0 = w["at"][0]
    beyond = _wing_value(w["at"], w["low"], d)
    sl = w.get("low_slope", 0.0) or 0.0
    inner = w["low"][0] * np.power(np.maximum(d, GLOW_FLOOR * at0) / at0, -sl)
    return np.where(d >= at0, beyond, inner)


def glow_at(tb: HaloTable, X, Y):
    w = tb.wing
    if w is None:
        return 0.0
    s = tb.star_radius
    if s is None or not s > 0 or w.get("low") is None:
        return wing_at(w, X, Y)
    d = np.hypot(X - w["x"], Y - w["y"])
    return _dim_glow(w, d) * (1 - np.power(1 + (d / s) ** 2, -GLOW_BETA))


def model_at(tb: Optional[HaloTable], rho, theta, X, Y, u=None, v=None):
    if tb is None:
        return np.zeros(np.shape(rho))
    if tb.frame is not None and u is not None and v is not None:
        rho, theta = frame_of(tb.frame, u, v)
    m = mask_at_2d(tb, rho, theta) if tb.m_sect is not None else interp_radial(tb.m, tb.bin_width, rho)
    return tail_of(tb, rho, m) + glow_at(tb, X, Y)


def _build_table(p: HaloProfile, azimuthal: bool, fn) -> Optional[HaloTable]:
    if p is None:
        return None
    a = p.rho.size
    bw = p.bin_width
    fit = p.fit
    r = p.rho_max
    if fit is not None and fit.reach > r:
        r = fit.reach
    l = max(a, int(math.ceil(r / bw)))
    r = l * bw
    h = (np.arange(l) + 0.5) * bw
    if fit is not None:
        u = fit.evaluate(h)
    else:
        e = [float(p.excess[n]) if n < a and p.valid[n] else None for n in range(l)]
        u = np.array([v if v is not None else np.nan for v in _smooth_profile(e)])
    c = np.empty(l)
    clipped = 0
    for n in range(l):
        t = fn(None if np.isnan(u[n]) else float(u[n]))
        if t < 0:
            t = 1.0
            clipped += 1
        c[n] = t
    peak = float(c.max()) if l else 0.0
    m_sect = None
    cells = l
    if azimuthal and p.excess_sect is not None:
        ns = p.excess_sect.shape[0]
        noise = p.noise
        prof_s = []
        for g in range(ns):
            e = [float(p.excess_sect[g][n]) if n < a and p.valid_sect[g][n] else None for n in range(l)]
            prof_s.append(_smooth_profile(e))
        A = np.where(np.isfinite(u) & (u > 0), u, 0.0)
        above = np.nonzero(A > 1.5 * noise)[0]
        w_last = int(above[-1]) if above.size else -1
        S = AZ_FIT_MIN_MODELLED if (p.star is not None or p.star_exclusion is not None) else AZ_FIT_MIN
        xlim = min(p.rho_max, 1.3 * h[w_last]) if w_last >= 0 else 0.0
        G = np.ones(ns)
        Tm = np.ones(ns)
        for g in range(ns):
            pts = [(h[n], prof_s[g][n]) for n in range(l)
                   if prof_s[g][n] is not None and S <= h[n] <= xlim]
            if len(pts) < AZ_MIN_PTS:
                continue
            ph = np.array([q[0] for q in pts])
            pv = np.array([q[1] for q in pts])
            best = -1.0
            hit_cap = False
            for o in np.arange(AZ_H_MIN, AZ_H_MAX + 1e-9, AZ_H_STEP):
                mv = interp_radial(A, bw, ph / o)
                mx = mv.max()
                if not mx > 0:
                    continue
                sel_ = mv >= AZ_Q_FLOOR * mx
                if sel_.sum() < AZ_MIN_RATIOS:
                    continue
                med = float(np.median(pv[sel_] / mv[sel_]))
                gg = max(0.0, min(AZ_G_MAX, med))
                dev = float(np.median(np.abs(pv[sel_] - gg * mv[sel_])))
                if best < 0 or dev < best:
                    best = dev
                    G[g] = gg
                    Tm[g] = o
                    hit_cap = med >= AZ_G_MAX
            if hit_cap:
                G[g] = 1.0
                Tm[g] = 1.0
        Gs = 0.25 * np.roll(G, 1) + 0.5 * G + 0.25 * np.roll(G, -1)
        Ts = 0.25 * np.roll(Tm, 1) + 0.5 * Tm + 0.25 * np.roll(Tm, -1)
        m_sect = np.empty((ns, l))
        clipped = 0
        cells = 0
        for g in range(ns):
            for n in range(l):
                t = h[n]
                if t < S or xlim <= 0:
                    m_sect[g, n] = c[n]
                    continue
                cells += 1
                e = fn(float(Gs[g] * interp_radial(A, bw, np.array([t / Ts[g]]))[0]))
                if e < 0:
                    e = 1.0
                    clipped += 1
                al = min(1.0, (t - S) / AZ_BLEND)
                o = c[n] * (1 - al) + e * al
                m_sect[g, n] = o
                peak = max(peak, o)
    return HaloTable(
        rho=h, m=c, m_sect=m_sect, bin_width=bw, rho_max=r, fitted=fit is not None,
        fit_offset=fit.offset if fit is not None else 0.0,
        fit_rejected=fit.rejected if fit is not None else 0,
        star_modelled=p.star is not None, star_excluded=p.star_exclusion is not None,
        star_fallback=(p.star is None and p.star_exclusion is None and p.star_report.get("reason") is not None),
        clipped=clipped, cell_count=cells, peak=peak, frame=p.frame)


def _edge_of(t, bw):
    t = np.asarray(t, np.float64)
    if t.size < 5 or not bw > 0:
        return None

    def sl(e):
        return 0.5 * (t[e - 1] - t[e + 1])

    best, at = 0.0, -1
    for o in range(1, t.size - 1):
        rr = (o + 0.5) * bw
        if rr < KNEE_FROM or rr > KNEE_TO:
            continue
        v = sl(o)
        if v > best:
            best, at = v, o
    if at < 0 or not best > 0:
        return None
    if at < 2 or sl(at - 1) >= best:
        return None
    rr = (at + 0.5) * bw
    n_ = float(interp_radial(t, bw, np.array([rr - 0.5 * KNEE_EDGE]))[0])
    r_ = float(interp_radial(t, bw, np.array([rr + 0.5 * KNEE_EDGE]))[0])
    if not n_ > 0 or r_ > (1 - KNEE_DROP) * n_:
        return None
    l = at
    while l + 2 < t.size and sl(l + 1) >= KNEE_RUN * best:
        l += 1
    return dict(at=rr, knee=min(KNEE_TO, (l + 1.5) * bw), height=float(t[at]))


def _knee_of(t, bw):
    e = _edge_of(t, bw)
    base = 1 + TAIL_KNEE
    return max(base, e["knee"]) if e is not None else base


def _skirt_of(p: HaloProfile):
    if p is None or p.fit is None or not p.bin_width > 0:
        return None
    bw = p.bin_width
    r = max(p.rho_max, p.fit.reach)
    n = int(math.ceil(r / bw))
    s = p.fit.evaluate((np.arange(n) + 0.5) * bw)
    e = _edge_of(s, bw)
    if e is None:
        return None
    knee = max(1 + TAIL_KNEE, e["knee"])
    lev = max(0.0, float(interp_radial(s, bw, np.array([knee]))[0]))
    return dict(knee=knee, level=lev, share=lev / e["height"] if e["height"] > 0 else 0.0)


def shape_table(tb: Optional[HaloTable], tail, star_radius) -> Optional[HaloTable]:
    if tb is None:
        return None
    tb.tail = max(0.0, tail) if (tail is not None and tail < 1) else 1.0
    knee = _knee_of(tb.m, tb.bin_width) if tb.fitted else 1 + TAIL_KNEE
    tb.knee = knee
    tb.tail_level = max(0.0, float(interp_radial(tb.m, tb.bin_width, np.array([knee]))[0]))
    curve = np.empty(tb.m.size)
    o = tb.tail_level
    for e in range(tb.m.size):
        if (e + 0.5) * tb.bin_width > knee:
            o = min(o, max(0.0, tb.m[e]))
        curve[e] = o
    tb.tail_curve = curve
    tb.star_radius = star_radius if (star_radius is not None and star_radius > 0) else None
    return tb


def _channel_gains(p: HaloProfile, tb: HaloTable):
    if p is None or p.chan_excess is None or tb is None:
        return np.array([1.0])
    nch = p.chan_excess.shape[1]
    out = np.ones(nch)
    src = p.star if p.star is not None else p.star_exclusion
    for c in range(nch):
        res = None
        for attempt in range(3):
            lo = AZ_FIT_MIN if attempt == 0 else 0.0
            hi = min(tb.rho_max, p.rho_max)
            rr = 0.0
            if p.star is not None:
                rr = p.star["reach"]
            elif p.star_exclusion is not None:
                rr = p.star_exclusion["radius"]
            if attempt > 1:
                rr = p.star["blind"] if p.star is not None else 0.5 * rr
            sel_ = (p.sample_rho >= lo) & (p.sample_rho <= hi)
            if rr > 0 and src is not None:
                sel_ &= (p.sample_x - src["x"]) ** 2 + (p.sample_y - src["y"]) ** 2 >= rr * rr
            idx = np.nonzero(sel_)[0]
            if idx.size == 0:
                continue
            m = mask_at_2d(tb, p.sample_rho[idx], p.sample_theta[idx]) + \
                wing_at(tb.wing, p.sample_x[idx], p.sample_y[idx])
            ok = m > 0
            m = m[ok]
            s = p.chan_excess[idx[ok], c]
            n = m.size
            sxx = (m * m).sum()
            det = sxx * n - m.sum() ** 2
            if n > 8 and abs(det) > 1e-12 * max(1.0, sxx * n):
                res = max(0.0, min(CHAN_G_MAX, ((s * m).sum() * n - m.sum() * s.sum()) / det))
            elif sxx > 0:
                res = max(0.0, min(CHAN_G_MAX, (s * m).sum() / sxx))
            if res is not None:
                break
        out[c] = res if res is not None else 1.0
    return out


def model_table(p: HaloProfile, azimuthal: bool) -> Optional[HaloTable]:
    """Halo model in image units (what gets subtracted, before strength/gain)."""
    tb = _build_table(p, azimuthal, lambda v: v if (v is not None and v > 0) else 0.0)
    if tb is None:
        return None
    tb.model = True
    tb.midtone = None
    tb.wing = p.wing
    tb.gains = _channel_gains(p, tb)
    return tb


def mask_table(p: HaloProfile, midtone: float, azimuthal: bool) -> Optional[HaloTable]:
    """Profile-shaped blend mask for the midtones correction: in each ring the
    mask is the fraction of the midtones darkening needed to remove the excess."""
    if p is None or abs(midtone - 0.5) < 1e-6:
        return None
    bg = p.background

    def fn(v):
        if v is None or v <= 0:
            return 0.0
        x = bg + v
        dark = x - float(mtf(np.array([x]), midtone)[0])
        if dark <= 1e-9:
            return 0.0
        o = v / dark
        return -1.0 if o > 1 else o

    tb = _build_table(p, azimuthal, fn)
    if tb is None:
        return None
    tb.model = False
    tb.midtone = midtone
    return tb


def current_table(profile: Optional[HaloProfile], settings: HaloSettings) -> Optional[HaloTable]:
    """The table the current settings use (None = plain feathered ellipse)."""
    if profile is None:
        return None
    if settings.subtracts:
        base = model_table(profile, settings.azimuthal)
        return shape_table(base, settings.tail, settings.glow_radius()) if base is not None else None
    if not settings.profile_mask:
        return None
    return mask_table(profile, settings.midtones[0], settings.azimuthal)


# --------------------------------------------------------------------------
# Correction raster
# --------------------------------------------------------------------------
def star_hole_at(d, radius, sigma):
    d = np.asarray(d, np.float64)
    if sigma < MIN_CONV_SIGMA:
        return np.where(d <= radius, 0.0, 1.0)
    return 0.5 * _erfc((radius + STAR_GROW * sigma - d) / (sigma * math.sqrt(2)))


def star_radius_for(settings: HaloSettings, tb: Optional[HaloTable]) -> float:
    return settings.star_radius if (settings.star_protection or (tb is not None and tb.star_fallback)) else 0.0


def star_sigma_for(settings: HaloSettings, tb: Optional[HaloTable]) -> float:
    return settings.star_sigma if (settings.star_protection or (tb is not None and tb.star_fallback)) else 0.0


@dataclass
class Raster:
    x0: int
    y0: int
    data: np.ndarray      # (h, w) or (C, h, w)

    @property
    def height(self):
        return self.data.shape[-2]

    @property
    def width(self):
        return self.data.shape[-1]


def correction_raster(shape, sel: HaloSelection, settings: HaloSettings,
                      tb: Optional[HaloTable]) -> Optional[Raster]:
    """Mask (midtones) or model (subtract) values over the halo's neighbourhood."""
    if not sel.is_defined():
        return None
    Hh, Ww = shape[0], shape[1]
    a, b = sel.semi_x(), sel.semi_y()
    if a < 0.5 or b < 0.5:
        return None
    rmax = tb.rho_max if tb is not None else 1.0
    pad = int(math.ceil(5 * settings.sigma)) + 2
    hx = sel.extent_x() * rmax + pad
    hy = sel.extent_y() * rmax + pad
    cx, cy = sel.center_x(), sel.center_y()
    x0 = max(0, int(math.floor(cx - hx)))
    x1 = min(Ww, int(math.ceil(cx + hx)))
    y0 = max(0, int(math.floor(cy - hy)))
    y1 = min(Hh, int(math.ceil(cy + hy)))
    if x1 - x0 < 1 or y1 - y0 < 1:
        return None
    YY, XX = np.mgrid[y0:y1, x0:x1].astype(np.float64)
    rho, theta = sel.elliptic(XX, YY)
    if tb is not None:
        uu, vv = sel.elliptic_uv(XX, YY)
        data = model_at(tb, rho, theta, XX, YY, uu, vv)
    else:
        data = (rho < 1).astype(np.float64)
        if settings.sigma >= MIN_CONV_SIGMA:
            data = ndimage.gaussian_filter(data, settings.sigma, mode="constant", truncate=4.0)
    sr = star_radius_for(settings, tb)
    if sr > 0:
        d = np.hypot(XX - sel.star_x(), YY - sel.star_y())
        data = data * star_hole_at(d, sr, star_sigma_for(settings, tb))
    return Raster(x0, y0, data.astype(np.float32))


def channel_scale(settings: HaloSettings, tb: Optional[HaloTable], c: int) -> float:
    g = 1.0
    if tb is not None and tb.gains is not None and len(tb.gains) > 0:
        g = float(tb.gains[min(c, len(tb.gains) - 1)])
    return settings.strength * g


def midtone_for(settings: HaloSettings, color: bool, c: int) -> float:
    m = settings.midtones
    return m[min(c, len(m) - 1)] if (color and not settings.linked) else m[0]


@dataclass
class CorrectedBlock:
    x0: int
    y0: int
    data: np.ndarray        # corrected pixels (h, w, C)
    weight: np.ndarray      # correction raster over the block (h, w): mask or model
    clamped: int


def correct_block(img, sel: HaloSelection, settings: HaloSettings, tb: Optional[HaloTable],
                  texture: Optional[Raster] = None, raster: Optional[Raster] = None) -> CorrectedBlock:
    """Correct only the neighbourhood of the halo; the rest of the image is untouched."""
    img3 = as3d(img)
    Hh, Ww, C = img3.shape
    if settings.subtracts and tb is None:
        raise ValueError("Subtracting the model needs a measured halo.")
    if raster is None:
        raster = correction_raster(img3.shape, sel, settings, tb)
    if raster is None:
        raise ValueError("The selection lies outside the image.")
    x0, y0 = raster.x0, raster.y0
    x1, y1 = x0 + raster.width, y0 + raster.height
    tex = texture if (settings.subtracts and texture is not None) else None
    if tex is not None:
        x0, y0 = min(x0, max(0, tex.x0)), min(y0, max(0, tex.y0))
        x1 = max(x1, min(Ww, tex.x0 + tex.width))
        y1 = max(y1, min(Hh, tex.y0 + tex.height))
    w = np.zeros((y1 - y0, x1 - x0), np.float32)
    w[raster.y0 - y0:raster.y0 - y0 + raster.height, raster.x0 - x0:raster.x0 - x0 + raster.width] = raster.data
    block = img3[y0:y1, x0:x1, :].astype(np.float32, copy=True)
    clamped = 0
    color = C >= 3
    for c in range(C):
        reg = block[:, :, c]
        if settings.subtracts:
            tv = np.zeros_like(w)
            if tex is not None:
                tc = tex.data[min(c, tex.data.shape[0] - 1)]
                ty0, tx0 = max(tex.y0, y0), max(tex.x0, x0)
                ty1, tx1 = min(tex.y0 + tex.height, y1), min(tex.x0 + tex.width, x1)
                if ty1 > ty0 and tx1 > tx0:
                    tv[ty0 - y0:ty1 - y0, tx0 - x0:tx1 - x0] = tc[ty0 - tex.y0:ty1 - tex.y0,
                                                                  tx0 - tex.x0:tx1 - tex.x0]
            act = (w > 0) | (tv != 0)
            new = reg - channel_scale(settings, tb, c) * np.maximum(0.0, w) - tv
            clamped += int((act & (new < 0)).sum())
            reg[act] = np.maximum(new[act], 0.0)
        else:
            m = midtone_for(settings, color, c)
            act = w > 0
            if act.any() and abs(m - 0.5) > 1e-9:
                xv = reg[act].astype(np.float64)
                reg[act] = (xv + (mtf(xv, m) - xv) * w[act]).astype(np.float32)
    np.clip(block, 0.0, 1.0, out=block)
    return CorrectedBlock(x0, y0, block, w, clamped)


def apply_correction(img, sel: HaloSelection, settings: HaloSettings, tb: Optional[HaloTable],
                     texture: Optional[Raster] = None, raster: Optional[Raster] = None):
    """Return (corrected image, number of clamped pixels). Same shape as input."""
    src = np.asarray(img, dtype=np.float32)
    blk = correct_block(src, sel, settings, tb, texture, raster)
    out = src.copy()
    h, w = blk.data.shape[:2]
    if out.ndim == 2:
        out[blk.y0:blk.y0 + h, blk.x0:blk.x0 + w] = blk.data[:, :, 0]
    else:
        out[blk.y0:blk.y0 + h, blk.x0:blk.x0 + w, :] = blk.data
    return out, blk.clamped


def history_lines(sel: HaloSelection, settings: HaloSettings, tb: Optional[HaloTable],
                  texture: Optional["TextureField"] = None) -> list[str]:
    lines = []
    if settings.subtracts:
        lines.append("Halo Blaster: subtracted model, strength {:.3f}".format(settings.strength))
    else:
        mids = "/".join("{:.4f}".format(m) for m in settings.midtones)
        lines.append("Halo Blaster: midtones {} sigma {:.2f}{}".format(
            mids, settings.sigma, " profile mask" if tb is not None else ""))
    if tb is not None:
        bits = "fitted" if tb.fitted else "measured"
        if tb.star_modelled:
            bits += ", star modelled"
        elif tb.star_fallback:
            bits += ", marker fallback"
        if tb.m_sect is not None:
            bits += ", azimuthal {} sectors".format(tb.m_sect.shape[0])
        lines.append("Halo Blaster: {} reach {:.2f}, {}".format(
            "model" if settings.subtracts else "profile mask", tb.rho_max, bits))
        if settings.subtracts and tb.tail is not None and tb.tail < 1:
            lines.append("Halo Blaster: tail {:.2f}".format(tb.tail))
        if settings.subtracts and tb.gains is not None and len(tb.gains) > 1:
            lines.append("Halo Blaster: channel amplitudes " + "/".join("{:.3f}".format(g) for g in tb.gains))
    if settings.subtracts and texture is not None:
        lines.append("Halo Blaster: texture 4-32 px brought from {:.1f}x the background annulus toward it".format(
            texture.ratio[0]))
    lines.append("Halo Blaster: ellipse {:.1f},{:.1f} axes {:.1f}x{:.1f} px angle {:.1f} deg".format(
        sel.center_x(), sel.center_y(), sel.semi_x(), sel.semi_y(), sel.angle_degrees()))
    sr = star_radius_for(settings, tb)
    if sr > 0:
        lines.append("Halo Blaster: star {:.1f},{:.1f} protected r {:.1f} px feather {:.1f} px".format(
            sel.star_x(), sel.star_y(), sr, star_sigma_for(settings, tb)))
    return lines


def warnings_for(settings: HaloSettings, profile: Optional[HaloProfile], tb: Optional[HaloTable]) -> list[str]:
    """Warnings printed before an Apply (star contamination, star lean)."""
    out = []
    if not settings.subtracts or tb is None:
        return out
    if star_radius_for(settings, tb) <= 0 and not tb.star_excluded:
        core = tb.m[tb.rho <= 0.15].max(initial=0.0)
        rim = tb.m[(tb.rho >= 0.35) & (tb.rho <= 1.2)].max(initial=0.0)
        if rim > 0 and core > 3 * rim:
            out.append("The model's core is {:.0f}x its rim - that is the star, not the halo, and subtracting it "
                       "will take the star with it. {}".format(
                           core / rim,
                           "The star fit declined here and no safe exclusion was available; do not apply this "
                           "model at full strength." if settings.star_model else "Turn on Model the star."))
    if profile is not None and profile.star_leaning:
        out.append("The measurement leans {:.0f}% toward the star, so part of what will be subtracted is the "
                   "star's own outer light rather than halo. Expect the middle of the ellipse to come out slightly "
                   "dark, worst on the side away from the star; lower Strength if it does.".format(
                       100 * profile.star_lean))
    return out


# --------------------------------------------------------------------------
# Texture reduction
# --------------------------------------------------------------------------
_B3 = np.array([1 / 16, 1 / 4, 6 / 16, 1 / 4, 1 / 16])


def _available_ram_bytes() -> int:
    """Best-effort free RAM. Falls back to 4 GiB when the OS will not say."""
    try:
        with open("/proc/meminfo", "r", encoding="ascii") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except Exception:
        pass
    try:
        import os
        pages = int(os.sysconf("SC_PHYS_PAGES"))
        page = int(os.sysconf("SC_PAGE_SIZE"))
        if pages > 0 and page > 0:
            return (pages * page) // 4          # assume a quarter is free
    except Exception:
        pass
    return 4 * 1024 ** 3


def texture_pixel_budget(channels: int = 3) -> int:
    """Max neighbourhood pixels Reduce texture may allocate.

    ``needed = w * h`` of the crop
    ``[cx ± extent_x·reach ± pad] × [cy ± extent_y·reach ± pad]``
    clipped to the image (``reach = max(ρ_max, 1.45)``). On a 24 MP master a
    halo that fills the frame needs ~24e6; the budget is
    ``max(4e6, 0.5 · free_RAM / bytes_per_px)`` so a machine with ~8 GiB free
    accepts a full-frame 24 MP RGB pass (~4.3 GiB peak).
    """
    bpp = TX_BYTES_PER_PX_RGB if channels >= 3 else TX_BYTES_PER_PX_MONO
    return max(TX_MIN_PIXELS, int(_available_ram_bytes() * TX_RAM_FRACTION) // bpp)


def _b3_smooth(img, hole):
    k = np.zeros(4 * hole + 1)
    k[::hole] = _B3
    out = ndimage.correlate1d(img, k, axis=1, mode="mirror")
    return ndimage.correlate1d(out, k, axis=0, mode="mirror")


def _layers(img):
    s = np.asarray(img, np.float32)
    out = []
    for j in range(TX_LAST + 1):
        sm = _b3_smooth(s, 1 << j)
        if j >= TX_FIRST:
            out.append(s - sm)
        s = sm
    return out


def _fine(img):
    s = np.asarray(img, np.float32)
    for j in range(2):
        s = _b3_smooth(s, 1 << j)
    return img - s


def _grain(img):
    return img - _b3_smooth(img, 1)


def _box_blur3(a, r):
    """Three passes of a (2r+1) box blur (approximate Gaussian), edge-clamped."""
    if r < 1:
        return a
    out = a
    for _ in range(3):
        out = ndimage.uniform_filter(out, size=2 * r + 1, mode="nearest")
    return out


def _fill_holes(chans, holes):
    known = (~holes).astype(np.float32)
    n_left = int(holes.sum())
    if n_left == 0:
        return
    h, w = holes.shape
    e = 2
    while n_left > 0 and e <= 4 * max(h, w):
        wsum = _box_blur3(known, e)
        new = (known == 0) & (wsum > 0.001)
        for ch in chans:
            v = _box_blur3(ch * known, e)
            ch[new] = v[new] / wsum[new]
        known[new] = 1
        n_left -= int(new.sum())
        e *= 2


def _remove_rings(chans, cx, cy, excl):
    h, w = excl.shape
    yy, xx = np.mgrid[0:h, 0:w]
    rr = TX_RINGS_PER_PX * np.hypot(xx - cx, yy - cy)
    ri = np.floor(rr).astype(np.int64)
    n = int(ri.max()) + 1
    use = ~excl
    cnt = np.bincount(ri[use], minlength=n).astype(np.float64)
    for ch in chans:
        s = np.bincount(ri[use], weights=ch[use], minlength=n)
        prof = np.where(cnt > 0, s / np.maximum(cnt, 1), np.nan)
        for t in range(n - 2, -1, -1):
            if np.isnan(prof[t]):
                prof[t] = prof[t + 1]
        for t in range(1, n):
            if np.isnan(prof[t]):
                prof[t] = prof[t - 1]
        prof = np.nan_to_num(prof)
        e = rr - 0.5
        a = np.floor(e).astype(np.int64)
        o = e - a

        def c(i):
            return prof[np.clip(i, 0, n - 1)]
        p0, p1, p2, p3 = c(a - 1), c(a), c(a + 1), c(a + 2)
        ch -= (0.5 * (2 * p1 + (p2 - p0) * o + (2 * p0 - 5 * p1 + 4 * p2 - p3) * o * o
                      + (3 * p1 - p0 - 3 * p2 + p3) * o ** 3)).astype(ch.dtype)


def _star_centre(ch, x, y, rad):
    h, w = ch.shape
    nx, ny = x, y
    for _ in range(2):
        i0, i1 = max(0, int(math.floor(nx - rad - 4))), min(w - 1, int(math.ceil(nx + rad + 4)))
        j0, j1 = max(0, int(math.floor(ny - rad - 4))), min(h - 1, int(math.ceil(ny + rad + 4)))
        if i1 < i0 or j1 < j0:
            break
        yy, xx = np.mgrid[j0:j1 + 1, i0:i1 + 1]
        sub = ch[j0:j1 + 1, i0:i1 + 1]
        d = np.hypot(xx - nx, yy - ny)
        inn = d <= rad
        ring = (d > rad) & (d <= rad + 4)
        if not ring.any() or not inn.any():
            break
        top = float(sub[inn].max())
        med = float(np.sort(sub[ring])[ring.sum() >> 1])
        if not top > med:
            break
        lev = med + 0.5 * (top - med)
        wts = np.where(inn, np.maximum(sub - lev, 0.0), 0.0)
        s = wts.sum()
        if not s > 0:
            break
        sat = inn & (sub >= top)
        if sat.sum() >= 5:
            nx, ny = float(xx[sat].mean()), float(yy[sat].mean())
        else:
            nx, ny = float((wts * xx).sum() / s), float((wts * yy).sum() / s)
    return nx, ny


def _core_of(star_mask, x, y, rad):
    h, w = star_mask.shape
    n = max(1, int(math.ceil(rad)) + 1)
    i0, i1 = max(0, int(math.floor(x - rad))), min(w - 1, int(math.ceil(x + rad)))
    j0, j1 = max(0, int(math.floor(y - rad))), min(h - 1, int(math.ceil(y + rad)))
    if i1 < i0 or j1 < j0:
        return 0
    yy, xx = np.mgrid[j0:j1 + 1, i0:i1 + 1]
    k = np.floor(np.hypot(xx - x, yy - y)).astype(np.int64).ravel()
    m = star_mask[j0:j1 + 1, i0:i1 + 1].ravel()
    ok = k < n
    tot = np.bincount(k[ok], minlength=n)
    hit = np.bincount(k[ok], weights=m[ok].astype(np.float64), minlength=n)
    full = (tot > 0) & (hit >= TX_CORE_FILL * tot)
    d = 0
    while d < n and not full[d]:
        d += 1
    if d >= n:
        return 0
    while d + 1 < n and full[d + 1]:
        d += 1
    return d + 1


_NOISE_GAINS = None


def _noise_gains():
    global _NOISE_GAINS
    if _NOISE_GAINS is None:
        rng = np.random.default_rng(12345)
        z = rng.standard_normal((192, 192)).astype(np.float32)
        g = float(np.sqrt(np.mean(_grain(z) ** 2)))
        _NOISE_GAINS = [float(np.sqrt(np.mean(l ** 2))) / g for l in _layers(z)]
    return _NOISE_GAINS


@dataclass
class TexturePrep:
    usable: bool
    reason: str = ""
    x0: int = 0
    y0: int = 0
    width: int = 0
    height: int = 0
    channels: int = 1
    layers: list = field(default_factory=list)
    model_layers: Optional[list] = None
    weight: Optional[np.ndarray] = None
    star: Optional[np.ndarray] = None
    star_centre: tuple = (0.0, 0.0)
    ringed: bool = False
    core_radius: float = 0.0
    noise_zone: list = field(default_factory=list)
    noise_ref: list = field(default_factory=list)
    zone: Optional[np.ndarray] = None
    ref: Optional[np.ndarray] = None
    # full-res crop size when working at ``scale`` < 1 (for upsample)
    full_width: int = 0
    full_height: int = 0
    scale: float = 1.0


@dataclass
class TextureField(Raster):
    kept: list = field(default_factory=list)
    ratio: list = field(default_factory=list)


def texture_neighbourhood(img, sel: HaloSelection, tb: HaloTable):
    """Full-res crop ``(x0, y0, x1, y1)`` Reduce texture would use."""
    img3 = as3d(img)
    Hh, Ww = img3.shape[:2]
    reach = max(tb.rho_max, TX_FADE_RHO)
    cx, cy = sel.center_x(), sel.center_y()
    x0 = max(0, int(math.floor(cx - sel.extent_x() * reach)) - TX_PAD)
    x1 = min(Ww, int(math.ceil(cx + sel.extent_x() * reach)) + TX_PAD)
    y0 = max(0, int(math.floor(cy - sel.extent_y() * reach)) - TX_PAD)
    y1 = min(Hh, int(math.ceil(cy + sel.extent_y() * reach)) + TX_PAD)
    return x0, y0, x1, y1


def texture_prepare_image(img, sel: HaloSelection, settings: HaloSettings, tb: Optional[HaloTable],
                          scale: float = 1.0) -> TexturePrep:
    if tb is None or not sel.is_defined():
        return TexturePrep(False, "there is no measured model")
    img3 = as3d(img)
    C = img3.shape[2]
    x0, y0, x1, y1 = texture_neighbourhood(img3, sel, tb)
    p, m = x1 - x0, y1 - y0
    if p < 8 or m < 8:
        return TexturePrep(False, "the halo lies outside the image")
    M = 3 if C >= 3 else 1
    scale = float(max(TX_MIN_SCALE, min(1.0, scale)))
    s_rho = tb.rho_max
    ann_in = s_rho * ANN_IN / ANN_OUT
    # Pixel-sized constants shrink with the working grid so physical scales stay close.
    px = scale
    star_grow = max(1, int(round(TX_STAR_GROW * px))) if TX_STAR_GROW > 0 else 0
    core_fade = max(1.0, TX_CORE_FADE * px)
    star_r = settings.star_radius * px
    star_sig_search = TX_CORE_SEARCH * min(sel.semi_x(), sel.semi_y()) * px

    crop = img3[y0:y1, x0:x1, :M].astype(np.float32, copy=False)
    if scale < 1.0 - 1e-9:
        hs = max(8, int(round(m * scale)))
        ws = max(8, int(round(p * scale)))
        A = [ndimage.zoom(crop[:, :, c], (hs / m, ws / p), order=1).astype(np.float32, copy=False)
             for c in range(M)]
        # Full-image coordinates of each working pixel (so the halo table matches).
        yy_i, xx_i = np.mgrid[0:hs, 0:ws].astype(np.float64)
        XX = x0 + (xx_i + 0.5) * p / ws - 0.5
        YY = y0 + (yy_i + 0.5) * m / hs - 0.5
        # Star position in working-grid pixels.
        sx_w = (sel.star_x() - x0 + 0.5) * ws / p - 0.5
        sy_w = (sel.star_y() - y0 + 0.5) * hs / m - 0.5
    else:
        hs, ws = m, p
        A = [crop[:, :, c].copy() for c in range(M)]
        YY, XX = np.mgrid[y0:y1, x0:x1].astype(np.float64)
        sx_w = sel.star_x() - x0
        sy_w = sel.star_y() - y0

    rho, _ = sel.elliptic(XX, YY)
    P = np.nonzero(rho.ravel() < TX_CORE_RHO)[0]
    Hn = np.nonzero(((rho >= ann_in) & (rho <= s_rho)).ravel())[0]
    F = np.zeros((hs, ws), dtype=bool)
    Pt, Ht = _thin(P, TX_MAX_STAT_SAMPLES), _thin(Hn, TX_MAX_STAT_SAMPLES)
    for c in range(M):
        fl = _fine(A[c]).ravel()
        sp = max(_mad_sigma(fl[Pt]) if Pt.size else 0.0, _mad_sigma(fl[Ht]) if Ht.size else 0.0)
        if sp > 0:
            F |= (fl > TX_STAR_K * sp).reshape(hs, ws)
    for c in range(M):
        F |= ~((A[c] > 0) & (A[c] < 1))
    if star_grow > 0:
        F = ndimage.maximum_filter(F, size=2 * star_grow + 1, mode="nearest")
    # close small holes not connected to the border
    lab, nl = ndimage.label(~F)
    if nl:
        sizes = np.bincount(lab.ravel())
        border = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
        hole_cap = max(64, int(round(TX_MAX_HOLE * scale * scale)))
        small = sizes <= hole_cap
        small[0] = False
        small[border] = False
        F |= small[lab]
    E = settings.star_model or settings.star_protection
    Cr = max(TX_CORE_RADII * star_r, 2 * star_grow) if E else 0.0
    I = Cr if E else star_sig_search
    vx, vy = _star_centre(A[0], sx_w, sy_w, I)
    B = max(Cr, float(_core_of(F, vx, vy, max(Cr, I))))
    ringed = E or B > 0
    if B > 0:
        yy, xx = np.mgrid[0:hs, 0:ws]
        F |= (xx - vx) ** 2 + (yy - vy) ** 2 <= B * B
    Ff = F.ravel()
    D = _thin(P[~Ff[P]], TX_MAX_STAT_SAMPLES)
    X = _thin(Hn[~Ff[Hn]], TX_MAX_STAT_SAMPLES)
    if D.size < TX_MIN_STAT_SAMPLES:
        return TexturePrep(False, "too little of the halo is free of stars")
    if X.size < TX_MIN_STAT_SAMPLES:
        return TexturePrep(False, "too little of the background annulus is inside the image and free of stars")
    if ringed:
        _remove_rings(A, vx, vy, F)
    _fill_holes(A, F)
    G, U, W = [], [], []
    for c in range(M):
        gr = _grain(A[c]).ravel()
        G.append(_mad_sigma(gr[D]))
        U.append(_mad_sigma(gr[X]))
        W.append(_layers(A[c]))
    z = _box_blur3(F.astype(np.float32), 1)
    s = np.where(rho <= TX_FULL_RHO, 1.0,
                 np.where(rho < TX_FADE_RHO,
                          0.5 * (1 + np.cos(np.pi * (rho - TX_FULL_RHO) / (TX_FADE_RHO - TX_FULL_RHO))), 0.0))
    o = np.ones_like(s)
    if B > 0:
        yy, xx = np.mgrid[0:hs, 0:ws]
        dd = np.hypot(xx - vx, yy - vy) - B
        o = np.where(dd < core_fade, np.where(dd <= 0, 0.0, 0.5 * (1 - np.cos(np.pi * dd / core_fade))), 1.0)
    weight = np.where(F, 0.0, s * o * (1 - np.minimum(1.0, z))).astype(np.float32)
    # star_centre in full-image pixels for the model step / callers
    if scale < 1.0 - 1e-9:
        star_cx = x0 + (vx + 0.5) * p / ws - 0.5
        star_cy = y0 + (vy + 0.5) * m / hs - 0.5
    else:
        star_cx, star_cy = x0 + vx, y0 + vy
    return TexturePrep(True, "", x0, y0, ws, hs, M, W, None, weight, F,
                       (star_cx, star_cy), ringed, B / max(scale, 1e-6), G, U, D, X,
                       full_width=p, full_height=m, scale=scale)


def texture_prepare_model(prep: TexturePrep, sel: HaloSelection, settings: HaloSettings, tb: HaloTable):
    hs, ws = prep.height, prep.width
    if prep.scale < 1.0 - 1e-9 and prep.full_width > 0:
        yy_i, xx_i = np.mgrid[0:hs, 0:ws].astype(np.float64)
        XX = prep.x0 + (xx_i + 0.5) * prep.full_width / ws - 0.5
        YY = prep.y0 + (yy_i + 0.5) * prep.full_height / hs - 0.5
    else:
        YY, XX = np.mgrid[prep.y0:prep.y0 + hs, prep.x0:prep.x0 + ws].astype(np.float64)
    rho, theta = sel.elliptic(XX, YY)
    uu, vv = sel.elliptic_uv(XX, YY)
    mr = model_at(tb, rho, theta, XX, YY, uu, vv)
    sr = star_radius_for(settings, tb)
    if sr > 0:
        mr = mr * star_hole_at(np.hypot(XX - sel.star_x(), YY - sel.star_y()), sr, star_sigma_for(settings, tb))
    mr = mr.astype(np.float32)
    chans = [mr]
    if prep.ringed:
        # star mask is on the working grid; centre in working pixels
        if prep.scale < 1.0 - 1e-9 and prep.full_width > 0:
            vx = (prep.star_centre[0] - prep.x0 + 0.5) * ws / prep.full_width - 0.5
            vy = (prep.star_centre[1] - prep.y0 + 0.5) * hs / prep.full_height - 0.5
        else:
            vx = prep.star_centre[0] - prep.x0
            vy = prep.star_centre[1] - prep.y0
        _remove_rings(chans, vx, vy, prep.star)
    _fill_holes(chans, prep.star)
    prep.model_layers = _layers(chans[0])
    return prep


def texture_field(prep: TexturePrep, scales, amount) -> Optional[TextureField]:
    if prep is None or not prep.usable or prep.model_layers is None:
        return None
    w, h = prep.width, prep.height
    n = len(prep.model_layers)
    amount = max(0.0, min(1.0, amount))
    gains = _noise_gains()
    weight = prep.weight
    zone, ref = prep.zone, prep.ref
    # TX_LOCAL is in working-grid pixels (already smaller when scale < 1).
    data, kept, ratio = [], [], []
    for ch in range(prep.channels):
        sc = scales[min(ch, len(scales) - 1)]
        wnoise = max(0.0, prep.noise_zone[ch] ** 2 - prep.noise_ref[ch] ** 2)
        S = [prep.layers[ch][g] - sc * prep.model_layers[g] for g in range(n)]
        x = np.zeros((h, w), np.float32)
        R = [None] * n
        T = [0.0] * n
        kept_g = [None] * n
        Pz = Hr = 0.0
        for t in range(TX_PASSES):
            cur = _layers(x) if t > 0 else None
            p = np.zeros((h, w), np.float32)
            moved = False
            for g in range(n):
                if t > 0 and R[g] is None:
                    continue
                Mg = S[g] if cur is None else S[g] - cur[g]
                rad = max(1, TX_LOCAL << (TX_FIRST + g))
                f = np.sqrt(np.maximum(_box_blur3(Mg * Mg, rad), 0.0))
                if t == 0:
                    flat = S[g].ravel()
                    e = _mad_sigma(flat[zone])
                    a_ = _mad_sigma(flat[ref])
                    s_t = math.sqrt(a_ * a_ + wnoise * gains[g] ** 2)
                    Pz += e * e
                    Hr += s_t * s_t
                    if not e > s_t or amount <= 0:
                        R[g] = None
                        continue
                    hm = float(np.median(f.ravel()[ref]))
                    T[g] = max(TX_CALIB_MIN, min(TX_CALIB_MAX, a_ / hm)) if hm > 0 else 0.0
                    d = T[g] * f
                    R[g] = np.where(d > s_t, d - amount * (d - s_t), d)
                    kept_g[g] = np.ones(zone.size)
                i_ = T[g] * f
                act = (weight > 0) & (i_ > R[g] * (1 + 1e-9)) & (i_ > 0)
                if act.any():
                    fac = np.zeros_like(i_)
                    fac[act] = 1 - R[g][act] / i_[act]
                    p += (fac * weight * Mg).astype(np.float32)
                    moved = True
                    fz = fac.ravel()[zone] * weight.ravel()[zone]
                    kept_g[g] *= 1 - fz
            if not moved:
                break
            x += p
        data.append(x)
        kept.append([float(np.median(k)) if k is not None else 1.0 for k in kept_g])
        ratio.append(math.sqrt(Pz / Hr) if Hr > 0 else 1.0)
    return TextureField(prep.x0, prep.y0, np.stack(data), kept, ratio)


def _upsample_texture_field(field: TextureField, prep: TexturePrep) -> TextureField:
    """Bring a low-res texture field back to the full-res crop size."""
    if field is None or prep.scale >= 1.0 - 1e-9:
        return field
    fh, fw = prep.full_height, prep.full_width
    if fh <= 0 or fw <= 0:
        return field
    planes = []
    for c in range(field.data.shape[0]):
        z = ndimage.zoom(field.data[c], (fh / field.data.shape[1], fw / field.data.shape[2]), order=1)
        # zoom can be off by a pixel — crop/pad to exact size
        out = np.zeros((fh, fw), np.float32)
        h = min(fh, z.shape[0])
        w = min(fw, z.shape[1])
        out[:h, :w] = z[:h, :w]
        planes.append(out)
    return TextureField(prep.x0, prep.y0, np.stack(planes), field.kept, field.ratio)


def compute_texture(img, sel, settings, tb) -> tuple[Optional[TextureField], str]:
    """Build the texture field to subtract. May run at reduced resolution.

    Returns ``(field, note)``. ``field`` is None only when texture cannot run;
    ``note`` is a short status (empty on a full-res success, or explains the
    low-RAM downsample / the failure reason).
    """
    if tb is None or not sel.is_defined():
        return None, "there is no measured model"
    img3 = as3d(img)
    M = 3 if img3.shape[2] >= 3 else 1
    x0, y0, x1, y1 = texture_neighbourhood(img3, sel, tb)
    needed = max(0, (x1 - x0) * (y1 - y0))
    if needed < 64:
        return None, "the halo lies outside the image"
    budget = texture_pixel_budget(M)
    scale = 1.0
    note = ""
    if needed > budget:
        scale = math.sqrt(budget / needed)
        if scale < TX_MIN_SCALE:
            return None, (
                "the halo's neighbourhood is {:.1f} megapixels; about {:.1f} megapixels fit in free RAM "
                "even at {:.0%} resolution. Free memory, mark a tighter ellipse, or lower Measure to"
            ).format(needed / 1e6, budget / 1e6, TX_MIN_SCALE)
        scale = max(TX_MIN_SCALE, min(1.0, scale))
        note = "reduced at {:.0%} resolution to fit free RAM ({:.1f} → {:.1f} MP)".format(
            scale, needed / 1e6, needed * scale * scale / 1e6)
    prep = texture_prepare_image(img3, sel, settings, tb, scale=scale)
    if not prep.usable:
        return None, prep.reason
    texture_prepare_model(prep, sel, settings, tb)
    C = prep.channels
    scales = [channel_scale(settings, tb, c) for c in range(C)]
    field = texture_field(prep, scales, settings.texture_amount)
    if field is None:
        return None, note or "texture field could not be built"
    return _upsample_texture_field(field, prep), note


# --------------------------------------------------------------------------
# Caption under the profile plot
# --------------------------------------------------------------------------
_DECLINE = {
    "invalid-input": "the marked region could not be read",
    "image-edge": "the star sits too close to the edge of the frame",
    "centroid-shift": "the star would not settle on one position",
    "no-profile": "the star's own radial profile could not be measured",
    "no-compact-source": "no compact source was found to fit",
    "no-fit": "no acceptable fit was found",
    "fit-span": "the fitted star ran past the region it was measured on",
    "alpha-bound": "the fitted star width hit the end of the search range",
    "beta-floor": "the fitted profile came out shallower than a star can be",
    "low-amplitude": "the source was too faint against the halo around it",
    "core-claim": "the fit tried to claim the halo's own core as star",
    "large-residual": "the fitted star did not match the measured light",
    "unbounded-reach": "the fitted star had no measurable outer edge",
}


def _decline(reason):
    return _DECLINE.get(reason, "it did not pass the acceptance checks")


def describe_profile(p: Optional[HaloProfile], settings: HaloSettings) -> list[str]:
    out = []
    if p is None:
        out.append("Mark a halo on the preview to measure it.")
        return out
    s = p.noise if p.noise > 0 else 1e-8
    out.append("Halo: peak excess {:.5f} above the background, {:.0f}x the noise.".format(p.peak, p.peak / s))

    def glow_sentence():
        w = p.wing
        if w is None:
            return ""
        r = settings.star_radius if settings.subtracts and settings.star_model else None
        if r:
            return (" Its glow is measured in rings about the star and removed with the halo outside its "
                    "{:.0f} px radius, out to {:.0f} px.".format(r, w["reach"]))
        return (" Its glow is measured in rings about the star and removed with the halo, from {:.0f} px out "
                "to {:.0f} px.".format(w["fade_from"], w["reach"]))

    if p.star is not None:
        st_ = p.star
        extra = "axis ratio {:.2f}".format(st_.get("q", 1.0))
        if st_.get("aurA", 0) > 0:
            extra += ", aureole {:.0f} px wide".format(st_["aurAlpha"])
        else:
            extra += ", core only - no aureole was found"
        if st_["saturated_to"] > 0:
            extra += ", saturated out to {:.0f} px".format(st_["saturated_to"])
        out.append("Star: modelled out to {:.0f} px and taken out of the measurement; nothing within {:.0f} px is "
                   "measured ({}).".format(st_["reach"], st_["blind"], extra) + glow_sentence())
    elif p.star_exclusion is not None:
        out.append("Star: not modelled - {}. Its samples were dropped from the measurement within {:.0f} px "
                   "instead.".format(_decline(p.star_exclusion["reason"]), p.star_exclusion["radius"])
                   + glow_sentence())
    elif settings.star_model:
        reason = p.star_report.get("reason")
        if reason is not None:
            out.append("Star: not modelled - {} - and it could not be excluded either, so the star marker's hole "
                       "has been opened for it automatically.".format(_decline(reason)))
            out.append("Fix: check the marker sits on the star and its Radius covers it.")
    else:
        out.append("Star: not modelled and not excluded, so the star's own light is inside the measured halo.")
        out.append('Fix: put the star marker on the star and tick "Protect the star".')
    if p.fit is not None:
        n_used = int((p.valid & (p.rho <= p.rho_max)).sum())
        o = -p.fit.offset / s
        rec = ("{:.1f}x the noise of halo recovered from the background annulus".format(o) if o >= 0 else
               "the background annulus moved up by {:.1f}x the noise".format(-o))
        rej = ("{} of the {} measured rings ignored as outliers (usually the innermost, where the star is)".format(
            p.fit.rejected, n_used) if p.fit.rejected > 0 else "all {} measured rings used".format(n_used))
        out.append("Fit: curve fitted; {}, and {}.".format(rej, rec))
        sa = p.semi_axis
        if p.fit.rim is not None and sa > 0:
            out.append("Rim: the halo ends abruptly, over about {:.0f} px. The model was sharpened to follow that "
                       "edge, which is what keeps a thin dark ring from forming there.".format(p.fit.rim["width"] * sa))
        elif p.fit.rim_available is not None and settings.sharp_rim and sa > 0:
            out.append("Rim: the halo ends abruptly, over about {:.0f} px, but the sharpened model did not come "
                       "out usable - the ordinary one is in use.".format(p.fit.rim_available["width"] * sa))
        elif settings.sharp_rim and p.fit.rim is None and p.fit.rim_available is None:
            out.append('Rim: this halo fades out rather than ending abruptly, so "Sharp rim" had nothing to do.')
    elif settings.ring_fit:
        out.append("Fit: no curve could be fitted; the measured rings are {} as they stand.".format(
            "subtracted" if settings.subtracts else "used"))
    skirt_warn = (settings.subtracts and p.wing is not None and p.skirt is not None
                  and p.skirt["level"] > SKIRT_WARN * s and p.skirt["share"] > SKIRT_SHARE)
    if skirt_warn and not settings.tail < 1:
        out.append("Warning - the model still carries {:.1f}x the noise where the halo's edge ends (about {:.0f} px "
                   "out). With a star beside the halo that is often the star's glow, not halo, and taking it out to "
                   "where the model stops leaves a dark band just outside the halo.".format(
                       p.skirt["level"] / s, p.skirt["knee"] * p.semi_axis))
        out.append('Fix: if that band shows, lower Tail until it is gone - 0 to 0.3 is usual. Raising "Measure to" '
                   'makes it wider, not fainter.')
    if not skirt_warn and p.tail_excess > TAIL_WARN * s:
        out.append("Warning - past {:.1f}x the ellipse, where the model is already fading out, the halo still "
                   "averages {:.2f}x the noise.".format(p.tail_rho, p.tail_excess / s))
        out.append('Fix: raise "Measure to" until this warning clears - the model can only reach as far as the '
                   'measurement does.')
    if p.star_like:
        if p.star_leaning:
            out.append("Warning - the measured halo carries about {:.0f}% more light on the star's side of the "
                       "ellipse than opposite it, so it is mostly the star being measured.".format(100 * p.star_lean))
        else:
            out.append("Warning - between {:.2f}x and {:.2f}x the ellipse the measured halo drops {:.0f}x: a star's "
                       "falloff, not a halo's, so the star's wings are being measured as halo.".format(
                           p.star_like_from, p.star_like_to, p.star_like_ratio))
        lever = "lower Strength" if settings.subtracts else "lower the Midtones balance"
        if not settings.star_model:
            fix = 'turn on "Model the star", then ' + lever
        elif p.star is not None:
            fix = lever
        else:
            fix = "put the star marker on the star, then " + lever
        corr = settings.subtracts or settings.profile_mask
        if p.star_centred and corr:
            fix = ("press Auto fit - a halo is usually not centred on its star, and an ellipse that is measures "
                   "the star's glow instead; if this stays, " + fix)
        out.append("Fix: {}{}.".format(fix, "; the middle of the ellipse is going below the background" if corr else ""))
    if (p.fit is not None and p.fit.rim_available is not None and p.fit.rim is None and not settings.sharp_rim
            and p.semi_axis > 0):
        out.append("Warning - the halo ends abruptly, over about {:.0f} px, and the model cannot follow an edge "
                   "that sharp: it will leave a thin dark ring just outside the edge, with a faint bright rim just "
                   "inside.".format(p.fit.rim_available["width"] * p.semi_axis))
        out.append('Fix: tick "Sharp rim" - Strength cannot answer this one, because the two halves of the pair '
                   'need it moved opposite ways.')
    return out


# --------------------------------------------------------------------------
# Auto fit
# --------------------------------------------------------------------------
def _crossing_out(t, bw, level):
    """Outermost radius where profile ``t`` (list with None) crosses ``level``
    downward. -2: still above at the outermost bin; -1: never above."""
    s = -1
    for a in range(len(t) - 1, -1, -1):
        if t[a] is None:
            continue
        if t[a] >= level:
            if s < 0:
                return -2.0
            o, n = (a + 0.5) * bw, (s + 0.5) * bw
            r_, l_ = t[a], t[s]
            return o + ((r_ - level) / (r_ - l_) if r_ > l_ else 0.0) * (n - o)
        s = a
    return -1.0


def _edge_out(t, counts, bw, noise):
    s = len(t)
    if s < 8 or not noise > 0 or not bw > 0:
        return None
    o = s - 1
    while o >= 0 and t[o] is None:
        o -= 1
    tail = [t[e] for e in range(int(math.floor(0.75 * (o + 1))), o + 1) if t[e] is not None]
    if len(tail) < 3:
        return None
    lev = _median(tail)

    def sl(e):
        if e < 1 or e > s - 2 or t[e - 1] is None or t[e + 1] is None:
            return None
        return (t[e - 1] - t[e + 1]) / (2 * bw)

    cands = [(e, sl(e)) for e in range(1, s - 1)]
    cands = sorted([c for c in cands if c[1] is not None and c[1] > 0], key=lambda c: -c[1])
    used = [False] * s
    tries = 0
    for at, f in cands:
        if tries >= AF_EDGE_TRIES:
            break
        if used[at]:
            continue
        tries += 1
        d = p = at
        while (v := sl(d - 1)) is not None and v >= 0.5 * f:
            d -= 1
        while (v := sl(p + 1)) is not None and v >= 0.5 * f:
            p += 1
        for e in range(max(0, d - 1), min(s - 1, p + 1) + 1):
            used[e] = True
        if p <= d:
            continue
        g, M = t[d - 1], t[p + 1]
        drop = g - M
        span = max(3, 2 * (p - d + 1))
        after = [t[e] for e in range(p + 1, min(s, p + span + 1)) if t[e] is not None]
        x = _median(after) if len(after) >= 3 else M
        if x - lev > AF_EDGE_SETTLE * noise:
            continue
        cm = _median([counts[e] if counts[e] > 0 else 0 for e in range(d - 1, p + 2)])
        P = 1.253 * noise / math.sqrt(cm) if cm > 0 else noise
        if drop < AF_EDGE_SNR * P:
            continue
        top = max([g] + [t[e] for e in range(d - 1, s) if t[e] is not None])
        if drop < AF_EDGE_DROP * (top - lev):
            continue
        half = 0.5 * (g + x)
        F = d - 1
        while F < p + 1 and t[F + 1] > half:
            F += 1
        y_, b_ = t[F], t[F + 1]
        frac = max(0.0, min(1.0, (y_ - half) / (y_ - b_))) if (b_ is not None and y_ != b_) else 0.0
        return dict(at=(F + 0.5 + frac) * bw, drop=drop)
    return None


def _fit_centered_ellipse(x, y):
    x = np.asarray(x)
    y = np.asarray(y)
    if x.size < 5:
        return None
    A = np.column_stack([x * x, x * y, y * y])
    try:
        sol, *_ = np.linalg.lstsq(A, np.ones(x.size), rcond=None)
    except np.linalg.LinAlgError:
        return None
    m, p, d = sol
    g = m + d
    M = m * d - 0.25 * p * p
    if not (M > 0 and g > 0):
        return None
    Aq = math.sqrt(max(0.0, 0.25 * g * g - M))
    w = 0.5 * g + Aq
    S = 0.5 * g - Aq
    if not S > 0:
        return None
    if abs(p) > 1e-14:
        vx, vy = 0.5 * p, S - m
    elif m <= d:
        vx, vy = 1.0, 0.0
    else:
        vx, vy = 0.0, 1.0
    return dict(a=1 / math.sqrt(S), b=1 / math.sqrt(w), phi=math.atan2(vy, vx))


def _rim_center_offset(x, y):
    n = len(x)
    if n < AF_RIM_RECENTER_MIN:
        return None
    x = np.asarray(x)
    y = np.asarray(y)
    rr = np.hypot(x, y)
    if not (rr > 0).all():
        return None
    if math.hypot((x / rr).sum(), (y / rr).sum()) / n > AF_RIM_RECENTER_SPREAD:
        return None
    Am = np.column_stack([x * x, x * y, y * y, x, y])
    try:
        sol, *_ = np.linalg.lstsq(Am, np.ones(n), rcond=None)
    except np.linalg.LinAlgError:
        return None
    r_, l_, h_ = 2 * sol[0], sol[1], 2 * sol[2]
    u = r_ * h_ - l_ * l_
    if not (u > 0 and r_ + h_ > 0):
        return None
    return ((-sol[3] * h_ + sol[4] * l_) / u, (-sol[4] * r_ + sol[3] * l_) / u)


def _norm_angle(t):
    e = math.fmod(t, math.pi)
    if e >= 0.5 * math.pi:
        e -= math.pi
    elif e < -0.5 * math.pi:
        e += math.pi
    return e


def _mask_profile(t, sigma):
    if sigma <= 0:
        return 1.0 if t >= 0 else 0.0
    return 0.5 * float(_erfc(-t / (math.sqrt(2) * sigma)))


def _choose_star(blobs, base, top, cx, cy, emin, W, H):
    """The star a halo belongs to: bright, and - off the optical axis - where a
    reflection's geometry puts it (displaced from the halo centre toward the
    frame centre, by a fraction of the halo's size)."""
    if not blobs or not top > base:
        return None
    lx, ly = cx - 0.5 * W, cy - 0.5 * H
    off = math.hypot(lx, ly)
    half_diag = 0.5 * math.hypot(W, H)
    use_geo = off > AF_STAR_ON_AXIS * max(W, H) and half_diag > 0 and emin > 0
    ex, ey, tol = cx, cy, 1.0
    if use_geo:
        t = AF_STAR_FIELD_OFFSET * emin * min(1.0, off / half_diag)
        ex -= t * lx / off
        ey -= t * ly / off
        tol = max(AF_STAR_GEOMETRY_MIN, AF_STAR_GEOMETRY_TOL * emin)
    best, best_s = None, -1.0
    for bl in blobs:
        sc = max(0.0, min(1.0, (bl["peak"] - base) / (top - base)))
        if use_geo:
            g = math.exp(-0.5 * ((bl["x"] - ex) ** 2 + (bl["y"] - ey) ** 2) / (tol * tol))
            sc = (1 - AF_STAR_GEOMETRY_W) * sc + AF_STAR_GEOMETRY_W * g
        if sc > best_s:
            best, best_s = bl, sc
    return best


def _glow_explains(img3, star_xy, geo, blank):
    """How much of the halo-region scatter is left once the star's glow (rings
    about the star) and an elliptical halo are both taken out - small means
    the star-glow + off-centre-halo picture explains the light."""
    H, W, C = img3.shape
    gs = AF_GLOW_SECTORS
    sx, sy = star_xy
    big = max(geo["a"], geo["b"])
    sep = math.hypot(geo["cx"] - sx, geo["cy"] - sy)
    sky_in = sep + AF_GLOW_SKY_IN * big
    sky_out = sep + AF_GLOW_SKY_OUT * big + 4
    x0 = max(0, int(math.floor(min(geo["cx"], sx) - sky_out)))
    x1 = min(W, int(math.ceil(max(geo["cx"], sx) + sky_out)))
    y0 = max(0, int(math.floor(min(geo["cy"], sy) - sky_out)))
    y1 = min(H, int(math.ceil(max(geo["cy"], sy) + sky_out)))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    step = 1
    while math.ceil((x1 - x0) / step) * math.ceil((y1 - y0) / step) > AF_MAX_SAMPLES:
        step += 1
    xs = np.arange(x0, x1, step)
    ys = np.arange(y0, y1, step)
    nch = min(3, C)
    lum = img3[np.ix_(ys, xs, np.arange(nch))].astype(np.float64).mean(axis=2)
    XX, YY = np.meshgrid(xs.astype(np.float64), ys.astype(np.float64))
    X, Y, S = XX.ravel(), YY.ravel(), lum.ravel()
    d = np.hypot(X - sx, Y - sy)
    keep = d >= blank
    X, Y, S, d = X[keep], Y[keep], S[keep], d[keep]
    c, s = math.cos(geo["phi"]), math.sin(geo["phi"])
    u = ((X - geo["cx"]) * c + (Y - geo["cy"]) * s) / geo["a"]
    v = ((Y - geo["cy"]) * c - (X - geo["cx"]) * s) / geo["b"]
    R = np.hypot(u, v)
    sky = np.nonzero(d >= sky_in)[0]
    if sky.size >= 100:
        t = _thin(sky, MAX_FIT_PTS)
        pl = fit_plane(X[t], Y[t], S[t], sx, sy)
        if pl is not None:
            S = S - pl(X, Y)
    nr = int(math.floor(d.max() / 2)) + 1 if d.size else 1
    ri = np.floor(d / 2).astype(np.int64)
    sec = np.minimum(np.floor((np.arctan2(Y - sy, X - sx) + math.pi) * gs / (2 * math.pi)).astype(np.int64), gs - 1)
    mE, cE = _group_median(ri, S, nr)
    E = np.where(cE >= 5, mE, np.nan)
    mC, cC = _group_median(ri * gs + sec, S, nr * gs)
    mC = mC.reshape(nr, gs)
    cC = cC.reshape(nr, gs)
    Cg = np.full(nr, np.nan)
    for e in range(nr):
        vals = np.sort(mC[e][cC[e] >= 4])
        if vals.size >= math.ceil(0.75 * gs):
            Cg[e] = vals[min(AF_GLOW_ORDER, vals.size - 1)]
    small = min(geo["a"], geo["b"])
    Ibw = 2.0 / small
    Nb = int(math.ceil(AF_GLOW_BAND_OUT / Ibw)) + 2
    bi = np.floor(R / Ibw).astype(np.int64)
    okb = (~np.isnan(Cg[ri])) & (bi < Nb)
    mO, cO = _group_median(bi[okb], (S - Cg[ri])[okb], Nb)
    O = np.where(cO >= 5, mO, np.nan)
    band = (R <= AF_GLOW_BAND_OUT) & ~np.isnan(E[ri]) & ~np.isnan(Cg[ri]) & (bi < Nb)
    band &= ~np.isnan(O[np.minimum(bi, Nb - 1)])
    if band.sum() < 100:
        return None
    B1 = S[band] - E[ri[band]]
    L1 = S[band] - Cg[ri[band]] - O[bi[band]]
    u_ = _mad_sigma(B1)
    return _mad_sigma(L1) / u_ if u_ > 0 else None


def _glow_look(img3, star_xy, blank, start, opts):
    o2 = dict(opts)
    o2["glow"] = dict(x=star_xy[0], y=star_xy[1], blank=blank)
    g = start
    last = None
    for _ in range(AF_GLOW_PASSES):
        r = _fit_pass(img3, g, o2)
        if not r["ok"]:
            return None
        dphi = abs(_norm_angle(r["phi"] - g["phi"]))
        ecc = 1 - min(r["a"], r["b"]) / max(r["a"], r["b"])
        ch = max(abs(r["cx"] - g["cx"]) / g["a"], abs(r["cy"] - g["cy"]) / g["b"],
                 abs(r["a"] - g["a"]) / g["a"], abs(r["b"] - g["b"]) / g["b"], dphi * ecc * 2)
        last = r
        g = dict(cx=r["cx"], cy=r["cy"], a=r["a"], b=r["b"], phi=r["phi"])
        if ch < AF_GLOW_SETTLED:
            break
    ex = _glow_explains(img3, star_xy, last, blank)
    if ex is None or ex > AF_GLOW_EXPLAIN:
        return None
    return last, ex


def _glow_fit(img3, res, opts):
    """When the fitted halo sits on its star, check whether the light is in
    fact the star's own glow with the real halo off-centre."""
    if opts.get("method") == "midtones":
        return None
    if res.get("star_x") is None or res.get("star_y") is None or not (res.get("star_radius") or 0) > 0:
        return None
    emin = min(res["a"], res["b"])
    if math.hypot(res["cx"] - res["star_x"], res["cy"] - res["star_y"]) > AF_GLOW_TRIGGER * emin:
        return None
    if res.get("rim_is_edge"):
        return None
    sxy = (res["star_x"], res["star_y"])
    rad0 = AF_GLOW_START * max(res["a"], res["b"])
    start = dict(cx=sxy[0], cy=sxy[1], a=rad0, b=rad0, phi=0.0)
    blanks = [res["star_radius"]]
    p = _fit_pass(img3, start, opts)
    if p["ok"] and (p.get("star_radius") or 0) > 0 and abs(p["star_radius"] - res["star_radius"]) > 1:
        blanks.append(p["star_radius"])
    best, best_e = None, None
    for bl in blanks:
        r = _glow_look(img3, sxy, bl, start, opts)
        if r is not None and (best is None or r[1] < best_e):
            best, best_e = r
    return best


def _fit_pass(img3, g0: dict, opts: dict) -> dict:
    notes: list[str] = []

    def fail(msg, reason=""):
        notes.append(msg)
        return dict(ok=False, reason=reason, notes=notes, **g0)

    if g0["a"] < 2 or g0["b"] < 2:
        return fail("the marked ellipse is too small to fit.")
    Hh, Ww, C = img3.shape
    nch = min(3, C)
    c0, s0 = math.cos(g0["phi"]), math.sin(g0["phi"])
    ex = math.sqrt((g0["a"] * c0) ** 2 + (g0["b"] * s0) ** 2)
    ey = math.sqrt((g0["a"] * s0) ** 2 + (g0["b"] * c0) ** 2)
    x0 = max(0, int(math.floor(g0["cx"] - AF_ROI_RHO * ex)))
    x1 = min(Ww, int(math.ceil(g0["cx"] + AF_ROI_RHO * ex)))
    y0 = max(0, int(math.floor(g0["cy"] - AF_ROI_RHO * ey)))
    y1 = min(Hh, int(math.ceil(g0["cy"] + AF_ROI_RHO * ey)))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return fail("the marked region lies (almost) entirely outside the image.")
    d_, p_ = x1 - x0, y1 - y0
    step = 1
    while math.ceil(d_ / step) * math.ceil(p_ / step) > AF_MAX_SAMPLES:
        step += 1
    xs = np.minimum(x0 + np.arange(math.ceil(d_ / step)) * step, x1 - 1)
    ys = np.minimum(y0 + np.arange(math.ceil(p_ / step)) * step, y1 - 1)
    Mx, My = xs.size, ys.size
    sub = img3[np.ix_(ys, xs, np.arange(nch))].astype(np.float64)
    XX, YY = np.meshgrid(xs.astype(np.float64), ys.astype(np.float64))
    T_ = XX.ravel()
    Y_ = YY.ravel()
    chans = sub.reshape(-1, nch)
    R_ = chans.mean(axis=1)

    def ell(cx, cy, a, b, phi):
        c, s = math.cos(phi), math.sin(phi)
        dx, dy = T_ - cx, Y_ - cy
        u = (dx * c + dy * s) / a
        v = (dy * c - dx * s) / b
        return np.hypot(u, v), np.arctan2(v, u)

    Hrho, _ = ell(g0["cx"], g0["cy"], g0["a"], g0["b"], g0["phi"])
    ann = np.nonzero((Hrho >= AF_ANN_IN) & (Hrho <= AF_ANN_OUT))[0]
    if ann.size < 100:
        return fail("not enough background around the selection - too little of the surrounding annulus lies "
                    "inside the image.")
    plane = fit_plane(T_[_thin(ann, MAX_FIT_PTS)], Y_[_thin(ann, MAX_FIT_PTS)], R_[_thin(ann, MAX_FIT_PTS)],
                      g0["cx"], g0["cy"])
    if plane is None or plane.count < 100:
        return fail("could not fit a clean background around the selection.")
    if plane.noise <= 0:
        plane.noise = 1e-8
    noise = plane.noise
    b_ = R_ - plane(T_, Y_)
    glow = opts.get("glow")
    keep_s = np.ones(T_.size, dtype=bool)
    if glow is not None:
        # the star's own glow: per ring about the star, the second-dimmest of
        # 16 directions, made non-increasing outward, then taken out
        gs = AF_GLOW_SECTORS
        ring_w = max(2, step)
        dist = np.hypot(T_ - glow["x"], Y_ - glow["y"])
        blank = dist < glow["blank"]
        keep_s = ~blank
        nr = int(math.floor(dist.max() / ring_w)) + 1
        sec = np.minimum(np.floor((np.arctan2(Y_ - glow["y"], T_ - glow["x"]) + math.pi) * gs / (2 * math.pi))
                         .astype(np.int64), gs - 1)
        ri = np.floor(dist / ring_w).astype(np.int64)
        mg, cg = _group_median(ri[keep_s] * gs + sec[keep_s], b_[keep_s], nr * gs)
        mg = mg.reshape(nr, gs)
        cg = cg.reshape(nr, gs)
        prof_g = [None] * nr
        for e in range(nr):
            vals = np.sort(mg[e][cg[e] >= 4])
            if vals.size >= math.ceil(0.75 * gs):
                prof_g[e] = max(0.0, float(vals[min(AF_GLOW_ORDER, vals.size - 1)]))
        first = next((e for e in range(nr) if prof_g[e] is not None), -1)
        if first < 0:
            return fail("the star's glow could not be measured around it.")
        for e in range(nr):
            if e <= first:
                prof_g[e] = prof_g[first]
            elif prof_g[e] is None or prof_g[e] > prof_g[e - 1]:
                prof_g[e] = prof_g[e - 1]
        pg = np.array(prof_g)
        tpos = dist / ring_w - 0.5
        i0 = np.clip(np.floor(tpos).astype(np.int64), 0, nr - 1)
        i1 = np.minimum(i0 + 1, nr - 1)
        fr = np.clip(tpos - i0, 0.0, 1.0)
        b_ = b_ - (pg[i0] + (pg[i1] - pg[i0]) * fr)
    I, N = g0["cx"], g0["cy"]
    # -- halo centroid (not with the glow taken out: the light is the star's)
    if glow is None:
        body = Hrho < AF_CENTROID_BODY_OUT
        u_ = ((T_ - g0["cx"]) * c0 + (Y_ - g0["cy"]) * s0) / g0["a"]
        v_ = ((Y_ - g0["cy"]) * c0 - (T_ - g0["cx"]) * s0) / g0["b"]
        ang_b = np.arctan2(v_, u_)
        ns = AF_CENTROID_BODY_NS
        hsec = np.minimum(np.floor((ang_b + math.pi) / (2 * math.pi) * ns).astype(np.int64), ns - 1)
        medb, cntb = _group_median(hsec[body], b_[body], ns)
        sect_meds = medb[cntb >= 30]
        level = _quantile(sect_meds, AF_CENTROID_BODY_Q) if sect_meds.size >= max(4, ns / 2) else 0.0
        vgate = level >= AF_CENTROID_KGATE * noise
        if not vgate:
            nb_ = int(body.sum())
            sig = 1.253 * noise / math.sqrt(max(1.0, nb_ / ns))
            if level < AF_BODY_KSIG * sig:
                return fail("no halo could be measured inside the marking - widen the rough marking and try again.",
                            "grow")
        pts = np.nonzero((Hrho < 1.25) & (b_ > AF_CENTROID_KGATE * noise))[0] if vgate else np.array([], np.int64)
        if pts.size >= 30:
            cap = _quantile(b_[pts], 0.9)
            ox, oy = g0["cx"], g0["cy"]
            moved = False
            for _ in range(3):
                mx, my = 2 * ox - T_[pts], 2 * oy - Y_[pts]
                ok = (mx >= x0) & (mx <= x1 - 1) & (my >= y0) & (my <= y1 - 1)
                wv = np.minimum(b_[pts][ok], cap)
                sw = wv.sum()
                if sw <= 0:
                    break
                ox, oy = (wv * T_[pts][ok]).sum() / sw, (wv * Y_[pts][ok]).sum() / sw
                moved = True
            if moved:
                if abs(ox - g0["cx"]) <= g0["a"] and abs(oy - g0["cy"]) <= g0["b"]:
                    I, N = ox, oy
                else:
                    notes.append("the halo centroid landed suspiciously far from the marked center - center kept as "
                                 "marked.")
        elif vgate:
            notes.append("little excess signal inside the marking - center kept as marked.")
        else:
            notes.append("the halo is fainter per pixel than the noise, so its center could not be weighed from the "
                         "light - the marked center was kept. Check where it ended up.")
    Hrho, Htheta = ell(I, N, g0["a"], g0["b"], g0["phi"])
    O = AF_SECTORS
    Bm = 0.5 * (g0["a"] + g0["b"])
    L = max(16, min(64, int(math.floor(AF_RHO_MAX * Bm / (2 * step)))))
    D = AF_RHO_MAX / L
    inr = (Hrho < AF_RHO_MAX) & keep_s
    bi = np.floor(Hrho[inr] / D).astype(np.int64)
    si = np.minimum(np.floor((Htheta[inr] + math.pi) / (2 * math.pi) * O).astype(np.int64), O - 1)
    medX, cntX = _group_median(bi, b_[inr], L)
    U = _smooth_profile([float(medX[t]) if cntX[t] >= 5 else None for t in range(L)])
    medG, cntG = _group_median(si * L + bi, b_[inr], O * L)
    W = [U[t] for t in range(L) if 0.1 <= (t + 0.5) * D <= 1.05 and U[t] is not None]
    if len(W) < 4:
        return fail("the marked region is too small to profile.")
    z = _quantile(W, 0.75)
    if z < noise:
        return fail("no significant halo excess above the local background - nothing to fit.")
    nonzero = cntG[cntG > 0]
    Ysc = 1.253 * noise / math.sqrt(max(1.0, _median(nonzero) if nonzero.size else 1.0))
    V = max(AF_RIM_KSCATTER * Ysc, AF_EDGE_FRACTION * z)
    q = _crossing_out(U, D, V) if glow is None else 0.0
    if q == -2:
        return fail("the halo appears to extend past the search region - widen the rough marking and try again.",
                    "grow")
    if q < 0:
        return fail("could not locate the halo rim.")
    K = max(AF_RIM_ZONE, 1.1 * q)
    Z = glow is None and K <= AF_RHO_MAX - 4 * D

    def sector_prof(o):
        return _smooth_profile([float(medG[o * L + t]) if cntG[o * L + t] >= 4 else None for t in range(L)])

    if Z:
        diffs = []
        for o in range(O):
            sp = sector_prof(o)
            for e in range(L):
                if U[e] is not None and sp[e] is not None and (e + 0.5) * D >= K:
                    diffs.append(sp[e] - U[e])
        if len(diffs) >= 16:
            V = min(max(AF_RIM_KSCATTER * max(_mad_sigma(diffs), Ysc), AF_EDGE_FRACTION * z), 0.5 * z)
        else:
            Z = False
    rim_is_edge = False
    if glow is None:
        j = _crossing_out(U, D, V)
        if j == -2:
            return fail("the halo appears to extend past the search region - widen the rough marking and try "
                        "again.", "grow")
        if j < 0:
            return fail("could not locate the halo rim.")
        edge = _edge_out(U, cntX.tolist(), D, noise)
        rim_is_edge = edge is not None and abs(edge["at"] - j) <= AF_GLOW_EDGE_NEAR * j
    else:
        j = -1.0
    tight = glow is None and (j > AF_RIM_GROW_AT or not Z)
    mid_m = None
    inner = _thin(np.nonzero(Hrho < 0.5 * j)[0], MAX_FIT_PTS) if glow is None else np.array([], np.int64)
    if inner.size >= 30:
        sv = AutoStats.clipped_median(R_[inner])
        bg = _median(plane(T_[inner], Y_[inner]))
        if 0 < sv < 1 and 0 < bg < 1 and sv > bg + 0.5 * noise:
            mid_m = max(0.02, min(0.98, solve_midtone(sv, bg)))
    tt = plane(I, N)
    it_lev = None
    if mid_m is not None:
        def dark(x):
            return x - float(mtf(np.array([x]), mid_m)[0])
        it_lev = 0.5 * dark(tt)
        for _ in range(4):
            it_lev = 0.5 * dark(tt + it_lev)
        it_lev = min(max(it_lev, 1.5 * noise), 0.8 * z)
    at_r = j
    st = [-math.pi + (t + 0.5) * (2 * math.pi / O) for t in range(O)]
    rims = {}
    for o in range(O):
        if glow is None:
            rv = _crossing_out(sector_prof(o), D, V)
        else:
            eo = _edge_out(sector_prof(o), [int(cntG[o * L + t]) for t in range(L)], D, noise)
            rv = eo["at"] if eo is not None else -1.0
        if rv > 0:
            rims[o] = rv
    if glow is not None:
        if len(rims) < max(6, O / 2):
            return fail("no edge of a halo could be found once the star's glow was taken out.")
        j = _median(list(rims.values()))
        at_r = j
    lt = ht = None
    ut = g0["phi"]
    ok_geo = False
    if len(rims) >= max(6, O / 2):
        vals = list(rims.values())
        med = _median(vals)
        tol = max(4.4478 * _median([abs(v - med) for v in vals]), 0.08)
        px, py = [], []
        for o, rv in rims.items():
            if abs(rv - med) > tol:
                continue
            ax = rv * g0["a"] * math.cos(st[o])
            ay = rv * g0["b"] * math.sin(st[o])
            px.append(ax * c0 - ay * s0)
            py.append(ax * s0 + ay * c0)
        if len(px) >= max(6, O / 2):
            dx = dy = 0.0
            far = False
            off = _rim_center_offset(px, py)
            if off is not None:
                tol_c = (AF_STAR_FIELD_OFFSET if glow is not None else AF_RIM_RECENTER) * min(g0["a"], g0["b"])
                if math.hypot(*off) > tol_c:
                    far = True
                else:
                    dx, dy = off
                    px = [v - dx for v in px]
                    py = [v - dy for v in py]
            el = _fit_centered_ellipse(px, py)
            if el is not None and el["b"] >= 2 and el["a"] <= AF_ROI_RHO * max(g0["a"], g0["b"]):
                lt, ht, ut = el["a"], el["b"], _norm_angle(el["phi"])
                ok_geo = True
                I += dx
                N += dy
                if far:
                    notes.append("the halo rim implied a center far from the marked one - too far to believe, so "
                                 "the center was left where the halo's light put it. Check it.")
                if (lt - ht) / lt < 0.06:
                    ex_, ey_ = I - Ww / 2, N - Hh / 2
                    ut = _norm_angle(math.atan2(ey_, ex_)) if math.hypot(ex_, ey_) > 0.02 * max(Ww, Hh) else 0.0
    if not ok_geo and glow is not None:
        return fail("the halo's edge could not be fitted once the star's glow was taken out.")
    if not ok_geo:
        lt, ht, ut = g0["a"] * at_r, g0["b"] * at_r, g0["phi"]
        notes.append("the halo rim is partly obstructed - the marked aspect ratio was kept and only the size was "
                     "fitted.")
    midtones_mode = opts.get("method") == "midtones"
    if midtones_mode and it_lev is not None:
        tq = _crossing_out(U, D, it_lev)
        if 0 < tq < at_r:
            f_ = max(0.2, tq / at_r)
            lt *= f_
            ht *= f_
            notes.append("the midtones correction darkens whatever its mask covers, so the ellipse stops at {}% of "
                         "the halo's measured rim ({} px). Fit again if you switch to subtraction, which wants the "
                         "whole halo.".format(_jround(100 * f_), _jround(at_r * 0.5 * (g0["a"] + g0["b"]))))
            at_r *= f_
    if lt < 2 or ht < 2:
        return fail("the fitted halo collapsed to (almost) nothing - probably there is no elliptical halo here.")
    # -- feathering
    dt = 0.5 * (g0["a"] + g0["b"])
    Mt = z
    if glow is not None:
        lev = [U[e] for e in range(L) if U[e] is not None and AF_SIGMA_INNER * at_r <= (e + 0.5) * D < at_r]
        if len(lev) >= 2:
            Mt = _quantile(lev, 0.75)
    pp, mm = [], []
    for t in range(L):
        e = (t + 0.5) * D
        if U[t] is None or e < AF_SIGMA_INNER * at_r:
            continue
        if midtones_mode and mid_m is not None:
            ev = max(0.0, U[t])
            dk = (tt + ev) - float(mtf(np.array([tt + ev]), mid_m)[0])
            ratio = ev / dk if dk > 1e-12 else 1.0
        else:
            ratio = U[t] / Mt if Mt > 0 else 0.0
        pp.append((at_r - e) * dt)
        mm.append(max(0.0, min(1.0, ratio)))
    if len(pp) >= 5:
        lo_s, hi_s = 1.0, max(2.0, 0.8 * at_r * dt)
        best_s, best_e = lo_s, -1.0
        for o in range(61):
            sg = lo_s * math.exp(math.log(hi_s / lo_s) * o / 60)
            err = sum((mm[k] - _mask_profile(pp[k], sg)) ** 2 for k in range(len(pp)))
            if best_e < 0 or err < best_e:
                best_e, best_s = err, sg
        sigma = best_s
    else:
        sigma = 0.25 * min(lt, ht)
    cap_s = 0.6 * min(lt, ht)
    if sigma > cap_s:
        if sigma > 1.25 * cap_s:
            notes.append("the halo rim is very soft - feathering was capped at 60% of the smaller semi-axis.")
        sigma = cap_s
    sigma = max(0.5, min(opts.get("max_sigma", MAX_SIGMA), sigma))
    # -- midtones (inner median vs background)
    Trho, Tth = ell(I, N, lt, ht, ut)
    interior = _thin(np.nonzero(Trho < AF_INTERIOR_RHO)[0], MAX_FIT_PTS)
    outer = _thin(np.nonzero((Trho >= 1.25) & (Trho <= 2.0))[0], MAX_FIT_PTS)
    mids = None
    mid_linked = None
    if glow is not None:
        pass
    elif interior.size < 30 or outer.size < 100:
        notes.append("too little clean area to estimate midtones - midtones left unchanged.")
    else:
        def mid_of(vals):
            pl = fit_plane(T_[outer], Y_[outer], vals[outer], I, N)
            if pl is None:
                return None
            o = AutoStats.clipped_median(vals[interior])
            n = _median(pl(T_[interior], Y_[interior]))
            if not (0 < o < 1 and 0 < n < 1) or o <= n + 0.5 * pl.noise:
                return None
            return max(0.02, min(0.98, solve_midtone(o, n)))
        mid_linked = mid_of(R_) if nch > 1 else None
        mids = [mid_of(chans[:, c]) for c in range(nch)]
        if nch == 1:
            mid_linked = mids[0]
        if mid_linked is None and not any(m is not None for m in mids):
            mids = None
            notes.append("the halo is not measurably brighter than its background - midtones left unchanged.")
    # -- star inside the halo
    star_x = star_y = star_r = None
    found = False
    inside = np.nonzero(Trho < 1)[0] if glow is None else np.array([], np.int64)
    if glow is not None:
        star_x, star_y, star_r, found = glow["x"], glow["y"], glow["blank"], True
    if inside.size >= 30:
        b2 = b_.reshape(My, Mx)
        med3 = ndimage.median_filter(b2, size=3, mode="nearest").ravel()
        o_ = med3[inside]
        base = _median(o_)
        top = float(o_.max())
        if top - base > max(8 * noise, 0.5 * z):
            half = base + 0.5 * (top - base)
            cand = inside[o_ >= half]
            cv = med3[cand]
            order = np.argsort(-cv)
            cand, cv = cand[order], cv[order]
            rad = max(8, 4 * step)
            taken = np.zeros(cand.size, bool)
            blobs = []
            for k in range(cand.size):
                if taken[k]:
                    continue
                dx = T_[cand] - T_[cand[k]]
                dy = Y_[cand] - Y_[cand[k]]
                grp = (~taken) & (dx * dx + dy * dy <= rad * rad)
                taken |= grp
                wv = cv[grp] - base
                sw = wv.sum()
                if sw > 0:
                    bx = (wv * T_[cand[grp]]).sum() / sw
                    by = (wv * Y_[cand[grp]]).sum() / sw
                    var = max(0.0, (wv * (T_[cand[grp]] ** 2 + Y_[cand[grp]] ** 2)).sum() / sw - bx * bx - by * by)
                    blobs.append(dict(x=bx, y=by, peak=float(cv[k]), spread=math.sqrt(var)))
            bst = _choose_star(blobs, base, top, I, N, min(lt, ht), Ww, Hh)
            if bst is not None:
                near = np.nonzero((T_[inside] - bst["x"]) ** 2 + (Y_[inside] - bst["y"]) ** 2 <= 4 * rad * rad)[0]
                wv = np.maximum(o_[near] - half, 0.0)
                sw = wv.sum()
                star_x = (wv * T_[inside][near]).sum() / sw if sw > 0 else bst["x"]
                star_y = (wv * Y_[inside][near]).sum() / sw if sw > 0 else bst["y"]
                found = True
                emin = min(lt, ht)
                max_sr = opts.get("max_star_radius", MAX_STAR_RADIUS)
                star_r = max(2.0, min(1.6 * bst["spread"] + 1, 0.8 * emin, max_sr))
                reach = 0.7 * emin
                dstep = max(2, step)
                nb_ = int(math.floor(reach / dstep))
                if nb_ >= 4:
                    dd = np.hypot(T_ - star_x, Y_ - star_y)
                    ok = dd < reach
                    ki = np.floor(dd[ok] / dstep).astype(np.int64)
                    ok2 = ki < nb_
                    pm, pc = _group_median(ki[ok2], b_[ok][ok2], nb_)
                    rr2, vv, cc = [], [], []
                    for e in range(int(math.floor(AF_STAR_SURFACE_IN * nb_)), nb_):
                        if pc[e] >= 3:
                            rr2.append(((e + 0.5) * dstep) ** 2)
                            vv.append(pm[e])
                            cc.append(pc[e])
                    if len(rr2) >= 5:
                        ra, va = np.array(rr2), np.array(vv)
                        det = ra.size * (ra * ra).sum() - ra.sum() ** 2
                        if abs(det) > 1e-24:
                            hh = (ra.size * (ra * va).sum() - ra.sum() * va.sum()) / det
                            ff = (va.sum() - hh * ra.sum()) / ra.size
                            sc = max(_mad_sigma(va - (ff + hh * ra)), 1.253 * noise / math.sqrt(max(1, _median(cc))))
                            if ff + hh * dstep * dstep * 0.25 > 0:
                                for e in range(nb_ - 1, 0, -1):
                                    if pc[e] < 3:
                                        continue
                                    rr_ = (e + 0.5) * dstep
                                    surf = ff + hh * rr_ * rr_
                                    if pm[e] - surf >= AF_STAR_KSURFACE * sc and pm[e] - surf >= AF_STAR_FRACTION * surf:
                                        star_r = max(star_r, min(1.15 * (e + 1) * dstep + 1, 0.8 * emin, max_sr))
                                        break
    if not found:
        notes.append("no distinct star found inside the halo - star position and size left unchanged.")
    if glow is not None:
        return dict(ok=True, reason="", cx=I, cy=N, a=lt, b=ht, phi=ut, sigma=sigma, midtones=None,
                    midtone_linked=None, strength=None, strength_note=NOTE_STRENGTH_GLOW, star_x=star_x,
                    star_y=star_y, star_radius=star_r, tight=False, rim_is_edge=False, notes=notes)
    # -- strength from the thinnest side
    strength = None
    snote = None
    na = max(6, min(32, int(math.floor(0.5 * (lt + ht) / (3 * max(1, step))))))
    emin = min(lt, ht)
    start = 0.0
    if star_r is not None and emin > 0:
        start = (math.hypot(star_x - I, star_y - N) + AF_STRENGTH_STAR_PAD * star_r) / emin
    selr = (Trho >= start) & (Trho < 1)
    ri = np.floor(Trho[selr] * na).astype(np.int64)
    okr = (ri >= 0) & (ri < na)
    sec = np.clip(np.floor((Tth[selr] + math.pi) / (2 * math.pi) * O).astype(np.int64), 0, O - 1)
    cm, cc = _group_median(sec[okr] * na + ri[okr], b_[selr][okr], O * na)
    cell = np.where(cc >= AF_STRENGTH_MIN_CELL, cm, np.nan).reshape(O, na)
    ccr = cc.reshape(O, na)
    lev = np.full(na, np.nan)
    sig = np.full(na, np.nan)
    good = np.zeros(na, bool)
    for t in range(na):
        col = cell[:, t]
        okc = ~np.isnan(col)
        if okc.sum() >= AF_STRENGTH_MIN_SECTORS:
            lev[t] = np.median(col[okc])
            sig[t] = 1.253 * noise / math.sqrt(max(1.0, float(np.median(ccr[okc, t]))))
            good[t] = lev[t] >= AF_STRENGTH_KLEVEL * sig[t]
    ratios, errs = [], []
    if good.sum() >= AF_STRENGTH_MIN_BINS:
        for o in range(O):
            rr_ = [cell[o, t] / lev[t] for t in range(na) if good[t] and not np.isnan(cell[o, t])]
            if len(rr_) < AF_STRENGTH_MIN_BINS:
                continue
            ev = sum((sig[t] / lev[t]) ** 2 for t in range(na) if good[t] and not np.isnan(cell[o, t]))
            ratios.append(_median(rr_))
            errs.append(1.253 * math.sqrt(ev) / len(rr_))
    if len(ratios) < AF_STRENGTH_MIN_SECTORS:
        snote = NOTE_STRENGTH_FEW
    else:
        med = _median(ratios)
        lo = min(ratios)
        if med > 0 and lo > AF_STRENGTH_MIN_RATIO * med:
            e_ = _median(errs)
            gap = med - lo
            marg = AF_STRENGTH_KMARGIN * e_
            pad = marg * (marg * marg / (gap * gap) if gap > marg else 1.0)
            strength = min(1.0, (lo + pad) / med)
            if 1 - strength > AF_STRENGTH_KMARGIN * e_ / med:
                snote = NOTE_STRENGTH_UNEVEN
        else:
            snote = NOTE_STRENGTH_BAD
    return dict(ok=True, reason="", cx=I, cy=N, a=lt, b=ht, phi=ut, sigma=sigma, midtones=mids,
                midtone_linked=mid_linked, strength=strength, strength_note=snote, star_x=star_x,
                star_y=star_y, star_radius=star_r, tight=tight, rim_is_edge=rim_is_edge, notes=notes)


class AutoStats:
    @staticmethod
    def clipped_median(vals, iters=2, k=3.0):
        a = np.asarray(vals, np.float64)
        for t in range(iters + 1):
            m = np.median(a)
            s = 1.4826 * np.median(np.abs(a - m))
            if t >= iters or s <= 0:
                return float(m)
            keep = np.abs(a - m) <= k * s
            if keep.all() or keep.sum() < 8:
                return float(m)
            a = a[keep]
        return float(np.median(a))


def auto_fit(img, sel: HaloSelection, method="subtract") -> dict:
    """Measure the halo under a rough selection and propose ellipse, star,
    feathering, strength and midtones. Returns a dict with ``ok`` and ``notes``."""
    img3 = as3d(img)
    opts = dict(method=method, max_sigma=MAX_SIGMA, max_star_radius=MAX_STAR_RADIUS)
    g = dict(cx=sel.center_x(), cy=sel.center_y(), a=sel.semi_x(), b=sel.semi_y(), phi=sel.phi)
    res = _fit_pass(img3, g, opts)
    grown = 0
    while grown < 2:
        if not (res.get("tight") if res["ok"] else res["reason"] == "grow"):
            break
        grown += 1
        ng = dict(cx=g["cx"], cy=g["cy"], a=1.6 * g["a"], b=1.6 * g["b"], phi=g["phi"])
        r2 = _fit_pass(img3, ng, opts)
        r2["notes"] = res["notes"] + r2["notes"]
        if not r2["ok"]:
            if res["ok"]:
                res["notes"] = r2["notes"]
            else:
                res = r2
            if r2["reason"] == "grow":
                g = ng
                continue
            break
        r2["notes"].append("the marking was smaller than the halo - the search region was widened automatically.")
        res = r2
        g = ng
    if res["ok"]:
        dphi = abs(_norm_angle(res["phi"] - g["phi"]))
        ecc = 1 - min(res["a"], res["b"]) / max(res["a"], res["b"])
        change = max(abs(res["cx"] - g["cx"]) / g["a"], abs(res["cy"] - g["cy"]) / g["b"],
                     abs(res["a"] - g["a"]) / g["a"], abs(res["b"] - g["b"]) / g["b"], dphi * ecc * 2)
        if change > 0.05:
            r3 = _fit_pass(img3, dict(cx=res["cx"], cy=res["cy"], a=res["a"], b=res["b"], phi=res["phi"]), opts)
            if r3["ok"]:
                r3["notes"] = res["notes"] + r3["notes"]
                res = r3
            else:
                res["notes"].append("the refinement pass failed - kept the first fit.")
    if res["ok"]:
        gl = _glow_fit(img3, res, opts)
        if gl is not None:
            gl["notes"].append(NOTE_GLOW)
            res = gl
    seen = set()
    notes = []
    for n in res["notes"]:
        if n not in seen:
            seen.add(n)
            notes.append(n)
    if res["ok"] and res.get("strength_note"):
        notes.append(res["strength_note"])
    if res["ok"] and res.get("tight"):
        notes.append("the halo fills the region searched around the marking, so its background could not be "
                     "measured clear of it - the ellipse may be short. Mark the halo more generously and fit again.")
    out = dict(ok=res["ok"], notes=notes,
               L=_jround(res["cx"] - res["a"]), R=_jround(res["cx"] + res["a"]),
               T=_jround(res["cy"] - res["b"]), B=_jround(res["cy"] + res["b"]),
               angle_deg=math.degrees(_norm_angle(res["phi"])) if res["ok"] else None,
               sigma=res.get("sigma"), midtones=res.get("midtones"), midtone_linked=res.get("midtone_linked"),
               strength=res.get("strength"), star_x=res.get("star_x"), star_y=res.get("star_y"),
               star_radius=res.get("star_radius"))
    if out["ok"] and (out["R"] - out["L"] < 2 or out["B"] - out["T"] < 2):
        out["ok"] = False
        out["notes"].append("the fitted ellipse is degenerate.")
    return out
