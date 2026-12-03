# src/setiastro/saspro/lunar_elevation.py
# Copyright (c) Franklin Marek / SetiAstro (www.setiastro.com). GPLv3.
"""
Elevation overlay for lunar images: LOLA heights per image pixel, a colour
ramp, contour lines and their labels. Qt-free; shared by the Lunar Solver's
preview / annotated image and the 3D explorer page, so both show the same
colours and the same numbers.

Heights are km over the 1737.4 km reference sphere (the LOLA datum), the same
numbers the 3D explorer's cursor readout and the feature details show.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from setiastro.saspro import lunar_relief as LR

# Colour ramp, low to high: the purple-blue-green-yellow-red-white of the
# LOLA team's colour-coded topography. (position 0..1, R, G, B)
PALETTE_STOPS = (
    (0.00, 52, 18, 110),
    (0.14, 40, 60, 190),
    (0.30, 20, 150, 215),
    (0.45, 35, 175, 95),
    (0.60, 190, 210, 45),
    (0.72, 245, 190, 40),
    (0.85, 230, 95, 30),
    (0.95, 190, 35, 35),
    (1.00, 250, 230, 230),
)
SHADE_FLOOR = 0.3           # colour kept in black shadow: tint x (floor + (1-floor) x brightness)
CONTOUR_TARGET = 12         # about this many contour lines over the colour range
SMOOTH_KM = 1.0             # contours follow the terrain smoothed this much (LOLA noise, track gaps)
MIN_LOOP_CELLS = 10         # closed contours shorter than this (grid cells) are noise
MIN_GAP_PX = 12.0           # Auto keeps lines on typical slopes at least this far apart (image px)
LOLA16_KM = 2.0 * math.pi * LR.R_MOON / 360.0 / 16.0     # ~1.9 km per LDEM_16 cell
_NICE = (1.0, 2.0, 2.5, 5.0)
MINUS = "−"


def lut(n: int = 256) -> np.ndarray:
    """(n, 3) uint8 colour ramp."""
    st = np.asarray(PALETTE_STOPS, np.float64)
    t = np.linspace(0.0, 1.0, int(n))
    rgb = np.stack([np.interp(t, st[:, 0], st[:, k]) for k in (1, 2, 3)], 1)
    return np.clip(np.round(rgb), 0, 255).astype(np.uint8)


def _nice_at_least(x: float) -> float:
    """The smallest 1, 2, 2.5 or 5 x 10^k that is >= x."""
    x = max(float(x), 1e-9)
    e = math.floor(math.log10(x))
    for k in (e, e + 1):
        for m in _NICE:
            v = m * 10.0 ** k
            if v >= x * (1.0 - 1e-9):
                return v
    return 10.0 ** (e + 1)


def nice_interval(span_km: float, target: int = CONTOUR_TARGET, minimum_km: float = 0.025) -> float:
    """Contour interval (km) giving about `target` lines over span_km."""
    return max(_nice_at_least(float(span_km) / max(1, int(target))), float(minimum_km))


def auto_interval(grid: "HeightGrid", lo: float, hi: float, km_per_px: Optional[float] = None,
                  min_gap_px: float = MIN_GAP_PX) -> float:
    """Contour interval for Auto: about CONTOUR_TARGET lines over the colour
    range, widened until lines on typical slopes (75th percentile) are at
    least min_gap_px apart in the image -- a full disc's highlands packed
    0.5 km lines 7 px apart."""
    iv = nice_interval(hi - lo)
    if km_per_px:
        iv = max(iv, slope_interval(grid, km_per_px, min_gap_px))
    return iv


def slope_interval(grid: "HeightGrid", km_per_px: float, min_gap_px: float = MIN_GAP_PX) -> float:
    """The smallest interval that keeps lines on typical slopes (75th
    percentile) min_gap_px apart in the image; 0 when there is no slope."""
    hs = smoothed(grid, km_per_px)
    if np.isfinite(hs).sum() <= 16:
        return 0.0
    gy, gx = np.gradient(hs)
    p75 = float(np.nanpercentile(np.hypot(gx, gy), 75.0)) / grid.step     # km per image px
    return _nice_at_least(p75 * float(min_gap_px)) if p75 > 0 else 0.0


def label_every(interval: float, lo: float, hi: float) -> int:
    """Which contours carry height labels: the bold (index) ones, or every
    line when fewer than three bold levels fall inside the colour range."""
    n = index_every(interval)
    return n if len(contour_levels(lo, hi, interval * n)) >= 3 else 1


def index_every(interval: float) -> int:
    """Every n-th contour is an index contour (thicker, labelled): 4 for a
    2.5 x 10^k interval (so index lines fall on 1 x 10^k), else 5."""
    m = float(interval) / 10.0 ** math.floor(math.log10(float(interval)) + 1e-9)
    return 4 if abs(m - 2.5) < 1e-6 else 5


def auto_range(h) -> Optional[tuple]:
    """(lo, hi) km for the colour ramp: the 1st and 99th percentile of the
    heights, so a lone peak or pit does not wash out the rest. None when
    there are no heights."""
    v = np.asarray(h, np.float32)
    v = v[np.isfinite(v)]
    if v.size < 4:
        return None
    lo, hi = (float(x) for x in np.percentile(v, (1.0, 99.0)))
    if hi - lo < 0.05:
        mid = 0.5 * (lo + hi)
        lo, hi = mid - 0.025, mid + 0.025
    return lo, hi


def contour_levels(lo: float, hi: float, interval: float):
    """Multiples of the interval inside [lo, hi] (float km)."""
    iv = float(interval)
    if not (iv > 0) or not (hi > lo):
        return []
    a, b = math.ceil(lo / iv - 1e-9), math.floor(hi / iv + 1e-9)
    if b - a > 2000:            # a far too small interval for the range
        return []
    return [k * iv for k in range(int(a), int(b) + 1)]


def is_index_level(level: float, interval: float) -> bool:
    k = int(round(float(level) / float(interval)))
    return k % index_every(interval) == 0


def legend_ticks(lo: float, hi: float, n: int = 6):
    """Nice tick values inside [lo, hi] and their step."""
    step = _nice_at_least((hi - lo) / max(1, int(n)))
    return contour_levels(lo, hi, step), step


def decimals_for(step: float) -> int:
    """Decimals that write every multiple of step exactly (0.25 -> 2, 0.5 -> 1, 2 -> 0)."""
    for d in range(0, 4):
        x = float(step) * 10 ** d
        if abs(x - round(x)) < 1e-6:
            return d
    return 3


def fmt_km(v: float, step: float) -> str:
    """A height for a label: '+1.5', '0', '-2.25' (true minus sign)."""
    d = decimals_for(step)
    s = "%.*f" % (d, abs(float(v)))
    if float(s) == 0.0:
        return "0"
    return ("+" if v > 0 else MINUS) + s


def colourise(h, lo: float, hi: float, ramp: Optional[np.ndarray] = None) -> np.ndarray:
    """Heights (2-D) -> (..., 3) uint8 ramp colours (NaN -> the lowest colour)."""
    import cv2
    ramp = lut() if ramp is None else np.asarray(ramp, np.uint8)
    n = ramp.shape[0]
    h = np.asarray(h, np.float32)
    t = (h - np.float32(lo)) * np.float32((n - 1) / max(hi - lo, 1e-6)) + np.float32(0.5)
    if t.ndim == 2 and n == 256:            # cv2: ~8x numpy on a full frame
        t = np.ascontiguousarray(t)
        cv2.patchNaNs(t, 0.0)
        idx = np.clip(t, 0, 255).astype(np.uint8)
        return cv2.LUT(cv2.merge([idx, idx, idx]), np.ascontiguousarray(ramp.reshape(1, 256, 3)))
    i = np.clip(np.nan_to_num(t, nan=0.0), 0, n - 1).astype(np.intp)
    return ramp[i]


def tint(rgb8: np.ndarray, colours8: np.ndarray, valid, strength: float) -> np.ndarray:
    """Blend the ramp over a display image (both uint8 RGB, same shape):
    out = mix(image, colour x (floor + (1-floor) x brightness), strength), so
    terrain detail stays visible and shadows still show their height."""
    import cv2
    rgb8 = np.ascontiguousarray(rgb8, np.uint8)
    a = max(0.0, min(1.0, float(strength)))
    lum = cv2.cvtColor(rgb8, cv2.COLOR_RGB2GRAY)
    shade = cv2.convertScaleAbs(lum, alpha=1.0 - SHADE_FLOOR, beta=SHADE_FLOOR * 255.0)   # 255 = full
    col = cv2.multiply(np.ascontiguousarray(colours8, np.uint8), cv2.merge([shade, shade, shade]),
                       scale=1.0 / 255.0)
    out = cv2.addWeighted(rgb8, 1.0 - a, col, a, 0.0)
    if valid is not None:
        out = cv2.copyTo(rgb8, (~np.asarray(valid, bool)).astype(np.uint8), out)
    return out


# ---------------------------------------------------------------------------
# heights per pixel
# ---------------------------------------------------------------------------

@dataclass
class HeightGrid:
    """LOLA height (km over the 1737.4 km sphere) of the surface point each
    sampled pixel sees: pixel (x0 + i*step, y0 + j*step) -> h[j, i]; NaN off
    the Moon. ppd: the LOLA map used (16 or 64 px/deg)."""
    h: np.ndarray
    x0: int
    y0: int
    step: int
    ppd: float
    shape: tuple                # (H, W) of the image
    note: str = ""

    def at(self, x, y):
        """Bilinear height at image pixels (NaN off the Moon / outside)."""
        x = (np.asarray(x, np.float64) - self.x0) / self.step
        y = (np.asarray(y, np.float64) - self.y0) / self.step
        gh, gw = self.h.shape
        x0 = np.clip(np.floor(x).astype(np.int64), 0, max(gw - 2, 0))
        y0 = np.clip(np.floor(y).astype(np.int64), 0, max(gh - 2, 0))
        fx, fy = np.clip(x - x0, 0, 1), np.clip(y - y0, 0, 1)
        x1, y1 = np.minimum(x0 + 1, gw - 1), np.minimum(y0 + 1, gh - 1)
        h = self.h
        v = ((1 - fy) * ((1 - fx) * h[y0, x0] + fx * h[y0, x1]) + fy * ((1 - fx) * h[y1, x0] + fx * h[y1, x1]))
        inside = (x >= -0.5) & (y >= -0.5) & (x <= gw - 0.5) & (y <= gh - 0.5)
        return np.where(inside, v, np.nan)

    def full_res(self, shape=None, y0: int = 0, y1: Optional[int] = None) -> np.ndarray:
        """Heights at every image pixel of rows y0..y1 (float32, NaN off the Moon)."""
        H, W = (shape or self.shape)[:2]
        y1 = H if y1 is None else min(int(y1), H)
        if self.step == 1 and self.x0 == 0 and self.y0 == 0 and self.h.shape == (H, W):
            return self.h[y0:y1]
        import cv2
        ok = np.isfinite(self.h)
        hz = np.where(ok, self.h, 0.0).astype(np.float32)
        # map image px -> grid coords; remap handles the subsampled grid exactly
        xs = ((np.arange(W, dtype=np.float32) - self.x0) / self.step)
        ys = ((np.arange(int(y0), y1, dtype=np.float32) - self.y0) / self.step)
        mx, my = np.meshgrid(xs, ys)
        out = cv2.remap(hz, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        w = cv2.remap(ok.astype(np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                      borderValue=0.0)
        # renormalise at the limb so the edge pixels are not pulled toward 0
        out = np.where(w > 0.5, out / np.maximum(w, 1e-6), np.nan).astype(np.float32)
        return out


def dem_for(camera, shape, spacing_km: float, data_dir=None, progress=None, cancel=None):
    """(DemBand, note): LDEM_16 when the sampling is coarser than its 1.9 km
    cells, else the LDEM_64 band of the latitudes in view (downloaded the first
    time and kept; when that fails offline, LDEM_16 with a note)."""
    dem = LR.LolaDEM(data_dir if data_dir is not None else LR.LolaDEM.default_dir())
    if spacing_km >= LOLA16_KM:
        return dem.global16(progress=progress, cancel=cancel), ""
    span = LR.footprint_latitudes(camera, tuple(shape)[:2])
    if span is None:
        raise ValueError("no lunar surface in this image")
    try:
        return dem.band64(*span, progress=progress, cancel=cancel), ""
    except Exception as ex:
        if (cancel is not None and cancel()) or not LR.is_network_error(ex) or not dem.has_global16():
            raise
        return dem.global16(cancel=cancel), (
            "The detailed LOLA terrain for this area could not be downloaded ({0}), so the 1.9 km global "
            "terrain is shown.").format(LR.network_reason(ex))


def grid_step(camera, shape, max_cells: int = 1_500_000) -> int:
    """Pixel step that keeps the sampled pixels on the Moon under max_cells."""
    H, W = tuple(shape)[:2]
    yy, xx = np.mgrid[0:H:8, 0:W:8]
    ok = np.isfinite(camera.unproject_sphere(np.stack([xx, yy], -1).astype(np.float64))[..., 0])
    n = max(1.0, float(ok.sum()) * 64.0)
    return max(1, int(math.ceil(math.sqrt(n / float(max_cells)))))


def height_grid(camera, shape, dem, step: int, note: str = "", cancel=None) -> HeightGrid:
    """Ray-cast every step-th pixel onto the LOLA terrain (as the 3D view does)."""
    H, W = tuple(shape)[:2]
    gx = np.arange(0, W, step, dtype=np.float64)
    gy = np.arange(0, H, step, dtype=np.float64)
    h = np.full((len(gy), len(gx)), np.nan, np.float32)
    rows = max(1, int(200_000 // max(1, len(gx))))
    for j0 in range(0, len(gy), rows):           # in strips: cancellable, bounded memory
        if cancel is not None and cancel():
            raise RuntimeError("cancelled")
        uu, vv = np.meshgrid(gx, gy[j0:j0 + rows])
        uv = np.stack([uu, vv], -1)
        X = LR.hit_terrain(camera, uv, dem)
        ok = np.isfinite(X[..., 0])
        if ok.any():
            _p, vis = camera.project(np.where(ok[..., None], X, 1.0))
            ok &= vis
        r = np.linalg.norm(np.where(ok[..., None], X, 0.0), axis=-1)
        h[j0:j0 + rows] = np.where(ok, r - LR.R_MOON, np.nan)
    return HeightGrid(h=h, x0=0, y0=0, step=int(step), ppd=float(dem.ppd), shape=(int(H), int(W)), note=note)


def smoothed(grid: HeightGrid, km_per_px: float, smooth_km: float = SMOOTH_KM) -> np.ndarray:
    """The height grid smoothed by about smooth_km (NaN-aware), for contours:
    on raw LOLA a contour at a mare's own level traces every metre of noise."""
    import cv2
    spacing = max(float(km_per_px) * grid.step, 1e-6)
    sigma = max(0.7, float(smooth_km) / spacing)
    ok = np.isfinite(grid.h)
    w = ok.astype(np.float32)
    hz = np.where(ok, grid.h, 0.0).astype(np.float32)
    k = int(2 * math.ceil(3 * sigma) + 1)
    num = cv2.GaussianBlur(hz, (k, k), sigma, borderType=cv2.BORDER_REFLECT)
    den = cv2.GaussianBlur(w, (k, k), sigma, borderType=cv2.BORDER_REFLECT)
    return np.where(ok & (den > 1e-3), num / np.maximum(den, 1e-6), np.nan).astype(np.float32)


def contour_lines(grid: HeightGrid, levels, km_per_px: Optional[float] = None, min_loop_cells: float = MIN_LOOP_CELLS):
    """{level: [(N, 2) float arrays of image px]} -- contourpy's marching squares
    on the height grid (NaN = off the Moon, no line there). With km_per_px the
    heights are smoothed first (smoothed()); closed loops shorter than
    min_loop_cells grid cells are dropped as noise."""
    out = {}
    if not levels:
        return out
    hh = smoothed(grid, km_per_px) if km_per_px else grid.h
    z = np.ma.masked_invalid(hh.astype(np.float64))
    try:
        import contourpy
        gen = contourpy.contour_generator(z=z, line_type=contourpy.LineType.Separate)
        get = gen.lines
    except Exception:                # pragma: no cover - contourpy ships with matplotlib
        from skimage import measure
        zz = np.where(np.isfinite(hh), hh, np.nan)

        def get(level):
            return [c[:, ::-1] for c in measure.find_contours(zz, level)]
    for lv in levels:
        segs = []
        for c in get(float(lv)):
            c = np.asarray(c, np.float64)
            if c.shape[0] < 2:
                continue
            if np.allclose(c[0], c[-1]) and float(np.hypot(*np.diff(c, axis=0).T).sum()) < min_loop_cells:
                continue
            segs.append(np.stack([grid.x0 + c[:, 0] * grid.step, grid.y0 + c[:, 1] * grid.step], 1))
        if segs:
            out[float(lv)] = segs
    return out


def ruler_profile(grid: HeightGrid, sol, ruler, n: Optional[int] = None) -> Optional[dict]:
    """Heights along a ruler (x0, y0, x1, y1 image px) from end A to end B.

    -> dict d (km along the surface from A), h (km, NaN off the Moon), lat,
    lon (deg), x, y (image px), length_km; None for a zero-length ruler.
    Distances follow the surface: the great circle between each pair of
    neighbouring samples (sol.pixel_to_latlon), so foreshortening is out;
    a stretch off the Moon counts at the disc-centre scale."""
    x0, y0, x1, y1 = (float(v) for v in ruler)
    L_px = math.hypot(x1 - x0, y1 - y0)
    if L_px <= 0:
        return None
    if n is None:                    # two samples per height-grid cell, within bounds
        n = int(min(800, max(48, math.ceil(2.0 * L_px / max(grid.step, 1)))))
    t = np.linspace(0.0, 1.0, int(n))
    x, y = x0 + t * (x1 - x0), y0 + t * (y1 - y0)
    h = np.asarray(grid.at(x, y), np.float64)
    lat, lon = sol.pixel_to_latlon(np.stack([x, y], 1))
    lat, lon = np.asarray(lat, np.float64), np.asarray(lon, np.float64)
    la, lo = np.radians(lat), np.radians(lon)
    a = (np.sin(np.diff(la) / 2.0) ** 2
         + np.cos(la[:-1]) * np.cos(la[1:]) * np.sin(np.diff(lo) / 2.0) ** 2)
    step_km = 2.0 * LR.R_MOON * np.arctan2(np.sqrt(a), np.sqrt(np.maximum(0.0, 1.0 - a)))
    px_km = np.hypot(np.diff(x), np.diff(y)) * float(sol.km_per_px)
    step_km = np.where(np.isfinite(step_km), step_km, px_km)
    d = np.concatenate([[0.0], np.cumsum(step_km)])
    return dict(d=d, h=h, lat=lat, lon=lon, x=x, y=y, length_km=float(d[-1]))


def profile_csv(prof: dict) -> str:
    """The profile as CSV text (distance from A, height, latitude, longitude)."""
    rows = ["distance_km,height_km,lat_deg,lon_deg_east"]
    for d, h, la, lo in zip(prof["d"], prof["h"], prof["lat"], prof["lon"]):
        rows.append("%.3f,%s,%s,%s" % (d, "%.4f" % h if np.isfinite(h) else "",
                                         "%.5f" % la if np.isfinite(la) else "",
                                         "%.5f" % lo if np.isfinite(lo) else ""))
    return "\n".join(rows) + "\n"


def arc_lengths(polyline) -> np.ndarray:
    """Cumulative length along a polyline (same units), starting at 0."""
    p = np.asarray(polyline, np.float64)
    return np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])


def label_spots(polyline, cum, scale: float, every_px: float, min_len_px: float):
    """Label places (x, y, angle_rad) along a polyline, in its own units:
    one per every_px of length on the device (scale device px per unit), none
    on a line shorter than min_len_px there. cum = arc_lengths(polyline).
    Angles are kept upright (-90..90 deg)."""
    p = np.asarray(polyline, np.float64)
    L = float(cum[-1]) if len(cum) else 0.0
    if p.shape[0] < 2 or L * scale < min_len_px:
        return []
    n = max(1, int(L * scale // max(every_px, 1.0)))
    out = []
    for k in range(n):
        s = (k + 0.5) * L / n
        i = int(np.clip(np.searchsorted(cum, s) - 1, 0, len(p) - 2))
        d = cum[i + 1] - cum[i]
        f = 0.0 if d <= 0 else (s - cum[i]) / d
        x, y = p[i] + f * (p[i + 1] - p[i])
        # direction over a short stretch, so a kink does not tip the text
        dx, dy = p[min(len(p) - 1, i + 3)] - p[max(0, i - 2)]
        ang = math.atan2(dy, dx)
        if ang > math.pi / 2:
            ang -= math.pi
        elif ang < -math.pi / 2:
            ang += math.pi
        out.append((float(x), float(y), ang))
    return out
