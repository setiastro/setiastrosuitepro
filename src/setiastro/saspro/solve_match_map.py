#src/setiastro/saspro/solve_match_map.py
#!/usr/bin/env python3
# ======================================================
#  solve_match_map.py  —  check a plate solve by eye
#
#  The solved image with the catalogue stars circled where the WCS puts them,
#  in the spirit of astrometry.net's red-green image, except that each circle
#  is judged:
#
#    green  a star peak within NEAR_PX of where the solution puts the star
#    amber  a peak within FAR_PX: the star is there, the solution is off there
#    red    no peak within FAR_PX: the star is hidden (foreground, vignetting,
#           cloud, a dust mote), or the solution is wrong there
#
#  A good solve is green edge to edge. Amber collecting in the corners is
#  distortion the fit did not follow; a red patch with green around it is
#  something in front of the sky; red everywhere is a wrong solution.
#
#  Judged on local peaks around each predicted position, not against a
#  star-detection list: a detector keeps a quota per grid cell, and on a
#  17 mm Milky Way frame its 1500 detections called 21 % of V<6 stars
#  missing where the peaks showed 98 % present.
#
#  Catalogue depth follows the image: stars are taken brightest first in
#  batches, and a batch that is mostly not found ends the list, so a red
#  circle is a star this image should have shown.
#
#  Written by Franklin Marek
#  www.setiastro.com
# ======================================================

from __future__ import annotations

import math
from typing import Callable, Dict, Optional, Tuple

import numpy as np

NEAR_PX = 3.0
FAR_PX = 8.0
SNR_MIN = 5.0
BATCH = 100
MAX_STARS = 1500
#: A field wider than this (centre to corner) is checked against HYG, which
#: has the naked-eye stars Gaia lacks and costs nothing to read.
WIDE_RADIUS_DEG = 8.0

_GREEN = (40, 220, 40)
_AMBER = (255, 176, 0)
_RED = (255, 48, 48)


def _xyz(ra_deg, dec_deg):
    ra = np.radians(np.asarray(ra_deg, np.float64))
    dec = np.radians(np.asarray(dec_deg, np.float64))
    c = np.cos(dec)
    return np.stack([c * np.cos(ra), c * np.sin(ra), np.sin(dec)], axis=-1)


def _field(wcs, w, h):
    """Centre (ra, dec), its unit vector, and the centre-to-edge radius (deg)."""
    xs = np.array([0, w - 1, 0, w - 1, (w - 1) / 2, (w - 1) / 2, 0, w - 1])
    ys = np.array([0, 0, h - 1, h - 1, 0, h - 1, (h - 1) / 2, (h - 1) / 2])
    c = np.array(wcs.all_pix2world([[(w - 1) / 2, (h - 1) / 2]], 0))[0]
    e = np.array(wcs.all_pix2world(np.column_stack([xs, ys]), 0))
    v0 = _xyz(c[0], c[1])
    ve = _xyz(e[:, 0], e[:, 1])
    rad = float(np.degrees(np.arccos(np.clip(ve @ v0, -1, 1))).max())
    return float(c[0]), float(c[1]), v0, rad


def _catalogue(ra0, dec0, v0, radius, status):
    """(ra, dec, mag, name) brightest first, within `radius` of the centre."""
    from setiastro.saspro.gaia_blind_wide import _hyg

    def hyg():
        xyz, mag, ra, dec = _hyg()
        keep = xyz @ v0 >= math.cos(math.radians(min(89.0, radius)))
        return ra[keep], dec[keep], mag[keep], "HYG V"

    if radius > WIDE_RADIUS_DEG:
        return hyg()
    from setiastro.saspro.gaia_blind_solver import make_fetch_box
    fetch = make_fetch_box()
    if fetch is None:
        status("Match map: no Gaia catalogue installed; using the bright-star "
               "list, so only bright stars are checked")
        return hyg()
    r = radius * 1.02
    dec_lo, dec_hi = max(-90.0, dec0 - r), min(90.0, dec0 + r)
    cosd = math.cos(math.radians(dec0))
    if abs(dec0) + r >= 89.0 or cosd < 1e-6 or r / cosd >= 180.0:
        ra_lo, ra_hi = 0.0, 359.999999
    else:
        ra_lo, ra_hi = ra0 - r / cosd, ra0 + r / cosd
    best = None
    for gmax in (12.0, 14.0, 16.0, 18.0):
        ra, dec, mag = fetch(ra_lo, ra_hi, dec_lo, dec_hi, gmax)
        if ra is None:
            continue
        keep = _xyz(ra, dec) @ v0 >= math.cos(math.radians(r))
        best = (ra[keep], dec[keep], mag[keep], "Gaia G")
        if keep.sum() >= 2 * MAX_STARS:
            break
    if best is None:
        return hyg()
    o = np.argsort(best[2], kind="stable")
    return best[0][o], best[1][o], best[2][o], best[3]


def _luma_window(img, x0, x1, y0, y1):
    win = img[y0:y1, x0:x1]
    if win.ndim == 3:
        if win.shape[2] >= 3:
            win = win[..., :3] @ np.array([0.2126, 0.7152, 0.0722], np.float32)
        else:
            win = win[..., 0]
    return np.nan_to_num(np.asarray(win, np.float32))


def _judge(img, x, y, half):
    """(class, offset px): 0 near, 1 far, 2 not found."""
    import cv2
    h, w = img.shape[:2]
    xi, yi = int(round(x)), int(round(y))
    x0, x1 = max(0, xi - half), min(w, xi + half + 1)
    y0, y1 = max(0, yi - half), min(h, yi + half + 1)
    win = _luma_window(img, x0, x1, y0, y1)
    if win.size < 25:
        return 2, float("nan")
    sm = cv2.GaussianBlur(win, (0, 0), 1.0)
    bg = float(np.median(sm))
    noise = 1.4826 * float(np.median(np.abs(sm - bg))) + 1e-12
    snr = (sm - bg) / noise
    gy, gx = np.mgrid[y0:y1, x0:x1]
    d = np.hypot(gx - x, gy - y)
    for cls, tol in ((0, NEAR_PX), (1, FAR_PX)):
        disc = d <= tol
        if not disc.any():
            continue
        s = np.where(disc, snr, -np.inf)
        k = int(np.argmax(s))
        if s.flat[k] >= SNR_MIN:
            return cls, float(d.flat[k])
    return 2, float("nan")


def _stretch(g):
    """Display stretch: black point under the sky, sky median to 0.2."""
    g = np.nan_to_num(np.asarray(g, np.float32))
    med = float(np.median(g))
    mad = 1.4826 * float(np.median(np.abs(g - med))) + 1e-12
    hi = float(np.percentile(g, 99.95))
    lo = max(float(g.min()), med - 2.8 * mad)
    x = np.clip((g - lo) / max(hi - lo, 1e-12), 0.0, 1.0)
    xm = float(np.clip((med - lo) / max(hi - lo, 1e-12), 1e-6, 1 - 1e-6))
    t = 0.2
    if xm < t:
        m = xm * (t - 1.0) / (2.0 * t * xm - t - xm)
        x = (m - 1.0) * x / ((2.0 * m - 1.0) * x - m)
    return np.clip(x, 0.0, 1.0)


def match_catalogue(image: np.ndarray, header,
                    status_cb: Optional[Callable[[str], None]] = None):
    """
    The catalogue stars of a solved image, judged, brightest first:
    (img, xy, cls, off, mag, catalogue_name). xy is where the WCS puts each
    star in pixels, cls 0 near / 1 far / 2 not found, off the offset of the
    peak found. Shared by build_match_map and the Plate Solver's "Watch it
    solve" window. Raises ValueError as build_match_map does.
    """
    from astropy.wcs import WCS

    def status(m):
        if status_cb:
            status_cb(m)

    img = np.asarray(image)
    h, w = img.shape[:2]
    try:
        wcs = WCS(header, naxis=2, relax=True)
        if not wcs.has_celestial:
            raise ValueError("no celestial WCS")
    except Exception as e:
        raise ValueError(f"no usable WCS in the header ({e})")
    ra0, dec0, v0, radius = _field(wcs, w, h)
    ra, dec, mag, cat = _catalogue(ra0, dec0, v0, radius, status)
    if len(ra) == 0:
        raise ValueError("no catalogue stars in the field")

    xy = np.array(wcs.all_world2pix(np.column_stack([ra, dec]), 0, quiet=True))
    ok = np.isfinite(xy).all(1)
    m = FAR_PX + 2
    ok &= (xy[:, 0] >= m) & (xy[:, 0] <= w - 1 - m)
    ok &= (xy[:, 1] >= m) & (xy[:, 1] <= h - 1 - m)
    # astropy's SIP inverse is iterative; drop any star it did not converge on
    if ok.any():
        back = np.array(wcs.all_pix2world(xy[ok], 0))
        sep = np.degrees(np.arccos(np.clip(
            (_xyz(back[:, 0], back[:, 1]) * _xyz(ra[ok], dec[ok])).sum(1),
            -1, 1))) * 3600.0
        scale = 3600.0 * math.sqrt(abs(np.linalg.det(wcs.pixel_scale_matrix)))
        idx = np.nonzero(ok)[0]
        ok[idx[sep > 0.25 * scale]] = False
    xy, mag = xy[ok], mag[ok]
    if len(xy) == 0:
        raise ValueError("no catalogue stars fall inside the frame")

    half = int(FAR_PX) + 12
    cls = np.full(len(xy), -1, np.int8)
    off = np.full(len(xy), np.nan)
    n_used = 0
    for b0 in range(0, min(len(xy), MAX_STARS), BATCH):
        b1 = min(b0 + BATCH, len(xy), MAX_STARS)
        for i in range(b0, b1):
            cls[i], off[i] = _judge(img, xy[i, 0], xy[i, 1], half)
        found = float(np.mean(cls[b0:b1] < 2))
        if b0 >= 2 * BATCH and found < 0.5:
            break                       # past this image's depth
        n_used = b1
    if n_used == 0:
        n_used = min(len(xy), BATCH)
    xy, cls, off, mag = xy[:n_used], cls[:n_used], off[:n_used], mag[:n_used]
    return img, xy, cls, off, mag, cat


def build_match_map(image: np.ndarray, header, max_side: int = 2400,
                    status_cb: Optional[Callable[[str], None]] = None
                    ) -> Tuple[np.ndarray, Dict]:
    """
    The match map of a solved image: an RGB float32 [0, 1] picture no longer
    than `max_side` and a summary dict (n, near, far, miss, catalogue,
    mag_limit, median_offset_px, text). Raises ValueError when the header has
    no usable WCS or no catalogue star falls in the frame.
    """
    import cv2

    img, xy, cls, off, mag, cat = match_catalogue(image, header, status_cb)
    h, w = img.shape[:2]
    near, far = int((cls == 0).sum()), int((cls == 1).sum())
    miss = int((cls == 2).sum())
    n = len(cls)
    mag_lim = float(mag.max())

    # ── picture ─────────────────────────────────────────────────────────────
    s = min(1.0, float(max_side) / max(h, w))
    dw, dh = max(1, int(round(w * s))), max(1, int(round(h * s)))
    src = img if img.ndim == 2 else (img[..., :3] if img.shape[2] >= 3 else img[..., 0])
    small = cv2.resize(np.nan_to_num(np.asarray(src, np.float32)), (dw, dh),
                       interpolation=cv2.INTER_AREA)
    if small.ndim == 3:
        small = small @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    g = (_stretch(small) * 0.85 * 255.0).astype(np.uint8)
    pic = np.ascontiguousarray(np.repeat(g[..., None], 3, axis=2))
    rad = max(5, int(round(max(dw, dh) / 300.0)))
    thick = 2 if max(dw, dh) >= 1600 else 1
    for c_want, col in ((0, _GREEN), (1, _AMBER), (2, _RED)):
        for (x, y) in xy[cls == c_want]:
            cv2.circle(pic, (int(round(x * s)), int(round(y * s))), rad, col,
                       thick, cv2.LINE_AA)

    pct = (lambda k: 100.0 * k / max(n, 1))
    lines = [(f"Match map: {n} catalogue stars ({cat} <= {mag_lim:.1f})",
              (235, 235, 235)),
             (f"found within {NEAR_PX:.0f} px  {near}  ({pct(near):.0f}%)", _GREEN),
             (f"found within {FAR_PX:.0f} px  {far}  ({pct(far):.0f}%)", _AMBER),
             (f"not found  {miss}  ({pct(miss):.0f}%)", _RED)]
    fs = max(0.45, max(dw, dh) / 2400.0 * 0.75)
    ft = max(1, int(round(fs * 2)))
    lh = int(round(30 * fs / 0.75))
    bw = max(cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, fs, ft)[0][0]
             for t, _ in lines) + 2 * lh // 2
    bh = lh * len(lines) + lh // 2
    box = pic[0:min(bh, dh), 0:min(bw, dw)]
    box[:] = (box.astype(np.float32) * 0.35).astype(np.uint8)
    for k, (t, col) in enumerate(lines):
        cv2.putText(pic, t, (lh // 2, lh * (k + 1)), cv2.FONT_HERSHEY_SIMPLEX,
                    fs, col, ft, cv2.LINE_AA)

    med_off = float(np.nanmedian(off[cls == 0])) if near else float("nan")
    text = (f"{near + far} of {n} catalogue stars found ({pct(near):.0f}% within "
            f"{NEAR_PX:.0f} px, {pct(far):.0f}% within {FAR_PX:.0f} px), "
            f"{miss} not found; {cat} <= {mag_lim:.1f}")
    info = dict(n=n, near=near, far=far, miss=miss, catalogue=cat,
                mag_limit=mag_lim, median_offset_px=med_off, text=text)
    return pic.astype(np.float32) / 255.0, info
