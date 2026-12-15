# src/setiastro/saspro/lunar_relief_viewer.py
# Copyright (c) Franklin Marek / SetiAstro (www.setiastro.com). GPLv3.
"""
Interactive 3D Moon explorer: one self-contained HTML file (WebGL, no internet).

The user's image is the texture and the vertices are the surface points its
pixels see (lunar_relief.relief_grid), so the picture lies on real terrain.
Optionally the rest of the globe -- LOLA LDEM_16 heights and Clementine 750 nm
albedo, lit by the same Sun -- so the image sits on a whole Moon.

Scene frame ("world"): km, x east / y north / z up at the image's centre point
on the 1737.4 km sphere; the Moon's centre is at (0, 0, -R).
"""
from __future__ import annotations

import base64
import html as _html
import json
import math
from pathlib import Path
from typing import Optional

import numpy as np
import cv2

from setiastro.saspro import lunar_relief as LR
from setiastro.saspro import lunar_elevation as LE

R = LR.R_MOON
_MAX_TEX = 8192
_ALBEDO_TILES = ("clementine750_16ppd_e.png", "clementine750_16ppd_w.png")   # lon 0..180, -180..0


def _b64(a) -> str:
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode("ascii")


def _mtf(x, m):
    return ((m - 1.0) * x) / ((2.0 * m - 1.0) * x - m)


def _mtf_for(x_med, target):
    """Midtones balance that maps x_med to target."""
    return x_med * (target - 1.0) / (2.0 * x_med * target - target - x_med)


def display_stretch(samples):
    """(white point, midtones) that make a dark linear lunar image readable.
    midtones 0 = leave the tones alone (the image is already display-ready)."""
    v = np.asarray(samples, np.float64)
    v = v[np.isfinite(v)]
    if v.size < 16:
        return 1.0, 0.0
    hi = float(np.percentile(v, 99.5))
    lit = v[v > max(0.004, 0.08 * hi)]
    if lit.size < 16:
        return 1.0, 0.0
    w = float(np.clip(np.percentile(lit, 99.9), 0.02, 1.0))
    if w > 0.9:
        w = 1.0
    xm = float(np.median(lit)) / w
    m = _mtf_for(xm, 0.38) if 1e-4 < xm < 0.2 else 0.0
    return w, float(m)


def load_albedo(data_dir=None) -> Optional[np.ndarray]:
    """Clementine 750 nm albedo, (2880, 5760) uint8, row 0 = north, lon 0..360 east;
    None when the Lunar Solver has not downloaded it."""
    d = Path(data_dir) if data_dir else LR.LolaDEM.default_dir()
    tiles = [cv2.imread(str(d / n), cv2.IMREAD_GRAYSCALE) for n in _ALBEDO_TILES]
    if any(t is None for t in tiles):
        return None
    return _fill_gaps(np.ascontiguousarray(np.concatenate(tiles, axis=1)))


def _fill_gaps(a8: np.ndarray) -> np.ndarray:
    """Fill the mosaic's no-data pixels (orbit-strip gaps and the south-polar cap:
    0, with a dim fringe) from their surroundings (push-pull), so they do not
    render as black holes."""
    miss = (a8 < 10).astype(np.uint8)
    if not miss.any():
        return a8
    w0 = (cv2.dilate(miss, np.ones((7, 7), np.uint8)) == 0).astype(np.float32)

    def pushpull(v, w):
        if w.min() > 0:
            return v
        if w.max() == 0:
            return np.zeros_like(v)
        h, wd = v.shape
        if min(h, wd) <= 2:
            return np.where(w > 0, v, float((v * w).sum() / w.sum())).astype(np.float32)
        hs, ws = (h + 1) // 2, (wd + 1) // 2
        vw = cv2.resize(v * w, (ws, hs), interpolation=cv2.INTER_AREA)
        ww = cv2.resize(w, (ws, hs), interpolation=cv2.INTER_AREA)
        coarse = pushpull(np.where(ww > 0, vw / np.maximum(ww, 1e-12), 0.0).astype(np.float32),
                          (ww > 0).astype(np.float32))
        up = cv2.resize(coarse, (wd, h), interpolation=cv2.INTER_LINEAR)
        return np.where(w > 0, v, up).astype(np.float32)

    out = pushpull(a8.astype(np.float32), w0)
    return np.clip(out + 0.5, 1, 255).astype(np.uint8)


def _sample_nearest(img, uv):
    H, W = img.shape[:2]
    x = np.clip(np.round(uv[:, 0]).astype(np.int64), 0, W - 1)
    y = np.clip(np.round(uv[:, 1]).astype(np.int64), 0, H - 1)
    return img[y, x]


def _albedo_at(alb, lat, lon):
    """Nearest albedo (0..1) at body lat/lon (deg)."""
    H, W = alb.shape
    ppd = W / 360.0
    x = np.floor((np.mod(lon, 360.0)) * ppd).astype(np.int64) % W
    y = np.clip(np.floor((90.0 - lat) * ppd).astype(np.int64), 0, H - 1)
    return alb[y, x].astype(np.float32) / 255.0


def _lommel_seeliger(nrm, S, O_hat):
    ci = nrm @ S
    ce = np.maximum(nrm @ O_hat, 0.2)
    return np.where(ci > 0, ci / np.maximum(ci + ce, 1e-6), 0.0)


def _jpeg(u8, quality=92) -> str:
    if u8.ndim == 3:
        u8 = cv2.cvtColor(u8, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", u8, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise RuntimeError("could not encode the viewer texture")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _texture(img, grid, w, m):
    """Display-ready JPEG of the image area the mesh covers + its pixel rectangle."""
    H, W = img.shape[:2]
    uvv = grid.uv[grid.valid]
    tx0 = max(0, int(math.floor(uvv[:, 0].min())) - 1)
    ty0 = max(0, int(math.floor(uvv[:, 1].min())) - 1)
    tx1 = min(W, int(math.ceil(uvv[:, 0].max())) + 2)
    ty1 = min(H, int(math.ceil(uvv[:, 1].max())) + 2)
    t = img[ty0:ty1, tx0:tx1]
    if t.ndim == 3:
        t = t[..., :3]
        if t.shape[2] == 1 or (np.array_equal(t[::7, ::7, 0], t[::7, ::7, 1])
                               and np.array_equal(t[::7, ::7, 0], t[::7, ::7, 2])):
            t = t[..., 0]
    x = np.clip(t.astype(np.float32) / float(w), 0.0, 1.0)
    if m > 0:
        x = _mtf(x, m)
    u8 = (np.clip(x, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    s = min(1.0, _MAX_TEX / float(max(u8.shape[:2])))
    if s < 1.0:
        u8 = cv2.resize(u8, (max(1, int(round(u8.shape[1] * s))), max(1, int(round(u8.shape[0] * s)))),
                        interpolation=cv2.INTER_AREA)
    return _jpeg(u8), [tx0, ty0, tx1 - tx0, ty1 - ty0]


def _whole_disc(camera, shape) -> bool:
    H, W = shape[:2]
    rd = float(camera.disk_radius_px)
    return (camera.cx - rd > -0.05 * rd and camera.cx + rd < W + 0.05 * rd
            and camera.cy - rd > -0.05 * rd and camera.cy + rd < H + 0.05 * rd)


def _footprint_sd(grid, camera, Xg):
    """Signed distance (image px, + inside) from globe points Xg (...,3) to the
    edge of the area the image mesh covers; far negative where not seen."""
    valid = grid.valid.astype(np.uint8)
    pad = np.pad(valid, 1)                     # the grid's own border is an edge too
    din = cv2.distanceTransform(pad, cv2.DIST_L2, 5)
    dout = cv2.distanceTransform(1 - pad, cv2.DIST_L2, 5)
    sd = (din - dout).astype(np.float32)       # grid cells, on the padded grid
    shp = Xg.shape[:-1]
    uv, vis = camera.project(Xg.reshape(-1, 3))
    gx = (uv[:, 0] - grid.x0) / grid.step + 1.0
    gy = (uv[:, 1] - grid.y0) / grid.step + 1.0
    PH, PW = sd.shape
    cx, cy = np.clip(gx, 0, PW - 1), np.clip(gy, 0, PH - 1)
    out = LR._bilinear(sd, cx, cy) - np.hypot(gx - cx, gy - cy)
    out = np.where(vis & np.isfinite(out), out * grid.step, -1.0e4)
    return out.reshape(shp).astype(np.float32)


def _globe_payload(grid, camera, img_mono, C, M, dem16, albedo, w, ppd=2):
    geom = camera.geom
    hk = dem16.data.astype(np.float32) * 0.0005                 # LDEM DN = 0.5 m
    f = int(round(dem16.ppd / ppd))
    gh0, gw0 = hk.shape[0] // f, hk.shape[1] // f
    small = hk[:gh0 * f, :gw0 * f].reshape(gh0, f, gw0, f).mean(axis=(1, 3))
    rows, cols = 180 * ppd + 1, 360 * ppd + 1
    lat = 90.0 - np.arange(rows) / ppd
    lon = np.arange(cols) / ppd
    LO, LA = np.meshgrid(lon, lat)
    padded = np.concatenate([small[:, -1:], small, small[:, :1]], axis=1)
    hn = LR._bilinear(padded, LO * ppd - 0.5 + 1.0, np.clip((90.0 - LA) * ppd - 0.5, 0, gh0 - 1))
    dirs = LR.sph_to_body(LA, LO, 1.0)
    Xg = dirs * (R + hn)[..., None]
    sd = _footprint_sd(grid, camera, Xg)

    # brightness: fit the image's linear level to albedo x Lommel-Seeliger with the
    # solved Sun, so the rest of the Moon continues the picture at the same exposure
    O_hat = LR._unit(geom.O)
    S = np.asarray(geom.S, np.float64)
    Xv = grid.X[grid.valid]
    uvv = grid.uv[grid.valid]
    if len(Xv) > 60000:
        sel = np.linspace(0, len(Xv) - 1, 60000).astype(np.int64)
        Xv, uvv = Xv[sel], uvv[sel]
    nrm = LR._unit(Xv)
    la, lo = LR.body_to_latlon(Xv)
    a = _albedo_at(albedo, la, lo) if albedo is not None else np.full(len(Xv), 0.45, np.float32)
    model = a * _lommel_seeliger(nrm, S, O_hat)
    v = _sample_nearest(img_mono, uvv).astype(np.float64)
    ok = (nrm @ S > 0.2) & (a > 0.03) & (v > 0) & (model > 1e-4)
    gain = float(np.median(v[ok] / model[ok])) if ok.sum() > 200 else float(w) / 0.25

    if albedo is not None:
        alb8 = cv2.resize(albedo, (360 * 8, 180 * 8), interpolation=cv2.INTER_AREA)
    else:
        alb8 = np.full((8, 16), 115, np.uint8)
    h0, h1 = float(hn.min()), float(hn.max())
    hs = max(h1 - h0, 1e-6) / 65535.0
    qh = np.clip(np.round((hn - h0) / hs), 0, 65535).astype("<u2")
    qs = np.clip(np.round(sd * 4.0), -32767, 32767).astype("<i2")
    meta = dict(ppd=ppd, rows=rows, cols=cols, h0=h0, hs=hs, sd_scale=0.25,
                cut_px=float(1.5 * grid.step), gain=gain, has_albedo=albedo is not None)
    return meta, _b64(qh), _b64(qs), _jpeg(alb8, 90)


def _elevation_meta(hv, source, hgrid=None, km_per_px=None) -> Optional[dict]:
    """The page's Elevation section: the colour ramp, default range and contour
    rules shared with the Lunar Solver's overlay (lunar_elevation), so both
    show the same colours and numbers. None when the surface has no heights.
    hgrid (a lunar_elevation.HeightGrid of the vertices) and km_per_px give
    slope_iv, Auto's floor where steep slopes would crowd the lines."""
    if source == "sphere":
        return None
    rng = LE.auto_range(hv)
    if rng is None:
        return None
    slope_iv = 0.0
    if hgrid is not None and km_per_px:
        try:
            slope_iv = float(LE.slope_interval(hgrid, float(km_per_px)))
        except Exception:
            slope_iv = 0.0
    return dict(lo=float(rng[0]), hi=float(rng[1]), lut=_b64(LE.lut()), shade_floor=float(LE.SHADE_FLOOR),
                smooth_km=float(LE.SMOOTH_KM), target=int(LE.CONTOUR_TARGET),
                min_iv=float(LE.nice_interval(0.0)),           # the smallest interval Auto gives
                slope_iv=slope_iv)


def viewer_html(grid, image01, camera, *, title: str, subtitle: str = "", exaggeration: float = 5.0,
                dem16=None, albedo=None, notes=()) -> str:
    """The explorer page.  image01: float [0,1] mono or RGB (linear or stretched);
    dem16 (LolaDEM.global16()) adds the rest of the Moon, albedo (load_albedo()) its
    surface brightness."""
    img = np.asarray(image01, np.float32)
    mono = img if img.ndim == 2 else img[..., :3].mean(axis=2)
    geom = camera.geom
    Xv = grid.X[grid.valid]
    C = LR._unit(Xv.mean(axis=0)) * R
    e, n, u = LR._local_basis(C)
    M = np.stack([e, n, u])

    # tile: every grid vertex (invalid ones flagged), quantised to 16 bits
    gh, gw = grid.valid.shape
    X = np.where(grid.valid[..., None], grid.X, C)
    h = np.linalg.norm(X, axis=-1) - R
    P = (X - C) @ M.T
    Pv, hv = P[grid.valid], h[grid.valid]
    p0 = Pv.min(axis=0)
    ps = np.maximum(Pv.max(axis=0) - p0, 1e-6) / 65535.0
    qp = np.clip(np.round((P - p0) / ps), 0, 65535).astype("<u2")
    h0 = float(hv.min())
    hs = max(float(hv.max()) - h0, 1e-6) / 65534.0
    qh = np.clip(np.round((h - h0) / hs), 0, 65534).astype("<u2")
    qh[~grid.valid] = 65535

    samples = _sample_nearest(mono, grid.uv[grid.valid][:: max(1, int(grid.valid.sum()) // 200000)])
    w, m = display_stretch(samples)
    tex_b64, rect = _texture(img, grid, w, m)

    # views
    uvv = grid.uv[grid.valid]
    cen = uvv.mean(axis=0)
    i_c = int(np.argmin(np.sum((uvv - cen) ** 2, axis=1)))
    target = P[grid.valid][i_c]
    d0 = camera.rays(cen[None].astype(np.float64))[0]
    d1 = camera.rays((cen - [0.0, 10.0])[None].astype(np.float64))[0]
    whole = _whole_disc(camera, img.shape)
    ext = R if whole else float(np.percentile(np.linalg.norm(Pv - target, axis=1), 98))
    km_px = float(camera.km_per_px())
    view = dict(earth=(M @ LR._unit(geom.O)).tolist(), up=(M @ LR._unit(d1 - d0)).tolist(),
                north=(M @ np.array([0.0, 0.0, 1.0])).tolist(), sun=(M @ np.asarray(geom.S)).tolist(),
                target=[float(v) for v in target], ext=max(ext, 5.0 * km_px * grid.step))

    globe = None
    globe_parts = ("", "", "")
    if dem16 is not None:
        globe, gh_b64, gs_b64, alb_b64 = _globe_payload(grid, camera, mono, C, M, dem16, albedo, w)
        globe_parts = (gh_b64, gs_b64, alb_b64)

    meta = dict(
        R=R, title=title, sub=subtitle, exag=float(exaggeration), whole=bool(whole),
        notes=[str(s) for s in notes if s], M=M.tolist(), source=grid.source,
        tile=dict(gh=gh, gw=gw, p0=p0.tolist(), ps=ps.tolist(), h0=h0, hs=hs,
                  reg=[grid.x0, grid.y0, grid.step], rect=rect, spacing_km=km_px * grid.step),
        stretch=dict(w=w, m=m), view=view, globe=globe,
        elev=_elevation_meta(hv, grid.source, LE.HeightGrid(
            h=np.where(grid.valid, h, np.nan).astype(np.float32), x0=int(grid.x0), y0=int(grid.y0),
            step=int(grid.step), ppd=0.0, shape=tuple(img.shape[:2])), km_px))
    meta_json = json.dumps(meta).replace("</", "<\\/")
    page = _TEMPLATE
    # payloads first (base64 never holds a placeholder), the user's title last
    parts = {"__TILE_P__": _b64(qp), "__TILE_H__": _b64(qh), "__TEX__": tex_b64,
             "__GLOBE_H__": globe_parts[0], "__GLOBE_SD__": globe_parts[1], "__ALB__": globe_parts[2]}
    for k, v in parts.items():
        page = page.replace(k, v)
    page = page.replace("__META__", meta_json)
    return page.replace("__TITLE__", _html.escape(title))


def display_image(image01, grid) -> np.ndarray:
    """The image with the viewer's display stretch (for mesh export colours)."""
    img = np.asarray(image01, np.float32)
    mono = img if img.ndim == 2 else img[..., :3].mean(axis=2)
    w, m = display_stretch(_sample_nearest(mono, grid.uv[grid.valid][:: max(1, int(grid.valid.sum()) // 200000)]))
    x = np.clip(img / float(w), 0.0, 1.0)
    return _mtf(x, m).astype(np.float32) if m > 0 else x


# ---------------------------------------------------------------------------
# The page.  Plain WebGL (1 or 2) so it opens offline in any current browser.
# ---------------------------------------------------------------------------

_TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__ - Lunar Relief</title>
<style>
html,body{margin:0;height:100%;overflow:hidden;background:#000;color:#d8dce2;
  font:13px/1.4 "Segoe UI",system-ui,-apple-system,sans-serif}
canvas{display:block;width:100%;height:100%;outline:none;touch-action:none;cursor:grab}
canvas.drag{cursor:grabbing}
.ov{position:absolute;text-shadow:0 0 4px #000,0 0 2px #000}
#title{left:14px;top:10px;pointer-events:none;max-width:60%}
#title b{font-size:16px;color:#fff;font-weight:600}
#title span{color:#aab}
#notes{color:#e8c27a;margin-top:4px;font-size:12px}
#hud{left:14px;bottom:10px;pointer-events:none;color:#c8ccd4}
#hud .hint{color:#8a8f99;font-size:12px}
#panel{position:absolute;right:12px;top:12px;width:262px;background:rgba(18,20,24,.88);
  border:1px solid #2e333b;border-radius:8px;padding:8px 12px 10px;user-select:none;
  max-height:calc(100% - 46px);overflow-y:auto}
#panel h3{margin:0;font-size:13px;font-weight:600;display:flex;justify-content:space-between;align-items:center}
#panel.min .body{display:none}
.body{margin-top:6px}
.row{margin:8px 0 0}
.row label{display:flex;justify-content:space-between;color:#b9bec7}
.row output{color:#fff}
input[type=range]{width:100%;margin:2px 0 0;accent-color:#7fa7ff}
.ck{display:flex;gap:6px;align-items:flex-start;margin-top:8px;color:#b9bec7}
.ck input{margin:2px 0 0}
.btns{display:grid;grid-template-columns:1fr 1fr;gap:6px;margin-top:8px}
button{background:#2a2f38;color:#e4e7ec;border:1px solid #3b414c;border-radius:5px;padding:5px 6px;
  font:inherit;cursor:pointer}
button:hover{background:#353b46}
#min{padding:0 7px;line-height:18px}
#help{position:absolute;inset:0;display:none;align-items:center;justify-content:center;background:rgba(0,0,0,.6)}
#help.show{display:flex}
#help .box{background:#15181d;border:1px solid #39404b;border-radius:10px;padding:16px 22px;max-width:560px}
#help h2{margin:0 0 8px;font-size:16px}
#help table{border-collapse:collapse}
#help td{padding:3px 10px 3px 0;vertical-align:top}
#help td:first-child{white-space:nowrap;color:#fff}
#msg{position:absolute;left:50%;top:45%;transform:translate(-50%,-50%);font-size:15px;color:#ccd;
  background:rgba(0,0,0,.7);padding:12px 18px;border-radius:8px;text-align:center;max-width:70%}
.sec{margin-top:10px;border-top:1px solid #2e333b;padding-top:7px}
.sec>h4{margin:0;font-size:13px;font-weight:600;cursor:pointer;display:flex;justify-content:space-between;color:#e4e7ec}
.sec>h4 small{color:#8a8f99;font-weight:400}
.sec:not(.open) .sbody{display:none}
.khead{display:flex;justify-content:space-between;align-items:center;margin-top:8px;color:#b9bec7}
.khead button{padding:1px 6px;margin-left:3px}
#klist{margin-top:4px;max-height:170px;overflow-y:auto;border:1px solid #2e333b;border-radius:5px}
#klist:empty::before{content:"No keyframes yet. Frame a view, then Add keyframe (K).";display:block;
  padding:6px 8px;color:#8a8f99;font-size:12px}
.krow{display:flex;align-items:center;gap:4px;padding:2px 4px;cursor:pointer}
.krow:hover{background:#232833}
.krow.sel{background:#2b3446}
.krow .kn{width:20px;color:#9aa3b2;font-variant-numeric:tabular-nums}
.krow .kt{flex:1;color:#8a8f99;font-size:12px;white-space:nowrap}
.krow input{width:46px}
.krow button{padding:0 6px}
input[type=number],select{background:#1d2128;color:#e4e7ec;border:1px solid #3b414c;border-radius:4px;
  font:inherit;padding:1px 3px}
.grid2{display:grid;grid-template-columns:auto 1fr;gap:5px 8px;align-items:center;margin-top:8px;color:#b9bec7}
.grid2 select{width:100%}
.grid2 input{width:64px}
#oinfo{margin-top:6px;color:#8a8f99;font-size:12px}
button.primary{background:#2d4a7a;border-color:#3f63a3}
button.primary:hover{background:#365a93}
button:disabled{opacity:.45;cursor:default}
#guide{position:absolute;pointer-events:none;display:none;box-shadow:0 0 0 100vmax rgba(0,0,0,.45);
  outline:1px solid rgba(255,255,255,.5)}
#guide span{position:absolute;left:6px;bottom:4px;font-size:11px;color:rgba(255,255,255,.7);text-shadow:0 0 3px #000}
#rbox{position:absolute;inset:0;display:none;align-items:center;justify-content:center;background:rgba(0,0,0,.35)}
#rbox.show{display:flex}
#rbox .box{background:#15181d;border:1px solid #39404b;border-radius:10px;padding:14px 18px;width:min(540px,90vw)}
#rbox h2{margin:0 0 6px;font-size:15px}
#rbar{height:6px;background:#2a2f38;border-radius:3px;margin:10px 0;overflow:hidden}
#rbar div{height:100%;width:0;background:#7fa7ff}
#rcmd{display:none;margin-top:8px;padding:6px 8px;background:#0d0f12;border:1px solid #2e333b;border-radius:5px;
  font:12px Consolas,monospace;user-select:all;word-break:break-all}
#elegend{right:12px;bottom:10px;pointer-events:none;display:none}
#elegend canvas{display:block}
.grid2 .rng{display:flex;align-items:center;gap:4px;white-space:nowrap}
.grid2 .rng button{padding:1px 6px}
#einfo{margin-top:6px;color:#8a8f99;font-size:12px}
</style></head>
<body>
<canvas id="c" tabindex="0"></canvas>
<div id="guide"><span id="gtx"></span></div>
<div id="title" class="ov"><b>__TITLE__</b><br><span id="sub"></span><div id="notes"></div></div>
<div id="elegend" class="ov"><canvas id="lgc" width="1" height="1"></canvas></div>
<div id="hud" class="ov"><div id="hudc">&nbsp;</div><div id="huda">&nbsp;</div>
  <div class="hint">Left-drag rotate &middot; Right-drag move &middot; Wheel zoom &middot; Middle-drag look around &middot; WASD fly &middot; Double-click fly there &middot; H help</div></div>
<div id="panel"><h3><span>Lunar Relief</span><button id="min" title="Hide / show">&ndash;</button></h3>
<div class="body">
  <div class="btns">
    <button data-v="earth" title="As your telescope saw it (1)">From Earth</button>
    <button data-v="tilt" title="Oblique view (2)">Tilted</button>
    <button data-v="top" title="Straight down, north up (3)">Top down</button>
    <button data-v="globe" title="The whole Moon (4)">Whole Moon</button>
  </div>
  <div class="row"><label>Height exaggeration<output id="ok"></output></label>
    <input type="range" id="k" min="1" max="20" step="0.5"></div>
  <div class="row"><label>Brightness<output id="ob"></output></label>
    <input type="range" id="b" min="-2" max="2" step="0.05" value="0"></div>
  <div class="row"><label>Gamma<output id="og"></output></label>
    <input type="range" id="g" min="0.4" max="2.5" step="0.05" value="1"></div>
  <div class="row"><label>Light up shadows<output id="of"></output></label>
    <input type="range" id="f" min="0" max="0.4" step="0.01" value="0"></div>
  <div id="globeRows">
    <label class="ck"><input type="checkbox" id="gl" checked><span>Rest of the Moon<br>
      <small style="color:#8a8f99">NASA LOLA + Clementine, lit by the same Sun</small></span></label>
    <div class="row"><label>Rest of the Moon brightness<output id="oa"></output></label>
      <input type="range" id="a" min="0" max="2" step="0.05" value="1"></div>
  </div>
  <div class="btns"><button id="shot">Save picture</button><button id="helpb">Controls (H)</button></div>
  <div class="sec" id="elev"><h4 id="elevh"><span>Elevation</span><small id="elevarr">show</small></h4>
  <div class="sbody">
    <label class="ck" title="Colour the terrain by its height (NASA LOLA), with a scale in the corner"><input type="checkbox" id="ecol"><span>Colour by height</span></label>
    <div class="row"><label>Colour strength<output id="oes"></output></label>
      <input type="range" id="es" min="0.1" max="1" step="0.05" value="0.6"></div>
    <label class="ck" id="econrow" title="Lines of equal height; every 4th or 5th is thicker"><input type="checkbox" id="econ"><span>Contour lines</span></label>
    <div class="grid2">
      <span id="eivl">Every</span><select id="eiv">
        <option value="auto" selected>Auto</option><option value="0.025">25 m</option><option value="0.05">50 m</option>
        <option value="0.1">100 m</option><option value="0.25">250 m</option><option value="0.5">500 m</option>
        <option value="1">1 km</option><option value="2">2 km</option></select>
      <span>From</span><span class="rng"><input type="number" id="elo" step="0.1" title="Height at the bottom of the colour scale"> km</span>
      <span>To</span><span class="rng"><input type="number" id="ehi" step="0.1" title="Height at the top of the colour scale"> km
        <button id="eauto" title="The range of heights in your image">Auto</button></span>
    </div>
    <label class="ck" title="Draw the colour scale into Save picture, Save still and rendered frames"><input type="checkbox" id="escale" checked><span>Scale on saved pictures</span></label>
    <div id="einfo"></div>
  </div></div>
  <div class="sec" id="anim"><h4 id="animh"><span>Animation &amp; video</span><small id="animarr">show</small></h4>
  <div class="sbody">
    <div class="btns"><button id="kadd" title="Add the current view as a keyframe (K)">Add keyframe</button>
      <button id="korbit" title="A full circle around the spot in the middle of the view (around the Moon's axis when you are far out)">Orbit here</button></div>
    <div class="khead"><span>Keyframes <small id="kcount"></small></span><span>
      <button id="psave" title="Save the camera path as a file">Save</button><button id="pload" title="Load a saved camera path">Load</button><button id="kclr" title="Remove every keyframe">Clear</button></span></div>
    <div id="klist"></div>
    <div class="row"><label>Time<output id="otm"></output></label>
      <input type="range" id="tm" min="0" max="1" step="0.01" value="0"></div>
    <div class="btns"><button id="play" title="Play the path (P)">&#9654; Play</button>
      <label class="ck" style="margin:0;align-items:center" title="Start and stop gently. Turn off for a seamless loop."><input type="checkbox" id="ease" checked><span>Ease in and out</span></label></div>
    <div class="row"><label>Field of view<output id="ofv"></output></label>
      <input type="range" id="fv" min="5" max="90" step="1" value="45"></div>
    <div class="grid2">
      <span>Size</span><select id="osz">
        <option value="1280x720">1280 &times; 720 (720p)</option>
        <option value="1920x1080" selected>1920 &times; 1080 (1080p)</option>
        <option value="2560x1440">2560 &times; 1440 (1440p)</option>
        <option value="3840x2160">3840 &times; 2160 (4K)</option>
        <option value="7680x4320">7680 &times; 4320 (8K)</option>
        <option value="1080x1920">1080 &times; 1920 (vertical)</option>
        <option value="2160x3840">2160 &times; 3840 (vertical 4K)</option>
        <option value="2160x2160">2160 &times; 2160 (square)</option></select>
      <span>Frame rate</span><select id="ofps">
        <option value="24">24 fps</option><option value="25">25 fps</option><option value="30" selected>30 fps</option>
        <option value="50">50 fps</option><option value="60">60 fps</option></select>
      <span>Format</span><select id="ofmt" title="MP4 renders one video file; PNG and JPEG render a numbered picture for every frame">
        <option value="mp4" selected>MP4 video</option>
        <option value="png">PNG frames (lossless)</option><option value="jpeg">JPEG frames (quality 95)</option></select>
      <span>Length</span><span><input type="number" id="olen" min="0.5" max="3600" step="0.5"> s</span>
    </div>
    <div id="oinfo"></div>
    <div class="btns"><button id="rend" class="primary" title="Render every frame of the path at the chosen size">Render frames&hellip;</button>
      <button id="still" title="Save the current view at the chosen size">Save still</button></div>
    <input type="file" id="pfile" accept=".json,application/json" hidden>
  </div></div>
</div></div>
<div id="help"><div class="box"><h2>Controls</h2><table>
<tr><td>Left-drag</td><td>Rotate around the spot under the cursor (around the whole Moon when far out)</td></tr>
<tr><td>Right-drag, Shift+drag</td><td>Grab the surface and move across it</td></tr>
<tr><td>Wheel</td><td>Zoom toward the cursor</td></tr>
<tr><td>Middle-drag, Ctrl+drag</td><td>Look around from where you are</td></tr>
<tr><td>W A S D / arrows</td><td>Fly over the surface (Q / E down / up, hold Shift for faster)</td></tr>
<tr><td>Double-click</td><td>Fly to that spot</td></tr>
<tr><td>1 2 3 4</td><td>From Earth, Tilted, Top down, Whole Moon</td></tr>
<tr><td>Elevation</td><td>Panel section: colour the terrain by height and draw contour lines, with a scale (heights in km above the 1737.4 km sphere)</td></tr>
<tr><td>K</td><td>Add the current view as an animation keyframe</td></tr>
<tr><td>P</td><td>Play / pause the animation</td></tr>
<tr><td>H, Esc</td><td>Show / hide this help</td></tr>
</table><p style="color:#8a8f99;margin:10px 0 0">Horizontal distances are true; heights are exaggerated by
the slider. Your image is laid on the terrain exactly where each pixel saw it.</p>
<p style="color:#8a8f99;margin:8px 0 0"><b style="color:#d8dce2">Animation:</b> open <i>Animation &amp; video</i>,
frame a view and press K, move, press K again. The camera glides smoothly through the keyframes; the
lit frame shows exactly what each picture will contain. With Format <i>MP4 video</i>, <i>Render video</i> saves one
MP4 file, ready to play or upload. PNG or JPEG frames give a numbered picture sequence for any video editor
(DaVinci Resolve, Premiere, Blender) or ffmpeg.</p></div></div>
<div id="rbox"><div class="box"><h2 id="rtitle">Rendering</h2><div id="rtext"></div>
  <div id="rbar"><div></div></div><div id="rcmd"></div>
  <div class="btns"><button id="rcopy" style="visibility:hidden">Copy command</button><button id="rstop">Cancel</button></div>
</div></div>
<div id="msg">Loading&hellip;</div>
<script id="meta" type="application/json">__META__</script>
<script id="b_tp" type="application/octet-stream">__TILE_P__</script>
<script id="b_th" type="application/octet-stream">__TILE_H__</script>
<script id="b_gh" type="application/octet-stream">__GLOBE_H__</script>
<script id="b_gs" type="application/octet-stream">__GLOBE_SD__</script>
<img id="tex" alt="" hidden src="data:image/jpeg;base64,__TEX__">
<img id="alb" alt="" hidden src="data:image/jpeg;base64,__ALB__">
<script>
"use strict";
(function () {
const $ = (id) => document.getElementById(id);
const msg = (t) => { const m = $("msg"); m.innerHTML = t; m.style.display = t ? "block" : "none"; };
const META = JSON.parse($("meta").textContent);
const R = META.R, MC = [0, 0, -R], VW = META.view, G = META.globe;
const MR = META.M;                     // rows e, n, u: world = M (X - C)

// ---- small vector kit ----------------------------------------------------
const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const mul = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const len = (a) => Math.hypot(a[0], a[1], a[2]);
const norm = (a) => { const l = len(a) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };
const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
function rot(v, k, ang) {             // Rodrigues, k unit
  const c = Math.cos(ang), s = Math.sin(ang), d = dot(k, v) * (1 - c), x = cross(k, v);
  return [v[0] * c + x[0] * s + k[0] * d, v[1] * c + x[1] * s + k[1] * d, v[2] * c + x[2] * s + k[2] * d];
}
const radial = (p) => norm(sub(p, MC));
function toBody(d) { return [MR[0][0] * d[0] + MR[1][0] * d[1] + MR[2][0] * d[2],
                             MR[0][1] * d[0] + MR[1][1] * d[1] + MR[2][1] * d[2],
                             MR[0][2] * d[0] + MR[1][2] * d[1] + MR[2][2] * d[2]]; }
function fromBody(d) { return [dot(MR[0], d), dot(MR[1], d), dot(MR[2], d)]; }
function latlon(p) { const b = toBody(radial(p));
  return [Math.asin(clamp(b[2], -1, 1)) * 180 / Math.PI, Math.atan2(b[1], b[0]) * 180 / Math.PI]; }
function bytes(id) {
  const el = $(id); const s = atob(el.textContent.trim()); el.textContent = "";
  const u = new Uint8Array(s.length);
  for (let i = 0; i < s.length; i++) u[i] = s.charCodeAt(i);
  return u.buffer;
}

// ---- WebGL ----------------------------------------------------------------
const canvas = $("c");
let gl = canvas.getContext("webgl2", { antialias: true });
const GL2 = !!gl;
if (!gl) {
  gl = canvas.getContext("webgl", { antialias: true }) || canvas.getContext("experimental-webgl");
  if (gl && !gl.getExtension("OES_element_index_uint")) gl = null;
}
if (!gl) { msg("This browser cannot show 3D (WebGL is off or not supported).<br>Try Chrome, Edge or Firefox with hardware acceleration on."); return; }
const ANISO = gl.getExtension("EXT_texture_filter_anisotropic") || gl.getExtension("WEBKIT_EXT_texture_filter_anisotropic");

// aH: true height (km over the 1737.4 km sphere); aC: the height the contour lines follow
// (smoothed on the image's terrain, like the Lunar Solver's overlay)
const VS = `
attribute vec3 aP; attribute float aH; attribute vec2 aT; attribute vec3 aN; attribute float aS; attribute float aC;
uniform mat4 uMVP; uniform vec3 uMc; uniform float uR, uK, uInset;
varying vec2 vT; varying vec3 vN; varying vec3 vW; varying float vS; varying vec3 vR; varying vec2 vE;
void main() {
  vec3 r = normalize(aP - uMc);
  vec3 p = uMc + r * (uR + uK * aH - uInset);
  vW = p; vT = aT; vN = aN; vS = aS; vR = r; vE = vec2(aH, aC);
  gl_Position = uMVP * vec4(p, 1.0);
}`;
// Elevation: the colour ramp mixed in as the Lunar Solver does it (colour x (floor +
// (1 - floor) x brightness), so shadows still show their height); contour lines a
// constant width on screen (uLw: device px per CSS px), faded where they crowd.
const FS = `
precision highp float;
uniform sampler2D uTex, uLut; uniform int uMode;
uniform float uGain, uGamma, uFill, uCut, uAlbG, uSw, uSm, uBack;
uniform float uElev, uLo, uHi, uShF, uIv, uIdx, uLw;
uniform vec3 uSun, uEarth, uHead;
varying vec2 vT; varying vec3 vN; varying vec3 vW; varying float vS; varying vec3 vR; varying vec2 vE;
float mtf(float x, float m) { return ((m - 1.0) * x) / ((2.0 * m - 1.0) * x - m); }
void main() {
  if (uMode == 1 && vS > uCut) discard;
  bool wall = uMode == 0 && vS > 0.5;
  vec3 n = normalize(vN);
  vec3 c;
  if (uMode == 1) {
    float a = texture2D(uTex, vT).r;
    float ci = dot(n, uSun);
    float ce = max(dot(normalize(vR), uEarth), 0.2);
    float ls = ci > 0.0 ? ci / (ci + ce) : 0.0;
    float x = clamp(uAlbG * a * ls / uSw, 0.0, 1.0);
    if (uSm > 0.0) x = mtf(x, uSm);
    c = vec3(x * uBack);
  } else {
    c = texture2D(uTex, vT).rgb * (1.0 - 0.55 * clamp(vS, 0.0, 1.0));   // vS = 1 on the edge walls
  }
  c = pow(max(c * uGain, vec3(0.0)), vec3(uGamma));
  c += uFill * (0.3 + 0.7 * max(dot(n, uHead), 0.0));
  c = min(c, vec3(1.0));
  if (uElev > 0.0 && !wall) {
    float t = clamp((vE.x - uLo) / max(uHi - uLo, 1e-6), 0.0, 1.0);
    vec3 ramp = texture2D(uLut, vec2((t * 255.0 + 0.5) / 256.0, 0.5)).rgb;
    c = mix(c, ramp * (uShF + (1.0 - uShF) * dot(c, vec3(0.299, 0.587, 0.114))), uElev);
  }
#ifdef DERIV
  if (uIv > 0.0 && uMode == 0 && !wall) {           // the image only: 2 px/deg is too coarse for lines
    float f = vE.y / uIv, fw = fwidth(f);
    float d = abs(fract(f + 0.5) - 0.5) / max(fw, 1e-6);      // device px to the nearest line
    float m = mod(floor(f + 0.5), uIdx);
    bool ix = m < 0.5 || m > uIdx - 0.5;
    float hw = 0.5 * (ix ? 1.6 : 1.0) * uLw;
    float a = (ix ? 0.85 : 0.5) * (1.0 - smoothstep(hw - 0.5, hw + 0.5, d));
    a *= 1.0 - smoothstep(0.15, 0.35, fw * uLw);              // lines closer than ~5 px: fade out
    c = mix(c, vec3(1.0), a);
  }
#endif
  gl_FragColor = vec4(c, 1.0);
}`;
const FSP = `
precision highp float;
uniform int uMode; uniform float uCut, uFar; uniform vec3 uEye;
varying vec2 vT; varying vec3 vN; varying vec3 vW; varying float vS; varying vec3 vR; varying vec2 vE;
void main() {
  if (uMode == 1 && vS > uCut) discard;
  float d = floor(clamp(length(vW - uEye) / uFar, 0.0, 1.0) * 16777215.0);
  float r = floor(d / 65536.0); d -= r * 65536.0;
  float g = floor(d / 256.0); float b = d - g * 256.0;
  gl_FragColor = vec4(r / 255.0, g / 255.0, b / 255.0, uMode == 1 ? 0.5 : 1.0);   // alpha: which surface
}`;
function shader(type, src) {
  const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
  return s;
}
function program(fs, vs) {
  const p = gl.createProgram();
  gl.attachShader(p, shader(gl.VERTEX_SHADER, vs || VS)); gl.attachShader(p, shader(gl.FRAGMENT_SHADER, fs));
  ["aP", "aH", "aT", "aN", "aS", "aC"].forEach((n, i) => gl.bindAttribLocation(p, i, n));
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
  const u = {};
  const n = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS);
  for (let i = 0; i < n; i++) { const a = gl.getActiveUniform(p, i); u[a.name] = gl.getUniformLocation(p, a.name); }
  return { p, u };
}
// Contour lines need screen-space derivatives (fwidth). WebGL 2 has them only in GLSL ES
// 3.00 (its 1.00 shaders refuse the extension), so there the main shaders are ported to
// 3.00; WebGL 1 has them as an extension. Without them the page still runs, with colours
// but no contours.
let DERIV = false;
function glsl300(src, frag) {
  let s = src.replace(/\battribute\b/g, "in").replace(/\bvarying\b/g, frag ? "in" : "out");
  if (frag) s = s.replace(/\btexture2D\(/g, "texture(").replace(/\bgl_FragColor\b/g, "fragColor")
                 .replace("precision highp float;", "precision highp float;\nout vec4 fragColor;");
  return "#version 300 es\n" + (frag ? "#define DERIV 1\n" : "") + s.replace(/^\s+/, "");
}
function mainProgram() {
  try {
    if (GL2) { const p = program(glsl300(FS, true), glsl300(VS, false)); DERIV = true; return p; }
    if (gl.getExtension("OES_standard_derivatives")) {
      const p = program("#extension GL_OES_standard_derivatives : enable\n#define DERIV 1\n" + FS);
      DERIV = true; return p;
    }
  } catch (err) { console.warn("Contour lines are off: " + (err && err.message || err)); }
  return program(FS);
}
function lutTexture(b64) {                 // the colour ramp, 256 x 1 RGB
  const s = atob(b64 || ""), u = new Uint8Array(768);
  for (let i = 0; i < Math.min(s.length, 768); i++) u[i] = s.charCodeAt(i);
  const t = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, t);
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, 256, 1, 0, gl.RGB, gl.UNSIGNED_BYTE, u);
  for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR],
                        [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, k, v);
  return { t, u };
}
function buffer(data, target) {
  const b = gl.createBuffer(); gl.bindBuffer(target || gl.ARRAY_BUFFER, b);
  gl.bufferData(target || gl.ARRAY_BUFFER, data, gl.STATIC_DRAW); return b;
}
function texture(img) {
  const t = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, t);
  let src = img;
  const mx = gl.getParameter(gl.MAX_TEXTURE_SIZE);
  if (img.naturalWidth > mx || img.naturalHeight > mx) {
    const s = mx / Math.max(img.naturalWidth, img.naturalHeight), cv = document.createElement("canvas");
    cv.width = Math.floor(img.naturalWidth * s); cv.height = Math.floor(img.naturalHeight * s);
    cv.getContext("2d").drawImage(img, 0, 0, cv.width, cv.height); src = cv;
  }
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, gl.RGB, gl.UNSIGNED_BYTE, src);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  if (GL2) {
    gl.generateMipmap(gl.TEXTURE_2D);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
    if (ANISO) gl.texParameterf(gl.TEXTURE_2D, ANISO.TEXTURE_MAX_ANISOTROPY_EXT,
                                Math.min(8, gl.getParameter(ANISO.MAX_TEXTURE_MAX_ANISOTROPY_EXT)));
  } else {
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  }
  return t;
}

// ---- meshes -----------------------------------------------------------------
function gridIndex(gh, gw, ok) {
  const out = new Uint32Array((gh - 1) * (gw - 1) * 6); let n = 0;
  for (let j = 0; j < gh - 1; j++) for (let i = 0; i < gw - 1; i++) {
    const a = j * gw + i, b = a + 1, c = a + gw, d = c + 1;
    if (ok && !(ok[a] && ok[b] && ok[c] && ok[d])) continue;
    out[n++] = a; out[n++] = c; out[n++] = b; out[n++] = b; out[n++] = c; out[n++] = d;
  }
  return out.subarray(0, n);
}
// normals of the exaggerated surface (central differences on the grid)
function gridNormals(P, H, gh, gw, ok, k, inset, wrap, out) {
  const nv = gh * gw, E = new Float32Array(nv * 3);
  for (let v = 0; v < nv; v++) {
    const x = P[3 * v] - MC[0], y = P[3 * v + 1] - MC[1], z = P[3 * v + 2] - MC[2];
    const s = (R + k * H[v] - inset) / (Math.hypot(x, y, z) || 1);
    E[3 * v] = MC[0] + x * s; E[3 * v + 1] = MC[1] + y * s; E[3 * v + 2] = MC[2] + z * s;
  }
  for (let j = 0; j < gh; j++) for (let i = 0; i < gw; i++) {
    const v = j * gw + i;
    let il = i - 1, ir = i + 1;
    if (wrap) { if (il < 0) il = gw - 2; if (ir >= gw) ir = 1; }
    let l = il >= 0 ? j * gw + il : v, r = ir < gw ? j * gw + ir : v;
    let u = j > 0 ? v - gw : v, d = j < gh - 1 ? v + gw : v;
    if (ok) { if (!ok[l]) l = v; if (!ok[r]) r = v; if (!ok[u]) u = v; if (!ok[d]) d = v; }
    const ax = E[3 * r] - E[3 * l], ay = E[3 * r + 1] - E[3 * l + 1], az = E[3 * r + 2] - E[3 * l + 2];
    const bx = E[3 * d] - E[3 * u], by = E[3 * d + 1] - E[3 * u + 1], bz = E[3 * d + 2] - E[3 * u + 2];
    let nx = ay * bz - az * by, ny = az * bx - ax * bz, nz = ax * by - ay * bx;
    const rx = E[3 * v] - MC[0], ry = E[3 * v + 1] - MC[1], rz = E[3 * v + 2] - MC[2];
    if (nx * rx + ny * ry + nz * rz < 0) { nx = -nx; ny = -ny; nz = -nz; }
    let L = Math.hypot(nx, ny, nz);
    if (!(L > 0)) { nx = rx; ny = ry; nz = rz; L = Math.hypot(nx, ny, nz) || 1; }
    out[3 * v] = nx / L; out[3 * v + 1] = ny / L; out[3 * v + 2] = nz / L;
  }
}

const T = META.tile, TGH = T.gh, TGW = T.gw, TNV = TGH * TGW;
const SKIRT = 4.0;          // km (true height) the walls along the image's edges hang down
let tile, globe = null, tileClamp, globeClamp, progMain, progPick, texTile, texAlb, lut = null;
let tP, tH, tT, tN, tOK, skOrig, tC;
let gP, gH, gT, gS, gN, GR, GC;
const EL = META.elev || null;              // the Elevation section (null: no heights to show)

// Heights the contour lines follow: the terrain smoothed by about EL.smooth_km
// (NaN-aware Gaussian, as lunar_elevation.smoothed does for the Lunar Solver):
// on raw LOLA a contour at a mare's own level traces every metre of noise.
function contourHeights(out) {
  if (!EL) { out.set(tH.subarray(0, TNV)); return; }
  const sig = Math.max(0.7, EL.smooth_km / Math.max(T.spacing_km, 1e-6)), r = Math.ceil(3 * sig);
  const wt = new Float32Array(2 * r + 1);
  let ws = 0;
  for (let i = -r; i <= r; i++) { wt[i + r] = Math.exp(-i * i / (2 * sig * sig)); ws += wt[i + r]; }
  for (let i = 0; i < wt.length; i++) wt[i] /= ws;
  const nh = new Float32Array(TNV), dh = new Float32Array(TNV);
  for (let j = 0; j < TGH; j++) for (let i = 0; i < TGW; i++) {        // along rows
    let s = 0, w = 0;
    for (let k = Math.max(-r, -i); k <= Math.min(r, TGW - 1 - i); k++) {
      const v = j * TGW + i + k;
      if (tOK[v]) { s += wt[k + r] * tH[v]; w += wt[k + r]; }
    }
    nh[j * TGW + i] = s; dh[j * TGW + i] = w;
  }
  for (let j = 0; j < TGH; j++) for (let i = 0; i < TGW; i++) {        // down columns
    let s = 0, w = 0;
    for (let k = Math.max(-r, -j); k <= Math.min(r, TGH - 1 - j); k++) {
      const v = (j + k) * TGW + i;
      s += wt[k + r] * nh[v]; w += wt[k + r] * dh[v];
    }
    const v = j * TGW + i;
    out[v] = tOK[v] && w > 1e-3 ? s / w : tH[v];
  }
}

function buildTile() {
  const qp = new Uint16Array(bytes("b_tp")), qh = new Uint16Array(bytes("b_th"));
  tOK = new Uint8Array(TNV);
  for (let v = 0; v < TNV; v++) if (qh[v] !== 65535) tOK[v] = 1;
  // skirts: a wall hanging from every outer edge, so the gap between the image's
  // edge and the (lower, coarser) rest of the Moon never shows through to space
  const qok = (j, i) => j >= 0 && i >= 0 && j < TGH - 1 && i < TGW - 1 && tOK[j * TGW + i] &&
      tOK[j * TGW + i + 1] && tOK[(j + 1) * TGW + i] && tOK[(j + 1) * TGW + i + 1];
  const edges = [];
  for (let j = 0; j < TGH - 1; j++) for (let i = 0; i < TGW - 1; i++) {
    if (!qok(j, i)) continue;
    const a = j * TGW + i, b = a + 1, c = a + TGW, d = c + 1;
    if (!qok(j - 1, i)) edges.push(a, b);
    if (!qok(j + 1, i)) edges.push(c, d);
    if (!qok(j, i - 1)) edges.push(a, c);
    if (!qok(j, i + 1)) edges.push(b, d);
  }
  const sk = new Map();
  for (const v of edges) if (!sk.has(v)) sk.set(v, TNV + sk.size);
  const NV = TNV + sk.size;
  tP = new Float32Array(NV * 3); tH = new Float32Array(NV); tT = new Float32Array(NV * 2); tN = new Float32Array(NV * 3);
  for (let v = 0; v < TNV; v++) {
    for (let k = 0; k < 3; k++) tP[3 * v + k] = T.p0[k] + qp[3 * v + k] * T.ps[k];
    if (tOK[v]) tH[v] = T.h0 + qh[v] * T.hs;
  }
  tC = new Float32Array(NV); contourHeights(tC);
  const [x0, y0, st] = T.reg, [rx, ry, rw, rh] = T.rect;
  for (let j = 0; j < TGH; j++) for (let i = 0; i < TGW; i++) {
    const v = j * TGW + i;
    tT[2 * v] = (x0 + i * st - rx + 0.5) / rw; tT[2 * v + 1] = (y0 + j * st - ry + 0.5) / rh;
  }
  skOrig = new Uint32Array(sk.size);
  for (const [v, s] of sk) {
    skOrig[s - TNV] = v;
    tP[3 * s] = tP[3 * v]; tP[3 * s + 1] = tP[3 * v + 1]; tP[3 * s + 2] = tP[3 * v + 2];
    tH[s] = tH[v] - SKIRT; tT[2 * s] = tT[2 * v]; tT[2 * s + 1] = tT[2 * v + 1]; tC[s] = tC[v];
  }
  const base = gridIndex(TGH, TGW, tOK), idx = new Uint32Array(base.length + edges.length * 3);
  idx.set(base);
  let n = base.length;
  for (let e = 0; e < edges.length; e += 2) {
    const a = edges[e], b = edges[e + 1], sa = sk.get(a), sb = sk.get(b);
    idx[n++] = a; idx[n++] = b; idx[n++] = sa; idx[n++] = b; idx[n++] = sb; idx[n++] = sa;
  }
  const wall = new Float32Array(NV); wall.fill(1, TNV);
  tile = { bP: buffer(tP), bH: buffer(tH), bT: buffer(tT), bN: buffer(tN), bS: buffer(wall), bC: buffer(tC),
           bI: buffer(idx, gl.ELEMENT_ARRAY_BUFFER), n: idx.length };
  // ground-clearance map: highest point per cell of the sphere's tangent plane
  let xmin = 1e9, xmax = -1e9, ymin = 1e9, ymax = -1e9;
  const sx = new Float32Array(TNV), sy = new Float32Array(TNV);
  for (let v = 0; v < TNV; v++) {
    if (!tOK[v]) continue;
    const d = radial([tP[3 * v], tP[3 * v + 1], tP[3 * v + 2]]);
    sx[v] = MC[0] + R * d[0]; sy[v] = MC[1] + R * d[1];
    xmin = Math.min(xmin, sx[v]); xmax = Math.max(xmax, sx[v]); ymin = Math.min(ymin, sy[v]); ymax = Math.max(ymax, sy[v]);
  }
  let b = Math.max(2 * T.spacing_km, 0.05);
  b = Math.max(b, (xmax - xmin) / 2048, (ymax - ymin) / 2048);
  const nx = Math.ceil((xmax - xmin) / b) + 1, ny = Math.ceil((ymax - ymin) / b) + 1;
  const hm = new Float32Array(nx * ny).fill(-1e9);
  for (let v = 0; v < TNV; v++) {
    if (!tOK[v]) continue;
    const c = Math.floor((sx[v] - xmin) / b) + nx * Math.floor((sy[v] - ymin) / b);
    if (tH[v] > hm[c]) hm[c] = tH[v];
  }
  const hd = Float32Array.from(hm);              // grow one cell so gaps between rows fill
  for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    let m = hm[j * nx + i];
    for (let dj = -1; dj <= 1; dj++) for (let di = -1; di <= 1; di++) {
      const jj = j + dj, ii = i + di;
      if (jj >= 0 && jj < ny && ii >= 0 && ii < nx) m = Math.max(m, hm[jj * nx + ii]);
    }
    hd[j * nx + i] = m;
  }
  tileClamp = (d) => {                            // d: unit radial of the camera
    if (d[2] < 0.05) return null;
    const x = MC[0] + R * d[0], y = MC[1] + R * d[1];
    const i = Math.floor((x - xmin) / b), j = Math.floor((y - ymin) / b);
    if (i < 0 || j < 0 || i >= nx || j >= ny) return null;
    const h = hd[j * nx + i]; return h > -1e8 ? h : null;
  };
}

function buildGlobe() {
  GR = G.rows; GC = G.cols;
  const nv = GR * GC, qh = new Uint16Array(bytes("b_gh")), qs = new Int16Array(bytes("b_gs"));
  gP = new Float32Array(nv * 3); gH = new Float32Array(nv); gT = new Float32Array(nv * 2);
  gS = new Float32Array(nv); gN = new Float32Array(nv * 3);
  for (let r = 0; r < GR; r++) {
    const lat = (90 - r / G.ppd) * Math.PI / 180, cl = Math.cos(lat), sl = Math.sin(lat);
    for (let c = 0; c < GC; c++) {
      const v = r * GC + c, lon = (c / G.ppd) * Math.PI / 180;
      const w = fromBody([cl * Math.cos(lon), cl * Math.sin(lon), sl]);
      gP[3 * v] = MC[0] + R * w[0]; gP[3 * v + 1] = MC[1] + R * w[1]; gP[3 * v + 2] = MC[2] + R * w[2];
      gH[v] = G.h0 + qh[v] * G.hs; gS[v] = qs[v] * G.sd_scale;
      gT[2 * v] = c / (GC - 1); gT[2 * v + 1] = r / (GR - 1);
    }
  }
  const idx = gridIndex(GR, GC, null);
  globe = { bP: buffer(gP), bH: buffer(gH), bT: buffer(gT), bN: buffer(gN), bS: buffer(gS),
            bI: buffer(idx, gl.ELEMENT_ARRAY_BUFFER), n: idx.length };
  globe.bC = globe.bH;                     // (no contours are drawn on the rest of the Moon)
  const hm = new Float32Array(nv);               // max over the 4 nodes of each cell
  for (let r = 0; r < GR; r++) for (let c = 0; c < GC; c++) {
    const v = r * GC + c, r1 = Math.min(r + 1, GR - 1), c1 = Math.min(c + 1, GC - 1);
    hm[v] = Math.max(gH[v], gH[r * GC + c1], gH[r1 * GC + c], gH[r1 * GC + c1]);
  }
  globeClamp = (d) => {
    const b = toBody(d), lat = Math.asin(clamp(b[2], -1, 1)) * 180 / Math.PI;
    let lon = Math.atan2(b[1], b[0]) * 180 / Math.PI; if (lon < 0) lon += 360;
    const r = clamp(Math.floor((90 - lat) * G.ppd), 0, GR - 1), c = clamp(Math.floor(lon * G.ppd), 0, GC - 1);
    return hm[r * GC + c];
  };
}

// ---- state ------------------------------------------------------------------------
const S = { k: META.exag, gain: 1, gamma: 1, fill: 0, globe: !!G, back: 1 };
// Elevation section: colours (col, strength), contours (con, interval km or "auto"), the
// colour range in km, and whether saved pictures carry the scale
const E = { col: false, str: 0.6, con: false, iv: "auto", lo: EL ? EL.lo : 0, hi: EL ? EL.hi : 1, scale: true, open: false };
const cam = { P: [0, 0, 100], F: [0, 0, -1], U: [0, 1, 0], fov: 45 * Math.PI / 180 };
let W = 1, H = 1, dpr = 1, pivot = null, raf = 0, anim = null, last = 0;
const keys = new Set();
const inset = () => 0.3 + 0.2 * S.k;
const right = () => norm(cross(cam.F, cam.U));
function level(hint) {
  let u = sub(hint, mul(cam.F, dot(hint, cam.F)));
  if (len(u) < 1e-6) u = sub(cam.U, mul(cam.F, dot(cam.U, cam.F)));
  cam.U = norm(u);
}
function groundR(p) {                    // radius of the drawn ground under p (null = none)
  const d = radial(p); let r = null;
  const ht = tileClamp(d); if (ht !== null) r = R + S.k * ht;
  if (S.globe && globeClamp) { const g = R + S.k * globeClamp(d) - inset(); r = r === null ? g : Math.max(r, g); }
  return r;
}
function keepAbove() {
  const g = groundR(cam.P); if (g === null) return;
  const lo = g + 0.05, dc = len(sub(cam.P, MC));
  if (dc < lo) cam.P = add(MC, mul(radial(cam.P), lo));
}
function altitude() {
  const g = groundR(cam.P), dc = len(sub(cam.P, MC));
  return dc - (g === null ? R : g);
}
function turn(pt, axis, ang) {           // rigid turn of the camera about a point
  cam.P = add(pt, rot(sub(cam.P, pt), axis, ang)); cam.F = norm(rot(cam.F, axis, ang)); cam.U = norm(rot(cam.U, axis, ang));
}

// ---- matrices ------------------------------------------------------------------
// o (optional, for rendered frames): aspect, tan = tan(vertical half-angle), and
// win = [x0, x1, y0, y1], the part of the frame this pass draws, in NDC with y running
// DOWN, so a tile is drawn upside down and readPixels hands back top-down rows
function frameMats(o) {
  o = o || {};
  const f = cam.F, r = right(), u = cross(r, f), p = cam.P;
  const view = [r[0], u[0], -f[0], 0, r[1], u[1], -f[1], 0, r[2], u[2], -f[2], 0,
                -dot(r, p), -dot(u, p), dot(f, p), 1];
  const dc = len(sub(p, MC));
  const near = clamp(altitude() * 0.1, 0.001, 2000), far = dc + 1.1 * R + 50;
  const t = 1 / (o.tan || Math.tan(cam.fov / 2)), a = o.aspect || W / H;
  const proj = [t / a, 0, 0, 0, 0, t, 0, 0, 0, 0, (far + near) / (near - far), -1, 0, 0, 2 * far * near / (near - far), 0];
  const m = new Float32Array(16);
  for (let c = 0; c < 4; c++) for (let rr = 0; rr < 4; rr++) {
    let s = 0; for (let k = 0; k < 4; k++) s += proj[k * 4 + rr] * view[c * 4 + k]; m[c * 4 + rr] = s;
  }
  if (o.win) {
    const [x0, x1, y0, y1] = o.win, sx = 2 / (x1 - x0), sy = 2 / (y1 - y0), cx = (x0 + x1) / 2, cy = (y0 + y1) / 2;
    for (let c = 0; c < 4; c++) {
      const X = m[c * 4], Y = m[c * 4 + 1], Wc = m[c * 4 + 3];
      m[c * 4] = sx * (X - cx * Wc); m[c * 4 + 1] = sy * (-Y - cy * Wc);
    }
  }
  return { mvp: m, far };
}
function rayDir(cx, cy) {
  const w = canvas.clientWidth, h = canvas.clientHeight, t = Math.tan(cam.fov / 2);
  const r = right(), u = cross(r, cam.F);
  return norm(add(cam.F, add(mul(r, (2 * cx / w - 1) * t * w / h), mul(u, (1 - 2 * cy / h) * t))));
}
function sphereHit(o, d, rad) {
  const oc = sub(o, MC), b = dot(oc, d), c = dot(oc, oc) - rad * rad, disc = b * b - c;
  if (disc < 0) return null;
  const t = -b - Math.sqrt(disc); return t > 0 ? add(o, mul(d, t)) : null;
}

// ---- drawing ------------------------------------------------------------------
function bindMesh(m) {
  const at = (loc, b, n) => { gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, n, gl.FLOAT, false, 0, 0); };
  at(0, m.bP, 3); at(1, m.bH, 1); at(2, m.bT, 2); at(3, m.bN, 3);
  if (m.bS) at(4, m.bS, 1); else { gl.disableVertexAttribArray(4); gl.vertexAttrib1f(4, -1e6); }
  if (m.bC) at(5, m.bC, 1); else { gl.disableVertexAttribArray(5); gl.vertexAttrib1f(5, 0); }
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, m.bI);
}
function common(pr, mats) {
  const u = pr.u;
  gl.uniformMatrix4fv(u.uMVP, false, mats.mvp);
  gl.uniform3fv(u.uMc, MC); gl.uniform1f(u.uR, R); gl.uniform1f(u.uK, S.k);
  if (u.uCut) gl.uniform1f(u.uCut, G ? G.cut_px : 0);
}
function drawMeshes(pr, mats, pick) {
  const u = pr.u;
  gl.uniform1i(u.uMode, 0); gl.uniform1f(u.uInset, 0);
  if (!pick) { gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, texTile); gl.uniform1i(u.uTex, 0); }
  bindMesh(tile); gl.drawElements(gl.TRIANGLES, tile.n, gl.UNSIGNED_INT, 0);
  if (globe && S.globe) {
    gl.uniform1i(u.uMode, 1); gl.uniform1f(u.uInset, inset());
    if (!pick) gl.bindTexture(gl.TEXTURE_2D, texAlb);
    bindMesh(globe); gl.drawElements(gl.TRIANGLES, globe.n, gl.UNSIGNED_INT, 0);
  }
}
function resize() {
  dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.max(1, Math.round(canvas.clientWidth * dpr)), h = Math.max(1, Math.round(canvas.clientHeight * dpr));
  if (w !== W || h !== H) {
    W = w; H = h; canvas.width = W; canvas.height = H;
    if (pickFbo) gl.deleteFramebuffer(pickFbo);
    pickFbo = null;
  }
}
function shade(mats, lw) {              // the scene into whatever framebuffer is bound
  // lw: output px per CSS px, so contour lines keep their on-screen width in big frames
  const pr = progMain, u = pr.u; gl.useProgram(pr.p); common(pr, mats);
  gl.uniform1f(u.uGain, S.gain); gl.uniform1f(u.uGamma, S.gamma); gl.uniform1f(u.uFill, S.fill);
  gl.uniform1f(u.uSw, META.stretch.w); gl.uniform1f(u.uSm, META.stretch.m);
  gl.uniform1f(u.uAlbG, G ? G.gain : 1); gl.uniform1f(u.uBack, S.back);
  gl.uniform3fv(u.uSun, norm(VW.sun)); gl.uniform3fv(u.uEarth, norm(VW.earth));
  gl.uniform3fv(u.uHead, norm(add(mul(cam.F, -1), add(mul(cam.U, 0.6), mul(right(), -0.4)))));
  const f1 = (name, v) => { if (u[name]) gl.uniform1f(u[name], v); };
  f1("uElev", EL && E.col ? E.str : 0);
  f1("uLo", E.lo); f1("uHi", E.hi); f1("uShF", EL ? EL.shade_floor : 0.3);
  const iv = contoursOn() ? curIv() : 0;
  f1("uIv", iv); f1("uIdx", iv > 0 ? indexEvery(iv) : 5); f1("uLw", lw || dpr);
  if (u.uLut && lut) {
    gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, lut.t); gl.uniform1i(u.uLut, 1);
    gl.activeTexture(gl.TEXTURE0);
  }
  drawMeshes(pr, mats, false);
}
function render() {
  resize();
  const mats = frameMats();
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  gl.viewport(0, 0, W, H); gl.clearColor(0, 0, 0, 1);
  gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT); gl.enable(gl.DEPTH_TEST);
  shade(mats);
  pickStale = true;
  hudAlt();
  placeGuide();
}
function req() { if (!raf) raf = requestAnimationFrame(tick); }

// ---- picking (distance along the cursor ray, encoded in RGB) ----------------------
let pickFbo = null, pickTex, pickDepth, pickStale = true, pickFar = 1;
const px = new Uint8Array(4);
function pickTarget() {
  if (pickFbo) return;
  if (pickTex) { gl.deleteTexture(pickTex); gl.deleteRenderbuffer(pickDepth); }
  pickStale = true;
  pickFbo = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, pickFbo);
  pickTex = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, pickTex);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, W, H, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, pickTex, 0);
  pickDepth = gl.createRenderbuffer(); gl.bindRenderbuffer(gl.RENDERBUFFER, pickDepth);
  gl.renderbufferStorage(gl.RENDERBUFFER, GL2 ? gl.DEPTH_COMPONENT24 : gl.DEPTH_COMPONENT16, W, H);
  gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, pickDepth);
}
let pickSig = "";
function pick(cx, cy) {
  resize(); pickTarget();
  gl.bindFramebuffer(gl.FRAMEBUFFER, pickFbo);
  // the pick image must be of this exact camera (moves render on the next frame)
  const sig = [cam.P, cam.F, cam.U, W, H, S.k, S.globe].join(",");
  if (pickStale || sig !== pickSig) {
    pickSig = sig;
    const mats = frameMats(); pickFar = mats.far;
    gl.viewport(0, 0, W, H); gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT); gl.enable(gl.DEPTH_TEST);
    const pr = progPick; gl.useProgram(pr.p); common(pr, mats);
    gl.uniform1f(pr.u.uFar, pickFar); gl.uniform3fv(pr.u.uEye, cam.P);
    drawMeshes(pr, mats, true);
    pickStale = false;
  }
  const ix = clamp(Math.floor(cx * dpr), 0, W - 1), iy = clamp(Math.floor(cy * dpr), 0, H - 1);
  gl.readPixels(ix, H - 1 - iy, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px);
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  if (px[3] === 0) return null;
  const d = (px[0] * 65536 + px[1] * 256 + px[2]) / 16777215 * pickFar;
  // the distance belongs to that pixel's CENTRE ray (half a pixel is ~0.6 km at 1300 km)
  const q = add(cam.P, mul(rayDir((ix + 0.5) / dpr, (iy + 0.5) / dpr), d));
  q.globe = px[3] < 192;                 // hit the rest of the Moon (drawn inset), not the image
  return q;
}

// ---- views ---------------------------------------------------------------------------
const fovT = () => Math.tan(cam.fov / 2);
function viewPose(name) {
  const E = norm(VW.earth), T0 = VW.target, up0 = radial(T0);
  const big = META.whole || VW.ext > 0.6 * R;     // a disc or most of one: frame the globe
  let P, F, Uh;
  if (name === "globe" || (name === "earth" && big)) {
    const d = (name === "globe" ? 1.25 : 1.06) * R / Math.sin(cam.fov / 2);
    P = add(MC, mul(E, d)); F = mul(E, -1); Uh = VW.up;
  } else if (name === "earth") {
    P = add(T0, mul(E, VW.ext * 1.1 / fovT())); F = mul(E, -1); Uh = VW.up;
  } else if (name === "top") {
    P = add(T0, mul(up0, Math.min(VW.ext, R) * 1.1 / fovT())); F = mul(up0, -1); Uh = VW.north;
  } else if (big) {                         // tilted disc: turn the globe 35 deg
    // (from the image's bottom edge, like the close-up view)
    let dn = sub(VW.up, mul(E, dot(VW.up, E)));
    dn = len(dn) > 1e-6 ? norm(dn) : [0, 0, 1];
    const a = 35 * Math.PI / 180, dir = norm(add(mul(E, Math.cos(a)), mul(dn, -Math.sin(a))));
    P = add(MC, mul(dir, 1.1 * R / Math.sin(cam.fov / 2))); F = mul(dir, -1); Uh = VW.up;
  } else {                                  // tilted: from the image's bottom edge, 32 deg up
    let hz = sub(VW.up, mul(up0, dot(VW.up, up0)));
    hz = len(hz) > 1e-6 ? norm(hz) : norm(sub(VW.north, mul(up0, dot(VW.north, up0))));
    const el = 32 * Math.PI / 180, d = VW.ext / fovT();
    P = add(T0, mul(add(mul(up0, Math.sin(el)), mul(hz, -Math.cos(el))), d));
    F = norm(sub(T0, P)); Uh = up0;
  }
  let U = sub(Uh, mul(F, dot(Uh, F)));
  if (len(U) < 1e-6) U = Math.abs(F[2]) < 0.9 ? [0, 0, 1] : [0, 1, 0];
  return { P, F: norm(F), U: norm(sub(U, mul(F, dot(U, F)))) };
}
function setPose(p) { cam.P = p.P; cam.F = p.F; cam.U = p.U; }
function slerp(a, b, s) {
  const c = clamp(dot(a, b), -1, 1), om = Math.acos(c);
  if (om < 1e-5) return norm(add(mul(a, 1 - s), mul(b, s)));
  let ax = cross(a, b);
  if (len(ax) < 1e-9) ax = Math.abs(a[0]) < 0.9 ? cross(a, [1, 0, 0]) : cross(a, [0, 1, 0]);
  return norm(rot(a, norm(ax), om * s));
}
function flyTo(p, ms) {
  stopPlay();
  anim = { a: { P: cam.P, F: cam.F, U: cam.U }, b: p, t0: performance.now(), ms: ms || 900 }; req();
}
function stepAnim(now) {
  const s0 = clamp((now - anim.t0) / anim.ms, 0, 1), s = s0 * s0 * (3 - 2 * s0), a = anim.a, b = anim.b;
  const ra = sub(a.P, MC), rb = sub(b.P, MC), la = len(ra), lb = len(rb);
  cam.P = add(MC, mul(slerp(norm(ra), norm(rb), s), la * Math.pow(lb / la, s)));
  cam.F = slerp(a.F, b.F, s);
  const u = slerp(a.U, b.U, s);
  cam.U = norm(sub(u, mul(cam.F, dot(u, cam.F))));
  if (s0 >= 1) anim = null;
}

// ---- input ------------------------------------------------------------------------
let drag = null;
canvas.addEventListener("contextmenu", (e) => e.preventDefault());
canvas.addEventListener("pointerdown", (e) => {
  canvas.focus(); anim = null; stopPlay();
  let mode = "orbit";
  if (e.button === 2 || (e.button === 0 && e.shiftKey)) mode = "pan";
  if (e.button === 1 || (e.button === 0 && (e.ctrlKey || e.altKey || e.metaKey))) mode = "look";
  e.preventDefault();
  const q = pick(e.offsetX, e.offsetY);
  drag = { mode, x: e.offsetX, y: e.offsetY, id: e.pointerId };
  if (mode === "orbit") {
    const far = len(sub(cam.P, MC)) > 2.2 * R;
    if (far || (!q && !pivot)) drag.globe = true;
    else { drag.globe = false; drag.pt = q || pivot; pivot = drag.pt; }
  } else if (mode === "pan") {
    const g = q || sphereHit(cam.P, rayDir(e.offsetX, e.offsetY), R);
    if (g) { drag.g = g; drag.rg = len(sub(g, MC)); }
  }
  try { canvas.setPointerCapture(e.pointerId); } catch (err) { /* synthetic / lost pointer */ }
  canvas.classList.add("drag");
});
canvas.addEventListener("pointermove", (e) => {
  if (!drag) { hoverAt(e.offsetX, e.offsetY); return; }
  const dx = e.offsetX - drag.x, dy = e.offsetY - drag.y; drag.x = e.offsetX; drag.y = e.offsetY;
  if (!dx && !dy) return;
  const a = 0.0055;
  if (drag.mode === "orbit") {
    if (drag.globe) {
      turn(MC, cam.U, -dx * a); turn(MC, right(), -dy * a);
    } else {
      const T0 = drag.pt, A = radial(T0);
      turn(T0, A, -dx * a);
      const r = right(), v = norm(sub(cam.P, T0));
      const el = Math.asin(clamp(dot(v, A), -1, 1)), sg = Math.sign(dot(cross(r, v), A)) || 1;
      const el2 = clamp(el + dy * a, -45 * Math.PI / 180, 89.5 * Math.PI / 180);
      turn(T0, r, sg * (el2 - el));
    }
  } else if (drag.mode === "pan") {
    if (drag.g) {
      const h = sphereHit(cam.P, rayDir(e.offsetX, e.offsetY), drag.rg);
      if (h) {
        const a1 = norm(sub(h, MC)), b1 = norm(sub(drag.g, MC)), ax = cross(a1, b1), s = len(ax);
        if (s > 1e-12) turn(MC, mul(ax, 1 / s), Math.min(Math.atan2(s, dot(a1, b1)), 0.25));
      }
    } else {
      const d = len(sub(cam.P, MC)) * 2 * fovT() / canvas.clientHeight;
      cam.P = add(cam.P, add(mul(right(), -dx * d), mul(cam.U, dy * d)));
    }
  } else {
    const up = radial(cam.P);
    turn(cam.P, up, -dx * a * 0.6);
    const r = right(), el = Math.asin(clamp(dot(cam.F, up), -1, 1));
    const el2 = clamp(el - dy * a * 0.6, -89 * Math.PI / 180, 89 * Math.PI / 180);
    turn(cam.P, r, el2 - el);
    level(up);
  }
  keepAbove(); req();
});
const endDrag = (e) => { if (drag && e.pointerId === drag.id) { drag = null; canvas.classList.remove("drag"); } };
canvas.addEventListener("pointerup", endDrag); canvas.addEventListener("pointercancel", endDrag);
canvas.addEventListener("wheel", (e) => {
  e.preventDefault(); anim = null; stopPlay();
  let steps = e.deltaY / (e.deltaMode === 1 ? 3 : e.deltaMode === 2 ? 0.3 : 100);
  steps = clamp(steps, -4, 4);
  const k = Math.pow(0.82, -steps), dir = rayDir(e.offsetX, e.offsetY);
  // toward the surface under the cursor; over empty sky, toward the middle of the view
  let q = pick(e.offsetX, e.offsetY) || sphereHit(cam.P, dir, R) ||
          pick(canvas.clientWidth / 2, canvas.clientHeight / 2) || sphereHit(cam.P, cam.F, R) || MC;
  const P2 = add(q, mul(sub(cam.P, q), k));
  if (k < 1 && len(sub(P2, q)) < 0.01) return;
  if (len(sub(P2, MC)) > 40 * R) return;
  cam.P = P2; keepAbove(); req(); hoverAt(e.offsetX, e.offsetY);
}, { passive: false });
canvas.addEventListener("dblclick", (e) => {
  const q = pick(e.offsetX, e.offsetY); if (!q) return;
  const F = norm(sub(q, cam.P)), d = Math.max(len(sub(q, cam.P)) * 0.3, 0.3);
  const P = sub(q, mul(F, d)), up = radial(q);
  let U = sub(up, mul(F, dot(up, F))); U = len(U) > 1e-6 ? norm(U) : cam.U;
  pivot = q; flyTo({ P, F, U }, 800);
});
window.addEventListener("keydown", (e) => {
  if (e.target && (e.target.tagName === "INPUT" || e.target.tagName === "SELECT")) return;
  if (AN.busy) return;
  const k = e.key.toLowerCase();
  if (k === "h" || k === "?") { $("help").classList.toggle("show"); return; }
  if (k === "escape") { $("help").classList.remove("show"); return; }
  if ("1234".includes(k) && k.length === 1) { flyTo(viewPose(["earth", "tilt", "top", "globe"][+k - 1])); return; }
  if (k === "k" && !e.ctrlKey && !e.metaKey) { openAnim(true); addKey(); return; }
  if (k === "p" && !e.ctrlKey && !e.metaKey) { togglePlay(); return; }
  if (["w", "a", "s", "d", "q", "e", "arrowup", "arrowdown", "arrowleft", "arrowright", "pageup", "pagedown"].includes(k)) {
    keys.add(k); e.preventDefault(); anim = null; stopPlay(); last = 0; req();
  }
  if (e.key === "Shift") keys.add("shift");
});
window.addEventListener("keyup", (e) => { keys.delete(e.key.toLowerCase()); if (e.key === "Shift") keys.delete("shift"); });
window.addEventListener("blur", () => keys.clear());
function flyKeys(dt) {
  const up = radial(cam.P);
  const v = Math.max(altitude(), 0.3) * 0.9 * (keys.has("shift") ? 4 : 1) * dt;
  let f = sub(cam.F, mul(up, dot(cam.F, up)));
  f = len(f) > 1e-6 ? norm(f) : norm(sub(cam.U, mul(up, dot(cam.U, up))));
  const r = norm(cross(f, up));
  let m = [0, 0, 0];
  if (keys.has("w") || keys.has("arrowup")) m = add(m, f);
  if (keys.has("s") || keys.has("arrowdown")) m = sub(m, f);
  if (keys.has("d") || keys.has("arrowright")) m = add(m, r);
  if (keys.has("a") || keys.has("arrowleft")) m = sub(m, r);
  if (len(m) > 0) {
    const dir = norm(m), dc = len(sub(cam.P, MC));
    turn(MC, norm(cross(up, dir)), v / dc);
  }
  if (keys.has("e") || keys.has("pageup")) cam.P = add(cam.P, mul(up, v));
  if (keys.has("q") || keys.has("pagedown")) cam.P = sub(cam.P, mul(up, v));
  keepAbove();
}
function tick(now) {
  raf = 0;
  const dt = last ? Math.min((now - last) / 1000, 0.1) : 0.016; last = now;
  let more = false;
  if (anim) { stepAnim(now); more = !!anim; }
  if (keys.size && [...keys].some((k) => k !== "shift")) { flyKeys(dt); more = true; } else last = 0;
  if (AN.playing) { playStep(now); more = more || AN.playing; }
  render();
  if (more) req();
}

// ---- HUD ---------------------------------------------------------------------------
const fmtLL = (la, lo) => `${Math.abs(la).toFixed(2)}°${la >= 0 ? "N" : "S"}  ${Math.abs(lo).toFixed(2)}°${lo >= 0 ? "E" : "W"}`;
const fmtKm = (v) => (Math.abs(v) >= 100 ? v.toFixed(0) : Math.abs(v) >= 10 ? v.toFixed(1) : v.toFixed(2)) + " km";
let hoverT = 0;
function hoverAt(x, y) {
  const now = performance.now(); if (now - hoverT < 60) return; hoverT = now;
  const q = pick(x, y);
  if (!q) { $("hudc").innerHTML = "&nbsp;"; return; }
  const [la, lo] = latlon(q), h = (len(sub(q, MC)) - R + (q.globe ? inset() : 0)) / S.k;
  $("hudc").textContent = `Cursor  ${fmtLL(la, lo)}   height ${h >= 0 ? "+" : ""}${h.toFixed(2)} km` +
      (q.globe ? `   (rest of the Moon, coarse ${G.ppd} px/deg terrain)` : "");
}
function hudAlt() {
  const [la, lo] = latlon(cam.P);
  $("huda").textContent = `Camera  ${fmtKm(altitude())} above the ground over ${fmtLL(la, lo)}   (heights ×${S.k})`;
}

// ---- elevation: colours, contour lines and their scale ---------------------------------
// The numbers follow lunar_elevation (the Lunar Solver's overlay): the same nice
// intervals, index lines and tick labels.
const NICE = [1, 2, 2.5, 5], MINUS = "−";
function niceAtLeast(x) {
  x = Math.max(x, 1e-9); const e = Math.floor(Math.log10(x));
  for (const k of [e, e + 1]) for (const m of NICE) { const v = m * Math.pow(10, k); if (v >= x * (1 - 1e-9)) return v; }
  return Math.pow(10, e + 1);
}
// Auto: about EL.target lines over the range, never closer than steep slopes allow (slope_iv)
const niceInterval = (span) => Math.max(niceAtLeast(span / (EL ? EL.target : 12)), EL ? EL.min_iv : 0.025,
                                        EL && EL.slope_iv ? EL.slope_iv : 0);
function indexEvery(iv) {
  const m = iv / Math.pow(10, Math.floor(Math.log10(iv) + 1e-9));
  return Math.abs(m - 2.5) < 1e-6 ? 4 : 5;
}
function levelsIn(lo, hi, iv) {
  if (!(iv > 0) || !(hi > lo)) return [];
  const a = Math.ceil(lo / iv - 1e-9), b = Math.floor(hi / iv + 1e-9), out = [];
  if (b - a > 2000) return out;
  for (let k = a; k <= b; k++) out.push(k * iv);
  return out;
}
function decimalsFor(step) {
  for (let d = 0; d < 4; d++) { const x = step * Math.pow(10, d); if (Math.abs(x - Math.round(x)) < 1e-6) return d; }
  return 3;
}
function fmtH(v, step) {
  const s = Math.abs(v).toFixed(decimalsFor(step));
  return parseFloat(s) === 0 ? "0" : (v > 0 ? "+" : MINUS) + s;
}
const fmtIv = (iv) => iv < 1 ? Math.round(iv * 1000) + " m" : +iv.toFixed(3) + " km";
const curIv = () => (E.iv === "auto" ? niceInterval(E.hi - E.lo) : +E.iv);
const contoursOn = () => !!(EL && E.con && DERIV);
const elevShown = () => !!(EL && (E.col || contoursOn()));
const sourceText = () => /image/i.test(String(META.source || "")) ? "Derived from this image" : "NASA LOLA terrain";
let lutCanvas = null;
function rampCanvas() {
  if (lutCanvas || !lut) return lutCanvas;
  const cv = document.createElement("canvas"); cv.width = 256; cv.height = 1;
  const x = cv.getContext("2d"), im = x.createImageData(256, 1);
  for (let i = 0; i < 256; i++) { im.data.set([lut.u[3 * i], lut.u[3 * i + 1], lut.u[3 * i + 2], 255], 4 * i); }
  x.putImageData(im, 0, 0); lutCanvas = cv; return cv;
}
// The scale, drawn by the page and into saved pictures: x, y its top left, s its size
// (output px per CSS px); measure only when draw is false. -> { w, h }
function drawLegend(ctx, x, y, s, draw) {
  const pad = 8 * s, barW = 220 * s, barH = 10 * s, font = (px, b) => `${b ? "600 " : ""}${px * s}px "Segoe UI",system-ui,-apple-system,sans-serif`;
  const t1 = "Height (km) above the 1737.4 km sphere", t2 = sourceText();
  const iv = curIv(), con = contoursOn(), bar = !!(E.col && lut);
  const t3 = con ? `Contours every ${fmtIv(iv)} · thick every ${fmtIv(iv * indexEvery(iv))}` : "";
  ctx.save();
  ctx.font = font(12, true); let w = ctx.measureText(t1).width;
  ctx.font = font(11); w = Math.max(w, ctx.measureText(t2).width, t3 ? ctx.measureText(t3).width : 0, bar ? barW : 0);
  w += 2 * pad;
  // baselines below the top: title, source, (bar top, tick labels), contour note
  const b1 = pad + 12 * s, b2 = b1 + 15 * s, barY = b2 + 7 * s, bT = barY + barH + 15 * s;
  const b3 = (bar ? bT : b2) + 17 * s, last = t3 ? b3 : bar ? bT : b2;
  const h = last + 4 * s + pad;
  if (draw) {
    const r = 6 * s;
    ctx.beginPath();
    ctx.moveTo(x + r, y); ctx.lineTo(x + w - r, y); ctx.quadraticCurveTo(x + w, y, x + w, y + r);
    ctx.lineTo(x + w, y + h - r); ctx.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
    ctx.lineTo(x + r, y + h); ctx.quadraticCurveTo(x, y + h, x, y + h - r);
    ctx.lineTo(x, y + r); ctx.quadraticCurveTo(x, y, x + r, y); ctx.closePath();
    ctx.fillStyle = "rgba(18,20,24,0.82)"; ctx.fill();
    ctx.lineWidth = Math.max(1, s); ctx.strokeStyle = "#2e333b"; ctx.stroke();
    ctx.textBaseline = "alphabetic"; ctx.textAlign = "left";
    ctx.font = font(12, true); ctx.fillStyle = "#ffffff"; ctx.fillText(t1, x + pad, y + b1);
    ctx.font = font(11); ctx.fillStyle = "#aab0ba"; ctx.fillText(t2, x + pad, y + b2);
    if (bar) {
      const bx = x + pad, by = y + barY;
      ctx.imageSmoothingEnabled = true; ctx.drawImage(rampCanvas(), 0, 0, 256, 1, bx, by, barW, barH);
      ctx.lineWidth = Math.max(1, s); ctx.strokeStyle = "rgba(255,255,255,0.35)"; ctx.strokeRect(bx, by, barW, barH);
      // ticks: x on the bar, label centre (end labels kept inside the box), label
      const place = (step) => levelsIn(E.lo, E.hi, step).map((v) => {
        const tx = bx + barW * (v - E.lo) / (E.hi - E.lo), lab = fmtH(v, step), tw = ctx.measureText(lab).width;
        return { tx, lab, tw, lx: Math.min(Math.max(tx, bx + tw / 2 - 2 * s), bx + barW - tw / 2 + 2 * s) };
      });
      let step = niceAtLeast((E.hi - E.lo) / 6), ticks = place(step);
      const touch = (t) => t.some((a, i) => i > 0 && a.lx - a.tw / 2 < t[i - 1].lx + t[i - 1].tw / 2 + 5 * s);
      for (let guard = 0; guard < 8 && ticks.length > 2 && touch(ticks); guard++) {   // fewer ticks
        step = niceAtLeast(step * 1.01); ticks = place(step);
      }
      ctx.fillStyle = "#d8dce2"; ctx.strokeStyle = "#d8dce2"; ctx.textAlign = "center";
      for (const t of ticks) {
        ctx.beginPath(); ctx.moveTo(t.tx, by + barH); ctx.lineTo(t.tx, by + barH + 4 * s); ctx.stroke();
        ctx.fillText(t.lab, t.lx, y + bT);
      }
      ctx.textAlign = "left";
    }
    if (t3) { ctx.fillStyle = "#aab0ba"; ctx.fillText(t3, x + pad, y + b3); }
  }
  ctx.restore();
  return { w, h };
}
// the scale in rendered frames: sized by the frame's short side (a 1080p frame: 1.2x the page's)
const legendScale = (w, h) => Math.max(0.75, Math.min(w, h) / 900);
function burnLegend(ctx, w, h, s) {                 // into a saved picture, bottom right
  if (!E.scale || !elevShown()) return;
  const d = drawLegend(ctx, 0, 0, s, false);
  drawLegend(ctx, w - d.w - 12 * s, h - d.h - 10 * s, s, true);
}
function showLegend() {
  const box = $("elegend"), cv = $("lgc");
  if (!elevShown()) { box.style.display = "none"; return; }
  const ctx = cv.getContext("2d"), r = Math.min(window.devicePixelRatio || 1, 2), d = drawLegend(ctx, 0, 0, r, false);
  cv.width = Math.ceil(d.w); cv.height = Math.ceil(d.h);
  cv.style.width = d.w / r + "px"; cv.style.height = d.h / r + "px";
  drawLegend(cv.getContext("2d"), 0, 0, r, true);
  box.style.display = "block";
}
const ESTORE = () => STORE + ".elevation";
function saveElev() { try { localStorage.setItem(ESTORE(), JSON.stringify(E)); } catch (e) { /* storage blocked: kept until the page closes */ } }
function elevChanged() {
  const iv = curIv();
  $("eiv").options[0].textContent = "Auto (" + fmtIv(niceInterval(E.hi - E.lo)) + ")";
  $("elo").value = (+E.lo.toFixed(3)).toString(); $("ehi").value = (+E.hi.toFixed(3)).toString();
  $("oes").textContent = Math.round(E.str * 100) + "%";
  $("es").disabled = !E.col;
  $("eiv").disabled = !E.con;
  const n = levelsIn(E.lo, E.hi, iv).length;
  $("einfo").textContent = !DERIV ? "This browser cannot draw contour lines (no WebGL derivatives); the colours work." :
    E.con && E.iv !== "auto" && n > 60 ? `${n} lines across the colour range: where they crowd they fade out.` : "";
  showLegend(); saveElev(); req();
}
function openElev(on) {
  E.open = on === undefined ? !E.open : !!on;
  $("elev").classList.toggle("open", E.open);
  $("elevarr").textContent = E.open ? "hide" : "show";
  saveElev();
}
function setupElev() {
  if (!EL) { $("elev").style.display = "none"; return; }
  let saved = null;
  try { saved = JSON.parse(localStorage.getItem(ESTORE()) || "null"); } catch (e) { /* storage blocked or damaged */ }
  if (saved && typeof saved === "object") {
    for (const k of ["col", "con", "scale", "open"]) if (typeof saved[k] === "boolean") E[k] = saved[k];
    if (typeof saved.str === "number" && saved.str >= 0.1 && saved.str <= 1) E.str = saved.str;
    if (saved.iv === "auto" || [...$("eiv").options].some((o) => o.value === String(saved.iv))) E.iv = String(saved.iv);
    if (typeof saved.lo === "number" && typeof saved.hi === "number" && isFinite(saved.lo) && isFinite(saved.hi) &&
        saved.hi > saved.lo) { E.lo = saved.lo; E.hi = saved.hi; }
  }
  $("ecol").checked = E.col; $("econ").checked = E.con; $("escale").checked = E.scale;
  $("es").value = String(E.str); $("eiv").value = E.iv;
  if (!DERIV) { $("econrow").style.display = "none"; $("eiv").style.display = "none"; $("eivl").style.display = "none"; }
  $("elevh").addEventListener("click", () => openElev());
  $("ecol").addEventListener("change", () => { E.col = $("ecol").checked; elevChanged(); });
  $("econ").addEventListener("change", () => { E.con = $("econ").checked; elevChanged(); });
  $("escale").addEventListener("change", () => { E.scale = $("escale").checked; elevChanged(); });
  $("es").addEventListener("input", () => { E.str = clamp(parseFloat($("es").value), 0.1, 1); elevChanged(); });
  $("eiv").addEventListener("change", () => { E.iv = $("eiv").value; elevChanged(); });
  const range = () => {
    const a = parseFloat($("elo").value), b = parseFloat($("ehi").value);
    if (isFinite(a) && isFinite(b) && b > a) { E.lo = a; E.hi = b; }
    elevChanged();                                   // a bad pair: the inputs go back
  };
  $("elo").addEventListener("change", range); $("ehi").addEventListener("change", range);
  $("eauto").addEventListener("click", () => { E.lo = EL.lo; E.hi = EL.hi; elevChanged(); });
  openElev(E.open); elevChanged();
}

// ---- panel ----------------------------------------------------------------------------
function wire(id, out, fmt, set) {
  const el = $(id), o = $(out);
  const f = () => { set(parseFloat(el.value)); o.textContent = fmt(parseFloat(el.value)); req(); };
  el.addEventListener("input", f); f();
}
let normT = 0;
function refreshNormals() {
  gridNormals(tP, tH, TGH, TGW, tOK, S.k, 0, false, tN);
  for (let s = 0; s < skOrig.length; s++) {
    const v = skOrig[s], w = TNV + s;
    tN[3 * w] = tN[3 * v]; tN[3 * w + 1] = tN[3 * v + 1]; tN[3 * w + 2] = tN[3 * v + 2];
  }
  gl.bindBuffer(gl.ARRAY_BUFFER, tile.bN); gl.bufferData(gl.ARRAY_BUFFER, tN, gl.STATIC_DRAW);
  if (globe && !globe.lit) {
    // the rest of the Moon is lit by the real Sun on its TRUE slopes, like the
    // photograph (exaggerated slopes would light peaks far past the terminator)
    gridNormals(gP, gH, GR, GC, null, 1, 0, true, gN);
    gl.bindBuffer(gl.ARRAY_BUFFER, globe.bN); gl.bufferData(gl.ARRAY_BUFFER, gN, gl.STATIC_DRAW);
    globe.lit = true;
  }
  req();
}
function setupPanel() {
  $("k").value = S.k;
  wire("k", "ok", (v) => "×" + v, (v) => {
    S.k = v; clearTimeout(normT); normT = setTimeout(() => { refreshNormals(); keepAbove(); }, 120); });
  wire("b", "ob", (v) => "×" + Math.pow(2, v).toFixed(2), (v) => { S.gain = Math.pow(2, v); });
  wire("g", "og", (v) => v.toFixed(2), (v) => { S.gamma = v; });
  wire("f", "of", (v) => Math.round(v * 250) + "%", (v) => { S.fill = v; });
  if (G) {
    wire("a", "oa", (v) => Math.round(v * 100) + "%", (v) => { S.back = v; });
    $("gl").addEventListener("change", () => { S.globe = $("gl").checked; keepAbove(); req(); });
  } else $("globeRows").style.display = "none";
  document.querySelectorAll("[data-v]").forEach((b) => b.addEventListener("click", () => flyTo(viewPose(b.dataset.v))));
  $("helpb").addEventListener("click", () => $("help").classList.toggle("show"));
  $("help").addEventListener("click", () => $("help").classList.remove("show"));
  $("min").addEventListener("click", () => { $("panel").classList.toggle("min"); $("min").innerHTML = $("panel").classList.contains("min") ? "+" : "&ndash;"; });
  $("shot").addEventListener("click", () => {
    render();
    let out = canvas;
    if (E.scale && elevShown()) {               // the view plus its colour scale
      out = document.createElement("canvas"); out.width = W; out.height = H;
      const x = out.getContext("2d"); x.drawImage(canvas, 0, 0); burnLegend(x, W, H, dpr);
    }
    out.toBlob((b) => { const a = document.createElement("a"); a.href = URL.createObjectURL(b);
      a.download = (META.title || "lunar_relief").replace(/[^\w.-]+/g, "_") + "_3d.png"; a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 4000); }, "image/png");
  });
  $("sub").textContent = META.sub || "";
  $("notes").textContent = (META.notes || []).join("  ");
  setupElev();
  setupAnim();
}
function whenLoaded(img) { return img.complete && img.naturalWidth ? Promise.resolve() : new Promise((ok, bad) => { img.onload = ok; img.onerror = bad; }); }

// ---- animation: camera keyframes -> a numbered image sequence --------------------------
// The camera glides through the keyframes on cubic Hermite curves timed in seconds:
// smooth through every keyframe, still at both ends with "Ease in and out", periodic when
// the last keyframe repeats the first, and still across two identical keyframes (a hold).
// Position travels as a direction from the Moon's centre plus log(height above the
// lowest ground under the keyframes), so a path never cuts a chord through the Moon and
// a dive from orbit slows as it nears the ground, like a fly-to.
const AN = { keys: [], sel: -1, t: 0, playing: false, p0: 0, c0: 0, open: false, busy: false, stop: false,
             fps: 30, size: "1920x1080", fmt: "mp4", ease: true };   // setupAnim falls back to PNG without WebCodecs
const DEF_DUR = 4, TILE = 2048;
const STORE = "saspro.lunarRelief.path." + (META.title || "") + "." + TGH + "x" + TGW;
const baseName = () => String(META.title || "lunar_relief").replace(/\.(fits?|fts|fit\.fz|xisf|tiff?|png|jpe?g)$/i, "")
  .replace(/[^\w.-]+/g, "_").replace(/^[_.]+|[_.]+$/g, "") || "lunar_relief";
const poseNow = () => ({ P: cam.P.slice(), F: cam.F.slice(), U: cam.U.slice(), fov: cam.fov });
const samePose = (a, b) => len(sub(a.P, b.P)) < 1e-6 && len(sub(a.F, b.F)) < 1e-9 && len(sub(a.U, b.U)) < 1e-9 &&
  Math.abs(a.fov - b.fov) < 1e-9;
function keyTimes() { const t = [0]; for (let i = 1; i < AN.keys.length; i++) t.push(t[i - 1] + AN.keys[i].dur); return t; }
function pathLen() { const t = keyTimes(); return t[t.length - 1]; }
function curve() {
  const K = AN.keys, n = K.length;
  if (n < 2) return null;
  const T = keyTimes();
  let Rd = Infinity;
  for (const k of K) { const g = groundR(k.P); Rd = Math.min(Rd, g === null ? R : g, len(sub(k.P, MC)) - 0.05); }
  Rd -= 0.05;
  const V = K.map((k) => { const d = radial(k.P);
    return [d[0], d[1], d[2], Math.log(len(sub(k.P, MC)) - Rd), k.F[0], k.F[1], k.F[2], k.U[0], k.U[1], k.U[2],
            Math.log(Math.tan(k.fov / 2))]; });
  const loop = n > 2 && !AN.ease && samePose(K[0], K[n - 1]);
  const still = (i) => i >= 0 && i < n - 1 && samePose(K[i], K[i + 1]);
  // Catmull-Rom tangents read the chord, which is short of the arc on a curve (4.5% at
  // 30 deg steps, a visible pulse in an orbit): each direction's tangent is scaled by
  // phi / sin(phi), phi the turn between its incoming and outgoing chords
  const arc = (m, a, x, b) => {
    for (const g of [0, 4, 7]) {
      const u = [x[g] - a[g], x[g + 1] - a[g + 1], x[g + 2] - a[g + 2]], w = [b[g] - x[g], b[g + 1] - x[g + 1], b[g + 2] - x[g + 2]];
      const lu = len(u), lw = len(w);
      if (lu < 1e-12 || lw < 1e-12) continue;
      const phi = Math.min(Math.acos(clamp(dot(u, w) / (lu * lw), -1, 1)), 1.75);
      if (phi > 1e-6) { const f = phi / Math.sin(phi); m[g] *= f; m[g + 1] *= f; m[g + 2] *= f; }
    }
    return m;
  };
  const Mt = V.map((_, i) => {                  // tangents, per second
    const m = new Array(11).fill(0);
    if (still(i - 1) || still(i)) return m;
    let a, b, dt;
    if (i > 0 && i < n - 1) { a = V[i - 1]; b = V[i + 1]; dt = T[i + 1] - T[i - 1]; }
    else if (loop) { a = V[n - 2]; b = V[1]; dt = T[1] + T[n - 1] - T[n - 2]; }
    else if (AN.ease) return m;
    else if (i === 0) { a = V[0]; b = V[1]; dt = T[1]; }
    else { a = V[n - 2]; b = V[n - 1]; dt = T[n - 1] - T[n - 2]; }
    for (let c = 0; c < 11; c++) m[c] = (b[c] - a[c]) / dt;
    return (i > 0 && i < n - 1) || loop ? arc(m, a, V[i], b) : m;
  });
  return { T, V, Mt, Rd };
}
function poseAt(t) {
  const C = curve(); if (!C) return null;
  const { T, V, Mt, Rd } = C, n = T.length;
  t = clamp(t, 0, T[n - 1]);
  let i = 0; while (i < n - 2 && t > T[i + 1]) i++;
  const h = T[i + 1] - T[i], s = h > 0 ? (t - T[i]) / h : 0, s2 = s * s, s3 = s2 * s;
  const h00 = 2 * s3 - 3 * s2 + 1, h10 = (s3 - 2 * s2 + s) * h, h01 = 3 * s2 - 2 * s3, h11 = (s3 - s2) * h;
  const v = V[i].map((a, c) => h00 * a + h10 * Mt[i][c] + h01 * V[i + 1][c] + h11 * Mt[i + 1][c]);
  const k = AN.keys[s < 0.5 ? i : i + 1];
  let d = [v[0], v[1], v[2]]; d = len(d) > 1e-9 ? norm(d) : radial(k.P);
  let F = [v[4], v[5], v[6]]; F = len(F) > 1e-9 ? norm(F) : k.F;
  let U = [v[7], v[8], v[9]]; U = sub(U, mul(F, dot(U, F)));
  if (len(U) < 1e-6) U = sub(k.U, mul(F, dot(k.U, F)));
  if (len(U) < 1e-6) U = Math.abs(F[2]) < 0.9 ? [0, 0, 1] : [0, 1, 0];
  U = norm(sub(U, mul(F, dot(U, F))));
  return { P: add(MC, mul(d, Rd + Math.exp(v[3]))), F, U, fov: clamp(2 * Math.atan(Math.exp(v[10])), 0.01, 3) };
}
function applyPose(p) { cam.P = p.P; cam.F = p.F; cam.U = p.U; cam.fov = p.fov; keepAbove(); }

// ---- animation: timeline, list, playback ------------------------------------------------
function showTime() {
  const L = pathLen(), tm = $("tm");
  tm.max = String(Math.max(L, 0.01)); tm.value = String(AN.t);
  $("otm").textContent = AN.t.toFixed(1) + " / " + L.toFixed(1) + " s";
}
function syncFov() { const d = cam.fov * 180 / Math.PI; $("fv").value = String(Math.round(d)); $("ofv").textContent = d.toFixed(0) + "°"; }
function outSize() { const m = /^(\d+)x(\d+)$/.exec(AN.size); return m ? [+m[1], +m[2]] : [1920, 1080]; }
let noteT = 0;
function note(t) { const o = $("oinfo"); o.textContent = t; o.style.color = "#e8c27a"; clearTimeout(noteT); noteT = setTimeout(info, 6000); }
function info() {
  clearTimeout(noteT);
  const o = $("oinfo"), n = AN.keys.length, L = pathLen(), [w, h] = outSize();
  o.style.color = "";
  $("kcount").textContent = n ? "(" + n + ")" : "";
  $("olen").value = n > 1 ? L.toFixed(1) : "";
  $("olen").disabled = $("rend").disabled = $("play").disabled = $("tm").disabled = n < 2;
  const mp4 = AN.fmt === "mp4", rb = $("rend");
  rb.textContent = mp4 ? "Render video…" : "Render frames…";
  rb.title = mp4 ? "Render the path as one MP4 video at the chosen size" : "Render every frame of the path at the chosen size";
  o.textContent = n < 2 ? "Add at least two keyframes to make a path." :
    `${Math.round(L * AN.fps) + 1} frames · ${L.toFixed(1)} s at ${AN.fps} fps · ${w} × ${h}`;
  if (n < 2 || !mp4) return;
  const ok = videoKnown(w, h, AN.fps);            // null until the browser has answered
  if (ok && !ok.length) {
    rb.disabled = true; o.style.color = "#e8c27a";
    o.textContent = `This browser cannot encode a ${w} × ${h} video. Choose a smaller size, or PNG frames.`;
  } else if (ok) o.textContent += ` · ${ok[0].name.replace(/ \w+$/, "")} · about ${fmtBytes(ok[0].cfg.bitrate * L / 8)}`;
  else o.textContent += " · checking the video encoder…";
}
function markSel() { [...$("klist").children].forEach((r, i) => r.classList.toggle("sel", i === AN.sel)); }
function drawList() {
  const L = $("klist"), T = keyTimes();
  L.textContent = "";
  AN.keys.forEach((k, i) => {
    const row = document.createElement("div"), el = (tag, cls, txt) => {
      const e = document.createElement(tag); if (cls) e.className = cls; if (txt) e.textContent = txt; row.appendChild(e); return e; };
    row.className = "krow" + (i === AN.sel ? " sel" : ""); row.title = "Go to keyframe " + (i + 1);
    el("span", "kn", String(i + 1));
    if (i > 0) {
      const inp = el("input"); inp.type = "number"; inp.min = "0.1"; inp.max = "600"; inp.step = "0.5";
      inp.value = String(+k.dur.toFixed(2)); inp.title = "Seconds from keyframe " + i;
      inp.addEventListener("click", (e) => e.stopPropagation());
      inp.addEventListener("change", () => { const v = parseFloat(inp.value); k.dur = isFinite(v) ? clamp(v, 0.1, 600) : DEF_DUR; changed(); });
    }
    el("span", "kt", i ? "s, at " + T[i].toFixed(1) + " s" : "start");
    const set = el("button", "", "Set"); set.title = "Replace keyframe " + (i + 1) + " with the current view";
    set.addEventListener("click", (e) => { e.stopPropagation(); AN.keys[i] = Object.assign(poseNow(), { dur: k.dur }); AN.sel = i; changed(); });
    const del = el("button", "", "×"); del.title = "Delete keyframe " + (i + 1);
    del.addEventListener("click", (e) => { e.stopPropagation(); delKey(i); });
    row.addEventListener("click", () => { AN.sel = i; markSel(); seek(T[i], true); });
    L.appendChild(row);
  });
  const s = L.querySelector(".sel"); if (s) s.scrollIntoView({ block: "nearest" });
}
function saveLocal() { try { localStorage.setItem(STORE, JSON.stringify(pathJson())); } catch (e) { /* storage blocked: the path lives until the page closes */ } }
function changed() { AN.t = clamp(AN.t, 0, pathLen()); drawList(); info(); showTime(); saveLocal(); }
function seek(t, keepSel) {
  stopPlay(); anim = null;
  AN.t = clamp(t, 0, pathLen());
  const p = poseAt(AN.t); if (p) applyPose(p);
  if (!keepSel && AN.keys.length) {
    const T = keyTimes(); let i = 0; while (i < T.length - 1 && T[i + 1] <= AN.t + 1e-9) i++;
    AN.sel = i; markSel();
  }
  showTime(); syncFov(); req();
}
function addKey() {
  if (AN.busy) return;
  stopPlay(); anim = null;
  const K = AN.keys, T = keyTimes(), k = Object.assign(poseNow(), { dur: DEF_DUR });
  const at = AN.sel >= 0 && AN.sel < K.length ? AN.sel + 1 : K.length;
  if (at > 0 && at < K.length) {            // scrubbed inside a segment: split it there
    const dt = AN.t - T[at - 1];
    if (dt > 0.05 && T[at] - AN.t > 0.05) { k.dur = dt; K[at].dur -= dt; }
  }
  K.splice(at, 0, k); AN.sel = at;
  AN.t = keyTimes()[at]; changed();
}
function delKey(i) {
  const K = AN.keys;
  if (i > 0 && i < K.length - 1) K[i + 1].dur += K[i].dur;   // later keyframes keep their times
  K.splice(i, 1);
  AN.sel = Math.min(AN.sel, K.length - 1);
  changed();
}
function orbitHere() {
  if (AN.busy) return;
  stopPlay(); anim = null;
  let pt, axis;
  if (len(sub(cam.P, MC)) > 2.2 * R) { pt = MC; axis = norm(fromBody([0, 0, 1])); }   // far out: turn the Moon
  else {
    const q = pick(canvas.clientWidth / 2, canvas.clientHeight / 2) || sphereHit(cam.P, cam.F, R);
    if (!q) { note("Point the middle of the view at the ground first."); return; }
    pt = q; axis = radial(q);
  }
  if (AN.keys.length && !confirm("Replace the " + AN.keys.length + " keyframes with an orbit?")) return;
  const n = 12, per = 2, p0 = poseNow(), K = [];
  for (let i = 0; i < n; i++) {
    const a = -2 * Math.PI * i / n;
    K.push({ P: add(pt, rot(sub(p0.P, pt), axis, a)), F: norm(rot(p0.F, axis, a)), U: norm(rot(p0.U, axis, a)),
             fov: p0.fov, dur: i ? per : 0 });
  }
  K.push(Object.assign({}, K[0], { dur: per }));             // back to the start: a closed loop
  AN.keys = K; AN.sel = 0; AN.t = 0; changed(); seek(0);
  note("A " + n * per + " s orbit. Untick Ease in and out for a seamless loop; change Length to slow it down.");
}
function playLabel() { $("play").innerHTML = AN.playing ? "&#10074;&#10074; Pause" : "&#9654; Play"; }
function stopPlay() { if (AN.playing) { AN.playing = false; playLabel(); } }
function togglePlay() {
  if (AN.busy) return;
  if (AN.playing) { stopPlay(); return; }
  if (AN.keys.length < 2) { openAnim(true); note("Add at least two keyframes to play a path."); return; }
  if (AN.t >= pathLen() - 1e-6) AN.t = 0;
  anim = null; AN.playing = true; AN.p0 = AN.t; AN.c0 = performance.now(); playLabel(); req();
}
function playStep(now) {
  const L = pathLen();
  AN.t = clamp(AN.p0 + (now - AN.c0) / 1000, 0, L);
  if (AN.t >= L) stopPlay();
  const p = poseAt(AN.t); if (p) applyPose(p);
  showTime(); syncFov();
}

// ---- animation: the frame guide (what the rendered pictures contain) --------------------
function guideRect() {
  const cw = canvas.clientWidth || 1, ch = canvas.clientHeight || 1, [w, h] = outSize(), a = w / h;
  let gw = ch * a, gh = ch;
  if (gw > cw) { gw = cw; gh = cw / a; }
  return { x: (cw - gw) / 2, y: (ch - gh) / 2, w: gw, h: gh, k: gh / ch };   // k: its share of the view's height
}
let guideSig = "";
function placeGuide() {
  const g = $("guide");
  if (!AN.open) { if (guideSig) { g.style.display = "none"; guideSig = ""; } return; }
  const r = guideRect(), sig = [r.x, r.y, r.w, r.h].map((v) => v.toFixed(1)).join(",") + AN.size;
  if (sig === guideSig) return;
  guideSig = sig;
  Object.assign(g.style, { display: "block", left: r.x + "px", top: r.y + "px", width: r.w + "px", height: r.h + "px" });
  const [w, h] = outSize(); $("gtx").textContent = w + " × " + h;
}
function openAnim(on) {
  AN.open = on === undefined ? !AN.open : !!on;
  $("anim").classList.toggle("open", AN.open);
  $("animarr").textContent = AN.open ? "hide" : "show";
  try { localStorage.setItem(STORE + ".open", AN.open ? "1" : "0"); } catch (e) { /* storage blocked */ }
  guideSig = "x"; placeGuide(); req();
}

// ---- animation: offscreen rendering in tiles -------------------------------------------
// Each tile is its own slice of the frustum, so any size renders with bounded memory and
// the tiles meet without seams; 4x multisampling where WebGL 2 has it.
let OUT = null;
function freeOut() {
  if (!OUT) return;
  for (const f of [OUT.fbo, OUT.rfbo]) if (f) gl.deleteFramebuffer(f);
  for (const b of [OUT.c, OUT.d, OUT.rc]) if (b) gl.deleteRenderbuffer(b);
  if (OUT.tex) gl.deleteTexture(OUT.tex);
  OUT = null;
}
function tileSize() {
  const vp = gl.getParameter(gl.MAX_VIEWPORT_DIMS);
  return Math.min(TILE, gl.getParameter(gl.MAX_RENDERBUFFER_SIZE), gl.getParameter(gl.MAX_TEXTURE_SIZE), vp[0], vp[1]);
}
function outTarget(n) {
  if (OUT && OUT.n === n) return OUT;
  freeOut();
  const depth = GL2 ? gl.DEPTH_COMPONENT24 : gl.DEPTH_COMPONENT16;
  const ok = () => gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE;
  const rb = (fmt, ms) => {
    const b = gl.createRenderbuffer(); gl.bindRenderbuffer(gl.RENDERBUFFER, b);
    if (ms > 1) gl.renderbufferStorageMultisample(gl.RENDERBUFFER, ms, fmt, n, n);
    else gl.renderbufferStorage(gl.RENDERBUFFER, fmt, n, n);
    return b;
  };
  const ms = GL2 ? Math.min(4, gl.getParameter(gl.MAX_SAMPLES) || 0) : 0;
  if (ms > 1) {                                // multisampled, resolved by a blit
    const o = OUT = { n, ms, fbo: gl.createFramebuffer(), rfbo: gl.createFramebuffer() };
    gl.bindFramebuffer(gl.FRAMEBUFFER, o.fbo);
    o.c = rb(gl.RGBA8, ms); gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.RENDERBUFFER, o.c);
    o.d = rb(depth, ms); gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, o.d);
    let good = ok();
    gl.bindFramebuffer(gl.FRAMEBUFFER, o.rfbo);
    o.rc = rb(gl.RGBA8, 0); gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.RENDERBUFFER, o.rc);
    good = good && ok();
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    if (good) return o;
    freeOut();
  }
  const o = OUT = { n, ms: 0, fbo: gl.createFramebuffer() };
  gl.bindFramebuffer(gl.FRAMEBUFFER, o.fbo);
  o.tex = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, o.tex);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, n, n, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, o.tex, 0);
  o.d = rb(depth, 0); gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, o.d);
  const good = ok();
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  if (!good) { freeOut(); throw new Error("the graphics card could not make a " + n + " px drawing surface"); }
  return o;
}
// lw: output px per CSS px of the frame guide (contour lines look as they do on screen)
function drawOut(w, h, tanV, dst, lw) {         // dst: Uint8Array w*h*4, top row first
  const n = tileSize(), o = outTarget(n), vp = gl.getParameter(gl.MAX_VIEWPORT_DIMS);
  const tmp = w > n || h > n ? (o.tmp || (o.tmp = new Uint8Array(n * n * 4))) : null;
  // a frame within the largest viewport draws every tile with the whole frame's
  // projection, shifted by whole pixels: bit-identical to one big render.  Larger
  // frames give each tile its own slice of the frustum (equal to rounding).
  const whole = w <= vp[0] && h <= vp[1];
  const full = whole ? frameMats({ aspect: w / h, tan: tanV, win: [-1, 1, -1, 1] }) : null;
  gl.enable(gl.DEPTH_TEST); gl.clearColor(0, 0, 0, 1);
  for (let y0 = 0; y0 < h; y0 += n) for (let x0 = 0; x0 < w; x0 += n) {
    const tw = Math.min(n, w - x0), th = Math.min(n, h - y0);
    const mats = full || frameMats({ aspect: w / h, tan: tanV,
                                     win: [2 * x0 / w - 1, 2 * (x0 + tw) / w - 1, 2 * y0 / h - 1, 2 * (y0 + th) / h - 1] });
    gl.bindFramebuffer(gl.FRAMEBUFFER, o.fbo);
    if (full) gl.viewport(-x0, -y0, w, h); else gl.viewport(0, 0, tw, th);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    shade(mats, lw);
    if (o.rfbo) {
      gl.bindFramebuffer(gl.READ_FRAMEBUFFER, o.fbo); gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, o.rfbo);
      gl.blitFramebuffer(0, 0, tw, th, 0, 0, tw, th, gl.COLOR_BUFFER_BIT, gl.NEAREST);
      gl.bindFramebuffer(gl.FRAMEBUFFER, o.rfbo);
    }
    if (!tmp) { gl.readPixels(0, 0, tw, th, gl.RGBA, gl.UNSIGNED_BYTE, dst); continue; }
    const v = tmp.subarray(0, tw * th * 4);
    gl.readPixels(0, 0, tw, th, gl.RGBA, gl.UNSIGNED_BYTE, v);
    for (let r = 0; r < th; r++) dst.set(v.subarray(r * tw * 4, (r + 1) * tw * 4), ((y0 + r) * w + x0) * 4);
  }
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  if (gl.isContextLost() || gl.getError() === gl.OUT_OF_MEMORY)
    throw new Error("the graphics card ran out of memory; try a smaller size");
}

// ---- animation: where the frames go ------------------------------------------------------
function download(blob, name) {
  const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = name;
  document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 300000);
}
const CRC = (() => { const t = new Uint32Array(256);
  for (let n = 0; n < 256; n++) { let c = n; for (let k = 0; k < 8; k++) c = c & 1 ? 0xEDB88320 ^ (c >>> 1) : c >>> 1; t[n] = c >>> 0; }
  return t; })();
function crc32(u8) { let c = 0xFFFFFFFF; for (let i = 0; i < u8.length; i++) c = CRC[(c ^ u8[i]) & 255] ^ (c >>> 8); return (c ^ 0xFFFFFFFF) >>> 0; }
function zipSink(base) {                        // stored (not deflated) ZIPs of up to 1 GB each
  const LIMIT = 1 << 30, now = new Date();
  const dt = (now.getHours() << 11) | (now.getMinutes() << 5) | (now.getSeconds() >> 1);
  const dd = ((now.getFullYear() - 1980) << 9) | ((now.getMonth() + 1) << 5) | now.getDate();
  let parts = [], cdir = [], off = 0, first = null, lastN = null, nzip = 0;
  const flush = () => {
    if (!parts.length) return;
    let cd = 0; for (const c of cdir) cd += c.length;
    const e = new DataView(new ArrayBuffer(22));
    e.setUint32(0, 0x06054b50, true); e.setUint16(8, cdir.length, true); e.setUint16(10, cdir.length, true);
    e.setUint32(12, cd, true); e.setUint32(16, off, true);
    download(new Blob([...parts, ...cdir, e.buffer], { type: "application/zip" }), `${base}_frames_${first}-${lastN}.zip`);
    nzip++; parts = []; cdir = []; off = 0; first = null;
  };
  return {
    where: "ZIP downloads",
    async write(name, blob) {
      const data = new Uint8Array(await blob.arrayBuffer()), crc = crc32(data), nm = new TextEncoder().encode(name);
      if (parts.length && (off + 30 + nm.length + data.length > LIMIT || cdir.length >= 65000)) flush();
      const lh = new DataView(new ArrayBuffer(30));
      lh.setUint32(0, 0x04034b50, true); lh.setUint16(4, 20, true); lh.setUint16(10, dt, true); lh.setUint16(12, dd, true);
      lh.setUint32(14, crc, true); lh.setUint32(18, data.length, true); lh.setUint32(22, data.length, true);
      lh.setUint16(26, nm.length, true);
      const ch = new Uint8Array(46 + nm.length), cv = new DataView(ch.buffer);
      cv.setUint32(0, 0x02014b50, true); cv.setUint16(4, 20, true); cv.setUint16(6, 20, true);
      cv.setUint16(12, dt, true); cv.setUint16(14, dd, true); cv.setUint32(16, crc, true);
      cv.setUint32(20, data.length, true); cv.setUint32(24, data.length, true); cv.setUint16(28, nm.length, true);
      cv.setUint32(42, off, true); ch.set(nm, 46);
      parts.push(lh.buffer, nm, blob); cdir.push(ch);
      off += 30 + nm.length + data.length;
      const num = (/_(\d+)\.\w+$/.exec(name) || [0, "x"])[1];
      if (first === null) first = num;
      lastN = num;
    },
    async close() { flush(); return nzip; },
  };
}
async function openSink(base) {                 // must be the click's first await (folder access needs the click)
  if (typeof window.showDirectoryPicker === "function") {
    const dir = await window.showDirectoryPicker({ id: "lunar-relief-frames", mode: "readwrite" });
    return {
      where: "the folder “" + dir.name + "”",
      async write(name, blob) {
        const fh = await dir.getFileHandle(name, { create: true }), ws = await fh.createWritable();
        try { await ws.write(blob); await ws.close(); } catch (e) { try { await ws.abort(); } catch (e2) { /* already closed */ } throw e; }
      },
      async close() { return 0; },
    };
  }
  if (!confirm("This browser cannot save into a folder, so the frames will download as ZIP files of up to 1 GB " +
               "each (it may ask you to allow several downloads).\n\nChrome and Edge save the frames straight " +
               "into a folder you pick.\n\nContinue?")) return null;
  return zipSink(base);
}

// ---- animation: rendering ------------------------------------------------------------------
const fmtDur = (s) => { s = Math.max(0, Math.round(s)); const m = Math.floor(s / 60);
  return m ? `${m} min ${String(s % 60).padStart(2, "0")} s` : `${s} s`; };
function showBox(title, text, frac, running) {
  $("rtitle").textContent = title; $("rtext").textContent = text;
  $("rbar").style.display = running ? "block" : "none";
  $("rbar").firstElementChild.style.width = (100 * frac).toFixed(1) + "%";
  const st = $("rstop"); st.textContent = running ? "Cancel" : "Close"; st.disabled = false;
  $("rcmd").style.display = "none"; $("rcopy").style.visibility = "hidden"; $("rcopy").textContent = "Copy command";
  $("rbox").classList.add("show");
}
function encode(cv, type) {
  return new Promise((ok, bad) => cv.toBlob((b) => (b ? ok(b) : bad(new Error("the browser could not encode the picture"))), type, 0.95));
}
async function renderFrames() {
  if (AN.busy || AN.keys.length < 2) return;
  if (AN.fmt === "mp4") return renderVideo();
  stopPlay(); anim = null;
  const [w, h] = outSize(), base = baseName(), png = AN.fmt === "png", fps = AN.fps;
  const ext = png ? "png" : "jpg", type = png ? "image/png" : "image/jpeg";
  let sink;
  try { sink = await openSink(base); } catch (err) {
    if (!err || err.name !== "AbortError") note("Could not open the folder: " + (err && err.message || err));
    return;
  }
  if (!sink) return;
  const L = pathLen(), N = Math.round(L * fps) + 1, gr = guideRect(), k = gr.k, t0 = performance.now();
  const lw = h / gr.h, ls = legendScale(w, h);
  AN.busy = true; AN.stop = false;
  showBox("Rendering " + N + " frames", "Starting…", 0, true);
  let done = 0, err = null, chain = Promise.resolve();
  const lag = [];
  try {
    const cv = document.createElement("canvas"); cv.width = w; cv.height = h;
    const ctx = cv.getContext("2d"), img = ctx.createImageData(w, h), px8 = new Uint8Array(img.data.buffer);
    for (let f = 0; f < N && !AN.stop; f++) {
      AN.t = N > 1 ? L * f / (N - 1) : 0;
      applyPose(poseAt(AN.t));
      drawOut(w, h, Math.tan(cam.fov / 2) * k, px8, lw);
      ctx.putImageData(img, 0, 0);
      burnLegend(ctx, w, h, ls);
      const name = `${base}_${String(f).padStart(5, "0")}.${ext}`, enc = encode(cv, type);   // toBlob copies the canvas now
      chain = chain.then(() => enc).then((b) => sink.write(name, b)).then(() => { done++; });
      lag.push(chain);
      if (lag.length > 2) await lag.shift();
      render(); showTime(); syncFov();
      const per = (performance.now() - t0) / 1000 / (f + 1);
      $("rtext").textContent = `Frame ${f + 1} of ${N} · ${w} × ${h} · about ${fmtDur(per * (N - f - 1))} left`;
      $("rbar").firstElementChild.style.width = (100 * (f + 1) / N).toFixed(1) + "%";
      await new Promise((r) => setTimeout(r, 0));
    }
    await chain;
  } catch (e) { err = e; lag.concat([chain]).forEach((p) => p.catch(() => {})); }
  try { await sink.close(); } catch (e) { err = err || e; }
  AN.busy = false;
  render();
  const took = fmtDur((performance.now() - t0) / 1000);
  if (err) {
    showBox("Rendering stopped", `${err.message || err}. ${done} of ${N} frames were saved to ${sink.where}.`, 0, false);
  } else if (AN.stop) {
    showBox("Cancelled", `${done} of ${N} frames were saved to ${sink.where}.`, 0, false);
  } else {
    showBox("Done", `${N} frames (${w} × ${h}, ${L.toFixed(1)} s at ${fps} fps) saved to ${sink.where} in ${took}. ` +
      (sink.where === "ZIP downloads" ? "Unzip them all into one folder, then import " : "Import ") +
      "them as an image sequence in DaVinci Resolve, Premiere or Blender, or make an MP4 with ffmpeg:", 1, false);
    $("rcmd").textContent = `ffmpeg -framerate ${fps} -i ${base}_%05d.${ext} -c:v libx264 -crf 16 -pix_fmt yuv420p ${base}.mp4`;
    $("rcmd").style.display = "block"; $("rcopy").style.visibility = "visible";
  }
}
async function saveStill() {
  if (AN.busy) return;
  stopPlay(); anim = null;
  const [w, h] = outSize(), png = AN.fmt !== "jpeg";   // with MP4 chosen a still is a PNG
  try {
    const cv = document.createElement("canvas"); cv.width = w; cv.height = h;
    const ctx = cv.getContext("2d"), img = ctx.createImageData(w, h), gr = guideRect();
    drawOut(w, h, Math.tan(cam.fov / 2) * gr.k, new Uint8Array(img.data.buffer), h / gr.h);
    ctx.putImageData(img, 0, 0);
    burnLegend(ctx, w, h, legendScale(w, h));
    download(await encode(cv, png ? "image/png" : "image/jpeg"), `${baseName()}_${w}x${h}.${png ? "png" : "jpg"}`);
  } catch (err) { note("Could not save the picture: " + (err.message || err)); }
  render();
}

// ---- animation: one MP4 video, encoded by the browser (WebCodecs) --------------------------
// H.264 where the browser can encode it at the chosen size (High, then Main, then Baseline),
// else VP9 (8K, where H.264 encoders stop). The MP4 container is written here, so nothing
// outside the page is needed. With a file picker (Chrome, Edge) the video streams to disk:
// the samples first, the index after them, then the sample box's size is patched in.
// Other browsers build it in memory and download it.
// Safari 27.0 (macOS 27) takes about 7 frames into its H.264 High or Main encoder, then
// the encoder stops answering: no output, the queue never drains, flush never returns
// (fixed upstream in WebKit PR 74602, not yet shipped; Baseline and VP9 are fine). A queue that stops moving counts as a
// stall: the video starts again with the next plan that isn't High or Main, and plans
// that stalled are skipped for the rest of the page's life.
const VBPP = { avc: 0.2, vp9: 0.14 };           // bits per pixel per frame: about 12 Mbit/s at 1080p30
const canVideo = () => typeof window.VideoEncoder === "function" && typeof window.VideoFrame === "function";
const fmtBytes = (b) => (b >= 1e9 ? (b / 1e9).toFixed(1) + " GB" : Math.max(0.1, b / 1e6).toFixed(b >= 1e8 ? 0 : 1) + " MB");
const hex2 = (n) => n.toString(16).toUpperCase().padStart(2, "0");
function avcLevel(w, h, fps) {                   // the smallest H.264 level for this frame size and rate
  const mw = Math.ceil(w / 16), mh = Math.ceil(h / 16), fs = mw * mh, side = Math.max(mw, mh);
  for (const [lv, maxFs, maxRate] of [[30, 1620, 40500], [31, 3600, 108000], [32, 5120, 216000], [40, 8192, 245760],
       [42, 8704, 522240], [50, 22080, 589824], [51, 36864, 983040], [52, 36864, 2073600], [60, 139264, 4177920],
       [61, 139264, 8355840], [62, 139264, 16711680]])
    if (fs <= maxFs && fs * fps <= maxRate && side * side <= 8 * maxFs) return lv;
  return 0;
}
function vp9Level(w, h, fps) {
  const s = w * h, r = s * fps;
  for (const [lv, maxS, maxR] of [[10, 36864, 829440], [11, 73728, 2764800], [20, 122880, 4608000], [21, 245760, 9216000],
       [30, 552960, 20736000], [31, 983040, 36864000], [40, 2228224, 83558400], [41, 2228224, 160432128],
       [50, 8912896, 311951360], [51, 8912896, 588251136], [52, 8912896, 1176502272], [60, 35651584, 1176502272],
       [61, 35651584, 2353004544]])
    if (s <= maxS && r <= maxR) return lv;
  return 62;
}
function codecPlans(w, h, fps) {                 // in order of preference
  const px = w * h * fps, out = [], lv = avcLevel(w, h, fps), vl = vp9Level(w, h, fps);
  if (lv) for (const [p, c, name] of [[0x64, 0x00, "H.264 High"], [0x4D, 0x40, "H.264 Main"], [0x42, 0xE0, "H.264 Baseline"]])
    out.push({ kind: "avc", name, reorder: p !== 0x42,   // High and Main may reorder frames; Baseline never does
               cfg: { codec: "avc1." + hex2(p) + hex2(c) + hex2(lv), avc: { format: "avc" }, bitrate: Math.round(px * VBPP.avc) } });
  out.push({ kind: "vp9", name: "VP9", level: vl, cfg: { codec: "vp09.00." + String(vl).padStart(2, "0") + ".08",
                                                         bitrate: Math.round(px * VBPP.vp9) } });
  for (const o of out) Object.assign(o.cfg, { width: w, height: h, framerate: fps, bitrateMode: "variable", latencyMode: "quality" });
  return out;
}
const vAsk = new Map(), vKnown = new Map(), vStalled = new Set();
const unstalled = (plans) => plans.filter((p) => !vStalled.has(p.name));   // by name: the level changes with the size
function videoSupport(w, h, fps) {               // the plans this browser says it can encode (cached)
  const key = w + "x" + h + "@" + fps;
  if (!vAsk.has(key)) vAsk.set(key, (async () => {
    const plans = canVideo() ? codecPlans(w, h, fps) : [];
    const yes = await Promise.all(plans.map((p) => {   // all at once: one answer can take seconds
      try { return VideoEncoder.isConfigSupported(p.cfg).then((r) => !!(r && r.supported), () => false); } catch (e) { return false; }
    }));
    const ok = plans.filter((_, i) => yes[i]);
    vKnown.set(key, ok);
    return ok;
  })());
  return vAsk.get(key).then(unstalled);
}
function videoKnown(w, h, fps) {                 // for the info line: null until the browser has answered
  const key = w + "x" + h + "@" + fps;
  if (vKnown.has(key)) return unstalled(vKnown.get(key));
  videoSupport(w, h, fps).then(() => { if (AN.fmt === "mp4") info(); });
  return null;
}
async function startEncoder(plans, vf, onErr) {  // the first plan whose encoder really takes the first frame
  let why = null;
  for (const plan of plans) {
    const got = [];
    let fail = null, live = false, to = (ch, md) => got.push([ch, md]);
    const enc = new VideoEncoder({ output: (ch, md) => to(ch, md),
                                   error: (e) => { if (live) onErr(e); else fail = fail || e; } });
    try { enc.configure(plan.cfg); enc.encode(vf, { keyFrame: true }); await enc.flush(); } catch (e) { fail = fail || e; }
    if (!fail && got.length) {
      live = true;
      return { enc, plan, feed(fn) { to = fn; for (const [ch, md] of got) fn(ch, md); } };
    }
    why = fail;
    try { if (enc.state !== "closed") enc.close(); } catch (e) { /* already closed */ }
  }
  throw new Error("the browser's video encoder failed" + (why ? " (" + (why.message || why) + ")" : ""));
}

// MP4 boxes (ISO/IEC 14496-12): big-endian, each a 32-bit size and a four-letter type
const ascii = (s) => new TextEncoder().encode(s);
const u16 = (n) => [n >>> 8 & 255, n & 255];
const u32 = (n) => [n >>> 24 & 255, n >>> 16 & 255, n >>> 8 & 255, n & 255];
const u64 = (n) => u32(Math.floor(n / 4294967296)).concat(u32(n % 4294967296));
function box(type, ...parts) {
  const us = parts.map((p) => (p instanceof Uint8Array ? p : typeof p === "string" ? ascii(p) : new Uint8Array(p)));
  let n = 8; for (const u of us) n += u.length;
  const out = new Uint8Array(n);
  out.set(u32(n), 0); out.set(ascii(type), 4);
  let o = 8; for (const u of us) { out.set(u, o); o += u.length; }
  return out;
}
const fullBox = (type, ver, flags, ...parts) => box(type, [ver, flags >>> 16 & 255, flags >>> 8 & 255, flags & 255], ...parts);
function table(n, bytes, put) {                  // an entry count, then n entries
  const u = new Uint8Array(4 + n * bytes), v = new DataView(u.buffer);
  v.setUint32(0, n);
  for (let i = 0; i < n; i++) put(v, 4 + i * bytes, i);
  return u;
}
const CSV = { primaries: { bt709: 1, bt470bg: 5, smpte170m: 6, bt2020: 9, smpte432: 12 },
              transfer: { bt709: 1, smpte170m: 6, linear: 8, "iec61966-2-1": 13, pq: 16, hlg: 18 },
              matrix: { rgb: 0, bt709: 1, bt470bg: 5, smpte170m: 6, "bt2020-ncl": 9 } };
const csCode = (cs, k) => { const v = cs && CSV[k][cs[k]]; return v === undefined ? 2 : v; };   // 2 = unspecified
const u8of = (d) => (d instanceof ArrayBuffer ? new Uint8Array(d) : new Uint8Array(d.buffer, d.byteOffset, d.byteLength));
function mp4Moov(m) {                            // m: w, h, fps, kind, cfg (avcC / vpcC box), colr, sizes, offs, keys
  const N = m.sizes.length, TS = 90000, d = TS / m.fps, ms = Math.round(N * 1000 / m.fps);
  const t = Math.floor(Date.now() / 1000) + 2082844800;   // seconds since 1904
  const M = [0x10000, 0, 0, 0, 0x10000, 0, 0, 0, 0x40000000].flatMap(u32);
  const big = N > 0 && m.offs[N - 1] + m.sizes[N - 1] > 0xFFFFFFFF;
  const entry = box(m.kind === "avc" ? "avc1" : "vp09", new Uint8Array(6), u16(1), new Uint8Array(16), u16(m.w), u16(m.h),
                    u32(0x00480000), u32(0x00480000), u32(0), u16(1), new Uint8Array(32), u16(0x18), u16(0xFFFF),
                    m.cfg, ...(m.colr ? [m.colr] : []), box("pasp", u32(1), u32(1)));
  const stbl = box("stbl",
    fullBox("stsd", 0, 0, u32(1), entry),
    fullBox("stts", 0, 0, u32(1), u32(N), u32(d)),
    fullBox("stss", 0, 0, table(m.keys.length, 4, (v, o, i) => v.setUint32(o, m.keys[i]))),
    fullBox("stsc", 0, 0, u32(1), u32(1), u32(1), u32(1)),
    fullBox("stsz", 0, 0, u32(0), table(N, 4, (v, o, i) => v.setUint32(o, m.sizes[i]))),
    big ? fullBox("co64", 0, 0, table(N, 8, (v, o, i) => { v.setUint32(o, Math.floor(m.offs[i] / 4294967296)); v.setUint32(o + 4, m.offs[i] % 4294967296); }))
        : fullBox("stco", 0, 0, table(N, 4, (v, o, i) => v.setUint32(o, m.offs[i]))));
  const minf = box("minf", fullBox("vmhd", 0, 1, new Uint8Array(8)),
                   box("dinf", fullBox("dref", 0, 0, u32(1), fullBox("url ", 0, 1))), stbl);
  const mdia = box("mdia", fullBox("mdhd", 0, 0, u32(t), u32(t), u32(TS), u32(N * d), u16(0x55C4), u16(0)),   // 'und'
                   fullBox("hdlr", 0, 0, u32(0), "vide", new Uint8Array(12), "VideoHandler", [0]), minf);
  const tkhd = fullBox("tkhd", 0, 3, u32(t), u32(t), u32(1), u32(0), u32(ms), new Uint8Array(8), u16(0), u16(0), u16(0), u16(0),
                       M, u32(m.w * 65536), u32(m.h * 65536));
  const mvhd = fullBox("mvhd", 0, 0, u32(t), u32(t), u32(1000), u32(ms), u32(0x10000), u16(0x100), new Uint8Array(10), M,
                       new Uint8Array(24), u32(2));
  return box("moov", mvhd, box("trak", tkhd, mdia));
}
const mdatHead = (size) => new Uint8Array([0, 0, 0, 1, ...ascii("mdat"), ...u64(size)]);   // 64-bit size: no 4 GB limit
function mp4File(sink, w, h, fps, plan) {
  const sizes = [], offs = [], keys = [];
  let pos = 0, pend = 0, q = Promise.resolve(), err = null, mdat0 = 0, cfg = null, colr = null, lastTs = -Infinity;
  const put = (u8) => {
    const n = u8.length; pos += n; pend += n;
    q = q.then(() => (err ? null : sink.write(u8))).then(() => { pend -= n; }, (e) => { err = err || e; pend -= n; });
  };
  put(box("ftyp", "isom", u32(0x200), "isom", "iso2", ...(plan.kind === "avc" ? ["avc1"] : []), "mp41"));
  mdat0 = pos; put(mdatHead(16));
  return {
    get count() { return sizes.length; },
    get bytes() { return pos; },
    add(chunk, md) {
      if (err) return;
      const dc = md && md.decoderConfig;
      if (dc && !cfg) {
        colr = dc.colorSpace && dc.colorSpace.matrix ? box("colr", "nclx", u16(csCode(dc.colorSpace, "primaries")),
                 u16(csCode(dc.colorSpace, "transfer")), u16(csCode(dc.colorSpace, "matrix")), [dc.colorSpace.fullRange ? 0x80 : 0]) : null;
        if (plan.kind === "avc") {
          if (!dc.description) { err = new Error("the browser's H.264 encoder sent no stream header"); return; }
          cfg = box("avcC", u8of(dc.description));
        } else {
          const cs = dc.colorSpace;
          cfg = fullBox("vpcC", 1, 0, [0, plan.level, (8 << 4) | (1 << 1) | (cs && cs.fullRange ? 1 : 0),
                                       csCode(cs, "primaries"), csCode(cs, "transfer"), csCode(cs, "matrix")], u16(0));
        }
      }
      if (!cfg) { err = new Error("the video encoder sent no stream header"); return; }
      if (!(chunk.timestamp > lastTs)) {
        err = Object.assign(new Error("the video encoder sent frames out of order"), { reordered: true }); return; }
      lastTs = chunk.timestamp;
      const u8 = new Uint8Array(chunk.byteLength); chunk.copyTo(u8);
      if (chunk.type === "key") keys.push(sizes.length + 1);
      offs.push(pos); sizes.push(u8.length); put(u8);
    },
    async drain(limit) { while (pend > limit && !err) await q; if (err) throw err; },
    async finish() {
      if (err) throw err;
      const end = pos;
      put(mp4Moov({ w, h, fps, kind: plan.kind, cfg, colr, sizes, offs, keys }));
      q = q.then(() => (err ? null : sink.patch(mdat0, mdatHead(end - mdat0)))).catch((e) => { err = err || e; });
      await q;
      if (err) throw err;
      await sink.close();
    },
    async abort() { try { await q; } catch (e) { /* ignored */ } try { await sink.abort(); } catch (e) { /* ignored */ } },
    async reset() { await q; await sink.reset(); },   // empty the file for a fresh start (q never rejects)
  };
}
async function openVideoSink(name, est) {        // must be the click's first await (saving needs the click)
  if (typeof window.showSaveFilePicker === "function") {
    const fh = await window.showSaveFilePicker({ id: "lunar-relief-video", suggestedName: name,
                                                 types: [{ description: "MP4 video", accept: { "video/mp4": [".mp4"] } }] });
    const ws = await fh.createWritable();
    return { where: "“" + fh.name + "”", write: (u8) => ws.write(u8),
             patch: (at, u8) => ws.write({ type: "write", position: at, data: u8 }),
             reset: () => ws.truncate(0),        // also moves the write position back to 0
             close: () => ws.close(), abort: () => ws.abort() };
  }
  if (est > 1.5e9 && !confirm(`This browser keeps the video in memory until it is finished (about ${fmtBytes(est)}), then ` +
                              "downloads it. Chrome and Edge write it straight to a file.\n\nContinue?")) return null;
  const parts = [];
  return { where: "your downloads as “" + name + "”", write: async (u8) => { parts.push(u8); },
           patch: async (at, u8) => {
             let o = 0;
             for (let i = 0; i < parts.length; o += parts[i].length, i++) if (o === at && parts[i].length === u8.length) { parts[i] = u8; return; }
             throw new Error("could not finish the file");
           },
           reset: async () => { parts.length = 0; },
           close: async () => download(new Blob(parts, { type: "video/mp4" }), name), abort: async () => { parts.length = 0; } };
}
// polls done() while the encoder keeps moving; false if neither its queue nor its output
// changed for stallMs (time while the page is hidden or the computer sleeps doesn't count)
async function encoderWait(enc, outs, stallMs, done) {
  let sig = enc.encodeQueueSize + "/" + outs(), since = performance.now(), last = since;
  while (!done()) {
    await new Promise((r) => setTimeout(r, 2));
    const now = performance.now(), s = enc.encodeQueueSize + "/" + outs();
    if (s !== sig || document.hidden || now - last > 1000) { sig = s; since = now; }
    else if (now - since > stallMs) return false;
    last = now;
  }
  return true;
}
async function renderVideo() {
  if (AN.busy || AN.keys.length < 2) return;
  stopPlay(); anim = null;
  const [w, h] = outSize(), fps = AN.fps, L = pathLen(), N = Math.round(L * fps) + 1, name = baseName() + ".mp4";
  if (!canVideo()) { showBox("No video in this browser", "This browser cannot encode video. Open the page in Chrome or Edge, or render PNG frames.", 0, false); return; }
  const known = videoKnown(w, h, fps), est = known && known.length ? known[0].cfg.bitrate * L / 8 : 0;
  let sink;
  try { sink = await openVideoSink(name, est); } catch (err) {
    if (!err || err.name !== "AbortError") note("Could not save the video: " + (err && err.message || err));
    return;
  }
  if (!sink) return;
  const gr = guideRect(), k = gr.k, lw = h / gr.h, ls = legendScale(w, h), gop = fps;   // a keyframe every second
  AN.busy = true; AN.stop = false;
  showBox("Rendering a " + L.toFixed(1) + " s video", "Starting…", 0, true);
  let enc = null, plan = null, mux = null, err = null, encErr = null, outs = 0, stallMs = 5000, swap = "", t0 = performance.now();
  const tAll = t0;                              // t0 restarts with the video; the time taken does not
  const shut = () => { try { if (enc && enc.state !== "closed") enc.close(); } catch (e) { /* already closed */ } enc = null; };
  const flushed = async () => {                  // false if the encoder stops answering
    let fin = false, fe = null;
    enc.flush().then(() => { fin = true; }, (e) => { fe = e; fin = true; });
    if (!(await encoderWait(enc, () => outs, stallMs, () => fin || !!encErr))) return false;
    if (fe) throw fe;
    return true;
  };
  try {
    let plans = await videoSupport(w, h, fps);
    if (!plans.length) throw new Error(`this browser cannot encode a ${w} × ${h} video; choose a smaller size, or PNG frames`);
    const cv = document.createElement("canvas"); cv.width = w; cv.height = h;
    const ctx = cv.getContext("2d"), img = ctx.createImageData(w, h), px8 = new Uint8Array(img.data.buffer);
    for (;;) {                                   // runs again only if H.264 High or Main fails as in Safari 27
      let why = "";
      t0 = performance.now();
      try {
        for (let f = 0; f < N && !AN.stop; f++) {
          AN.t = N > 1 ? L * f / (N - 1) : 0;
          applyPose(poseAt(AN.t));
          drawOut(w, h, Math.tan(cam.fov / 2) * k, px8, lw);
          ctx.putImageData(img, 0, 0);
          burnLegend(ctx, w, h, ls);
          const vf = new VideoFrame(cv, { timestamp: Math.round(f * 1e6 / fps), duration: Math.round(1e6 / fps) });
          try {
            if (!enc) {
              const ts = performance.now(), s = await startEncoder(plans, vf, (e) => { encErr = encErr || e; });
              const m = mp4File(sink, w, h, fps, s.plan);
              enc = s.enc; plan = s.plan; mux = m; outs = 0;
              s.feed((ch, md) => { outs++; m.add(ch, md); });
              stallMs = Math.max(5000, 20 * (performance.now() - ts));   // 20 first frames, which include starting up
            } else enc.encode(vf, { keyFrame: f % gop === 0 });
          } finally { vf.close(); }
          if (!(await encoderWait(enc, () => outs, stallMs, () => enc.encodeQueueSize <= 2 || !!encErr))) { why = "stall"; break; }
          if (encErr) throw encErr;
          await mux.drain(64 << 20);
          render(); showTime(); syncFov();
          const per = (performance.now() - t0) / 1000 / (f + 1);
          $("rtext").textContent = `Frame ${f + 1} of ${N} · ${w} × ${h} · ${plan.name} · about ${fmtDur(per * (N - f - 1))} left`;
          $("rbar").firstElementChild.style.width = (100 * (f + 1) / N).toFixed(1) + "%";
          await new Promise((r) => setTimeout(r, 0));
        }
        if (!why && enc && !encErr) {            // done or cancelled: what was already sent still goes into the file
          if (!(await flushed())) why = "stall";
          else { await mux.drain(0); shut(); }
        }
      } catch (e) {
        if (!(e && e.reordered && plan && plan.reorder)) throw e;
        why = "reorder";
      }
      if (!why) break;
      const bad = plan, what = why === "stall" ? "stopped answering" : "sent frames out of order";
      shut();
      for (const p of plans) if (p === bad || (bad.reorder && p.reorder)) vStalled.add(p.name);
      plans = plans.filter((p) => !vStalled.has(p.name));
      console.warn(`Lunar Relief video: the ${bad.name} encoder ${what}` + (plans.length && !AN.stop ? `; starting again with ${plans[0].name}` : ""));
      if (AN.stop || !plans.length) {
        await mux.abort(); mux = null;
        if (AN.stop) break;
        throw new Error(`the browser's ${bad.name} video encoder ${what}; render PNG or JPEG frames instead`);
      }
      await mux.reset(); mux = null; plan = null; encErr = null;
      swap = `This browser's ${bad.name} encoder ${what}, so ${plans[0].name} was used.`;
      $("rtext").textContent = `The ${bad.name} encoder ${what}. Starting again with ${plans[0].name}…`;
      $("rbar").firstElementChild.style.width = "0%";
    }
  } catch (e) { err = e; }
  if (enc) {                                     // after an error, what was already sent still goes into the file
    try { if (!encErr && enc.state === "configured" && !(await flushed())) err = err || new Error("the video encoder stopped answering"); }
    catch (e) { err = err || e; }
    shut();
  }
  if (encErr) err = err || encErr;
  let saved = false;
  const keep = mux && mux.count && (err || !AN.stop || mux.count >= fps);   // cancelled in the first second: keep nothing
  if (keep) {
    try { await mux.finish(); saved = true; } catch (e) { err = err || e; await mux.abort(); }
  } else if (mux) await mux.abort();
  else { try { await sink.abort(); } catch (e) { /* nothing written */ } }
  AN.busy = false;
  render();
  const took = fmtDur((performance.now() - tAll) / 1000);
  const nf = saved ? mux.count : 0;
  const part = saved ? ` The first ${(nf / fps).toFixed(1)} s (${nf} frame${nf === 1 ? "" : "s"}, ${fmtBytes(mux.bytes)}) ` +
                       `${nf === 1 ? "was" : "were"} saved to ${sink.where}.` : " No video was saved.";
  if (err) showBox("Rendering stopped", `${err.message || err}.` + part, 0, false);
  else if (AN.stop) showBox("Cancelled", part.trim(), 0, false);
  else showBox("Done", `A ${L.toFixed(1)} s video (${w} × ${h}, ${fps} fps, ${plan.name}, ${fmtBytes(mux.bytes)}) was saved to ` +
               `${sink.where} in ${took}.` + (swap ? " " + swap : ""), 1, false);
}

// ---- animation: saved paths (Moon-fixed, so a path also fits another image of the same area)
const fin3 = (a) => Array.isArray(a) && a.length === 3 && a.every((x) => typeof x === "number" && isFinite(x));
function pathJson() {
  return { kind: "saspro-lunar-relief-path", version: 2, title: META.title || "", fps: AN.fps, size: AN.size,
           fmt: AN.fmt, ease: AN.ease,
           keys: AN.keys.map((k) => ({ P: toBody(sub(k.P, MC)), F: toBody(k.F), U: toBody(k.U),
                                       fov: k.fov * 180 / Math.PI, dur: k.dur })) };
}
function usePath(j) {
  if (!j || j.kind !== "saspro-lunar-relief-path" || !Array.isArray(j.keys)) throw new Error("this is not a Lunar Relief camera path");
  const ks = j.keys.map((k, i) => {
    if (!k || !fin3(k.P) || !fin3(k.F) || !fin3(k.U)) throw new Error("keyframe " + (i + 1) + " is damaged");
    return { P: add(MC, fromBody(k.P)), F: norm(fromBody(k.F)), U: norm(fromBody(k.U)),
             fov: clamp(+k.fov || 45, 5, 90) * Math.PI / 180, dur: i ? clamp(+k.dur || DEF_DUR, 0.1, 600) : 0 };
  });
  AN.keys = ks; AN.sel = ks.length ? 0 : -1; AN.t = 0;
  if ([24, 25, 30, 50, 60].includes(+j.fps)) AN.fps = +j.fps;
  if ([...$("osz").options].some((o) => o.value === j.size)) AN.size = j.size;
  // version 1 paths predate MP4: their "png" was only the old default, so the current default stands
  if (j.fmt === "jpeg" || (j.fmt === "png" && +j.version >= 2) || (j.fmt === "mp4" && canVideo())) AN.fmt = j.fmt;
  if (typeof j.ease === "boolean") AN.ease = j.ease;
  $("ofps").value = String(AN.fps); $("osz").value = AN.size; $("ofmt").value = AN.fmt; $("ease").checked = AN.ease;
  changed(); guideSig = "x"; placeGuide();
}
function setupAnim() {
  if (!canVideo()) {
    const o = $("ofmt").querySelector('option[value="mp4"]');
    o.disabled = true; o.textContent += " (not in this browser)";
    if (AN.fmt === "mp4") { AN.fmt = "png"; $("ofmt").value = "png"; }
  }
  $("animh").addEventListener("click", () => openAnim());
  $("kadd").addEventListener("click", addKey);
  $("korbit").addEventListener("click", orbitHere);
  $("kclr").addEventListener("click", () => {
    if (!AN.keys.length || (AN.keys.length > 1 && !confirm("Remove all " + AN.keys.length + " keyframes?"))) return;
    stopPlay(); AN.keys = []; AN.sel = -1; AN.t = 0; changed();
  });
  $("tm").addEventListener("input", () => seek(parseFloat($("tm").value)));
  $("play").addEventListener("click", togglePlay);
  $("ease").addEventListener("change", () => { AN.ease = $("ease").checked; changed(); });
  $("fv").addEventListener("input", () => { cam.fov = clamp(parseFloat($("fv").value), 5, 90) * Math.PI / 180; syncFov(); req(); });
  $("osz").addEventListener("change", () => { AN.size = $("osz").value; changed(); placeGuide(); req(); });
  $("ofps").addEventListener("change", () => { AN.fps = +$("ofps").value; changed(); });
  $("ofmt").addEventListener("change", () => { AN.fmt = $("ofmt").value; changed(); });
  $("olen").addEventListener("change", () => {
    const L = pathLen(), v = parseFloat($("olen").value);
    if (AN.keys.length < 2 || !(v > 0) || !(L > 0)) { info(); return; }
    const s = clamp(v, 0.5, 3600) / L;
    AN.keys.forEach((k, i) => { if (i) k.dur = Math.max(0.1, k.dur * s); });
    AN.t *= s; changed();
  });
  $("rend").addEventListener("click", renderFrames);
  $("still").addEventListener("click", saveStill);
  $("psave").addEventListener("click", () => {
    if (!AN.keys.length) { openAnim(true); note("There is no path to save yet."); return; }
    download(new Blob([JSON.stringify(pathJson(), null, 1)], { type: "application/json" }), baseName() + "_path.json");
  });
  $("pload").addEventListener("click", () => $("pfile").click());
  $("pfile").addEventListener("change", async () => {
    const f = $("pfile").files[0]; $("pfile").value = "";
    if (!f) return;
    try { usePath(JSON.parse(await f.text())); seek(0); note("Loaded " + AN.keys.length + " keyframes from " + f.name + "."); }
    catch (err) { note("Could not load " + f.name + ": " + (err.message || err)); }
  });
  $("rstop").addEventListener("click", () => {
    if (AN.busy) { AN.stop = true; $("rstop").textContent = "Stopping…"; $("rstop").disabled = true; }
    else $("rbox").classList.remove("show");
  });
  $("rcopy").addEventListener("click", async () => {
    try { await navigator.clipboard.writeText($("rcmd").textContent); $("rcopy").textContent = "Copied"; }
    catch (e) { const r = document.createRange(); r.selectNodeContents($("rcmd")); const s = getSelection(); s.removeAllRanges(); s.addRange(r); }
  });
  let saved = null, open = null;
  try { saved = localStorage.getItem(STORE); open = localStorage.getItem(STORE + ".open"); } catch (e) { /* storage blocked */ }
  if (saved) { try { usePath(JSON.parse(saved)); } catch (e) { /* damaged: start empty */ } }
  openAnim(open === "1"); syncFov(); playLabel(); changed();
  if (canVideo()) { const [w, h] = outSize(); videoSupport(w, h, AN.fps); }   // the browser's first answer is slow: ask now
}

// ---- start ----------------------------------------------------------------------------
setTimeout(async () => {
  try {
    progMain = mainProgram(); progPick = program(FSP);
    if (EL) lut = lutTexture(EL.lut);
    buildTile();
    if (G) buildGlobe();
    await whenLoaded($("tex")); texTile = texture($("tex"));
    if (G) { await whenLoaded($("alb")); texAlb = texture($("alb")); }
    refreshNormals(); setupPanel();
    new ResizeObserver(() => req()).observe(canvas);
    setPose(viewPose("earth")); keepAbove(); render(); msg("");
    setTimeout(() => flyTo(viewPose("tilt"), 1600), 500);
  } catch (err) {
    msg("Could not start the 3D view: " + (err && err.message ? err.message : err));
    console.error(err);
  }
}, 30);
})();
</script>
</body></html>
"""
