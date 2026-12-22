#src/setiastro/saspro/plate_solve_watch.py
# ======================================================
#  plate_solve_watch.py  —  "Watch it solve" for the Plate Solver
#
#  A window beside the Plate Solver that draws the in-house solve as it
#  happens, on an auto-stretched copy of the image:
#
#    1. the stars found, brightest first
#    2. blind: the star quads being looked up in each index layer
#    3. blind: each candidate field, its catalogue stars drawn where that
#       candidate puts them; the right one lands on the stars and turns green
#    4. seeded: the catalogue as each search position puts it
#    5. the star pairs the matcher found, then the fit
#    6. solved: the RA/Dec grid, a compass, the field size, the sky chart
#       layers an image view's WCS overlay draws (constellations, deep-sky
#       objects, star names: Settings > WCS + Chart Overlay > Layers), and
#       every catalogue star checked green / amber / red as in the match map
#
#  ASTAP and Astrometry.net run as outside programs; for them it shows the
#  image and their status lines only.
#
#  Display only. The solver's hooks (plate_solve_live) hand stages over and
#  hold each one on screen for a moment out of a fixed budget; nothing comes
#  back. The window belongs to the main window, not to the Plate Solver,
#  which closes itself after a successful Active View solve -- the final
#  picture stays up until the user closes it.
#
#  Written by Franklin Marek
#  www.setiastro.com
# ======================================================

from __future__ import annotations

import math
import sys
import threading

import numpy as np
from PyQt6.QtCore import (
    QObject, QPointF, QRectF, QSettings, QThread, QTimer, Qt, pyqtSignal,
)
from PyQt6.QtGui import QColor, QFont, QImage, QPainter, QPalette, QPen, QPolygonF
from PyQt6.QtWidgets import (
    QApplication, QHBoxLayout, QLabel, QSizePolicy, QVBoxLayout, QWidget,
)

#: Seconds of pausing one watched solve may add, all passes together. A long
#: blind search still draws every candidate; it just stops waiting for the
#: viewer once this is spent.
PAUSE_BUDGET_S = 15.0

#: Longest side of the preview, in pixels.
PREVIEW_SIDE = 1400

_STAR = QColor(90, 200, 255)
_QUAD = QColor(255, 210, 70, 190)
_CAT = QColor(255, 95, 200)
_MATCH = QColor(60, 230, 90)
_GREEN = QColor(40, 220, 40)
_AMBER = QColor(255, 176, 0)
_RED = QColor(255, 48, 48)
_GRID = QColor(255, 255, 255, 80)
_GRID_TEXT = QColor(255, 255, 255, 190)
_BACKDROP = QColor(14, 15, 18)

#: Grid spacings to choose from: Dec in arcseconds, RA in seconds of time.
_DEC_STEPS = (1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1200, 1800, 3600,
              7200, 10800, 18000, 36000, 54000, 108000)
_RA_STEPS = (0.1, 0.2, 0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900,
             1200, 1800, 3600, 7200, 10800, 21600)

# Threads that must outlive the window that started them.
_RUNNING: set = set()


# ─────────────────────────────────────────────────────────────────────────────
#  The sink the solver talks to
# ─────────────────────────────────────────────────────────────────────────────

class LiveSink(QObject):
    """
    One watched solve. The solver thread calls watching(), post() and
    take_pause() (plate_solve_live); the Plate Solver window calls the rest,
    on the GUI thread. Stages cross threads through a queued signal, so the
    window is only ever touched on the GUI thread.
    """
    _posted = pyqtSignal(str, object)

    def __init__(self, view: "PlateSolveWatchWindow"):
        super().__init__(None)
        self._view = view
        self._watching = threading.Event()
        self._watching.set()
        self._lock = threading.Lock()
        self._budget = PAUSE_BUDGET_S
        self._posted.connect(self._deliver)
        view.attach(self._watching)

    # ---- solver thread ----
    def watching(self) -> bool:
        return self._watching.is_set()

    def post(self, kind: str, payload: dict) -> None:
        self._posted.emit(kind, payload)

    def take_pause(self, seconds: float) -> float:
        with self._lock:
            t = max(0.0, min(float(seconds), self._budget))
            self._budget -= t
            return t

    # ---- GUI thread ----
    def _alive(self):
        v = self._view
        if v is None:
            return None
        try:
            from PyQt6 import sip
            if sip.isdeleted(v):
                self._view = None
                self._watching.clear()
                return None
        except Exception:
            return None
        return v

    def _deliver(self, kind, payload):
        v = self._alive()
        if v is not None:
            v.on_event(str(kind), payload if isinstance(payload, dict) else {})

    def begin_pass(self, image, bin_factor: int, blind: bool) -> None:
        v = self._alive()
        if v is not None:
            v.begin_pass(image, int(bin_factor), bool(blind))

    def external(self, name: str) -> None:
        v = self._alive()
        if v is not None:
            v.external(str(name))

    def status(self, text: str) -> None:
        v = self._alive()
        if v is not None:
            v.set_status(str(text))

    def finish(self, ok: bool, image, result) -> None:
        v = self._alive()
        self._watching.clear()
        self._view = None
        if v is not None:
            v.finish(bool(ok), image, result)


def open_watch(dialog, image) -> LiveSink:
    """
    Show the watch window for a solve of `image` started from `dialog` (the
    Plate Solver) and return the sink to put on dialog._live_sink. Reuses the
    window when one is already open.
    """
    from PyQt6 import sip
    host = dialog.parentWidget()
    win = getattr(host, "_plate_solve_watch", None) if host is not None else None
    if win is None and host is None and _ORPHAN:
        win = _ORPHAN[0]
    if win is not None and sip.isdeleted(win):
        win = None
    if win is None:
        win = PlateSolveWatchWindow(host)
        win.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        if host is not None:
            host._plate_solve_watch = win
        else:
            # No main window to own it: hold it here until it closes.
            _ORPHAN[:] = [win]
            win.destroyed.connect(lambda *_: _ORPHAN.clear())
        _place_beside(win, dialog)
    win.begin_solve(image)
    if win.isMinimized():
        win.showNormal()
    win.show()
    win.raise_()
    return LiveSink(win)


_ORPHAN: list = []


def _place_beside(win: QWidget, dlg: QWidget) -> None:
    """Right of the Plate Solver when it fits on the screen, else left, else
    against the screen's right edge."""
    try:
        fg = dlg.frameGeometry()
        scr_obj = dlg.screen() or QApplication.primaryScreen()
        scr = scr_obj.availableGeometry()
        w = int(min(820, max(520, scr.width() // 2)))
        h = int(max(480, min(fg.height(), scr.height())))
        gap = 10
        if fg.right() + gap + w <= scr.right():
            x = fg.right() + gap
        elif fg.left() - gap - w >= scr.left():
            x = fg.left() - gap - w
        else:
            x = max(scr.left(), scr.right() - w)
        y = min(max(scr.top(), fg.top()), max(scr.top(), scr.bottom() - h))
        win.resize(w, max(400, h - 40))      # client area; the frame adds a title bar
        win.move(int(x), int(y))
    except Exception:
        win.resize(760, 600)


# ─────────────────────────────────────────────────────────────────────────────
#  Pictures and sky geometry
# ─────────────────────────────────────────────────────────────────────────────

def _preview_u8(image):
    """(grey uint8 preview, full width, full height). The stretch comes from
    the whole downsized frame, the match map's: black point under the sky,
    sky median to 0.2."""
    import cv2
    from setiastro.saspro.solve_match_map import _stretch
    img = np.asarray(image)
    h, w = int(img.shape[0]), int(img.shape[1])
    if img.ndim == 3:
        img = img[..., :3] if img.shape[2] >= 3 else img[..., 0]
    s = min(1.0, float(PREVIEW_SIDE) / max(h, w))
    dw, dh = max(1, int(round(w * s))), max(1, int(round(h * s)))
    src = np.ascontiguousarray(img, dtype=np.float32)
    if s < 1.0:
        small = cv2.resize(src, (dw, dh), interpolation=cv2.INTER_AREA)
    else:
        small = src.copy()
    if small.ndim == 3:
        small = small @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    g = (_stretch(np.nan_to_num(small)) * 0.8 * 255.0).astype(np.uint8)
    return np.ascontiguousarray(g), w, h


def _unit(ra_deg, dec_deg):
    ra = np.radians(np.asarray(ra_deg, np.float64))
    dec = np.radians(np.asarray(dec_deg, np.float64))
    c = np.cos(dec)
    return np.stack([c * np.cos(ra), c * np.sin(ra), np.sin(dec)], axis=-1)


def _pick_step(span, steps):
    """The smallest step giving at most about five lines across `span`."""
    want = max(float(span), 1e-9) / 5.0
    for s in steps:
        if s >= want:
            return float(s)
    return float(steps[-1])


def _fmt_dec_label(d: float, step_arcsec: float) -> str:
    sign = "+" if d >= -1e-9 else "\u2212"
    t = int(round(abs(d) * 3600.0))
    dd, mm, ss = t // 3600, (t % 3600) // 60, t % 60
    if step_arcsec >= 3600:
        return f"{sign}{dd}\u00b0"
    if step_arcsec >= 60:
        return f"{sign}{dd}\u00b0{mm:02d}\u2032"
    return f"{sign}{dd}\u00b0{mm:02d}\u2032{ss:02d}\u2033"


def _fmt_ra_label(r: float, step_sec: float) -> str:
    t = (float(r) % 360.0) / 15.0 * 3600.0
    if step_sec >= 1:
        t = int(round(t)) % 86400
        hh, mm, ss = t // 3600, (t % 3600) // 60, t % 60
        if step_sec >= 3600:
            return f"{hh}h"
        if step_sec >= 60:
            return f"{hh}h{mm:02d}m"
        return f"{hh}h{mm:02d}m{ss:02d}s"
    hh = int(t // 3600)
    mm = int((t % 3600) // 60)
    return f"{hh}h{mm:02d}m{t % 60:04.1f}s"


def _runs(xy: np.ndarray, w: int, h: int):
    """Split a projected line into drawable pieces: drop points the inverse
    did not converge on or that land far outside, and break at jumps."""
    ok = np.isfinite(xy).all(1)
    ok &= (xy[:, 0] > -0.5 * w) & (xy[:, 0] < 1.5 * w)
    ok &= (xy[:, 1] > -0.5 * h) & (xy[:, 1] < 1.5 * h)
    jump = 0.5 * max(w, h)
    out, cur = [], []
    prev = None
    for i in range(len(xy)):
        if not ok[i]:
            if len(cur) >= 2:
                out.append(np.array(cur))
            cur, prev = [], None
            continue
        p = xy[i]
        if prev is not None and float(np.hypot(*(p - prev))) > jump:
            if len(cur) >= 2:
                out.append(np.array(cur))
            cur = []
        cur.append(p)
        prev = p
    if len(cur) >= 2:
        out.append(np.array(cur))
    return out


def sky_overlay(header, w: int, h: int) -> dict:
    """
    What the final frame draws from a solved header: RA/Dec grid lines with
    labels, the north and east directions at the centre, the field size,
    centre and pixel scale. Raises when the header has no usable WCS.
    """
    from astropy.wcs import WCS
    from astropy.wcs.utils import proj_plane_pixel_scales

    wcs = WCS(header, naxis=2, relax=True)
    if not wcs.has_celestial:
        raise ValueError("no celestial WCS")
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    ra0, dec0 = (float(v) for v in wcs.all_pix2world([[cx, cy]], 0)[0])

    n = 24
    gx, gy = np.meshgrid(np.linspace(0, w - 1, n), np.linspace(0, h - 1, n))
    world = np.array(wcs.all_pix2world(np.column_stack([gx.ravel(), gy.ravel()]), 0))
    dra = ((world[:, 0] - ra0 + 180.0) % 360.0) - 180.0
    dec_lo, dec_hi = float(world[:, 1].min()), float(world[:, 1].max())
    ra_lo, ra_hi = ra0 + float(dra.min()), ra0 + float(dra.max())
    for pole in (90.0, -90.0):
        p = np.array(wcs.all_world2pix([[ra0, pole]], 0, quiet=True))[0]
        if np.isfinite(p).all() and 0 <= p[0] < w and 0 <= p[1] < h:
            ra_lo, ra_hi = ra0 - 180.0, ra0 + 180.0
            if pole > 0:
                dec_hi = 90.0
            else:
                dec_lo = -90.0

    dec_step_as = _pick_step((dec_hi - dec_lo) * 3600.0, _DEC_STEPS)
    ra_step_s = _pick_step((ra_hi - ra_lo) * 240.0, _RA_STEPS)
    dec_step = dec_step_as / 3600.0
    ra_step = ra_step_s / 240.0
    pad_d = 0.1 * (dec_hi - dec_lo) + 1e-6
    pad_r = 0.1 * (ra_hi - ra_lo) + 1e-6

    lines = []      # (polyline (K,2), label, anchor (x, y), kind)
    d = math.ceil(dec_lo / dec_step) * dec_step
    k = 0
    while d <= dec_hi and k < 14:
        if -90.0 < d < 90.0:
            ras = np.linspace(ra_lo - pad_r, ra_hi + pad_r, 120)
            xy = np.array(wcs.all_world2pix(
                np.column_stack([ras % 360.0, np.full_like(ras, d)]), 0, quiet=True))
            for run in _runs(xy, w, h):
                lines.append((run, _fmt_dec_label(d, dec_step_as), "dec"))
        d += dec_step
        k += 1
    r = math.ceil(ra_lo / ra_step) * ra_step
    k = 0
    while r <= ra_hi and k < 14:
        decs = np.linspace(max(-89.99, dec_lo - pad_d),
                           min(89.99, dec_hi + pad_d), 120)
        xy = np.array(wcs.all_world2pix(
            np.column_stack([np.full_like(decs, r % 360.0), decs]), 0, quiet=True))
        for run in _runs(xy, w, h):
            lines.append((run, _fmt_ra_label(r, ra_step_s), "ra"))
        r += ra_step
        k += 1

    # North and east at the centre, as unit vectors in pixel space.
    step = max(1e-4, 0.08 * (dec_hi - dec_lo))
    c_pix = np.array([cx, cy])
    north_dec = dec0 + step if dec0 + step < 90.0 else dec0 - step
    nsign = 1.0 if dec0 + step < 90.0 else -1.0
    cosd = max(1e-3, math.cos(math.radians(dec0)))
    pn = np.array(wcs.all_world2pix([[ra0, north_dec]], 0, quiet=True))[0]
    pe = np.array(wcs.all_world2pix([[ra0 + step / cosd, dec0]], 0, quiet=True))[0]

    def _dir(p, sgn=1.0):
        v = (p - c_pix) * sgn
        nrm = float(np.hypot(*v))
        return (v / nrm) if (np.isfinite(v).all() and nrm > 1e-9) else None

    north = _dir(pn, nsign)
    east = _dir(pe)

    def _sep(a, b):
        wa = np.array(wcs.all_pix2world([a, b], 0))
        u = _unit(wa[:, 0], wa[:, 1])
        return math.degrees(math.acos(float(np.clip(u[0] @ u[1], -1.0, 1.0))))

    fov_w = _sep([0.0, cy], [w - 1.0, cy])
    fov_h = _sep([cx, 0.0], [cx, h - 1.0])
    try:
        scale = float(np.mean(proj_plane_pixel_scales(wcs.celestial))) * 3600.0
    except Exception:
        scale = float("nan")
    return dict(lines=lines, north=north, east=east, ra=ra0, dec=dec0,
                fov=(fov_w, fov_h), scale=scale, wcs=wcs)


class _CheckWorker(QThread):
    """match_catalogue off the GUI thread: it queries the catalogue and
    judges up to 1500 stars, a second or two on a big frame."""
    done = pyqtSignal(int, object)

    def __init__(self, gen: int, image, header):
        super().__init__(None)
        self._gen = gen
        self._image = image
        self._header = header

    def run(self):
        try:
            from setiastro.saspro.solve_match_map import match_catalogue
            _img, xy, cls, _off, mag, cat = match_catalogue(self._image, self._header)
            res = dict(xy=np.asarray(xy, np.float32), cls=np.asarray(cls),
                       catalogue=str(cat),
                       mag_limit=(float(np.max(mag)) if len(mag) else None))
        except Exception as e:
            res = f"{type(e).__name__}: {e}"
        finally:
            self._image = None
        self.done.emit(self._gen, res)


class _ChartDataWorker(QThread):
    """The sky chart's catalogues, off the GUI thread: they load once per
    session, about a second the first time (skychart_engine.get_data)."""
    done = pyqtSignal(int, object)

    def __init__(self, gen: int, cfg: dict):
        super().__init__(None)
        self._gen = gen
        self._cfg = cfg

    def run(self):
        try:
            from setiastro.saspro import skychart_engine as sce
            res = (self._cfg, sce.get_data(log=lambda _m: None))
        except Exception as e:
            res = f"{type(e).__name__}: {e}"
        self.done.emit(self._gen, res)


# ─────────────────────────────────────────────────────────────────────────────
#  The picture
# ─────────────────────────────────────────────────────────────────────────────

class _SolveCanvas(QWidget):
    """The image, fitted to the widget, with the current stage drawn on top.
    Every position it is given is in full-resolution image pixels."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(320, 220)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.empty_text = ""
        self.compass_letters = ("N", "E")
        self._qimg = None
        self._w = self._h = 0
        self._stars = None
        self._shown = 0
        self._quads = None
        self._cat = None
        self._cat_ok = False
        self._pairs = None
        self._final = None
        self._sky = None
        self._anim = QTimer(self)
        self._anim.setInterval(30)
        self._anim.timeout.connect(self._tick)
        # The sky chart layers: (cfg, data), and the picture-sized image they
        # were last painted into with the (w, h, dpr) it was painted for.
        self._chart = None
        self._chart_img = None
        self._chart_key = None
        self._chart_timer = QTimer(self)
        self._chart_timer.setSingleShot(True)
        self._chart_timer.setInterval(150)
        self._chart_timer.timeout.connect(self._render_chart)

    # ---- content ----
    def set_image(self, image) -> None:
        g, w, h = _preview_u8(image)
        self._qimg = QImage(g.data, g.shape[1], g.shape[0], g.shape[1],
                            QImage.Format.Format_Grayscale8).copy()
        self._w, self._h = int(w), int(h)
        self.clear()

    def image_size(self):
        return self._w, self._h

    def clear(self) -> None:
        self._stars = self._quads = self._cat = self._pairs = None
        self._final = self._sky = None
        self._drop_chart()
        self._shown = 0
        self._anim.stop()
        self.update()

    def set_stars(self, xy, flux=None) -> None:
        xy = np.asarray(xy, np.float32).reshape(-1, 2)
        if flux is not None:
            f = np.asarray(flux, np.float64).ravel()
            if len(f) == len(xy):
                xy = xy[np.argsort(-np.nan_to_num(f, nan=-np.inf), kind="stable")]
        self._stars = xy
        self._quads = self._cat = self._pairs = None
        self._final = self._sky = None
        self._drop_chart()
        self._shown = 0
        self._anim.start()
        self.update()

    def set_quads(self, quads) -> None:
        q = np.asarray(quads, np.float32)
        self._quads = q.reshape(-1, 4, 2) if q.size else None
        self._cat = self._pairs = None
        self.update()

    def set_catalogue(self, xy, ok: bool) -> None:
        self._cat = np.asarray(xy, np.float32).reshape(-1, 2)
        self._cat_ok = bool(ok)
        self._quads = self._pairs = None
        self.update()

    def set_pairs(self, img_xy, cat_xy) -> None:
        a = np.asarray(img_xy, np.float32).reshape(-1, 2)
        b = np.asarray(cat_xy, np.float32).reshape(-1, 2)
        n = min(len(a), len(b))
        self._pairs = (a[:n], b[:n])
        self._cat = self._quads = None
        self.update()

    def set_sky(self, sky) -> None:
        self._sky = sky
        self._stars = self._quads = self._cat = self._pairs = None
        self._drop_chart()
        self._anim.stop()
        self.update()

    def set_final(self, xy, cls) -> None:
        self._final = (np.asarray(xy, np.float32).reshape(-1, 2),
                       np.asarray(cls).ravel())
        self.update()

    def set_chart(self, cfg: dict, data) -> None:
        """The sky chart layers an image view's WCS overlay draws, over the
        solved frame, placed by the solution's full WCS (distortion
        included). cfg is skychart_engine.wcs_overlay_config()."""
        if self._sky is None or self._sky.get("wcs") is None:
            return
        self._chart = (cfg, data)
        self._chart_img = self._chart_key = None
        self._render_chart()

    def _drop_chart(self) -> None:
        self._chart = self._chart_img = self._chart_key = None
        self._chart_timer.stop()

    def _chart_size(self):
        fr = self._frame()
        if fr is None:
            return None
        s = fr[2]
        return (int(round(self._w * s)), int(round(self._h * s)),
                float(self.devicePixelRatioF()))

    def resizeEvent(self, e):
        super().resizeEvent(e)
        if self._chart is not None:
            self._chart_timer.start()

    def _render_chart(self) -> None:
        """Paint the chart layers into an image the size of the picture on
        screen; paintEvent only copies it. A render takes 0.1-1 s, so a
        resize shows the old one scaled and re-renders once it settles.
        Labels keep their size on screen, as in the view: a bigger window
        shows more of them."""
        if self._chart is None or self._sky is None or self._sky.get("wcs") is None:
            return
        key = self._chart_size()
        if key is None or key[0] < 2 or key[1] < 2:
            return
        dw, dh, dpr = key
        s = self._frame()[2]                        # the grid's own scale
        cfg, data = self._chart
        img = QImage(max(1, int(round(dw * dpr))), max(1, int(round(dh * dpr))),
                     QImage.Format.Format_ARGB32_Premultiplied)
        img.setDevicePixelRatio(dpr)
        img.fill(Qt.GlobalColor.transparent)
        p = QPainter(img)
        try:
            import warnings
            from setiastro.saspro import skychart_engine as sce
            p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            # The chart puts pixel x at x * s; this canvas draws pixel centres.
            p.translate(0.5 * s, 0.5 * s)
            dso_mag = float(cfg.get("dso_mag", 0.0))
            # Lines leaving the frame ask a distorted WCS for points it cannot
            # invert; astropy warns, and those points are skipped anyway.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                warnings.simplefilter("ignore", UserWarning)
                sce.paint_wcs_overlay(
                    p, self._sky["wcs"], self._w, self._h, s, data,
                    layers=cfg["layers"],
                    dso_mag=(dso_mag if dso_mag > 0 else None),
                    text_scale=float(cfg.get("text_scale", 1.6)),
                    graphics_scale=float(cfg.get("graphics_scale", 1.3)),
                    log=lambda _m: None)
        except Exception as e:
            print(f"[PlateSolver] Watch it solve: sky chart not drawn: "
                  f"{type(e).__name__}: {e}")
            self._chart = None                      # no retry on every resize
            return
        finally:
            p.end()
        self._chart_img = img
        self._chart_key = key
        self.update()

    def _tick(self):
        if self._stars is None or self._shown >= len(self._stars):
            self._anim.stop()
            if self._stars is not None:
                self._shown = len(self._stars)
            self.update()
            return
        self._shown += max(1, len(self._stars) // 12)
        self.update()

    # ---- drawing ----
    def _frame(self):
        if self._qimg is None or self._w <= 0 or self._h <= 0:
            return None
        W, H = self.width(), self.height()
        s = min(W / self._w, H / self._h)
        dw, dh = self._w * s, self._h * s
        return (W - dw) / 2.0, (H - dh) / 2.0, s

    def paintEvent(self, _e):
        p = QPainter(self)
        try:
            p.fillRect(self.rect(), _BACKDROP)
            fr = self._frame()
            if fr is None:
                p.setPen(QColor(170, 170, 175))
                p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self.empty_text)
                return
            ox, oy, s = fr
            target = QRectF(ox, oy, self._w * s, self._h * s)
            p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
            p.drawImage(target, self._qimg)
            p.setClipRect(target)
            p.setRenderHint(QPainter.RenderHint.Antialiasing, True)

            def pt(x, y):
                return QPointF(ox + (float(x) + 0.5) * s, oy + (float(y) + 0.5) * s)

            if self._sky is not None:
                self._draw_grid(p, pt)
            if self._quads is not None:
                p.setPen(QPen(_QUAD, 1.0))
                p.setBrush(Qt.BrushStyle.NoBrush)
                for q in self._quads:
                    # A, B are the widest pair; C, D lie inside: A C B D A.
                    poly = QPolygonF([pt(*q[0]), pt(*q[2]), pt(*q[1]), pt(*q[3])])
                    p.drawPolygon(poly)
            if self._stars is not None:
                n = min(len(self._stars), max(self._shown, 0))
                p.setPen(QPen(_STAR, 1.0))
                p.setBrush(Qt.BrushStyle.NoBrush)
                for x, y in self._stars[:n]:
                    p.drawEllipse(pt(x, y), 5.0, 5.0)
            if self._cat is not None:
                if self._cat_ok:
                    p.setPen(QPen(_MATCH, 1.0))
                    for x, y in self._cat:
                        p.drawEllipse(pt(x, y), 3.5, 3.5)
                else:
                    p.setPen(QPen(_CAT, 1.0))
                    for x, y in self._cat:
                        c = pt(x, y)
                        p.drawLine(QPointF(c.x() - 3, c.y()), QPointF(c.x() + 3, c.y()))
                        p.drawLine(QPointF(c.x(), c.y() - 3), QPointF(c.x(), c.y() + 3))
            if self._pairs is not None:
                # The image side of each pair. The catalogue side is where the
                # search guess put the star, which can be a long way off when
                # the header's rotation was wrong.
                p.setPen(QPen(_MATCH, 1.5))
                for x, y in self._pairs[0]:
                    p.drawEllipse(pt(x, y), 6.0, 6.0)
            if self._final is not None:
                xy, cls = self._final
                for want, col in ((2, _RED), (1, _AMBER), (0, _GREEN)):
                    p.setPen(QPen(col, 1.0))
                    for x, y in xy[cls == want]:
                        p.drawEllipse(pt(x, y), 4.5, 4.5)
            if self._chart_img is not None:
                # Scaled while a resize settles; re-rendered after it.
                p.drawImage(target, self._chart_img)
                if self._chart_key != self._chart_size() and not self._chart_timer.isActive():
                    self._chart_timer.start()
            if self._sky is not None:
                self._draw_grid_labels(p, pt, target)
            p.setClipping(False)
            if self._sky is not None:
                self._draw_compass(p, target)
        finally:
            p.end()

    def _draw_grid(self, p, pt):
        p.setPen(QPen(_GRID, 1.0))
        for run, _label, _kind in self._sky["lines"]:
            p.drawPolyline(QPolygonF([pt(x, y) for x, y in run]))

    def _draw_grid_labels(self, p, pt, target: QRectF):
        """Each line's label where it meets the frame edge, Dec labels
        preferring the left end and RA labels the bottom end, kept inside the
        picture, clear of each other and of the compass."""
        f = QFont(self.font())
        f.setPointSizeF(max(7.0, f.pointSizeF() - 1.0))
        p.setFont(f)
        fm = p.fontMetrics()
        placed = [self._compass_layout(fm, target)[2]]
        seen = set()
        for run, label, kind in self._sky["lines"]:
            if label in seen:
                continue
            inside = run[(run[:, 0] >= 0) & (run[:, 0] < self._w)
                         & (run[:, 1] >= 0) & (run[:, 1] < self._h)]
            if not len(inside):
                continue
            ends = [inside[0], inside[-1]]
            ends.sort(key=(lambda q: float(q[0])) if kind == "dec"
                      else (lambda q: -float(q[1])))
            tw = fm.horizontalAdvance(label) + 8.0
            th = fm.height() + 2.0
            for q in ends:
                a = pt(*q)
                r = QRectF(a.x() + 3.0, a.y() - th - 3.0, tw, th)
                r.moveLeft(min(max(r.left(), target.left() + 2.0),
                               target.right() - tw - 2.0))
                r.moveTop(min(max(r.top(), target.top() + 2.0),
                              target.bottom() - th - 2.0))
                if any(r.intersects(o) for o in placed):
                    continue
                placed.append(r)
                seen.add(label)
                # On a dark tag, so it reads over the star circles.
                p.fillRect(r, QColor(0, 0, 0, 150))
                p.setPen(_GRID_TEXT)
                p.drawText(r, Qt.AlignmentFlag.AlignCenter, label)
                break

    def _compass_layout(self, fm, target: QRectF):
        """Centre, arrow length and the corner kept for the compass, with
        room for its two letters (a translation may be a whole word) on any
        side of the centre."""
        L, gap = 30.0, 6.0
        w = max(fm.horizontalAdvance(s) for s in self.compass_letters)
        h = fm.height()
        dx = max(44.0, 4.0 + L + gap + w)
        dy = max(44.0, 4.0 + L + gap + h)
        c = QPointF(target.left() + dx, target.bottom() - dy)
        box = QRectF(target.left(), target.bottom() - 2 * dy - 4.0, 2 * dx + 8.0, 2 * dy + 4.0)
        return c, L, box

    def _draw_compass(self, p, target: QRectF):
        north, east = self._sky.get("north"), self._sky.get("east")
        if north is None:
            return
        fm = p.fontMetrics()
        c, L, _box = self._compass_layout(fm, target)
        for vec, col, letter in ((north, QColor(255, 170, 60), self.compass_letters[0]),
                                 (east, QColor(200, 200, 205), self.compass_letters[1])):
            if vec is None:
                continue
            tip = QPointF(c.x() + vec[0] * L, c.y() + vec[1] * L)
            p.setPen(QPen(QColor(0, 0, 0, 160), 3.0))
            p.drawLine(c, tip)
            p.setPen(QPen(col, 1.6))
            p.drawLine(c, tip)
            # Arrow head.
            ang = math.atan2(vec[1], vec[0])
            for da in (2.6, -2.6):
                h2 = QPointF(tip.x() + 7 * math.cos(ang + da), tip.y() + 7 * math.sin(ang + da))
                p.drawLine(tip, h2)
            # The letter's box sits just past the arrow head, centred on the
            # arrow's line, however long the letter is.
            w, h = float(fm.horizontalAdvance(letter)), float(fm.height())
            r = 6.0 + 0.5 * (abs(vec[0]) * w + abs(vec[1]) * h)
            box = QRectF(c.x() + vec[0] * (L + r) - w / 2, c.y() + vec[1] * (L + r) - h / 2, w, h)
            p.setPen(QColor(0, 0, 0, 170))
            p.drawText(box.translated(1, 1), Qt.AlignmentFlag.AlignCenter, letter)
            p.setPen(col)
            p.drawText(box, Qt.AlignmentFlag.AlignCenter, letter)


# ─────────────────────────────────────────────────────────────────────────────
#  The window
# ─────────────────────────────────────────────────────────────────────────────

def _chip(color: QColor, glyph: str, text: str) -> str:
    return (f'<span style="color:{color.name()}">{glyph}</span>&nbsp;{text}')


class PlateSolveWatchWindow(QWidget):
    """The "Watch it solve" window. See the module notes."""

    def __init__(self, parent=None):
        flags = Qt.WindowType.Window
        if sys.platform == "darwin":
            flags |= Qt.WindowType.Tool
        super().__init__(parent, flags)
        self.setWindowTitle(self.tr("Watch it solve"))
        # It opens beside the Plate Solver without taking the focus from it.
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self._watch_event = None
        self._gen = 0
        self._passes = 0

        from setiastro.saspro.rgb_combination import _WrapLabel
        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(6)

        self.lbl_stage = QLabel(self)
        f = QFont(self.lbl_stage.font())
        f.setBold(True)
        f.setPointSizeF(f.pointSizeF() + 2.0)
        self.lbl_stage.setFont(f)
        lay.addWidget(self.lbl_stage)

        self.lbl_detail = _WrapLabel("", self)
        self.lbl_detail.setSizePolicy(QSizePolicy.Policy.Preferred,
                                      QSizePolicy.Policy.Minimum)
        lay.addWidget(self.lbl_detail)

        self.canvas = _SolveCanvas(self)
        self.canvas.empty_text = self.tr("Your image appears here when a solve starts.")
        self.canvas.compass_letters = (self.tr("N"), self.tr("E"))
        lay.addWidget(self.canvas, 1)

        row = QHBoxLayout()
        self.lbl_legend = QLabel(self)
        self.lbl_legend.setTextFormat(Qt.TextFormat.RichText)
        row.addWidget(self.lbl_legend)
        row.addStretch(1)
        lay.addLayout(row)

        self.lbl_status = _WrapLabel("", self)
        self.lbl_status.setSizePolicy(QSizePolicy.Policy.Preferred,
                                      QSizePolicy.Policy.Minimum)
        _muted = self.palette().color(QPalette.ColorRole.PlaceholderText)
        self.lbl_status.setStyleSheet(f"color: {_muted.name()};")
        lay.addWidget(self.lbl_status)

        self._legend_solving()
        self.lbl_stage.setText(self.tr("Waiting for a solve"))

    # ---- lifetime ----
    def attach(self, event: threading.Event) -> None:
        """A new solve's sink; the previous one (if any) stops being watched."""
        if self._watch_event is not None and self._watch_event is not event:
            self._watch_event.clear()
        self._watch_event = event

    def closeEvent(self, e):
        # The solver stops pausing and sending stages at once.
        if self._watch_event is not None:
            self._watch_event.clear()
        self._gen += 1
        super().closeEvent(e)

    # ---- legend ----
    def _legend_solving(self):
        self.lbl_legend.setText("&nbsp;&nbsp;&nbsp;".join([
            _chip(_STAR, "\u25cb", self.tr("Stars found")),
            _chip(_QUAD, "\u25c7", self.tr("Star patterns")),
            _chip(_CAT, "+", self.tr("Catalogue stars")),
            _chip(_MATCH, "\u25cb", self.tr("Matched")),
        ]))

    def _legend_final(self):
        self.lbl_legend.setText("&nbsp;&nbsp;&nbsp;".join([
            _chip(_GREEN, "\u25cb", self.tr("Within 3 px")),
            _chip(_AMBER, "\u25cb", self.tr("Within 8 px")),
            _chip(_RED, "\u25cb", self.tr("Not found")),
            _chip(QColor(200, 200, 205), "\u2500", self.tr("RA/Dec grid")),
        ]))

    # ---- a solve ----
    def begin_solve(self, image) -> None:
        self._gen += 1
        self._passes = 0
        if image is not None:
            try:
                self.canvas.set_image(image)
            except Exception as e:
                print(f"[PlateSolver] Watch it solve: preview failed: {e}")
        self.canvas.clear()
        self._legend_solving()
        self.lbl_stage.setText(self.tr("Getting ready\u2026"))
        self.lbl_detail.setText("")
        self.lbl_status.setText("")

    def begin_pass(self, image, bin_factor: int, blind: bool) -> None:
        self._passes += 1
        try:
            if image is not None and tuple(np.asarray(image).shape[:2]) != \
                    (self.canvas.image_size()[1], self.canvas.image_size()[0]):
                self.canvas.set_image(image)
        except Exception:
            pass
        self.canvas.clear()
        notes = []
        if bin_factor > 1:
            notes.append(self.tr("Working on a {0}\u00d7{0} binned copy").format(bin_factor))
        if blind and self._passes > 1:
            notes.append(self.tr("Retrying blind: the header position and scale are set aside"))
        self.lbl_detail.setText(" \u00b7 ".join(notes))

    def external(self, name: str) -> None:
        self.canvas.clear()
        self.lbl_stage.setText(self.tr("Solving with {0}").format(name))
        self.lbl_detail.setText(self.tr(
            "{0} runs as a separate program, so only its status lines can be "
            "shown.").format(name))

    def set_status(self, text: str) -> None:
        t = str(text or "").strip()
        from PyQt6.QtCore import QCoreApplication
        for pre in ("Status:", QCoreApplication.translate("PlateSolver", "Status:")):
            if pre and t.startswith(pre):
                t = t[len(pre):].strip()
                break
        self.lbl_status.setText(t)

    def on_event(self, kind: str, p: dict) -> None:
        try:
            self._on_event(kind, p)
        except Exception as e:
            print(f"[PlateSolver] Watch it solve: {kind}: {type(e).__name__}: {e}")

    def _on_event(self, kind: str, p: dict) -> None:
        from setiastro.saspro.plate_solver import _fmt_dec_dms, _fmt_ra_hms
        if kind == "stars":
            if p.get("xy") is None:
                return
            self.canvas.set_stars(p["xy"], p.get("flux"))
            self.lbl_stage.setText(self.tr("Blind search: finding stars") if p.get("blind")
                                   else self.tr("Finding stars"))
            self.lbl_detail.setText(self.tr("{0} stars found").format(int(p.get("n", 0))))
        elif kind == "quads":
            if p.get("quads") is not None:
                self.canvas.set_quads(p["quads"])
            self.lbl_stage.setText(self.tr("Blind search: looking up star patterns"))
            self.lbl_detail.setText(self.tr(
                "Index layer {0} of {1}, for fields {2} wide: {3} star patterns "
                "from this image against {4} in the index").format(
                    int(p.get("li", 0)), int(p.get("n_layers", 0)), p.get("fields", ""),
                    f"{int(p.get('n_quads', 0)):,}", f"{int(p.get('n_index', 0)):,}"))
        elif kind == "candidate":
            if p.get("cat_xy") is not None:
                self.canvas.set_catalogue(p["cat_xy"], bool(p.get("ok")))
            ok = bool(p.get("ok"))
            self.lbl_stage.setText(self.tr("Field found") if ok
                                   else self.tr("Blind search: checking candidate fields"))
            args = (int(p.get("vi", 0)), int(p.get("n_ver", 0)),
                    _fmt_ra_hms(p.get("ra", 0.0)), _fmt_dec_dms(p.get("dec", 0.0)),
                    f"{float(p.get('scale', 0.0)):.2f}",
                    int(p.get("n_match", 0)), int(p.get("n_stars", 0)))
            if p.get("flipped"):
                txt = self.tr("Candidate {0} of {1}: RA {2}, Dec {3}, {4}\u2033/px, "
                              "mirrored \u2014 {5} of {6} stars line up").format(*args)
            else:
                txt = self.tr("Candidate {0} of {1}: RA {2}, Dec {3}, {4}\u2033/px "
                              "\u2014 {5} of {6} stars line up").format(*args)
            self.lbl_detail.setText(txt)
        elif kind == "seed":
            self.canvas.set_catalogue(np.zeros((0, 2), np.float32), False)
            self.lbl_stage.setText(self.tr("Matching the catalogue"))
            args = (_fmt_ra_hms(p.get("ra", 0.0)), _fmt_dec_dms(p.get("dec", 0.0)),
                    f"{float(p.get('scale', 0.0)):.3f}")
            if p.get("from_blind"):
                self.lbl_detail.setText(self.tr(
                    "Refining the blind position: RA {0}, Dec {1}, {2}\u2033/px").format(*args))
            else:
                self.lbl_detail.setText(self.tr(
                    "Searching around RA {0}, Dec {1}, {2}\u2033/px").format(*args))
        elif kind == "attempt":
            if p.get("cat_xy") is not None:
                self.canvas.set_catalogue(p["cat_xy"], False)
            self.lbl_stage.setText(self.tr("Matching the catalogue"))
            args = (int(p.get("centre", 0)) + 1, int(p.get("n_centres", 0)),
                    f"{float(p.get('scale', 0.0)):.3f}", f"{int(p.get('n_cat', 0)):,}")
            if p.get("flip"):
                txt = self.tr("Search position {0} of {1}, {2}\u2033/px, mirrored: "
                              "{3} catalogue stars").format(*args)
            else:
                txt = self.tr("Search position {0} of {1}, {2}\u2033/px: "
                              "{3} catalogue stars").format(*args)
            self.lbl_detail.setText(txt)
        elif kind == "matched":
            if p.get("img_xy") is not None and p.get("cat_xy") is not None:
                self.canvas.set_pairs(p["img_xy"], p["cat_xy"])
            self.lbl_stage.setText(self.tr("Matched"))
            self.lbl_detail.setText(self.tr("{0} stars paired with the catalogue").format(
                int(p.get("n", 0))))
        elif kind == "refine":
            self.lbl_stage.setText(self.tr("Refining the fit"))
            self.lbl_detail.setText(self.tr("Fitting the solution to {0} star pairs").format(
                int(p.get("n", 0))))

    def finish(self, ok: bool, image, result) -> None:
        from astropy.io.fits import Header
        self._gen += 1
        gen = self._gen
        if not ok:
            stopped = result is None or str(result).strip().lower() == "cancelled"
            self.lbl_stage.setText(self.tr("Stopped") if stopped else self.tr("Not solved"))
            self.lbl_detail.setText(self.tr("The solve was stopped.") if stopped
                                    else str(result)[:400])
            return
        self.lbl_stage.setText(self.tr("Solved"))
        if not isinstance(result, Header):
            self.lbl_detail.setText("")
            return
        w, h = self.canvas.image_size()
        if image is not None:
            ih, iw = int(np.asarray(image).shape[0]), int(np.asarray(image).shape[1])
            if (iw, ih) != (w, h):
                try:
                    self.canvas.set_image(image)
                    w, h = iw, ih
                except Exception:
                    pass
        try:
            sky = sky_overlay(result, w, h)
        except Exception as e:
            print(f"[PlateSolver] Watch it solve: no grid: {type(e).__name__}: {e}")
            self.lbl_detail.setText("")
            return
        from setiastro.saspro.plate_solver import _fmt_dec_dms, _fmt_fov, _fmt_ra_hms
        self.canvas.set_sky(sky)
        self._legend_final()
        scale = sky.get("scale")
        self.lbl_detail.setText(self.tr(
            "Centre RA {0}, Dec {1} \u00b7 {2}\u2033/px \u00b7 field {3} \u00d7 {4}").format(
                _fmt_ra_hms(sky["ra"]), _fmt_dec_dms(sky["dec"]),
                (f"{scale:.3f}" if scale is not None and np.isfinite(scale) else "?"),
                _fmt_fov(sky["fov"][0]), _fmt_fov(sky["fov"][1])))
        self._start_chart(gen)
        if image is None:
            return
        self.lbl_status.setText(self.tr("Checking every catalogue star in the field\u2026"))
        worker = _CheckWorker(gen, image, result.copy())
        worker.done.connect(self._on_check_done)
        _RUNNING.add(worker)
        worker.finished.connect(lambda wk=worker: (_RUNNING.discard(wk), wk.deleteLater()))
        worker.start()

    def _start_chart(self, gen: int) -> None:
        """The sky chart layers over the solved frame: the ones picked for
        image views (Settings > WCS + Chart Overlay > Layers), none when all
        are off. Their catalogues load on a worker; the chart appears when
        they are in."""
        try:
            from setiastro.saspro import skychart_engine as sce
            cfg = sce.wcs_overlay_config(QSettings())
        except Exception as e:
            print(f"[PlateSolver] Watch it solve: sky chart not drawn: "
                  f"{type(e).__name__}: {e}")
            return
        if not any(cfg["layers"].values()):
            return
        worker = _ChartDataWorker(gen, cfg)
        worker.done.connect(self._on_chart_data)
        _RUNNING.add(worker)
        worker.finished.connect(lambda wk=worker: (_RUNNING.discard(wk), wk.deleteLater()))
        worker.start()

    def _on_chart_data(self, gen: int, res) -> None:
        try:
            from PyQt6 import sip
            if sip.isdeleted(self):
                return
        except Exception:
            return
        if gen != self._gen:
            return                                  # a newer solve took over
        if isinstance(res, str):
            print(f"[PlateSolver] Watch it solve: sky chart not drawn: {res}")
            return
        cfg, data = res
        self.canvas.set_chart(cfg, data)

    def _on_check_done(self, gen: int, res) -> None:
        try:
            from PyQt6 import sip
            if sip.isdeleted(self):
                return
        except Exception:
            return
        if gen != self._gen:
            return                                  # a newer solve took over
        if isinstance(res, str):
            self.lbl_status.setText(self.tr("Could not check the catalogue stars: {0}").format(res))
            return
        cls = res["cls"]
        n = int(len(cls))
        near, far = int((cls == 0).sum()), int((cls == 1).sum())
        miss = int((cls == 2).sum())
        self.canvas.set_final(res["xy"], cls)
        self.lbl_status.setText(self.tr(
            "{0} of {1} catalogue stars found: {2} within 3 px, {3} within 8 px, "
            "{4} not found").format(near + far, n, near, far, miss))
