# saspro/tiled_canvas.py
# SetiAstro Suite Pro  ·  Franklin Marek  ·  www.setiastro.com
#
# Drop-in replacement for ViewportImageCanvas that caches rasterized tiles so
# pan and zoom are pure blits instead of per-frame re-rasterization.
#
# Model (CPU-only; no GPU/QRhi):
#   * The image is a fixed grid of source-space tiles (TILE_DIM px each). Each
#     visible tile is rasterized ONCE at source resolution -- crop -> LUT/mask
#     -> uint8 RGB QImage -> QPixmap -- via owner._render_source_tile(), and
#     cached. paintEvent blits the tiles that intersect the exposed rect,
#     letting QPainter scale each cached tile to the current zoom.
#   * Because tiles are cached at SOURCE resolution, changing zoom does not
#     rebuild them: the same pixmaps are drawn at a different dest rect. Panning
#     likewise reuses tiles. Rasterization happens only on first sight of a tile
#     or when the LUT changes (invalidate()).
#   * A small whole-image proxy (downscaled from owner._pm_src, <= PROXY_MAX on
#     the long edge) is drawn first as a backdrop, so not-yet-built tiles show an
#     approximate image rather than a gap, and a far zoom-out can skip building
#     every tile.
#   * Each tile is rasterized with an APRON of up to TILE_APRON pixels of the
#     neighbouring image (tile_raster_rect) and drawn clipped to its own cell.
#     Smooth zoom scales every tile on its own, and bilinear sampling clamps
#     at the pixmap edge: without the apron each tile boundary showed as a
#     seam (up to 19/255 off a whole-image draw, nothing elsewhere).
#   * Tiles are LRU-evicted once the cache exceeds CACHE_BUDGET_BYTES.
#   * Zoomed out, tiles come from a coarser MIP LEVEL: at level L a tile covers
#     TILE_DIM * 2**L source px and is rasterized at ~TILE_DIM px, chosen so a
#     tile pixel is never smaller than a screen pixel. Without this a fit-to-
#     window view of a 12k-wide frame needs every one of ~1600 source-res tiles
#     (~400 MB, over budget), so each paint evicted what the next one needed
#     and every repaint re-rasterized the whole frame -- seconds per paint, on
#     every view switch, dock collapse or menu close.
#
# Owner contract (ImageSubWindow):
#   owner.scale                      -> float, current zoom (widget = src*scale)
#   owner._render_source_tile(sx,sy,sw,sh) -> QImage|None
#           Source-resolution RGB of that source rect with the display LUT and
#           mask overlay applied. NO geometric scaling (the canvas scales on
#           blit). Runs on the GUI thread in Stage 1.
#   owner._pm_src                    -> QPixmap|None, the capped full pixmap
#           _render() already maintains; used only to build the proxy.
#
# Stage 1: synchronous tile fill (still far cheaper than re-rasterizing every
# frame). The _get_tile miss path is the single seam where a QThreadPool fill
# (Stage 2) drops in later.

from __future__ import annotations

import math
from collections import OrderedDict

from PyQt6.QtCore import Qt, QRectF
from PyQt6.QtGui import QPainter, QPixmap

from setiastro.saspro.imageops.viewport_canvas import ViewportImageCanvas

TILE_DIM = 256                     # source px per tile (grid cell)
PROXY_MAX = 2048                   # long-edge cap of the backdrop proxy
CACHE_BUDGET_BYTES = 256 * 1024 * 1024   # ~256 MB of cached tiles
TILE_APRON = 2                     # tile px of neighbouring image around each tile


# ---- pure geometry / budget helpers (no Qt; unit-tested) ------------------ #
def visible_tile_range(vx, vy, vw, vh, scale, tile_dim, src_w, src_h):
    """Inclusive (tx0, ty0, tx1, ty1) tile indices covering the widget-space
    rect (vx, vy, vw, vh) at `scale`, clamped to the image. Returns None if the
    rect maps outside the image or inputs are degenerate."""
    if scale <= 0 or src_w <= 0 or src_h <= 0 or vw <= 0 or vh <= 0:
        return None
    sx0 = int((vx) / scale)
    sy0 = int((vy) / scale)
    sx1 = int((vx + vw) / scale) + 1
    sy1 = int((vy + vh) / scale) + 1
    sx0 = max(0, min(sx0, src_w - 1))
    sy0 = max(0, min(sy0, src_h - 1))
    sx1 = max(0, min(sx1, src_w))
    sy1 = max(0, min(sy1, src_h))
    if sx1 <= sx0 or sy1 <= sy0:
        return None
    return (sx0 // tile_dim, sy0 // tile_dim,
            (sx1 - 1) // tile_dim, (sy1 - 1) // tile_dim)


def tile_source_rect(tx, ty, tile_dim, src_w, src_h):
    """Source rect (sx, sy, sw, sh) of tile (tx, ty), clamped at right/bottom
    edges. Returns None if the tile is entirely outside the image."""
    sx = tx * tile_dim
    sy = ty * tile_dim
    if sx >= src_w or sy >= src_h or sx < 0 or sy < 0:
        return None
    sw = min(tile_dim, src_w - sx)
    sh = min(tile_dim, src_h - sy)
    if sw <= 0 or sh <= 0:
        return None
    return (sx, sy, sw, sh)


def mip_level_for_scale(scale, tile_dim, src_w, src_h):
    """Coarsest level whose tiles still carry at least one pixel per screen
    pixel: L = floor(log2(1/scale)), 0 when zoomed to 1:1 or closer, and
    never past the level where one tile already spans the whole image."""
    if scale <= 0 or scale >= 1.0:
        return 0
    level = int(math.floor(math.log2(1.0 / scale) + 1e-9))
    longest = max(1, int(src_w), int(src_h))
    cap = 0
    while (tile_dim << cap) < longest:
        cap += 1
    return max(0, min(level, cap))


def level_tile_out_size(sw, sh, level):
    """Rasterized size of a level-`level` tile whose source extent is sw x sh."""
    f = 1 << int(level)
    return max(1, -(-int(sw) // f)), max(1, -(-int(sh) // f))


def tile_raster_rect(tx, ty, level, tile_dim, src_w, src_h, apron=TILE_APRON):
    """What to rasterize for tile (tx, ty) at `level`: (sx, sy, sw, sh, out_w,
    out_h), its source rect grown by up to `apron` level pixels of the
    neighbouring image on each side (never past the image), out_w/out_h None
    at level 0. None if the tile is outside the image.

    The canvas draws the whole result over the source extent it covers and
    clips to the tile's own cell, so bilinear sampling at the cell edge reads
    real neighbours instead of clamping. The apron is whole level pixels
    (2**level source px each), so an interior tile keeps exactly 2**level
    source px per pixel and stays on its neighbours' grid. Both the canvas
    and the owner's batch prefetch build tiles from this, so keys match."""
    core = tile_source_rect(tx, ty, tile_dim << level, src_w, src_h)
    if core is None:
        return None
    sx, sy, sw, sh = core
    f = 1 << max(0, int(level))
    step = max(0, int(apron)) * f
    pl = min(step, (sx // f) * f)
    pt = min(step, (sy // f) * f)
    pr = min(step, ((src_w - sx - sw) // f) * f)
    pb = min(step, ((src_h - sy - sh) // f) * f)
    rx, ry = sx - pl, sy - pt
    rw, rh = sw + pl + pr, sh + pt + pb
    if level <= 0:
        return (rx, ry, rw, rh, None, None)
    ow, oh = level_tile_out_size(rw, rh, level)
    return (rx, ry, rw, rh, ow, oh)


def evict_to_budget(od: "OrderedDict", budget_bytes: int, bytes_of):
    """Pop oldest entries from an insertion-ordered dict until the summed
    bytes_of(value) is within budget. Returns the number evicted. Assumes the
    most-recently-used items were moved to the end (move_to_end on hit)."""
    total = sum(bytes_of(v) for v in od.values())
    evicted = 0
    while total > budget_bytes and len(od) > 1:
        _key, val = od.popitem(last=False)   # oldest
        total -= bytes_of(val)
        evicted += 1
    return evicted


class TiledImageCanvas(ViewportImageCanvas):
    # Subclass of ViewportImageCanvas so every isinstance(self.label,
    # ViewportImageCanvas) check in subwindow.py keeps matching. The base
    # __init__ sets _owner, _full_w/_full_h, _override_pm and WA_OpaquePaintEvent;
    # we override request_full_size/pixmap/clear/paintEvent below.
    def __init__(self, owner, *args, **kwargs):
        super().__init__(owner, *args, **kwargs)
        self._src_w = 0
        self._src_h = 0
        self._tiles: "OrderedDict[tuple, QPixmap]" = OrderedDict()
        self._tile_bytes = 0                     # running total of _tiles
        self._proxy = None                       # QPixmap backdrop (small)
        self._proxy_dirty = True
        self._interacting = False                # fast filter during gestures

    # -- sizing / lifecycle ------------------------------------------------- #
    def request_full_size(self, w: int, h: int, src_w: int, src_h: int):
        """Set the full (scaled) widget size and the source dimensions, then
        repaint. Clears any layer-preview override. Tiles are scale-independent,
        so a pure zoom (same src, new full size) keeps the whole cache."""
        w = max(1, int(w)); h = max(1, int(h))
        src_w = max(1, int(src_w)); src_h = max(1, int(src_h))
        self._override_pm = None
        if (src_w, src_h) != (self._src_w, self._src_h):
            # A different image/source: the tile grid changes meaning -> reset.
            self._src_w, self._src_h = src_w, src_h
            self._drop_tiles()
            self._proxy = None
            self._proxy_dirty = True
        if (w, h) != (self._full_w, self._full_h):
            self._full_w, self._full_h = w, h
            self.setFixedSize(w, h)
        self.update()

    def full_size(self):
        return self._full_w, self._full_h

    def invalidate(self):
        """LUT/data changed: drop cached tiles and the proxy so they rebuild
        with the new mapping. Call this where _render used to rebuild _pm_src."""
        self._drop_tiles()
        self._proxy = None
        self._proxy_dirty = True
        self.update()

    def set_interacting(self, on: bool):
        """During an active pan/zoom gesture, prefer the fast (nearest) filter;
        on settle, allow smooth downscaling."""
        self._interacting = bool(on)

    # -- drop-in QLabel surface --------------------------------------------- #
    def setPixmap(self, pm):                              # type: ignore[override]
        self._override_pm = pm if (pm is not None and not pm.isNull()) else None
        self.update()

    def pixmap(self):                                    # type: ignore[override]
        # Whole-image proxy is a fine thumbnail for drag consumers.
        return self._proxy

    def clear(self):                                     # type: ignore[override]
        self._override_pm = None
        self._drop_tiles()
        self._proxy = None
        self._proxy_dirty = True
        self._full_w = self._full_h = 1
        self._src_w = self._src_h = 0
        self.setFixedSize(1, 1)
        self.update()

    # -- tile / proxy management ------------------------------------------- #
    def _drop_tiles(self):
        self._tiles.clear()
        self._tile_bytes = 0

    def _evict(self):
        # Running total, not a re-sum: summing every cached pixmap on every
        # miss made a full-frame fill quadratic in the tile count.
        while self._tile_bytes > CACHE_BUDGET_BYTES and len(self._tiles) > 1:
            _key, old = self._tiles.popitem(last=False)   # oldest
            self._tile_bytes -= self._pm_bytes(old)
        if not self._tiles:
            self._tile_bytes = 0

    @staticmethod
    def _pm_bytes(pm) -> int:
        try:
            return pm.width() * pm.height() * (pm.depth() // 8 or 4)
        except Exception:
            return 0

    def _ensure_proxy(self):
        if self._proxy is not None and not self._proxy_dirty:
            return
        self._proxy = None
        self._proxy_dirty = False
        base = getattr(self._owner, "_pm_src", None)
        if base is None or base.isNull():
            return
        long_edge = max(base.width(), base.height())
        if long_edge <= PROXY_MAX:
            self._proxy = base
        else:
            f = PROXY_MAX / float(long_edge)
            self._proxy = base.scaled(
                max(1, int(base.width() * f)), max(1, int(base.height() * f)),
                Qt.AspectRatioMode.IgnoreAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )

    def _get_tile(self, level, tx, ty):
        key = (level, tx, ty)
        pm = self._tiles.get(key)
        if pm is not None:
            self._tiles.move_to_end(key)         # LRU touch
            return pm
        job = tile_raster_rect(tx, ty, level, TILE_DIM, self._src_w, self._src_h)
        if job is None:
            return None
        rect, (ow, oh) = job[:4], job[4:]
        # Stage 2 seam: dispatch this to a QThreadPool and return None until the
        # finished tile lands (proxy covers it meanwhile). Stage 1 fills inline.
        qimg = None
        try:
            if ow is None:
                qimg = self._owner._render_source_tile(*rect)
            else:
                try:
                    qimg = self._owner._render_source_tile(*rect, out_w=ow, out_h=oh)
                except TypeError:
                    # an owner that only renders at source resolution
                    qimg = self._owner._render_source_tile(*rect)
                    if qimg is not None and not qimg.isNull():
                        qimg = qimg.scaled(
                            ow, oh, Qt.AspectRatioMode.IgnoreAspectRatio,
                            Qt.TransformationMode.SmoothTransformation)
        except Exception:
            qimg = None
        if qimg is None or qimg.isNull():
            return None
        pm = QPixmap.fromImage(qimg)
        self._tiles[key] = pm
        self._tile_bytes += self._pm_bytes(pm)
        self._evict()
        return pm

    # -- painting ----------------------------------------------------------- #
    def paintEvent(self, ev):
        p = QPainter(self)
        try:
            if self._override_pm is not None:
                p.drawPixmap(0, 0, self._override_pm)
                return

            scale = float(getattr(self._owner, "scale", 1.0) or 1.0)
            if scale <= 0 or self._src_w <= 0 or self._src_h <= 0:
                return

            rect = ev.rect().intersected(self.rect())
            if rect.isEmpty():
                return

            # "Smooth zoom final redraw", and nothing else, decides this.
            #
            # This canvas paints itself, so _present_scaled returns before
            # its own _smooth_zoom branch is ever reached -- reading the
            # owner's flag here is what makes the setting mean anything
            # while the viewport canvas is on, and it is on by default.
            #
            # There used to be an unconditional `and scale < 1.0` here, so
            # zooming IN stayed nearest however the setting was set. That is
            # the direction where the difference is obvious, and the
            # whole-pixmap path this replaced smoothed at any scale -- which
            # is why the checkbox appeared to work only with the WCS grid
            # up, the one case still routed through that path. Crisp pixels
            # on zoom-in is what switching the setting OFF is for.
            #
            # _interacting is the "after zoom" half: fast while the wheel is
            # still turning or a pan is being dragged, smooth once it stops.
            # The owner drives it from _request_zoom_redraw /
            # _apply_zoom_redraw and from the pan press/release.
            smooth = (bool(getattr(self._owner, "_smooth_zoom", False))
                      and not self._interacting)
            p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, smooth)

            # Backdrop proxy: approximate image under any not-yet-built tile.
            self._ensure_proxy()
            if self._proxy is not None:
                p.drawPixmap(
                    QRectF(0.0, 0.0, float(self._full_w), float(self._full_h)),
                    self._proxy,
                    QRectF(0.0, 0.0, float(self._proxy.width()), float(self._proxy.height())),
                )

            level = mip_level_for_scale(scale, TILE_DIM, self._src_w, self._src_h)
            dim = TILE_DIM << level              # source px per tile at this level
            rng = visible_tile_range(
                rect.x(), rect.y(), rect.width(), rect.height(),
                scale, dim, self._src_w, self._src_h,
            )
            if rng is None:
                return
            tx0, ty0, tx1, ty1 = rng
            for ty in range(ty0, ty1 + 1):
                for tx in range(tx0, tx1 + 1):
                    pm = self._get_tile(level, tx, ty)
                    if pm is None:
                        continue          #sasproxy shows through
                    src = tile_source_rect(tx, ty, dim, self._src_w, self._src_h)
                    job = tile_raster_rect(tx, ty, level, TILE_DIM,
                                           self._src_w, self._src_h)
                    if src is None or job is None:
                        continue
                    # Clip to the tile's own cell, then draw the whole
                    # pixmap, apron included, over the source extent it was
                    # rasterized from (a coarse-level pixmap is smaller than
                    # the area it stands for). Neighbouring cells share their
                    # edge coordinate exactly, so the clips meet with no gap.
                    p.setClipRect(QRectF(src[0] * scale, src[1] * scale,
                                         src[2] * scale, src[3] * scale))
                    p.drawPixmap(
                        QRectF(job[0] * scale, job[1] * scale,
                               job[2] * scale, job[3] * scale),
                        pm,
                        QRectF(0.0, 0.0, float(pm.width()), float(pm.height())),
                    )
            p.setClipping(False)
            overlay = getattr(self._owner, "_paint_wcs_overlay", None)
            if overlay is not None:
                overlay(p, rect)              # the RA/Dec grid and chart layers
        finally:
            p.end()