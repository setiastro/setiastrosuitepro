# src/setiastro/saspro/sep_tiled.py
# SetiAstro Suite Pro  ·  Franklin Marek  ·  www.setiastro.com
"""
SEP extraction helpers that keep its two hidden costs off the hot path.

1. sep.extract's cost grows faster than linearly with the objects one call
   finds (3124x2088 frame, 1M stack: 1000 objects 115 ms, 2000 280 ms, 4000
   885 ms, 8000 2944 ms), and on Windows that per-call overhead also contends
   ACROSS processes: stacking's ~3000-object previews ran ~1 s per frame and
   topped out at ~5 frames/s whether 18 or 36 workers ran them. extract_strips
   runs it on overlapping horizontal strips (410 ms at 4000, 797 ms at 8000;
   ~21 frames/s on 36 workers) and keeps each object only in the strip that
   owns its centroid. Below ~2000 objects one call is as fast or faster, so
   extract_auto() only strips a dense field.

   Equivalence, measured: on ordinary fields the strip catalogue matches the
   single call object for object, and its shape scatter (88 objects >0.1% of
   2967) is SEP's own -- the same call run twice scatters 94. In a dense
   cluster sitting on a cut, SEP's deblending is itself unstable (two
   identical calls: median ecc 0.2515 vs 0.2463) and the strip results fall
   inside that spread; the object count matched exactly from a 64 px margin
   up, where a 32 px margin was off by 1-2 of ~430.

2. The pixel stack (set_extract_pixstack) is allocated on every call, and it
   is one PROCESS-GLOBAL value that other SASpro tools rely on. Lowering it
   under a tool running in another GUI thread would make that tool overflow,
   so ensure_pixstack() only ever raises it. A strip's stack is sized to the
   strip, which cannot overflow.

Import-light (numpy only; sep is passed in), so worker processes stay cheap.
"""
from __future__ import annotations

import numpy as np


def ensure_pixstack(sep, n: int) -> None:
    """Raise SEP's process-global pixel stack to at least n. Never lowers."""
    try:
        if int(sep.get_extract_pixstack()) < int(n):
            sep.set_extract_pixstack(int(n))
    except Exception:
        pass


def fit_pixstack_in_worker(sep, n_pixels: int) -> None:
    """In a spawned worker process: size the pixel stack to the image.

    An image of n pixels cannot put more than n of them over the threshold, so
    this never overflows where a larger stack would not, and the catalogue is
    the same. At the 20 million many modules set on import, every extract call
    fills 700 MB (0.2 s) first, once per registration worker at the same time.
    Lowering is safe here and only here: a worker does one frame at a time.
    Does nothing in the main process, where other tools share the value."""
    try:
        import multiprocessing
        if multiprocessing.parent_process() is None:
            return
        n = max(PIXSTACK_FIRST, min(int(n_pixels), 20_000_000))
        if int(sep.get_extract_pixstack()) != n:
            sep.set_extract_pixstack(n)
    except Exception:
        pass


def pixstack_full(e: BaseException) -> bool:
    m = str(e)
    return "pixel buffer full" in m or "set_extract_pixstack" in m


# First-try pixel stack. Big enough for any ordinary frame; an overflow is
# an error, never a silent truncation, so it is retried at full size.
PIXSTACK_FIRST = 1_000_000

# Above this many pixels over threshold, strips win (~2000+ objects).
STRIP_MIN_ABOVE = 50_000


def extract_small_first(sep, sub: np.ndarray, *args, **kw):
    """sep.extract with the stack raised to a small size first and, only on
    overflow, to the whole image -- which cannot overflow. Same catalogue as
    an unlimited stack; never lowers a stack someone else raised."""
    ensure_pixstack(sep, min(PIXSTACK_FIRST, int(sub.size)))
    try:
        return sep.extract(sub, *args, **kw)
    except Exception as e:
        if not pixstack_full(e):
            raise
    ensure_pixstack(sep, int(sub.size))
    return sep.extract(sub, *args, **kw)


def extract_auto(sep, sub: np.ndarray, thresh, *, err=None, **kw):
    """One call for a sparse field, strips for a dense one (see module doc).
    ``thresh`` is relative to ``err`` when err is given, as in sep.extract."""
    level = float(thresh) * (float(err) if np.isscalar(err) and err is not None else 1.0)
    dense = (np.isscalar(err) or err is None) and         int(np.count_nonzero(sub > level)) > STRIP_MIN_ABOVE
    # Strips only pay off with a strip-sized stack. In the GUI process some
    # tool has usually raised it to 20M already, and since it is never
    # lowered, every strip would drag that whole allocation; there one call
    # costs exactly what it always did. Fresh worker processes start at
    # SEP's 300k, which is where the measurement phase runs.
    strip_px = 4 * (256 + 2 * 64) * int(sub.shape[1] if sub.ndim > 1 else 1)
    try:
        small_stack = int(sep.get_extract_pixstack()) <= strip_px
    except Exception:
        small_stack = False
    if dense and small_stack:
        return extract_strips(sep, sub, thresh, err=err, **kw)
    return extract_small_first(sep, sub, thresh, err=err, **kw)


# Catalog fields measured in rows, shifted back to full-image coordinates.
_ROW_FIELDS = ("y", "ymin", "ymax", "ypeak", "ycpeak")
# Per-pixel inputs that must be cut along with the image.
_ROW_KWARGS = ("err", "var", "mask")


def extract_strips(sep, sub: np.ndarray, thresh, *, core: int = 256,
                   margin: int = 64, edge_tol: int = 2, progress=None, **kw):
    """
    sep.extract(sub, thresh, **kw) over horizontal strips, merged.

    ``sub`` is the background-SUBTRACTED image (subtract the full-frame
    background first, so every strip sees exactly the same pixels the single
    call would). Each strip is ``core`` rows plus ``margin`` above and below.
    An object is kept by the strip whose core holds its centroid.

    Equivalence with one full-frame call rests on every kept object being
    whole in its strip. A strip whose cut edge is touched (within
    ``edge_tol`` rows, which covers the 3x3 detection filter) by an object
    that also reaches into its core is redone with twice the margin, until
    none does or the strip is the whole image. Big stars, halos and blends
    therefore cost a wider strip, never a truncated measurement.

    ``progress(rows_done, rows_total)``, if given, is called after each
    strip. sep.extract holds the GIL for a whole call, so this is where a GUI
    caller can process events (and cancel, by raising).
    """
    sub = np.ascontiguousarray(sub, dtype=np.float32)
    H = int(sub.shape[0])
    if H <= core + 2 * margin:
        ensure_pixstack(sep, sub.size)
        return sep.extract(sub, thresh, **kw)

    parts = []
    y0 = 0
    while y0 < H:
        y1 = min(H, y0 + core)
        m = int(margin)
        while True:
            a0 = max(0, y0 - m)
            a1 = min(H, y1 + m)
            strip = sub[a0:a1]
            skw = dict(kw)
            for k in _ROW_KWARGS:
                v = skw.get(k)
                if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == H:
                    skw[k] = np.ascontiguousarray(v[a0:a1])
            ensure_pixstack(sep, strip.size)
            cat = sep.extract(strip, thresh, **skw)
            if (a0 == 0 and a1 == H) or len(cat) == 0:
                break
            ymin = np.asarray(cat["ymin"]); ymax = np.asarray(cat["ymax"])
            touch = np.zeros(len(cat), dtype=bool)
            if a0 > 0:
                touch |= ymin <= edge_tol
            if a1 < H:
                touch |= ymax >= (a1 - a0 - 1 - edge_tol)
            reaches_core = (ymax >= (y0 - a0)) & (ymin < (y1 - a0))
            if not np.any(touch & reaches_core):
                break
            m *= 2
        if len(cat):
            cy = np.asarray(cat["y"]) + a0
            own = cat[(cy >= y0) & (cy < y1)].copy()
            if a0:
                for f in _ROW_FIELDS:
                    if f in own.dtype.names:
                        own[f] += a0
            parts.append(own)
        y0 = y1
        if progress is not None:
            progress(y0, H)

    if not parts:
        return cat[:0]
    return np.concatenate(parts)


# ─────────────────────────────────────────────────────────────────────────────
# 2-D tiles (optionally on a process pool)
# ─────────────────────────────────────────────────────────────────────────────
# One call's cost grows much faster than its pixels on stretched frames: NGC
# 4151 (7000x3937, sigma 3) took 90 s as one call and 8 s as 1024 px tiles
# (none over 1 s), and its 14000x7874 version 17 minutes as one call. Strips
# did not help there: galaxy halos and nebulosity cross every horizontal cut,
# so extract_strips' margin doubled toward the whole frame (102 s on 8
# processes). Tiles bound that: a tile whose owned object reaches its cut
# edge is redone with twice the overlap, but only up to max_pad; beyond that
# the object is kept as measured (only huge nebula / galaxy footprints get
# that far, and their exact shape does not matter to a star detector).
_XY_FIELDS = (("x", "xmin", "xmax", "xpeak", "xcpeak"), ("y", "ymin", "ymax", "ypeak", "ycpeak"))
_PIX_KWARGS = ("err", "var", "mask")


def _tile_job(tile, core, cut, open_sides, offset, thresh, edge_tol, final, kw):
    """One tile of extract_tiles; module level so a spawn pool can run it.

    core = (y0, y1, x0, x1) of the owned core inside the tile; cut = (top,
    bottom, left, right): True where that side is a cut, not the image edge;
    open_sides: True where the core reaches the image edge (ownership is then
    unbounded on that side); offset = (oy, ox) of the tile in the image.
    Returns (owned catalogue in image coordinates or None, needs_wider)."""
    import sep as _sep
    ensure_pixstack(_sep, int(tile.size))
    cat = _sep.extract(tile, thresh, **kw)
    if len(cat) == 0:
        return cat, False
    y0, y1, x0, x1 = core
    cy = np.asarray(cat["y"]); cx = np.asarray(cat["x"])
    lo_y = -np.inf if open_sides[0] else y0 - 0.5
    hi_y = np.inf if open_sides[1] else y1 - 0.5
    lo_x = -np.inf if open_sides[2] else x0 - 0.5
    hi_x = np.inf if open_sides[3] else x1 - 0.5
    own = (cy >= lo_y) & (cy < hi_y) & (cx >= lo_x) & (cx < hi_x)
    if not final and own.any():
        th, tw = tile.shape[:2]
        touch = np.zeros(len(cat), dtype=bool)
        if cut[0]:
            touch |= np.asarray(cat["ymin"]) <= edge_tol
        if cut[1]:
            touch |= np.asarray(cat["ymax"]) >= th - 1 - edge_tol
        if cut[2]:
            touch |= np.asarray(cat["xmin"]) <= edge_tol
        if cut[3]:
            touch |= np.asarray(cat["xmax"]) >= tw - 1 - edge_tol
        if np.any(touch & own):
            return None, True
    out = cat[own].copy()
    for axis, fields in enumerate(_XY_FIELDS):
        shift = offset[1] if axis == 0 else offset[0]
        for f in fields:
            if f in out.dtype.names:
                out[f] += shift
    return out, False


def extract_tiles(sep, sub: np.ndarray, thresh, *, tile: int = 1024, pad: int = 32,
                  max_pad: int = 256, edge_tol: int = 2, progress=None,
                  executor=None, **kw):
    """
    sep.extract(sub, thresh, **kw) over overlapping 2-D tiles, merged.

    ``sub`` is background-SUBTRACTED (subtract the full-frame background
    first, so every tile sees the same pixels one call would). Each object
    is kept by the tile whose core holds its centroid; a tile with an owned
    object touching a cut edge is redone with twice the overlap, up to
    ``max_pad``. Per-pixel ``err``/``var``/``mask`` are cut with the tiles.

    ``executor``: a concurrent.futures executor (a spawn process pool) to run
    the tiles in parallel; the caller owns it. Without one the tiles run here,
    one SEP call at a time. ``progress(tiles_done, tiles_total)`` is called
    as tiles finish (and every ~0.1 s while a pool works), so a GUI caller can
    repaint and cancel by raising.
    """
    sub = np.ascontiguousarray(sub, dtype=np.float32)
    H, W = int(sub.shape[0]), int(sub.shape[1])
    tile = max(64, int(tile))
    cores = [(y0, min(H, y0 + tile), x0, min(W, x0 + tile))
             for y0 in range(0, H, tile) for x0 in range(0, W, tile)]

    def _job_args(core, m):
        y0, y1, x0, x1 = core
        a0, a1, b0, b1 = max(0, y0 - m), min(H, y1 + m), max(0, x0 - m), min(W, x1 + m)
        t = np.ascontiguousarray(sub[a0:a1, b0:b1])
        jkw = dict(kw)
        for k in _PIX_KWARGS:
            v = jkw.get(k)
            if isinstance(v, np.ndarray) and v.shape[:2] == (H, W):
                jkw[k] = np.ascontiguousarray(v[a0:a1, b0:b1])
        whole = (a0 == 0 and a1 == H and b0 == 0 and b1 == W)
        final = whole or m >= max_pad
        return (t, (y0 - a0, y1 - a0, x0 - b0, x1 - b0), (a0 > 0, a1 < H, b0 > 0, b1 < W),
                (y0 == 0, y1 == H, x0 == 0, x1 == W), (a0, b0), thresh, edge_tol, final, jkw)

    parts = []
    empty = None
    done = 0
    total = len(cores)
    if executor is None:
        for core in cores:
            m = int(pad)
            while True:
                own, wider = _tile_job(*_job_args(core, m))
                if not wider:
                    break
                m *= 2
            if own is not None:
                if len(own):
                    parts.append(own)
                elif empty is None:
                    empty = own
            done += 1
            if progress is not None:
                progress(done, total)
    else:
        from concurrent.futures import wait, FIRST_COMPLETED
        pending = {}

        def _submit(core, m):
            pending[executor.submit(_tile_job, *_job_args(core, m))] = (core, m)

        for core in cores:
            _submit(core, int(pad))
        while pending:
            finished, _ = wait(list(pending), timeout=0.1, return_when=FIRST_COMPLETED)
            for f in finished:
                core, m = pending.pop(f)
                own, wider = f.result()
                if wider:
                    _submit(core, m * 2)
                    continue
                if own is not None:
                    if len(own):
                        parts.append(own)
                    elif empty is None:
                        empty = own
                done += 1
            if progress is not None:
                progress(done, total)
    if parts:
        return np.concatenate(parts)
    if empty is not None:
        return empty
    ensure_pixstack(sep, 1024)
    return sep.extract(np.zeros((16, 16), np.float32), 1e9)[:0]


# ─────────────────────────────────────────────────────────────────────────────
# Star-count waterfall
# ─────────────────────────────────────────────────────────────────────────────
# A detection threshold in sigmas means very different things on different
# data: 3 sigma on a rich Milky Way field is tens of thousands of objects
# (slow, mostly noise-level shapes), on a narrowband frame of a sparse field
# 7 sigma can be a dozen. Asking for a star COUNT instead and descending the
# threshold until it is met works on both. The background is measured once;
# only the extraction is repeated.
STAR_LADDER = ((100.0, 5), (50.0, 5), (25.0, 5), (12.0, 5), (7.0, 5),
               (5.0, 5), (4.0, 4), (3.0, 3))


def waterfall_extract(sep, data: np.ndarray, target: int, *, ladder=STAR_LADDER,
                      mask=None, fixed=None, keep=None, **kw):
    """
    Detect stars in ``data`` (2-D float32, NOT background-subtracted) at the
    highest threshold of ``ladder`` -- ((sigma, minarea), ...), descending --
    that finds at least ``target`` objects; the last rung if none does.

    ``fixed`` = a sigma: extract at that threshold only (its minarea from the
    ladder; the nearest rung above it when it isn't on the ladder), so
    catalogues from several frames are comparable. ``keep`` filters a
    catalogue (returns a bool array) before it is counted. ``mask`` (True =
    ignore) applies to the background and the extraction. Other keywords go
    to sep.extract (through extract_auto).

    Returns a dict: cat (the accepted catalogue, possibly empty), sigma (its
    threshold), rungs [(sigma, cat), ...] for every threshold tried, highest
    first, and rms (the global background RMS); None when SEP fails.
    """
    data = np.ascontiguousarray(data, dtype=np.float32)
    if mask is not None:
        mask = np.ascontiguousarray(mask, dtype=bool)
    try:
        bkg = sep.Background(data, mask=mask)
    except Exception:
        return None
    sub = np.ascontiguousarray(data - bkg.back())
    rms = float(getattr(bkg, "globalrms", np.nan))
    if not np.isfinite(rms) or rms <= 0:
        try:
            rms = float(np.nanmedian(np.asarray(bkg.rms(), dtype=np.float32)))
        except Exception:
            rms = np.nan
    if not np.isfinite(rms) or rms <= 0:
        rms = 1e-6

    rungs_in = [(float(s_), int(a_)) for s_, a_ in ladder]
    if fixed is not None:
        f = float(fixed)
        above = [r for r in rungs_in if r[0] >= f]
        area = (above[-1] if above else rungs_in[0])[1]
        rungs_in = [(f, area)]
    if mask is not None:
        kw["mask"] = mask

    tried = []
    for sig, area in rungs_in:
        try:
            cat = extract_auto(sep, sub, sig, err=rms, minarea=area, **kw)
        except Exception:
            # a pixel-stack overflow at a low rung on a huge field: keep what
            # the rungs above found and stop descending
            if tried:
                break
            return None
        if keep is not None and len(cat):
            cat = cat[np.asarray(keep(cat), dtype=bool)]
        tried.append((sig, cat))
        if len(cat) >= int(target):
            break
    if not tried:
        return None
    return {"cat": tried[-1][1], "sigma": tried[-1][0], "rungs": tried, "rms": rms}
