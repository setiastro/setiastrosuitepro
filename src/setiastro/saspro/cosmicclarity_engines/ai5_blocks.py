# src/setiastro/saspro/cosmicclarity_engines/ai5_blocks.py
# SetiAstro Suite Pro -- Cosmic Clarity 5 on an image too large for this computer's free memory.
#
# Copyright (c) 2026 Franklin Marek / SetiAstro
"""
An ordinary run holds the whole frame several times over: Sharpen's peak is about nine copies of it (the picture
before and after each network, the stitch, what the star and spike rules read). On a 199-megapixel colour mosaic one
copy is 2.2 GB, and a computer with 16 GB stopped with numpy's bare "Unable to allocate 2.22 GiB" (a user's report,
2027-01-01).

Where the free memory does not hold that, the frame is worked in large overlapping blocks instead, one after the
other, and only the image and the result are whole:

  - the numbers the run reads from the whole frame (linear or stretched, the minimum, the medians, the channels'
    backgrounds, the noise, the spike angles) are measured on the whole frame first and given to every block, so each
    block is stretched as the frame would be;
  - the blocks are cut on the frame's own tile grid, so the network is given the same tiles, and far enough outside
    the part that is kept for the tiles at a block's own edge, and for a spike that begins in the next block, not to
    matter;
  - neighbouring blocks are faded into each other over FEATHER px, which changes nothing where they agree.

An image that fits is never worked this way: nothing about its run changes.
"""
from __future__ import annotations

import gc
import math
import re
import sys

import numpy as np

# Peak of an ordinary run in copies of the image as 3-channel float32, measured 2027-01-01 on a 43.5-megapixel colour
# frame (Sharpen with Correct 9.3, without its star colour step, which cuts itself down when memory is short; Denoise
# 7.3 with its fixed part).
COPIES = {"sharpen": 9.5, "denoise": 7.5}
BLOCK_COPIES = {"sharpen": 8.5, "denoise": 7.5}     # ... and of one block, in copies of the block
RESERVE = 1.0 * 1024 ** 3          # the network's own working memory in RAM, and a little for everything else
NET_COMMIT = 2.0 * 1024 ** 3       # what PyTorch claims from Windows beyond RESERVE when it first uses the graphics card
                                   # (measured: 2.8 - 3.1 GB with RESERVE): promised memory, hardly any of it RAM, which
                                   # counts where little is left to promise
MIN_PIXELS = 16e6                  # below this an ordinary run is always tried first
CELL = 2048                        # Sharpen: blocks end on the star colour rule's own cells (ai5_star_colour.BLOCK)
SH_MARGIN = 1024                   # ... and reach this far past the part that is kept: two tiles (two networks), and a
                                   # spike is followed for 600 px
DN_PAD = 160                       # Denoise: beyond the last whole tile (its 32 px low-pass)
FEATHER = 64
CORE_MIN, CORE_MAX = 2048, 10240
FREE_OVERRIDE = None               # bytes, for tests only


class NotEnoughMemory(MemoryError):
    """The message is for the user."""


def _ram_left():
    """Free physical memory in bytes, or None when it cannot be read."""
    try:
        import psutil
        return int(psutil.virtual_memory().available)
    except Exception:
        st = _windows_status()
        return int(st.ullAvailPhys) if st else None


def _windows_status():
    if sys.platform != "win32":
        return None
    try:
        import ctypes

        class _Status(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + [
                (n, ctypes.c_ulonglong) for n in ("ullTotalPhys", "ullAvailPhys", "ullTotalPageFile", "ullAvailPageFile",
                                                  "ullTotalVirtual", "ullAvailVirtual", "ullAvailExtendedVirtual")]
        st = _Status()
        st.dwLength = ctypes.sizeof(st)
        return st if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)) else None
    except Exception:
        return None


def _commit_left():
    """What Windows still promises this process (RAM and page file together), or None on other systems. An allocation
    past it is refused, however much of the promised memory is really used."""
    st = _windows_status()
    return int(st.ullAvailPageFile) if st else None


def _card_in_use():
    """True when this process has used the graphics card: NET_COMMIT is already taken then."""
    torch = sys.modules.get("torch")
    try:
        return bool(torch is not None and torch.cuda.is_initialized())
    except Exception:
        return False


def free_memory():
    """Bytes a run can still use: the free physical memory, or what Windows still promises when that is less.
    None = cannot be read."""
    if FREE_OVERRIDE is not None:
        return int(FREE_OVERRIDE)
    ram, promised = _ram_left(), _commit_left()
    if promised is not None and not _card_in_use():
        promised = max(0, int(promised - NET_COMMIT))
    vals = [v for v in (ram, promised) if v is not None]
    return min(vals) if vals else None


def copy_bytes(shape):
    """One copy of the image as the engine holds it (3 channels, float32)."""
    return int(shape[0]) * int(shape[1]) * 12


def needed(kind, shape):
    return int(COPIES[kind] * copy_bytes(shape) + RESERVE)


def wanted(kind, shape):
    """True when an ordinary run of this image would not fit in the free memory."""
    if kind not in COPIES or shape[0] * shape[1] < MIN_PIXELS:
        return False
    free = free_memory()
    return free is not None and needed(kind, shape) > free


def message(shape, need=None):
    """What the user reads when even the blocks do not fit."""
    free = free_memory()
    mp = shape[0] * shape[1] / 1e6
    return (f"Not enough memory (RAM) for this image: {shape[1]} x {shape[0]} px, {mp:.0f} megapixels"
            + (f". This step needs about {need / 2 ** 30:.0f} GB free" if need else "")
            + (f"; {free / 2 ** 30:.1f} GB is free now" if free is not None else "")
            + ". Close other images and programs, or crop or resample the image to a smaller size, and run it again.")


def is_memory_error(e):
    """True for an allocation in the computer's own memory (RAM) that was refused, whoever asked for it."""
    if isinstance(e, MemoryError):
        return True
    s = str(e).lower()
    # Windows takes the graphics card's memory out of what it has promised the program in all. Where that runs out, an
    # allocation on a card with room to spare is refused ("Tried to allocate 18.00 MiB. GPU 0 has a total capacity of
    # 8.00 GiB of which 6.30 GiB is free").
    m = re.search(r"cuda out of memory\. tried to allocate ([\d.]+) ([kmg])ib.*? of which ([\d.]+) ([kmg])ib is free", s, re.S)
    if m:
        unit = {"k": 1.0, "m": 1024.0, "g": 1024.0 ** 2}
        tried, left = float(m[1]) * unit[m[2]], float(m[3]) * unit[m[4]]
        return left > 2.0 * tried + 512 * 1024
    return ("defaultcpuallocator" in s and "memory" in s) or ("insufficient memory" in s and "opencv" in s)


# --------------------------------------------------------------------------------------- the whole frame's numbers
class Frame:
    """What a block is told about the frame it was cut from (run_model's `frame`)."""
    linear = False
    fill = None            # per channel: what a no-data pixel (0.0 in every channel) takes, or None
    k = None               # the channels' background factors (_eq_backgrounds), or None
    stretch = None         # (minimum, medians, used medians)
    spikes = None          # ai5_spikes.measure_frame
    dark = None            # ai5_cores: the medians of its darker stretch
    at = None              # Sharpen: (row, column of the block in the frame, the frame's height, width)
    cells = None           # Sharpen: what the star colour rule works on, [(y0, y1, x0, x1)] in the block
    border = None          # the medians of what the first network is given: the border round its tiles
    rows = cols = None     # Denoise: the tile starts of this block

    def for_block(self, rows=None, cols=None, at=None, cells=None):
        f = Frame()
        f.__dict__.update(self.__dict__)
        f.rows, f.cols, f.at, f.cells, f._first = rows, cols, at, cells, None
        return f

    def bordered(self, s, size):
        """add_border with the frame's medians. For a second network they have moved by what the first one did to the
        block's own."""
        from setiastro.saspro.cosmicclarity_engines._fastops import channel_medians, pad_constant
        m = channel_medians(s).astype(np.float64)
        if self._first is None:
            self._first = m
        return pad_constant(s, size, [float(np.float32(v)) for v in np.asarray(self.border) + (m - self._first)])

    _first = None

    def fill_nodata(self, x):
        """As _fill_nodata, with the frame's decision and its values."""
        if self.fill is None:
            return x, None
        nd = (x == 0.0).all(axis=-1)
        if not nd.any():
            return x, None
        y = np.array(x, np.float32)
        for c in range(3):
            y[..., c][nd] = self.fill[c]
        return y, nd


def measure(kind, a, equalize, spikes, linear_below, nodata_on=True):
    """The numbers run_model reads from a whole frame, channel by channel (never more than about one copy of it).
    The same values, in the same steps, as the ordinary run."""
    from setiastro.saspro.cosmicclarity_engines._fastops import clip01, median_above_min
    from setiastro.saspro.cosmicclarity_engines._stretch_guard import nodata_mask, stretch_median
    from setiastro.saspro.cosmicclarity_engines import ai5_cores
    f = Frame()
    mono = a.ndim == 2 or a.shape[2] == 1
    x = clip01(a.reshape(a.shape[0], a.shape[1], 1) if mono else a[..., :3])
    n = x.shape[2]
    nd = nodata_mask(x) if nodata_on else None
    fill = [float(np.median(x[..., c][~nd])) for c in range(n)] if nd is not None else None

    def chan(c):
        v = np.array(x[..., c], np.float32, order="C")
        if nd is not None:
            v[nd] = fill[c]
        return v
    if nd is None:
        f.linear = median_above_min(x) < linear_below
    else:
        y = np.stack([chan(c) for c in range(n)], -1)
        f.linear = median_above_min(y) < linear_below
        del y
        f.fill = fill * (3 if mono else 1)
    if f.linear:
        k = None
        if equalize and not mono:
            med = np.array([np.median(chan(c), overwrite_input=True) for c in range(n)]).astype(np.float64)
            ref = float(med.max())
            if ref < 0.5 and ref - float(med.min()) > 1e-6:
                k = ((1.0 - ref) / (1.0 - med)).astype(np.float32)
        f.k = k

        def even(c):
            v = chan(c)
            return v if k is None else 1.0 - (1.0 - v) * k[c]
        mn = min(float(even(c).min()) for c in range(n))
        meds, used, dark = [], [], []
        for c in range(n):
            v = even(c)
            v -= mn
            m = float(np.median(v))
            meds.append(m)
            used.append(stretch_median(v, m, 0.25) if m != 0 else m)
            dark.append(m and stretch_median(v, m, ai5_cores.SKY))
            del v
        t = 3 if mono else 1
        f.stretch, f.dark = (mn, meds * t, used * t), dark * t
        # the stretch's own curve at the median (sharpen_engine.stretch_image_unlinked_rgb)
        f.border = [min(1.0, max(0.0, ((u - 1) * 0.25 * m) / (u * (0.25 + m - 1) - 0.25 * m))) if m != 0 else 0.0
                    for m, u in zip(meds, used)] * t
    else:
        f.border = [float(np.median(chan(c), overwrite_input=True)) for c in range(n)] * (3 if mono else 1)
    if spikes:
        from setiastro.saspro.cosmicclarity_engines import ai5_spikes
        try:
            f.spikes = ai5_spikes.measure_frame(x[..., 0] if mono else x, f.linear)
        except MemoryError:
            raise
        except Exception:
            f.spikes = None                             # each block then reads its own, as a frame of its own would
    return f


def spikes_after_correct(a, frame, correct, step, room=None, cancelled=lambda: False):
    """The spike rule reads the picture as the Correct network leaves it, and that moves the numbers it takes from the
    whole frame: the arms' directions by half a degree, their strengths by up to 15 % (measured on a Newtonian's
    frame, where blocks with the input's numbers gave 0.09 % of the pixels another value than a run in one piece, and
    0.003 % with these). They come from a few bright stars, so Correct is run round those alone, in cells on the
    frame's own tile grid laid side by side in one picture, and the numbers are read again. Sets frame.spikes.
    correct(picture, frame) -> that picture after Correct; room: pixels it may have at once."""
    from setiastro.saspro.cosmicclarity_engines import ai5_spikes
    size, reach, edge = 3 * step, 364, 72               # a cell: 3 x 3 tiles; 300 px round the star; what the next cell touches
    H, W = a.shape[:2]
    if min(H, W) < size:
        return
    cells = {}
    for y, x in frame.spikes["near"]:
        cells[(max(0, int(y) - reach) // step * step, max(0, int(x) - reach) // step * step)] = True

    def mirrored(v, n):                                 # a cell that reaches past the frame sees it mirrored there
        i = np.arange(v, v + size)
        return np.where(i >= n, 2 * (n - 1) - i, i)
    cells, after = list(cells), []
    many = max(1, min(16, int((room or 16e6) // size ** 2)))
    try:
        for i in range(0, len(cells), many):
            part = cells[i:i + many]
            pic = np.empty((size, len(part) * size) + a.shape[2:], np.float32)
            for q, (y0, x0) in enumerate(part):
                pic[:, q * size:(q + 1) * size] = a[np.ix_(mirrored(y0, H), mirrored(x0, W))]
            got = correct(pic, frame.for_block(at=(0, 0) + pic.shape[:2]))
            for q, (y0, x0) in enumerate(part):
                h, w = min(size - edge, H - y0), min(size - edge, W - x0)
                ey, ex = edge if y0 else 0, edge if x0 else 0       # (up to the frame's own edge)
                after.append(((y0 + ey, y0 + h, x0 + ex, x0 + w),
                              np.array(got[ey:h, q * size + ex:q * size + w])))
            del pic, got
            if cancelled():
                return
        mono = a.ndim == 2 or a.shape[2] == 1
        frame.spikes = ai5_spikes.measure_frame(np.clip(a.reshape(H, W) if mono else a[..., :3], 0.0, 1.0), frame.linear, after)
    except MemoryError:                                 # the input's own numbers stay: close, and the blocks still agree
        gc.collect()


# ------------------------------------------------------------------------------------------------------ the blocks
def _cuts(n, core, top=0):
    """Where an axis of n px is cut, from `top` on, into kept parts of about `core` px: [top, ..., n]."""
    if n - top <= core * 1.25:
        return [top, n]
    k = int(math.ceil((n - top) / core))
    return [top + int(round(i * (n - top) / k)) for i in range(k)] + [n]


def _axis(kind, n, core, step, starts, tile, top=0):
    """-> [(kept from, to, block from, to, tile starts inside the block or None)] along one axis, from `top` on."""
    out = []
    if kind == "sharpen":                               # cut on the star rule's cells, begin on the tiles' grid
        cuts = [top] if n - top <= core * 1.25 else list(range(top, n, core))
        if len(cuts) > 1 and n - cuts[-1] < core // 4:  # a thin last part goes to the one before it
            cuts.pop()
        cuts.append(n)
        for y0, y1 in zip(cuts[:-1], cuts[1:]):
            out.append((y0, y1, max(0, (y0 - SH_MARGIN) // step * step), min(n, y1 + SH_MARGIN), None))
        return out
    cuts = _cuts(n, core, top)
    for y0, y1 in zip(cuts[:-1], cuts[1:]):             # Denoise: whole tiles of the frame's own layout
        lo, hi = y0 - FEATHER - DN_PAD, y1 + DN_PAD
        s = [q for q in starts if q + tile > lo and q < hi]
        a0, a1 = s[0], min(n, s[-1] + tile)
        out.append((y0, y1, a0, a1, [q - a0 for q in s]))
    return out


def _largest(rows, cols):
    return max(r[3] - r[2] for r in rows) * max(c[3] - c[2] for c in cols)


def _worked(rows, cols):
    """Pixels worked in all: the frame, and the overlaps again."""
    return sum(r[3] - r[2] for r in rows) * sum(c[3] - c[2] for c in cols)


def _layout(kind, H, W, room, step, starts, tile, top=0):
    """The cut with the least work whose blocks fit in `room` bytes, or the smallest blocks there are, for the rows from
    `top` on. -> (rows, cols)
    Blocks may be oblong. Square ones alone, a 199-megapixel frame with 9 GB free went from 12 blocks straight to 48 and
    was worked 3.8 times over; 8 blocks of 4096 x 6144 px work it 1.7 times."""
    sizes = range(CORE_MIN, CORE_MAX + 1, CELL if kind == "sharpen" else 512)
    R = [_axis(kind, H, c, step, None if starts is None else starts[0], tile, top) for c in sizes]
    C = [_axis(kind, W, c, step, None if starts is None else starts[1], tile) for c in sizes]
    fits = [(_worked(r, c), len(r) * len(c), i, j) for i, r in enumerate(R) for j, c in enumerate(C)
            if _largest(r, c) < 0.8 * H * W and BLOCK_COPIES[kind] * 12 * _largest(r, c) <= room]
    if not fits:
        return R[0], C[0]
    _, _, i, j = min(fits)
    return R[i], C[j]


def _ramp(y0, a0, y1, n_lo):
    """Weights along one axis for rows a0 .. y1: rising over FEATHER px up to y0 (1 from there on)."""
    w = np.ones(y1 - a0, np.float32)
    if n_lo:
        w[:n_lo] = (np.arange(n_lo, dtype=np.float32) + 0.5) / n_lo
    return w


def run(kind, a, one, frame, step, starts=None, tile=0, progress=lambda i, n: None, status=None, free=None,
        cancelled=lambda: False):
    """a: the image (HW, HW1 or HWC), not changed. one(block, frame, progress) -> (result like block, info) runs a
    block. step: the tile grid; starts (Denoise): the frame's own tile starts (rows, columns), each `tile` px.
    -> (result like a, the first block's info, a note)."""
    H, W = a.shape[:2]
    if free is None:
        free = free_memory()
    try:
        res = np.empty(a.shape, np.float32)
    except MemoryError:
        raise NotEnoughMemory(message(a.shape[:2], a.nbytes + needed(kind, (4544, 4544)))) from None
    # Planned close to the limit: PyTorch's allocator keeps some 2 bytes for each pixel worked, so the last rows may find
    # less room than the first. They are then cut smaller, which costs less than smaller blocks from the start.
    room = 0.95 * (free if free is not None else 8 * 2 ** 30) - res.nbytes - RESERVE
    rows, cols = _layout(kind, H, W, room, step, starts, tile)
    n, top, info, biggest, done = 0, 0, None, (0, 0), [0]
    while True:
        biggest = max(biggest, (max(r[3] - r[2] for r in rows), max(c[3] - c[2] for c in cols)), key=lambda v: v[0] * v[1])
        try:
            info = _run(kind, a, res, one, frame, rows, cols, progress, status, cancelled, done) or info
            break
        except Exception as e:
            if not is_memory_error(e) or isinstance(e, NotEnoughMemory):
                raise
            px = _largest(rows, cols)
            need = BLOCK_COPIES[kind] * 12 * px
            kept = done[0] // len(cols)                 # the rows of blocks that are finished stay
            if kept:
                top = rows[kept - 1][1]
                n += kept * len(cols)
            rows, cols = _layout(kind, H, W, 0.7 * need, step, starts, tile, top)   # the rest in smaller blocks
            if _largest(rows, cols) >= px:
                raise NotEnoughMemory(message(a.shape[:2], need + RESERVE)) from None
        gc.collect()
    n += len(rows) * len(cols)
    note = (f"; large image for the free memory: worked in {n} blocks of up to "
            f"{biggest[0]} x {biggest[1]} px"
            + (f" ({free / 2 ** 30:.1f} GB was free, a run in one piece needs about "
               f"{needed(kind, a.shape[:2]) / 2 ** 30:.0f} GB)" if free is not None else ""))
    return res, info, note


def _run(kind, a, res, one, frame, rows, cols, progress, status, cancelled, count):
    """count[0]: how many of these blocks are finished, also when one of them ends in an error."""
    n, q, first = len(rows) * len(cols), 0, None
    area = [(r[3] - r[2]) * (c[3] - c[2]) for r in rows for c in cols]
    before = rows[0][0] * a.shape[1] * sum(area) / float((a.shape[0] - rows[0][0]) * a.shape[1])    # rows done earlier
    total, done = before + sum(area), before
    count[0] = 0
    for (y0, y1, a0, a1, rs) in rows:
        for (x0, x1, b0, b1, cs) in cols:
            if status is not None:
                try:
                    status("block", q + 1, n)
                except Exception:
                    pass
            part = np.ascontiguousarray(a[a0:a1, b0:b1], np.float32)
            base, share = done, area[q]

            def prog(i, m, base=base, share=share):
                progress(int(1000 * (base + share * i / max(1, m)) / total), 1000)
            # kept: this block's own part, and FEATHER px into the finished blocks above and to the left of it
            fy, fx = min(FEATHER, y0 - a0), min(FEATHER, x0 - b0)
            ya, xa = y0 - fy, x0 - fx
            cells = None
            if kind == "sharpen":                       # the frame's cells of this part, and the two strips
                cells = [(y - a0, min(y + CELL, y1) - a0, x - b0, min(x + CELL, x1) - b0)
                         for y in range(y0, y1, CELL) for x in range(x0, x1, CELL)]
                cells += [(ya - a0, y0 - a0, x - b0, min(x + CELL, x1) - b0) for x in range(xa, x1, CELL) if fy]
                cells += [(y - a0, min(y + CELL, y1) - a0, xa - b0, x0 - b0) for y in range(y0, y1, CELL) if fx]
            r, info = one(part, frame.for_block(rs, cs, (a0, b0, a.shape[0], a.shape[1]), cells), prog)
            del part
            first = first or info
            new = r[ya - a0:y1 - a0, xa - b0:x1 - b0]
            if fy or fx:
                wy, wx = _ramp(y0, ya, y1, fy), _ramp(x0, xa, x1, fx)
                for (s0, s1, t0, t1) in ((0, fy, 0, x1 - xa), (fy, y1 - ya, 0, fx)):
                    if s1 <= s0 or t1 <= t0:
                        continue
                    old = res[ya + s0:ya + s1, xa + t0:xa + t1]
                    nw = new[s0:s1, t0:t1]
                    w = wy[s0:s1, None] * wx[None, t0:t1]
                    if s0 == 0 and fy and x1 < b1:      # the corner the next block also fades into: all four then
                        u = (np.arange(FEATHER, dtype=np.float32) + 0.5) / FEATHER      # meet in one bilinear blend
                        v = wy[s0:s1, None]
                        w[:, -FEATHER:] = (1.0 - u) * v / (1.0 - u * v)
                    w = w[..., None] if old.ndim == 3 else w
                    old[...] = np.where(old == nw, old, old + w * (nw - old))
            res[y0:y1, x0:x1] = new[fy:, fx:]
            r = new = old = nw = w = None               # (views: any one of them keeps the whole block)
            gc.collect()                                # a run's helper functions hold each other, and its pictures
            done += area[q]
            q += 1
            count[0] = q
            if cancelled():
                from setiastro.saspro.cosmicclarity_engines.ai5_engine import Cancelled
                raise Cancelled("Cancelled.")
    progress(1000, 1000)
    return first
