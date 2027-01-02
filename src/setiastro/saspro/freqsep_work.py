# src/setiastro/saspro/freqsep_work.py
# SetiAstro Suite Pro  ·  Franklin Marek  ·  www.setiastro.com
"""The working half of the Frequency Separation window: one thread that owns the two layers.

Everything that reads or writes them runs on it, in order: the pictures for the preview, the
brush dabs, undo, the changes that come from a linked view, and the full-size result. So the
window never waits, and a picture is never made from a layer that is half written.

Changes to a layer are kept as what they ADD to it. They stay valid when the split is set
differently, and any one of them can be taken back while the others stay, in whatever order
they came (strokes here, edits in a linked view).
"""
from __future__ import annotations

import itertools
import math
import threading
import time
import zlib
from collections import deque

import cv2
import numpy as np
from PyQt6.QtCore import QThread, pyqtSignal

from setiastro.saspro.tool_cores.freqsep import LAYERS, NEUTRAL, Separation, decode, encode, gaussian

TILE = 256
UNDO_BYTES = 1_000_000_000
VIEWS = ("result", "detail", "tone", "split")


class Frame:
    """What the preview shows of a part of the image: `pics` holds one uint8 RGB array a picture."""
    __slots__ = ("rect", "step", "pics")

    def __init__(self, rect, step, pics):
        self.rect, self.step, self.pics = rect, step, pics


def _rgb8(a) -> np.ndarray:
    a = np.clip(a, 0.0, 1.0)
    a = (a * 255.0 + 0.5).astype(np.uint8)
    return cv2.merge((a, a, a)) if a.ndim == 2 else np.ascontiguousarray(a)


def _fit_channels(a, like) -> np.ndarray:
    """`a` with the channels of `like`: a tool may have made a mono layer RGB, or the reverse."""
    if a.ndim == 3 and a.shape[2] == 1:
        a = a[..., 0]
    if a.ndim == like.ndim:
        return a
    return np.repeat(a[..., None], like.shape[2], axis=2) if a.ndim == 2 else a[..., :3].mean(axis=2)


def _print_of(a) -> tuple:
    """Tells whether a view holds the very picture it was opened with, without keeping that one."""
    a = np.ascontiguousarray(a)
    return a.shape, float(a.sum(dtype=np.float64)), zlib.crc32(np.ascontiguousarray(a[::16]).tobytes())


class _Entry:
    """One step that can be undone: what it added to a layer, as tiles {(y, x): array}, or as
    one whole array under None. `cleared` keeps what the layer's changes were made of."""
    __slots__ = ("layer", "data", "cleared", "no")
    _numbers = itertools.count()

    def __init__(self, layer, data, cleared=None):
        self.layer, self.data, self.cleared, self.no = layer, data, cleared, next(self._numbers)

    def nbytes(self) -> int:
        return sum(a.nbytes for a in self.data.values())


class Workbench(QThread):
    framed = pyqtSignal(object, bool)       # Frame, is it the whole image reduced?
    edited = pyqtSignal(object)             # {"detail": bool, "tone": bool, "undo": bool, "redo": bool}
    progress = pyqtSignal(int)              # percent of a full-size run
    _ran = pyqtSignal(object, object, object)

    def __init__(self):
        super().__init__(None)
        self._cond = threading.Condition()
        self._jobs: deque = deque()
        self._view = self._coarse = None    # the newest request of each kind; older ones are dropped
        self._stop = False
        self._cancel = False
        self.sep: Separation | None = None
        self.mask = None
        self._undo: list[_Entry] = []
        self._redo: list[_Entry] = []
        self._made_of = {k: set() for k in LAYERS}      # what a layer's changes consist of
        self._stroke = None
        self._sent = {}                     # layer -> (number, print) of the view it was last opened as
        self._raw = {}                      # the split of what is on screen, until it changes
        self._gain = (None, 1.0)
        self._ran.connect(self._deliver)

    # ---- called by the window --------------------------------------------------
    def post(self, fn, then=None):
        """Run fn() here, after what was posted before it; then(result, error) in the window."""
        with self._cond:
            if self._stop:
                return
            self._jobs.append((fn, then))
            self._cond.notify()

    def show(self, request: dict):
        """Make the picture of `rect` at `step`; the newest request replaces one still waiting."""
        with self._cond:
            self._view = request
            self._cond.notify()

    def show_whole(self, request: dict):
        """The same for the whole image, reduced: shown where there is nothing sharper yet."""
        with self._cond:
            self._coarse = request
            self._cond.notify()

    def cancel_run(self):
        self._cancel = True

    def cancel(self):
        """The window closed, or SASpro quits."""
        with self._cond:
            self._stop = self._cancel = True
            self._jobs.clear()
            self._view = self._coarse = None
            self._cond.notify()

    def _deliver(self, then, result, error):
        if not self._stop:
            then(result, error)

    # ---- the thread --------------------------------------------------------------
    def run(self):
        while True:
            with self._cond:
                while not (self._stop or self._jobs or self._view or self._coarse):
                    self._cond.wait()
                if self._stop:
                    break
            # dabs come faster than they can be shown: some work, then a picture of it
            until = time.perf_counter() + 0.04
            while not self._stop:
                with self._cond:
                    job = self._jobs.popleft() if self._jobs else None
                if job is None:
                    break
                fn, then = job
                result = error = None
                try:
                    result = fn()
                except Exception as e:
                    error = e
                    if then is None:
                        print(f"Frequency Separation: {type(e).__name__}: {e}")
                if then is not None:
                    self._ran.emit(then, result, error)
                if time.perf_counter() > until:
                    break
            with self._cond:
                req, self._view = self._view, None
                whole = False
                if req is None and not self._jobs:
                    req, self._coarse, whole = self._coarse, None, True
            if req is not None and self.sep is not None and not self._stop:
                try:
                    self.framed.emit(self._frame(req, whole), whole)
                except Exception as e:
                    print(f"Frequency Separation: preview failed: {type(e).__name__}: {e}")
        self.sep = self.mask = self._stroke = None      # the images go with the window
        self._undo, self._redo, self._raw = [], [], {}

    # ---- below here everything runs on the thread ----------------------------------
    def load(self, image, mask, keep: bool) -> dict:
        """Take an image. `keep`: it is the same one, edited meanwhile: what was changed in the
        layers stays if the size does. Returns {"kept": bool, "linear": bool}."""
        from setiastro.saspro.first_steps_tour import stretch_state
        old = self.sep
        sep = Separation(image)
        kept = bool(keep and old is not None and old.x.shape == sep.x.shape)
        if kept:
            sep.changes = old.changes
            sep.version = {k: v + 1 for k, v in old.version.items()}
        else:
            self._undo, self._redo = [], []
            self._made_of = {k: set() for k in LAYERS}
        self.sep, self._raw, self._gain, self._stroke = sep, {}, (None, 1.0), None
        self.set_mask(mask)
        self._tell()
        k = max(1, int(math.sqrt(sep.h * sep.w / 1_000_000)))
        self._sample = sep.x[k // 2::k, k // 2::k]
        self._stretch = {}
        return {"kept": kept, "linear": stretch_state(sep.x) != "stretched"}

    def set_mask(self, mask):
        ok = mask is not None and self.sep is not None and mask.shape[:2] == (self.sep.h, self.sep.w)
        self.mask = np.ascontiguousarray(mask, np.float32) if ok else None
        self._mask_small = {}

    def _tell(self):
        self.edited.emit({**{k: self.sep.changes[k] is not None for k in LAYERS},
                          "undo": bool(self._undo), "redo": bool(self._redo)})

    # ---- pictures ------------------------------------------------------------------
    def _display(self, linked: bool):
        from setiastro.saspro.widgets.before_after import display_stretch_params
        if linked not in self._stretch:
            self._stretch[linked] = display_stretch_params(self._sample, linked=linked, ignore_zeros=True)
        return self._stretch[linked]

    def _detail_gain(self, p) -> float:
        """How much the detail picture's contrast is raised so that it can be seen: from the
        split alone, so that the detail sliders still show what they do."""
        key = (p["method"], p["radius"], p["tolerance"])
        if self._gain[0] != key:
            s, n = self.sep, 200
            got = []
            for fy, fx in ((.5, .5), (.2, .25), (.25, .8), (.8, .2), (.75, .75)):
                y, x = int(fy * max(0, s.h - n)), int(fx * max(0, s.w - n))
                d = s.layers({**p, **NEUTRAL}, (y, min(s.h, y + n), x, min(s.w, x + n)))[0]
                got.append(np.abs(d).ravel())
            self._gain = (key, 0.35 / max(float(np.percentile(np.concatenate(got), 92.0)), 1e-6))
        return self._gain[1]

    def _mask_part(self, rect, step):
        if step not in self._mask_small:
            from setiastro.saspro.tool_cores.freqsep import _shrink
            self._mask_small[step] = self.mask if step == 1 else _shrink(self.mask, step)[0]
        return self._mask_small[step][rect[0] // step:-(-rect[1] // step), rect[2] // step:-(-rect[3] // step)]

    def _frame(self, req, whole) -> Frame:
        from setiastro.saspro.widgets.before_after import apply_display_stretch
        sep, p, rect, step = self.sep, req["params"], req["rect"], req["step"]
        pad = sep.pad_for(p, step)
        key = (p["method"], p["radius"], p["tolerance"], rect, step, pad, tuple(sep.version.values()))
        slot = self._raw.get(whole)
        if slot is None or slot[0] != key:
            slot = self._raw[whole] = (key, sep.layers(p, rect, step, pad))
        detail, tone = sep.shaped(p, rect, step, slot[1])
        names = VIEWS[:3] if whole else ("detail", "tone") if req["view"] == "split" else (req["view"],)
        seen = (lambda a: apply_display_stretch(a, self._display(req["linked"]))) if req["stretched"] else (lambda a: a)
        src = sep.source(step)[rect[0] // step:-(-rect[1] // step), rect[2] // step:-(-rect[3] // step)]
        pics = {"source": _rgb8(seen(np.ascontiguousarray(src)))}
        if "result" in names:
            out = np.clip(detail + tone, 0.0, 1.0)
            if self.mask is not None:
                m = self._mask_part(rect, step)
                out = src + (m if out.ndim == 2 else m[..., None]) * (out - src)
            pics["result"] = _rgb8(seen(out))
        if "detail" in names:
            # around mid-grey; bright stars run into the white slowly instead of all at once
            v = detail * np.float32(self._detail_gain(p))
            pics["detail"] = _rgb8(0.5 + 0.5 * v / (1.0 + np.abs(v)))
        if "tone" in names:
            pics["tone"] = _rgb8(seen(np.ascontiguousarray(tone)))
        return Frame(rect, step, pics)

    # ---- changes to a layer -----------------------------------------------------------
    def _array(self, layer):
        if self.sep.changes[layer] is None:
            self.sep.changes[layer] = np.zeros(self.sep.x.shape, np.float32)
        return self.sep.changes[layer]

    def _push(self, entry: _Entry):
        self._made_of[entry.layer].add(entry.no)
        self._undo.append(entry)
        self._redo.clear()
        while len(self._undo) > 1 and sum(e.nbytes() for e in self._undo) > UNDO_BYTES:
            self._undo.pop(0)           # can no longer be undone; its change stays

    def _add(self, entry: _Entry, sign: float):
        a = self._array(entry.layer)
        for at, d in entry.data.items():
            part = a if at is None else a[at[0]:at[0] + d.shape[0], at[1]:at[1] + d.shape[1]]
            part += d if sign > 0 else -d
        rect = None
        if None not in entry.data and entry.data:
            ys, xs = [k[0] for k in entry.data], [k[1] for k in entry.data]
            rect = (min(ys), min(self.sep.h, max(ys) + TILE), min(xs), min(self.sep.w, max(xs) + TILE))
        self.sep.touched(entry.layer, rect)
        self._tidy(entry.layer)

    def _tidy(self, layer):
        """With nothing left in it, a layer is exactly what the split gives again."""
        if not self._made_of[layer]:
            self.sep.changes[layer] = None
            self.sep.touched(layer)

    def undo(self):
        if self._undo and self._stroke is None:
            e = self._undo.pop()
            made = self._made_of[e.layer]
            made.discard(e.no)
            made.update(e.cleared or ())
            self._add(e, -1.0)
            self._redo.append(e)
            self._tell()

    def redo(self):
        if self._redo and self._stroke is None:
            e = self._redo.pop()
            if e.cleared:
                self._made_of[e.layer].difference_update(e.cleared)
            else:
                self._made_of[e.layer].add(e.no)
            self._add(e, 1.0)
            self._undo.append(e)
            self._tell()

    def clear(self, layer):
        """Take back everything that was changed in a layer (one step for undo)."""
        d = self.sep.changes[layer]
        if d is None:
            return
        e = _Entry(layer, {None: -d}, cleared=set(self._made_of[layer]))
        self._push(e)
        self._made_of[layer].clear()
        self._tidy(layer)
        self._tell()

    def add_from_view(self, layer, before, after):
        """A linked view was edited, or its edit undone: the difference goes into the layer.
        The view has its own undo, so this is not a step to undo here."""
        x = self.sep.x
        d = _fit_channels(np.nan_to_num(np.asarray(after, np.float32)), x) - _fit_channels(np.asarray(before, np.float32), x)
        a = self._array(layer)
        a += d * 2.0 if layer == "detail" else d
        no, sent = self._sent[layer]
        (self._made_of[layer].discard if _print_of(after) == sent else self._made_of[layer].add)(("view", no))
        self.sep.touched(layer)
        self._tidy(layer)
        self._tell()

    def replace(self, layer, picture, p) -> str:
        """Put a picture in the place of a layer. Returns "" or why not: "size" or "detail"."""
        x = self.sep.x
        if picture.shape[:2] != x.shape[:2]:
            return "size"
        new = decode(layer, picture)
        if new is None:
            return "detail"
        new = np.array(_fit_channels(new, x), np.float32)
        new -= self.sep.render({**p, **NEUTRAL}, (layer,), self._percent)[layer]
        self._push(_Entry(layer, {None: new}))
        a = self._array(layer)
        a += new
        self.sep.touched(layer)
        self._tell()
        return ""

    # ---- brushes ------------------------------------------------------------------------
    def stroke_begin(self, layer, tool, radius, strength, p):
        self._stroke = dict(layer=layer, tool=tool, r=max(1.0, float(radius)), strength=float(strength),
                            p={**p, **NEUTRAL}, old={}, last=None,
                            cover=None if tool == "heal" else np.zeros((self.sep.h, self.sep.w), np.float32))

    def stroke_to(self, x, y):
        """Dabs from the last place to (x, y), close enough together to make a line."""
        st = self._stroke
        if st is None:
            return
        if st["last"] is None:
            self._dab(x, y)
            st["last"] = (x, y)
            return
        gap = max(1.0, st["r"] * (0.8 if st["tool"] == "heal" else 0.25))
        x0, y0 = st["last"]
        far = math.hypot(x - x0, y - y0)
        for k in range(1, int(far / gap) + 1):
            if self._stop:
                return
            at = (x0 + (x - x0) * k * gap / far, y0 + (y - y0) * k * gap / far)
            self._dab(*at)
            st["last"] = at

    def stroke_end(self):
        st, self._stroke = self._stroke, None
        if st is None:
            return
        if st["old"]:
            a = self.sep.changes[st["layer"]]
            for (y, x), old in st["old"].items():
                np.subtract(a[y:y + old.shape[0], x:x + old.shape[1]], old, out=old)
            self._push(_Entry(st["layer"], st["old"]))
        self._tell()

    def _write(self, layer, y0, x0, d):
        """Add `d` to a layer at (y0, x0), keeping the tiles it falls on as they were."""
        a, old = self._array(layer), self._stroke["old"]
        y1, x1 = y0 + d.shape[0], x0 + d.shape[1]
        for ty in range(y0 // TILE * TILE, y1, TILE):
            for tx in range(x0 // TILE * TILE, x1, TILE):
                if (ty, tx) not in old:
                    old[(ty, tx)] = a[ty:ty + TILE, tx:tx + TILE].copy()
        a[y0:y1, x0:x1] += d
        self.sep.touched(layer, (y0, y1, x0, x1))

    def _dab(self, x, y):
        st, sep = self._stroke, self.sep
        cx, cy, r, layer, tool = int(x), int(y), st["r"], st["layer"], st["tool"]
        R = int(math.ceil(r))
        y0, y1, x0, x1 = max(0, cy - R), min(sep.h, cy + R + 1), max(0, cx - R), min(sep.w, cx + R + 1)
        if y1 <= y0 or x1 <= x0:
            return
        which = LAYERS.index(layer)
        if tool == "heal":
            from setiastro.saspro.blemish_heal import heal_disc
            # the circle healed in full, with a soft edge that ends at the brush's outline
            core, feather = max(1, int(round(r * 0.8))), 0.25
            m = int(7.5 * r) + 40           # as far as heal_disc looks for a place like this one
            b = (max(0, cy - m), min(sep.h, cy + m + 1), max(0, cx - m), min(sep.w, cx + m + 1))
            a = np.ascontiguousarray(sep.layers(st["p"], b)[which])
            py, px, patch = heal_disc(a, cx - b[2], cy - b[0], core, opacity=st["strength"], feather=feather)
            self._write(layer, b[0] + py, b[2] + px, patch - a[py:py + patch.shape[0], px:px + patch.shape[1]])
            return
        # A stroke covers a place once, at most at its strength, however often it passes over it
        yy, xx = np.ogrid[y0:y1, x0:x1]
        t = np.clip((r - np.sqrt((xx - x) ** 2 + (yy - y) ** 2)) / (0.6 * r), 0.0, 1.0)
        w = (st["strength"] * t * t * (3.0 - 2.0 * t)).astype(np.float32)
        cover = st["cover"][y0:y1, x0:x1]
        new = np.maximum(cover, w)
        f = np.where(new > cover, (new - cover) / np.maximum(1.0 - cover, 1e-6), 0.0).astype(np.float32)
        cover[...] = new
        f = f if sep.x.ndim == 2 else f[..., None]
        if tool == "restore":
            ch = sep.changes[layer]
            if ch is not None:
                self._write(layer, y0, x0, -f * ch[y0:y1, x0:x1])
            return
        if layer == "detail":               # less detail here
            self._write(layer, y0, x0, -f * sep.layers(st["p"], (y0, y1, x0, x1))[0])
            return
        m = 2 * R                           # tone: the average of the surroundings
        b = (max(0, y0 - m), min(sep.h, y1 + m), max(0, x0 - m), min(sep.w, x1 + m))
        a = np.ascontiguousarray(sep.layers(st["p"], b)[1])
        cut = (slice(y0 - b[0], y1 - b[0]), slice(x0 - b[2], x1 - b[2]))
        self._write(layer, y0, x0, f * (gaussian(a, max(1.0, r / 2.0), b[0], b[2])[cut] - a[cut]))

    # ---- full size ------------------------------------------------------------------------
    def _percent(self, share):
        self.progress.emit(int(round(100.0 * share)))

    def _run(self, p, what):
        self._cancel = False
        return self.sep.render(p, what, self._percent, lambda: self._cancel)

    def result(self, p):
        """The finished image, with the mask; None when cancelled."""
        out = self._run(p, ("result",))
        if out is None:
            return None
        out = out["result"]
        if self.mask is not None:
            from setiastro.saspro.ops.apply_result import blend_with_mask_array
            out = blend_with_mask_array(self.sep.x, out, self.mask)
        return out

    def layer_picture(self, layer, p):
        """One layer as a picture to work on in its own view: with its changes, without the sliders."""
        out = self._run({**p, **NEUTRAL}, (layer,))
        if out is None:
            return None
        picture = encode(layer, out[layer])
        self._sent[layer] = (next(_Entry._numbers), _print_of(picture))
        return picture

    def both_pictures(self, p):
        """(detail, tone) as pictures that the Linear Light blend puts together to the result."""
        out = self._run(p, ("detail", "tone"))
        if out is None:
            return None
        if self.mask is not None:           # each layer keeps its own values where the mask is black
            plain = Separation(self.sep.x).render({**p, **NEUTRAL}, ("detail", "tone"))
            m = self.mask if self.sep.x.ndim == 2 else self.mask[..., None]
            # clipped first, as the result is before the mask limits it
            out["detail"] = np.clip(out["detail"] + out["tone"], 0.0, 1.0) - out["tone"]
            out = {k: plain[k] + m * (out[k] - plain[k]) for k in LAYERS}
        return encode("detail", out["detail"]), encode("tone", out["tone"])

    def notes(self) -> list:
        """What was changed by hand, for the processing log."""
        out = []
        for layer in LAYERS:
            d = self.sep.changes[layer]
            if d is not None:
                part = 100.0 * float(np.count_nonzero(np.abs(d).reshape(d.shape[0], d.shape[1], -1).max(axis=2) > 1e-6)) / (d.shape[0] * d.shape[1])
                out.append(f"{layer} layer edited by hand on {part:.3g} % of the image")
        return out
