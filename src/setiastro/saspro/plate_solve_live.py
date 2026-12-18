#src/setiastro/saspro/plate_solve_live.py
# ======================================================
#  plate_solve_live.py  —  hooks for "Watch it solve"
#
#  The in-house Gaia solver calls emit() at each stage it reaches (stars
#  found, star quads hashed, a candidate field checked, a search position
#  tried, star pairs matched) and pause() where a viewer wants a moment to
#  see it. Both do nothing unless the calling thread was bound to a sink
#  with bind(). The Plate Solver window's solve worker binds one only while
#  its "Watch it solve" box is ticked, so every other solve (batch, headless,
#  the Stacking Suite, WIMI ...) pays one attribute lookup per call.
#
#  Display only. Nothing here feeds back into the solve, and a pause only
#  sleeps, so a watched solve returns exactly what an unwatched one does.
#
#  No Qt in this module: the solver modules import it, and they are used
#  headless too. The sink is any object with
#      watching() -> bool             still wanted (False once its window closed)
#      post(kind: str, payload: dict) thread-safe hand-off to the window
#      take_pause(seconds) -> float   how much of a pause it still allows
#
#  Written by Franklin Marek
#  www.setiastro.com
# ======================================================

from __future__ import annotations

import threading
import time

import numpy as np

_tls = threading.local()

#: Payload keys that hold pixel positions, (..., 2) in the frame being
#: solved. emit() maps them back to the full-resolution image when the solve
#: runs on a binned copy, so the window draws everything on one picture.
_XY_KEYS = ("xy", "img_xy", "cat_xy", "quads")


class _Binding:
    __slots__ = ("sink", "bin", "cancel")

    def __init__(self, sink, bin_factor, cancel):
        self.sink = sink
        self.bin = bin_factor
        self.cancel = cancel


def bind(sink, bin_factor: int = 1, cancel_event=None) -> None:
    """Send this thread's emits to `sink` until unbind(). bin_factor is the
    binning of the frame the solver sees; cancel_event, when set, cuts a
    pause short."""
    if sink is None:
        _tls.binding = None
        return
    _tls.binding = _Binding(sink, max(1, int(bin_factor or 1)), cancel_event)


def unbind() -> None:
    _tls.binding = None


def _current():
    b = getattr(_tls, "binding", None)
    if b is None:
        return None
    try:
        return b if b.sink.watching() else None
    except Exception:
        return None


def active() -> bool:
    """True while this thread's solve is being watched. Check it before
    building a payload that costs anything."""
    return _current() is not None


def emit(kind: str, **payload) -> None:
    """Hand one stage to the window. Never raises."""
    b = _current()
    if b is None:
        return
    try:
        f = float(b.bin)
        for k in _XY_KEYS:
            v = payload.get(k)
            if v is None:
                continue
            a = np.array(v, dtype=np.float32)
            if a.ndim == 0 or a.shape[-1] < 2:
                payload[k] = None
                continue
            a = a[..., :2]
            if f != 1.0:
                # Centre of a b x b block, in full-resolution pixels.
                a = a * f + (f - 1.0) / 2.0
            payload[k] = np.ascontiguousarray(a)
        b.sink.post(str(kind), payload)
    except Exception:
        pass


def pause(seconds: float) -> None:
    """Hold the solve so the last stage stays on screen. Only while watched,
    and only out of the sink's budget, so a long search is not slowed for
    long. Returns early when the solve is cancelled or the window closes."""
    b = _current()
    if b is None or seconds <= 0:
        return
    try:
        t = float(b.sink.take_pause(float(seconds)))
    except Exception:
        return
    end = time.monotonic() + max(0.0, t)
    while True:
        left = end - time.monotonic()
        if left <= 0:
            return
        ev = b.cancel
        if ev is not None and ev.is_set():
            return
        try:
            if not b.sink.watching():
                return
        except Exception:
            return
        time.sleep(min(0.02, left))
