# src/setiastro/saspro/spectral_channels.py
# SetiAstro Suite Pro — which filter dropdowns a filter curve belongs in
# Copyright (c) Franklin Marek (www.setiastro.com). GPLv3.
"""The R, G, B and LP/Cut filter dropdowns of SPCC, SSSC, their preset editor
and the SASP Viewer list only the filters that belong there.

Every filter stays in each combo's list; the others are hidden from the
popup and skipped by the wheel and arrow keys. Saved settings, presets, the
command line and findText still take any filter in any slot, and the filter a
combo shows is never hidden, so nothing that was set before changes.

Which channel a filter belongs in:
  1. NB_ names: one band goes in every channel (SHO, HOO); several bands is a
     multi-band filter for an LP/Cut slot, in no channel.
  2. A name ending in R / RED, G / GREEN or B / BLUE: that channel.
  3. A name with a line in it (HA, OIII, SII, ...): every channel.
  4. The curve: one narrow passband, every channel; several, none; wider than
     WIDE_NM at half maximum (luminance, UV/IR cut, light pollution), none;
     else by its photon-weighted centre: below B_MAX_NM B, below G_MAX_NM G,
     else R.
  5. A name no curve file holds: every channel (never hide what we can't judge).

The user's own curves (any file but the shipped one) are not judged by their
curve, which may be home-made or hand-digitized. The Category and Channel the
Curve Manager saved with it (CURVCAT / CHANNEL cards) place it first; then its
name (rules 1-3); any other shows in every list.

The LP/Cut lists hold every filter that is not one channel's: luminance,
UV/IR cut, light pollution, multi-band, single-band narrowband (an OSC camera
with an H-alpha clip-in filter puts it there), and the user's unplaced curves.
"""
from __future__ import annotations

import os
import re
import threading

import numpy as np
from PyQt6.QtCore import QEvent, QObject, QTimer

RGB = frozenset("RGB")
NONE_ITEM = "(None)"
WIDE_NM = 200.0          # half-maximum span above this: luminance / UV-IR cut / LP
B_MAX_NM = 500.0         # photon-weighted centre below this: blue
G_MAX_NM = 590.0         # ... below this: green, else red

_NAME_CH = {"R": "R", "RED": "R", "G": "G", "GREEN": "G", "B": "B", "BLUE": "B"}
_LINE_TOKENS = {"HA", "HALPHA", "H-ALPHA", "OIII", "O3", "SII", "S2", "HB", "HBETA", "NII", "N2"}
_SPLIT = re.compile(r"[_\-\s/]+")

_CACHE: dict = {}        # path -> ((mtime_ns, size), {NAME: frozenset})
_LOCK = threading.Lock()  # one reader at a time: the warm-up thread and the GUI share the cache
_WARMING: dict = {}       # paths -> the thread reading them


def channels_for_name(name) -> frozenset | None:
    """What the name alone says, or None when it says nothing."""
    s = str(name or "").strip()
    if not s or s == NONE_ITEM:
        return RGB
    from setiastro.saspro.spectral_nb import parse_name
    bands = parse_name(s)
    if bands:
        return RGB if len(bands) == 1 else frozenset()
    tokens = [t for t in _SPLIT.split(s.upper()) if t]
    if tokens and tokens[-1] in _NAME_CH:
        return frozenset(_NAME_CH[tokens[-1]])
    if any(t in _LINE_TOKENS for t in tokens):
        return RGB
    return None


_LINE_CHANNELS = {"HA", "HB", "OIII", "SII", "NII"}


def channels_for_labels(category, channel) -> frozenset | None:
    """What the Curve Manager's Category / Channel labels say, or None."""
    cat = str(category or "").strip().upper()
    ch = str(channel or "").strip().upper()
    if ch in RGB:
        return frozenset(ch)
    if ch in _LINE_CHANNELS or cat == "NB":
        return RGB
    if ch in ("MULTI", "L") or cat in ("MULTI", "LUM", "LPS"):
        return frozenset()
    return None                            # RGB / OSC / PHOT / OTHER with no channel, IR, UV


def channels_for_curve(wl_ang, t) -> frozenset:
    """What the curve says (wavelength in Å)."""
    from setiastro.saspro.spectral_nb import passbands
    wl = np.asarray(wl_ang, float)
    tr = np.clip(np.nan_to_num(np.asarray(t, float)), 0.0, None)
    if wl.size < 3 or tr.size != wl.size or float(tr.max()) <= 0:
        return RGB
    if np.nanmax(wl) < 2000.0:            # nm, not Å
        wl = wl * 10.0
    bands = passbands(wl, tr)
    if bands:
        return RGB if len(bands) == 1 else frozenset()
    half = wl[tr >= 0.5 * float(tr.max())]
    if (float(half.max()) - float(half.min())) / 10.0 > WIDE_NM:
        return frozenset()
    w = tr * wl                            # photons
    centre = float(np.sum(w * wl) / np.sum(w)) / 10.0
    if centre < B_MAX_NM:
        return frozenset("B")
    if centre < G_MAX_NM:
        return frozenset("G")
    return frozenset("R")


def _is_shipped(path: str) -> bool:
    try:
        from setiastro.saspro.resources import sasp_data_path
        a = os.path.normcase(os.path.abspath(str(sasp_data_path)))
        return os.path.normcase(os.path.abspath(str(path))) == a
    except Exception:
        return False


def in_lp_list(chs) -> bool:
    """LP/Cut lists: every filter that is not exactly one channel's."""
    return len(chs) != 1


def _file_channels(path: str) -> dict:
    """{FILTER NAME (upper): channels} for one curve file, cached on mtime.
    The shipped file's ~600 headers take ~0.5 s to walk, so install() warms
    this on a thread when a window opens."""
    with _LOCK:
        return _file_channels_locked(path)


def _file_channels_locked(path: str) -> dict:
    try:
        st = os.stat(path)
    except OSError:
        return {}
    stamp = (st.st_mtime_ns, st.st_size)
    hit = _CACHE.get(path)
    if hit is not None and hit[0] == stamp:
        return hit[1]
    from astropy.io import fits
    own = not _is_shipped(path)
    out = {}
    try:
        with fits.open(path, memmap=False) as hd:
            for hdu in hd:
                if not isinstance(hdu, fits.BinTableHDU):
                    continue
                if str(hdu.header.get("CTYPE", "")).upper() != "FILTER":
                    continue
                key = str(hdu.header.get("EXTNAME", hdu.name)).strip().upper()
                if not key or key in out:
                    continue
                if own:
                    by_label = channels_for_labels(hdu.header.get("CURVCAT"), hdu.header.get("CHANNEL"))
                    if by_label is not None:     # what the user told the Curve Manager
                        out[key] = by_label
                        continue
                by_name = channels_for_name(key)
                if by_name is not None:          # most do: no table to parse (~2 ms each)
                    out[key] = by_name
                    continue
                if own:                          # the user's own curve: never guessed
                    out[key] = RGB
                    continue
                try:
                    out[key] = channels_for_curve(hdu.data["WAVELENGTH"], hdu.data["THROUGHPUT"])
                except Exception:
                    out[key] = RGB
    except Exception as e:
        print(f"[Filter channels] could not read {path}: {e}")
        out = {}                           # cached too, so nothing waits on it again
    _CACHE[path] = (stamp, out)
    return out


def library_ready(paths) -> bool:
    """True when every curve file's channels are cached (no read would wait)."""
    for p in paths or ():
        if not p:
            continue
        try:
            st = os.stat(str(p))
        except OSError:
            continue                       # no file yet: nothing to read
        hit = _CACHE.get(str(p))
        if hit is None or hit[0] != (st.st_mtime_ns, st.st_size):
            return False
    return True


def library_channels(paths) -> dict:
    """{FILTER NAME (upper): channels} over the curve files, first file first."""
    out: dict = {}
    for p in paths or ():
        if p:
            for k, v in _file_channels(str(p)).items():
                out.setdefault(k, v)
    return out


def warm(paths) -> None:
    """Read the curve files' channels on a thread (no Qt is touched there)."""
    paths = tuple(str(p) for p in (paths or ()) if p)
    if not paths:
        return
    t = _WARMING.get(paths)
    if t is not None and t.is_alive():
        return
    t = threading.Thread(target=library_channels, args=(paths,), daemon=True, name="filter-channels")
    _WARMING[paths] = t
    t.start()


def channels(name, paths=None, library: dict | None = None) -> frozenset:
    """The R / G / B channels `name` belongs in (empty: LP/Cut lists only).
    A curve file's answer comes first (it holds the user's own labels);
    a name no file holds goes by its name, else every channel."""
    lib = library if library is not None else library_channels(paths)
    hit = lib.get(str(name or "").strip().upper())
    if hit is not None:
        return hit
    by_name = channels_for_name(name)
    return by_name if by_name is not None else RGB


def split_by_channel(names, paths) -> dict:
    """{"R": [...], "G": [...], "B": [...]}: `names` in their order, per channel."""
    lib = library_channels(paths)
    out = {c: [] for c in "RGB"}
    for n in names:
        for c in channels(n, library=lib):
            out[c].append(n)
    return out


# ── The combos ───────────────────────────────────────────────────────────────

class _ChannelFilter(QObject):
    """Hides a combo's other-channel filters. Runs when its rows or current
    item change (deferred, and never waiting on the warm-up read) and again
    just before the user can pick (press, key, wheel). Child of the combo, so
    it lives as long as it."""

    _EVENTS = (QEvent.Type.MouseButtonPress, QEvent.Type.KeyPress, QEvent.Type.Wheel)

    def __init__(self, combo, channel: str, paths):
        super().__init__(combo)
        self._cb = combo
        self._ch = channel
        self._paths = paths
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._deferred)
        m = combo.model()
        m.rowsInserted.connect(self._schedule)
        m.modelReset.connect(self._schedule)
        combo.currentIndexChanged.connect(self._schedule)

    def _schedule(self, *_):
        if not self._timer.isActive():
            self._timer.start(0)

    def _deferred(self):
        paths = self.paths()
        if not library_ready(paths):
            warm(paths)                    # a file changed (or first open): read it on a thread
            self._timer.start(150)
            return
        try:
            self.apply()
        except Exception as e:
            print(f"[Filter channels] {e}")

    def paths(self):
        p = self._paths() if callable(self._paths) else self._paths
        return tuple(x for x in (p or ()) if x)

    def _wants(self, chs) -> bool:
        return in_lp_list(chs) if self._ch == "LP" else self._ch in chs

    def apply(self) -> None:
        cb = self._cb
        view, model = cb.view(), cb.model()
        lib = library_channels(self.paths())
        cur = cb.currentIndex()
        item_of = getattr(model, "item", None)
        for row in range(cb.count()):
            show = row == cur or self._wants(channels(cb.itemText(row), library=lib))
            view.setRowHidden(row, not show)
            item = item_of(row) if item_of is not None else None
            if item is not None and item.isEnabled() != show:
                item.setEnabled(show)

    def eventFilter(self, obj, event):
        if obj is self._cb and event.type() in self._EVENTS:
            try:
                self.apply()
            except Exception as e:
                print(f"[Filter channels] {e}")
        return False


def install(r_combo, g_combo, b_combo, paths, lp_combos=()) -> None:
    """Show only R filters in r_combo, G in g_combo, B in b_combo, and LP/Cut
    filters in lp_combos. `paths`: the curve files (user's first), or a
    callable returning them."""
    pairs = [(r_combo, "R"), (g_combo, "G"), (b_combo, "B")] + [(cb, "LP") for cb in lp_combos]
    for cb, ch in pairs:
        if cb is None or getattr(cb, "_channel_filter", None) is not None:
            continue
        f = _ChannelFilter(cb, ch, paths)
        cb.installEventFilter(f)
        cb._channel_filter = f
        f._schedule()
    try:
        warm(paths() if callable(paths) else paths)
    except Exception as e:
        print(f"[Filter channels] {e}")
