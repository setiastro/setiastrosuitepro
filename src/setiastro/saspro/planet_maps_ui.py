# src/setiastro/saspro/planet_maps_ui.py
# Copyright (c) Franklin Marek / SetiAstro (www.setiastro.com). GPLv3.
"""Shared pieces of the Planetary Ephemeris and Maps window, and its Ephemeris tab."""
from __future__ import annotations

import csv
import datetime as _dt
import math
import os
import re
import traceback

import numpy as np
from PyQt6.QtCore import QCoreApplication, QDate, QDateTime, QPointF, Qt, QThread, QTime, QTimeZone, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QGuiApplication, QPainter, QPen, QPolygonF
from PyQt6.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QDateTimeEdit, QDoubleSpinBox, QFileDialog, QFormLayout, QGroupBox,
    QHBoxLayout, QHeaderView, QLabel, QPushButton, QSpinBox, QSplitter, QTableWidget, QTableWidgetItem, QTabWidget,
    QVBoxLayout, QWidget,
)

from setiastro.saspro import planet_geometry as G
from setiastro.saspro import planet_images as I
from setiastro.saspro import planet_moons as M
from setiastro.saspro.planet_canvas import LIMB, MARK, SHADOW, PlanetCanvas, label, paint_grid, to_qimage
from setiastro.saspro.widgets.settings_scroll import SettingsScroll
from setiastro.saspro.widgets.theme_colors import soft_text

KEYS = G.PLANET_KEYS + ("sun",)
CHANNELS = ("RGB", "L", "R", "G", "B", "IR", "UV", "CH4")


def _tr(text):
    return QCoreApplication.translate("PlanetMaps", text)


def body_name(key: str) -> str:
    return {"mercury": _tr("Mercury"), "venus": _tr("Venus"), "mars": _tr("Mars"), "jupiter": _tr("Jupiter"),
            "saturn": _tr("Saturn"), "uranus": _tr("Uranus"), "neptune": _tr("Neptune"), "sun": _tr("Sun")}[key]


def moon_name(name: str) -> str:
    return {"Io": _tr("Io"), "Europa": _tr("Europa"), "Ganymede": _tr("Ganymede"), "Callisto": _tr("Callisto"),
            "Enceladus": _tr("Enceladus"), "Tethys": _tr("Tethys"), "Dione": _tr("Dione"), "Rhea": _tr("Rhea"),
            "Titan": _tr("Titan")}.get(name, name)


def channel_name(ch: str) -> str:
    return _tr("Colour") if ch == "RGB" else ch


def system_name(key: str, system: str) -> str:
    if system:
        return _tr("System {0}").format(system)
    return _tr("Carrington") if key == "sun" else _tr("Planet")


def spin_name(key: str, spin: str) -> str:
    if spin == "belts":
        return _tr("As the Sun's surface turns") if key == "sun" else _tr("As the clouds turn (by latitude)")
    return system_name(key, spin) if spin else _tr("As one solid globe")


# ---------------------------------------------------------------------------
# work in the background
# ---------------------------------------------------------------------------

# every thread stays referenced here until it has ended, also when its window
# is closed first (a QThread destroyed while running aborts the process)
_RUNNING: set = set()


def _forget(job):
    job.wait()
    _RUNNING.discard(job)


class Job(QThread):
    """Runs fn(progress, cancelled) away from the window."""
    progressed = pyqtSignal(float)
    done = pyqtSignal(object)
    failed = pyqtSignal(str)                  # "" = cancelled

    def __init__(self, fn):
        super().__init__(None)                # parent None: Qt lifetime rule
        self._fn = fn
        self._cancel = False
        self._shown = -1.0
        _RUNNING.add(self)
        self.finished.connect(lambda j=self: _forget(j))

    def cancel(self):
        self._cancel = True

    def _progress(self, f):
        f = float(f)
        if f >= 1.0 or f < self._shown or f - self._shown > 0.01:
            self._shown = f
            self.progressed.emit(f)

    def run(self):
        try:
            r = self._fn(self._progress, lambda: self._cancel)
        except I.Cancelled:
            self.failed.emit("")
        except I.FitError as e:
            self.failed.emit(fit_error_text(e))
        except Exception as e:                # the worker owns its errors: log here, tell the window
            traceback.print_exc()
            self.failed.emit(_tr("Unexpected error: {0}").format(e))
        else:
            if self._cancel:
                self.failed.emit("")
            else:
                self.done.emit(r)
        finally:
            self._fn = None


def fit_error_text(e) -> str:
    return {"No planet found in this image.": _tr("No planet found in this image."),
            "The planet is too small in this image to measure.":
                _tr("The planet is too small in this image to measure."),
            "The outline did not settle on the planet. Place it by hand.":
                _tr("The outline did not settle on the planet. Place it by hand.")}.get(str(e), str(e))


# ---------------------------------------------------------------------------
# small widgets
# ---------------------------------------------------------------------------

def _utc_zone() -> QTimeZone:
    try:
        return QTimeZone.utc()                # Qt 6.5+
    except AttributeError:
        return QTimeZone(b"UTC")


def time_edit(seconds=True) -> QDateTimeEdit:
    w = QDateTimeEdit()
    w.setDisplayFormat("yyyy-MM-dd  HH:mm:ss" if seconds else "yyyy-MM-dd  HH:mm")
    try:
        w.setTimeZone(_utc_zone())            # Qt 6.7+
    except AttributeError:
        w.setTimeSpec(Qt.TimeSpec.UTC)
    w.setCalendarPopup(True)
    return w


def set_time(w: QDateTimeEdit, t: _dt.datetime):
    q = QDateTime(QDate(t.year, t.month, t.day), QTime(t.hour, t.minute, t.second, t.microsecond // 1000), _utc_zone())
    w.setDateTime(q)


def get_time(w: QDateTimeEdit) -> _dt.datetime:
    d, t = w.date(), w.time()
    return _dt.datetime(d.year(), d.month(), d.day(), t.hour(), t.minute(), t.second(), t.msec() * 1000)


def utc_now() -> _dt.datetime:
    return _dt.datetime.now(_dt.timezone.utc).replace(tzinfo=None, microsecond=0)


def local_text(t: _dt.datetime, fmt="%Y-%m-%d %H:%M") -> str:
    return t.replace(tzinfo=_dt.timezone.utc).astimezone().strftime(fmt)


def dspin(lo, hi, dec, step, val, suffix="", tip="") -> QDoubleSpinBox:
    w = QDoubleSpinBox()
    w.setRange(lo, hi)
    w.setDecimals(dec)
    w.setSingleStep(step)
    w.setValue(val)
    if suffix:
        w.setSuffix(suffix)
    if tip:
        w.setToolTip(tip)
    return w


def ispin(lo, hi, step, val, suffix="", tip="") -> QSpinBox:
    w = QSpinBox()
    w.setRange(lo, hi)
    w.setSingleStep(step)
    w.setValue(val)
    if suffix:
        w.setSuffix(suffix)
    if tip:
        w.setToolTip(tip)
    return w


def add_row(form: QFormLayout, text: str, w):
    form.addRow(text, w)
    lbl = form.labelForField(w)
    if lbl is not None and isinstance(w, QWidget):
        lbl.setToolTip(w.toolTip())


def note(text="") -> QLabel:
    w = QLabel(text)
    w.setWordWrap(True)
    soft_text(w, "font-size: 11px;")
    return w


def column() -> tuple:
    """A settings column that scrolls when the window is short -> (scroll area, its layout)"""
    w = QWidget()
    lay = QVBoxLayout(w)
    lay.setContentsMargins(4, 6, 8, 6)
    sc = SettingsScroll()
    sc.setWidget(w)
    return sc, lay


def grid_combo(step=30) -> QComboBox:
    """How close together longitude and latitude lines are; 0 = none."""
    c = QComboBox()
    c.addItem(_tr("No grid"), 0)
    for s in (30, 15, 10):
        c.addItem(_tr("Grid every {0}°").format(s), s)
    c.setCurrentIndex(c.findData(step))
    return c


def name_grid(combo: QComboBox, key: str, system: str):
    """Say which longitudes the grid shows, where there is a choice."""
    t = _tr("Lines of longitude and latitude")
    if len(G.BODIES[key].systems) > 1:
        t += "\n" + _tr("Longitudes: {0}").format(system_name(key, system))
    combo.setToolTip(t)


def split(left: QWidget, right: QWidget, sizes=(340, 820)) -> QSplitter:
    sp = QSplitter(Qt.Orientation.Horizontal)
    sp.addWidget(left)
    sp.addWidget(right)
    sp.setStretchFactor(0, 0)
    sp.setStretchFactor(1, 1)
    sp.setCollapsible(0, False)
    sp.setCollapsible(1, False)
    sp.setSizes(list(sizes))
    return sp


class Table(QTableWidget):
    """A plain read-only table whose rows can be saved as CSV."""

    def __init__(self, heads=()):
        super().__init__(0, len(heads))
        self.set_heads(heads)
        self.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.setAlternatingRowColors(True)
        self.verticalHeader().setVisible(False)
        self.verticalHeader().setDefaultSectionSize(self.fontMetrics().height() + 7)
        self.setMinimumHeight(110)

    def set_heads(self, heads):
        self.setColumnCount(len(heads))
        self.setHorizontalHeaderLabels(list(heads))
        self.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.horizontalHeader().setStretchLastSection(True)

    def fill(self, rows, data=None, dim=None):
        self.setUpdatesEnabled(False)
        try:
            self.setRowCount(len(rows))
            for i, r in enumerate(rows):
                for j, v in enumerate(r):
                    it = QTableWidgetItem(str(v))
                    if data is not None and j == 0:
                        it.setData(Qt.ItemDataRole.UserRole, data[i])
                    if dim is not None and dim[i]:
                        it.setForeground(self.palette().color(self.palette().ColorGroup.Disabled,
                                                              self.palette().ColorRole.Text))
                    self.setItem(i, j, it)
        finally:
            self.setUpdatesEnabled(True)

    def row_data(self, i):
        it = self.item(i, 0)
        return None if it is None else it.data(Qt.ItemDataRole.UserRole)

    def rows(self):
        heads = [self.horizontalHeaderItem(j).text() for j in range(self.columnCount())]
        return [heads] + [[self.item(i, j).text() if self.item(i, j) else "" for j in range(self.columnCount())]
                          for i in range(self.rowCount())]

    def keyPressEvent(self, e):
        if e.matches(e.StandardKey.Copy) if hasattr(e, "StandardKey") else (
                e.key() == Qt.Key.Key_C and e.modifiers() & Qt.KeyboardModifier.ControlModifier):
            sel = sorted({i.row() for i in self.selectedIndexes()})
            rows = self.rows()
            QGuiApplication.clipboard().setText("\n".join("\t".join(rows[i + 1]) for i in sel))
            return
        super().keyPressEvent(e)


def save_rows(parent, rows, name) -> str:
    """Ask for a file and write the rows as CSV. -> path or ''"""
    path, _f = QFileDialog.getSaveFileName(parent, _tr("Save CSV"), name, _tr("CSV files (*.csv)"))
    if not path:
        return ""
    if not path.lower().endswith(".csv"):
        path += ".csv"
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        csv.writer(f).writerows(rows)
    return path


def hm(hours: float) -> str:
    h = float(hours) % 24.0
    m = int(round(h * 60.0)) % 1440
    return "%02dh %02dm" % (m // 60, m % 60)


def dm(deg: float) -> str:
    s = "-" if deg < 0 else "+"
    a = int(round(abs(deg) * 60.0))
    return "%s%02d° %02d′" % (s, a // 60, a % 60)


def sky_text(sun_alt) -> str:
    """How dark the sky is, from the Sun's altitude."""
    if sun_alt is None:
        return ""
    if sun_alt > -0.8:
        return _tr("Day")
    return _tr("Twilight") if sun_alt > -12.0 else _tr("Night")


# ---------------------------------------------------------------------------
# images with their time and filter
# ---------------------------------------------------------------------------

def image_time(meta: dict, path: str = "", title: str = "") -> tuple:
    """When an image was taken (UTC), the middle of the capture if known.
    -> (datetime or None, where it came from)"""
    from setiastro.saspro import lunar_solver as LS
    from setiastro.saspro.planetary_metadata import parse_winjupos_stamp
    meta = meta or {}
    heads = [meta.get(k) for k in ("original_header", "fits_header", "header") if meta.get(k) is not None]
    for h in heads:
        t = LS._parse_iso(LS._header_get(h, "DATE-AVG") or "")
        if t is not None:
            return t, _tr("Middle of the capture, from the image header (DATE-AVG)")
    for h in heads:
        a = LS._parse_iso(LS._header_get(h, "DATE-OBS") or "")
        b = LS._parse_iso(LS._header_get(h, "DATE-END") or "")
        if a is not None and b is not None and 0 <= (b - a).total_seconds() < 6 * 3600:
            return a + (b - a) / 2, _tr("Middle of the capture, from the image header (DATE-OBS, DATE-END)")
    for src in (title, os.path.basename(str(path or "").split("::")[0])):
        t = parse_winjupos_stamp(src)
        if t is not None:
            return t.replace(tzinfo=None), _tr("WinJUPOS time in the name")
    t, src = LS.capture_time(meta, path or None)
    return t, LS.capture_time_text(src) if t is not None else _tr("No time found: enter it")


_CH_WORDS = {"r": "R", "red": "R", "g": "G", "green": "G", "b": "B", "blue": "B", "l": "L", "lum": "L",
             "luminance": "L", "ir": "IR", "uv": "UV", "ch4": "CH4", "methane": "CH4", "ir642": "IR", "ir685": "IR",
             "ir742": "IR", "ir807": "IR", "ir850": "IR"}


def image_channel(image, meta: dict, *names) -> str:
    if np.ndim(image) == 3 and np.shape(image)[2] >= 3:
        return "RGB"
    from setiastro.saspro import lunar_solver as LS
    words = []
    for k in ("original_header", "fits_header", "header"):
        if (meta or {}).get(k) is not None:
            words.append(str(LS._header_get(meta[k], "FILTER") or ""))
    words += [os.path.splitext(os.path.basename(str(n or "")))[0] for n in names]
    for w in words:
        for t in reversed(re.split(r"[^a-z0-9]+", w.lower())):
            if t in _CH_WORDS:
                return _CH_WORDS[t]
    return "L"


def image_planet(meta: dict, *names) -> str:
    """Planet key from the OBJECT card or a name, or ''."""
    from setiastro.saspro import lunar_solver as LS
    from setiastro.saspro.planetary_metadata import target_from_path
    for k in ("original_header", "fits_header", "header"):
        if (meta or {}).get(k) is not None:
            o = str(LS._header_get(meta[k], "OBJECT") or "").strip().lower()
            if o in KEYS:
                return o
    for n in names:
        t = (target_from_path(str(n)) or "").lower() if n else ""
        if t in KEYS:
            return t
    return ""


# ---------------------------------------------------------------------------
# Ephemeris tab
# ---------------------------------------------------------------------------

# The Great Red Spot's place: System II 91 deg on 2026-06-01, drifting +1.75 deg
# a month (Sky & Telescope's forecast for 2026). It wanders, so both are editable.
RED_SPOT = dict(system="II", lon=91.0, drift=1.75, epoch=_dt.datetime(2026, 6, 1), lat=-22.5, size=(11.0, 8.0))

# Where it was before that: (year, month, day, System II longitude, counted on past
# 360). Measured: JUPOS since 2010, Sky & Telescope / ALPO before, as collected by
# Project Pluto (projectpluto.com/grs_lon.txt).
RED_SPOT_PAST = (
    (1995, 5, 1, 42), (1995, 6, 1, 42), (1995, 9, 1, 49), (1996, 7, 1, 51), (1996, 8, 1, 51),
    (1996, 9, 1, 61), (1997, 5, 1, 62), (1998, 11, 1, 64), (1999, 12, 1, 66), (2000, 10, 1, 74),
    (2000, 11, 1, 76), (2001, 9, 1, 76), (2001, 10, 1, 77), (2002, 1, 1, 77), (2002, 2, 1, 80),
    (2003, 1, 1, 80), (2003, 9, 1, 84), (2003, 11, 1, 84), (2004, 10, 1, 94), (2004, 12, 1, 94),
    (2005, 1, 1, 98), (2005, 3, 1, 98), (2006, 3, 1, 104), (2006, 6, 1, 109), (2007, 5, 1, 114),
    (2008, 3, 1, 121), (2008, 7, 15, 127), (2009, 7, 15, 138), (2010, 10, 10, 156), (2011, 2, 1, 163),
    (2011, 8, 1, 168), (2012, 1, 1, 174), (2012, 8, 1, 182), (2013, 10, 1, 202), (2014, 2, 1, 209),
    (2014, 4, 1, 212), (2014, 9, 1, 216), (2015, 1, 1, 226), (2015, 5, 1, 227), (2015, 12, 1, 236),
    (2016, 4, 1, 244), (2016, 9, 1, 253), (2016, 12, 1, 258), (2017, 8, 1, 276), (2017, 10, 1, 280),
    (2018, 4, 1, 288), (2018, 6, 1, 288), (2018, 11, 1, 296), (2019, 1, 1, 300), (2019, 5, 1, 309),
    (2019, 7, 1, 313), (2019, 9, 1, 315), (2019, 11, 1, 320), (2020, 4, 1, 330), (2020, 8, 1, 339),
    (2020, 12, 1, 347), (2021, 4, 1, 357), (2021, 9, 1, 362), (2021, 12, 1, 365), (2022, 5, 1, 374),
    (2022, 11, 1, 386), (2024, 1, 1, 410), (2024, 10, 1, 421), (2025, 12, 1, 439),
)


def red_spot(t: _dt.datetime) -> tuple:
    """(longitude in System II, drift in degrees per 30 days, the date both are for)
    of the Great Red Spot around a time: measured for the past, then the forecast."""
    last = RED_SPOT["epoch"]
    if t >= last:
        return RED_SPOT["lon"], RED_SPOT["drift"], last
    days = [(_dt.datetime(y, m, d) - last).days for y, m, d, _l in RED_SPOT_PAST] + [0]
    lons = [r[3] for r in RED_SPOT_PAST] + [RED_SPOT["lon"] + 360.0]
    a = _dt.datetime(t.year, t.month, 1)
    b = _dt.datetime(t.year + t.month // 12, t.month % 12 + 1, 1)
    la, lb = np.interp([(a - last).days, (b - last).days], days, lons)
    return float(la) % 360.0, float(lb - la) / (b - a).days * 30.0, a


class EphemerisTab(QWidget):
    def __init__(self, dlg):
        super().__init__()
        self.d = dlg
        self._view = None
        self._tracks = []
        self._frame = None
        self._outline = None
        self._job = None
        self._again = False
        self._live = {}                       # which table holds results for which question
        self._from = None                     # (image, its time) the time above was taken from
        self._spot_hand = False               # the Red Spot's numbers were edited by hand
        self._draw = QTimer(self)
        self._draw.setSingleShot(True)
        self._draw.setInterval(15)
        self._draw.timeout.connect(self._redraw)
        self._wait = QTimer(self)
        self._wait.setSingleShot(True)
        self._wait.setInterval(350)
        self._wait.timeout.connect(self._fill_table)

        sc, left = column()
        gb = QGroupBox(_tr("Time (UTC)"))
        v = QVBoxLayout(gb)
        self.edit = time_edit()
        set_time(self.edit, utc_now())
        v.addWidget(self.edit)
        row = QHBoxLayout()
        self.btn_now = QPushButton(_tr("Now"))
        self.btn_back = QPushButton("◀")
        self.btn_back.setToolTip(_tr("One step back"))
        self.btn_fwd = QPushButton("▶")
        self.btn_fwd.setToolTip(_tr("One step forward"))
        for b in (self.btn_back, self.btn_fwd):
            b.setAutoRepeat(True)
            b.setMaximumWidth(40)
        self.cmb_step = QComboBox()
        for t, k in ((_tr("1 minute"), 1.0), (_tr("10 minutes"), 10.0), (_tr("1 hour"), 60.0),
                     (_tr("1 turn of the planet"), 0.0), (_tr("1 day"), 1440.0), (_tr("10 days"), 14400.0)):
            self.cmb_step.addItem(t, k)
        self.cmb_step.setCurrentIndex(1)
        self.cmb_step.setToolTip(_tr("How far the arrows move the time"))
        row.addWidget(self.btn_now)
        row.addWidget(self.btn_back)
        row.addWidget(self.cmb_step, 1)
        row.addWidget(self.btn_fwd)
        v.addLayout(row)
        self.lbl_local = note()
        v.addWidget(self.lbl_local)
        self.btn_image = QPushButton(_tr("Time of the Selected Image"))
        self.btn_image.setToolTip(_tr("Show the planet at the time of the image selected in the Images tab"))
        self.btn_image.hide()
        v.addWidget(self.btn_image, 0, Qt.AlignmentFlag.AlignLeft)
        self.lbl_image = note()
        self.lbl_image.hide()
        v.addWidget(self.lbl_image)
        left.addWidget(gb)

        gb = QGroupBox(_tr("Picture"))
        v = QVBoxLayout(gb)
        self.cmb_up = QComboBox()
        for t, k in ((_tr("Sky north up"), "sky"), (_tr("Sky south up"), "skys"), (_tr("Planet's north up"), "planet"),
                     (_tr("Planet's south up"), "planets")):
            self.cmb_up.addItem(t, k)
        v.addWidget(self.cmb_up)
        self.chk_mirror = QCheckBox(_tr("Mirror image"))
        self.chk_mirror.setToolTip(_tr("As seen through a star diagonal, or in a camera behind an odd number of mirrors"))
        v.addWidget(self.chk_mirror)
        self.cmb_grid = grid_combo()
        v.addWidget(self.cmb_grid)
        self.chk_moons = QCheckBox(_tr("Satellites and their shadows"))
        self.chk_moons.setChecked(True)
        v.addWidget(self.chk_moons)
        self.chk_wide = QCheckBox(_tr("Zoom out to the satellites"))
        v.addWidget(self.chk_wide)
        self.chk_mark = QCheckBox(_tr("Mark the chosen feature"))
        self.chk_mark.setChecked(True)
        self.chk_mark.setToolTip(_tr("The feature chosen below, under “Feature on the Meridian”"))
        v.addWidget(self.chk_mark)
        left.addWidget(gb)

        self.values = Table((_tr("Value"), ""))
        self.values.horizontalHeader().setVisible(False)
        self.values.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.values.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        left.addWidget(self.values)
        b = QPushButton(_tr("Copy Values"))
        b.clicked.connect(self._copy)
        left.addWidget(b, 0, Qt.AlignmentFlag.AlignLeft)
        left.addStretch(1)

        self.canvas = PlanetCanvas()
        self.canvas.margin = (8.0, 14.0)
        self.canvas.painter = self._paint
        self.canvas.setToolTip(_tr("Wheel: zoom. Drag: pan. Double-click: fit."))
        self.lbl_hover = note(" ")
        top = QWidget()
        tv = QVBoxLayout(top)
        tv.setContentsMargins(0, 0, 0, 0)
        tv.addWidget(self.canvas, 1)
        bar = QHBoxLayout()
        self.zoombar = self.d.zoom_bar(self, self.canvas)
        bar.addWidget(self.zoombar)
        bar.addWidget(self.lbl_hover, 1)
        tv.addLayout(bar)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._feature_page(), _tr("Feature on the Meridian"))
        self.page_moons = self._moons_page()
        self.tabs.addTab(self.page_moons, _tr("Satellite Events"))
        self.tabs.addTab(self._table_page(), _tr("Ephemeris Table"))
        vs = QSplitter(Qt.Orientation.Vertical)
        vs.addWidget(top)
        vs.addWidget(self.tabs)
        vs.setStretchFactor(0, 3)
        vs.setStretchFactor(1, 2)
        vs.setSizes([430, 280])
        vs.setCollapsible(0, False)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(split(sc, vs))

        self.btn_now.clicked.connect(lambda: self.go(utc_now()))
        self.btn_image.clicked.connect(lambda: self.follow(self.d.images.current(), True))
        self.btn_back.clicked.connect(lambda: self._step(-1))
        self.btn_fwd.clicked.connect(lambda: self._step(1))
        self.edit.dateTimeChanged.connect(self._time_changed)
        self.cmb_up.currentIndexChanged.connect(lambda _i: self._refit())
        for c in (self.chk_mirror, self.chk_wide):
            c.toggled.connect(lambda _on: self._refit())
        self.cmb_grid.currentIndexChanged.connect(lambda _i: self._redraw())
        for c in (self.chk_moons, self.chk_mark):
            c.toggled.connect(lambda _on: self.canvas.update())
        self.tabs.currentChanged.connect(lambda _i: self._ask())
        self.canvas.hovered.connect(self._hover)
        self.canvas.left_area.connect(lambda: self.lbl_hover.setText(" "))

    # ---- pages ----
    def _feature_page(self):
        w = QWidget()
        v = QVBoxLayout(w)
        r = QHBoxLayout()
        self.cmb_feat = QComboBox()
        self.cmb_feat.setMinimumContentsLength(16)
        self.cmb_feat.setToolTip(_tr("The Great Red Spot, a feature you have measured in the Measure and Report tab (with the "
                                     "drift measured for it), or any longitude"))
        self.sp_lon = dspin(0, 359.9, 1, 1.0, 0.0, "°", _tr("Its longitude on the date beside it"))
        self.sp_lon.setWrapping(True)
        self.cmb_sys = QComboBox()
        self.cmb_sys.setToolTip(_tr("The longitude system the number is in"))
        self.sp_drift = dspin(-400, 400, 2, 0.5, 0.0, _tr("° / 30 days"),
                              _tr("How its longitude changes in that system. 0 for a fixed feature."))
        self.ed_epoch = time_edit(False)
        self.ed_epoch.setDisplayFormat("yyyy-MM-dd")
        self.ed_epoch.setToolTip(_tr("The date the longitude is for"))
        for t, x in ((_tr("Feature:"), self.cmb_feat), (_tr("Longitude:"), self.sp_lon), ("", self.cmb_sys),
                     (_tr("on"), self.ed_epoch), (_tr("Drift:"), self.sp_drift)):
            if t:
                r.addWidget(QLabel(t))
            r.addWidget(x)
        r.addStretch(1)
        v.addLayout(r)
        r = QHBoxLayout()
        self.sp_days = ispin(1, 366, 1, 14, _tr(" days"), _tr("How many days to search from the time above"))
        self.sp_alt = ispin(-90, 89, 5, 20, "°", _tr("Leave out times when the planet is lower than this at your site"))
        self.chk_dark = QCheckBox(_tr("Dark sky only"))
        self.chk_dark.setChecked(True)
        self.chk_dark.setToolTip(_tr("Leave out times when the Sun is less than 6° below the horizon"))
        for t, x in ((_tr("Search:"), self.sp_days), (_tr("Planet higher than:"), self.sp_alt)):
            r.addWidget(QLabel(t))
            r.addWidget(x)
        r.addWidget(self.chk_dark)
        r.addStretch(1)
        b = QPushButton(_tr("Save CSV…"))
        b.clicked.connect(lambda: self.d.save_table(self.tab_feat, "meridian"))
        r.addWidget(b)
        v.addLayout(r)
        self.lbl_feat = note()
        v.addWidget(self.lbl_feat)
        self.tab_feat = Table((_tr("On the meridian (UTC)"), _tr("Local time"), _tr("Altitude"), _tr("Sky"),
                               _tr("Diameter"), _tr("Longitude")))
        self.tab_feat.setToolTip(_tr("Double-click a row to show that moment"))
        self.tab_feat.cellDoubleClicked.connect(lambda i, _j: self._go_row(self.tab_feat, i))
        v.addWidget(self.tab_feat, 1)
        self.cmb_feat.activated.connect(lambda _i: self._feature_chosen())
        for s in (self.sp_lon.valueChanged, self.sp_drift.valueChanged, self.cmb_sys.currentIndexChanged,
                  self.ed_epoch.dateTimeChanged, self.sp_days.valueChanged, self.sp_alt.valueChanged,
                  self.chk_dark.toggled):
            s.connect(lambda *_a: self._ask())
        for s in (self.sp_lon.valueChanged, self.sp_drift.valueChanged, self.cmb_sys.currentIndexChanged,
                  self.ed_epoch.dateTimeChanged):
            s.connect(self._feature_edited)
        return w

    def _moons_page(self):
        w = QWidget()
        v = QVBoxLayout(w)
        r = QHBoxLayout()
        self.sp_mdays = ispin(1, 30, 1, 3, _tr(" days"), _tr("How many days to search from the time above"))
        self.chk_mvis = QCheckBox(_tr("Only when it can be seen"))
        self.chk_mvis.setToolTip(_tr("The planet above your horizon and the Sun at least 6° below it"))
        r.addWidget(QLabel(_tr("Search:")))
        r.addWidget(self.sp_mdays)
        r.addWidget(self.chk_mvis)
        r.addStretch(1)
        b = QPushButton(_tr("Save CSV…"))
        b.clicked.connect(lambda: self.d.save_table(self.tab_moons, "satellites"))
        r.addWidget(b)
        v.addLayout(r)
        self.lbl_moons = note()
        v.addWidget(self.lbl_moons)
        self.tab_moons = Table((_tr("Time (UTC)"), _tr("Local time"), _tr("Satellite"), _tr("Event"), _tr("Altitude"),
                                _tr("Sky")))
        self.tab_moons.setToolTip(_tr("Double-click a row to show that moment"))
        self.tab_moons.cellDoubleClicked.connect(lambda i, _j: self._go_row(self.tab_moons, i))
        v.addWidget(self.tab_moons, 1)
        self.sp_mdays.valueChanged.connect(lambda _v: self._ask())
        self.chk_mvis.toggled.connect(lambda _v: self._ask())
        return w

    def _table_page(self):
        w = QWidget()
        v = QVBoxLayout(w)
        r = QHBoxLayout()
        self.cmb_every = QComboBox()
        for t, k in ((_tr("10 minutes"), 10.0), (_tr("1 hour"), 60.0), (_tr("1 day"), 1440.0), (_tr("5 days"), 7200.0),
                     (_tr("30 days"), 43200.0)):
            self.cmb_every.addItem(t, k)
        self.cmb_every.setCurrentIndex(2)
        self.sp_rows = ispin(2, 2000, 10, 30, "", _tr("Number of rows"))
        r.addWidget(QLabel(_tr("A row every:")))
        r.addWidget(self.cmb_every)
        r.addWidget(QLabel(_tr("Rows:")))
        r.addWidget(self.sp_rows)
        r.addStretch(1)
        b = QPushButton(_tr("Save CSV…"))
        b.clicked.connect(lambda: self.d.save_table(self.tab_eph, "ephemeris"))
        r.addWidget(b)
        v.addLayout(r)
        self.tab_eph = Table(())
        self.tab_eph.setToolTip(_tr("Double-click a row to show that moment"))
        self.tab_eph.cellDoubleClicked.connect(lambda i, _j: self._go_row(self.tab_eph, i))
        v.addWidget(self.tab_eph, 1)
        self.cmb_every.currentIndexChanged.connect(lambda _i: self._ask())
        self.sp_rows.valueChanged.connect(lambda _v: self._ask())
        return w

    # ---- time ----
    def when(self) -> _dt.datetime:
        return get_time(self.edit)

    def go(self, t: _dt.datetime):
        set_time(self.edit, t)

    def _go_row(self, tab, i):
        t = tab.row_data(i)
        if t is not None:
            self.go(t)

    def _step(self, sgn):
        k = self.cmb_step.currentData()
        if not k:
            b = G.BODIES[self.d.key]
            k = 360.0 / abs(float(G.spin_rate(self.d.key, b.systems[0], 0.0))) * 1440.0
        self.go(self.when() + _dt.timedelta(minutes=sgn * k))

    def _time_changed(self, *_a):
        if self.cmb_feat.currentData() == "red_spot" and not self._spot_hand:
            self._place_spot()
        self._show_from()
        self._draw.start()
        self._ask()

    def _at_image(self) -> bool:
        return self._from is not None and abs((self.when() - self._from[1]).total_seconds()) < 1.0

    def follow(self, it, now=False):
        """Show the planet at an image's time: at once for a new image (now). Selecting
        another image only moves a time that came from an image, never one the user chose."""
        t = it.utc if it is not None else None
        if t is not None and (now or self._at_image()):
            self._from = (it, t)
            self.go(t)
        self._show_from()

    def _show_from(self):
        cur = self.d.images.current()
        if self._from is not None and self._from[0] not in self.d.items:
            self._from = None
        self.btn_image.setVisible(any(x.utc is not None for x in self.d.items))
        self.btn_image.setEnabled(cur is not None and cur.utc is not None)
        on = self._at_image()
        self.lbl_image.setVisible(on)
        if on:
            n = self._from[0].name            # a long name without spaces would widen the column
            self.lbl_image.setText(_tr("Follows the image selected in Images: {0}").format(
                self.lbl_image.fontMetrics().elidedText(n, Qt.TextElideMode.ElideMiddle, 250)))
            self.lbl_image.setToolTip(n)

    def planet_changed(self):
        name_grid(self.cmb_grid, self.d.key, G.BODIES[self.d.key].systems[0])
        b = G.BODIES[self.d.key]
        for w in (self.cmb_sys, self.sp_lon, self.sp_drift, self.ed_epoch):
            w.blockSignals(True)
        self.cmb_sys.clear()
        for s in b.systems:
            self.cmb_sys.addItem(system_name(self.d.key, s), s)
        self.cmb_sys.setVisible(len(b.systems) > 1)
        self.sp_lon.setValue(0.0)
        self.sp_drift.setValue(0.0)
        set_time(self.ed_epoch, self.when())
        for w in (self.cmb_sys, self.sp_lon, self.sp_drift, self.ed_epoch):
            w.blockSignals(False)
        moons = self.d.key in M.MOONS
        self.tabs.setTabVisible(self.tabs.indexOf(self.page_moons), moons)
        self.chk_moons.setVisible(moons)
        self.chk_wide.setVisible(moons)
        self.features_changed(first=True)
        self._refit()
        self._ask()

    def site_changed(self):
        self._draw.start()
        self._ask()

    # ---- features ----
    def features_changed(self, first=False):
        """Fill the feature list: the Red Spot, what the user has measured, any longitude."""
        keep = None if first else self.cmb_feat.currentData()
        self.cmb_feat.blockSignals(True)
        self.cmb_feat.clear()
        if self.d.key == "jupiter":
            self.cmb_feat.addItem(_tr("Great Red Spot"), "red_spot")
        for f in self.d.store.features(self.d.key):
            self.cmb_feat.addItem(f, "m:" + f)
        self.cmb_feat.addItem(_tr("Any longitude"), "any")
        i = self.cmb_feat.findData(keep)
        self.cmb_feat.setCurrentIndex(max(0, i))
        self.cmb_feat.blockSignals(False)
        if first or i < 0:
            self._feature_chosen()

    def choose_feature(self, name):
        i = self.cmb_feat.findData("m:" + name)
        if i >= 0:
            self.cmb_feat.setCurrentIndex(i)
            self._feature_chosen()

    def _feature_chosen(self):
        k = self.cmb_feat.currentData()
        self._spot_hand = False
        if k == "red_spot":
            self._place_spot()
        elif isinstance(k, str) and k.startswith("m:"):
            sysid = self.d.feature_system(k[2:])
            fit = self.d.store.drift(self.d.key, k[2:], sysid)
            rows = self.d.store.of(self.d.key, k[2:])
            if fit is not None and fit["days"][-1] >= 2.0:
                last = fit["epoch"] + _dt.timedelta(days=float(fit["days"][-1]))
                self._set_feature(fit["lon0"] + fit["rate"] * float(fit["days"][-1]), sysid, fit["drift"], last)
            elif rows:
                self._set_feature(rows[-1]["lon"].get(sysid, 0.0), sysid, 0.0, G._naive_utc(rows[-1]["utc"]))
        self._ask()

    def _place_spot(self):
        lon, drift, epoch = red_spot(self.when())
        if epoch != get_time(self.ed_epoch) or self.cmb_sys.currentData() != RED_SPOT["system"] \
                or abs(self.sp_lon.value() - lon) > 0.06:
            self._set_feature(lon, RED_SPOT["system"], drift, epoch)

    def _feature_edited(self, *_a):
        self._spot_hand = True

    def _set_feature(self, lon, sysid, drift, epoch):
        ws = (self.sp_lon, self.cmb_sys, self.sp_drift, self.ed_epoch)
        for w in ws:
            w.blockSignals(True)
        self.sp_lon.setValue(round(float(lon) % 360.0, 1) % 360.0)
        self.cmb_sys.setCurrentIndex(max(0, self.cmb_sys.findData(sysid)))
        self.sp_drift.setValue(float(drift))
        set_time(self.ed_epoch, epoch.replace(hour=0, minute=0, second=0, microsecond=0))
        for w in ws:
            w.blockSignals(False)

    def _feature_now(self, t):
        """(system, longitude) of the chosen feature at a time."""
        d = (t - get_time(self.ed_epoch)).total_seconds() / 86400.0
        return self.cmb_sys.currentData() or "", (self.sp_lon.value() + self.sp_drift.value() / 30.0 * d) % 360.0

    # ---- picture ----
    def _refit(self):
        self._keep = False
        self._draw.start()

    _keep = False

    def _north(self, view) -> tuple:
        mir = self.chk_mirror.isChecked()
        k = self.cmb_up.currentData()
        a = -view.pole_pa if k.startswith("sky") else 0.0
        if k.endswith("s"):
            a += 180.0
        return (-a if mir else a), mir

    def _redraw(self):
        if self.d.closed:
            return
        t = self.when()
        try:
            s = G.ViewSeries(self.d.key, [t], self.d.site())
            v = s[0]
        except Exception as e:                # a date far outside the ephemeris
            traceback.print_exc()
            self.d.say(_tr("Unexpected error: {0}").format(e))
            return
        self._view = v
        self._tracks = M.tracks(s) if self.d.key in M.MOONS and M.valid(t) else []
        north, mir = self._north(v)
        r = 150.0
        ext = (G.RING_OUT if v.body.rings else 1.0) * 1.12
        pw = ph = int(2 * ext * r) | 1
        wide = self.chk_wide.isChecked() and self.chk_wide.isVisibleTo(self) and bool(self._tracks)
        scene = None
        if wide:
            far = {"jupiter": 27.5, "saturn": 21.5}[self.d.key]
            fr = G.DiskFrame(0, 0, r, north, mir)
            pts = np.array([self._sky_xy(fr, a * (1 if b > 0 else -1), c) for a in (far,) for b in (1, -1)
                            for c in (-far * 0.12, far * 0.12)])
            W = max(pw, 2 * float(np.abs(pts[:, 0]).max()))
            H = max(ph, 2 * float(np.abs(pts[:, 1]).max()))
            scene = (W, H)
        x0, y0 = ((scene[0] - pw) / 2, (scene[1] - ph) / 2) if scene else (0.0, 0.0)
        pic = I.draw_planet(v, G.DiskFrame((pw - 1) / 2.0, (ph - 1) / 2.0, r, north, mir), (ph, pw), ss=2 if v.body.rings else 1)
        self._frame = G.DiskFrame(x0 + (pw - 1) / 2.0, y0 + (ph - 1) / 2.0, r, north, mir)
        self._outline = I.outline(v, self._frame)
        self._grid = I.grid(v, self._frame, self.cmb_grid.currentData(), v.body.systems[0])
        self.canvas.set_picture(to_qimage((pic * 255 + 0.5).astype(np.uint8)), scene=scene,
                                rect=(x0, y0, pw, ph) if scene else None, keep_view=self._keep)
        self._keep = True
        self.lbl_local.setText(_tr("Local time: {0}").format(local_text(t, "%Y-%m-%d %H:%M:%S")))
        self._fill_values(s, v)

    @staticmethod
    def _sky_xy(f: G.DiskFrame, right, up):
        t = math.radians(f.north)
        m = -1.0 if f.mirror else 1.0
        a, b = m * right * f.r, up * f.r
        return f.cx + a * math.cos(t) + b * math.sin(t), f.cy + a * math.sin(t) - b * math.cos(t)

    def _paint(self, p: QPainter, m):
        if self._view is None or self._frame is None:
            return
        v, f = self._view, self._frame
        small = f.r * m.s < 26
        if self.cmb_grid.currentData() and not small:
            paint_grid(p, m, *self._grid, f, 95)
            p.setPen(QPen(QColor(150, 200, 255, 210), 1.2))
            for nm in ("equator", "meridian"):
                for x, y in self._outline[nm]:
                    m.line(p, x, y)
        if not small:
            for nm, (_x, _y, _vis, lx, ly) in self._outline["poles"].items():
                label(p, m.point(lx, ly), nm, LIMB, 13)
        cam = G.DiskCamera(v, f)
        if self.chk_moons.isVisibleTo(self) and self.chk_moons.isChecked():
            taken = []
            for t in self._tracks:
                P = t.shadow[0]
                if np.isfinite(P[0]) and bool(cam.visible(P)):
                    x, y, _z = cam.project(P)
                    p.setPen(QPen(SHADOW, 1.0))
                    p.setBrush(QColor(0, 0, 0))
                    q = max(2.0, t.radius * f.r * m.s)
                    p.drawEllipse(m.point(x, y), q, q)
                x, y = self._sky_xy(f, *t.sky[0])
                pt = m.point(x, y)
                hid = (t.rho[0] < 1.0 and t.depth[0] < 0) or (t.rho_sun[0] < 1.0 and t.depth_sun[0] < 0)
                q = max(2.4, t.radius * f.r * m.s)
                p.setPen(QPen(QColor(170, 170, 170), 1.0, Qt.PenStyle.DotLine if hid else Qt.PenStyle.SolidLine))
                p.setBrush(Qt.BrushStyle.NoBrush if hid else QColor(235, 230, 215))
                p.drawEllipse(pt, q, q)
                ly = pt.y() + q + 9
                for a, b in taken:            # two close satellites: names one under the other
                    if abs(a - pt.x()) < 52 and abs(b - ly) < 12:
                        ly = b + 12
                taken.append((pt.x(), ly))
                label(p, QPointF(pt.x(), ly), moon_name(t.name), QColor(150, 150, 150) if hid else QColor(235, 230, 215))
            p.setBrush(Qt.BrushStyle.NoBrush)
        if self.chk_mark.isChecked() and not small:
            self._paint_feature(p, m, cam)
        self._paint_compass(p, v, f)

    def _paint_feature(self, p, m, cam):
        v = self._view
        sysid, lon = self._feature_now(self.when())
        if sysid not in v.W:
            return
        k = self.cmb_feat.currentData()
        if k == "red_spot":
            a = np.radians(np.linspace(0, 360, 41))
            w, h = RED_SPOT["size"]
            s = -1.0 if not v.body.east_positive else 1.0
            P = G.surface_points(RED_SPOT["lat"] + h / 2 * np.sin(a),
                                 G.angle_of_lon(v, sysid, lon) + s * w / 2 * np.cos(a), v.body.q)
            vis = cam.visible(P)
            if vis.any():
                x, y, _z = cam.project(P)
                X, Y = m(x, y)
                p.setPen(QPen(QColor(255, 130, 90), 1.3))
                p.setBrush(QColor(215, 95, 60, 150))
                if vis.all():
                    p.drawPolygon(QPolygonF([QPointF(float(i), float(j)) for i, j in zip(X, Y)]))
                else:
                    m.line(p, np.where(vis, x, np.nan), np.where(vis, y, np.nan))
                p.setBrush(Qt.BrushStyle.NoBrush)
            return
        la = np.linspace(-90, 90, 91)
        P = G.surface_points(la, np.full_like(la, float(G.angle_of_lon(v, sysid, lon))), v.body.q)
        x, y, _z = cam.project(P)
        ok = cam.visible(P)
        p.setPen(QPen(MARK, 1.3, Qt.PenStyle.DashLine))
        m.line(p, np.where(ok, x, np.nan), np.where(ok, y, np.nan))

    def _paint_compass(self, p, v, f):
        """Sky north and east, in the corner."""
        s = -1.0 if f.mirror else 1.0
        n = math.radians(f.north + s * v.pole_pa)
        c = QPointF(40, self.canvas.height() - 40)
        for ang, t in ((n, "N"), (n - s * math.pi / 2, "E")):
            d = QPointF(math.sin(ang), -math.cos(ang))
            p.setPen(QPen(QColor(200, 200, 200), 1.2))
            p.drawLine(c, c + d * 20)
            label(p, c + d * 29, t, QColor(215, 215, 215), 11)

    def _hover(self, x, y):
        if self._view is None or self._frame is None:
            return
        pos = I.position_at(self._view, self._frame, x, y)
        self.lbl_hover.setText(" " if pos is None else position_text(self.d.key, pos))

    # ---- values ----
    def _fill_values(self, s, v):
        rows = [(_tr("Central meridian") if not sy else _tr("Central meridian, {0}").format(system_name(self.d.key, sy)),
                 "%.1f°" % v.cm[sy]) for sy in sorted(v.body.systems)]
        sun = self.d.key == "sun"
        rows.append((_tr("Tilt (latitude at the centre)"), "%+.1f°" % v.sub_lat_g))
        if not sun:
            rows.append((_tr("Latitude under the Sun"), "%+.1f°" % v.sun_lat_g))
        rows.append((_tr("Direction of the north pole"), "%.1f°" % v.pole_pa))
        rows.append((_tr("Apparent diameter"), "%.1f″" % v.diam_eq if v.body.q > 0.999 else
                     "%.1f″ × %.1f″" % (v.diam_eq, v.diam_pol)))
        if v.body.rings:
            rows.append((_tr("Rings"), "%.1f″ × %.1f″" % (v.diam_eq * G.RING_OUT,
                                                         v.diam_eq * G.RING_OUT * abs(math.sin(math.radians(v.sub_lat_c))))))
        if not sun:
            rows.append((_tr("Phase angle, lit part"), "%.1f°, %.1f %%" % (v.phase, 100 * v.illum)))
        rows.append((_tr("Magnitude"), "%.1f" % v.mag if np.isfinite(v.mag) else "–"))
        ls = G.mars_season(v)
        if ls is not None:
            rows.append((_tr("Season on Mars (Ls)"), "%.1f°, %s" % (ls, (
                _tr("northern spring"), _tr("northern summer"), _tr("northern autumn"),
                _tr("northern winter"))[int(ls // 90) % 4])))
        rows.append((_tr("Distance"), _tr("{0} au, light takes {1} min").format("%.4f" % v.dist_au, "%.1f" % v.light_min)))
        if not sun:
            rows.append((_tr("Elongation from the Sun"), "%.0f°, %s" % (
                v.elong, _tr("evening sky") if v.elong_east else _tr("morning sky"))))
        rows.append((_tr("Right ascension, declination"), "%s, %s" % (hm(v.ra / 15.0), dm(v.dec))))
        if self.d.site() is not None:
            rows.append((_tr("Altitude, azimuth"), "%.0f°, %.0f°" % (v.altitude(), v.azimuth())))
            r = G.rise_transit_set(self.d.key, s.utc[0] - _dt.timedelta(hours=12), self.d.site())
            f = lambda t: "–" if t is None else local_text(t, "%H:%M")
            if r["always_up"]:
                txt = _tr("always up")
            elif r["never_up"]:
                txt = _tr("never up")
            else:
                txt = f(r["rise"]) + " / " + f(r["set"])
            rows.append((_tr("Rises / sets (local)"), txt))
            if not r["never_up"]:
                rows.append((_tr("Highest (local)"), "%s, %.0f°" % (f(r["transit"]), r["alt_max"])))
        self.values.fill(rows)
        self.values.setFixedHeight(sum(self.values.rowHeight(i) for i in range(len(rows))) + 4)
        self._value_rows = rows

    def _copy(self):
        t = ["%s, %s UTC" % (body_name(self.d.key), self.when().strftime("%Y-%m-%d %H:%M:%S"))]
        QGuiApplication.clipboard().setText("\n".join(t + ["%s: %s" % r for r in getattr(self, "_value_rows", [])]))
        self.d.say(_tr("Values copied."))

    # ---- tables ----
    def _ask(self):
        self.canvas.update()
        self._wait.start()

    def showEvent(self, e):
        super().showEvent(e)
        self._ask()

    def _question(self):
        """(what the visible table depends on, the function that answers it)"""
        key, site, t = self.d.key, self.d.site(), self.when()
        page = self.tabs.currentIndex()
        if page == 0:
            sysid, lon = self.cmb_sys.currentData() or "", self.sp_lon.value()
            ep, dr, days = get_time(self.ed_epoch), self.sp_drift.value() / 30.0, self.sp_days.value()
            q = ("feat", key, site, t, sysid, lon, ep, dr, days)
            return q, lambda: G.cm_passages(key, sysid, lon, t, days, site, drift_per_day=dr, drift_epoch=ep)
        if page == 1:
            days = self.sp_mdays.value()
            q = ("moons", key, site, t, days)
            return q, lambda: M.events(key, t, 24.0 * days, site) if M.valid(t) else None
        st, n = self.cmb_every.currentData(), self.sp_rows.value()
        q = ("eph", key, site, t, st, n)
        return q, lambda: G.ViewSeries(key, [t + _dt.timedelta(minutes=st * i) for i in range(n)], site)

    def _fill_table(self):
        if self.d.closed or not self.isVisible():
            return
        q, fn = self._question()
        if self._live.get(q[0], (None,))[0] == q:
            self._show_table(q[0], self._live[q[0]][1])      # only what is shown of it changed
            return
        if self._job is not None:
            self._again = True
            return
        j = Job(lambda _p, _c: fn())
        self._job = j
        j.done.connect(lambda r, j=j, q=q: self._table_done(j, q, r))
        j.failed.connect(lambda e, j=j: self._table_done(j, None, e))
        j.start()

    def _table_done(self, j, q, r):
        if j is not self._job:
            return
        self._job = None
        if self.d.closed:
            return
        if q is not None:
            self._live[q[0]] = (q, r)
            self._show_table(q[0], r)
        elif r:
            self.d.say(r)
        if self._again:
            self._again = False
            self._fill_table()

    def _show_table(self, kind, r):
        {"feat": self._show_feature, "moons": self._show_moons, "eph": self._show_ephemeris}[kind](r)

    def _show_feature(self, r):
        site = self.d.site() is not None
        alt, dark = self.sp_alt.value(), self.chk_dark.isChecked()
        good = [e for e in r if not site or (e.altitude >= alt and (not dark or e.sun_altitude <= -6.0))]
        sun = self.d.key == "sun"
        if sun and site:
            good = [e for e in r if e.altitude >= max(alt, 0)]
        rows = [(e.utc.strftime("%Y-%m-%d %H:%M"), local_text(e.utc), "%.0f°" % e.altitude if site else "–",
                 sky_text(e.sun_altitude) if site else "–", "%.1f″" % e.diam, "%.1f°" % e.lon) for e in good]
        self.tab_feat.fill(rows, [e.utc for e in good])
        self.chk_dark.setEnabled(site and not sun)
        self.sp_alt.setEnabled(site)
        t = _tr("Times when the longitude is in the middle of the disk: {0} in all, {1} of them visible.").format(
            len(r), len(good)) if site else _tr(
            "Times when the longitude is in the middle of the disk: {0}. Turn on the observing site to see which of "
            "them are visible from there.").format(len(r))
        if self.cmb_feat.currentData() == "red_spot":
            last = _dt.datetime(*RED_SPOT_PAST[-1][:3])
            t += " " + (_tr("The Red Spot's position here comes from measurements made at the time, good to a few degrees.")
                        if self.when() < last and not self._spot_hand else
                        _tr("The Red Spot wanders. Its position here is a published forecast for 2026; measure it in an "
                            "image and choose your own measurement for the best times."))
        self.lbl_feat.setText(t)

    def _show_moons(self, r):
        if r is None:
            self.tab_moons.fill([])
            self.lbl_moons.setText(_tr("Satellite positions are available for the years 2000 to 2045."))
            return
        site = self.d.site() is not None
        self.chk_mvis.setEnabled(site)
        if site and self.chk_mvis.isChecked():
            r = [e for e in r if e.altitude > 0 and e.sun_altitude <= -6.0]
        kinds = {("transit", True): _tr("starts to cross the disk"), ("transit", False): _tr("leaves the disk"),
                 ("shadow", True): _tr("shadow falls on the planet"), ("shadow", False): _tr("shadow leaves the planet"),
                 ("occultation", True): _tr("goes behind the planet"),
                 ("occultation", False): _tr("comes out from behind the planet"),
                 ("eclipse", True): _tr("goes into the planet's shadow"),
                 ("eclipse", False): _tr("comes out of the planet's shadow")}
        rows = [(e.utc.strftime("%Y-%m-%d %H:%M"), local_text(e.utc), moon_name(e.moon), kinds[(e.kind, e.begins)],
                 "%.0f°" % e.altitude if site else "–", sky_text(e.sun_altitude) if site else "–") for e in r]
        self.tab_moons.fill(rows, [e.utc for e in r])
        self.lbl_moons.setText(_tr("Times are for the middle of the satellite or shadow crossing the edge; they are good "
                                   "to a few minutes.") if r else _tr("No events in this span."))

    def _show_ephemeris(self, s):
        b = G.BODIES[self.d.key]
        sy = sorted(b.systems)
        heads = [_tr("Time (UTC)")] + ([_tr("CM {0}").format(x) if x else _tr("CM") for x in sy]) + [
            _tr("Tilt"), _tr("Pole"), _tr("Diameter"), _tr("Phase"), _tr("Magnitude"), _tr("Distance (au)"),
            _tr("RA"), _tr("Dec"), _tr("Elongation")]
        alt = s.altitude()
        sal = s.altitude("sun")
        if alt is not None:
            heads += [_tr("Altitude"), _tr("Sky")]
        drop = {_tr("Phase"), _tr("Elongation")} if self.d.key == "sun" else ()
        keep = [j for j, h in enumerate(heads) if h not in drop]
        rows = []
        for i, t in enumerate(s.utc):
            r = [t.strftime("%Y-%m-%d %H:%M")] + ["%.1f°" % s.cm[x][i] for x in sy] + [
                "%+.1f°" % s.sub_lat_g[i], "%.1f°" % s.pole_pa[i], "%.2f″" % s.diam_eq[i], "%.1f°" % s.phase[i],
                "%.2f" % s.mag[i], "%.4f" % s.dist_au[i], hm(s.ra[i] / 15.0), dm(s.dec[i]), "%.0f°" % s.elong[i]]
            if alt is not None:
                r += ["%.0f°" % alt[i], sky_text(float(sal[i]))]
            rows.append([r[j] for j in keep])
        self.tab_eph.set_heads([heads[j] for j in keep])
        self.tab_eph.fill(rows, s.utc)

    def stop(self):
        self._draw.stop()
        self._wait.stop()
        if self._job is not None:
            self._job.cancel()
            self._job = None


def lat_text(la) -> str:
    la = float(la or 0.0)
    return "%.1f° %s" % (abs(la), "N" if la >= 0 else "S")


def position_text(key: str, pos: I.Position) -> str:
    sy = sorted(pos.lon)
    lon = ("   ".join("%s %.1f°" % (s, pos.lon[s]) for s in sy)) if len(sy) > 1 else "%.1f°" % pos.lon[sy[0]]
    return _tr("Longitude {0}   Latitude {1}").format(lon, lat_text(pos.lat_graphic))
