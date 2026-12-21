# whatsinmysky.py
from __future__ import annotations

# --- stdlib ---
import os
import re
import sys
import shutil
import threading
import warnings
import webbrowser
from datetime import datetime
from decimal import getcontext
from typing import Optional

# --- third-party ---
import numpy as np
import pandas as pd
import pytz
from astropy import units as u
from astropy.coordinates import SkyCoord, EarthLocation, AltAz, CIRS, get_sun, get_body
from astropy.time import Time
import erfa

# --- Qt / PyQt6 ---
from PyQt6 import sip
from PyQt6.QtCore import Qt, QThread, pyqtSignal, QSettings, QTimer, QCoreApplication
from PyQt6.QtGui import QIcon, QPixmap, QAction
from PyQt6.QtWidgets import (
    QDialog, QLabel, QLineEdit, QComboBox, QCheckBox, QRadioButton, QButtonGroup,
    QPushButton, QGridLayout, QTreeWidget, QTreeWidgetItem, QHeaderView, QFileDialog,
    QScrollArea, QInputDialog, QMessageBox, QWidget, QHBoxLayout, QVBoxLayout,
    QSplitter, QFrame, QTabWidget, QTextEdit, QMenu, QDoubleSpinBox, QToolTip
)
from setiastro.saspro.help_support import make_help_button
from setiastro.saspro.widgets.factory_reset import (
    make_reset_button, snapshot_controls, restore_controls)
from setiastro.saspro.widgets.guide_hint import point_at
try:
    import pyqtgraph as pg
    from setiastro.saspro.widgets.pg_guards import install_pg_guards
    install_pg_guards()             # right-click Plot Options must not raise
    _HAS_PG = True
except ImportError:
    _HAS_PG = False

from setiastro.saspro.altaz_field_rotation import AltAzFieldRotationDialog
from setiastro.saspro.equipment_profiles import EquipmentPicker, fov_deg

# ---------------------------------------------------
#  paths / globals
# ---------------------------------------------------
def _app_root() -> str:
    return getattr(sys, "_MEIPASS", os.path.dirname(__file__))

def imgs_path(*parts) -> str:
    return os.path.join(_app_root(), "imgs", *parts)

from setiastro.saspro.resources import get_icon_path


def _tr(text: str) -> str:
    return QCoreApplication.translate("Wims", text)


def _plot_mouse_tip(pw) -> None:
    """pyqtgraph's mouse controls, as a tooltip on the plot item (a
    QGraphicsView's own tooltip never shows)."""
    pw.getPlotItem().setToolTip(_tr(
        "Drag to pan, scroll the wheel to zoom. Right-click the plot and choose View All "
        "to see the whole plot again."))


getcontext().prec = 24
warnings.filterwarnings("ignore")

ATLAS_CATALOG_URL = "https://f005.backblazeb2.com/file/setiastro-atlas/catalog.json"

class AtlasCatalogThread(QThread):
    """Fetch the community atlas catalog.json in the background."""
    finished = pyqtSignal(list)   # list of atlas entries, or [] on failure
 
    def run(self):
        import urllib.request
        import json as _json
 
        for attempt in range(3):
            try:
                with urllib.request.urlopen(ATLAS_CATALOG_URL, timeout=8) as resp:
                    data = _json.loads(resp.read().decode("utf-8"))
                    entries = data if isinstance(data, list) else data.get("entries", [])
                    self.finished.emit(entries)
                    return
            except Exception:
                if attempt < 2:
                    import time
                    time.sleep(1.5)
        # All attempts failed — emit empty list silently
        self.finished.emit([])

# Telescopius object pages: https://telescopius.com/deep-sky-objects/<slug>.
# Slugs checked against the page titles 2026-12-01 (m-42, ngc-891, ic-1396a,
# sh2-155, ldn-1622, lbn-437, abell-2151, arp-273, c-23). PN G / PK
# designations have no page this way (404) and UGC slugs land on other
# objects, so those fall back to the planetarium.
TELESCOPIUS_OBJECT_URL = "https://telescopius.com/deep-sky-objects/{0}"
TELESCOPIUS_PLANETARIUM_URL = "https://telescopius.com/planetarium"
_TELESCOPIUS_SLUGS = (
    (re.compile(r"^M\s*0*(\d+)$"), "m-"),
    (re.compile(r"^NGC\s*0*(\d+[A-Z]?)$"), "ngc-"),
    (re.compile(r"^IC\s*0*(\d+[A-Z]?)$"), "ic-"),
    (re.compile(r"^SH\s*2\s*-?\s*0*(\d+)$"), "sh2-"),
    (re.compile(r"^LDN\s*0*(\d+)$"), "ldn-"),
    (re.compile(r"^LBN\s*0*(\d+)$"), "lbn-"),
    (re.compile(r"^(?:ABELL|ACO)\s*0*(\d+)$"), "abell-"),
    (re.compile(r"^ARP\s*0*(\d+)[A-Z]?$"), "arp-"),      # 'Arp 1A': the system's page
    (re.compile(r"^(?:CALDWELL|C)\s*0*(\d+)$"), "c-"),
    (re.compile(r"^VDB\s*0*(\d+)$"), "vdb-"),            # vdb-141, vdb-142 checked 2026-12-02
)


def _telescopius_slug(*names) -> str | None:
    """Telescopius page slug from a name or any of its alternative names
    ('M     42' -> 'm-42', 'Sh2-155' -> 'sh2-155'); None if none has one."""
    for text in names:
        for part in re.split(r"[,/;]", str(text or "")):
            n = re.sub(r"\s+", " ", part).strip().upper()
            for pat, prefix in _TELESCOPIUS_SLUGS:
                m = pat.match(n)
                if m:
                    return prefix + m.group(1).lower()
    return None


def _open_telescopius(parent, name, alt_name="") -> str:
    """Open the object's Telescopius page. Without one (PN G, PK, UGC...) open
    the planetarium with the name on the clipboard for its search. Returns
    a status line for the caller to show."""
    slug = _telescopius_slug(name, alt_name)
    label = re.sub(r"\s+", " ", str(name or "")).strip()      # 'M     33' -> 'M 33'
    if slug:
        webbrowser.open(TELESCOPIUS_OBJECT_URL.format(slug))
        return _tr("Opened {0} on Telescopius.").format(label)
    try:
        from PyQt6.QtWidgets import QApplication
        QApplication.clipboard().setText(label)
    except Exception:
        pass
    webbrowser.open(TELESCOPIUS_PLANETARIUM_URL)
    return _tr("Telescopius has no page link for {0}: its name is on the clipboard "
               "for the planetarium's search.").format(label)


def _ra_in_atlas(ra_deg: float, dec_deg: float, atlas_entries: list) -> bool:
    """
    Returns True if (ra_deg, dec_deg) falls within the bounding box of any
    atlas entry's four corner coordinates.
 
    Fast enough for thousands of WIMS objects against a small atlas catalog.
    Handles RA wrap-around at 0/360.
    """
    for entry in atlas_entries:
        c_ra  = entry.get("corners_ra",  [])
        c_dec = entry.get("corners_dec", [])
        if len(c_ra) != 4 or len(c_dec) != 4:
            # Fallback: use center + half-FOV bounding box
            ra_c   = entry.get("ra_center",  0.0)
            dec_c  = entry.get("dec_center", 0.0)
            fov_w  = entry.get("fov_w_deg",  0.0)
            fov_h  = entry.get("fov_h_deg",  0.0)
            if abs(dec_deg - dec_c) > fov_h / 2.0:
                continue
            # RA delta with wrap
            dra = abs(ra_deg - ra_c) % 360
            if dra > 180:
                dra = 360 - dra
            if dra <= fov_w / 2.0:
                return True
            continue
 
        dec_min = min(c_dec)
        dec_max = max(c_dec)
        if not (dec_min <= dec_deg <= dec_max):
            continue
 
        ra_min = min(c_ra)
        ra_max = max(c_ra)
        ra_span = ra_max - ra_min
 
        if ra_span > 180:
            # Footprint straddles 0/360 — check outside the gap
            if ra_deg >= ra_min or ra_deg <= ra_max:
                return True
        else:
            if ra_min <= ra_deg <= ra_max:
                return True
 
    return False


class WeeklyScoreThread(QThread):
    result_ready = pyqtSignal(list)   # list of (date_str, score, phase_pct)

    def __init__(self, ra_deg, dec_deg, lat, lon, center_date_str, tz_name,
                 days_before=7, days_after=7, horizon_points=None, min_alt=0.0):
        super().__init__()
        self.ra_deg          = ra_deg
        self.dec_deg         = dec_deg
        self.lat             = lat
        self.lon             = lon
        self.center_date_str = center_date_str
        self.tz_name         = tz_name
        self.days_before     = days_before
        self.days_after      = days_after
        self.horizon_points = horizon_points or []
        self.min_alt        = min_alt

    def run(self):
        from datetime import timedelta
        results = []
        try:
            center = datetime.strptime(self.center_date_str, "%Y-%m-%d")
            dates = [(center + timedelta(days=offset)).strftime("%Y-%m-%d")
                     for offset in range(-self.days_before, self.days_after + 1)]
            scored = _score_nights(self.ra_deg, self.dec_deg, self.lat, self.lon,
                                   dates, self.tz_name, horizon_points=self.horizon_points,
                                   min_alt=self.min_alt)
            results = [(d, s, p) for d, (s, p) in zip(dates, scored)]
        except Exception:
            pass
        self.result_ready.emit(results)

class ScoreChartDialog(QDialog):
    """Shows a bar/line chart of observability score across ±7 days."""

    def __init__(self, item_data: dict, observer: dict, parent=None):
        super().__init__(parent)
        self.item_data = item_data
        self.observer  = observer
        self._night    = _observer_night(observer)   # the night Score covers
        name = item_data.get("name", self.tr("Object"))
        self.setWindowTitle(self.tr("Weekly Score — {0}").format(name))
        self.resize(820, 420)
        self._thread = None
        self._build_ui()
        self._start_compute()

    def _build_ui(self):
        outer = QVBoxLayout(self)
        outer.setContentsMargins(10, 10, 10, 10)

        self.status_lbl = QLabel(self.tr("Computing scores…"))
        self.status_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        outer.addWidget(self.status_lbl)

        if _HAS_PG:
            self.plot = pg.PlotWidget()
            self.plot.setLabel("bottom", self.tr("Date"))
            self.plot.setLabel("left", self.tr("Score (0–100)"))
            self.plot.showGrid(x=True, y=True, alpha=0.3)
            self.plot.setYRange(0, 100, padding=0.05)
            _plot_mouse_tip(self.plot)
            outer.addWidget(self.plot, 1)
        else:
            self.text = QTextEdit()
            self.text.setReadOnly(True)
            outer.addWidget(self.text, 1)

        close_btn = QPushButton(self.tr("Close"))
        close_btn.clicked.connect(self.close)
        row = QHBoxLayout()
        row.addStretch()
        row.addWidget(close_btn)
        outer.addLayout(row)

    def _start_compute(self):
        self._thread = WeeklyScoreThread(
            self.item_data["ra"], self.item_data["dec"],
            self.observer["lat"], self.observer["lon"],
            self._night, self.observer["tz"],
            horizon_points=self.observer.get("horizon_points", []),
            min_alt=self.observer.get("min_alt", 0.0),
        )
        self._thread.result_ready.connect(self._on_results)
        self._thread.start()

    def _on_results(self, results):
        self.status_lbl.setText(
            self.tr("{0} — observability score over ±7 days  "
            "(40% altitude quality · 35% moon avoidance · 25% imaging window)").format(self.item_data.get('name','')))

        if not results:
            if not _HAS_PG:
                self.text.setPlainText(self.tr("No results."))
            return

        dates  = [r[0] for r in results]
        scores = [r[1] for r in results]
        phases = [r[2] for r in results]
        center = self._night

        if _HAS_PG:
            pw = self.plot
            pw.clear()

            # X axis: integer indices, label with dates
            xs = list(range(len(dates)))
            ticks = [(i, d[5:]) for i, d in enumerate(dates)]   # MM-DD
            pw.getAxis("bottom").setTicks([ticks])

            # Moon phase backdrop — light grey fill proportional to phase
            for i, phase in enumerate(phases):
                alpha = int(phase * 0.6)   # 0 = new moon (transparent), 60 = full
                pw.addItem(pg.LinearRegionItem(
                    values=(i - 0.4, i + 0.4),
                    orientation='vertical',
                    brush=pg.mkBrush(200, 200, 220, alpha),
                    pen=pg.mkPen(None),
                    movable=False,
                ))

            # Score bars
            bg = pg.BarGraphItem(
                x=xs, height=scores, width=0.6,
                brush=pg.mkBrush(80, 180, 255, 180),
                pen=pg.mkPen("w", width=0.5),
            )
            pw.addItem(bg)

            # Score line
            pw.plot(xs, scores,
                    pen=pg.mkPen("y", width=2),
                    symbol="o", symbolSize=6,
                    symbolBrush=pg.mkBrush("y"))

            # Highlight the target date
            try:
                ci = dates.index(center)
                pw.addLine(x=ci, pen=pg.mkPen("r", width=2,
                           style=Qt.PenStyle.DashLine))
            except ValueError:
                pass

            # Score labels above bars
            for i, (s, p) in enumerate(zip(scores, phases)):
                text = pg.TextItem(f"{s:.0f}\n🌙{p}%", anchor=(0.5, 1.0),
                                   color="w")
                text.setPos(i, s + 2)
                pw.addItem(text)

        else:
            lines = [self.tr("Date         Score  Moon%")]
            for d, s, p in results:
                marker = " ◀" if d == center else ""
                lines.append(f"{d}   {s:5.1f}  {p:3d}%{marker}")
            self.text.setPlainText("\n".join(lines))

class ObjectSearchThread(QThread):
    progress     = pyqtSignal(int)
    result_ready = pyqtSignal(list)

    def __init__(self, ra_deg, dec_deg, lat, lon, tz_name, start_date_str,
                 horizon_points=None, min_alt=0.0):
        super().__init__()
        self.ra_deg         = ra_deg
        self.dec_deg        = dec_deg
        self.lat            = lat
        self.lon            = lon
        self.tz_name        = tz_name
        self.start_date_str = start_date_str
        self.horizon_points = horizon_points or []
        self.min_alt        = min_alt

    def run(self):
        from datetime import timedelta

        try:
            start = datetime.strptime(self.start_date_str, "%Y-%m-%d")
            all_dates = [
                (start + timedelta(days=i)).strftime("%Y-%m-%d")
                for i in range(365)
            ]
            self.progress.emit(10)
            scored = _score_nights(self.ra_deg, self.dec_deg, self.lat, self.lon,
                                   all_dates, self.tz_name,
                                   horizon_points=self.horizon_points,
                                   min_alt=self.min_alt)
            ordered = [(d, s, p) for d, (s, p) in zip(all_dates, scored)]
            self.progress.emit(100)
            self.result_ready.emit(ordered)

        except Exception:
            self.progress.emit(100)
            self.result_ready.emit([])


class ObjectSearchResultDialog(QDialog):
    def __init__(self, obj_data: dict, observer: dict, yearly_results: list, parent=None):
        super().__init__(parent)
        self.obj_data       = obj_data
        self.observer       = observer
        self.yearly_results = yearly_results  # [(date_str, score, phase_pct), ...]
        name = obj_data.get("name", self.tr("Object"))
        self.setWindowTitle(self.tr("Object Search — {0}").format(name))
        self.resize(1000, 700)
        self._build_ui()

    def _build_ui(self):
        from collections import defaultdict
        import calendar

        outer = QVBoxLayout(self)
        outer.setContentsMargins(10, 10, 10, 10)
        outer.setSpacing(8)

        name = self.obj_data.get("name", "")
        ra   = self.obj_data.get("ra", 0.0)
        dec  = self.obj_data.get("dec", 0.0)

        # ── Summary header ────────────────────────────────────────────────
        best_date = ""
        if self.yearly_results:
            best       = max(self.yearly_results, key=lambda r: r[1])
            best_date  = best[0]
            best_score = best[1]
            best_dt    = datetime.strptime(best_date, "%Y-%m-%d")
            best_month = best_dt.strftime("%B %Y")

            month_scores = defaultdict(list)
            for d_str, score, _ in self.yearly_results:
                month_key = d_str[:7]
                month_scores[month_key].append(score)
            best_month_key = max(month_scores, key=lambda k: sum(month_scores[k]) / len(month_scores[k]))
            best_month_avg  = sum(month_scores[best_month_key]) / len(month_scores[best_month_key])
            bm_dt = datetime.strptime(best_month_key + "-01", "%Y-%m-%d")
            best_month_name = bm_dt.strftime("%B %Y")
            badge = _score_badge(best_score)
            month_badge = _score_badge(best_month_avg)
            summary = QLabel(self.tr(
                "<b>{0}</b>   RA {1:.3f}°  Dec {2:+.3f}°  |  "
                "Best night: <b>{3}</b> (score {4:.0f}/100 {5})  |  "
                "Best month: <b>{6}</b> (avg {7:.0f}/100 {8})"
            ).format(name, ra, dec, best_date, best_score, badge,
                     best_month_name, best_month_avg, month_badge))
        else:
            summary = QLabel(self.tr(
                "<b>{0}</b>   RA {1:.3f}°  Dec {2:+.3f}°  |  "
                "No observability data available."
            ).format(name, ra, dec))
        summary.setWordWrap(True)
        summary.setStyleSheet("font-size: 12px; padding: 4px;")
        outer.addWidget(summary)

        # ── Tabs ──────────────────────────────────────────────────────────
        tabs = QTabWidget()
        outer.addWidget(tabs, 1)

        # Tab 1: 12-month score chart
        if _HAS_PG and self.yearly_results:
            month_tab = QWidget()
            mt_lay = QVBoxLayout(month_tab)
            mt_lay.setContentsMargins(4, 4, 4, 4)

            pw = pg.PlotWidget()
            pw.setLabel("bottom", self.tr("Month"))
            pw.setLabel("left", self.tr("Avg Score (0–100)"))
            pw.showGrid(x=False, y=True, alpha=0.3)
            pw.setYRange(0, 100, padding=0.05)
            _plot_mouse_tip(pw)

            # Build monthly averages in order
            month_scores_ordered = defaultdict(list)
            for d_str, score, phase in self.yearly_results:
                month_scores_ordered[d_str[:7]].append(score)

            sorted_months = sorted(month_scores_ordered.keys())
            xs     = list(range(len(sorted_months)))
            avgs   = [sum(month_scores_ordered[m]) / len(month_scores_ordered[m])
                      for m in sorted_months]
            labels = [(i, datetime.strptime(m + "-01", "%Y-%m-%d").strftime("%b '%y"))
                      for i, m in enumerate(sorted_months)]

            pw.getAxis("bottom").setTicks([labels])

            # Color bars by score
            for i, (avg, month) in enumerate(zip(avgs, sorted_months)):
                r = int(255 * (1 - avg / 100))
                g = int(200 * avg / 100)
                bar = pg.BarGraphItem(
                    x=[i], height=[avg], width=0.7,
                    brush=pg.mkBrush(r, g, 80, 200),
                    pen=pg.mkPen("w", width=0.3),
                )
                pw.addItem(bar)

                # Score label above bar
                badge = _score_badge(avg)
                txt = pg.TextItem(f"{avg:.0f} {badge}", anchor=(0.5, 1.0), color="w")
                txt.setPos(i, avg + 1)
                pw.addItem(txt)

            # Highlight best month
            try:
                bi = sorted_months.index(best_month_key)
                pw.addLine(x=bi, pen=pg.mkPen("y", width=2,
                           style=Qt.PenStyle.DashLine))
            except Exception:
                pass

            # Daily score line overlay
            # Aggregate into per-day xs mapped to fractional month position
            day_xs, day_ys = [], []
            for d_str, score, _ in self.yearly_results:
                m_key = d_str[:7]
                if m_key in sorted_months:
                    mi  = sorted_months.index(m_key)
                    dom = int(d_str[8:10])
                    _, mdays = calendar.monthrange(
                        int(d_str[:4]), int(d_str[5:7]))
                    frac = mi + (dom - 1) / mdays
                    day_xs.append(frac)
                    day_ys.append(score)

            pw.plot(day_xs, day_ys,
                    pen=pg.mkPen((255, 255, 100, 80), width=1),
                    name=self.tr("Daily score"))

            mt_lay.addWidget(pw)
            tabs.addTab(month_tab, self.tr("Monthly Overview"))

        # Tab 2: Best night altitude curve
        alt_best_tab = QWidget()
        ab_lay = QVBoxLayout(alt_best_tab)
        ab_lay.setContentsMargins(4, 4, 4, 4)
        if _HAS_PG and best_date and best_date != "—":
            try:
                obs_best = dict(self.observer)
                obs_best["date"] = best_date
                obs_best["time"] = "22:00"
                self._add_alt_plot(ab_lay, ra, dec, obs_best,
                                   self.tr("Altitude on best night ({0})").format(best_date))
            except Exception as e:
                ab_lay.addWidget(QLabel(self.tr("Could not plot: {0}").format(e)))
        else:
            ab_lay.addWidget(QLabel(self.tr("pyqtgraph not installed.") if not _HAS_PG
                                    else self.tr("No results available.")))
        tabs.addTab(alt_best_tab, self.tr("Best Night ({0})").format(best_date) if best_date
                    else self.tr("Best Night"))

        # Tab 3: Tonight altitude curve
        alt_now_tab = QWidget()
        an_lay = QVBoxLayout(alt_now_tab)
        an_lay.setContentsMargins(4, 4, 4, 4)
        tonight = _observer_night(self.observer)
        if _HAS_PG:
            try:
                self._add_alt_plot(an_lay, ra, dec, self.observer,
                                   self.tr("Altitude tonight ({0})").format(tonight))
            except Exception as e:
                an_lay.addWidget(QLabel(self.tr("Could not plot: {0}").format(e)))
        else:
            an_lay.addWidget(QLabel(self.tr("pyqtgraph not installed.")))
        tabs.addTab(alt_now_tab, self.tr("Tonight ({0})").format(tonight))

        # Tab 4: SIMBAD (reuse existing thread)
        simbad_tab = QWidget()
        sb_lay = QVBoxLayout(simbad_tab)
        self._simbad_text = QTextEdit()
        self._simbad_text.setReadOnly(True)
        self._simbad_text.setPlainText(self.tr("Querying SIMBAD…"))
        sb_lay.addWidget(self._simbad_text)
        tabs.addTab(simbad_tab, self.tr("SIMBAD Details"))
        self._start_simbad(name, ra, dec)
        # Tab 5, only for a known variable star: its VSX record
        _start_vsx_lookup(self, tabs, name, ra, dec, self.obj_data.get("source", "catalog"))

        # Bottom row
        btn_row = QHBoxLayout()
        btn_row.addStretch()
 
        btn_vis = QPushButton(self.tr("Full Visibility Dialog…"))
        btn_vis.setToolTip(self.tr(
            "Open the object's visibility window for the date set in What's In My Sky: "
            "altitude plot, rise/transit/set times, SIMBAD details and planet separations."))
        btn_vis.clicked.connect(self._open_full_visibility)
        btn_row.addWidget(btn_vis)
 
        btn_aladin = QPushButton(self.tr("Open in Aladin"))
        btn_aladin.setToolTip(_tr(
            "Show the object in Aladin Lite, the CDS online sky atlas, in your web browser "
            "(DSS2 color survey, 0.5° field)."))
        btn_aladin.clicked.connect(lambda: webbrowser.open(
            f"https://aladin.cds.unistra.fr/AladinLite/"
            f"?target={ra:.5f}+{dec:+.5f}&fov=0.5&survey=P/DSS2/color"))
        btn_row.addWidget(btn_aladin)

        btn_telescopius = QPushButton(self.tr("Telescopius"))
        btn_telescopius.setToolTip(self.tr("Telescopius's page for the object: framing, rotation and its planetarium"))
        btn_telescopius.clicked.connect(self._open_telescopius)
        btn_row.addWidget(btn_telescopius)

        btn_finder = QPushButton(self.tr("Finder Chart…"))
        btn_finder.setToolTip(_tr(
            "Open a Finder Chart centered on the object: a sky survey image with optional "
            "labels and your camera's frame."))
        btn_finder.clicked.connect(self._open_finder_chart)
        btn_row.addWidget(btn_finder)
 
        btn_fieldrot = QPushButton(self.tr("🔄 Field Rotation…"))
        btn_fieldrot.setToolTip(self.tr(
            "Open the Alt/Az Field Rotation calculator for this object on its best night, "
            "prefilled at its highest point."))
        btn_fieldrot.clicked.connect(self._open_field_rotation)
        btn_row.addWidget(btn_fieldrot)
        _add_nina_button(btn_row, self, lambda: self.obj_data)

        btn_close = QPushButton(self.tr("Close"))
        btn_close.clicked.connect(self.accept)
        btn_row.addWidget(btn_close)
        outer.addLayout(btn_row)


    def _open_finder_chart(self):
        try:
            from setiastro.saspro.finder_chart import FinderChartFromCoordDialog
            from PyQt6.QtCore import QSettings
        except ImportError as e:
            QMessageBox.warning(self, self.tr("Finder Chart"),
                self.tr("Finder chart module not available:\n{0}").format(e))
            return

        dlg = FinderChartFromCoordDialog(
            name=self.obj_data.get("name", "Object"),
            ra_deg=self.obj_data.get("ra", 0.0),
            dec_deg=self.obj_data.get("dec", 0.0),
            settings=QSettings(),
            parent=self,
        )
        dlg.show()

    def _open_telescopius(self):
        name = self.obj_data.get("name", "")
        alt = self.obj_data.get("alt_name", "")
        msg = _open_telescopius(self, name, alt)
        if _telescopius_slug(name, alt) is None:      # planetarium + clipboard: say so
            QMessageBox.information(self, "Telescopius", msg)

    def _add_alt_plot(self, layout, ra, dec, observer, title):
        times, hrs, obj_alts, sun_alts, moon_alts, loc, obj_az = _compute_alt_curve(
            ra, dec,
            observer["lat"], observer["lon"],
            _observer_night(observer), observer["tz"],
            with_az=True,
        )

        pw = pg.PlotWidget(title=title)
        pw.setLabel("bottom", self.tr("Local Time (h)"))
        pw.setLabel("left", self.tr("Altitude (°)"))
        pw.showGrid(x=True, y=True, alpha=0.3)
        pw.setYRange(-10, 90)
        pw.setXRange(12, 36, padding=0)
        _plot_mouse_tip(pw)

        ticks = [(h, str(h if h <= 23 else h - 24)) for h in range(12, 37, 2)]
        pw.getAxis("bottom").setTicks([ticks])
        pw.setBackground(pg.mkColor(40, 55, 120, 255))

        # Night shading
        astro_mask = sun_alts < -18
        changes = np.where(np.diff(astro_mask.astype(int)))[0]
        if len(changes) >= 2:
            night_start = float(hrs[changes[0]])
            night_end   = float(hrs[changes[-1]])
            region = pg.LinearRegionItem(
                values=(night_start, night_end),
                orientation='vertical',
                brush=pg.mkBrush(0, 0, 20, 180),
                pen=pg.mkPen(None),
                movable=False,
            )
            pw.addItem(region)

        pw.plot(hrs, obj_alts,
                pen=pg.mkPen("y", width=2.5),
                name=self.obj_data.get("name", "Object"))
        pw.plot(hrs, moon_alts,
                pen=pg.mkPen((180, 180, 180), width=1.2,
                            style=Qt.PenStyle.DashLine),
                name=self.tr("Moon"))
        pw.addLine(y=0,  pen=pg.mkPen("w", width=1, style=Qt.PenStyle.DashLine))
        pw.addLine(y=30, pen=pg.mkPen("g", width=1, style=Qt.PenStyle.DotLine))

        # ── Imaging floor (WIMS Min Altitude, 20° while unset) ────────────────
        horizon_pts = observer.get("horizon_points", [])
        imaging_mask, floor_deg, floor_txt = _imaging_window(
            obj_alts, obj_az, sun_alts, observer, horizon_pts)
        pw.addLine(y=floor_deg, pen=pg.mkPen((90, 200, 255), width=1,
                                             style=Qt.PenStyle.DashDotLine))

        # ── Custom horizon overlay ────────────────────────────────────────────
        h_lim = None
        if horizon_pts:
            try:
                h_lim = _horizon_limits(obj_az, horizon_pts)
                h_top  = pg.PlotDataItem(hrs, h_lim)
                h_bot  = pg.PlotDataItem(hrs, np.zeros_like(h_lim))
                h_fill = pg.FillBetweenItem(
                    h_bot, h_top,
                    brush=pg.mkBrush(255, 140, 0, 90),
                )
                pw.addItem(h_fill)
                pw.plot(hrs, h_lim,
                        pen=pg.mkPen((255, 140, 0), width=1.5,
                                    style=Qt.PenStyle.DashLine),
                        name=self.tr("Horizon limit"))
                _plot_horizon_ceiling(pw, hrs, obj_az, horizon_pts, self.tr("Ceiling"))
            except Exception:
                pass

        # ── Azimuth compass labels ────────────────────────────────────────────
        try:
            def _az_to_compass(az: float) -> str:
                dirs = ["N","NNE","NE","ENE","E","ESE","SE","SSE",
                        "S","SSW","SW","WSW","W","WNW","NW","NNW"]
                idx = int((az + 11.25) / 22.5) % 16
                return dirs[idx]

            step = max(1, len(hrs) // 12)
            labeled_xs = set()
            for i in range(0, len(hrs), step):
                alt_val = float(obj_alts[i])
                if alt_val < -5:
                    continue
                x = float(hrs[i])
                y = float(alt_val)
                too_close = any(abs(x - lx) < 1.5 for lx in labeled_xs)
                if too_close:
                    continue
                labeled_xs.add(x)
                compass = _az_to_compass(float(obj_az[i]))
                lbl = pg.TextItem(
                    compass,
                    anchor=(0.5, 1.2),
                    color=(220, 180, 80),
                )
                lbl.setFont(__import__('PyQt6.QtGui', fromlist=['QFont']).QFont("", 7))
                lbl.setPos(x, y)
                pw.addItem(lbl)
        except Exception:
            pass

        pw.addLegend()

        # ── Peak marker ───────────────────────────────────────────────────────
        peak_idx = int(np.argmax(obj_alts))
        peak_alt = float(obj_alts[peak_idx])
        peak_hr  = float(hrs[peak_idx])
        pw.addLine(x=peak_hr, pen=pg.mkPen("r", width=1,
                style=Qt.PenStyle.DashLine))
        txt = pg.TextItem(self.tr("Peak {0:.0f}°").format(peak_alt), color="r", anchor=(0, 1))
        txt.setPos(peak_hr, peak_alt)
        pw.addItem(txt)

        layout.addWidget(pw)

        # ── Stats label ───────────────────────────────────────────────────────
        # The window respects the WIMS Min Altitude and the custom horizon.
        imaging_hrs = float(np.sum(imaging_mask)) * (24.0 / len(times))
        stats = QLabel(self.tr(
            "Peak altitude: {0:.1f}°  |  "
            "Imaging window (above {1}, astro night): {2:.1f} h"
        ).format(peak_alt, floor_txt, imaging_hrs))
        stats.setStyleSheet("font-size: 11px; padding: 2px 4px;")
        layout.addWidget(stats)


    def _open_field_rotation(self):
        """
        Open the Alt/Az Field Rotation Calculator for this object, using the
        best viewing night discovered by the year-long score sweep.
 
        We compute the full altitude curve for the best night, find the moment
        of peak altitude (transit), and use that alt/az as the pre-fill.  This
        gives the *worst-case* rotation for the night — which is the most
        informative single-point value — while the night curve in the dialog
        shows the full picture across the night.
        """
        name     = self.obj_data.get("name", "Object")
        ra       = self.obj_data.get("ra",  0.0)
        dec      = self.obj_data.get("dec", 0.0)
        lat      = self.observer["lat"]
        lon      = self.observer["lon"]
        tz       = self.observer["tz"]
 
        # Use the best night if the yearly sweep found one, else fall back to
        # the observer's night (the one Score covers).
        if self.yearly_results:
            best_date = max(self.yearly_results, key=lambda r: r[1])[0]
        else:
            best_date = _night_date(self.observer.get("date", ""), self.observer.get("time"))
 
        alt_prefill = None
        az_prefill  = None
 
        if best_date:
            try:
                # Reuse _compute_alt_curve — same function used everywhere else
                times, hrs, obj_alts, sun_alts, moon_alts, loc, obj_az = \
                    _compute_alt_curve(ra, dec, lat, lon, best_date, tz, with_az=True)

                peak_idx = int(np.argmax(obj_alts))
                alt_prefill = float(obj_alts[peak_idx])
                az_prefill  = float(obj_az[peak_idx])
            except Exception:
                pass   # fall through to manual entry if ephemeris fails
 
        from setiastro.saspro.altaz_field_rotation import AltAzFieldRotationDialog
        dlg = AltAzFieldRotationDialog(
            lat=lat,
            lon=lon,
            alt=alt_prefill,
            az=az_prefill,
            ra_deg=ra,
            dec_deg=dec,
            date_str=best_date or None,
            tz_name=tz,
            target_name=name,
            settings=QSettings(),
            parent=self,
        )
        dlg.show()
 


    def _start_simbad(self, name, ra, dec):
        alt_name = self.obj_data.get("alt_name", "")
        self._simbad_thread = ObjectDetailThread(name, ra, dec, alt_name=alt_name)
        self._simbad_thread.result_ready.connect(self._on_simbad_ready)
        self._simbad_thread.start()

    def _on_simbad_ready(self, info: dict):
        s = info.get("simbad", {})
        if not s:
            self._simbad_text.setPlainText(
                self.tr("No SIMBAD match found for '{0}'.").format(info.get('name', '')))
            return
        maj = s.get("maj_axis", "—")
        mn  = s.get("min_axis", "—")
        size_str = f"{maj}′ × {mn}′" if maj != "—" else "—"
        lines = [
            self.tr("Main ID:       {0}").format(s.get('main_id','—')),
            self.tr("Object type:   {0}").format(s.get('otype','—')),
            f"",
            self.tr("V magnitude:   {0}").format(s.get('vmag','—')),
            self.tr("B magnitude:   {0}").format(s.get('bmag','—')),
            self.tr("Spectral type: {0}").format(s.get('sp_type','—')),
            self.tr("Angular size:  {0}").format(size_str),
            f"",
            self.tr("Radial vel.:   {0} km/s").format(s.get('rv','—')),
            self.tr("Redshift z:    {0}").format(s.get('redshift','—')),
            f"",
            f"RA:            {info.get('ra', 0):.5f}°",
            f"Dec:           {info.get('dec', 0):.5f}°",
        ]
        self._simbad_text.setPlainText("\n".join(lines))

    def _open_full_visibility(self):
        data = dict(self.obj_data)
        data["horizon_points"] = self.observer.get("horizon_points", [])
        dlg = ObjectVisibilityDialog(data, self.observer, parent=self)
        dlg.show()

def _parse_ra_dec(ra_str: str, dec_str: str):
    """
    Parse RA and Dec from flexible string formats.
    RA accepts:  81.629  |  5h26m31.2s  |  5:26:31.2  |  5h 26m 31.2s
    Dec accepts: 60.05   |  60d03m00s   |  60:03:00   |  -60d03m00s
    Returns (ra_deg, dec_deg) on success, or (None, error_message) on failure.
    """
    import re
    from astropy.coordinates import Angle
    import astropy.units as u

    def _parse_ra(s: str):
        s = s.strip()
        if not s:
            raise ValueError("RA is empty")

        # Normalize separators: 5:26:31.2 → 5h26m31.2s
        # but only if it looks like hms (has colons and no h/d markers)
        if re.match(r'^[\d]+:[\d]+', s) and 'h' not in s and 'd' not in s:
            parts = s.split(':')
            if len(parts) == 3:
                s = f"{parts[0]}h{parts[1]}m{parts[2]}s"
            elif len(parts) == 2:
                s = f"{parts[0]}h{parts[1]}m"

        # Add missing unit markers: "5h26m31.2" → "5h26m31.2s"
        s = re.sub(r'(\d+\.?\d*)\s*h\s*(\d+\.?\d*)\s*m\s*(\d+\.?\d*)$',
                   r'\1h\2m\3s', s)
        s = re.sub(r'(\d+\.?\d*)\s*h\s*(\d+\.?\d*)$',
                   r'\1h\2m', s)

        # Try as plain degrees first if no letters
        if re.match(r'^-?\d+\.?\d*$', s):
            val = float(s)
            if not (0 <= val <= 360):
                raise ValueError(f"RA degrees must be 0–360, got {val}")
            return val

        # Try hourangle
        try:
            return float(Angle(s, unit=u.hourangle).deg) % 360
        except Exception:
            pass

        # Try degrees with letter markers
        try:
            return float(Angle(s, unit=u.deg).deg) % 360
        except Exception:
            pass

        raise ValueError(f"Could not parse RA: '{s}'")

    def _parse_dec(s: str):
        s = s.strip()
        if not s:
            raise ValueError("Dec is empty")

        negative = s.startswith('-')

        # Normalize colon-separated: 60:03:00 → 60d03m00s
        if re.match(r'^-?[\d]+:[\d]+', s) and 'h' not in s and 'd' not in s:
            sign = '-' if negative else ''
            parts = s.lstrip('-').split(':')
            if len(parts) == 3:
                s = f"{sign}{parts[0]}d{parts[1]}m{parts[2]}s"
            elif len(parts) == 2:
                s = f"{sign}{parts[0]}d{parts[1]}m"

        # Add missing trailing unit: "60d03m00" → "60d03m00s"
        s = re.sub(r'(\d+\.?\d*)\s*d\s*(\d+\.?\d*)\s*m\s*(\d+\.?\d*)$',
                   r'\1d\2m\3s', s)

        # Plain degrees
        if re.match(r'^-?\d+\.?\d*$', s):
            val = float(s)
            if not (-90 <= val <= 90):
                raise ValueError(f"Dec degrees must be -90–90, got {val}")
            return val

        try:
            val = float(Angle(s, unit=u.deg).deg)
            if not (-90 <= val <= 90):
                raise ValueError(f"Dec out of range: {val}")
            return val
        except Exception:
            pass

        raise ValueError(f"Could not parse Dec: '{s}'")

    try:
        ra_deg  = _parse_ra(ra_str)
        dec_deg = _parse_dec(dec_str)
        return ra_deg, dec_deg
    except ValueError as e:
        return None, str(e)
    
class ObjectSearchDialog(QDialog):
    """
    Search the celestial catalog by name, then show a full analysis
    of the best viewing period for the selected object.
    """

    def __init__(self, catalog_file: str, observer: dict, parent=None):
        super().__init__(parent)
        self.catalog_file = catalog_file
        self.observer     = observer
        self._df          = None
        self._search_thread = None
        self._cds_thread  = None
        self._cds_token   = 0          # newest lookup or search; older answers are dropped
        self.setWindowTitle(self.tr("Object Search"))
        self.resize(640, 420)
        self._build_ui()
        self._load_catalog()

    def _load_catalog(self):
        try:
            self._df = _load_full_catalog(self.catalog_file)
        except Exception as e:
            self._status.setText(self.tr("Could not load catalog: {0}").format(e))

    def _build_ui(self):
        outer = QVBoxLayout(self)
        outer.setContentsMargins(12, 12, 12, 12)
        outer.setSpacing(8)

        # Search row
        search_row = QHBoxLayout()
        self._search_box = QLineEdit()
        self._search_box.setPlaceholderText(self.tr("Type object name, e.g. M42, NGC 891, Abell 1242…"))
        self._search_box.setToolTip(self.tr(
            "Searches catalog names and common names; spaces and case don't matter (M42 = m 42), "
            "and a PK number finds its PN G entry. A name the catalog doesn't have is looked up "
            "on CDS. Press Enter to search."))
        self._search_box.returnPressed.connect(self._do_search)
        search_row.addWidget(self._search_box, 1)
        btn_search = QPushButton(self.tr("Search"))
        btn_search.clicked.connect(self._do_search)
        search_row.addWidget(btn_search)
        btn_cds = QPushButton(self.tr("CDS Lookup"))
        btn_cds.setToolTip(self.tr(
            "Find a name the WIMS catalog doesn't have (TIC, TOI, HD, HIP, Gaia DR3, variable "
            "stars, exoplanet hosts…) with CDS's Sesame name resolver, which asks SIMBAD, VizieR "
            "and NED. Search runs it by itself when the catalog has no match."))
        btn_cds.clicked.connect(lambda: self._start_cds_lookup(self._search_box.text().strip()))
        search_row.addWidget(btn_cds)
        search_row.addSpacing(20)
        btn_manual = QPushButton(self.tr("Manual RA/Dec…"))
        btn_manual.setToolTip(self.tr(
            "Analyse a position that isn't in the catalog: type its RA and Dec, and a name if "
            "you like."))
        btn_manual.clicked.connect(self._on_manual_radec)
        search_row.addWidget(btn_manual)

        outer.addLayout(search_row)

        self._status = QLabel(self.tr(
            "Type a name and press Enter, then double-click a match to see its best nights "
            "over the next 12 months."))
        self._status.setStyleSheet("font-size:11px; color: palette(placeholderText);")
        self._status.setWordWrap(True)
        outer.addWidget(self._status)

        # Results list
        from PyQt6.QtWidgets import QListWidget
        self._results_list = QListWidget()
        self._results_list.setToolTip(self.tr(
            "Up to 50 matches. Double-click one to score it on every night of the next "
            "12 months."))
        self._results_list.itemDoubleClicked.connect(self._on_item_selected)
        outer.addWidget(self._results_list, 1)

        #sasprogress bar (hidden until needed)
        from PyQt6.QtWidgets import QProgressBar
        self._progress = QProgressBar()
        self._progress.setRange(0, 100)
        self._progress.hide()
        outer.addWidget(self._progress)

        # Bottom buttons
        btn_row = QHBoxLayout()
        btn_row.addStretch()
        self._btn_analyse = QPushButton(self.tr("Analyse Selected Object…"))
        self._btn_analyse.setToolTip(self.tr(
            "Score the selected match on each of the next 365 nights (altitude, Moon, imaging "
            "time) and show its best night and month. Double-clicking a match does the same."))
        self._btn_analyse.setEnabled(False)
        self._btn_analyse.clicked.connect(self._on_analyse)
        btn_row.addWidget(self._btn_analyse)
        btn_close = QPushButton(self.tr("Close"))
        btn_close.clicked.connect(self.reject)
        btn_row.addWidget(btn_close)
        outer.addLayout(btn_row)

        self._results_list.currentRowChanged.connect(
            lambda row: self._btn_analyse.setEnabled(row >= 0))

        # Store matched rows for lookup
        self._matched_rows = []

    def _on_manual_radec(self):
        from PyQt6.QtWidgets import QDialog, QFormLayout, QDialogButtonBox

        dlg = QDialog(self)
        dlg.setWindowTitle(self.tr("Manual RA / Dec Entry"))
        dlg.setMinimumWidth(380)
        form = QFormLayout(dlg)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)

        name_edit = QLineEdit()
        name_edit.setPlaceholderText(self.tr("e.g. OU4, Squid Nebula…"))
        name_edit.setToolTip(self.tr("Optional: the title of the results. Left empty, the "
                                     "coordinates are used."))

        ra_edit = QLineEdit()
        ra_edit.setPlaceholderText(self.tr("81.629  or  5h26m31.2s  or  5:26:31.2"))

        dec_edit = QLineEdit()
        dec_edit.setPlaceholderText(self.tr("60.05  or  60d03m00s  or  60:03:00"))

        hint = QLabel(self.tr(
            "<small>RA accepts degrees, h m s, or hh:mm:ss.s<br>"
            "Dec accepts degrees, d m s, or dd:mm:ss.s  (prefix − for south)</small>"
        ))
        hint.setWordWrap(True)

        form.addRow(self.tr("Name / label:"), name_edit)
        form.addRow("RA:", ra_edit)
        form.addRow("Dec:", dec_edit)
        form.addRow(hint)

        err_lbl = QLabel("")
        err_lbl.setStyleSheet("color: red; font-size: 11px;")
        err_lbl.setWordWrap(True)
        form.addRow(err_lbl)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok |
            QDialogButtonBox.StandardButton.Cancel
        )
        form.addRow(buttons)
        buttons.rejected.connect(dlg.reject)

        def _try_accept():
            ra_deg, dec_deg = _parse_ra_dec(ra_edit.text(), dec_edit.text())
            if ra_deg is None:
                err_lbl.setText(dec_deg)  # dec_deg holds error message on failure
                return
            dlg._ra  = ra_deg
            dlg._dec = dec_deg
            dlg.accept()

        buttons.accepted.connect(_try_accept)

        if dlg.exec() != QDialog.DialogCode.Accepted or self._search_running():
            return

        ra  = dlg._ra
        dec = dlg._dec
        name = name_edit.text().strip() or f"RA {ra:.4f}° Dec {dec:+.4f}°"

        obj = {"name": name, "alt_name": "", "ra": ra, "dec": dec, "source": "manual"}

        self._btn_analyse.setEnabled(False)
        self._progress.setValue(0)
        self._progress.show()
        self._status.setText(self.tr("Computing yearly visibility for {0}…").format(name))

        start = _observer_night(self.observer)
        self._search_thread = ObjectSearchThread(
            ra, dec,
            self.observer["lat"], self.observer["lon"],
            self.observer["tz"], start,
            horizon_points=self.observer.get("horizon_points", []),
            min_alt=self.observer.get("min_alt", 0.0),
        )
        self._search_thread.progress.connect(self._progress.setValue)
        self._search_thread.result_ready.connect(
            lambda results, o=obj: self._on_results_ready(o, results))
        self._current_obj = obj
        self._search_thread.start()

    def _do_search(self):
        query = self._search_box.text().strip()
        if not query:
            point_at(self._search_box,
                     self.tr("Type an object name here, then press Enter or click Search."))
            return
        if self._df is None:
            self._status.setText(self.tr("Catalog not loaded."))
            return
        self._cds_token += 1               # a lookup still running belongs to an older search

        import re as _re
        q = query.lower().strip()

        # ── PK → PN-G translation ─────────────────────────────────────────
        # Users may type "PK 064.6+48.2" or "PK064.6+48.2" — map to PN-G
        def _pk_to_png(s: str) -> str:
            return _re.sub(r'^pk\s*', 'pn-g ', s.strip().lower())

        q_is_pk = _re.match(r'^pk[\s\d]', q) is not None
        q_png   = _pk_to_png(q) if q_is_pk else q   # "pn-g 064.6+48.2"

        q_spaced = _re.sub(
            r'^(ngc|ic|m|ugc|pgc|aco|lbn|ldn|sh2|png|pn-g|abell|sh2-?|pk|arp|vdb|hcg|mbm|wr|hh'
            r'|collinder|melotte|trumpler|stock|berkeley|king|ruprecht)\s*(\d)',
            r'\1 \2', q
        )
        q_compact = _re.sub(r'\s+', '', q)
        q_png_spaced  = _re.sub(r'\s+', ' ', q_png).strip() if q_is_pk else q_spaced
        q_png_compact = _re.sub(r'\s+', '', q_png)          if q_is_pk else q_compact

        def _normalize(s):
            s = str(s).lower().strip()
            # Normalize PK → PN-G in catalog data too
            s = _re.sub(r'^pk\s*', 'pn-g ', s)
            return _re.sub(
                r'^(ngc|ic|m|ugc|pgc|aco|lbn|ldn|sh2|png|pn-g|abell|sh2-?|vdb|hcg|mbm|wr|hh'
                r'|collinder|melotte|trumpler|stock|berkeley|king|ruprecht)\s*(\d)',
                r'\1 \2', s
            )

        # The normalised name columns depend only on the catalog: build them
        # once per dialog, not on every search (~100 ms over 25k rows).
        cols = getattr(self, "_search_cols", None)
        if cols is None or cols[0] is not self._df:
            cols = self._search_cols = (
                self._df,
                self._df["Name"].astype(str).apply(_normalize),
                self._df.get("Alt Name", pd.Series(dtype=str)).astype(str).apply(_normalize),
                self._df["Name"].astype(str).str.lower(),
            )
        _, name_col, altname_col, name_lower = cols

        mask = (
            name_col.str.contains(_re.escape(q),           na=False) |
            name_col.str.contains(_re.escape(q_spaced),    na=False) |
            name_col.str.contains(_re.escape(q_compact),   na=False) |
            altname_col.str.contains(_re.escape(q),        na=False) |
            altname_col.str.contains(_re.escape(q_spaced), na=False) |
            name_lower.str.contains(_re.escape(q_compact), na=False)
        )

        # If PK query, also search the PN-G translated forms
        if q_is_pk:
            mask = mask | (
                name_col.str.contains(_re.escape(q_png),         na=False) |
                name_col.str.contains(_re.escape(q_png_spaced),  na=False) |
                name_col.str.contains(_re.escape(q_png_compact), na=False)
            )

        matches = self._df[mask].head(50)

        self._results_list.clear()
        self._matched_rows = []

        if matches.empty:
            self._start_cds_lookup(query)
            return

        self._status.setText((self.tr("{0} matches found.") if len(matches) != 1
                              else self.tr("{0} match found.")).format(len(matches)))
        for _, row in matches.iterrows():
            alt  = str(row.get("Alt Name", "")) if pd.notna(row.get("Alt Name", "")) else ""
            typ  = str(row.get("Type", ""))     if pd.notna(row.get("Type", ""))     else ""
            mag  = str(row.get("Magnitude","")) if pd.notna(row.get("Magnitude","")) else ""
            disp = row["Name"]
            if alt and alt != row["Name"]:
                disp += f"  /  {alt}"
            if typ:
                disp += f"  [{typ}]"
            if mag:
                disp += f"  mag {mag}"
            self._results_list.addItem(disp)
            self._matched_rows.append(row)

    def _start_cds_lookup(self, query: str):
        if not query:
            point_at(self._search_box,
                     self.tr("Type an object name here, then click CDS Lookup."))
            return
        self._cds_token += 1
        self._status.setText(self.tr(
            "'{0}' isn't in the WIMS catalog. Looking it up on CDS (SIMBAD, VizieR, NED)…"
        ).format(query))
        th = _NameResolveThread(self._cds_token, query)
        th.done.connect(self._on_cds_result)
        _keep_thread(th)
        self._cds_thread = th
        th.start()

    def _on_cds_result(self, token, name, hit, why):
        if token != self._cds_token or sip.isdeleted(self._status):
            return
        if hit is None:
            if why == "not found":
                self._status.setText(self.tr(
                    "No match for '{0}' in the WIMS catalog or on CDS. Check the spelling, or "
                    "use Manual RA/Dec.").format(name))
            else:
                self._status.setText(self.tr(
                    "'{0}' isn't in the WIMS catalog, and CDS didn't answer. Check the internet "
                    "connection, or use Manual RA/Dec.").format(name))
            return
        ra, dec = hit
        if self._matched_rows and isinstance(self._matched_rows[0], dict) \
                and self._matched_rows[0].get("Name") == name:
            self._results_list.setCurrentRow(0)        # looked up twice: one row
        else:
            self._results_list.insertItem(0, self.tr(
                "{0}  [found on CDS]  RA {1:.4f}°  Dec {2:+.4f}°").format(name, ra, dec))
            self._matched_rows.insert(0, {"Name": name, "Alt Name": "", "RA": ra, "Dec": dec,
                                          "_source": "cds"})
            self._results_list.setCurrentRow(0)
        self._status.setText(self.tr(
            "Found {0} on CDS. Double-click it to see its best nights over the next 12 months."
        ).format(name))

    def _on_item_selected(self, item):
        self._on_analyse()

    def _search_running(self) -> bool:
        """A sweep is still going: replacing its QThread would destroy it mid-run."""
        th = self._search_thread
        return th is not None and th.isRunning()

    def _on_analyse(self):
        if self._search_running():
            return
        idx = self._results_list.currentRow()
        if idx < 0 or idx >= len(self._matched_rows):
            return

        row = self._matched_rows[idx]
        obj = {
            "name":     str(row["Name"]),
            "alt_name": str(row.get("Alt Name", "") or ""),
            "ra":       float(row["RA"]),
            "dec":      float(row["Dec"]),
            "source":   str(row.get("_source", "catalog") or "catalog"),
        }

        if not self.observer:
            QMessageBox.information(self, self.tr("Object Search"),
                self.tr("Run Calculate in WIMS first so the observer location is known."))
            return

        # Show a loading state and kick off the year-long score sweep
        self._btn_analyse.setEnabled(False)
        self._progress.setValue(0)
        self._progress.show()
        self._status.setText(self.tr("Computing yearly visibility for {0}…").format(obj['name']))

        start = _observer_night(self.observer)
        self._search_thread = ObjectSearchThread(
            obj["ra"], obj["dec"],
            self.observer["lat"], self.observer["lon"],
            self.observer["tz"],
            start,
            horizon_points=self.observer.get("horizon_points", []),
            min_alt=self.observer.get("min_alt", 0.0),
        )
        self._search_thread.progress.connect(self._progress.setValue)
        self._search_thread.result_ready.connect(
            lambda results, o=obj: self._on_results_ready(o, results))
        self._current_obj = obj
        self._search_thread.start()

    def _on_results_ready(self, obj, results):
        self._progress.hide()
        self._btn_analyse.setEnabled(True)
        self._status.setText(self.tr("Done. Showing results for {0}.").format(obj['name']))
        dlg = ObjectSearchResultDialog(obj, self.observer, results, parent=self)
        dlg.show()


# ── Module-level constants (add near top of whatsinmysky.py) ──────────────────
USER_OBJECTS_PATH    = os.path.join(os.path.expanduser("~"), "saspro_user_objects.csv")
_USER_OBJECTS_COLS   = ["Name", "RA", "Dec", "Alt Name", "Type", "Magnitude", "Info", "Catalog"]


def _migrate_user_objects_from_home_catalog():
    """
    One-time migration: if the old celestial_catalog.csv exists in user home
    and contains User catalog rows, extract them into saspro_user_objects.csv
    before we stop using the home copy.
    Called once at startup.
    """
    old_path = os.path.join(os.path.expanduser("~"), "celestial_catalog.csv")
    if not os.path.exists(old_path):
        return
    if os.path.exists(USER_OBJECTS_PATH):
        return  # already migrated

    try:
        old_df   = pd.read_csv(old_path, encoding="ISO-8859-1", quotechar='"', quoting=0)
        user_rows = old_df[old_df["Catalog"].astype(str).str.strip().str.upper() == "USER"]
        if user_rows.empty:
            print("[WIMS] No user objects found in old home catalog — nothing to migrate.")
        else:
            # Ensure all expected columns exist
            for col in _USER_OBJECTS_COLS:
                if col not in user_rows.columns:
                    user_rows = user_rows.copy()
                    user_rows[col] = ""
            user_rows[_USER_OBJECTS_COLS].to_csv(
                USER_OBJECTS_PATH, index=False, encoding="utf-8")
            print(f"[WIMS] Migrated {len(user_rows)} user object(s) → {USER_OBJECTS_PATH}")
    except Exception as e:
        print(f"[WIMS] Migration failed: {e}")


_CHART_ROWS = None


def _spaced_id(key: str) -> str:
    """'NGC281' -> 'NGC 281', 'IC59' -> 'IC 59' (the sky chart's canonical keys)."""
    return re.sub(r"^([A-Za-z]+)(\d)", r"\1 \2", key)


# One checkbox for the cluster catalogs named for their discoverers (Collinder,
# Melotte, Trumpler, ...): each is a Catalog value of its own in the CSV.
_CLUSTERS_KEY = "__named_clusters__"


def _cluster_catalogs() -> tuple:
    from setiastro.saspro.wimi_sources import SAS_CLUSTER_CATS
    return SAS_CLUSTER_CATS


# The catalogs WIMS offered before 2026-12: a saved object-type filter only
# knew their types, so a type it never saw is new, not one the user unticked.
_LEGACY_TYPE_CATALOGS = ("Messier", "NGC", "IC", "Caldwell", "Abell", "Sharpless", "LBN", "LDN",
                         "PNG", "Arp", "User")


def _chart_catalog_rows() -> pd.DataFrame:
    """Catalogs the sky chart ships that celestial_catalog.csv does not, as
    catalog rows: van den Bergh's reflection nebulae (vdB, VizieR VII/21),
    Cederblad's bright diffuse nebulae (VII/231), the RCW H-alpha regions with
    their Gum numbers (VII/216), and Barnard's dark nebulae from the merged
    dark-nebula catalog (Dutra & Bica 2002). Read from data/skychart through
    the chart's own parser -- only its nebula tables, not its stars -- rather
    than copied into the CSV. Info is the chart's size (for vdB the larger of
    the radii on the blue and red prints, doubled). Magnitude stays empty:
    vdB's Vmag is the illuminating star's, and the others give none."""
    global _CHART_ROWS
    if _CHART_ROWS is None:
        rows = []
        try:
            from setiastro.saspro import skychart_engine as sce
            chart = sce.ChartData.__new__(sce.ChartData)
            chart.log = lambda _m: None
            chart.extra = {}
            chart._load_nebula_names(sce.data_dir())

            def size(r):
                return f"{r[5]:.1f}" if r[5] == r[5] else ""

            for r in chart.extra.get("vdB") or []:
                rows.append({"Name": r[1], "RA": r[2], "Dec": r[3], "Alt Name": "",
                             "Type": "Reflection Nebula", "Magnitude": np.nan, "Info": size(r),
                             "Catalog": "vdB"})
            for r in chart.extra.get("Ced") or []:
                alt = ", ".join(_spaced_id(a) for a in (r[10] or [])
                                if not a.upper().startswith("CED"))
                rows.append({"Name": r[1], "RA": r[2], "Dec": r[3], "Alt Name": alt or (r[9] or ""),
                             "Type": "Reflection Nebula" if r[8] == sce.K_RFN else "Bright Nebula",
                             "Magnitude": np.nan, "Info": size(r), "Catalog": "Cederblad"})
            for r in chart.extra.get("RCW") or []:
                rows.append({"Name": r[1], "RA": r[2], "Dec": r[3], "Alt Name": r[9] or "",
                             "Type": "HII Region", "Magnitude": np.nan, "Info": size(r),
                             "Catalog": "RCW"})
            for r in chart.extra.get("DarkNeb") or []:
                if not re.match(r"^B\s*\d", r[1]):
                    continue                         # Barnard's own; LDN has its catalog
                alt = ", ".join(_spaced_id(a) for a in (r[10] or [])
                                if not re.fullmatch(r"B\d+[A-Za-z]?", a))
                rows.append({"Name": r[1], "RA": r[2], "Dec": r[3], "Alt Name": alt,
                             "Type": "Dark Nebula", "Magnitude": np.nan, "Info": size(r),
                             "Catalog": "Barnard"})
        except Exception as e:
            print(f"[WIMS] sky chart catalogs not loaded: {e}")
        _CHART_ROWS = pd.DataFrame(rows, columns=_USER_OBJECTS_COLS)
    return _CHART_ROWS.copy()


def _load_full_catalog(catalog_file: str) -> pd.DataFrame:
    """
    Load bundled catalog + user objects CSV, merged into one DataFrame.
    The bundled catalog is never written to. User objects live separately.
    vdB, Cederblad, RCW and Barnard come from the sky chart's tables.
    """
    frames = []

    if catalog_file and os.path.exists(catalog_file):
        try:
            frames.append(pd.read_csv(catalog_file, encoding="ISO-8859-1",
                                      quotechar='"', quoting=0))
        except Exception as e:
            print(f"[WIMS] Could not load bundled catalog: {e}")

    chart = _chart_catalog_rows()
    if not chart.empty:
        frames.append(chart)

    if os.path.exists(USER_OBJECTS_PATH):
        try:
            user_df = pd.read_csv(USER_OBJECTS_PATH, encoding="utf-8",
                                  quotechar='"', quoting=0)
            # Force Catalog column to "User" in case it got blank somehow
            user_df["Catalog"] = "User"
            frames.append(user_df)
        except Exception as e:
            print(f"[WIMS] Could not load user objects: {e}")

    if not frames:
        return pd.DataFrame(columns=_USER_OBJECTS_COLS)

    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------
#  Object sizes and frame fill
# ---------------------------------------------------
_SIZE_INDEX = None
_SIZE_BY_ROW: dict = {}
_SIZE_LOCK = threading.Lock()


def _size_index() -> dict:
    """Name key -> (major, minor) in arcmin for every object the sky chart's
    catalogs give a size: OpenNGC (NGC/IC/Messier), Sharpless, LBN, LDN, PNG,
    Caldwell, RCW, the merged dark nebulae, vdB and Cederblad. Built once."""
    global _SIZE_INDEX
    with _SIZE_LOCK:
        if _SIZE_INDEX is None:
            idx = {}
            try:
                from setiastro.saspro import skychart_engine as sce
                data = sce.get_data(log=lambda _m: None)

                def add(key, r):
                    maj, mnr = float(r[5]), float(r[6])
                    if key and maj == maj and maj > 0 and key not in idx:
                        idx[key] = (maj, mnr if (mnr == mnr and mnr > 0) else maj)

                for r in data.dsos:
                    for a in r[10]:
                        add(str(a).upper(), r)
                for rows in data.extra.values():
                    for r in rows:
                        add(sce.canon_id(r[1]) or re.sub(r"\s+", "", r[1]).upper(), r)
                        for a in r[10]:
                            add(str(a).upper(), r)
            except Exception as e:
                print(f"[WIMS] object sizes unavailable: {e}")
            _SIZE_INDEX = idx
        return _SIZE_INDEX


def _row_size(name, alt_name, idx) -> tuple:
    """(major, minor) arcmin for one catalog row, matched by its name or any of
    its alternative names; (nan, nan) when no catalog gives a size."""
    key = (str(name), str(alt_name))
    hit = _SIZE_BY_ROW.get(key)
    if hit is None:
        from setiastro.saspro.skychart_engine import canon_id
        hit = (np.nan, np.nan)
        for text in key:
            for part in re.split(r"[,/;]", text):
                part = part.strip()
                if not part or part.lower() == "nan":
                    continue
                for k in (canon_id(part), re.sub(r"\s+", "", part).upper()):
                    if k and k in idx:
                        hit = idx[k]
                        break
                if hit[0] == hit[0]:
                    break
            if hit[0] == hit[0]:
                break
        _SIZE_BY_ROW[key] = hit
    return hit


def _target_sizes(names, alt_names) -> tuple:
    """(major, minor) arcmin arrays for catalog rows; NaN where unknown."""
    idx = _size_index()
    out = np.array([_row_size(a, b, idx) for a, b in zip(names, alt_names)], dtype=float)
    if out.size == 0:
        return np.zeros(0), np.zeros(0)
    return out[:, 0], out[:, 1]


def _frame_fill_pct(maj, mnr, fov_w_arcmin, fov_h_arcmin):
    """Percent of the frame a target spans with the camera turned to suit:
    the larger of major axis / frame long side and minor axis / frame short
    side. Over 100 needs a mosaic; NaN where the size is unknown."""
    long_side = max(fov_w_arcmin, fov_h_arcmin)
    short_side = min(fov_w_arcmin, fov_h_arcmin)
    a = np.fmax(maj, mnr)
    b = np.fmin(maj, mnr)
    return np.maximum(a / long_side, b / short_side) * 100.0


def _size_text(maj, mnr) -> str:
    """'13.0 x 2.5' (or '6.5' for a round object), in arcmin; '' if unknown."""
    if not (maj == maj):
        return ""
    if not (mnr == mnr) or abs(mnr - maj) < 0.05:
        return f"{maj:.1f}"
    return f"{maj:.1f} x {mnr:.1f}"


def _floor_from_min_alt(min_alt) -> float:
    """The WIMS Min Altitude as an imaging floor: 20 degrees while it is 0
    (left at its default)."""
    try:
        m = float(min_alt or 0.0)
    except (TypeError, ValueError):
        m = 0.0
    return m if m > 0 else 20.0


def _imaging_floor(observer) -> float:
    """Lowest altitude that counts as imaging time: the WIMS Min Altitude, or
    20 degrees while that is 0 (left at its default)."""
    return _floor_from_min_alt((observer or {}).get("min_alt", 0.0))


def _imaging_window(obj_alts, obj_az, sun_alts, observer, horizon_points):
    """(mask, floor in degrees, floor text) of the steps that count as imaging
    time: astronomical night with the object above the floor (_imaging_floor),
    or above the custom horizon where that is higher, and under the
    horizon's ceiling if it has one. The scores use the same window."""
    base = _imaging_floor(observer)
    alts = np.asarray(obj_alts)
    floor = np.full(np.shape(alts), base, dtype=float)
    ok = np.asarray(sun_alts) < -18
    if horizon_points:
        floor = np.maximum(floor, _horizon_limits(obj_az, horizon_points))
        ceiling = _horizon_ceiling(obj_az, horizon_points)
        if ceiling is not None:
            ok = ok & (alts <= ceiling)
            text = _tr("{0}° and the horizon, below the ceiling").format(f"{base:g}")
        else:
            text = _tr("{0}° and the horizon").format(f"{base:g}")
    else:
        text = f"{base:g}°"
    return ok & (alts >= floor), base, text


# ---------------------------------------------------
#  Worker thread
# ---------------------------------------------------
class CalculationThread(QThread):
    calculation_complete   = pyqtSignal(pd.DataFrame, str)
    lunar_phase_calculated = pyqtSignal(int, str, str)
    lst_calculated         = pyqtSignal(str)
    status_update          = pyqtSignal(str)

    def __init__(self, latitude, longitude, date, time, timezone,
                min_altitude, catalog_filters, object_limit,
                horizon_points=None, type_filters=None, sort_by_score=False,
                fov_arcmin=None, fill_gate=None):
        super().__init__()
        # Frame (width, height) in arcmin of the chosen equipment, or None.
        self.fov_arcmin = tuple(fov_arcmin) if fov_arcmin else None
        # (min %, max %, keep targets without a size) or None: no fill gate.
        self.fill_gate = tuple(fill_gate) if fill_gate else None
        self.latitude        = float(latitude)
        self.longitude       = float(longitude)
        self.date            = date
        self.time            = time
        self.timezone        = timezone
        self.min_altitude    = float(min_altitude)
        self.catalog_filters = list(catalog_filters or [])
        self.object_limit    = int(object_limit)
        self.horizon_points  = list(horizon_points or [])
        self.catalog_file    = self.get_catalog_file_path()
        self.type_filters    = list(type_filters) if type_filters else None
        self.sort_by_score = bool(sort_by_score)

    def get_catalog_file_path(self) -> str:
        app_root = _app_root()
        candidates = [
            os.path.join(app_root, "data", "catalogs", "celestial_catalog.csv"),
            os.path.join(app_root, "..", "data", "catalogs", "celestial_catalog.csv"),
            os.path.join(app_root, "..", "..", "data", "catalogs", "celestial_catalog.csv"),
            os.path.join(app_root, "celestial_catalog.csv"),
            os.path.join(app_root, "..", "..", "..", "data", "catalogs", "celestial_catalog.csv"),
        ]
        seen = set()
        unique_candidates = []
        for c in candidates:
            n = os.path.normpath(c)
            if n not in seen:
                seen.add(n)
                unique_candidates.append(n)

        for bundled in unique_candidates:
            if os.path.exists(bundled):
                return bundled

        self._catalog_search_paths = unique_candidates
        return ""   # caller detects empty string as not found


    def run(self):
        try:
            from astropy.utils import iers
            iers.conf.auto_download = False
            iers.conf.auto_max_age = None

            local_tz = pytz.timezone(self.timezone)
            naive    = datetime.strptime(f"{self.date} {self.time}", "%Y-%m-%d %H:%M")
            local_dt = local_tz.localize(naive)
            t        = Time(local_dt)

            loc = EarthLocation(lat=self.latitude * u.deg,
                                lon=self.longitude * u.deg, height=0 * u.m)
            lst = t.sidereal_time("apparent", self.longitude * u.deg)
            self.lst_calculated.emit(
                self.tr("Local Sidereal Time: {0}").format(lst.to_string(unit=u.hour, precision=3)))

            phase_pct, phase_icon, rts = self.calculate_lunar_phase(t, loc, self.timezone)
            self.lunar_phase_calculated.emit(phase_pct, phase_icon, rts)

            catalog_file = self.catalog_file
            if not catalog_file or not os.path.exists(catalog_file):
                searched = getattr(self, "_catalog_search_paths", [])
                lines = ["Catalog file not found.", ""]
                if searched:
                    lines.append("Searched locations:")
                    for p in searched:
                        lines.append(f"  {p}")
                lines += ["", f"app root: {_app_root()}"]
                print(f"[WIMS] {chr(10).join(lines)}")
                self.calculation_complete.emit(
                    pd.DataFrame(),
                    self.tr("Catalog file not found — check console for details."))
                return

            df = _load_full_catalog(catalog_file)

            if self.catalog_filters:
                df = df[df["Catalog"].isin(self.catalog_filters)]

            # ── Object type filter ─────────────────────────────────────────
            if self.type_filters is not None and "Type" in df.columns:
                include_blank = "(blank)" in self.type_filters
                real_types    = [t for t in self.type_filters if t != "(blank)"]

                if include_blank and real_types:
                    df = df[df["Type"].isin(real_types) | df["Type"].isna() |
                            (df["Type"].astype(str).str.strip() == "")]
                elif include_blank:
                    df = df[df["Type"].isna() |
                            (df["Type"].astype(str).str.strip() == "")]
                elif real_types:
                    df = df[df["Type"].isin(real_types)]
                else:
                    df = df.iloc[0:0]

            df.dropna(subset=["RA", "Dec"], inplace=True)
            df.reset_index(drop=True, inplace=True)

            sky         = SkyCoord(ra=df["RA"].to_numpy() * u.deg,
                                   dec=df["Dec"].to_numpy() * u.deg, frame="icrs")
            altaz_frame = AltAz(obstime=t, location=loc)
            altaz       = sky.transform_to(altaz_frame)
            df["Altitude"] = np.round(altaz.alt.deg, 1)
            df["Azimuth"]  = np.round(altaz.az.deg,  1)

            moon_altaz = get_body("moon", t, loc).transform_to(altaz_frame)
            df["Degrees from Moon"] = np.round(altaz.separation(moon_altaz).deg, 2)

            # ── Custom horizon filter ──────────────────────────────────────
            if self.horizon_points:
                horizon_mins  = _horizon_min_alts_vectorized(
                    df["Azimuth"].to_numpy(), self.horizon_points)
                effective_min = np.maximum(horizon_mins, self.min_altitude)
                visible = df["Altitude"].to_numpy() >= effective_min
                ceiling = _horizon_ceiling(df["Azimuth"].to_numpy(), self.horizon_points)
                if ceiling is not None:          # under a balcony roof, say
                    visible &= df["Altitude"].to_numpy() <= ceiling
                df = df[visible]
            else:
                df = df[df["Altitude"] >= self.min_altitude]

            # ── Frame fill gate (sizes from the sky chart catalogs) ────────
            # Sizes for every candidate only when gating; otherwise just for
            # the rows listed (below), which keeps the first Calculate quick.
            if self.fov_arcmin and self.fill_gate is not None:
                _maj, _mnr, fill = self._sizes_and_fill(df)
                lo, hi, keep_unknown = self.fill_gate
                lo, hi = min(lo, hi), max(lo, hi)
                known = np.isfinite(fill)
                with np.errstate(invalid="ignore"):
                    keep = (known & (fill >= lo) & (fill <= hi)) | (~known & bool(keep_unknown))
                df = df[keep]

            ra_hours = df["RA"].to_numpy() * (24.0 / 360.0)
            minutes  = ((ra_hours - lst.hour) * u.hour) % (24 * u.hour)
            mins     = minutes.to_value(u.hour) * 60.0
            df["Minutes to Transit"]   = np.round(mins, 1)
            df["Before/After Transit"] = np.where(df["Minutes to Transit"] > 720,
                                                   "After", "Before")
            df["Minutes to Transit"]   = np.where(df["Minutes to Transit"] > 720,
                                                   1440 - df["Minutes to Transit"],
                                                   df["Minutes to Transit"])

            # ── Moon position and phase (shared by both scoring paths) ─────
            moon_body  = get_body("moon", t, loc)
            sun_body   = get_sun(t)
            elong      = moon_body.separation(sun_body).deg
            phase_pct  = int(round((1 - np.cos(np.radians(elong))) / 2 * 100))
            moon_coord = SkyCoord(ra=moon_body.ra.deg * u.deg,
                                  dec=moon_body.dec.deg * u.deg)

            # A score covers one night, noon to noon. Score the night that
            # holds Date+Time (the instant Alt/Az and the Moon are for): before
            # noon, that night began the evening before. The night views use
            # the same night (_night_date).
            score_date = _night_date(self.date, self.time)

            if self.sort_by_score:
                all_obj   = SkyCoord(ra=df["RA"].to_numpy() * u.deg,
                                     dec=df["Dec"].to_numpy() * u.deg)
                moon_seps = all_obj.separation(moon_coord).deg
                df["Score"] = _score_targets_batch(
                    df["RA"].to_numpy(), df["Dec"].to_numpy(),
                    self.latitude, self.longitude,
                    score_date, self.timezone,
                    moon_seps, phase_pct,
                    horizon_points=self.horizon_points,
                    min_alt=self.min_altitude,
                )
                df = df.nlargest(self.object_limit, "Score")
            else:
                df = df.nsmallest(self.object_limit, "Minutes to Transit")
                df = df.reset_index(drop=True)
                all_obj_trimmed   = SkyCoord(ra=df["RA"].to_numpy() * u.deg,
                                             dec=df["Dec"].to_numpy() * u.deg)
                moon_seps_trimmed = all_obj_trimmed.separation(moon_coord).deg
                df["Score"] = _score_targets_batch(
                    df["RA"].to_numpy(), df["Dec"].to_numpy(),
                    self.latitude, self.longitude,
                    score_date, self.timezone,
                    moon_seps_trimmed, phase_pct,
                    horizon_points=self.horizon_points,
                    min_alt=self.min_altitude,
                )

            # Size and Fill % of the rows listed
            df = df.copy()
            maj, mnr, fill = self._sizes_and_fill(df)
            df["Size"] = [_size_text(a, b) for a, b in zip(maj, mnr)]
            if fill is not None:
                df["Fill %"] = np.round(fill, 1)

            self.calculation_complete.emit(df, self.tr("Calculation complete."))
        except Exception as e:
            self.calculation_complete.emit(pd.DataFrame(), self.tr("Error: {0!s}").format(e))

    def _sizes_and_fill(self, df):
        """(major, minor) arcmin and Fill % (None without equipment) per row."""
        alt_names = (df["Alt Name"].to_numpy() if "Alt Name" in df.columns
                     else np.full(len(df), "", dtype=object))
        maj, mnr = _target_sizes(df["Name"].to_numpy(), alt_names)
        fill = _frame_fill_pct(maj, mnr, *self.fov_arcmin) if self.fov_arcmin else None
        return maj, mnr, fill

    def calculate_lunar_phase(self, t, loc, tz_name):
        moon  = get_body("moon", t, loc)
        sun   = get_sun(t)
        elong = moon.separation(sun).deg
        phase_pct = int(round((1 - np.cos(np.radians(elong))) / 2 * 100))
        future    = t + (6 * u.hour)
        is_waxing = (get_body("moon", future, loc)
                     .separation(get_sun(future)).deg > elong)

        name = "new_moon.png"
        if   0   <= elong < 9:    name = "new_moon.png"
        elif 9   <= elong < 18:   name = "waxing_crescent_1.png" if is_waxing else "waning_crescent_5.png"
        elif 18  <= elong < 27:   name = "waxing_crescent_2.png" if is_waxing else "waning_crescent_4.png"
        elif 27  <= elong < 36:   name = "waxing_crescent_3.png" if is_waxing else "waning_crescent_3.png"
        elif 36  <= elong < 45:   name = "waxing_crescent_4.png" if is_waxing else "waning_crescent_2.png"
        elif 45  <= elong < 54:   name = "waxing_crescent_5.png" if is_waxing else "waning_crescent_1.png"
        elif 54  <= elong < 90:   name = "first_quarter.png"     if is_waxing else "last_quarter.png"
        elif 90  <= elong < 108:  name = "waxing_gibbous_1.png"  if is_waxing else "waning_gibbous_4.png"
        elif 108 <= elong < 126:  name = "waxing_gibbous_2.png"  if is_waxing else "waning_gibbous_3.png"
        elif 126 <= elong < 144:  name = "waxing_gibbous_3.png"  if is_waxing else "waning_gibbous_2.png"
        elif 144 <= elong < 162:  name = "waxing_gibbous_4.png"  if is_waxing else "waning_gibbous_1.png"
        elif 162 <= elong <= 180: name = "full_moon.png"

        if   elong < 9:    phase_emoji = "🌑"
        elif elong < 45:   phase_emoji = "🌒" if is_waxing else "🌘"
        elif elong < 90:   phase_emoji = "🌓" if is_waxing else "🌗"
        elif elong < 135:  phase_emoji = "🌔" if is_waxing else "🌖"
        elif elong <= 180: phase_emoji = "🌕"
        else:              phase_emoji = "🌕"

        rts = self._moon_rise_transit_set(t, loc, tz_name, phase_emoji)
        return phase_pct, name, rts

    def _moon_rise_transit_set(self, t, loc, tz_name, phase_emoji="🌕"):
        try:
            local_tz = pytz.timezone(tz_name)
            t_start  = t - 12 * u.hour
            times    = t_start + np.linspace(0, 24, 1440) * u.hour
            alts     = _moon_alt(t_start, 24.0, 1440, loc)

            def _to_local(at):
                return (at.to_datetime(timezone=pytz.utc)
                        .astimezone(local_tz).strftime("%H:%M"))

            transit_str = _to_local(times[int(np.argmax(alts))])
            crossings   = np.where(np.diff(np.sign(alts)))[0]
            t_jd        = t.jd
            times_jd    = times.jd
            rise_cands, set_cands = [], []

            for ci in crossings:
                rising   = alts[ci + 1] > alts[ci]
                cjd      = 0.5 * (times_jd[ci] + times_jd[ci + 1])
                cands    = rise_cands if rising else set_cands
                cands.append((abs(cjd - t_jd), int(ci)))

            rise_str = _to_local(times[min(rise_cands)[1]]) if rise_cands else "—"
            set_str  = _to_local(times[min(set_cands)[1]])  if set_cands  else "—"
            return self.tr("{0} Rise: {1}   Transit: {2}   Set: {3}").format(
                phase_emoji, rise_str, transit_str, set_str)
        except Exception as e:
            return self.tr("Moon times unavailable ({0})").format(e)


# ---------------------------------------------------
#  Object detail worker (runs SIMBAD query off-thread)
# ---------------------------------------------------
class ObjectDetailThread(QThread):
    result_ready = pyqtSignal(dict)

    def __init__(self, name, ra_deg, dec_deg, alt_name: str = ""):
        super().__init__()
        self.name     = name
        self.alt_name = alt_name.strip() if alt_name else ""
        self.ra_deg   = float(ra_deg)
        self.dec_deg  = float(dec_deg)

    def run(self):
        info = {"name": self.name, "ra": self.ra_deg, "dec": self.dec_deg,
                "simbad": None, "error": None}
        try:
            from setiastro.saspro import cds_health
            from astropy.coordinates import SkyCoord
            import astropy.units as u

            # On whichever SIMBAD mirror is answering; a bare Simbad() goes
            # to Strasbourg. Raises (-> info["error"]) when none is.
            s = cds_health.simbad_client()
            s.reset_votable_fields()
            s.add_votable_fields("otype", "flux(V)", "flux(B)", "rvz_redshift",
                                 "rvz_radvel", "sptype", "dim")

            def _variants_for(n: str) -> list:
                n = " ".join(n.split())
                variants = [n, n.replace(" ", "")]

                import re
                # Space-normalize catalog prefix
                spaced = re.sub(
                    r'^(NGC|IC|M|UGC|PGC|ACO|LBN|LDN|SH2|PNG|PN-G)\s*(\d)',
                    r'\1 \2', n, flags=re.IGNORECASE)
                if spaced not in variants:
                    variants.append(spaced)

                # ── PK ↔ PN-G cross-reference ──────────────────────────────
                # If name looks like a PN-G designation, also try PK prefix
                # e.g. "PN-G 063.1+13.9" → try "PK 063.1+13.9", "PK063.1+13.9"
                png_match = re.match(
                    r'^pn-?g\s*([\d.]+[+-][\d.]+)',
                    n.strip().lower()
                )
                if png_match:
                    coords = png_match.group(1)
                    for pk_form in (f"PK {coords}", f"PK{coords}"):
                        if pk_form not in variants:
                            variants.append(pk_form)

                # If name looks like a PK designation, also try PN-G prefix
                pk_match = re.match(r'^pk\s*([\d.]+[+-][\d.]+)', n.strip().lower())
                if pk_match:
                    coords = pk_match.group(1)
                    for png_form in (f"PN G{coords}", f"PNG {coords}",
                                     f"PN-G {coords}", f"PN-G{coords}"):
                        if png_form not in variants:
                            variants.append(png_form)

                return variants

            # Collect all names we have
            all_names = [self.name]
            if self.alt_name and self.alt_name not in ("—", "nan", "None", ""):
                all_names.append(self.alt_name)

            # Sort: NGC/IC/M names first, then everything else
            def _priority(n):
                nu = n.upper().strip()
                if nu.startswith(("NGC", "IC", "M ")):
                    return 0
                return 1

            all_names.sort(key=_priority)

            name_variants = []
            seen = set()
            for n in all_names:
                for v in _variants_for(n):
                    if v not in seen:
                        seen.add(v)
                        name_variants.append(v)

            # Keep the existing Abell expansion logic
            clean_name = " ".join(self.name.split())
            name_lower = clean_name.lower()
            if name_lower.startswith("abell"):
                num = clean_name.split(None, 1)[1].strip() if " " in clean_name else clean_name[5:].strip()
                for prefix in ("ACO", "aco", "Abell"):
                    for v in (f"{prefix} {num}", f"{prefix}{num}"):
                        if v not in seen:
                            seen.add(v)
                            name_variants.append(v)

            seen = set()
            name_variants = [v for v in name_variants if not (v in seen or seen.add(v))]

            tbl = None
            for variant in name_variants:
                try:
                    tbl = s.query_object(variant)
                    if tbl is not None and len(tbl) > 0:
                        break
                    tbl = None
                except Exception:
                    tbl = None

            # TAP ADQL fallback — handles ACO/Abell and other catalogs query_object misses
            if tbl is None or len(tbl) == 0:
                try:
                    from astroquery.utils.tap.core import TapPlus
                    # The mirror `s` is on, not a hard-coded Strasbourg.
                    tap = TapPlus(url=f"https://{s.server}/simbad/sim-tap")
                    for variant in name_variants:
                        adql = f"""
                            SELECT b.main_id, b.ra, b.dec, b.otype, b.rvz_radvel,
                                   b.rvz_redshift, b.sp_type,
                                   f1.flux as flux_v, f2.flux as flux_b
                            FROM basic b
                            LEFT JOIN flux f1 ON f1.oidref = b.oid AND f1.filter = 'V'
                            LEFT JOIN flux f2 ON f2.oidref = b.oid AND f2.filter = 'B'
                            JOIN ident i ON i.oidref = b.oid
                            WHERE i.id = '{variant}'
                        """
                        result = tap.launch_job(adql).get_results()
                        if result is not None and len(result) > 0:
                            tbl = result
                            break
                except Exception:
                    pass

            if tbl is not None and len(tbl) > 0:
                row = tbl[0]
                def _val(*cols):
                    for col in cols:
                        if col in tbl.colnames:
                            try:
                                v = row[col]
                                s2 = v.decode() if isinstance(v, bytes) else str(v)
                                if s2 not in ("--", "nan", "", "None", "masked"):
                                    return s2
                            except Exception:
                                pass
                    return "—"
                info["simbad"] = {
                    "main_id":  _val("main_id", "MAIN_ID"),
                    "otype":    _val("otype", "OTYPE"),
                    "vmag":     _val("flux_v", "V", "FLUX_V"),
                    "bmag":     _val("flux_b", "B", "FLUX_B"),
                    "rv":       _val("rvz_radvel", "RVZ_RADVEL"),
                    "redshift": _val("rvz_redshift", "RVZ_REDSHIFT"),
                    "sp_type":  _val("sp_type", "SP_TYPE"),
                    "maj_axis": _val("galdim_majaxis"),
                    "min_axis": _val("galdim_minaxis"),
                }
            else:
                info["simbad"] = {}
        except Exception as e:
            info["error"] = str(e)
        self.result_ready.emit(info)


# ---------------------------------------------------
#  CDS name lookup, VSX details, Send to NINA
# ---------------------------------------------------
# Lookup threads are parentless and can outlive the dialog that started them
# (Sesame can take ~17 s): keep a reference until each one finishes.
_LIVE_THREADS: set = set()


def _keep_thread(th: QThread) -> None:
    _LIVE_THREADS.add(th)
    th.finished.connect(lambda t=th: _LIVE_THREADS.discard(t))


class _NameResolveThread(QThread):
    """A name the WIMS catalog doesn't have -> J2000 position, through CDS's
    Sesame (SIMBAD, VizieR, NED), racing the mirrors cds_health knows."""
    done = pyqtSignal(int, str, object, str)     # token, name, (ra, dec) or None, why

    def __init__(self, token: int, name: str):
        super().__init__()
        self.token = token
        self.name = name

    def run(self):
        hit, why = None, ""
        try:
            from setiastro.saspro import cds_health
            res = cds_health.sesame_resolve(self.name, timeout=10.0)
            if res is not None:
                hit = (float(res[0]), float(res[1]))
            else:
                why = cds_health.sesame_resolve.last or "not found"
        except Exception as e:
            why = f"{type(e).__name__}: {e}"
        print(f"[WIMS] CDS lookup '{self.name}': {hit if hit else why}")
        self.done.emit(self.token, self.name, hit, why)


# Deep-sky designations: VSX has nothing under them, and a position search at
# a galaxy or nebula centre would only turn up an unrelated star.
_DSO_NAME_RE = re.compile(
    r"^\s*(m|ngc|ic|ugc|pgc|eso|mcg|arp|hcg|abell|aco|sh\s*2|sh2|sharpless|lbn|ldn|vdb|ced|"
    r"cederblad|rcw|barnard|b|collinder|cr|melotte|mel|trumpler|tr|stock|berkeley|be|king|"
    r"ruprecht|ru|png|pn\s*g|pn-g|pk|mbm|gum|dwb|caldwell|c)[\s\-_]*\d", re.IGNORECASE)

_VSX_API = "https://aavso.org/vsx/index.php"      # www.aavso.org answers with a 301
_VSX_HEADERS = {"User-Agent": "SetiAstroSuitePro (What's In My Sky)"}  # curl's is challenged
_VSX_CONE_DEG = 15.0 / 3600.0


def _looks_like_dso(name: str) -> bool:
    return bool(_DSO_NAME_RE.match(name or ""))


def _sep_arcsec(ra1, dec1, ra2, dec2) -> float:
    r1, d1, r2, d2 = map(np.radians, (ra1, dec1, ra2, dec2))
    c = np.sin(d1) * np.sin(d2) + np.cos(d1) * np.cos(d2) * np.cos(r1 - r2)
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))) * 3600.0)


class _VSXLookupThread(QThread):
    """The object's AAVSO VSX record: by name, then (for star-like names and
    positions from CDS or typed in) the nearest variable within 15 arcsec.
    Emits {"rec": VSX object dict, "sep": arcsec or None}, or None."""
    done = pyqtSignal(object)

    def __init__(self, name: str, ra: float, dec: float, source: str = "catalog"):
        super().__init__()
        self.name = (name or "").strip()
        self.ra, self.dec = float(ra), float(dec)
        self.source = source or "catalog"

    def run(self):
        out = None
        is_dso = _looks_like_dso(self.name)
        by_name = bool(self.name) and not is_dso
        by_pos = self.source in ("cds", "manual") or not is_dso
        try:
            import requests
            if by_name:
                r = requests.get(_VSX_API, params={"view": "api.object", "ident": self.name,
                                                   "format": "json"},
                                 headers=_VSX_HEADERS, timeout=15)
                o = (r.json() or {}).get("VSXObject") if r.ok else None
                if isinstance(o, dict) and o:
                    out = {"rec": o, "sep": None}
            if out is None and by_pos:
                r = requests.get(_VSX_API, params={
                    "view": "api.list", "ra": f"{self.ra:.6f}", "dec": f"{self.dec:.6f}",
                    "radius": f"{_VSX_CONE_DEG:.6f}", "format": "json"},
                    headers=_VSX_HEADERS, timeout=15)
                objs = []
                if r.ok:
                    objs = ((r.json() or {}).get("VSXObjects") or {}).get("VSXObject") or []
                if isinstance(objs, dict):
                    objs = [objs]
                best = None
                for o in objs:
                    try:
                        sep = _sep_arcsec(self.ra, self.dec, float(o["RA2000"]),
                                          float(o["Declination2000"]))
                    except (KeyError, TypeError, ValueError):
                        continue
                    if best is None or sep < best[0]:
                        best = (sep, o)
                if best is not None:
                    out = {"rec": best[1], "sep": best[0]}
        except Exception as e:
            print(f"[WIMS] VSX lookup '{self.name}': {type(e).__name__}: {e}")
        self.done.emit(out)


def _vsx_url(rec: dict) -> str:
    from urllib.parse import quote
    oid = str(rec.get("OID") or "").strip()
    if oid:
        return f"{_VSX_API}?view=detail.top&oid={quote(oid)}"
    return f"{_VSX_API}?view=results.get&ident={quote(str(rec.get('Name') or ''))}"


def _vsx_html(rec: dict, sep) -> str:
    """The VSX record as a two-column table (labels line up in any font)."""
    from html import escape

    def v(key):
        s = str(rec.get(key) or "").strip()
        return s or "—"
    hi, lo = str(rec.get("MaxMag") or "").strip(), str(rec.get("MinMag") or "").strip()
    if hi and lo.startswith("("):
        rng = _tr("{0}, amplitude {1}").format(hi, lo)
    else:
        rng = " – ".join(x for x in (hi, lo) if x) or "—"
    per = v("Period")
    groups = [
        [(_tr("VSX name"), v("Name")), ("AUID", v("AUID")), (_tr("Category"), v("Category"))],
        [(_tr("Variability type"), v("VariabilityType")),
         (_tr("Period"), per if per == "—" else _tr("{0} d").format(per)),
         (_tr("Brightness range"), rng),
         (_tr("Epoch (JD)"), v("Epoch")),
         (_tr("Spectral type"), v("SpectralType")),
         (_tr("Constellation"), v("Constellation")),
         (_tr("Discoverer"), v("Discoverer"))],
        [("RA (J2000)", f"{v('RA2000')}°"), ("Dec (J2000)", f"{v('Declination2000')}°")],
    ]
    rows = []
    for gi, group in enumerate(groups):
        for li, (label, value) in enumerate(group):
            pad = "padding-top:10px; " if gi and not li else ""
            rows.append(f"<tr><td style='{pad}padding-right:18px;'>{escape(label)}</td>"
                        f"<td style='{pad}'>{escape(value)}</td></tr>")
    html = "<table cellspacing='0' cellpadding='1'>" + "".join(rows) + "</table>"
    if sep is not None:
        html += "<p>" + escape(_tr(
            "Found by position: {0:.1f}\u2033 from this object, in the AAVSO International "
            "Variable Star Index (VSX).").format(sep)) + "</p>"
    return html


def _add_vsx_tab(tabs: QTabWidget, found: dict) -> None:
    """A VSX tab at the end, so the tab numbers the context menu opens by stay put."""
    rec, sep = found["rec"], found.get("sep")
    w = QWidget()
    lay = QVBoxLayout(w)
    txt = QTextEdit()
    txt.setReadOnly(True)
    txt.setStyleSheet("font-size: 13px;")
    txt.setHtml(_vsx_html(rec, sep))
    lay.addWidget(txt, 1)
    row = QHBoxLayout()
    row.addStretch()
    btn = QPushButton(_tr("Open VSX Page"))
    btn.setToolTip(_tr("The star's page in AAVSO's International Variable Star Index, in your "
                       "web browser."))
    url = _vsx_url(rec)
    btn.clicked.connect(lambda: webbrowser.open(url))
    row.addWidget(btn)
    lay.addLayout(row)
    tabs.addTab(w, _tr("VSX — {0}").format(str(rec.get("Name") or "").strip()))


def _start_vsx_lookup(owner, tabs: QTabWidget, name: str, ra: float, dec: float,
                      source: str = "catalog") -> None:
    """Look the object up in VSX in the background; add a VSX tab only if it is
    a known variable star."""
    th = _VSXLookupThread(name, ra, dec, source)

    def _ready(found, tabs=tabs):
        if found and not sip.isdeleted(tabs):
            _add_vsx_tab(tabs, found)
    th.done.connect(_ready)
    _keep_thread(th)
    owner._vsx_thread = th
    th.start()


def _add_nina_button(row: QHBoxLayout, parent: QWidget, get_obj) -> None:
    """A Send to NINA button (Windows only: NINA runs there and the answer is
    served to this PC only). get_obj() -> {"name", "ra", "dec"}."""
    from setiastro.saspro import nina_planetarium as nina
    if not nina.available():
        return
    btn = QPushButton(_tr("Send to NINA"))
    btn.setToolTip(_tr(
        "Make this object the target NINA gets from its planetarium button (Framing Assistant "
        "or a sequence target). SASpro answers NINA as Stellarium: in NINA, set Options > "
        "Equipment > Planetarium to Stellarium, host localhost."))

    def _go():
        d = get_obj()
        msg = nina.send_to_nina(parent, d["name"], d["ra"], d["dec"])
        if msg and not sip.isdeleted(btn):
            QToolTip.showText(btn.mapToGlobal(btn.rect().bottomLeft()), msg, btn)
    btn.clicked.connect(_go)
    row.addWidget(btn)


# ---------------------------------------------------
#  Fast sky geometry
# ---------------------------------------------------
# astropy's ICRS -> AltAz transform redoes ERFA's whole astrometry set-up
# (ephemerides, precession-nutation, aberration) for every timestamp, ~0.1 ms
# each, so the year sweep behind Analyze (365 nights x 144 steps) took ~25 s
# and a score-sorted Calculate took minutes. Those inputs move slowly, so here
# they are computed at knots and interpolated (cubic): a star's and the Sun's
# geocentric apparent place (CIRS) daily, the Moon's topocentric place every
# half hour. The last step, apparent place -> alt/az, is erfa.atioq as in
# astropy's own transform, from one ERFA context per night whose Earth
# rotation angle advances linearly (it is linear in UT1). That context
# supplies diurnal aberration for the geocentric places; the Sun's ~9 arcsec
# parallax is an altitude term. Agreement with the full transform is a small
# fraction of an arcsecond.

_SCORE_STEPS = 144   # samples per noon-to-noon window for scores (~10 min)
_CURVE_STEPS = 288   # samples per window for plots (~5 min)
_ERA_RAD_PER_DAY = 2.0 * np.pi * 1.00273781191135448   # Earth rotation angle per UT1 day
_EARTH_EQ_RADIUS_KM = 6378.137


def _local_start_times(date_strs, tz_name, hour=12):
    """Time array: local hour:00 on each date (DST-aware), in UTC."""
    local_tz = pytz.timezone(tz_name)
    out = []
    for d in date_strs:
        nv = datetime.strptime(d, "%Y-%m-%d")
        out.append(local_tz.localize(datetime(nv.year, nv.month, nv.day, hour, 0)))
    return Time(out)


def _night_date(date_str, time_str=None):
    """The night (local noon to noon) that holds date_str time_str, named by
    the date it starts on: before noon that is the day before (01:30 on the
    4th is the night of the 3rd). The Score and every night view (visibility
    plots, Weekly Score, Full Year, Field Rotation) use this night. Without a
    readable time or date, date_str comes back unchanged."""
    try:
        hour = datetime.strptime(str(time_str or "").strip(), "%H:%M").hour
        day = datetime.strptime(date_str, "%Y-%m-%d")
    except (TypeError, ValueError):
        return date_str
    if hour >= 12:
        return date_str
    from datetime import timedelta
    return (day - timedelta(days=1)).strftime("%Y-%m-%d")


def _observer_night(observer):
    """_night_date of an observer dict's Date and Time (today without a date)."""
    return _night_date(observer.get("date") or datetime.now().strftime("%Y-%m-%d"),
                       observer.get("time"))


def _window_grid(t_start, steps):
    """(windows, steps) Time grid: t_start + linspace(0, 24, steps) hours."""
    return t_start.reshape(-1, 1) + (np.linspace(0, 24, steps) * u.hour)[None, :]


def _knot_grid(jd_lo, jd_hi, step):
    """Knot times (UTC jd) every `step` days covering [jd_lo, jd_hi] with the
    margin a 4-point cubic needs. Returns (first knot, knots)."""
    k0 = jd_lo - step
    return k0, k0 + step * np.arange(int(np.floor((jd_hi - k0) / step)) + 4)


def _cubic(vals, pos):
    """4-point Lagrange interpolation of vals[..., K] (knots at 0..K-1) at the
    fractional knot positions pos (1 <= pos < K-2)."""
    i = np.floor(pos).astype(np.intp)
    t = pos - i
    w0 = -t * (t - 1.0) * (t - 2.0) / 6.0
    w1 = (t + 1.0) * (t - 1.0) * (t - 2.0) / 2.0
    w2 = -(t + 1.0) * t * (t - 2.0) / 2.0
    w3 = (t + 1.0) * t * (t - 1.0) / 6.0
    return (vals[..., i - 1] * w0 + vals[..., i] * w1
            + vals[..., i + 1] * w2 + vals[..., i + 2] * w3)


def _apparent_at_knots(coord, kt, loc=None):
    """CIRS place at knot times kt: (ra, dec) radians, RA unwrapped along the
    knots, and the transformed coordinate. Geocentric unless loc is given."""
    frame = CIRS(obstime=kt) if loc is None else CIRS(obstime=kt, location=loc)
    c = coord.transform_to(frame)
    ra = np.unwrap(np.asarray(c.ra.rad, dtype=float), axis=-1)
    return ra, np.asarray(c.dec.rad, dtype=float), c


def _night_astrom(t_start, lat, lon, steps, days=1.0, diurnal=True):
    """ERFA CIRS -> observed context for each (window, step) of `days` from
    t_start: polar motion, latitude and Earth rotation as astropy's AltAz
    transform uses them. diurnal=True keeps diurnal aberration, which
    geocentric places need; astropy's topocentric CIRS already carries it."""
    t = t_start.reshape(-1)
    tt, ut1 = t.tt, t.ut1
    try:
        from astropy.coordinates.builtin_frames.utils import get_polar_motion
        xp, yp = get_polar_motion(t)
    except Exception:
        xp = yp = np.zeros(t.shape)
    astrom = erfa.apio(erfa.sp00(tt.jd1, tt.jd2), erfa.era00(ut1.jd1, ut1.jd2),
                       np.radians(lon), np.radians(lat), 0.0, xp, yp, 0.0, 0.0)
    if not diurnal:
        astrom["diurab"] = 0.0
    grid = np.repeat(astrom[:, None], steps, axis=1)
    grid["eral"] = (astrom["eral"][:, None]
                    + _ERA_RAD_PER_DAY * days * np.linspace(0.0, 1.0, steps)[None, :])
    return grid


def _observed_deg(ra_rad, dec_rad, astrom):
    """CIRS place -> (altitude, azimuth from N through E) in degrees."""
    aob, zob, _, _, _ = erfa.atioq(ra_rad, dec_rad, astrom)
    return 90.0 - np.degrees(zob), np.degrees(aob)


def _window_knot_pos(t_start, steps, k0, step=1.0):
    """Fractional knot positions of every (window, step) sample."""
    jd0 = np.atleast_1d(t_start.jd)
    return (jd0[:, None] + np.linspace(0.0, 1.0, steps)[None, :] - k0) / step


def _star_alt_az(ra_deg, dec_deg, t_start, steps, astrom):
    """One fixed object's (altitude, azimuth) over (windows, steps)."""
    jd0 = np.atleast_1d(t_start.jd)
    k0, kjd = _knot_grid(jd0.min(), jd0.max() + 1.0, 1.0)
    ra, dec, _ = _apparent_at_knots(SkyCoord(ra=ra_deg * u.deg, dec=dec_deg * u.deg),
                                    Time(kjd, format="jd", scale="utc"))
    pos = _window_knot_pos(t_start, steps, k0)
    return _observed_deg(_cubic(ra, pos), _cubic(dec, pos), astrom)


def _sun_alt(t_start, steps, astrom, loc):
    """Sun altitude over (windows, steps): geocentric place at daily knots
    plus its parallax for the observer (up to ~9 arcsec, as an altitude term)."""
    jd0 = np.atleast_1d(t_start.jd)
    k0, kjd = _knot_grid(jd0.min(), jd0.max() + 1.0, 1.0)
    kt = Time(kjd, format="jd", scale="utc")
    ra, dec, c = _apparent_at_knots(get_sun(kt), kt)
    pos = _window_knot_pos(t_start, steps, k0)
    alt, _ = _observed_deg(_cubic(ra, pos), _cubic(dec, pos), astrom)
    rho_km = float(np.sqrt(loc.x.to_value(u.km) ** 2 + loc.y.to_value(u.km) ** 2
                           + loc.z.to_value(u.km) ** 2))
    par = np.arcsin(rho_km / _cubic(np.asarray(c.distance.to_value(u.km), float), pos))
    return alt - np.degrees(par * np.cos(np.radians(alt)))


def _moon_alt(t_start, hours, steps, loc):
    """Moon altitude at `steps` even times over `hours` from t_start (a single
    Time): topocentric place every half hour, cubic in between."""
    jd0 = float(t_start.jd)
    days = hours / 24.0
    step = 1.0 / 48.0
    k0, kjd = _knot_grid(jd0, jd0 + days, step)
    kt = Time(kjd, format="jd", scale="utc")
    ra, dec, _ = _apparent_at_knots(get_body("moon", kt, loc), kt, loc)
    pos = (jd0 + days * np.linspace(0.0, 1.0, steps) - k0) / step
    astrom = _night_astrom(t_start, loc.lat.deg, loc.lon.deg, steps, days=days, diurnal=False)
    return _observed_deg(_cubic(ra, pos), _cubic(dec, pos), astrom[0])[0]


def _scores_from_alts(obj_alt, obj_az, sun_alt, moon_sep, phase_pct, horizon_points=None,
                      floor=20.0):
    """0-100 observability per row of (rows, steps) altitudes: 25 % share of
    astronomical night (Sun < -18 deg) inside the imaging window, 40 % share
    of it above 30 deg as well, 35 % Moon avoidance. The window is the one
    the visibility plots show: above `floor` (_imaging_floor: the WIMS Min
    Altitude, 20 deg while unset) or the custom horizon where higher, and
    under the horizon's ceiling if it has one. sun_alt broadcasts against
    obj_alt; moon_sep and phase_pct are per row. A row without astronomical
    night scores 0. (floor 20, no ceiling = the original 30/20 model.)"""
    astro = np.broadcast_to(sun_alt < -18, obj_alt.shape)
    if horizon_points:
        lim = np.maximum(_horizon_limits(obj_az, horizon_points), floor)
    else:
        lim = floor
    above_quality = obj_alt >= np.maximum(lim, 30.0)
    above_window  = obj_alt >= lim
    ceiling = _horizon_ceiling(obj_az, horizon_points) if horizon_points else None
    if ceiling is not None:
        below = obj_alt <= ceiling
        above_quality = above_quality & below
        above_window  = above_window & below
    total = astro.sum(axis=1).astype(float)
    safe = np.where(total > 0, total, 1.0)
    alt_score    = (astro & above_quality).sum(axis=1) / safe
    window_score = (astro & above_window).sum(axis=1) / safe
    sep_norm   = np.minimum(1.0, np.asarray(moon_sep, float) / 90.0)
    phase_norm = 1.0 - (np.asarray(phase_pct, float) / 100.0)
    moon_score = sep_norm * (0.5 + 0.5 * phase_norm)
    raw = (alt_score * 0.40 + moon_score * 0.35 + window_score * 0.25) * 100
    return np.array([round(float(r), 1) if t > 0 else 0.0 for r, t in zip(raw, total)])


def _score_nights(ra_deg, dec_deg, lat, lon, date_strs, tz_name, horizon_points=None,
                  min_alt=0.0):
    """[(score, moon phase %), ...] for one object on each date's night, the
    model of _score_target_for_date in a handful of vectorised calls.
    min_alt: the WIMS Min Altitude (0 = unset, the 20 deg window)."""
    date_strs = list(date_strs)
    if not date_strs:
        return []
    try:
        loc = EarthLocation(lat=lat * u.deg, lon=lon * u.deg, height=0 * u.m)
        obj = SkyCoord(ra=ra_deg * u.deg, dec=dec_deg * u.deg)

        # Moon phase and separation at the local midnight inside each scored
        # night (D evening -> D+1 morning), i.e. 00:00 on D+1, as Calculate
        # takes the Moon at the chosen time of that night. (Before 2026-12 it
        # was 00:00 on D: a day early, up to ~13 deg and ~12 % of phase off.)
        from datetime import timedelta
        next_days = [(datetime.strptime(d, "%Y-%m-%d") + timedelta(days=1)).strftime("%Y-%m-%d")
                     for d in date_strs]
        t_mid = _local_start_times(next_days, tz_name, hour=0)
        moon = get_body("moon", t_mid, loc)
        elong = np.atleast_1d(moon.separation(get_sun(t_mid)).deg)
        phases = [int(round((1 - np.cos(np.radians(float(e)))) / 2 * 100)) for e in elong]
        seps = np.atleast_1d(obj.separation(
            SkyCoord(ra=moon.ra.deg * u.deg, dec=moon.dec.deg * u.deg)).deg)

        t_start = _local_start_times(date_strs, tz_name)
        astrom = _night_astrom(t_start, lat, lon, _SCORE_STEPS)
        alt, az = _star_alt_az(ra_deg, dec_deg, t_start, _SCORE_STEPS, astrom)
        sun_alt = _sun_alt(t_start, _SCORE_STEPS, astrom, loc)
        scores = _scores_from_alts(alt, az, sun_alt, seps, phases, horizon_points,
                                   floor=_floor_from_min_alt(min_alt))
        return [(float(s), int(p)) for s, p in zip(scores, phases)]
    except Exception:
        return [(0.0, 0) for _ in date_strs]


# ---------------------------------------------------
#  Altitude / visibility dialog
# ---------------------------------------------------
def _object_sun_track(ra_deg, dec_deg, lat, lon, date_str, tz_name, steps=_CURVE_STEPS):
    """(object altitude, object azimuth, Sun altitude), degrees, at `steps`
    even times from noon on date_str to the next noon (also used by the
    field-rotation calculator)."""
    loc = EarthLocation(lat=lat * u.deg, lon=lon * u.deg, height=0 * u.m)
    t_start = _local_start_times([date_str], tz_name)
    astrom = _night_astrom(t_start, lat, lon, steps)
    obj_alts, obj_az = _star_alt_az(ra_deg, dec_deg, t_start, steps, astrom)
    sun_alts = _sun_alt(t_start, steps, astrom, loc)
    return obj_alts[0], obj_az[0], sun_alts[0]


def _compute_alt_curve(ra_deg, dec_deg, lat, lon, date_str, tz_name, with_az=False):
    """Object, Sun and Moon altitude from noon on date_str to the next noon
    (288 steps). With with_az, the object's azimuth is appended."""
    obj_alts, obj_az, sun_alts = _object_sun_track(ra_deg, dec_deg, lat, lon,
                                                   date_str, tz_name, _CURVE_STEPS)
    loc = EarthLocation(lat=lat * u.deg, lon=lon * u.deg, height=0 * u.m)
    t_start = _local_start_times([date_str], tz_name)
    moon_alts = _moon_alt(t_start[0], 24.0, _CURVE_STEPS, loc)
    times = _window_grid(t_start, _CURVE_STEPS)[0]

    # Use cumulative hours from noon (12, 13, ... 24, 25 ... 36)
    # so the plot runs noon→midnight→noon without wrapping
    local_hours = 12.0 + np.linspace(0, 24, _CURVE_STEPS)

    out = (times, local_hours, obj_alts, sun_alts, moon_alts, loc)
    return out + (obj_az,) if with_az else out

def _score_targets_batch(ra_arr, dec_arr, lat, lon, date_str, tz_name,
                          moon_seps, phase_pct, horizon_points=None, min_alt=0.0):
    """0-100 observability score for every object on one night (moon_seps per
    object, phase_pct for the night). Objects go through in blocks of 4096
    to bound the (objects x steps) arrays. min_alt: the WIMS Min Altitude."""
    N = len(ra_arr)
    scores = np.zeros(N, dtype=float)
    if N == 0:
        return scores
    try:
        loc = EarthLocation(lat=lat * u.deg, lon=lon * u.deg, height=0 * u.m)
        t_start = _local_start_times([date_str], tz_name)
        astrom = _night_astrom(t_start, lat, lon, _SCORE_STEPS)
        sun_alt = _sun_alt(t_start, _SCORE_STEPS, astrom, loc)
        # Only astronomical-night steps count toward a score, so the objects
        # are placed at those steps alone (none: every score is 0).
        night = np.flatnonzero(sun_alt[0] < -18)
        if night.size == 0:
            return scores
        jd0 = float(t_start.jd[0])
        k0, kjd = _knot_grid(jd0, jd0 + 1.0, 1.0)
        objs = SkyCoord(ra=np.asarray(ra_arr, float)[:, None] * u.deg,
                        dec=np.asarray(dec_arr, float)[:, None] * u.deg)
        ra_k, dec_k, _ = _apparent_at_knots(objs, Time(kjd, format="jd", scale="utc"))
        pos = _window_knot_pos(t_start, _SCORE_STEPS, k0)[0][night]
        astrom_n, sun_n = astrom[0][night], sun_alt[:, night]
        seps = np.asarray(moon_seps, float)
        for s in range(0, N, 4096):
            e = min(N, s + 4096)
            alt, az = _observed_deg(_cubic(ra_k[s:e], pos), _cubic(dec_k[s:e], pos), astrom_n)
            scores[s:e] = _scores_from_alts(alt, az, sun_n, seps[s:e],
                                            np.full(e - s, phase_pct), horizon_points,
                                            floor=_floor_from_min_alt(min_alt))
    except Exception:
        pass
    return scores

def _score_target(ra_deg, dec_deg, lat, lon, date_str, tz_name,
                  moon_sep_deg, phase_pct, horizon_points=None, min_alt=0.0):
    """Returns a 0-100 observability score for the target on the given night."""
    return float(_score_targets_batch([ra_deg], [dec_deg], lat, lon, date_str, tz_name,
                                      [moon_sep_deg], phase_pct, horizon_points,
                                      min_alt=min_alt)[0])

def _score_target_for_date(ra_deg, dec_deg, lat, lon, date_str, tz_name,
                            horizon_points=None, min_alt=0.0) -> tuple[float, int]:
    """
    Compute score + lunar phase% for a specific date (self-contained — computes
    moon position internally so it can be called for arbitrary dates).
    Returns (score, phase_pct).
    """
    return _score_nights(ra_deg, dec_deg, lat, lon, [date_str], tz_name,
                         horizon_points=horizon_points, min_alt=min_alt)[0]

def _score_badge(score) -> str:
    """Return an emoji badge + label for an observability score."""
    try:
        s = float(score)
    except (TypeError, ValueError):
        return ""
    if s < 35:
        return _tr("❌ Bad")
    elif s < 55:
        return _tr("🔴 Poor")
    elif s < 75:
        return _tr("🟡 Marginal")
    elif s < 90:
        return _tr("🟢 Good")
    else:
        return _tr("⭐ Excellent")

class ObjectVisibilityDialog(QDialog):
    def __init__(self, item_data: dict, observer: dict, parent=None):
        super().__init__(parent)
        self.item_data = item_data
        self.observer  = observer
        name = item_data.get("name", self.tr("Object"))
        self.setWindowTitle(self.tr("Visibility — {0}").format(name))
        self.resize(980, 640)
        self._detail_thread = None
        self._build_ui()
        self._compute_and_plot()
        self._fetch_simbad()
        # A fifth tab, only for a known variable star: its VSX record
        _start_vsx_lookup(self, self.tabs, name, item_data["ra"], item_data["dec"],
                          item_data.get("source", "catalog"))

    def _build_ui(self):
        outer = QVBoxLayout(self)
        outer.setContentsMargins(8, 8, 8, 8)
        outer.setSpacing(6)

        self.tabs = QTabWidget()
        outer.addWidget(self.tabs, 1)

        # ── Tab 1: Altitude / Visibility plot ─────────────────────────────
        self.plot_tab = QWidget()
        plot_lay = QVBoxLayout(self.plot_tab)
        plot_lay.setContentsMargins(4, 4, 4, 4)

        if _HAS_PG:
            self.plot_widget = pg.PlotWidget()
            self.plot_widget.setLabel("bottom", self.tr("Local Time (h)"))
            self.plot_widget.setLabel("left", self.tr("Altitude (°)"))
            self.plot_widget.showGrid(x=True, y=True, alpha=0.3)
            self.plot_widget.setYRange(-10, 90)
            self.plot_widget.addLine(y=0,  pen=pg.mkPen("w", width=1, style=Qt.PenStyle.DashLine))
            self.plot_widget.addLine(y=30, pen=pg.mkPen("g", width=1, style=Qt.PenStyle.DotLine))
            _plot_mouse_tip(self.plot_widget)
            plot_lay.addWidget(self.plot_widget)
        else:
            plot_lay.addWidget(QLabel(self.tr("pyqtgraph not installed — plot unavailable.")))

        self.summary_lbl = QLabel("")
        self.summary_lbl.setWordWrap(True)
        self.summary_lbl.setStyleSheet("font-size: 12px; padding: 4px;")
        plot_lay.addWidget(self.summary_lbl, 0)

        self.tabs.addTab(self.plot_tab, self.tr("Altitude && Visibility"))

        # ── Tab 2: Rise / Transit / Set ───────────────────────────────────
        self.rts_tab = QWidget()
        rts_lay = QVBoxLayout(self.rts_tab)
        self.rts_text = QTextEdit()
        self.rts_text.setReadOnly(True)
        self.rts_text.setStyleSheet("font-size: 13px;")
        rts_lay.addWidget(self.rts_text)
        self.tabs.addTab(self.rts_tab, self.tr("Rise / Transit / Set"))

        # ── Tab 3: SIMBAD Details ─────────────────────────────────────────
        self.simbad_tab = QWidget()
        simbad_lay = QVBoxLayout(self.simbad_tab)
        self.simbad_text = QTextEdit()
        self.simbad_text.setReadOnly(True)
        self.simbad_text.setStyleSheet("font-size: 13px;")
        self.simbad_text.setPlainText(self.tr("Querying SIMBAD…"))
        simbad_lay.addWidget(self.simbad_text)
        self.tabs.addTab(self.simbad_tab, self.tr("SIMBAD Details"))

        # ── Tab 4: Planet Separations ─────────────────────────────────────
        self.planet_tab = QWidget()
        planet_lay = QVBoxLayout(self.planet_tab)
        self.planet_text = QTextEdit()
        self.planet_text.setReadOnly(True)
        self.planet_text.setStyleSheet("font-size: 13px;")
        planet_lay.addWidget(self.planet_text)
        self.tabs.addTab(self.planet_tab, self.tr("Planet Separations"))

        # Bottom buttons
        btn_row = QHBoxLayout()
        btn_row.addStretch()
        open_finder = QPushButton(self.tr("Finder Chart…"))
        open_finder.setToolTip(_tr(
            "Open a Finder Chart centered on the object: a sky survey image with optional "
            "labels and your camera's frame."))
        open_finder.clicked.connect(self._open_finder_chart)
        open_aladin = QPushButton(self.tr("Open in Aladin"))
        open_aladin.setToolTip(_tr(
            "Show the object in Aladin Lite, the CDS online sky atlas, in your web browser "
            "(DSS2 color survey, 0.5° field)."))
        open_aladin.clicked.connect(self._open_aladin)
        open_astrobin = QPushButton(self.tr("Search AstroBin"))
        open_astrobin.setToolTip(_tr("Search AstroBin for other people's images of this object, "
                                     "in your web browser."))
        open_astrobin.clicked.connect(self._open_astrobin)
        close_btn = QPushButton(self.tr("Close"))
        close_btn.clicked.connect(self.close)
        for b in (open_finder, open_aladin, open_astrobin):
            btn_row.addWidget(b)
        _add_nina_button(btn_row, self, lambda: self.item_data)
        btn_row.addWidget(close_btn)
        outer.addLayout(btn_row, 0)

    def _open_finder_chart(self):
        try:
            from setiastro.saspro.finder_chart import FinderChartFromCoordDialog
            from PyQt6.QtCore import QSettings
        except ImportError as e:
            QMessageBox.warning(self, self.tr("Finder Chart"),
                self.tr("Finder chart module not available:\n{0}").format(e))
            return

        dlg = FinderChartFromCoordDialog(
            name=self.item_data.get("name", "Object"),
            ra_deg=self.item_data.get("ra", 0.0),
            dec_deg=self.item_data.get("dec", 0.0),
            settings=QSettings(),
            parent=self,
        )
        dlg.show()

    def _compute_and_plot(self):
        ra  = self.item_data["ra"]
        dec = self.item_data["dec"]
        lat = self.observer["lat"]
        lon = self.observer["lon"]
        tz  = self.observer["tz"]
        date_str = _observer_night(self.observer)   # the night Score covers
        name = self.item_data.get("name", self.tr("Object"))

        try:
            times, hrs, obj_alts, sun_alts, moon_alts, loc, obj_az = \
                _compute_alt_curve(ra, dec, lat, lon, date_str, tz, with_az=True)
        except Exception as e:
            self.summary_lbl.setText(self.tr("Could not compute visibility: {0}").format(e))
            return

        # ── Plot ──────────────────────────────────────────────────────────
        if _HAS_PG:
            pw = self.plot_widget
            pw.setXRange(12, 36, padding=0)

            # Custom tick labels: 12→23 then 0→12
            ticks = [(h, str(h if h <= 23 else h - 24))
                     for h in range(12, 37, 2)]
            pw.getAxis("bottom").setTicks([ticks])

            pw.setBackground(pg.mkColor(40, 55, 120, 255))

            # Find sun altitude crossing points and draw clean bands
            def _sun_x_at_threshold(threshold):
                """Find all x values where sun_alts crosses threshold."""
                crossings = []
                for i in range(len(sun_alts) - 1):
                    if (sun_alts[i] - threshold) * (sun_alts[i+1] - threshold) < 0:
                        # Linear interpolation
                        t = (threshold - sun_alts[i]) / (sun_alts[i+1] - sun_alts[i])
                        crossings.append(hrs[i] + t * (hrs[i+1] - hrs[i]))
                return crossings

            def _fill_region(x0, x1, color, alpha):
                region = pg.LinearRegionItem(
                    values=(x0, x1),
                    orientation='vertical',
                    brush=pg.mkBrush(*color, alpha),
                    pen=pg.mkPen(None),
                    movable=False,
                )
                pw.addItem(region)

            # Get crossing x positions for each twilight boundary
            civil_x      = _sun_x_at_threshold(-6)
            nautical_x   = _sun_x_at_threshold(-12)
            astro_x      = _sun_x_at_threshold(-18)

            x_min, x_max = float(hrs[0]), float(hrs[-1])

            # Night zone: between astro crossings (middle of plot)
            if len(astro_x) >= 2:
                _fill_region(astro_x[0],    astro_x[1],    (0,   0,  15), 200)
            elif len(astro_x) == 1:
                _fill_region(astro_x[0],    x_max,         (0,   0,  15), 200)

            # Nautical twilight bands
            if len(nautical_x) >= 2 and len(astro_x) >= 2:
                _fill_region(nautical_x[0], astro_x[0],    (10, 20,  60), 160)
                _fill_region(astro_x[1],    nautical_x[1], (10, 20,  60), 160)

            # Civil twilight bands
            if len(civil_x) >= 2 and len(nautical_x) >= 2:
                _fill_region(civil_x[0],    nautical_x[0], (20, 35,  90), 120)
                _fill_region(nautical_x[1], civil_x[1],    (20, 35,  90), 120)
            # Object altitude
            pw.plot(hrs, obj_alts,
                    pen=pg.mkPen("y", width=2.5),
                    name=name)

            # Moon altitude (dashed grey)
            pw.plot(hrs, moon_alts,
                    pen=pg.mkPen((180, 180, 180), width=1.2,
                                 style=Qt.PenStyle.DashLine),
                    name=self.tr("Moon"))

            # Horizon and 30° guide lines already added in _build_ui.
            # Imaging floor: the WIMS Min Altitude (20° while it is unset).
            pw.addLine(y=_imaging_floor(self.observer),
                       pen=pg.mkPen((90, 200, 255), width=1, style=Qt.PenStyle.DashDotLine))

            # Mark current observing time
            local_tz  = pytz.timezone(tz)
            naive     = datetime.strptime(
                f"{date_str} {self.observer.get('time','12:00')}",
                "%Y-%m-%d %H:%M")
            obs_local = local_tz.localize(naive)
            obs_hr = obs_local.hour + obs_local.minute / 60.0
            # Shift into noon-to-noon space
            if obs_hr < 12:
                obs_hr += 24
            pw.addLine(x=obs_hr, pen=pg.mkPen("r", width=1.5,
                                               style=Qt.PenStyle.DashLine))


            # ── Custom horizon overlay on altitude plot ────────────────────
            horizon_pts = self.item_data.get("horizon_points", [])
            if horizon_pts and _HAS_PG:
                # Build horizon altitude curve over the same hrs axis
                # hrs = noon-to-noon cumulative hours, times = matching astropy Time array
                # We need azimuth at each time step to look up horizon limit
                try:
                    # Horizon limit at each time step
                    h_lim = _horizon_limits(obj_az, horizon_pts)

                    # Draw as a filled region from 0 up to the horizon limit
                    # Use a FillBetweenItem for the blocked zone
                    h_top  = pg.PlotDataItem(hrs, h_lim)
                    h_bot  = pg.PlotDataItem(hrs, np.zeros_like(h_lim))
                    h_fill = pg.FillBetweenItem(
                        h_bot, h_top,
                        brush=pg.mkBrush(220, 60, 60, 70),
                    )
                    pw.addItem(h_fill)

                    # Draw the horizon limit line itself
                    pw.plot(hrs, h_lim,
                            pen=pg.mkPen((220, 80, 80), width=1.5,
                                         style=Qt.PenStyle.DashLine),
                            name=self.tr("Horizon limit"))
                    _plot_horizon_ceiling(pw, hrs, obj_az, horizon_pts, self.tr("Ceiling"))
                except Exception:
                    pass   # horizon overlay is best-effort

            # ── Azimuth compass labels along the object track ────────────────────
            try:
                def _az_to_compass(az: float) -> str:
                    dirs = ["N","NNE","NE","ENE","E","ESE","SE","SSE",
                            "S","SSW","SW","WSW","W","WNW","NW","NNW"]
                    idx = int((az + 11.25) / 22.5) % 16
                    return dirs[idx]

                # Sample every ~2 hours along the track, only where object is above -5°
                step = max(1, len(hrs) // 12)
                labeled_xs = set()
                for i in range(0, len(hrs), step):
                    alt_val = float(obj_alts[i])
                    if alt_val < -5:
                        continue
                    x = float(hrs[i])
                    y = float(alt_val)
                    # Avoid label crowding — skip if another label is within 1.5h
                    too_close = any(abs(x - lx) < 1.5 for lx in labeled_xs)
                    if too_close:
                        continue
                    labeled_xs.add(x)
                    compass = _az_to_compass(float(obj_az[i]))
                    lbl = pg.TextItem(
                        compass,
                        anchor=(0.5, 1.2),
                        color=(220, 180, 80),   # warm gold, distinct from the yellow track
                    )
                    lbl.setFont(__import__('PyQt6.QtGui', fromlist=['QFont']).QFont("", 7))
                    lbl.setPos(x, y)
                    pw.addItem(lbl)
            except Exception:
                pass  # compass labels are best-effort

            pw.addLegend()

        # ── Rise / Transit / Set tab ──────────────────────────────────────
        local_tz = pytz.timezone(tz)

        def _to_local(t):
            return (t.to_datetime(timezone=pytz.utc)
                    .astimezone(local_tz).strftime("%H:%M"))

        # Object crossings
        obj_cross = np.where(np.diff(np.sign(obj_alts)))[0]
        obj_rise = obj_set = "—"
        for ci in obj_cross:
            rising = obj_alts[ci + 1] > obj_alts[ci]
            ts = _to_local(times[ci])
            if rising and obj_rise == "—":
                obj_rise = ts
            elif not rising and obj_set == "—":
                obj_set = ts

        # Handle circumpolar / never-rises cases
        if obj_rise == "—" and obj_set == "—":
            if obj_alts.min() > 0:
                obj_rise = obj_set = self.tr("Circumpolar")
            else:
                obj_rise = obj_set = self.tr("Below horizon")
        peak_idx    = int(np.argmax(obj_alts))
        obj_transit = _to_local(times[peak_idx])
        peak_alt    = float(obj_alts[peak_idx])

        # Imaging window: astronomical night, above the WIMS Min Altitude (20°
        # while unset) or the custom horizon where that is higher
        imaging_mask, _floor, floor_txt = _imaging_window(
            obj_alts, obj_az, sun_alts, self.observer,
            self.item_data.get("horizon_points", []))
        imaging_hrs  = float(np.sum(imaging_mask)) * (24.0 / len(times))

        # Moon interference: moon above horizon during imaging window
        moon_up_during_imaging = (imaging_mask & (moon_alts > 0))
        moon_interference_hrs  = float(np.sum(moon_up_during_imaging)) * (24.0 / len(times))

        rts_lines = [
            self.tr("Object:  {0}").format(name),
            self.tr("Date:    {0}").format(date_str),
            f"",
            self.tr("Rise:          {0}").format(obj_rise),
            self.tr("Transit:       {0}  (peak alt {1:.1f}°)").format(obj_transit, peak_alt),
            self.tr("Set:           {0}").format(obj_set),
            f"",
            self.tr("Imaging window (above {0}, astro night):  {1:.1f} h").format(floor_txt, imaging_hrs),
            self.tr("Moon above horizon during window:    {0:.1f} h").format(moon_interference_hrs),
            f"",
        ]

        # Twilight start/end
        astro_night = np.where(sun_alts < -18)[0]
        if len(astro_night):
            rts_lines.append(
                self.tr("Astronomical night: {0} → {1}").format(
                _to_local(times[astro_night[0]]),
                _to_local(times[astro_night[-1]])))
        nautical = np.where(sun_alts < -12)[0]
        if len(nautical):
            rts_lines.append(
                self.tr("Nautical twilight:  {0} → {1}").format(
                _to_local(times[nautical[0]]),
                _to_local(times[nautical[-1]])))

        self.rts_text.setPlainText("\n".join(rts_lines))

        # ── Summary label under plot ──────────────────────────────────────
        self.summary_lbl.setText(self.tr(
            "Rise {0}  •  Transit {1} ({2:.0f}°)  •  "
            "Set {3}  •  Imaging window: {4:.1f} h  •  "
            "Moon interference: {5:.1f} h"
        ).format(obj_rise, obj_transit, peak_alt, obj_set, imaging_hrs, moon_interference_hrs))

        # ── Planet separations ────────────────────────────────────────────
        self._compute_planet_separations(loc, times, ra, dec)

    def _compute_planet_separations(self, loc, times, ra_deg, dec_deg):
        planets = ["mars", "jupiter", "saturn", "venus", "mercury", "uranus", "neptune"]
        obj_coord = SkyCoord(ra=ra_deg * u.deg, dec=dec_deg * u.deg)
        t_mid = times[len(times) // 2]
        lines = [self.tr("Separations at midnight ({0}):\n").format(t_mid.iso[:10])]
        for planet in planets:
            try:
                pb = get_body(planet, t_mid, loc)
                sep = float(obj_coord.separation(
                    SkyCoord(ra=pb.ra.deg * u.deg, dec=pb.dec.deg * u.deg)).deg)
                warn = self.tr("  ⚠ close!") if sep < 5 else ""
                lines.append(f"  {planet.capitalize():10s}  {sep:6.2f}°{warn}")
            except Exception:
                pass
        self.planet_text.setPlainText("\n".join(lines))

    def _fetch_simbad(self):
        ra  = self.item_data["ra"]
        dec = self.item_data["dec"]
        name = self.item_data.get("name", "")
        self._detail_thread = ObjectDetailThread(name, ra, dec)
        self._detail_thread.result_ready.connect(self._on_simbad_ready)
        self._detail_thread.start()

    def _on_simbad_ready(self, info: dict):
        if info.get("error"):
            self.simbad_text.setPlainText(self.tr("SIMBAD error: {0}").format(info['error']))
            return
        s = info.get("simbad", {})
        tried = info.get("_debug_tried", [])
        clean = info.get("_debug_clean", "")
        if not s:
            orig = info.get('name', '')
            tried_str = "\n".join(f"  - '{v}'" for v in tried)
            self.simbad_text.setPlainText(self.tr(
                "No SIMBAD match found.\n\n"
                "Original name: '{0}'\n"
                "Cleaned name:  '{1}'\n"
                "Variants tried:\n{2}"
            ).format(orig, clean, tried_str))
            return

        # Build angular size string if available
        maj = s.get("maj_axis", "—")
        mn  = s.get("min_axis", "—")
        size_str = f"{maj}′ × {mn}′" if maj != "—" else "—"

        lines = [
            self.tr("Main ID:       {0}").format(s.get('main_id','—')),
            self.tr("Object type:   {0}").format(s.get('otype','—')),
            f"",
            self.tr("V magnitude:   {0}").format(s.get('vmag','—')),
            self.tr("B magnitude:   {0}").format(s.get('bmag','—')),
            self.tr("Spectral type: {0}").format(s.get('sp_type','—')),
            self.tr("Angular size:  {0}").format(size_str),
            f"",
            self.tr("Radial vel.:   {0}  km/s").format(s.get('rv','—')),
            self.tr("Redshift z:    {0}").format(s.get('redshift','—')),
            f"",
            f"RA:            {info.get('ra', 0):.5f}°",
            f"Dec:           {info.get('dec', 0):.5f}°",
        ]
        self.simbad_text.setPlainText("\n".join(lines))
        self.tabs.setTabText(2, f"SIMBAD — {s.get('main_id','')}")

    def _open_aladin(self):
        ra  = self.item_data["ra"]
        dec = self.item_data["dec"]
        webbrowser.open(
            f"https://aladin.cds.unistra.fr/AladinLite/"
            f"?target={ra:.5f}+{dec:+.5f}&fov=0.5&survey=P/DSS2/color")

    def _open_astrobin(self):
        name = self.item_data.get("name", "").replace(" ", "")
        webbrowser.open(f"https://www.astrobin.com/search/?q={name}")


# ---------------------------------------------------
#  Sortable tree item
# ---------------------------------------------------
class SortableTreeWidgetItem(QTreeWidgetItem):
    def __lt__(self, other):
        col = self.treeWidget().sortColumn()
        if col in [3, 4, 5, 7, 10, 12, 13]:   # ... Magnitude, Fill %, Score
            def _to_float(txt):
                try:
                    return (0, float(txt))
                except (ValueError, TypeError):
                    return (1, 0.0)

            a = _to_float(self.text(col))
            b = _to_float(other.text(col))
            return a < b

        if col == 11:   # Size column
            def _size_key(txt):
                import re
                txt = txt.strip()
                if not txt:
                    return (1, 0.0)
                # Abell clusters: "Num Galaxies: 51" → sort by galaxy count
                m = re.search(r'Num\s+Galaxies:\s*(\d+)', txt, re.IGNORECASE)
                if m:
                    return (0, float(m.group(1)))
                # Strip any trailing unit text (arc min, arcmin, arc sec, etc.)
                txt = re.sub(r'\s*(arc\s*min|arc\s*sec|arcmin|arcsec|"|\').*$',
                             '', txt, flags=re.IGNORECASE).strip()
                if not txt:
                    return (1, 0.0)
                # Match "N x M" or "NxM" with optional spaces and decimals
                m = re.match(r'([\d.]+)\s*x\s*([\d.]+)', txt, re.IGNORECASE)
                if m:
                    return (0, max(float(m.group(1)), float(m.group(2))))
                # Plain number
                try:
                    return (0, float(txt))
                except ValueError:
                    return (1, 0.0)
            return _size_key(self.text(col)) < _size_key(other.text(col))

        return self.text(col) < other.text(col)


# ---------------------------------------------------
#  Coordinate helpers
# ---------------------------------------------------
def _parse_deg_with_suffix(txt: str, kind: str) -> float:
    if txt is None:
        raise ValueError("empty")
    t = str(txt).strip().replace("°", "")
    if not t:
        raise ValueError("empty")
    suffix = ""
    if t[-1].upper() in ("N", "S", "E", "W"):
        suffix = t[-1].upper()
        t = t[:-1].strip()
    val = float(t)
    if suffix:
        if kind == "lat":
            val = abs(val) if suffix == "N" else -abs(val)
        elif kind == "lon":
            val = abs(val) if suffix == "E" else -abs(val)
    if kind == "lat" and not (-90 <= val <= 90):
        raise ValueError("Latitude must be in [-90, 90]")
    if kind == "lon" and not (-180 <= val <= 180):
        raise ValueError("Longitude must be in [-180, 180]")
    return val


def _format_with_suffix(val: float, kind: str) -> str:
    v = float(val)
    hemi = ("N" if v >= 0 else "S") if kind == "lat" else ("E" if v >= 0 else "W")
    return f"{abs(v):g}{hemi}"


def _tz_vs_longitude_hint(tz_name, date_str, time_str, lon_deg):
    try:
        local_tz = pytz.timezone(tz_name)
        naive    = datetime.strptime(f"{date_str} {time_str}", "%Y-%m-%d %H:%M")
        local_dt = local_tz.localize(naive)
        off_hours = (local_dt.utcoffset() or pd.Timedelta(0)).total_seconds() / 3600.0
    except Exception:
        return (False, "", "", 0.0)
    hours = int(off_hours)
    mins  = int(round(abs(off_hours - hours) * 60))
    sign  = "−" if off_hours < 0 else "+"
    utc_str = f"UTC{sign}{abs(hours)}:{mins:02d}" if mins else f"UTC{sign}{abs(hours)}"
    central = off_hours * 15.0
    sign_ok = (abs(off_hours) < 1e-9) or (lon_deg == 0) or ((lon_deg > 0) == (off_hours > 0))
    far     = abs(abs(lon_deg) - abs(central)) > 45.0
    if (not sign_ok) or far:
        msg = _tr("Timezone {0} ({1}) looks inconsistent with longitude "
                  "{2:g}{3} "
                  "(central meridian ≈ {4:.0f}°{5}).").format(
            tz_name, utc_str, abs(lon_deg), 'E' if lon_deg>0 else 'W',
            abs(central), 'E' if central>0 else 'W')
        return (True, msg, utc_str, central)
    return (False, "", utc_str, central)

def _horizon_min_alt(az_deg: float, horizon_points: list) -> float:
    """
    Linear interpolation of custom horizon altitude at a given azimuth.
    horizon_points: list of (az, alt) tuples, az in [0, 360].
    Returns 0.0 if no points defined.
    """
    if not horizon_points:
        return 0.0
    pts = sorted(horizon_points, key=lambda p: p[0])
    azs  = np.array([p[0] for p in pts], dtype=float)
    alts = np.array([p[1] for p in pts], dtype=float)

    # Ensure wrap-around coverage from 0 to 360
    if azs[0] > 0:
        azs  = np.r_[0.0, azs]
        alts = np.r_[alts[0], alts]
    if azs[-1] < 360:
        azs  = np.r_[azs,  360.0]
        alts = np.r_[alts, alts[0]]   # snap north=0 to north=360

    return float(np.clip(np.interp(az_deg % 360, azs, alts), 0.0, 90.0))


def _horizon_has_ceiling(horizon_points) -> bool:
    """True when the horizon carries an upper limit (a third value per point:
    the highest altitude visible there, e.g. under a balcony roof)."""
    return any(len(p) > 2 and p[2] is not None for p in (horizon_points or ()))


def _horizon_curve(az_deg, horizon_points: list, col: int, missing: float) -> np.ndarray:
    """Column `col` of the horizon points (1 = lower limit, 2 = ceiling)
    interpolated at the azimuths; `missing` where a point lacks it."""
    az = np.asarray(az_deg, dtype=float)
    pts = sorted(horizon_points, key=lambda p: p[0])
    azs  = np.array([p[0] for p in pts], dtype=float)
    alts = np.array([p[col] if len(p) > col and p[col] is not None else missing
                     for p in pts], dtype=float)
    if azs[0] > 0:
        azs  = np.r_[0.0, azs]
        alts = np.r_[alts[0], alts]
    if azs[-1] < 360:
        azs  = np.r_[azs,  360.0]
        alts = np.r_[alts, alts[0]]
    return np.clip(np.interp(az % 360, azs, alts), 0.0, 90.0)


def _horizon_limits(az_deg, horizon_points: list) -> np.ndarray:
    """_horizon_min_alt for an array of azimuths of any shape, in one np.interp."""
    az = np.asarray(az_deg, dtype=float)
    if not horizon_points:
        return np.zeros(az.shape, dtype=float)
    return _horizon_curve(az, horizon_points, 1, 0.0)


def _horizon_ceiling(az_deg, horizon_points: list):
    """Highest visible altitude at each azimuth, or None without a ceiling.
    A point without the third value is open to the zenith (90)."""
    if not _horizon_has_ceiling(horizon_points):
        return None
    return _horizon_curve(az_deg, horizon_points, 2, 90.0)


def _plot_horizon_ceiling(pw, hrs, obj_az, horizon_points, label):
    """Shade what the horizon's ceiling hides (from it up to 90 deg) along
    an object's track, with its line; nothing without a ceiling."""
    ceiling = _horizon_ceiling(obj_az, horizon_points) if horizon_points else None
    if ceiling is None or not _HAS_PG:
        return
    top = pg.PlotDataItem(hrs, np.full_like(ceiling, 90.0))
    bot = pg.PlotDataItem(hrs, ceiling)
    pw.addItem(pg.FillBetweenItem(bot, top, brush=pg.mkBrush(120, 120, 140, 90)))
    pw.plot(hrs, ceiling, pen=pg.mkPen((170, 170, 200), width=1.5, style=Qt.PenStyle.DashLine),
            name=label)


def _horizon_min_alts_vectorized(az_array: np.ndarray, horizon_points: list) -> np.ndarray:
    """Vectorized version for filtering a whole DataFrame column."""
    return _horizon_limits(np.ravel(np.asarray(az_array, dtype=float)), horizon_points)

class HorizonEditorDialog(QDialog):
    """
    Interactive custom horizon editor.
    - Click on empty space to add a point
    - Drag existing points to move them
    - Right-click a point to delete it
    - The 0° and 360° (north) endpoints are always kept in sync
    - Horizon / Ceiling: which line the mouse edits. The ceiling is the
      highest altitude visible (a balcony roof, an overhang); a horizon
      with one has a third value per point, as in a 3-column file.
    """
    horizon_changed = pyqtSignal(list)   # sorted [(az, alt)] or [(az, alt, ceiling)]

    _POINT_RADIUS = 8      # px, hit-test radius
    _SNAP_AZ_TOL  = 5.0    # degrees: snap to north if within this

    def __init__(self, horizon_points: list, parent=None):
        super().__init__(parent)
        self.setWindowTitle(self.tr("Custom Horizon Editor"))
        self.resize(900, 500)

        # Work on copies; each point is [az, alt] (mutable). The ceiling line
        # is a second list; _pts is whichever one the mouse edits.
        pts = [tuple(p) for p in (horizon_points or [])]
        self._mode  = "horizon"
        self._lower = [[float(p[0]), float(p[1])] for p in pts]
        self._ceil  = ([[float(p[0]), float(p[2]) if len(p) > 2 and p[2] is not None else 90.0]
                        for p in pts] if _horizon_has_ceiling(pts) else [])
        self._drag_idx   = None   # index of point being dragged
        self._hover_idx  = None

        self._build_ui()
        self._refresh()

    # ── UI ────────────────────────────────────────────────────────────────
    def _build_ui(self):
        outer = QVBoxLayout(self)
        outer.setContentsMargins(8, 8, 8, 8)
        outer.setSpacing(6)

        info = QLabel(self.tr(
            "Click an empty spot on the plot to add a point to the line chosen under Edit  •  "
            "Drag a point to move it  •  "
            "Right-click a point to delete it  •  "
            "A point within 5° of north snaps to 0°, and the 0° and 360° ends always match"
        ))
        info.setStyleSheet("font-size: 10px; color: palette(window-text);")
        info.setWordWrap(True)
        outer.addWidget(info)
        # what Load from File did goes here, so the instructions above stay
        self._status_hint = QLabel("")
        self._status_hint.setStyleSheet("font-size: 10px; color: palette(window-text);")
        self._status_hint.setWordWrap(True)
        self._status_hint.setVisible(False)
        outer.addWidget(self._status_hint)

        mode_row = QHBoxLayout()
        mode_row.addWidget(QLabel(self.tr("Edit:")))
        self._rb_horizon = QRadioButton(self.tr("Horizon (lowest visible altitude)"))
        self._rb_horizon.setToolTip(self.tr(
            "Trees, roofs and hills: the lowest altitude you can see at each azimuth. Calculate "
            "leaves out objects below it, and scores and plots count only the time above it."))
        self._rb_ceiling = QRadioButton(self.tr("Ceiling (highest visible altitude)"))
        self._rb_ceiling.setToolTip(self.tr(
            "For a balcony or an overhang: the highest altitude you can see at each "
            "azimuth. The line runs between its points all the way round, so add 90° "
            "points where the sky is open. Saved as a third column in horizon files."))
        self._rb_horizon.setChecked(True)
        mode_grp = QButtonGroup(self)
        mode_grp.addButton(self._rb_horizon)
        mode_grp.addButton(self._rb_ceiling)
        self._rb_ceiling.toggled.connect(self._on_mode_changed)
        mode_row.addWidget(self._rb_horizon)
        mode_row.addWidget(self._rb_ceiling)
        mode_row.addStretch(1)
        outer.addLayout(mode_row)

        if not _HAS_PG:
            outer.addWidget(QLabel(self.tr("pyqtgraph not installed — horizon editor unavailable.")))
            self._plot = None
        else:
            self._plot = pg.PlotWidget()
            self._plot.setLabel("bottom", self.tr("Azimuth (°)  [0=N  90=E  180=S  270=W]"))
            self._plot.setLabel("left",   self.tr("Altitude (°)"))
            self._plot.setXRange(0, 360, padding=0.01)
            self._plot.setYRange(0, 90,  padding=0.02)
            self._plot.showGrid(x=True, y=True, alpha=0.3)

            # Disable default mouse drag (panning) on the ViewBox —
            # we handle all mouse interaction ourselves
            self._plot.getViewBox().setMouseEnabled(x=False, y=False)
            self._plot.getViewBox().setMouseMode(pg.ViewBox.RectMode)

            # Compass tick labels
            az_ticks = [(0,"N"),(45,"NE"),(90,"E"),(135,"SE"),
                        (180,"S"),(225,"SW"),(270,"W"),(315,"NW"),(360,"N")]
            self._plot.getAxis("bottom").setTicks([az_ticks])

            # Horizon fill
            self._fill_curve_top = pg.PlotDataItem([0, 360], [0, 0])
            self._fill_curve_bot = pg.PlotDataItem([0, 360], [0, 0])
            self._fill_item = pg.FillBetweenItem(
                self._fill_curve_bot,
                self._fill_curve_top,
                brush=pg.mkBrush(255, 80, 80, 60),
            )
            self._plot.addItem(self._fill_item)

            # Polyline
            self._line_item = self._plot.plot([], [], pen=pg.mkPen("r", width=2))

            # Ceiling: shaded from the line up to the zenith
            self._ceil_top = pg.PlotDataItem([0, 360], [90, 90])
            self._ceil_bot = pg.PlotDataItem([0, 360], [90, 90])
            self._ceil_fill = pg.FillBetweenItem(
                self._ceil_bot, self._ceil_top, brush=pg.mkBrush(120, 160, 255, 50))
            self._plot.addItem(self._ceil_fill)
            self._ceil_line = self._plot.plot([], [], pen=pg.mkPen((120, 170, 255), width=2))

            # Scatter for control points
            self._scatter = pg.ScatterPlotItem(
                size=14, pen=pg.mkPen("w", width=1.5),
                brush=pg.mkBrush(255, 100, 100, 220),
            )
            self._plot.addItem(self._scatter)
            self._ceil_scatter = pg.ScatterPlotItem(
                size=14, pen=pg.mkPen("w", width=1.5),
                brush=pg.mkBrush(120, 170, 255, 220),
            )
            self._plot.addItem(self._ceil_scatter)

            # Install event filter on the viewport for raw mouse events
            self._plot.viewport().installEventFilter(self)

            outer.addWidget(self._plot, 1)

        # Buttons row
        btn_row = QHBoxLayout()

        flat_btn = QPushButton(self.tr("Reset to Flat"))
        flat_btn.setToolTip(self.tr("Remove every point of both lines: a flat horizon at 0° and "
                                    "open sky up to the zenith."))
        flat_btn.clicked.connect(self._reset_flat)
        btn_row.addWidget(flat_btn)

        load_btn = QPushButton(self.tr("Load from File…"))
        load_btn.setToolTip(self.tr(
            "Load a horizon file: Stellarium .txt/.hrz (azimuth altitude per line) or CSV "
            "(azimuth,altitude), in degrees. A third column, if present, is the ceiling."))
        load_btn.clicked.connect(self._load_file)
        btn_row.addWidget(load_btn)

        save_btn = QPushButton(self.tr("Save to File…"))
        save_btn.setToolTip(self.tr("Save both lines as CSV, or as a Stellarium-style list when "
                                    "the file name ends in .txt."))
        save_btn.clicked.connect(self._save_file)
        btn_row.addWidget(save_btn)

        btn_row.addStretch()

        clear_btn = QPushButton(self.tr("Clear All"))
        clear_btn.setToolTip(self.tr("Remove every point of the line being edited"))
        clear_btn.clicked.connect(self._clear_all)
        btn_row.addWidget(clear_btn)

        ok_btn = QPushButton(self.tr("Apply && Close"))
        ok_btn.setDefault(True)
        ok_btn.clicked.connect(self._apply)
        btn_row.addWidget(ok_btn)

        cancel_btn = QPushButton(self.tr("Cancel"))
        cancel_btn.clicked.connect(self.reject)
        btn_row.addWidget(cancel_btn)

        outer.addLayout(btn_row)

    # ── Internal helpers ──────────────────────────────────────────────────
    @property
    def _pts(self):
        """The line the mouse edits: the horizon or the ceiling."""
        return self._ceil if self._mode == "ceiling" else self._lower

    @_pts.setter
    def _pts(self, value):
        if self._mode == "ceiling":
            self._ceil = value
        else:
            self._lower = value

    def _on_mode_changed(self, *_):
        self._mode = "ceiling" if self._rb_ceiling.isChecked() else "horizon"
        self._drag_idx = None
        self._refresh()

    def _sorted_pts(self, pts=None):
        return sorted(self._pts if pts is None else pts, key=lambda p: p[0])

    def _plot_xy(self, pts=None, empty=0.0):
        """Build the closed polyline for display (wraps N→N)."""
        pts = self._sorted_pts(pts)
        if not pts:
            return np.array([0, 360], float), np.array([empty, empty], float)

        azs  = np.array([p[0] for p in pts], dtype=float)
        alts = np.array([p[1] for p in pts], dtype=float)

        # Prepend az=0 and append az=360, synced to north altitude
        north_alt = alts[0] if azs[0] <= 1e-3 else float(np.interp(0, azs, alts))
        if azs[0] > 1e-3:
            azs  = np.r_[0.0, azs]
            alts = np.r_[north_alt, alts]
        if azs[-1] < 359.999:
            azs  = np.r_[azs,  360.0]
            alts = np.r_[alts, north_alt]

        return azs, alts

    def _refresh(self):
        if self._plot is None:
            return

        xs, ys = self._plot_xy(self._lower)
        self._line_item.setData(xs, ys)

        # Rebuild fill curves in place
        self._fill_curve_top.setData(xs, ys)
        self._fill_curve_bot.setData(xs, np.zeros_like(ys))

        # Ceiling line and its shading (hidden without one)
        has_ceil = bool(self._ceil)
        cx, cy = self._plot_xy(self._ceil, empty=90.0)
        if has_ceil:
            self._ceil_line.setData(cx, cy)
        else:
            self._ceil_line.setData([], [])
        self._ceil_bot.setData(cx, cy)
        self._ceil_top.setData(cx, np.full_like(cy, 90.0))
        self._ceil_fill.setVisible(has_ceil)

        # Scatter control points; the line not being edited is dimmed
        for sc, pts, active in ((self._scatter, self._sorted_pts(self._lower), self._mode == "horizon"),
                                (self._ceil_scatter, self._sorted_pts(self._ceil), self._mode == "ceiling")):
            sc.setData(x=[p[0] for p in pts], y=[p[1] for p in pts])
            sc.setOpacity(1.0 if active else 0.35)

    def _view_to_data(self, scene_pos):
        """Convert a scene QPointF to (az, alt) data coordinates."""
        vb = self._plot.getViewBox()
        dp = vb.mapSceneToView(scene_pos)
        return float(dp.x()), float(dp.y())

    def _nearest_point_idx(self, az, alt):
        """
        Return index of the nearest control point in screen-space,
        or None if none is within _POINT_RADIUS pixels.
        """
        if not self._pts:
            return None
        vb   = self._plot.getViewBox()
        rect = vb.viewRect()
        w    = self._plot.width()
        h    = self._plot.height()
        if rect.width() == 0 or rect.height() == 0:
            return None

        px_per_az  = w / rect.width()
        px_per_alt = h / rect.height()
        daz  = (az  - rect.x()) * px_per_az
        dalt = (alt - rect.y()) * px_per_alt

        best_d, best_i = self._POINT_RADIUS + 1, None
        for i, (paz, palt) in enumerate(self._pts):
            dx = (paz  - rect.x()) * px_per_az  - daz
            dy = (palt - rect.y()) * px_per_alt - dalt
            d  = (dx*dx + dy*dy) ** 0.5
            if d < best_d:
                best_d, best_i = d, i
        return best_i if best_d <= self._POINT_RADIUS else None

    def _snap_north(self, az):
        """If az is within tolerance of 0 or 360, snap to 0."""
        if az < self._SNAP_AZ_TOL or az > 360 - self._SNAP_AZ_TOL:
            return 0.0
        return az

    def _sync_north(self):
        """
        Ensure the 0° and 360° points have the same altitude.
        We keep only the az=0 point internally; az=360 is added
        dynamically in _plot_xy for display only.
        """
        # Remove any stray az=360 entries (we add them in _plot_xy only)
        self._pts = [p for p in self._pts if p[0] < 359.999]

    # ── Mouse events ──────────────────────────────────────────────────────
    def eventFilter(self, source, event):
        """
        Intercept raw mouse events on the plot viewport so we get
        accurate positions without pyqtgraph's pan/zoom consuming them.
        """
        if self._plot is None:
            return super().eventFilter(source, event)

        if source is not self._plot.viewport():
            return super().eventFilter(source, event)

        from PyQt6.QtCore import QEvent
        from PyQt6.QtGui import QMouseEvent

        if event.type() == QEvent.Type.MouseButtonPress:
            az, alt = self._viewport_to_data(event.pos())
            if az is None:
                return False

            az  = float(np.clip(az,  0, 360))
            alt = float(np.clip(alt, 0, 90))
            az  = self._snap_north(az)

            idx = self._nearest_point_idx(az, alt)

            if event.button() == Qt.MouseButton.RightButton:
                if idx is not None:
                    del self._pts[idx]
                    self._sync_north()
                    self._refresh()
                    self.horizon_changed.emit(self.get_points())
                return True  # consume event

            if event.button() == Qt.MouseButton.LeftButton:
                if idx is not None:
                    self._drag_idx = idx   # start drag
                else:
                    self._pts.append([az, alt])
                    self._sync_north()
                    self._refresh()
                    self.horizon_changed.emit(self.get_points())
                return True  # consume event

        elif event.type() == QEvent.Type.MouseMove:
            if self._drag_idx is not None:
                az, alt = self._viewport_to_data(event.pos())
                if az is not None:
                    az  = float(np.clip(az,  0, 360))
                    alt = float(np.clip(alt, 0, 90))
                    az  = self._snap_north(az)
                    self._pts[self._drag_idx][0] = az
                    self._pts[self._drag_idx][1] = alt
                    self._sync_north()
                    self._refresh()
                return True  # consume event so plot doesn't pan

        elif event.type() == QEvent.Type.MouseButtonRelease:
            if self._drag_idx is not None:
                self._drag_idx = None
                self.horizon_changed.emit(self.get_points())
                return True

        return super().eventFilter(source, event)

    def _viewport_to_data(self, viewport_pos):
        """
        Convert a QPoint in viewport coordinates to (az, alt) data coordinates.
        Returns (None, None) if the position is outside the ViewBox.
        """
        vb = self._plot.getViewBox()

        # Map viewport pos → scene pos → view (data) pos
        scene_pos = self._plot.viewport().mapToGlobal(viewport_pos)
        scene_pos = self._plot.mapFromGlobal(scene_pos)
        scene_pos_f = self._plot.mapToScene(
            int(viewport_pos.x()), int(viewport_pos.y())
        )

        if not vb.sceneBoundingRect().contains(scene_pos_f):
            return None, None

        data_pt = vb.mapSceneToView(scene_pos_f)
        return float(data_pt.x()), float(data_pt.y())

    # ── Button handlers ───────────────────────────────────────────────────
    def _reset_flat(self):
        self._lower = []
        self._ceil = []
        self._refresh()
        self.horizon_changed.emit(self.get_points())

    def _clear_all(self):
        self._pts = []
        self._refresh()
        self.horizon_changed.emit(self.get_points())

    def _load_file(self):
        path, _ = QFileDialog.getOpenFileName(
            self, self.tr("Load Horizon File"), "",
            "CSV files (*.csv);;Text/Horizon files (*.txt *.hrz);;All Files (*)")
        if not path:
            return
        try:
            pts = self._parse_horizon_file(path)
            if not pts:
                QMessageBox.warning(self, self.tr("Load Horizon"),
                                    self.tr("No valid horizon points found in this file. Each "
                                            "line needs an azimuth and an altitude in degrees, "
                                            "separated by a comma or spaces, such as: 90, 15"))
                return
            self._lower = [[p[0], p[1]] for p in pts if p[0] < 359.999]
            self._ceil = ([[p[0], p[2]] for p in pts if p[0] < 359.999]
                          if _horizon_has_ceiling(pts) else [])
            self._refresh()
            self.horizon_changed.emit(self.get_points())
            msg = (self.tr("Loaded {0} points with a ceiling from {1}") if self._ceil
                   else self.tr("Loaded {0} points from {1}"))
            self.update_status_hint(msg.format(len(self._lower), os.path.basename(path)))
        except Exception as e:
            QMessageBox.warning(self, self.tr("Load Horizon"), self.tr("Could not load file:\n{0}").format(e))

    @staticmethod
    def _parse_horizon_file(path: str) -> list:
        """
        Parse horizon points from either:
          1) Stellarium format:  azimuth altitude  (space-separated, # comments)
          2) WIMS CSV format:    azimuth_deg, altitude_deg  (comma-separated)
        An optional third column is a ceiling: the highest altitude visible at
        that azimuth (a balcony roof). Lines without it are open to 90°.

        Handles duplicate azimuths (vertical chimney/wall edges) by keeping
        the maximum altitude at any given azimuth — we want the blocking height
        (and the lowest ceiling).

        Returns sorted list of (az, alt) tuples, or (az, alt, ceiling) when
        any line has a third column.
        """
        raw_pts = []
        is_csv  = path.lower().endswith(".csv")

        with open(path, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                # Strip inline comments (Stellarium uses # for both full-line
                # and annotation comments like "#roof peak")
                stripped = line.split("#")[0].strip()
                if not stripped:
                    continue

                # Try comma-separated (WIMS CSV) first
                # comma-separated (WIMS CSV) or space/tab-separated (Stellarium)
                parts = stripped.split(",") if "," in stripped else stripped.split()
                if len(parts) < 2:
                    continue
                try:
                    az  = float(parts[0].strip())
                    alt = float(parts[1].strip())
                except ValueError:
                    continue
                up = None
                if len(parts) >= 3:
                    try:
                        up = float(parts[2].strip())
                    except ValueError:
                        up = None
                raw_pts.append((az, alt, up))

        if not raw_pts:
            return []

        # Resolve duplicate azimuths — keep the maximum altitude
        # (a chimney edge at az=30 with alt=30 and alt=33 → keep 33,
        #  because that's the blocking height the observer must clear)
        az_to_alt: dict[float, float] = {}
        az_to_up: dict[float, float] = {}
        for az, alt, up in raw_pts:
            az = float(az) % 360.0   # normalise any 360→0 wrap
            az_to_alt[az] = max(az_to_alt.get(az, -999.0), float(alt))
            az_to_up[az] = min(az_to_up.get(az, 90.0), 90.0 if up is None else float(up))

        # Sort by azimuth
        if not any(r[2] is not None for r in raw_pts):
            return sorted(az_to_alt.items(), key=lambda p: p[0])
        return sorted(((az, alt, az_to_up[az]) for az, alt in az_to_alt.items()),
                      key=lambda p: p[0])

    def update_status_hint(self, msg: str):
        """Show a message under the instructions (which stay as they are)."""
        lbl = getattr(self, "_status_hint", None)
        if lbl is not None:
            lbl.setText(msg)
            lbl.setVisible(bool(msg))

    def _save_file(self):
        path, _ = QFileDialog.getSaveFileName(
            self, self.tr("Save Horizon File"), "",
            "CSV files (*.csv);;Stellarium horizon (*.txt);;All Files (*)")
        if not path:
            return
        try:
            pts = self.get_points()          # (az, alt) or (az, alt, ceiling)
            ceil = _horizon_has_ceiling(pts)
            ext = os.path.splitext(path)[1].lower()

            with open(path, "w", encoding="utf-8") as f:
                if ext in (".txt", ".hrz"):
                    # Write Stellarium-compatible format (+ ceiling column)
                    f.write("# Horizon description file\n")
                    f.write("# Exported by SASpro What's In My Sky\n")
                    f.write("# Azimuth(degrees) Altitude(degrees)"
                            + (" Ceiling(degrees)\n" if ceil else "\n"))
                    f.write("#\n")
                    for p in pts:
                        f.write(f"{p[0]:.1f} {p[1]:.1f}" + (f" {p[2]:.1f}\n" if ceil else "\n"))
                else:
                    # Default: WIMS CSV format
                    f.write("# azimuth_deg, altitude_deg" + (", ceiling_deg\n" if ceil else "\n"))
                    for p in pts:
                        f.write(f"{p[0]:.2f},{p[1]:.2f}" + (f",{p[2]:.2f}\n" if ceil else "\n"))
        except Exception as e:
            QMessageBox.warning(self, self.tr("Save Horizon"), self.tr("Could not save file:\n{0}").format(e))

    def _apply(self):
        self.horizon_changed.emit(self.get_points())
        self.accept()

    # ── Public API ────────────────────────────────────────────────────────
    def get_points(self) -> list:
        """Sorted (az, alt) tuples, or (az, alt, ceiling) when there is a
        ceiling: both lines then share every azimuth either one has a point
        at, each value read off its own line, so neither line changes."""
        lower = self._sorted_pts(self._lower)
        if not self._ceil:
            return [(p[0], p[1]) for p in lower]
        ceil = self._sorted_pts(self._ceil)
        azs = sorted({round(p[0], 6) for p in lower} | {round(p[0], 6) for p in ceil})
        lo = (_horizon_curve(azs, [tuple(p) for p in lower], 1, 0.0) if lower
              else np.zeros(len(azs)))
        up = _horizon_curve(azs, [(p[0], 0.0, p[1]) for p in ceil], 2, 90.0)
        return [(float(a), float(b), float(c)) for a, b, c in zip(azs, lo, up)]

def _score_target_precomputed(ra_deg, dec_deg, sun_alts, times, loc,
                               moon_sep_deg, phase_pct, horizon_points=None):
    """
    Score a target using pre-computed sun_alts and times arrays.
    Caller computes sun_alts, times, loc once and reuses across all objects.
    """
    try:
        frame     = AltAz(obstime=times, location=loc)
        obj_coord = SkyCoord(ra=ra_deg * u.deg, dec=dec_deg * u.deg)
        altaz     = obj_coord.transform_to(frame)
        obj_alts  = altaz.alt.deg

        if horizon_points:
            obj_az = altaz.az.deg
            h_lim  = np.array([
                _horizon_min_alt(float(az), horizon_points)
                for az in obj_az
            ], dtype=float)
            above_quality = obj_alts >= np.maximum(h_lim, 30.0)
            above_window  = obj_alts >= np.maximum(h_lim, 20.0)
        else:
            above_quality = obj_alts >= 30.0
            above_window  = obj_alts >= 20.0

        astro_night  = sun_alts < -18
        total_astro  = float(np.sum(astro_night))
        if total_astro == 0:
            return 0.0

        alt_score    = float(np.sum(astro_night & above_quality)) / total_astro
        window_score = float(np.sum(astro_night & above_window))  / total_astro

        sep_norm   = min(1.0, moon_sep_deg / 90.0)
        phase_norm = 1.0 - (phase_pct / 100.0)
        moon_score = sep_norm * (0.5 + 0.5 * phase_norm)

        return round((alt_score * 0.40 + moon_score * 0.35 + window_score * 0.25) * 100, 1)
    except Exception:
        return 0.0

# ---------------------------------------------------
#  Main dialog
# ---------------------------------------------------
class WhatsInMySkyDialog(QDialog):
    def __init__(self, parent=None, wims_path=None, wrench_path=None):
        super().__init__(parent)
        self.setWindowTitle(self.tr("What's In My Sky"))
        if wims_path:
            self.setWindowIcon(QIcon(wims_path))

        # One-time migration of user objects from old home catalog copy
        _migrate_user_objects_from_home_catalog()

        self.settings     = QSettings()
        self.object_limit = int(self.settings.value("object_limit", 100, int))
        self._observer    = {}
        self._horizon_points: list = self._load_horizon_from_settings()
        self._atlas_entries: list = []
        self._atlas_thread: AtlasCatalogThread | None = None

        self._build_ui(wrench_path)
        # location, date and time are line edits (not captured); the time zone
        # and the equipment are the observer's own settings
        self._factory = snapshot_controls(self, exclude=(self.timezone_combo, self.equipment_picker),
                                          text_fields=(self.min_altitude_entry,))
        self._load_settings_into_ui()
        self._preload_type_filters()
        # Object sizes come from the sky chart catalogs (~1 s to load once):
        # start now so the first Calculate doesn't wait. No Qt in there.
        threading.Thread(target=_size_index, name="wims-sizes", daemon=True).start()

        self.calc_thread: Optional[CalculationThread] = None
        self.catalog_file: Optional[str] = None
        geom = self.settings.value("wims/geometry")
        if geom:
            self.restoreGeometry(geom)

    # ── UI ────────────────────────────────────────────────────────────────
    def _build_ui(self, wrench_path):
        root = QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # ── Left panel (unchanged) ────────────────────────────────────────
        left_outer = QFrame()
        left_outer.setFixedWidth(280)
        left_outer.setFrameShape(QFrame.Shape.NoFrame)
        left_vbox = QVBoxLayout(left_outer)
        left_vbox.setContentsMargins(0, 0, 0, 0)
        left_vbox.setSpacing(0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFrameShape(QFrame.Shape.NoFrame)

        form_widget = QWidget()
        form = QVBoxLayout(form_widget)
        form.setContentsMargins(12, 12, 12, 12)
        form.setSpacing(0)

        def _section(title):
            lbl = QLabel(title.upper())
            lbl.setStyleSheet(
                "font-size: 10px; font-weight: 500; color: palette(window-text);"
                "letter-spacing: 0.05em; margin-top: 10px; margin-bottom: 4px;")
            return lbl

        def _field(label_text, widget):
            col = QVBoxLayout()
            col.setSpacing(2)
            col.setContentsMargins(0, 0, 0, 6)
            lbl = QLabel(label_text)
            lbl.setStyleSheet("font-size: 11px; color: palette(window-text);")
            lbl.setToolTip(widget.toolTip())       # the label names the field: same tip
            col.addWidget(lbl)
            col.addWidget(widget)
            return col

        form.addWidget(_section(self.tr("Location & Time")))
        fixed_w = 240
        self.latitude_entry     = QLineEdit(); self.latitude_entry.setFixedWidth(fixed_w)
        self.longitude_entry    = QLineEdit(); self.longitude_entry.setFixedWidth(fixed_w)
        self.date_entry         = QLineEdit(); self.date_entry.setFixedWidth(fixed_w)
        self.time_entry         = QLineEdit(); self.time_entry.setFixedWidth(fixed_w)
        self.timezone_combo     = QComboBox(); self.timezone_combo.addItems(pytz.all_timezones)
        self.timezone_combo.setFixedWidth(fixed_w)
        self.min_altitude_entry = QLineEdit("0.0"); self.min_altitude_entry.setFixedWidth(fixed_w)
        self.latitude_entry.setToolTip(self.tr(
            "Your site's latitude in degrees: north positive, south negative (30.5 or 30.5N; "
            "-33.9 or 33.9S)."))
        self.longitude_entry.setToolTip(self.tr(
            "Your site's longitude in degrees: east positive, west negative (-90.1 or 90.1W). "
            "Calculate compares it with the time zone and flips the sign of a plain number "
            "that disagrees."))
        self.date_entry.setToolTip(self.tr(
            "Date of the moment to check, YYYY-MM-DD. The list is for this date and time; "
            "the Score and the right-click night views cover the night that holds it "
            "(before noon, the night that began the evening before)."))
        self.time_entry.setToolTip(self.tr(
            "Local time, 24-hour HH:MM (22:30). Altitude, Azimuth, transit and Moon distance "
            "in the list are for this moment."))
        self.timezone_combo.setToolTip(self.tr(
            "Your site's time zone (America/Chicago, Europe/Berlin...). Click the box and type "
            "the first letters to jump to it."))
        self.min_altitude_entry.setToolTip(self.tr(
            "Objects lower than this at the chosen time are left out. It is also the floor "
            "for imaging time in scores and plots (0 = 20°). Typical: 20-30°."))

        # Quick dates under Time: Now fills Date and Time; +7 / +30 days set
        # only the Date, counted from today at the site.
        date_quick = QWidget()
        date_quick.setFixedWidth(fixed_w)
        dq = QHBoxLayout(date_quick)
        dq.setContentsMargins(0, 0, 0, 6)
        dq.setSpacing(4)
        self.btn_date_now = QPushButton(self.tr("Now"))
        self.btn_date_now.setToolTip(self.tr(
            "Set Date and Time to the current moment at your site, in the selected Time Zone."))
        self.btn_date_now.clicked.connect(self._set_date_now)
        self.btn_date_week = QPushButton(self.tr("+7 days"))
        self.btn_date_week.setToolTip(self.tr(
            "Set Date to 7 days from today. Time stays as it is."))
        self.btn_date_week.clicked.connect(lambda: self._set_date_days_ahead(7))
        self.btn_date_month = QPushButton(self.tr("+30 days"))
        self.btn_date_month.setToolTip(self.tr(
            "Set Date to 30 days from today. Time stays as it is."))
        self.btn_date_month.clicked.connect(lambda: self._set_date_days_ahead(30))
        for b in (self.btn_date_now, self.btn_date_week, self.btn_date_month):
            dq.addWidget(b, 1)

        for lbl, w in [(self.tr("Latitude"), self.latitude_entry),
                        (self.tr("Longitude (E+, W−)"), self.longitude_entry),
                        (self.tr("Date (YYYY-MM-DD)"), self.date_entry),
                        (self.tr("Time (HH:MM)"), self.time_entry),
                        (self.tr("Time Zone"), self.timezone_combo),
                        (self.tr("Min Altitude (°)"), self.min_altitude_entry)]:
            form.addLayout(_field(lbl, w))
            if w is self.time_entry:
                form.addWidget(date_quick)

        form.addWidget(_section(self.tr("Catalogs")))
        cat_grid = QWidget()
        cat_lay  = QGridLayout(cat_grid)
        cat_lay.setContentsMargins(0, 0, 0, 0)
        cat_lay.setHorizontalSpacing(4)
        cat_lay.setVerticalSpacing(2)
        self.catalog_vars: dict[str, QCheckBox] = {}
        catalogs = [
            ("Messier",       "Messier"),
            ("NGC",           "NGC"),
            ("IC",            "IC"),
            ("Caldwell",      "Caldwell"),
            ("Abell",         "Abell"),
            ("Sharpless",     "Sharpless"),
            ("LBN",           "LBN"),
            ("LDN",           "LDN"),
            (self.tr("PNG (inc. PK)"), "PNG"),
            ("Arp",           "Arp"),
            ("vdB",           "vdB"),
            ("Cederblad",     "Cederblad"),
            ("RCW",           "RCW"),
            ("Barnard",       "Barnard"),
            ("Abell PN",      "Abell PN"),
            ("Hickson",       "HCG"),
            ("MBM",           "MBM"),
            (QCoreApplication.translate("WimiSources", "Named clusters"), _CLUSTERS_KEY),
            (self.tr("User"),          "User"),
        ]
        for i, (label, key) in enumerate(catalogs):
            cb = QCheckBox(label)
            cat_lay.addWidget(cb, i // 2, i % 2)
            self.catalog_vars[key] = cb
        # the sky chart's / WIMI's own catalog descriptions, translated there
        for key, ctx, text in (
                ("vdB", "SkychartEngine", "Van den Bergh reflection nebulae (1966)"),
                ("Cederblad", "SkychartEngine", "Cederblad bright diffuse nebulae (1946)"),
                ("RCW", "WimiSources", "RCW southern H-alpha emission regions (1960), with Gum numbers"),
                ("Barnard", "WimiSources", "Barnard's dark nebulae (from the merged dark nebula "
                                           "catalog of Dutra & Bica 2002)"),
                ("Abell PN", "WimiSources",
                 "Abell's 86 old planetary nebulae (1966): Abell 39, the Medusa (Abell 21)..."),
                ("HCG", "WimiSources",
                 "Hickson's 100 compact groups of galaxies: Stephan's Quintet is HCG 92"),
                ("MBM", "WimiSources",
                 "Magnani, Blitz & Mundy high-latitude molecular clouds: the integrated flux nebula"),
                (_CLUSTERS_KEY, "WimiSources",
                 "Star clusters known by their discoverers' names: Collinder, Melotte, Trumpler, Stock, "
                 "Berkeley, King, Ruprecht, Teutsch... (from SIMBAD; those with a Messier, NGC or IC "
                 "number come from OpenNGC)")):
            self.catalog_vars[key].setToolTip(QCoreApplication.translate(ctx, text))
        for key, ctx, text in (
                ("Messier", "SkychartEngine", "Messier catalog (110 objects)"),
                ("Abell", "WimiSources", "Abell galaxy clusters (SASpro catalog)"),
                ("Sharpless", "WimiSources", "Sharpless HII regions (SASpro catalog)"),
                ("LBN", "WimiSources", "Lynds bright nebulae (SASpro catalog)"),
                ("LDN", "WimiSources", "Lynds dark nebulae (SASpro catalog)"),
                ("PNG", "WimiSources", "Galactic planetary nebulae (SASpro catalog)"),
                ("Arp", "WimiSources", "Arp's Atlas of Peculiar Galaxies (SASpro catalog)")):
            self.catalog_vars[key].setToolTip(QCoreApplication.translate(ctx, text))
        self.catalog_vars["NGC"].setToolTip(self.tr(
            "New General Catalogue (1888): galaxies, star clusters and nebulae"))
        self.catalog_vars["IC"].setToolTip(self.tr(
            "Index Catalogue, the NGC's supplement (1895, 1908): galaxies, star clusters and nebulae"))
        self.catalog_vars["Caldwell"].setToolTip(self.tr(
            "Caldwell catalog: 109 bright objects the Messier list leaves out"))
        self.catalog_vars["User"].setToolTip(self.tr(
            "Objects you added with Add Object…, kept in saspro_user_objects.csv in your home folder"))
        form.addWidget(cat_grid)

        # Framing: the equipment's field of view and a gate on frame fill
        form.addWidget(_section(self.tr("Framing")))
        self.equipment_picker = EquipmentPicker(self, settings=self.settings)
        self.equipment_picker.setFixedWidth(fixed_w)
        form.addWidget(self.equipment_picker)
        fill_tip = self.tr(
            "Fill % = how much of the frame a target spans with the camera turned to suit: "
            "the larger of its major axis over the frame's long side and its minor axis "
            "over the short side. Over 100% needs a mosaic. Sizes come from the sky chart "
            "catalogs (OpenNGC, Sharpless, LBN, LDN and others).")
        self.fill_gate_chk = QCheckBox(self.tr("Filter by frame fill"))
        self.fill_gate_chk.setToolTip(
            self.tr("Needs an equipment profile (above) for the frame size; grayed out without one.")
            + "\n\n" + fill_tip)
        form.addWidget(self.fill_gate_chk)
        fill_row = QHBoxLayout()
        fill_row.setContentsMargins(18, 0, 0, 2)
        fill_row.setSpacing(4)
        self.fill_min_spin = QDoubleSpinBox()
        self.fill_max_spin = QDoubleSpinBox()
        for sp, v in ((self.fill_min_spin, 20.0), (self.fill_max_spin, 100.0)):
            sp.setRange(0.0, 1000.0)
            sp.setDecimals(0)
            sp.setSingleStep(5.0)
            sp.setSuffix(" %")
            sp.setValue(v)
            sp.setToolTip(fill_tip)
        fill_row.addWidget(self.fill_min_spin)
        fill_row.addWidget(QLabel("–"))
        fill_row.addWidget(self.fill_max_spin)
        fill_row.addStretch(1)
        form.addLayout(fill_row)
        self.fill_keep_unknown_chk = QCheckBox(self.tr("Keep targets without a known size"))
        self.fill_keep_unknown_chk.setChecked(True)
        self.fill_keep_unknown_chk.setToolTip(self.tr(
            "Abell clusters, many planetary nebulae and some galaxies have no size in "
            "the catalogs. Untick to leave them out while filtering by fill."))
        self.fill_keep_unknown_chk.setStyleSheet("margin-left: 18px;")
        form.addWidget(self.fill_keep_unknown_chk)
        self.fill_gate_chk.toggled.connect(self._on_fill_controls_changed)
        self.fill_min_spin.valueChanged.connect(self._on_fill_controls_changed)
        self.fill_max_spin.valueChanged.connect(self._on_fill_controls_changed)
        self.fill_keep_unknown_chk.toggled.connect(self._on_fill_controls_changed)
        self.equipment_picker.profileChanged.connect(lambda _p: self._sync_fill_controls())

        form.addWidget(_section(self.tr("RA/Dec Format")))
        self.ra_dec_degrees = QRadioButton(self.tr("Degrees"))
        self.ra_dec_hms     = QRadioButton("H:M:S / D:M:S")
        self.ra_dec_degrees.setToolTip(self.tr(
            "Show RA and Dec in the list as decimal degrees. Save CSV writes what the list shows."))
        self.ra_dec_hms.setToolTip(self.tr(
            "Show RA as hours:minutes:seconds and Dec as degrees:arcminutes:arcseconds. "
            "Save CSV writes what the list shows."))
        self.ra_dec_degrees.setChecked(True)
        g = QButtonGroup(self)
        g.addButton(self.ra_dec_degrees); g.addButton(self.ra_dec_hms)
        ra_row = QHBoxLayout()
        ra_row.setContentsMargins(0, 2, 0, 6)
        ra_row.addWidget(self.ra_dec_degrees)
        ra_row.addWidget(self.ra_dec_hms)
        ra_row.addStretch()
        form.addLayout(ra_row)
        self.ra_dec_degrees.toggled.connect(self.update_ra_dec_format)
        self.ra_dec_hms.toggled.connect(self.update_ra_dec_format)

        form.addWidget(_section(self.tr("Sidereal Time")))
        self.lst_label = QLabel(self.tr("Local Sidereal Time: —"))
        self.lst_label.setStyleSheet(
            "font-size: 12px; color: palette(window-text); margin-bottom: 6px;")
        self.lst_label.setWordWrap(True)
        form.addWidget(self.lst_label)
        form.addStretch(1)

        scroll.setWidget(form_widget)
        left_vbox.addWidget(scroll, 1)

        calc_btn = QPushButton(self.tr("Calculate"))
        calc_btn.setToolTip(self.tr(
            "List the objects of the ticked catalogs and object types that are above Min Altitude "
            "at this date and time. With no catalog ticked, every catalog is searched."))
        calc_btn.setFixedHeight(36)
        calc_btn.clicked.connect(self.start_calculation)
        calc_btn.setStyleSheet("margin: 6px 12px;")
        left_vbox.addWidget(calc_btn)

        moon_frame = QFrame()
        moon_frame.setFrameShape(QFrame.Shape.NoFrame)
        moon_frame.setStyleSheet("border-top: 1px solid palette(shadow);")
        moon_hbox = QHBoxLayout(moon_frame)
        moon_hbox.setContentsMargins(12, 8, 12, 10)
        moon_hbox.setSpacing(10)
        self.lunar_phase_image_label = QLabel()
        self.lunar_phase_image_label.setFixedSize(100, 100)
        self.lunar_phase_image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        moon_hbox.addWidget(self.lunar_phase_image_label, 0)
        moon_text = QVBoxLayout()
        moon_text.setSpacing(2)
        self.lunar_phase_label = QLabel(self.tr("Lunar Phase: N/A"))
        self.lunar_phase_label.setStyleSheet("font-size: 12px; font-weight: 500;")
        self.lunar_rts_label = QLabel("")
        self.lunar_rts_label.setWordWrap(True)
        self.lunar_rts_label.setStyleSheet(
            "font-size: 11px; color: palette(window-text);")
        moon_text.addWidget(self.lunar_phase_label)
        moon_text.addWidget(self.lunar_rts_label)
        moon_hbox.addLayout(moon_text, 1)
        left_vbox.addWidget(moon_frame, 0)

        # Grip + help: their own row at the bottom of the left column
        from setiastro.saspro.shortcuts import ShortcutGrip
        grip_row = QHBoxLayout()
        grip_row.setContentsMargins(10, 4, 10, 6)
        grip_row.addWidget(ShortcutGrip("whats_in_my_sky", self))
        grip_row.addStretch(1)
        grip_row.addWidget(make_help_button("whats_in_my_sky", self))
        left_vbox.addLayout(grip_row)

        # ── Middle panel — Object Type Filter ────────────────────────────
        mid_outer = QFrame()
        mid_outer.setFixedWidth(180)
        mid_outer.setFrameShape(QFrame.Shape.NoFrame)
        mid_outer.setStyleSheet("border-right: 1px solid palette(shadow);")
        mid_vbox = QVBoxLayout(mid_outer)
        mid_vbox.setContentsMargins(6, 6, 6, 6)
        mid_vbox.setSpacing(4)

        type_hdr = QLabel(self.tr("OBJECT TYPES"))
        type_hdr.setToolTip(self.tr(
            "Only objects of the ticked types are listed (with every type unticked, nothing "
            "is). Your choice is saved."))
        type_hdr.setStyleSheet(
            "font-size: 10px; font-weight: 500; color: palette(window-text);"
            "letter-spacing: 0.05em;")
        mid_vbox.addWidget(type_hdr)

        # Toggle buttons row
        tog_row = QHBoxLayout()
        tog_row.setSpacing(4)
        tog_all_btn = QPushButton(self.tr("All"))
        tog_none_btn = QPushButton(self.tr("None"))
        tog_all_btn.setToolTip(self.tr("Tick every object type"))
        tog_none_btn.setToolTip(self.tr("Untick every object type, so you can tick just the few you want"))
        tog_all_btn.setFixedHeight(22)
        tog_none_btn.setFixedHeight(22)
        tog_all_btn.setStyleSheet("font-size: 10px;")
        tog_none_btn.setStyleSheet("font-size: 10px;")
        tog_all_btn.clicked.connect(lambda: self._set_all_type_filters(True))
        tog_none_btn.clicked.connect(lambda: self._set_all_type_filters(False))
        tog_row.addWidget(tog_all_btn)
        tog_row.addWidget(tog_none_btn)
        tog_row.addStretch()
        mid_vbox.addLayout(tog_row)

        # Scrollable checkbox list
        type_scroll = QScrollArea()
        type_scroll.setWidgetResizable(True)
        type_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        type_scroll.setFrameShape(QFrame.Shape.NoFrame)

        self._type_filter_widget = QWidget()
        self._type_filter_layout = QVBoxLayout(self._type_filter_widget)
        self._type_filter_layout.setContentsMargins(2, 2, 2, 2)
        self._type_filter_layout.setSpacing(1)
        self._type_filter_layout.addStretch(1)

        type_scroll.setWidget(self._type_filter_widget)
        mid_vbox.addWidget(type_scroll, 1)

        # dict of type_name → QCheckBox, populated lazily when catalog loads
        self._type_filter_vars: dict[str, QCheckBox] = {}

        # ── Right panel ───────────────────────────────────────────────────
        right_outer = QWidget()
        right_vbox  = QVBoxLayout(right_outer)
        right_vbox.setContentsMargins(0, 0, 0, 0)
        right_vbox.setSpacing(0)

        toolbar = QHBoxLayout()
        toolbar.setContentsMargins(10, 6, 10, 6)
        toolbar.setSpacing(8)
        self.status_label = QLabel(self.tr("Status: {0}").format(self.tr(
            "Set your location, date and time on the left, then click Calculate.")))
        self.status_label.setStyleSheet(
            "font-size: 11px; color: palette(window-text);")
        toolbar.addWidget(self.status_label, 1)
        _TOOLBAR_BTN_STYLE = """
            QPushButton {
                background-color: #2a6496;
                color: white;
                border: none;
                border-radius: 4px;
                padding: 0 10px;
                font-size: 11px;
            }
            QPushButton:hover {
                background-color: #3a7ab6;
            }
            QPushButton:pressed {
                background-color: #1e4f78;
            }
        """

        _WRENCH_BTN_STYLE = """
            QPushButton {
                background-color: #e07b00;
                color: white;
                border: none;
                border-radius: 4px;
                padding: 0 10px;
                font-size: 13px;
            }
            QPushButton:hover {
                background-color: #f59120;
            }
            QPushButton:pressed {
                background-color: #b56200;
            }
        """

        add_btn      = QPushButton(self.tr("Add Object…")); add_btn.clicked.connect(self.add_custom_object)
        save_btn     = QPushButton(self.tr("Save CSV…"));   save_btn.clicked.connect(self.save_to_csv)
        add_btn.setToolTip(self.tr(
            "Add your own target (a name, then RA and Dec in decimal degrees) to the User "
            "catalog, kept in saspro_user_objects.csv in your home folder."))
        save_btn.setToolTip(self.tr("Save the list, as shown, to a CSV file."))
        settings_btn = QPushButton()
        if wrench_path and os.path.exists(wrench_path):
            settings_btn.setIcon(QIcon(wrench_path))
        else:
            settings_btn.setText(self.tr("⚙ Settings"))
        settings_btn.setToolTip(self.tr("Settings: how many objects Calculate lists (default 100)."))
        settings_btn.clicked.connect(self.open_settings)

        search_btn = QPushButton(self.tr("Search Object…"))
        search_btn.setToolTip(self.tr(
            "Find any catalog object by name, or type coordinates, and score it on every night "
            "of the next 12 months to find its best dates. No Calculate needed."))
        search_btn.clicked.connect(self._open_object_search)

        horizon_btn = QPushButton(self.tr("🏔 Horizon…"))
        horizon_btn.setToolTip(self.tr(
            "Draw or load your local horizon (trees, buildings) and an optional ceiling. "
            "Objects behind it are left out, and scores count only the time above it."))
        horizon_btn.clicked.connect(self.open_horizon_editor)

        fieldrot_btn = QPushButton(self.tr("🔄 Alt/Az Field Rotation…"))
        fieldrot_btn.setToolTip(self.tr(
            "Open the Alt/Az Field Rotation calculator for the site, date and time zone entered "
            "here, prefilled with the object selected in the list, if any."))
        fieldrot_btn.clicked.connect(self._open_field_rotation)

        reset_btn = make_reset_button(self)
        reset_btn.clicked.connect(self._reset_to_factory)

        for b in (add_btn, save_btn, search_btn, horizon_btn, fieldrot_btn, reset_btn):
            b.setFixedHeight(28)
            b.setStyleSheet(_TOOLBAR_BTN_STYLE)
            toolbar.addWidget(b)

        settings_btn.setFixedHeight(28)
        settings_btn.setStyleSheet(_WRENCH_BTN_STYLE)
        toolbar.addWidget(settings_btn)

        toolbar_frame = QFrame()
        toolbar_frame.setFrameShape(QFrame.Shape.NoFrame)
        toolbar_frame.setStyleSheet("border-bottom: 1px solid palette(shadow);")
        toolbar_frame.setLayout(toolbar)
        right_vbox.addWidget(toolbar_frame, 0)

        sort_row = QHBoxLayout()
        sort_row.setContentsMargins(10, 2, 10, 2)
        sort_row.setSpacing(8)
        sort_lbl = QLabel(self.tr("Generate List By:"))
        sort_lbl.setStyleSheet("font-size: 11px;")
        self.sort_transit_rb = QRadioButton(self.tr("Closest to Transit"))
        self.sort_score_rb   = QRadioButton(self.tr("Best Nightly Score (Tip: Filter catalogs/types recommended — can be slow)"))
        self.sort_transit_rb.setToolTip(self.tr(
            "List the objects closest to transit (crossing the meridian, their highest point) "
            "at the chosen time, before or after. Quick."))
        self.sort_score_rb.setToolTip(self.tr(
            "List the best scores for the whole night: 40% dark time above 30°, 35% Moon "
            "distance and phase, 25% dark time above Min Altitude. Slow on big catalogs."))
        self.sort_transit_rb.setChecked(True)
        self.sort_transit_rb.setStyleSheet("font-size: 11px;")
        self.sort_score_rb.setStyleSheet("font-size: 11px;")
        sort_grp = QButtonGroup(self)
        sort_grp.addButton(self.sort_transit_rb)
        sort_grp.addButton(self.sort_score_rb)
        sort_row.addWidget(sort_lbl)
        sort_row.addWidget(self.sort_transit_rb)
        sort_row.addWidget(self.sort_score_rb)
        sort_row.addStretch()
        right_vbox.addLayout(sort_row)

        hint_lbl = QLabel(self.tr(
            "Right-click an object in the list for its visibility plot, scores, finder chart, "
            "SIMBAD details and more. Double-click it to search AstroBin for images of it."))
        hint_lbl.setStyleSheet("font-size: 10px; color: palette(window-text); padding: 2px 10px;")
        hint_lbl.setWordWrap(True)
        right_vbox.addWidget(hint_lbl, 0)

        self.tree = QTreeWidget()
        self.tree.setHeaderLabels([
            "Name","RA","Dec","Altitude","Azimuth",
            "Min→Transit","B/A Transit","°from Moon",
            "Alt Name","Type","Magnitude","Size (arcmin)","Fill %","Score","Community"])
        # the headers stay English (they are the CSV columns); their tooltips explain them
        for col, tip in (
                (3, self.tr("Degrees above the horizon at the chosen date and time")),
                (4, self.tr("Compass direction at the chosen time: 0° north, 90° east, 180° south, 270° west")),
                (5, self.tr("Minutes from the chosen time to the object's transit (its highest point), "
                            "or since it: see B/A Transit")),
                (6, self.tr("Before: the transit is still to come. After: it has passed.")),
                (7, self.tr("Angle between the object and the Moon at the chosen time, in degrees")),
                (11, self.tr("Catalog size in arcminutes, major x minor; without one, the catalog's "
                             "note (Abell clusters: their galaxy count)")),
                (12, self.tr("How much of your frame the object fills, from the equipment under "
                             "Framing; over 100% needs a mosaic")),
                (13, self.tr("Score for the night, 0-100: 40% dark time above 30°, 35% Moon distance "
                             "and phase, 25% dark time above Min Altitude")),
                (14, self.tr("✓: an image in the Seti Astro Community Atlas covers this object "
                             "(filled in a few seconds after Calculate)"))):
            self.tree.headerItem().setToolTip(col, tip)
        self.tree.setSortingEnabled(True)
        hdr = self.tree.header()
        hdr.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        hdr.setStretchLastSection(True)
        hdr.setMinimumSectionSize(50)
        self.tree.sortByColumn(5, Qt.SortOrder.AscendingOrder)
        self.tree.setAlternatingRowColors(True)
        self.tree.setUniformRowHeights(True)
        self.tree.setFrameShape(QFrame.Shape.NoFrame)
        for col, w in enumerate([90,65,65,55,55,70,65,70,90,100,50,80,50,50,50]):
            self.tree.setColumnWidth(col, w)

        self.tree.itemDoubleClicked.connect(self.on_row_double_click)
        self.tree.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(self._show_context_menu)

        right_vbox.addWidget(self.tree, 1)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(left_outer)
        splitter.addWidget(mid_outer)
        splitter.addWidget(right_outer)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 0)
        splitter.setStretchFactor(2, 1)
        splitter.setChildrenCollapsible(False)
        splitter.setHandleWidth(1)
        root.addWidget(splitter)
        self.resize(1300, 620)

    def _preload_type_filters(self):
        try:
            t = CalculationThread.__new__(CalculationThread)
            catalog_path = t.get_catalog_file_path()
            if catalog_path and os.path.exists(catalog_path):
                self.catalog_file = catalog_path
                df = _load_full_catalog(catalog_path)
                self._populate_type_filters(df)
        except Exception:
            pass

    def _open_object_search(self):
        catalog = getattr(self, "catalog_file", None) or \
                os.path.join(os.path.expanduser("~"), "celestial_catalog.csv")
        if not catalog or not os.path.exists(catalog):
            t = CalculationThread.__new__(CalculationThread)
            catalog = t.get_catalog_file_path()
        if not catalog or not os.path.exists(catalog):
            QMessageBox.warning(self, self.tr("Object Search"),
                self.tr("The object catalog (celestial_catalog.csv) is missing from the SASpro "
                        "installation. Reinstalling SASpro restores it."))
            return
        # Read observer fields directly from the UI — no Calculate needed
        try:
            lat = _parse_deg_with_suffix(self.latitude_entry.text(), "lat")
        except ValueError:
            point_at(self.latitude_entry, self.tr(
                "Type your site's latitude here in degrees (30.5, or -33.9 for south), "
                "then click Search Object again."))
            return
        try:
            lon = _parse_deg_with_suffix(self.longitude_entry.text(), "lon")
        except ValueError:
            point_at(self.longitude_entry, self.tr(
                "Type your site's longitude here in degrees (-90.1 for west, 151.2 for east), "
                "then click Search Object again."))
            return

        date_str = self.date_entry.text().strip()
        time_str = self.time_entry.text().strip()
        tz_str   = self.timezone_combo.currentText()

        if not date_str:
            date_str = datetime.now().strftime("%Y-%m-%d")
        if not time_str:
            time_str = "22:00"
        try:
            _min_alt = float(self.min_altitude_entry.text())
        except ValueError:
            _min_alt = 0.0

        observer = {
            "lat":             lat,
            "lon":             lon,
            "date":            date_str,
            "time":            time_str,
            "tz":              tz_str,
            "horizon_points":  self._horizon_points,  # ← add this
            "min_alt":         _min_alt,
        }

        dlg = ObjectSearchDialog(catalog, observer, parent=self)
        dlg.show()

    def _populate_type_filters(self, df: pd.DataFrame):
        if "Type" not in df.columns:
            return

        types = sorted(df["Type"].dropna().unique().tolist())
        
        # Check if there are any blank/NaN type rows and add a synthetic entry
        has_blank = df["Type"].isna().any() or (df["Type"].astype(str).str.strip() == "").any()
        if has_blank:
            types = ["(blank)"] + types

        if not types:
            return

        saved = self.settings.value("wims/type_filters", None)
        saved_set = set(saved) if isinstance(saved, list) else None
        # The types the saved filter was chosen from. A type added since (a new
        # catalog's 'Molecular Cloud') starts ticked: unticked, the catalog's
        # own checkbox would show nothing.
        known = self.settings.value("wims/type_filters_known", None)
        if isinstance(known, list):
            known_set = set(known)
        elif saved_set is not None and "Catalog" in df.columns:
            legacy = df["Catalog"].astype(str).isin(_LEGACY_TYPE_CATALOGS)
            known_set = set(df.loc[legacy, "Type"].dropna().astype(str)) | {"(blank)"}
        else:
            known_set = None

        while self._type_filter_layout.count() > 1:
            item = self._type_filter_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        self._type_filter_vars.clear()

        for typ in types:
            cb = QCheckBox(typ)
            cb.setStyleSheet("font-size: 11px;")
            checked = ((saved_set is None) or (typ in saved_set)
                       or (known_set is not None and typ not in known_set))
            cb.setChecked(checked)
            cb.stateChanged.connect(self._save_type_filters)
            self._type_filter_layout.insertWidget(
                self._type_filter_layout.count() - 1, cb)
            self._type_filter_vars[typ] = cb

    def _get_selected_types(self) -> list[str] | None:
        """
        Return list of checked type strings, or None if all are checked
        (so CalculationThread can skip filtering entirely for speed).
        """
        if not self._type_filter_vars:
            return None
        checked = [t for t, cb in self._type_filter_vars.items() if cb.isChecked()]
        if len(checked) == len(self._type_filter_vars):
            return None  # all selected — no filtering needed
        return checked

    def _set_all_type_filters(self, state: bool):
        for cb in self._type_filter_vars.values():
            cb.blockSignals(True)
            cb.setChecked(state)
            cb.blockSignals(False)
        self._save_type_filters()

    def _save_type_filters(self):
        checked = [t for t, cb in self._type_filter_vars.items() if cb.isChecked()]
        self.settings.setValue("wims/type_filters", checked)
        self.settings.setValue("wims/type_filters_known", list(self._type_filter_vars))

    # ─ Custom horizon handling ─────────────────────────────────────────────
    def _load_horizon_from_settings(self) -> list:
        """Load horizon points from QSettings (stored as JSON string)."""
        import json
        raw = self.settings.value("wims_horizon", "[]", str)
        try:
            pts = json.loads(raw)
            # [az, alt] or [az, alt, ceiling]
            return [tuple(float(v) for v in p[:3]) for p in pts if len(p) >= 2]
        except Exception:
            return []

    def _save_horizon_to_settings(self):
        import json
        self.settings.setValue(
            "wims_horizon",
            json.dumps([[float(v) for v in p] for p in self._horizon_points])
        )

    def _on_horizon_changed(self, pts: list):
        self._horizon_points = pts
        self._save_horizon_to_settings()
        n = len(pts)
        self.update_status(
            (self.tr("Custom horizon updated ({0} points) — recalculate to apply.") if n != 1
             else self.tr("Custom horizon updated ({0} point) — recalculate to apply.")).format(n)
        )

    def open_horizon_editor(self):
        dlg = HorizonEditorDialog(self._horizon_points, parent=self)
        dlg.horizon_changed.connect(self._on_horizon_changed)
        dlg.exec()


    def _open_field_rotation(self):
        """
        Open the Alt/Az Field Rotation Calculator for the site, date and time
        zone in the fields now (not those of the last Calculate).
 
        If a row is selected in the results tree, pre-fills RA, Dec and target
        name so the night curve renders immediately, and its Alt/Az when the
        row was calculated for these same fields.
        """
        try:
            lat = _parse_deg_with_suffix(self.latitude_entry.text(), "lat")
        except ValueError:
            point_at(self.latitude_entry, self.tr(
                "Type your site's latitude here in degrees (30.5, or -33.9 for south), "
                "then click Alt/Az Field Rotation again."))
            return
        try:
            lon = _parse_deg_with_suffix(self.longitude_entry.text(), "lon")
        except ValueError:
            point_at(self.longitude_entry, self.tr(
                "Type your site's longitude here in degrees (-90.1 for west, 151.2 for east), "
                "then click Alt/Az Field Rotation again."))
            return
        date_str = self.date_entry.text().strip()
        try:
            datetime.strptime(date_str, "%Y-%m-%d")
        except ValueError:
            date_str = None
        tz_name = self.timezone_combo.currentText() or None
        # the rows' Alt/Az belong to the last Calculate: use them only when
        # that Calculate was for these fields
        obs = self._observer or {}
        try:
            same_calc = (abs(float(obs["lat"]) - lat) < 1e-3
                         and abs(float(obs["lon"]) - lon) < 1e-3
                         and obs.get("date") == date_str
                         and obs.get("time") == self.time_entry.text().strip()
                         and obs.get("tz") == tz_name)
        except (KeyError, TypeError, ValueError):
            same_calc = False
 
        alt_prefill  = None
        az_prefill   = None
        ra_prefill   = None
        dec_prefill  = None
        name_prefill = None
 
        sel = self.tree.selectedItems()
        if sel:
            item = sel[0]
            if same_calc:
                try:
                    alt_prefill = float(item.text(3))   # column 3 = Altitude
                    az_prefill  = float(item.text(4))   # column 4 = Azimuth
                except (ValueError, IndexError):
                    pass
            try:
                data = self._item_data(item)
                if data:
                    ra_prefill   = data["ra"]
                    dec_prefill  = data["dec"]
                    name_prefill = data.get("name", "")
            except Exception:
                pass
 
        from setiastro.saspro.altaz_field_rotation import AltAzFieldRotationDialog
        dlg = AltAzFieldRotationDialog(
            lat=lat,
            lon=lon,
            alt=alt_prefill,
            az=az_prefill,
            ra_deg=ra_prefill,
            dec_deg=dec_prefill,
            # the night Score covers: after midnight, the one begun the evening before
            date_str=_night_date(date_str, self.time_entry.text()),
            tz_name=tz_name,
            target_name=name_prefill,
            settings=self.settings,
            parent=self,
        )
        dlg.show()
 
    def _open_field_rotation_for(self, item):
        """
        Open the field rotation calculator pre-filled from a specific tree item.
        Called from the context menu. The row's Alt/Az were calculated for the
        last Calculate's site, so that site is used (like the menu's other
        plots), not the shared settings another window may have rewritten.
        """
        try:
            lat = float(self._observer.get("lat", self.settings.value("latitude",  0.0)))
            lon = float(self._observer.get("lon", self.settings.value("longitude", 0.0)))
        except (TypeError, ValueError):
            lat, lon = 0.0, 0.0
 
        alt_prefill  = None
        az_prefill   = None
        ra_prefill   = None
        dec_prefill  = None
        name_prefill = None
 
        try:
            alt_prefill = float(item.text(3))
            az_prefill  = float(item.text(4))
        except (ValueError, IndexError):
            pass
        try:
            data = self._item_data(item)
            if data:
                ra_prefill   = data["ra"]
                dec_prefill  = data["dec"]
                name_prefill = data.get("name", "")
        except Exception:
            pass
 
        # the night Score covers (the row's Date+Time): after midnight, the
        # night that began the evening before
        if self._observer.get("date"):
            date_str = _observer_night(self._observer)
        else:
            date_str = _night_date(self.date_entry.text().strip() or None,
                                   self.time_entry.text())
        tz_name  = (self._observer.get("tz")
                    or self.timezone_combo.currentText()
                    or None)
 
        from setiastro.saspro.altaz_field_rotation import AltAzFieldRotationDialog
        dlg = AltAzFieldRotationDialog(
            lat=lat,
            lon=lon,
            alt=alt_prefill,
            az=az_prefill,
            ra_deg=ra_prefill,
            dec_deg=dec_prefill,
            date_str=date_str,
            tz_name=tz_name,
            target_name=name_prefill,
            settings=self.settings,
            parent=self,
        )
        dlg.show()

    # ── Context menu ──────────────────────────────────────────────────────
    def _show_context_menu(self, pos):
        item = self.tree.itemAt(pos)
        if not item:
            return

        menu = QMenu(self)

        act_visibility = QAction(self.tr("📈  Altitude / Visibility Plot…"), self)
        act_score      = QAction(self.tr("⭐  Weekly Observability Score…"), self)
        act_simbad     = QAction(self.tr("🔭  SIMBAD Details…"), self)
        act_planets    = QAction(self.tr("🪐  Planet Separations…"), self)
        act_finder     = QAction(self.tr("🔍  Finder Chart…"), self)
        act_aladin     = QAction(self.tr("🗺   Open in Aladin…"), self)
        act_astrobin   = QAction(self.tr("🖼   Search AstroBin…"), self)
        act_yearly     = QAction(self.tr("📅  Full Year Analysis…"), self)

        menu.addAction(act_visibility)
        menu.addAction(act_score)
        menu.addSeparator()
        menu.addAction(act_yearly)
        menu.addSeparator()
        menu.addAction(act_simbad)
        menu.addAction(act_planets)
        menu.addAction(act_finder)

        act_fieldrot = QAction(self.tr("🔄  Field Rotation…"), self)
        menu.addAction(act_fieldrot)
        act_fieldrot.triggered.connect(lambda: self._open_field_rotation_for(item))

        menu.addSeparator()
        menu.addAction(act_aladin)
        menu.addAction(act_astrobin)
        act_telescopius = QAction(self.tr("🌠  View on Telescopius…"), self)
        act_telescopius.setToolTip(self.tr("Telescopius's page for the object: framing, rotation and its planetarium"))
        act_telescopius.triggered.connect(lambda: self.update_status(
            _open_telescopius(self, item.text(0), item.text(8))))
        menu.addAction(act_telescopius)
        from setiastro.saspro import nina_planetarium as _nina
        if _nina.available():
            menu.addSeparator()
            act_nina = QAction(self.tr("📡  Send to NINA"), self)
            act_nina.triggered.connect(lambda: self._send_to_nina(item))
            menu.addAction(act_nina)
        menu.addSeparator()
        act_atlas = QAction(self.tr("🌌  View in Seti Astro Community Atlas…"), self)
        menu.addAction(act_atlas)
        act_atlas.triggered.connect(lambda: self._open_atlas_for(item))
        act_visibility.triggered.connect(lambda: self._open_visibility_dialog(item))
        act_score.triggered.connect(lambda: self._open_score_dialog(item))
        act_simbad.triggered.connect(lambda: self._open_visibility_dialog(item, tab=2))
        act_planets.triggered.connect(lambda: self._open_visibility_dialog(item, tab=3))
        act_finder.triggered.connect(lambda: self._open_finder_chart_for(item))
        act_aladin.triggered.connect(lambda: self._open_aladin_for(item))
        act_astrobin.triggered.connect(lambda: self.on_row_double_click(item, 0))
        act_yearly.triggered.connect(lambda: self._open_yearly_analysis(item))

        menu.exec(self.tree.viewport().mapToGlobal(pos))

    def _send_to_nina(self, item):
        data = self._item_data(item)
        if data is None:
            QMessageBox.warning(self, "WIMS", self.tr("Could not parse RA/Dec for this object."))
            return
        from setiastro.saspro import nina_planetarium as nina
        msg = nina.send_to_nina(self, data["name"], data["ra"], data["dec"])
        if msg:
            self.update_status(msg)

    def _open_atlas_for(self, item):
        import webbrowser
        data = self._item_data(item)
        if data:
            # Open atlas and let Aladin navigate to the object's coordinates
            ra  = data["ra"]
            dec = data["dec"]
            webbrowser.open(
                f"https://f005.backblazeb2.com/file/setiastro-atlas/atlas.html"
                f"?ra={ra:.5f}&dec={dec:.5f}"
            )
        else:
            import webbrowser
            webbrowser.open(
                "https://f005.backblazeb2.com/file/setiastro-atlas/atlas.html"
            )

    def _open_finder_chart_for(self, item):
            data = self._item_data(item)
            if data is None:
                QMessageBox.warning(self, "WIMS", self.tr("Could not parse RA/Dec for this object."))
                return
            try:
                from setiastro.saspro.finder_chart import FinderChartFromCoordDialog
            except ImportError as e:
                QMessageBox.warning(self, self.tr("Finder Chart"),
                    self.tr("Finder chart module not available:\n{0}").format(e))
                return
            dlg = FinderChartFromCoordDialog(
                name=data["name"],
                ra_deg=data["ra"],
                dec_deg=data["dec"],
                settings=self.settings,
                parent=self,
            )
            dlg.show()

    def _open_yearly_analysis(self, item):
        if not self._observer:
            QMessageBox.information(self, "WIMS",
                self.tr("Run Calculate first so the observer location is known."))
            return
        data = self._item_data(item)
        if data is None:
            QMessageBox.warning(self, "WIMS", self.tr("Could not parse RA/Dec for this object."))
            return

        # Reuse the same flow as ObjectSearchDialog._on_analyse
        # but launch directly without needing to search first
        from PyQt6.QtWidgets import QProgressDialog

        prog = QProgressDialog(
            self.tr("Computing yearly visibility for {0}…").format(data['name']),
            self.tr("Cancel"), 0, 100, self)
        prog.setWindowModality(Qt.WindowModality.WindowModal)
        prog.setMinimumDuration(0)
        prog.setValue(0)
        prog.show()

        start = _observer_night(self._observer)
        thread = ObjectSearchThread(
            data["ra"], data["dec"],
            self._observer["lat"], self._observer["lon"],
            self._observer["tz"],
            start,
            horizon_points=self._horizon_points,
            min_alt=self._observer.get("min_alt", 0.0),
        )
        thread.progress.connect(prog.setValue)
        # Cancel just drops the result: the sweep takes well under a second,
        # and terminate() mid-astropy could kill the app. Show before close:
        # closing a QProgressDialog marks it canceled.
        thread.result_ready.connect(
            lambda results, d=data, p=prog:
                None if p.wasCanceled() else self._show_yearly_results(d, results))
        thread.result_ready.connect(prog.close)

        # Keep reference so thread isn't garbage collected
        self._yearly_thread = thread
        thread.start()

    def _show_yearly_results(self, data, results):
        dlg = ObjectSearchResultDialog(data, self._observer, results, parent=self)
        dlg.show()

    def _open_score_dialog(self, item):
        if not self._observer:
            QMessageBox.information(self, "WIMS",
                self.tr("Run Calculate first so the observer location is known."))
            return
        data = self._item_data(item)
        if data is None:
            QMessageBox.warning(self, "WIMS", self.tr("Could not parse RA/Dec for this object."))
            return
        dlg = ScoreChartDialog(data, self._observer, parent=self)
        dlg.show()

    def _item_data(self, item):
        """Extract name, ra, dec from a tree item."""
        name = item.text(0)
        try:
            ra_txt  = item.text(1)
            dec_txt = item.text(2)
            if ":" in ra_txt:
                sc = SkyCoord(ra=ra_txt, dec=dec_txt, unit=(u.hourangle, u.deg))
            else:
                sc = SkyCoord(ra=float(ra_txt) * u.deg, dec=float(dec_txt) * u.deg)
            return {"name": name, "ra": float(sc.ra.deg), "dec": float(sc.dec.deg)}
        except Exception:
            return None

    def _open_visibility_dialog(self, item, tab=0):
        if not self._observer:
            QMessageBox.information(self, "WIMS",
                self.tr("Run Calculate first so the observer location is known."))
            return
        data = self._item_data(item)
        if data is None:
            QMessageBox.warning(self, "WIMS", self.tr("Could not parse RA/Dec for this object."))
            return
        data["horizon_points"] = self._horizon_points   # ← inject
        dlg = ObjectVisibilityDialog(data, self._observer, parent=self)
        dlg.tabs.setCurrentIndex(tab)
        dlg.show()

    def _open_aladin_for(self, item):
        data = self._item_data(item)
        if data:
            webbrowser.open(
                f"https://aladin.cds.unistra.fr/AladinLite/"
                f"?target={data['ra']:.5f}+{data['dec']:+.5f}&fov=0.5&survey=P/DSS2/color")

    # ── Settings ──────────────────────────────────────────────────────────
    def _load_settings_into_ui(self):
        def cast(v, typ, default):
            try: return typ(v)
            except Exception: return default
        self.latitude_entry.setText(str(cast(self.settings.value("latitude",  0.0), float, 0.0)))
        self.longitude_entry.setText(str(cast(self.settings.value("longitude", 0.0), float, 0.0)))
        self.time_entry.setText(self.settings.value("time", "00:00"))
        self.timezone_combo.setCurrentText(self.settings.value("timezone", "UTC"))
        # Always open on today's date at the site (a saved date is nearly
        # always a past night); the time is the one last calculated with.
        self.date_entry.setText(self._site_now().strftime("%Y-%m-%d"))
        self.min_altitude_entry.setText(
            str(cast(self.settings.value("min_altitude", 0.0), float, 0.0)))
        self.object_limit = cast(self.settings.value("object_limit", 100), int, 100)
        if self.settings.value("wims/sort_by_score", False, type=bool):
            self.sort_score_rb.setChecked(True)
        self._loading_fill = True
        try:
            self.fill_gate_chk.setChecked(self.settings.value("wims/fill_gate", False, type=bool))
            self.fill_min_spin.setValue(cast(self.settings.value("wims/fill_min", 20.0), float, 20.0))
            self.fill_max_spin.setValue(cast(self.settings.value("wims/fill_max", 100.0), float, 100.0))
            self.fill_keep_unknown_chk.setChecked(
                self.settings.value("wims/fill_keep_unknown", True, type=bool))
        finally:
            self._loading_fill = False
        self._sync_fill_controls()

    def _on_fill_controls_changed(self, *_):
        """Saved on change, like a choice should be (Calculate isn't the only exit)."""
        if not getattr(self, "_loading_fill", False):
            self.settings.setValue("wims/fill_gate", self.fill_gate_chk.isChecked())
            self.settings.setValue("wims/fill_min", float(self.fill_min_spin.value()))
            self.settings.setValue("wims/fill_max", float(self.fill_max_spin.value()))
            self.settings.setValue("wims/fill_keep_unknown", self.fill_keep_unknown_chk.isChecked())
        self._sync_fill_controls()

    def _sync_fill_controls(self):
        """The gate needs a field of view: off without equipment."""
        has = self.equipment_picker.profile() is not None
        self.fill_gate_chk.setEnabled(has)
        on = has and self.fill_gate_chk.isChecked()
        for w in (self.fill_min_spin, self.fill_max_spin, self.fill_keep_unknown_chk):
            w.setEnabled(on)

    def _fill_request(self):
        """(fov (w, h) arcmin or None, fill gate tuple or None) for a Calculate."""
        prof = self.equipment_picker.profile()
        if prof is None:
            return None, None
        fw, fh = fov_deg(prof)
        fov = (fw * 60.0, fh * 60.0)
        if not self.fill_gate_chk.isChecked():
            return fov, None
        return fov, (float(self.fill_min_spin.value()), float(self.fill_max_spin.value()),
                     self.fill_keep_unknown_chk.isChecked())

    def _site_now(self) -> datetime:
        """The current moment in the selected Time Zone (the PC clock if the zone is unknown)."""
        try:
            return datetime.now(pytz.timezone(self.timezone_combo.currentText()))
        except Exception:
            return datetime.now()

    def _set_date_now(self):
        now = self._site_now()
        self.date_entry.setText(now.strftime("%Y-%m-%d"))
        self.time_entry.setText(now.strftime("%H:%M"))

    def _set_date_days_ahead(self, days: int):
        from datetime import timedelta
        self.date_entry.setText((self._site_now().date() + timedelta(days=days)).isoformat())

    def _save_settings(self, lat, lon, date, time, tz, min_alt):
        for k, v in [("latitude", lat), ("longitude", lon), ("date", date),
                     ("time", time), ("timezone", tz), ("min_altitude", min_alt)]:
            self.settings.setValue(k, v)

    def _reset_to_factory(self):
        """Search, filter and display settings back to what a new user gets.
        Location, date/time, time zone and the custom horizon are the
        observer's own data and stay."""
        if self.calc_thread is not None and self.calc_thread.isRunning():
            return
        restore_controls(self._factory)
        self._set_all_type_filters(True)
        self.settings.remove("wims/type_filters")   # nothing saved = every type
        self.settings.remove("wims/type_filters_known")
        self.object_limit = 100                      # default of the object_limit reads
        self.settings.setValue("object_limit", self.object_limit)
        # these two are otherwise saved only by Calculate
        self.settings.setValue("min_altitude", float(self.min_altitude_entry.text()))
        self.settings.setValue("wims/sort_by_score", self.sort_score_rb.isChecked())

    # ── Calculation ───────────────────────────────────────────────────────
    def start_calculation(self):
        orig_lat = self.latitude_entry.text()
        orig_lon = self.longitude_entry.text()
        date_str = self.date_entry.text().strip()
        time_str = self.time_entry.text().strip()
        tz_str   = self.timezone_combo.currentText()
        # one field at a time, so the one to fix can be pointed at
        try:
            latitude = _parse_deg_with_suffix(orig_lat, "lat")
        except ValueError:
            point_at(self.latitude_entry, self.tr(
                "Type your site's latitude here in degrees (30.5, or -33.9 for south), "
                "then click Calculate again."))
            return
        try:
            longitude = _parse_deg_with_suffix(orig_lon, "lon")
        except ValueError:
            point_at(self.longitude_entry, self.tr(
                "Type your site's longitude here in degrees (-90.1 for west, 151.2 for east), "
                "then click Calculate again."))
            return
        try:
            datetime.strptime(date_str, "%Y-%m-%d")
        except ValueError:
            point_at(self.date_entry, self.tr(
                "Type the date here as YYYY-MM-DD (2026-03-21), then click Calculate again."))
            return
        try:
            datetime.strptime(time_str, "%H:%M")
        except ValueError:
            point_at(self.time_entry, self.tr(
                "Type the local time here as HH:MM, 24-hour (22:30), then click Calculate again."))
            return
        try:
            min_alt = float(self.min_altitude_entry.text())
        except ValueError:
            point_at(self.min_altitude_entry, self.tr(
                "Type the lowest altitude to list here, in degrees (20), then click Calculate again."))
            return
        self.latitude_entry.setText(_format_with_suffix(latitude,  "lat"))
        self.longitude_entry.setText(_format_with_suffix(longitude, "lon"))

        warn, msg, _, central = _tz_vs_longitude_hint(tz_str, date_str, time_str, longitude)
        if warn:
            bare = orig_lon.strip() and orig_lon.strip()[-1].upper() not in ("E","W")
            sign_mismatch = not ((longitude > 0) == (central > 0)
                                 or abs(central) < 1e-6 or longitude == 0)
            if bare and sign_mismatch:
                longitude = -longitude
                self.longitude_entry.setText(_format_with_suffix(longitude, "lon"))
                self.update_status(self.tr("{0} → Auto-corrected to {1}.").format(msg, _format_with_suffix(longitude,'lon')))
            else:
                self.update_status(self.tr("{0} Please verify your longitude/timezone.").format(msg))
        else:
            self.update_status(self.tr("Inputs look consistent."))

        self.settings.setValue("wims/sort_by_score", self.sort_score_rb.isChecked())
        self._save_settings(latitude, longitude, date_str, time_str, tz_str, min_alt)

        # Store observer context for visibility dialogs
        self._observer = {
            "lat": latitude, "lon": longitude,
            "date": date_str, "time": time_str, "tz": tz_str,
            "min_alt": min_alt,
            "horizon_points": self._horizon_points, 
        }

        catalogs = []
        for n, cb in self.catalog_vars.items():
            if cb.isChecked():
                catalogs.extend(_cluster_catalogs() if n == _CLUSTERS_KEY else [n])
        type_filters = self._get_selected_types()
        fov, fill_gate = self._fill_request()
        self.calc_thread = CalculationThread(
            latitude, longitude, date_str, time_str, tz_str,
            min_alt, catalogs, self.object_limit,
            horizon_points=self._horizon_points,
            type_filters=type_filters,
            sort_by_score=self.sort_score_rb.isChecked(),
            fov_arcmin=fov, fill_gate=fill_gate)
        self.catalog_file = self.calc_thread.catalog_file
        self.calc_thread.calculation_complete.connect(self.on_calculation_complete)
        self.calc_thread.lunar_phase_calculated.connect(self.update_lunar_phase)
        self.calc_thread.lst_calculated.connect(self.update_lst)
        self.calc_thread.status_update.connect(self.update_status)
        self.update_status(self.tr("Calculating…"))
        self.calc_thread.start()
        self._fetch_atlas_catalog()

    def _fetch_atlas_catalog(self):
        """Kick off a background fetch of the community atlas catalog."""
        # A fetch already in flight will deliver; don't start a duplicate on every
        # Calculate. (quit() never stopped it: it does nothing to a thread that
        # overrides run().)
        if self._atlas_thread is not None and self._atlas_thread.isRunning():
            return
        self._atlas_thread = AtlasCatalogThread()
        self._atlas_thread.finished.connect(self._on_atlas_catalog_ready)
        self._atlas_thread.start()
 
    def _on_atlas_catalog_ready(self, entries: list):
        self._atlas_entries = entries
        # If the tree is already populated, update the Community column
        if self.tree.topLevelItemCount() > 0:
            self._update_community_column()

    def _update_community_column(self):
        """
        Walk the populated tree and tick the Community column for any object
        whose RA/Dec falls inside an atlas footprint.
        """
        if not self._atlas_entries:
            return
        for i in range(self.tree.topLevelItemCount()):
            item = self.tree.topLevelItem(i)
            try:
                ra_txt  = item.text(1)
                dec_txt = item.text(2)
                if ":" in ra_txt:
                    from astropy.coordinates import SkyCoord
                    import astropy.units as u
                    sc = SkyCoord(ra=ra_txt, dec=dec_txt,
                                  unit=(u.hourangle, u.deg))
                    ra  = float(sc.ra.deg)
                    dec = float(sc.dec.deg)
                else:
                    ra  = float(ra_txt)
                    dec = float(dec_txt)
 
                if _ra_in_atlas(ra, dec, self._atlas_entries):
                    item.setText(14, "✓")
                    item.setForeground(14,
                        __import__("PyQt6.QtGui", fromlist=["QBrush"]).QBrush(
                            __import__("PyQt6.QtGui", fromlist=["QColor"]).QColor(
                                80, 200, 120)))
                else:
                    item.setText(14, "")
            except Exception:
                pass


    # ── Slots ─────────────────────────────────────────────────────────────
    def update_lunar_phase(self, phase_percentage, phase_image_name, rts):
        self.lunar_phase_label.setText(self.tr("Lunar Phase: {0}% illuminated").format(phase_percentage))
        self.lunar_rts_label.setText(rts)
        pth = get_icon_path(phase_image_name)
        if os.path.exists(pth):
            pm = QPixmap(pth).scaled(100, 100,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation)
            self.lunar_phase_image_label.setPixmap(pm)
        else:
            self.lunar_phase_image_label.clear()

    def on_calculation_complete(self, df, message):
        if self._type_filter_vars == {} and not df.empty:
            try:
                full_df = _load_full_catalog(self.catalog_file or "")
                self._populate_type_filters(full_df)
            except Exception:
                pass
        self.update_status(message)
        self.tree.clear()
        if df.empty:
            return
        for _, row in df.iterrows():
            ra_disp, dec_disp = row["RA"], row["Dec"]
            if self.ra_dec_hms.isChecked():
                sc = SkyCoord(ra=row["RA"] * u.deg, dec=row["Dec"] * u.deg)
                ra_disp  = sc.ra.to_string(unit=u.hour, sep=":")
                dec_disp = sc.dec.to_string(unit=u.deg, sep=":")
            # the catalogs' size where one is known (the one Fill % uses), else Info
            size_arcmin = str(row.get("Size", "") or "")
            if not size_arcmin:
                size_arcmin = str(row.get("Info","")) if pd.notna(row.get("Info","")) else ""
            fill = row.get("Fill %", np.nan)
            fill_txt = f"{float(fill):.1f}" if pd.notna(fill) else ""
            alt_full = str(row.get("Alt Name","")) if pd.notna(row.get("Alt Name","")) else ""
            vals = [
                str(row.get("Name","") or ""),
                str(ra_disp), str(dec_disp),
                str(row.get("Altitude","")), str(row.get("Azimuth","")),
                str(int(row.get("Minutes to Transit",0)))
                    if pd.notna(row.get("Minutes to Transit", np.nan)) else "",
                str(row.get("Before/After Transit","")),
                str(round(row.get("Degrees from Moon",0.0),2))
                    if pd.notna(row.get("Degrees from Moon", np.nan)) else "",
                alt_full,
                row.get("Type","")     if pd.notna(row.get("Type",""))     else "",
                str(row.get("Magnitude","")) if pd.notna(row.get("Magnitude","")) else "",
                size_arcmin,
                fill_txt,
                str(row.get("Score", 0.0)),
                ""  # Community column, to be filled in later
            ]
            item = SortableTreeWidgetItem(vals)
            # Full alt name on hover so nothing is ever hidden
            item.setToolTip(8, alt_full)
            self.tree.addTopLevelItem(item)
        if self._atlas_entries:
            self._update_community_column()



    def update_status(self, msg):
        self.status_label.setText(self.tr("Status: {0}").format(msg))

    def update_lst(self, msg):
        self.lst_label.setText(msg)

    def open_settings(self):
        n, ok = QInputDialog.getInt(self, self.tr("Settings"),
            self.tr("Enter number of objects to display:"),
            value=self.object_limit, min=1, max=1000)
        if ok:
            self.object_limit = n
            self.settings.setValue("object_limit", n)

    def on_row_double_click(self, item, column):
        name = item.text(0).replace(" ", "")
        webbrowser.open(f"https://www.astrobin.com/search/?q={name}")

    def add_custom_object(self):
        name, ok = QInputDialog.getText(self, self.tr("Add Custom Object"), self.tr("Enter object name:"))
        if not ok or not name:
            return
        ra, ok = QInputDialog.getDouble(self, self.tr("Add Custom Object"), self.tr("Enter RA (deg):"), decimals=3)
        if not ok:
            return
        dec, ok = QInputDialog.getDouble(self, self.tr("Add Custom Object"), self.tr("Enter Dec (deg):"), decimals=3)
        if not ok:
            return

        entry = {
            "Name":      name,
            "RA":        ra,
            "Dec":       dec,
            "Alt Name":  "",
            "Type":      "Custom",
            "Magnitude": "",
            "Info":      "",
            "Catalog":   "User",
        }

        try:
            if os.path.exists(USER_OBJECTS_PATH):
                existing = pd.read_csv(USER_OBJECTS_PATH, encoding="utf-8",
                                       quotechar='"', quoting=0)
            else:
                existing = pd.DataFrame(columns=_USER_OBJECTS_COLS)

            updated = pd.concat([existing, pd.DataFrame([entry])], ignore_index=True)
            updated.to_csv(USER_OBJECTS_PATH, index=False, encoding="utf-8")
            self.update_status(self.tr("Added custom object: {0}").format(name))
        except Exception as e:
            QMessageBox.warning(self, self.tr("Add Custom Object"),
                                self.tr("Could not save user object:\n{0}").format(e))

    def update_ra_dec_format(self):
        use_deg = self.ra_dec_degrees.isChecked()
        for i in range(self.tree.topLevelItemCount()):
            it = self.tree.topLevelItem(i)
            ra_txt, dec_txt = it.text(1), it.text(2)
            try:
                if use_deg and ":" in ra_txt:
                    sc = SkyCoord(ra=ra_txt, dec=dec_txt, unit=(u.hourangle, u.deg))
                    it.setText(1, f"{sc.ra.deg:.3f}")
                    it.setText(2, f"{sc.dec.deg:.3f}")
                elif not use_deg and ":" not in ra_txt:
                    sc = SkyCoord(ra=float(ra_txt) * u.deg, dec=float(dec_txt) * u.deg)
                    it.setText(1, sc.ra.to_string(unit=u.hour, sep=":"))
                    it.setText(2, sc.dec.to_string(unit=u.deg,  sep=":"))
            except Exception:
                pass

    def save_to_csv(self):
        path, _ = QFileDialog.getSaveFileName(self, self.tr("Save CSV File"), "",
                                               "CSV files (*.csv);;All Files (*)")
        if not path: return
        cols = [self.tree.headerItem().text(i) for i in range(self.tree.columnCount())]
        rows = [[self.tree.topLevelItem(i).text(j)
                 for j in range(self.tree.columnCount())]
                for i in range(self.tree.topLevelItemCount())]
        pd.DataFrame(rows, columns=cols).to_csv(path, index=False)
        self.update_status(self.tr("Data saved to {0}").format(path))

    def closeEvent(self, event):
        self.settings.setValue("wims/geometry", self.saveGeometry())
        super().closeEvent(event)
