# src/setiastro/saspro/wimi_panels.py
# SetiAstro Suite Pro  ·  Franklin Marek  ·  www.setiastro.com
"""
What's In My Image panels: the catalog picker that opens beside Deep Search,
and the card that shows the selected object.
"""
from __future__ import annotations

import math
import webbrowser
from urllib.parse import quote

from PyQt6.QtCore import Qt, pyqtSignal, QCoreApplication, QSettings
from PyQt6.QtGui import QGuiApplication
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QLabel, QCheckBox, QComboBox,
    QScrollArea, QSpinBox, QPushButton, QFrame, QSizePolicy, QToolButton, QPlainTextEdit,
)

from setiastro.saspro import wimi_sources as ws
from setiastro.saspro.wimi_search import (RUNNING, OK, EMPTY, FAILED, TIMEOUT, UNAVAILABLE,
                                          CANCELLED, SKIPPED)
from setiastro.saspro.widgets.theme_colors import keep_themed, restyle, soft_text, theme_colors

CATALOGS_KEY = "wimi/catalogs"
MAX_ROWS_KEY = "wimi/catalog_max_rows"
DEFAULT_MAX_ROWS = 2000

_STATE_COLOUR = {OK: "#3fb950", EMPTY: None, RUNNING: "#58a6ff", FAILED: "#f85149",
                 TIMEOUT: "#d29922", UNAVAILABLE: "#d29922", CANCELLED: None, SKIPPED: None}


def _src_text(s: str) -> str:
    return QCoreApplication.translate("WimiSources", s)


class CatalogPanel(QFrame):
    """Every catalog the search can ask, grouped, with what each one did."""

    selectionChanged = pyqtSignal()
    searchRequested = pyqtSignal()
    closeRequested = pyqtSignal()

    def __init__(self, settings: QSettings, parent=None):
        super().__init__(parent)
        self.setObjectName("wimiCatalogPanel")
        self.settings = settings
        self._boxes: dict = {}
        self._status: dict = {}
        self._state_of: dict = {}
        self._groups: dict = {}
        self._applying = False

        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 6, 8, 6)
        lay.setSpacing(6)

        head = QHBoxLayout()
        title = QLabel(self.tr("Catalogs to search"))
        f = title.font()
        f.setBold(True)
        title.setFont(f)
        head.addWidget(title, 1)
        close = QToolButton()
        close.setText("×")
        close.setAutoRaise(True)
        close.setToolTip(self.tr("Hide the catalog list"))
        close.clicked.connect(self.closeRequested)
        head.addWidget(close)
        lay.addLayout(head)

        row = QHBoxLayout()
        set_lbl = QLabel(self.tr("Set:"))
        row.addWidget(set_lbl)
        self.preset_combo = QComboBox()
        self.preset_combo.addItem(self.tr("Custom"), "")
        for key, (label, _keys) in ws.PRESETS.items():
            self.preset_combo.addItem(_src_text(label), key)
        tip = self.tr("Tick a ready-made set of catalogs. It shows Custom when your ticks match "
                      "no set.")
        set_lbl.setToolTip(tip)
        self.preset_combo.setToolTip(tip)
        self.preset_combo.activated.connect(self._on_preset)
        row.addWidget(self.preset_combo, 1)
        none_btn = QToolButton()
        none_btn.setText(self.tr("None"))
        none_btn.setToolTip(self.tr("Untick every catalog"))
        none_btn.clicked.connect(lambda: self.set_selected([]))
        row.addWidget(none_btn)
        lay.addLayout(row)

        inner = QWidget()
        grid = QVBoxLayout(inner)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(2)
        for cat_key, cat_label in ws.CATEGORIES:
            members = [s for s in ws.SOURCES if s.category == cat_key]
            if not members:
                continue
            # '&' in a check box label is a mnemonic: 'Galaxies & quasars' showed
            # 'Galaxies _quasars'
            gbox = QCheckBox(_src_text(cat_label).replace("&", "&&"))
            gf = gbox.font()
            gf.setBold(True)
            gbox.setFont(gf)
            gbox.setTristate(True)
            gbox.setToolTip(self.tr("Tick or untick every catalog in this group."))
            gbox.clicked.connect(lambda _c=False, k=cat_key: self._on_group_clicked(k))
            grid.addSpacing(4)
            grid.addWidget(gbox)
            self._groups[cat_key] = (gbox, [s.key for s in members])
            for s in members:
                line = QHBoxLayout()
                line.setContentsMargins(16, 0, 0, 0)
                line.setSpacing(6)
                label = _src_text(s.label) if s.label_tr else s.label
                cb = QCheckBox(label.replace("&", "&&"))
                tip = _src_text(s.desc)
                if not s.is_available():
                    cb.setEnabled(False)
                    tip += "\n\n" + self.tr("Not installed on this computer.")
                cb.setToolTip(tip + "\n" + self.tr("Source: {0}").format(s.provider_label))
                cb.toggled.connect(lambda _on, k=cat_key: self._on_box_toggled(k))
                st = QLabel("")
                st.setMinimumWidth(52)
                st.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                keep_themed(st, lambda k=s.key: self._status_sheet(k))
                line.addWidget(cb, 1)
                line.addWidget(st)
                grid.addLayout(line)
                self._boxes[s.key] = cb
                self._status[s.key] = st
        grid.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidget(inner)
        # as wide as the widest row in every language: Russian's "Variable & double
        # stars, exoplanets" group title is 295 px, and a horizontal scrollbar would
        # push the per-catalog status column out of sight
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setMinimumWidth(inner.sizeHint().width()
                               + scroll.verticalScrollBar().sizeHint().width() + 4)
        lay.addWidget(scroll, 1)

        foot = QGridLayout()
        foot.setHorizontalSpacing(6)
        rows_lbl = QLabel(self.tr("Rows per catalog:"))
        foot.addWidget(rows_lbl, 0, 0)
        self.max_rows_spin = QSpinBox()
        self.max_rows_spin.setRange(50, 100000)
        self.max_rows_spin.setSingleStep(500)
        tip = self.tr(
            "The most rows one catalog may return. Star surveys (Gaia, 2MASS, "
            "Pan-STARRS...) return their brightest stars first.")
        rows_lbl.setToolTip(tip)
        self.max_rows_spin.setToolTip(tip)
        self.max_rows_spin.setValue(int(self.settings.value(MAX_ROWS_KEY, DEFAULT_MAX_ROWS, type=int)))
        self.max_rows_spin.valueChanged.connect(
            lambda v: self.settings.setValue(MAX_ROWS_KEY, int(v)))
        foot.addWidget(self.max_rows_spin, 0, 1)
        self.count_label = QLabel("")
        soft_text(self.count_label, "font-size: 11px;")
        foot.addWidget(self.count_label, 1, 0, 1, 2)
        self.search_btn = QPushButton(self.tr("Deep Search"))
        self.search_btn.setToolTip(self.tr(
            "Search the ticked catalogs. The number beside each catalog then shows how many "
            "objects it returned; hover it for details."))
        self.search_btn.clicked.connect(self.searchRequested)
        foot.addWidget(self.search_btn, 2, 0, 1, 2)
        lay.addLayout(foot)

        keep_themed(self, self._sheet)
        # an explicit minimum overrides the layout's: never below what the rows need
        self.setMinimumWidth(max(250, lay.minimumSize().width()))
        self.set_selected(self._saved_keys())

    def _sheet(self) -> str:
        c = theme_colors()
        return (f"QFrame#wimiCatalogPanel {{ background: {c.window.name()}; "
                f"border: 1px solid {c.border.name()}; border-radius: 6px; }}")

    # ── selection ────────────────────────────────────────────────────────
    def _saved_keys(self) -> list:
        raw = self.settings.value(CATALOGS_KEY, None)
        if raw is None or raw == "":
            return list(ws.PRESETS[ws.DEFAULT_PRESET][1])
        if isinstance(raw, str):
            raw = [k for k in raw.split(",") if k]
        return [k for k in raw if ws.source(k) is not None]

    def selected_keys(self) -> list:
        return [k for k, cb in self._boxes.items() if cb.isChecked() and cb.isEnabled()]

    def set_selected(self, keys):
        keys = set(keys)
        self._applying = True
        try:
            for k, cb in self._boxes.items():
                cb.setChecked(k in keys)
        finally:
            self._applying = False
        self._after_change()

    def reset_to_factory(self):
        self.settings.remove(CATALOGS_KEY)
        self.settings.remove(MAX_ROWS_KEY)
        self.max_rows_spin.setValue(DEFAULT_MAX_ROWS)
        self.set_selected(ws.PRESETS[ws.DEFAULT_PRESET][1])

    def max_rows(self) -> int:
        return int(self.max_rows_spin.value())

    def _on_preset(self, _idx):
        key = self.preset_combo.currentData()
        if key and key in ws.PRESETS:
            self.set_selected(ws.PRESETS[key][1])

    def _on_group_clicked(self, cat_key):
        gbox, keys = self._groups[cat_key]
        avail = [k for k in keys if self._boxes[k].isEnabled()]
        on = not all(self._boxes[k].isChecked() for k in avail)
        self._applying = True
        try:
            for k in avail:
                self._boxes[k].setChecked(on)
        finally:
            self._applying = False
        self._after_change()

    def _on_box_toggled(self, _cat_key):
        if not self._applying:
            self._after_change()

    def _after_change(self):
        keys = self.selected_keys()
        self.settings.setValue(CATALOGS_KEY, ",".join(keys))
        for cat_key, (gbox, members) in self._groups.items():
            n = sum(1 for k in members if self._boxes[k].isChecked())
            gbox.blockSignals(True)
            gbox.setCheckState(Qt.CheckState.Checked if n == len(members) else
                               (Qt.CheckState.Unchecked if n == 0 else Qt.CheckState.PartiallyChecked))
            gbox.blockSignals(False)
        # which preset is this (if any)?
        match = ""
        cur = set(keys)
        for pk, (_lbl, pkeys) in ws.PRESETS.items():
            if cur == {k for k in pkeys if self._boxes.get(k) is not None and self._boxes[k].isEnabled()}:
                match = pk
                break
        i = self.preset_combo.findData(match)
        self.preset_combo.blockSignals(True)
        self.preset_combo.setCurrentIndex(max(0, i))
        self.preset_combo.blockSignals(False)
        online = sum(1 for k in keys if ws.source(k).provider != "local")
        self.count_label.setText(self.tr("{0} catalogs ticked, {1} of them online").format(len(keys), online))
        self.selectionChanged.emit()

    # ── what each source did ─────────────────────────────────────────────
    def _status_sheet(self, key) -> str:
        col = _STATE_COLOUR.get(self._state_of.get(key))
        return f"color: {col or theme_colors().soft.name()}; font-size: 11px;"

    def clear_states(self):
        self._state_of.clear()
        for k, st in self._status.items():
            st.setText("")
            st.setToolTip("")
            restyle(st, self._status_sheet(k))

    def set_state(self, key, state, n=0, secs=0.0, msg=""):
        st = self._status.get(key)
        if st is None:
            return
        text = {RUNNING: "…", OK: f"{n:,}", EMPTY: "0", FAILED: self.tr("failed"),
                TIMEOUT: self.tr("timed out"), UNAVAILABLE: self.tr("offline"),
                CANCELLED: self.tr("stopped"), SKIPPED: "—"}.get(state, state)
        st.setText(text)
        tip = {RUNNING: self.tr("Searching…"),
               OK: self.tr("{0} objects in {1:.1f} s").format(n, secs) + ("\n" + msg if msg else ""),
               EMPTY: self.tr("Nothing in this field ({0:.1f} s)").format(secs) + ("\n" + msg if msg else ""),
               FAILED: self.tr("Failed: {0}").format(msg),
               TIMEOUT: self.tr("No answer in time: {0}").format(msg),
               UNAVAILABLE: self.tr("The service is not answering: {0}").format(msg),
               CANCELLED: self.tr("Stopped"), SKIPPED: self.tr("Not installed")}.get(state, msg)
        st.setToolTip(tip)
        self._state_of[key] = state
        restyle(st, self._status_sheet(key))


def _sexa(ra, dec) -> str:
    try:
        from astropy.coordinates import Angle
        import astropy.units as u
        r = Angle(float(ra), u.deg).to_string(unit=u.hourangle, sep=":", precision=2, pad=True)
        d = Angle(float(dec), u.deg).to_string(unit=u.deg, sep=":", precision=1, alwayssign=True, pad=True)
        return f"{r}  {d}"
    except Exception:
        return f"{ra}  {dec}"


def _num(v):
    try:
        f = float(v)
        return f if math.isfinite(f) else None
    except Exception:
        return None


class ObjectDetailsPanel(QFrame):
    """The selected object: its names, what it is, and where to read more."""

    zoomRequested = pyqtSignal(dict)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("wimiDetails")
        self._obj = None
        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 8, 10, 8)
        lay.setSpacing(4)

        self.name = QLabel("")
        self.name.setWordWrap(True)
        self.name.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        f = self.name.font()
        f.setPointSizeF(f.pointSizeF() * 1.35)
        f.setBold(True)
        self.name.setFont(f)
        lay.addWidget(self.name)
        self.common = QLabel("")
        self.common.setWordWrap(True)
        soft_text(self.common)
        lay.addWidget(self.common)
        self.kind = QLabel("")
        self.kind.setWordWrap(True)
        lay.addWidget(self.kind)

        self.facts = QLabel("")
        self.facts.setWordWrap(True)
        self.facts.setTextFormat(Qt.TextFormat.RichText)
        self.facts.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        lay.addWidget(self.facts)

        self.cats_title = QLabel(self.tr("Found in"))
        soft_text(self.cats_title, "font-size: 11px;")
        lay.addWidget(self.cats_title)
        self.cats = QLabel("")
        self.cats.setWordWrap(True)
        lay.addWidget(self.cats)

        self.alias_title = QLabel(self.tr("Also known as"))
        soft_text(self.alias_title, "font-size: 11px;")
        lay.addWidget(self.alias_title)
        self.aliases = QPlainTextEdit()
        self.aliases.setReadOnly(True)
        self.aliases.setMinimumHeight(60)
        self.aliases.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)
        lay.addWidget(self.aliases, 1)

        links = QGridLayout()
        links.setHorizontalSpacing(4)
        links.setVerticalSpacing(4)
        self.btn_simbad = QPushButton("SIMBAD")
        self.btn_ned = QPushButton("NED")
        self.btn_telescopius = QPushButton("Telescopius")
        self.btn_aladin = QPushButton("Aladin")
        for b, tip in ((self.btn_simbad, self.tr("Open this object in SIMBAD")),
                       (self.btn_ned, self.tr("Open this object in NED")),
                       (self.btn_telescopius, self.tr("Open this object's page on Telescopius")),
                       (self.btn_aladin, self.tr("See the field in Aladin Lite (sky surveys)"))):
            b.setToolTip(tip)
        self.btn_simbad.clicked.connect(self._open_simbad)
        self.btn_ned.clicked.connect(self._open_ned)
        self.btn_telescopius.clicked.connect(self._open_telescopius)
        self.btn_aladin.clicked.connect(self._open_aladin)
        links.addWidget(self.btn_simbad, 0, 0)
        links.addWidget(self.btn_ned, 0, 1)
        links.addWidget(self.btn_telescopius, 1, 0)
        links.addWidget(self.btn_aladin, 1, 1)
        self.btn_copy = QPushButton(self.tr("Copy"))
        self.btn_copy.setToolTip(self.tr("Copy the name, coordinates and every identifier"))
        self.btn_copy.clicked.connect(self._copy)
        self.btn_zoom = QPushButton(self.tr("Zoom to"))
        self.btn_zoom.setToolTip(self.tr("Show this object in the middle of the view, at 1:1 zoom."))
        self.btn_zoom.clicked.connect(lambda: self._obj and self.zoomRequested.emit(self._obj))
        links.addWidget(self.btn_copy, 2, 0)
        links.addWidget(self.btn_zoom, 2, 1)
        lay.addLayout(links)

        keep_themed(self, self._sheet)
        self.setMinimumWidth(220)
        self.show_object(None)

    def _sheet(self) -> str:
        c = theme_colors()
        return (f"QFrame#wimiDetails {{ background: {c.window.name()}; "
                f"border: 1px solid {c.border.name()}; border-radius: 6px; }}")

    def show_object(self, obj):
        self._obj = obj if isinstance(obj, dict) else None
        has = self._obj is not None
        for w in (self.btn_simbad, self.btn_ned, self.btn_aladin, self.btn_copy, self.btn_zoom):
            w.setEnabled(has)
        for w in (self.cats_title, self.cats, self.alias_title, self.aliases):
            w.setVisible(has)
        if not has:
            self.name.setText(self.tr("No object selected"))
            self.common.setText(self.tr(
                "Click a marker on the image or a row of the results to see what it is. "
                "Double-click a marker to open its web page; right-click it for more."))
            self.common.setVisible(True)        # hidden by an object with no common name
            self.kind.setText("")
            self.facts.setText("")
            self.btn_telescopius.setEnabled(False)
            return
        o = self._obj
        self.name.setText(o.get("name", ""))
        self.common.setText(o.get("common_name") or "")
        self.common.setVisible(bool(o.get("common_name")))
        kt = o.get("long_type") or ""
        code = o.get("short_type") or ""
        self.kind.setText(f"{kt}  ({code})" if kt and code and code != kt else (kt or code))
        rows = []

        def add(label, value):
            if value not in (None, "", "N/A"):
                rows.append(f"<tr><td style='padding-right:8px'>{label}</td><td>{value}</td></tr>")
        mag = o.get("mag_display") or ""
        add(self.tr("Magnitude"), mag)
        if o.get("diameter_display") not in (None, "", "N/A"):
            minor = _num(o.get("minor_arcmin"))
            maj = _num(o.get("diameter"))
            size = o["diameter_display"]
            if maj and minor and minor < maj * 0.98:
                size = f"{maj:.2f}' × {minor:.2f}'"
            add(self.tr("Size"), size)
        z = _num(o.get("redshift"))
        if z is not None:
            if o.get("z_phot"):
                add(self.tr("Redshift"), self.tr("{0:.3f} (photometric)").format(z))
            else:
                add(self.tr("Redshift"), f"{z:.5f}")
        plx = _num(o.get("parallax_mas"))
        if plx is not None:
            add(self.tr("Parallax"), f"{plx:.3f} mas")
        d = _num(o.get("distance_ly"))
        if d is not None:
            if d >= 1e9:
                add(self.tr("Distance"), self.tr("{0:.2f} billion light years").format(d / 1e9))
            elif d >= 1e6:
                add(self.tr("Distance"), self.tr("{0:.1f} million light years").format(d / 1e6))
            else:
                add(self.tr("Distance"), self.tr("{0:,.0f} light years").format(d))
        add(self.tr("Spectral type"), o.get("spectral_type") or "")
        if o.get("planets"):
            add(self.tr("Planets"), o["planets"])
        sep = _num(o.get("double_sep"))
        if sep is not None:
            m2 = _num(o.get("double_mag2"))
            add(self.tr("Double star"),
                self.tr("companion {0:.1f}\" away, mag {1:.1f}").format(sep, m2) if m2 is not None
                else self.tr("companion {0:.1f}\" away").format(sep))
        add(self.tr("Discovered"), o.get("discovered") or "")
        add(self.tr("RA, Dec"), _sexa(o.get("ra"), o.get("dec")))
        self.facts.setText("<table>" + "".join(rows) + "</table>")
        cats = o.get("catalogs") or ([o.get("catalog")] if o.get("catalog") else [])
        self.cats.setText(", ".join(c for c in cats if c))
        self.aliases.setPlainText("\n".join(o.get("aliases") or []))
        self.btn_telescopius.setEnabled(self._telescopius_slug() is not None)

    # ── links ────────────────────────────────────────────────────────────
    def _names(self):
        o = self._obj or {}
        return [o.get("name", "")] + list(o.get("aliases") or [])

    def _open_simbad(self):
        from setiastro.saspro import cds_health
        o = self._obj
        if not o:
            return
        host = cds_health.simbad_web_host()
        if o.get("source") == "Simbad" or "SIMBAD" in (o.get("catalogs") or []):
            webbrowser.open(f"https://{host}/simbad/sim-basic?Ident={quote(o['name'])}&submit=SIMBAD+search")
        else:
            webbrowser.open(f"https://{host}/simbad/sim-coo?Coord={float(o['ra']):+.6f}{float(o['dec']):+.6f}"
                            "&CooFrame=ICRS&CooEpoch=2000&CooEqui=2000&Radius=10&Radius.unit=arcsec"
                            "&submit=submit+query")

    def _open_ned(self):
        o = self._obj
        if not o:
            return
        if "NED" in (o.get("catalogs") or []) or o.get("source") == "NED":
            webbrowser.open(f"https://ned.ipac.caltech.edu/byname?objname={quote(o['name'])}")
        else:
            webbrowser.open(f"https://ned.ipac.caltech.edu/conesearch?search_type=Near+Position+Search"
                            f"&coordinates={float(o['ra']):.6f}d%20{float(o['dec']):+.6f}d&radius=0.25")

    def _telescopius_slug(self):
        try:
            from setiastro.saspro.wims import _telescopius_slug
            return _telescopius_slug(*self._names())
        except Exception:
            return None

    def _open_telescopius(self):
        slug = self._telescopius_slug()
        if slug:
            webbrowser.open(f"https://telescopius.com/deep-sky-objects/{slug}")

    def _open_aladin(self):
        o = self._obj
        if not o:
            return
        size = _num(o.get("diameter"))
        fov = max(0.05, min(5.0, (size or 3.0) / 60.0 * 3.0))
        webbrowser.open(f"https://aladin.cds.unistra.fr/AladinLite/?target={float(o['ra']):.6f}%20"
                        f"{float(o['dec']):+.6f}&fov={fov:.3f}&survey=P%2FDSS2%2Fcolor")

    def _copy(self):
        o = self._obj
        if not o:
            return
        lines = [o.get("name", ""), _sexa(o.get("ra"), o.get("dec")),
                 f"{float(o['ra']):.6f} {float(o['dec']):+.6f}"] + list(o.get("aliases") or [])
        QGuiApplication.clipboard().setText("\n".join(x for x in lines if x))
