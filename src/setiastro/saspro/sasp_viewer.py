# src/setiastro/saspro/sasp_viewer.py
# SetiAstro Suite Pro — SASP Viewer: a star's spectrum through an optical chain
# Copyright (c) Franklin Marek (www.setiastro.com). GPLv3.
"""The SASP Viewer, opened from SPCC and SSSC.

It shows a star from the Pickles library through an optical chain: the
chain's throughput per channel, where each channel's photons come from, and
the colours main-sequence stars come out with once the white reference is
made white. The chain is chosen as in SPCC / SSSC (mono camera + filters, or
an OSC camera from the camera list; narrowband filters by line and width), and
the window opens on the chain of the tool that opened it.

The numbers use the integrals SPCC and SSSC use: photon counts, ∫F_λ·λ·T dλ on
a 1 Å grid from 3000 to 11000 Å.
"""
from __future__ import annotations

import re

import numpy as np
from PyQt6.QtCore import QCoreApplication, Qt, QTimer
from PyQt6.QtWidgets import (
    QComboBox, QFormLayout, QGroupBox, QHBoxLayout, QLabel, QMainWindow, QPushButton,
    QVBoxLayout, QWidget,
)
from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar

NONE = "(None)"
WL = np.arange(3000.0, 11001.0, 1.0)      # Å: the grid SPCC and SSSC integrate on
PW = WL / 5500.0                           # photon weight, as theirs
NIR_ANG = 7000.0                           # "beyond 700 nm"
X_MIN_NM, X_MAX_NM = 350.0, 1050.0         # plotted range
CH_COLOURS = {"R": "#d62728", "G": "#2ca02c", "B": "#1f77b4"}

try:
    _trapz = np.trapezoid
except AttributeError:                     # numpy 1.x
    _trapz = np.trapz

_TYPES = "OBAFGKM"
_TYPE_RE = re.compile(r"^([OBAFGKM])(\d+(?:\.\d+)?)(I{1,3}|IV|V)$")
_LUM_ORDER = {"V": 0, "IV": 1, "III": 2, "II": 3, "I": 4}


def _tr(text: str) -> str:
    return QCoreApplication.translate("SaspViewer", text)


# ── Pure helpers (tested without a window) ───────────────────────────────────

def spectral_type(name) -> tuple[float, str] | None:
    """(position on O..M, luminosity class) for a Pickles name: G2V -> (42, 'V').
    O0 = 0, B0 = 10, ... M0 = 60. Two run-together digits are a range
    (B57V = B5-7, K01II = K0-1). None for galaxies and other non-stellar SEDs."""
    m = _TYPE_RE.match(str(name or "").strip().upper())
    if m is None:
        return None
    letter, digits, lum = m.groups()
    if "." in digits or len(digits) == 1 or digits == "10":
        sub = float(digits)
    else:
        sub = (int(digits[0]) + int(digits[1])) / 2.0
    return _TYPES.index(letter) * 10.0 + sub, lum


def sed_sort_key(name):
    """Main sequence O..M first, then subgiants, giants, bright giants,
    supergiants; galaxies and the rest last."""
    st = spectral_type(name)
    if st is None:
        return (9, 0.0, str(name).upper())
    idx, lum = st
    return (_LUM_ORDER.get(lum, 8), idx, str(name).upper())


def photon_counts(flux, curves) -> np.ndarray:
    """Counts per channel: ∫F_λ·T·(λ/5500) dλ. flux (n,) or (k, n)."""
    f = np.asarray(flux, float)
    return np.array([_trapz(f * (np.asarray(t, float) * PW), WL, axis=-1) for t in curves])


def effective_wavelength_nm(flux, curves) -> np.ndarray:
    """Photon-weighted mean wavelength of each channel's signal, in nm."""
    f = np.asarray(flux, float)
    out = []
    for t in curves:
        w = f * np.asarray(t, float) * PW
        s = _trapz(w, WL)
        out.append(_trapz(w * WL, WL) / s / 10.0 if s > 0 else np.nan)
    return np.array(out)


def nir_share(flux, curves, cut_ang: float = NIR_ANG) -> np.ndarray:
    """Share of each channel's photons that come from beyond cut_ang."""
    f = np.asarray(flux, float)
    far = WL > cut_ang
    out = []
    for t in curves:
        w = f * np.asarray(t, float) * PW
        s = _trapz(w, WL)
        out.append(_trapz(np.where(far, w, 0.0), WL) / s if s > 0 else np.nan)
    return np.array(out)


def calibrated_colour(star_counts, white_counts) -> tuple[float, float]:
    """(R/G, B/G) of a star once the white reference comes out white."""
    s = np.asarray(star_counts, float)
    w = np.asarray(white_counts, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return float((s[0] / s[1]) / (w[0] / w[1])), float((s[2] / s[1]) / (w[2] / w[1]))


def chain_of(dlg) -> dict:
    """The optical chain an SPCC / SSSC window has set up (the viewer's chain
    keys). Missing controls are left out."""
    out = {}
    star = getattr(dlg, "star_combo", None)
    if star is not None:
        out["white_reference"] = str(star.currentData() or star.currentText() or "")
    osc = getattr(dlg, "osc_chooser", None)
    if osc is not None:
        out["osc_camera"] = osc.camera()
    for key, attr in (("sensor", "sens_combo"), ("r_filter", "r_filter_combo"),
                      ("g_filter", "g_filter_combo"), ("b_filter", "b_filter_combo"),
                      ("lp_filter", "lp_filter_combo"), ("lp_filter2", "lp_filter_combo2")):
        cb = getattr(dlg, attr, None)
        if cb is not None:
            out[key] = cb.currentText()
    return out


# ── The window ───────────────────────────────────────────────────────────────

class SaspViewer(QMainWindow):
    """A star through an optical chain. Parentless: SPCC and SSSC keep the
    reference and set WA_DeleteOnClose."""

    def __init__(self, sasp_data_path: str, user_custom_path: str, chain: dict | None = None,
                 tool: str = "", parent=None):
        super().__init__(parent)
        from setiastro.saspro.sfcc import _force_mpl_no_tex
        _force_mpl_no_tex()
        self.setWindowTitle(self.tr("SASP Viewer — a star through your optical chain"))
        self._base = str(sasp_data_path or "")
        self._user = str(user_custom_path or "")
        self._paths = tuple(p for p in (self._user, self._base) if p)
        self._loading = False
        self._dwarfs = None             # (positions, names, fluxes on WL), read once per library
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(60)
        self._timer.timeout.connect(self._redraw)

        self._reload_lists()
        self._build_ui()

        self._lib_conn = False
        try:
            from setiastro.saspro.spectral_curves import curve_library_signals
            curve_library_signals().changed.connect(self._on_library_changed)
            self._lib_conn = True
        except Exception as e:
            print(f"[SASP Viewer] curve library hook unavailable: {e}")

        self.resize(1280, 820)
        self.set_chain(chain or {}, tool)

    # ── curve library ────────────────────────────────────────────────────
    def _reload_lists(self):
        from setiastro.saspro.sfcc import _sasp_tables
        from setiastro.saspro.spectral_osc import osc_cameras, osc_curve_names
        seds, filters, sensors = [], [], []
        for path in self._paths:
            try:
                tables = _sasp_tables(path)
            except Exception:
                continue
            own = path == self._user
            for key, t in tables.items():
                name = str(t.get("extname") or key)
                ctype = t.get("ctype", "")
                if ctype == "SED" and not own:      # SEDs from the shipped library, as SPCC
                    seds.append(name)
                elif ctype == "FILTER":
                    filters.append(name)
                elif ctype == "SENSOR":
                    sensors.append(name)
        self.cameras = osc_cameras(self._paths)
        cam_curves = osc_curve_names(self.cameras)
        self.sed_list = sorted(dict.fromkeys(seds), key=sed_sort_key)
        self.filter_list = sorted({f for f in filters if f not in cam_curves}, key=str.upper)
        self.sensor_list = sorted(set(sensors), key=str.upper)
        self._dwarfs = None

    def _curve(self, name) -> np.ndarray:
        """A filter / sensor curve on WL; (None) is flat, as in SPCC."""
        if not name or name == NONE:
            return np.ones_like(WL)
        from setiastro.saspro.sfcc import _read_sasp_tables
        got = _read_sasp_tables(self._paths, (name,), "THROUGHPUT")
        if name not in got:
            raise KeyError(name)
        wl, t = got[name]
        return np.interp(WL, wl, t, left=0.0, right=0.0)

    def _sed(self, name) -> np.ndarray:
        from setiastro.saspro.sfcc import _read_sasp_tables
        got = _read_sasp_tables(self._paths, (name,), "FLUX")
        if name not in got:
            raise KeyError(name)
        wl, f = got[name]
        return np.interp(WL, wl, f, left=0.0, right=0.0)

    def _dwarf_track(self):
        """Main-sequence stars, O to M: (positions, names, fluxes (k, n))."""
        if self._dwarfs is None:
            from setiastro.saspro.sfcc import _read_sasp_tables
            picks = {}
            for n in self.sed_list:
                st = spectral_type(n)
                if st and st[1] == "V":
                    picks.setdefault(st[0], n)
            pos = sorted(picks)
            names = [picks[p] for p in pos]
            got = _read_sasp_tables(self._paths, names, "FLUX")
            keep = [(p, n) for p, n in zip(pos, names) if n in got]
            fl = np.array([np.interp(WL, *got[n], left=0.0, right=0.0) for _p, n in keep]) \
                if keep else np.zeros((0, WL.size))
            self._dwarfs = (np.array([p for p, _n in keep]), [n for _p, n in keep], fl)
        return self._dwarfs

    def _on_library_changed(self):
        """The Curve Manager or the Narrowband dialog wrote the user file."""
        state = self.current_chain()
        self._reload_lists()
        self._loading = True
        try:
            osc = self.osc_chooser.is_osc()
            combos = [(self.lp_filter_combo, self.filter_list), (self.lp_filter_combo2, self.filter_list)]
            if not osc:
                combos += [(self.sens_combo, self.sensor_list)]
                combos += [(cb, self.filter_list) for cb in self._rgb]
            for cb, items in combos:
                self._refill(cb, [NONE] + list(items))
            self.osc_chooser.set_cameras(self.cameras)
            self._fill_stars()
        finally:
            self._loading = False
        self.set_chain(state, self._tool_key)

    @staticmethod
    def _refill(cb: QComboBox, items):
        cur = cb.currentText()
        was = cb.blockSignals(True)
        try:
            cb.clear()
            cb.addItems(items)
            i = cb.findText(cur)
            cb.setCurrentIndex(i if i >= 0 else 0)
        finally:
            cb.blockSignals(was)

    # ── UI ───────────────────────────────────────────────────────────────
    def _combo(self) -> QComboBox:
        cb = QComboBox()
        cb.setMinimumContentsLength(20)
        cb.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        return cb

    def _fill_stars(self):
        for cb in (self.star_combo, self.white_combo):
            cur = cb.currentData()
            was = cb.blockSignals(True)
            try:
                cb.clear()
                if cb is self.white_combo:
                    for key, text in (("G2V", self.tr("G2V (Solar)")), ("A0V", self.tr("Vega (A0V)"))):
                        if key in self.sed_list:
                            cb.addItem(text, userData=key)
                for n in self.sed_list:
                    if cb is self.white_combo and n in ("G2V", "A0V"):
                        continue
                    cb.addItem(n, userData=n)
                i = cb.findData(cur) if cur else -1
                if i < 0:
                    i = cb.findData("G2V")
                cb.setCurrentIndex(max(0, i))
            finally:
                cb.blockSignals(was)

    def _build_ui(self):
        from setiastro.saspro.spectral_osc import OscCameraChooser
        from setiastro.saspro.widgets.settings_scroll import SettingsScroll
        from setiastro.saspro.widgets.theme_colors import soft_text

        central = QWidget()
        self.setCentralWidget(central)
        h = QHBoxLayout(central)

        content = QWidget()
        col = QVBoxLayout(content)
        col.setContentsMargins(0, 0, 0, 0)

        star_box = QGroupBox(self.tr("Star"))
        fs = QFormLayout(star_box)
        self.star_combo = self._combo()
        self.star_combo.setToolTip(self.tr(
            "The star sent through the chain, from the Pickles library: main-sequence stars\n"
            "(V) first, O to M, then subgiants, giants and supergiants; galaxies last."))
        self.white_combo = self._combo()
        self.white_combo.setToolTip(self.tr(
            "The star that comes out white after calibration, as in SPCC and SSSC. The\n"
            "colours below are relative to it."))
        self._fill_stars()
        fs.addRow(self.tr("Star:"), self.star_combo)
        fs.addRow(self.tr("White reference:"), self.white_combo)
        col.addWidget(star_box)

        chain = QGroupBox(self.tr("Optical Chain"))
        fc = QFormLayout(chain)
        self.sens_combo = self._combo()
        self.sens_combo.addItems([NONE] + self.sensor_list)
        self.sens_combo.setToolTip(self.tr(
            "The mono camera's sensor QE, applied to every channel. (None) leaves it out, as\n"
            "SSSC does (it solves the sensor's response from the stars). With an OSC camera\n"
            "this shows 100%_QE_CURVE: the camera's curves hold the sensor."))
        self.r_filter_combo, self.g_filter_combo, self.b_filter_combo = (
            self._combo(), self._combo(), self._combo())
        self.lp_filter_combo, self.lp_filter_combo2 = self._combo(), self._combo()
        self._rgb = (self.r_filter_combo, self.g_filter_combo, self.b_filter_combo)
        for cb in self._rgb + (self.lp_filter_combo, self.lp_filter_combo2):
            cb.addItems([NONE] + self.filter_list)
        rgb_tip = self.tr("This channel's filter on a mono camera. With an OSC camera, its own\n"
                          "colour curves show here, greyed out.")
        for cb in self._rgb:
            cb.setToolTip(rgb_tip)
        for cb in (self.lp_filter_combo, self.lp_filter_combo2):
            cb.setToolTip(self.tr("Light-pollution, UV/IR-cut or multi-band filters in the light path,\n"
                                  "or (None)."))
        fc.addRow(self.tr("Sensor (QE):"), self.sens_combo)
        fc.addRow(self.tr("R Filter:"), self.r_filter_combo)
        fc.addRow(self.tr("G Filter:"), self.g_filter_combo)
        fc.addRow(self.tr("B Filter:"), self.b_filter_combo)
        fc.addRow(self.tr("LP/Cut 1:"), self.lp_filter_combo)
        fc.addRow(self.tr("LP/Cut 2:"), self.lp_filter_combo2)
        self.osc_chooser = OscCameraChooser(
            chain, self.cameras, self._rgb, sens_combo=self.sens_combo,
            filter_items=lambda: self.filter_list, sensor_items=lambda: self.sensor_list)
        self.osc_chooser.add_rows(fc, self.sens_combo)
        from setiastro.saspro.spectral_channels import install as _channel_lists
        _channel_lists(*self._rgb, lambda: self._paths,
                       lp_combos=(self.lp_filter_combo, self.lp_filter_combo2))
        for w in (self.sens_combo,) + self._rgb + (self.lp_filter_combo, self.lp_filter_combo2,
                                                   self.star_combo, self.white_combo):
            lbl = (fc.labelForField(w) or fs.labelForField(w))
            if lbl is not None:
                lbl.setToolTip(w.toolTip())
        self.nb_btn = QPushButton(self.tr("Narrowband…"))
        self.nb_btn.setToolTip(self.tr(
            "Narrowband filters from their line and bandwidth: one per channel on a mono camera\n"
            "(SHO, HOO), or a dual-, tri- or quad-band filter in the LP/Cut row."))
        self.nb_btn.clicked.connect(self._narrowband)
        fc.addRow(self.nb_btn)
        col.addWidget(chain)

        self.hint = QLabel("")
        self.hint.setWordWrap(True)
        soft_text(self.hint)
        col.addWidget(self.hint)
        col.addStretch(1)

        scroll = SettingsScroll(self)
        scroll.setMinimumWidth(340)
        scroll.setWidget(content)
        h.addWidget(scroll, 0)

        right = QVBoxLayout()
        self.figure = Figure(figsize=(9, 7))
        self.canvas = FigureCanvas(self.figure)
        right.addWidget(NavigationToolbar(self.canvas, self))
        right.addWidget(self.canvas, 1)
        self.info = QLabel("")
        self.info.setTextFormat(Qt.TextFormat.RichText)
        self.info.setWordWrap(True)
        self.info.setToolTip(self.tr(
            "Effective wavelength: the average wavelength of this channel's photons, for this star.\n"
            "Share beyond 700 nm: the share of the channel's photons that are near infrared.\n"
            "Signal relative to G: this star's raw counts, before calibration.\n"
            "After calibration: this star's colour once the white reference comes out white."))
        right.addWidget(self.info)
        h.addLayout(right, 1)

        for cb in (self.star_combo, self.white_combo, self.sens_combo) + self._rgb + (
                self.lp_filter_combo, self.lp_filter_combo2):
            cb.currentTextChanged.connect(self._schedule)
        self.osc_chooser.changed.connect(self._schedule)

    def _narrowband(self):
        from setiastro.saspro.spectral_nb import open_narrowband
        open_narrowband(self)
        self._schedule()

    # ── chain in / out ───────────────────────────────────────────────────
    def current_chain(self) -> dict:
        out = chain_of(self)          # its star_combo is the tools' white reference ...
        out["white_reference"] = str(self.white_combo.currentData() or "G2V")
        out["star"] = str(self.star_combo.currentData() or self.star_combo.currentText())
        return out                    # ... here it is the star plotted

    def _select(self, cb: QComboBox, name) -> None:
        name = str(name or "").strip() or NONE
        i = cb.findText(name)
        if i < 0:
            from setiastro.saspro.spectral_nb import ensure_item
            canon = ensure_item(cb, name)          # a narrowband name: built from it
            i = cb.findText(canon) if canon else -1
        if i >= 0:
            cb.setCurrentIndex(i)

    def set_chain(self, chain: dict, tool: str = "") -> None:
        """Show `chain` (the keys chain_of gives; "star" too). tool: "spcc",
        "sssc" or "" for the hint under the controls."""
        chain = dict(chain or {})
        self._tool_key = str(tool or "").lower()
        self._loading = True
        try:
            if chain.get("star"):
                i = self.star_combo.findData(chain["star"])
                if i >= 0:
                    self.star_combo.setCurrentIndex(i)
            wr = chain.get("white_reference")
            if wr:
                i = self.white_combo.findData(wr)
                if i < 0 and "A0V" in str(wr):
                    i = self.white_combo.findData("A0V")
                if i >= 0:
                    self.white_combo.setCurrentIndex(i)
            if "osc_camera" in chain or any(chain.get(k) for k in ("r_filter", "g_filter", "b_filter")):
                from setiastro.saspro.spectral_calibration_preset import _apply_camera
                _apply_camera(self.osc_chooser, chain, [], save=False)
            if not self.osc_chooser.is_osc():
                if "sensor" in chain:
                    self._select(self.sens_combo, chain["sensor"])
                elif self._tool_key == "sssc":
                    self._select(self.sens_combo, NONE)    # SSSC has no sensor curve
                for key, cb in zip(("r_filter", "g_filter", "b_filter"), self._rgb):
                    if key in chain:
                        self._select(cb, chain[key])
            for key, cb in (("lp_filter", self.lp_filter_combo), ("lp_filter2", self.lp_filter_combo2)):
                if key in chain:
                    self._select(cb, chain[key])
        finally:
            self._loading = False
        tool_name = {"spcc": "SPCC", "sssc": "SSSC"}.get(self._tool_key)
        hint = ""
        if tool_name:
            hint = self.tr("Opened with {0}'s optical chain. Changes here are for this plot only; "
                           "they don't change {0}.").format(tool_name)
            if self._tool_key == "sssc":
                hint += " " + self.tr("SSSC solves the sensor's response from the stars, so its "
                                      "chain has no sensor: pick yours under Sensor (QE) to see it.")
        self.hint.setText(hint)
        self.hint.setVisible(bool(hint))
        self._redraw()

    # ── compute and draw ─────────────────────────────────────────────────
    def _schedule(self, *_):
        if not self._loading:
            self._timer.start()

    def _compute(self) -> dict:
        names = self.current_chain()
        qe = self._curve(names.get("sensor"))
        lp = self._curve(names.get("lp_filter")) * self._curve(names.get("lp_filter2"))
        curves = [self._curve(names.get(k)) * qe * lp for k in ("r_filter", "g_filter", "b_filter")]
        star = self._sed(names["star"])
        white = self._sed(self.white_combo.currentData() or "G2V")
        s, w = photon_counts(star, curves), photon_counts(white, curves)
        from setiastro.saspro.spectral_nb import ChainBands
        d = {"names": names, "curves": curves, "star": star, "counts": s,
             "white_counts": w, "white": self.white_combo.currentData() or "G2V",
             "eff": effective_wavelength_nm(star, curves), "nir": nir_share(star, curves),
             "cal": calibrated_colour(s, w), "nb": ChainBands(WL, curves)}
        pos, tnames, fl = self._dwarf_track()
        if len(pos) and np.all(w > 0):
            tc = photon_counts(fl, curves)               # (3, k)
            with np.errstate(divide="ignore", invalid="ignore"):
                rg = (tc[0] / tc[1]) / (w[0] / w[1])
                bg = (tc[2] / tc[1]) / (w[2] / w[1])
            d["track"] = (pos, tnames, rg, bg)
        return d

    def _redraw(self):
        if self._loading:
            return
        try:
            d = self._compute()
        except KeyError as e:
            self.figure.clf()
            self.canvas.draw_idle()
            self.info.setText(self.tr("The curve {0} is not in your curve library.").format(e))
            return
        self._draw(d)
        self._fill_info(d)

    def _draw(self, d: dict):
        from matplotlib.transforms import blended_transform_factory
        from setiastro.saspro.spectral_nb import LINES, line_label
        self.figure.clf()
        gs = self.figure.add_gridspec(2, 1, height_ratios=[3, 2], hspace=0.38)
        ax = self.figure.add_subplot(gs[0])
        x = WL / 10.0
        vis = (x >= X_MIN_NM) & (x <= X_MAX_NM)
        star_name = d["names"]["star"]
        ph = d["star"] * PW
        peak = float(ph[vis].max()) if np.any(ph[vis] > 0) else 1.0
        ax.plot(x, ph / peak, color="0.45", lw=1.0,
                label=self.tr("{0} spectrum (photons, scaled)").format(star_name))
        resp = [ph * t for t in d["curves"]]
        top = max((float(r[vis].max()) for r in resp), default=0.0) or 1.0
        osc = self.osc_chooser.is_osc()
        for ch, t, r in zip("RGB", d["curves"], resp):
            col = CH_COLOURS[ch]
            ax.fill_between(x, 0.0, r / top, color=col, alpha=0.22, lw=0)
            ax.plot(x, t, color=col, lw=1.5,
                    label=(self.tr("{0}: camera curve × LP") if osc else
                           self.tr("{0}: filter × QE × LP")).format(ch))
        ax.fill_between([], [], color="0.5", alpha=0.25, label=self.tr("signal from this star (scaled)"))
        if d["nb"].narrow:
            tf = blended_transform_factory(ax.transData, ax.transAxes)
            for code, lam in LINES.items():
                if code == "NII":
                    continue            # 2 nm from H-alpha: one label
                ax.axvline(lam, color="0.55", lw=0.8, ls=":")
                ax.text(lam, 1.01, line_label(code), transform=tf, rotation=90,
                        ha="center", va="bottom", fontsize=7, color="0.35")
        ax.set_xlim(X_MIN_NM, X_MAX_NM)
        ax.set_ylim(0.0, 1.08)
        ax.set_xlabel(self.tr("Wavelength (nm)"))
        ax.set_ylabel(self.tr("Throughput / relative signal"))
        ax.grid(True, linestyle="--", alpha=0.3)
        ax.legend(loc="upper right", fontsize=7, ncol=2, framealpha=0.85)

        ax2 = self.figure.add_subplot(gs[1])
        tr = d.get("track")
        white = d["white"]
        if tr is not None:
            pos, _names, rg, bg = tr
            ok = np.isfinite(rg) & np.isfinite(bg) & (rg > 0) & (bg > 0)
            ax2.plot(pos[ok], rg[ok], color=CH_COLOURS["R"], marker=".", lw=1.3, label=self.tr("R / G"))
            ax2.plot(pos[ok], bg[ok], color=CH_COLOURS["B"], marker=".", lw=1.3, label=self.tr("B / G"))
            ax2.axhline(1.0, color="0.5", lw=0.8, ls="--")
            st = spectral_type(star_name)
            rg0, bg0 = d["cal"]
            if st is not None and np.isfinite(rg0) and np.isfinite(bg0) and rg0 > 0 and bg0 > 0:
                for v, ch in ((rg0, "R"), (bg0, "B")):
                    ax2.scatter([st[0]], [v], s=70, facecolors="none", edgecolors=CH_COLOURS[ch],
                                linewidths=1.6, zorder=5)
                ax2.annotate(star_name, (st[0], max(rg0, bg0)), textcoords="offset points",
                             xytext=(6, 6), fontsize=8)
            if np.any(ok):
                ax2.set_yscale("log")
                from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
                ax2.yaxis.set_major_locator(LogLocator(base=10.0, subs=(1.0, 2.0, 5.0)))
                ax2.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}"))
                ax2.yaxis.set_minor_formatter(NullFormatter())
            ticks = [(5, "O5")] + [(i * 10, f"{c}0") for i, c in enumerate(_TYPES) if i > 0]
            ax2.set_xticks([t for t, _l in ticks])
            ax2.set_xticklabels([lbl for _t, lbl in ticks])
            ax2.set_xlim(3, 68)
            ax2.legend(loc="best", fontsize=7)
        ax2.set_title(self.tr("Main-sequence star colours after calibration (white = {0})").format(white),
                      fontsize=9)
        ax2.set_xlabel(self.tr("Spectral type"))
        ax2.set_ylabel(self.tr("Relative to white"))
        ax2.grid(True, linestyle="--", alpha=0.3)
        self.figure.subplots_adjust(left=0.08, right=0.98, top=0.95, bottom=0.08)
        self.canvas.draw_idle()

    def _fill_info(self, d: dict):
        def cells(vals, fmt):
            return "".join(f"<td align='right'>{fmt(v)}</td>" for v in vals)

        def num(v, f):
            return "–" if not np.isfinite(v) else f.format(v)

        s = d["counts"]
        rel = [s[0] / s[1], 1.0, s[2] / s[1]] if s[1] > 0 else [np.nan, np.nan, np.nan]
        rg, bg = d["cal"]
        head = "".join(f"<th align='right' style='color:{CH_COLOURS[c]}'>&nbsp;&nbsp;{c}</th>" for c in "RGB")
        rows = [
            (self.tr("Effective wavelength"), cells(d["eff"], lambda v: num(v, "{:.0f} nm"))),
            (self.tr("Share beyond 700 nm"), cells(d["nir"], lambda v: num(v * 100.0, "{:.1f} %"))),
            (self.tr("Signal relative to G"), cells(rel, lambda v: num(v, "{:.3f}"))),
            (self.tr("After calibration (white = {0})").format(d["white"]),
             cells([rg, 1.0, bg], lambda v: num(v, "{:.3f}"))),
        ]
        html = [f"<table cellspacing='0' cellpadding='2'><tr><th></th>{head}</tr>"]
        html += [f"<tr><td>{lbl}&nbsp;&nbsp;</td>{c}</tr>" for lbl, c in rows]
        html.append("</table>")
        notes = []
        if d["nb"].narrow:
            notes.append(self.tr("Narrowband chain: {0}").format(d["nb"].summary()))
        if self.osc_chooser.is_osc():
            info = self.cameras.get(self.osc_chooser.camera()) or {}
            bits = [b for b in (info.get("sensor"), info.get("window")) if b]
            if bits:
                notes.append(self.tr("Camera: {0} ({1})").format(self.osc_chooser.camera(), ", ".join(bits)))
        if notes:
            html.append("<p>" + "<br>".join(notes) + "</p>")
        self.info.setText("".join(html))

    # ── close ────────────────────────────────────────────────────────────
    def closeEvent(self, event):
        self._timer.stop()
        if self._lib_conn:
            try:
                from setiastro.saspro.spectral_curves import curve_library_signals
                curve_library_signals().changed.disconnect(self._on_library_changed)
            except Exception:
                pass
            self._lib_conn = False
        super().closeEvent(event)
