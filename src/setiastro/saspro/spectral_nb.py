# src/setiastro/saspro/spectral_nb.py
# SetiAstro Suite Pro — Narrowband filters for SPCC and SSSC
# Copyright (c) Franklin Marek (www.setiastro.com). GPLv3.
"""Narrowband and multi-band filters for SPCC and SSSC.

A narrowband filter is a FILTER curve like any other. The Narrowband dialog
builds it from an emission line and a bandwidth (the Curve Manager's bandpass
model: flat top, steep sides, exact FWHM) and saves it to the user's curve
file as NB_<LINE>_<FWHM>NM, bands joined with '+': NB_HA_7NM, or
NB_OIII_7NM+HA_7NM for a dual-band light-pollution filter. A name of that form
that no curve file holds (a preset made on another computer, the command
line) is built on the fly by the curve reader, so it always works.

The runs judge the curves, not their names, so imported narrowband curves
count as well:
- a channel whose light comes through passbands no wider than 30 nm is
  narrowband;
- with one narrowband filter per channel on a mono camera, "Equal line flux"
  makes equal emission-line energy come out equal, instead of a white star;
- a passband 15 nm or narrower on H-alpha or H-beta leaves out the hot stars
  (B-V < 0.4): their Balmer absorption is deeper than the Gaia XP spectra,
  at their resolution, show;
- SSSC stops at Stage 1: its colour terms need broadband star colours.
"""
from __future__ import annotations

import re

import numpy as np
from PyQt6.QtCore import QCoreApplication, QSettings, Qt
from PyQt6.QtWidgets import (
    QButtonGroup, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
    QGridLayout, QGroupBox, QHBoxLayout, QLabel, QMessageBox, QPushButton, QRadioButton,
    QVBoxLayout,
)

# Emission lines in nm; the Curve Manager's bandpass buttons use the same centres.
LINES = {"HA": 656.28, "HB": 486.13, "OIII": 500.68, "SII": 672.0, "NII": 658.35}
_LINE_ORDER = ("HA", "OIII", "SII", "HB", "NII")
PEAK, SHARPNESS = 0.95, 4.0     # an interference filter: flat top, steep sides
NARROW_NM = 30.0                # a passband this wide or narrower is narrowband
BALMER_NM = 15.0                # ... and this narrow on H-alpha / H-beta drops hot stars
HOT_BV, HOT_BPRP = 0.4, 0.6     # hotter than about F2
MIN_STARS_LEFT = 20             # the hot-star cut is skipped if it would leave fewer
WHITE, LINE = "white", "line"   # the two balances

_BAND_RE = re.compile(r"(HA|HB|OIII|SII|NII|\d{3,4}(?:\.\d+)?)_(\d+(?:\.\d+)?)NM")


def _tr(text: str) -> str:
    return QCoreApplication.translate("SpectralNarrowband", text)


def line_label(code: str) -> str:
    return {"HA": "Hα", "HB": "Hβ", "OIII": "O III", "SII": "S II", "NII": "N II"}.get(code, code)


# ── Names ────────────────────────────────────────────────────────────────────

def parse_name(name) -> list[tuple[float, float]] | None:
    """[(centre nm, FWHM nm), ...] for an NB_ name, else None."""
    s = re.sub(r"\s+", "", str(name or "")).upper()
    if not s.startswith("NB_"):
        return None
    bands = []
    for piece in s[3:].split("+"):
        m = _BAND_RE.fullmatch(piece)
        if m is None:
            return None
        tok, fwhm = m.group(1), float(m.group(2))
        centre = LINES.get(tok)
        if centre is None:
            centre = float(tok)
        if not (300.0 <= centre <= 1100.0 and 0.5 <= fwhm <= 200.0):
            return None
        bands.append((centre, fwhm))
    return bands or None


def name_for(bands) -> str:
    """The curve name for [(centre nm, FWHM nm), ...], bluest band first."""
    parts = []
    for centre, fwhm in sorted((float(c), float(w)) for c, w in bands):
        code = next((k for k, v in LINES.items() if abs(v - centre) < 0.05), None)
        parts.append(f"{code or f'{centre:.1f}'}_{fwhm:g}NM")
    return "NB_" + "+".join(parts)


def canonical(name) -> str | None:
    """The name as the library spells it ("nb_ha_7nm" -> "NB_HA_7NM"), or None."""
    bands = parse_name(name)
    return name_for(bands) if bands else None


def curve(name) -> tuple[np.ndarray, np.ndarray] | None:
    """(wavelength in Å, throughput) built from an NB_ name, else None."""
    bands = parse_name(name)
    if not bands:
        return None
    from setiastro.saspro.spectral_curves import bandpass_curve
    wl_nm, t = bandpass_curve([(c, w, PEAK, SHARPNESS) for c, w in bands])
    return np.asarray(wl_nm, float) * 10.0, np.asarray(t, float)


def describe(name) -> str:
    bands = parse_name(name) or []
    return " + ".join(f"{_line_of(c)} {w:g} nm" for c, w in bands)


def _line_of(centre: float) -> str:
    code = next((k for k, v in LINES.items() if abs(v - centre) < 0.05), None)
    return line_label(code) if code else f"{centre:.1f} nm"


def ensure_item(combo: QComboBox, name) -> str | None:
    """Make an NB_ name selectable in `combo` (added when missing). Returns the
    library spelling, or None when `name` is not an NB_ name."""
    canon = canonical(name)
    if canon is None:
        return None
    if combo.findText(canon) < 0:
        combo.addItem(canon)
        combo.setItemData(combo.count() - 1, _tr("Narrowband filter: {0} (built from its name)")
                          .format(describe(canon)), Qt.ItemDataRole.ToolTipRole)
    return canon


# ── What the curves say ──────────────────────────────────────────────────────

def passbands(wl_ang, t) -> list[tuple[float, float]] | None:
    """The narrow passbands (centre, FWHM in nm) that carry a curve's light,
    or None when it has broadband response (or no response)."""
    wl = np.asarray(wl_ang, float) / 10.0
    t = np.clip(np.nan_to_num(np.asarray(t, float)), 0.0, None)
    if wl.size < 3 or t.size != wl.size or float(t.max()) <= 0:
        return None
    step = float(np.median(np.diff(wl)))
    above = (t >= 0.5 * float(t.max())).astype(np.int8)
    edges = np.flatnonzero(np.diff(np.r_[0, above, 0]))
    bands, inside = [], np.zeros(wl.size, bool)
    for a, b in zip(edges[0::2], edges[1::2] - 1):
        width = float(wl[b] - wl[a]) + step
        if width > NARROW_NM:
            return None
        centre = 0.5 * float(wl[a] + wl[b])
        bands.append((centre, width))
        inside |= np.abs(wl - centre) <= width
    total = float(np.sum(t))
    if total <= 0 or float(np.sum(t[inside])) < 0.8 * total:
        return None          # most of its light comes through elsewhere: broadband
    return bands


class ChainBands:
    """The narrowband facts about an R / G / B chain (each channel's filter
    curve times the LP/Cut filters)."""

    def __init__(self, wl_ang, curves_rgb):
        self.bands = [passbands(wl_ang, t) for t in curves_rgb]
        self.narrow = any(b for b in self.bands)
        # One line per channel: equal line flux is defined.
        self.lines = None
        if all(b is not None and len(b) == 1 for b in self.bands):
            self.lines = [self._line(b[0]) for b in self.bands]
        self.balmer = any(
            w <= BALMER_NM and min(abs(c - LINES["HA"]), abs(c - LINES["HB"])) <= max(w / 2.0, 2.0)
            for b in self.bands if b for c, w in b)

    @staticmethod
    def _line(band) -> float:
        centre, width = band
        near = min(LINES.values(), key=lambda v: abs(v - centre))
        return near if abs(near - centre) <= width / 2.0 else centre

    def summary(self) -> str:
        out = []
        for ch, b in zip("RGB", self.bands):
            out.append(f"{ch} " + (" + ".join(f"{c:.1f}/{w:.0f} nm" for c, w in b) if b else "broadband"))
        return ", ".join(out)


def line_reference(wl_ang, curves_rgb, lines_nm, *, photon_weight: bool):
    """(R/G, B/G) a source of equal emission-line energy in each channel's line
    gives through the system curves: the 'white' of Equal line flux.
    photon_weight: multiply by λ/5500 Å (SSSC's curves leave it out, SPCC's
    hold it)."""
    vals = []
    for t, lam in zip(curves_rgb, lines_nm):
        v = float(np.interp(lam * 10.0, np.asarray(wl_ang, float), np.asarray(t, float)))
        if photon_weight:
            v *= lam * 10.0 / 5500.0
        vals.append(v)
    if not all(np.isfinite(v) and v > 0 for v in vals):
        return None
    return vals[0] / vals[1], vals[2] / vals[1]


def star_is_hot(st: dict) -> bool | None:
    """Hotter than about F2 (B-V < 0.4, or Gaia BP-RP < 0.6); None if unknown."""
    for b, v in (("gaia_B", "gaia_V"), ("Bmag", "Vmag")):
        try:
            bv = float(st.get(b)) - float(st.get(v))
        except (TypeError, ValueError):
            continue
        if np.isfinite(bv):
            return bv < HOT_BV
    try:
        bprp = float(st.get("gaia_bp_rp"))
    except (TypeError, ValueError):
        return None
    return bool(bprp < HOT_BPRP) if np.isfinite(bprp) else None


def drop_hot_stars(items: list, star_of) -> tuple[list, int]:
    """items without the hot stars (star_of(item) -> its star record). Left
    as they are if that would leave fewer than MIN_STARS_LEFT."""
    kept = [it for it in items if star_is_hot(star_of(it) or {}) is not True]
    if len(kept) < MIN_STARS_LEFT:
        return items, 0
    return kept, len(items) - len(kept)


# ── The windows' controls ────────────────────────────────────────────────────

def add_balance_row(dlg, form, settings_prefix: str | None, combos) -> QComboBox:
    """The 'Narrowband balance' row, shown only while the chain has one
    narrowband filter per channel on a mono camera. Saved under
    <prefix>/NBBalance."""
    cb = QComboBox()
    cb.addItem(_tr("White stars"), userData=WHITE)
    cb.addItem(_tr("Equal line flux"), userData=LINE)
    cb.setToolTip(_tr(
        "With one narrowband filter per channel:\n"
        "White stars — the white reference star comes out white (the starlight through each "
        "filter sets the balance).\n"
        "Equal line flux — the same emission-line flux through each filter gives the same signal "
        "in each channel, so the nebula's colours show its real line ratios; stars come out tinted."))
    # Built on the factory value: the window snapshots its controls for Reset
    # before load_balance() puts the saved one in.
    cb._nb_prefix = settings_prefix
    if settings_prefix:
        cb.currentIndexChanged.connect(
            lambda _i: QSettings().setValue(f"{settings_prefix}/NBBalance", cb.currentData()))
    form.addRow(_tr("Narrowband balance:"), cb)
    lbl = form.labelForField(cb)
    if lbl is not None:
        lbl.setToolTip(cb.toolTip())

    def update(*_):
        try:
            form.setRowVisible(cb, balance_applies(dlg))
        except Exception:
            pass

    for c in combos:
        c.currentTextChanged.connect(update)
    osc = getattr(dlg, "osc_chooser", None)
    if osc is not None and hasattr(osc, "changed"):
        # The R/G/B combos are refilled with their signals blocked when the
        # camera type changes, so they don't tell us.
        osc.changed.connect(update)
    dlg._nb_balance_update = update
    update()
    return cb


def load_balance(dlg) -> None:
    """The saved balance, then the row's visibility. Call after the window's
    factory snapshot and saved settings."""
    cb = getattr(dlg, "nb_balance_combo", None)
    prefix = getattr(cb, "_nb_prefix", None)
    if cb is not None and prefix:
        val = str(QSettings().value(f"{prefix}/NBBalance", WHITE) or WHITE).strip().lower()
        was = cb.blockSignals(True)
        try:
            cb.setCurrentIndex(max(0, cb.findData(val)))
        finally:
            cb.blockSignals(was)
    upd = getattr(dlg, "_nb_balance_update", None)
    if callable(upd):
        upd()


def chain_curves(dlg, names) -> tuple[np.ndarray, list] | None:
    """(wl Å, [R, G, B] filter x LP curves) for the window's chosen names."""
    from setiastro.saspro.sfcc import _read_sasp_tables
    paths = tuple(p for p in (getattr(dlg, "user_custom_path", None),
                              getattr(dlg, "sasp_data_path", None)) if p)
    r, g, b, lp1, lp2 = names
    got = _read_sasp_tables(paths, (r, g, b, lp1, lp2), "THROUGHPUT")
    if not all(n in got for n in (r, g, b)):
        return None
    wl = np.arange(3000.0, 11001.0, 2.0)

    def on(n):
        if n in (None, "", "(None)") or n not in got:
            return np.ones_like(wl)
        w, t = got[n]
        return np.interp(wl, w, t, left=0.0, right=0.0)

    lp = on(lp1) * on(lp2)
    return wl, [on(n) * lp for n in (r, g, b)]


def balance_applies(dlg) -> bool:
    """One narrowband filter per channel on a mono camera."""
    osc = getattr(dlg, "osc_chooser", None)
    if osc is not None and osc.is_osc():
        return False
    try:
        names = [dlg.r_filter_combo.currentText(), dlg.g_filter_combo.currentText(),
                 dlg.b_filter_combo.currentText(), dlg.lp_filter_combo.currentText(),
                 dlg.lp_filter_combo2.currentText()]
        cc = chain_curves(dlg, names)
        return cc is not None and ChainBands(*cc).lines is not None
    except Exception:
        return False


def balance_choice(dlg) -> str:
    cb = getattr(dlg, "nb_balance_combo", None)
    return str(cb.currentData() or WHITE) if cb is not None else WHITE


def set_balance(dlg, value) -> None:
    cb = getattr(dlg, "nb_balance_combo", None)
    if cb is not None and value:
        i = cb.findData(str(value).strip().lower())
        if i >= 0:
            cb.setCurrentIndex(i)


# ── The Narrowband dialog ────────────────────────────────────────────────────

class NarrowbandDialog(QDialog):
    """Narrowband filters from a line and a bandwidth: one per channel for a
    mono camera, or one multi-band filter (dual / tri / quad band) for the
    LP/Cut row."""

    def __init__(self, parent=None, *, osc: bool = False):
        super().__init__(parent)
        self.setWindowTitle(_tr("Narrowband Filters"))
        self.result_names: dict = {}
        v = QVBoxLayout(self)

        self.mode_mono = QRadioButton(_tr("Mono camera: one narrowband filter per channel"))
        self.mode_multi = QRadioButton(_tr("Multi-band filter (dual, tri or quad band) in the "
                                           "light path, e.g. on an OSC camera"))
        grp = QButtonGroup(self)
        grp.addButton(self.mode_mono)
        grp.addButton(self.mode_multi)
        v.addWidget(self.mode_mono)
        v.addWidget(self.mode_multi)

        # One filter per channel
        self.mono_box = QGroupBox(_tr("Filter per channel"))
        g = QGridLayout(self.mono_box)
        self.ch_line, self.ch_fwhm = {}, {}
        defaults = {"R": "SII", "G": "HA", "B": "OIII"}
        for row, ch in enumerate("RGB"):
            g.addWidget(QLabel(_tr("{0} channel:").format(ch)), row, 0)
            lc = QComboBox()
            for code in _LINE_ORDER:
                lc.addItem(f"{line_label(code)}  {LINES[code]:.1f} nm", userData=code)
            lc.setCurrentIndex(lc.findData(defaults[ch]))
            g.addWidget(lc, row, 1)
            g.addWidget(QLabel(_tr("FWHM:")), row, 2)
            g.addWidget(self._fwhm_spin(7.0), row, 3)
            self.ch_line[ch] = lc
            self.ch_fwhm[ch] = g.itemAtPosition(row, 3).widget()
        pal = QHBoxLayout()
        pal.addWidget(QLabel(_tr("Palette:")))
        for label, (r, gg, b) in ((_tr("SHO"), ("SII", "HA", "OIII")),
                                  (_tr("HOO"), ("HA", "OIII", "OIII"))):
            btn = QPushButton(label)
            btn.setToolTip(_tr("R = {0}, G = {1}, B = {2}").format(
                line_label(r), line_label(gg), line_label(b)))
            btn.clicked.connect(lambda _=False, p=(r, gg, b): self._palette(p))
            pal.addWidget(btn)
        pal.addStretch(1)
        g.addLayout(pal, 3, 0, 1, 4)
        v.addWidget(self.mono_box)

        # One multi-band filter
        self.multi_box = QGroupBox(_tr("Bands of the filter"))
        mg = QGridLayout(self.multi_box)
        self.band_chk, self.band_fwhm = {}, {}
        for row, code in enumerate(_LINE_ORDER):
            chk = QCheckBox(f"{line_label(code)}  {LINES[code]:.1f} nm")
            chk.setChecked(code in ("HA", "OIII"))
            mg.addWidget(chk, row, 0)
            mg.addWidget(QLabel(_tr("FWHM:")), row, 1)
            sp = self._fwhm_spin(7.0)
            mg.addWidget(sp, row, 2)
            self.band_chk[code], self.band_fwhm[code] = chk, sp
        mg.addWidget(QLabel(_tr("Put it in:")), len(_LINE_ORDER), 0)
        self.slot_combo = QComboBox()
        self.slot_combo.addItem(_tr("LP/Cut Filter1"), userData="lp_filter")
        self.slot_combo.addItem(_tr("LP/Cut Filter2"), userData="lp_filter2")
        mg.addWidget(self.slot_combo, len(_LINE_ORDER), 1, 1, 2)
        v.addWidget(self.multi_box)

        note = QLabel(_tr(
            "Use the bandwidth (FWHM) your filter's maker publishes. In fast optics (about f/4 "
            "and faster) the passband shifts a few nm to the blue and widens: use the maker's "
            "fast-optics figures, or add 1–2 nm to the FWHM. The filters are saved to your curve "
            "library, where the Filter / Sensor Curve Manager can edit them."))
        note.setWordWrap(True)
        from setiastro.saspro.widgets.theme_colors import soft_text
        soft_text(note)
        v.addWidget(note)

        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok
                              | QDialogButtonBox.StandardButton.Cancel)
        bb.button(QDialogButtonBox.StandardButton.Ok).setText(_tr("OK"))
        bb.button(QDialogButtonBox.StandardButton.Cancel).setText(_tr("Cancel"))
        bb.accepted.connect(self._accept)
        bb.rejected.connect(self.reject)
        v.addWidget(bb)

        self.mode_mono.toggled.connect(self._sync)
        (self.mode_multi if osc else self.mode_mono).setChecked(True)
        self._sync()

    @staticmethod
    def _fwhm_spin(value: float) -> QDoubleSpinBox:
        sp = QDoubleSpinBox()
        sp.setRange(1.0, 50.0)
        sp.setDecimals(1)
        sp.setSingleStep(0.5)
        sp.setSuffix(" nm")
        sp.setValue(value)
        sp.setToolTip(_tr("The filter's bandwidth (FWHM), as its maker publishes it."))
        return sp

    def _palette(self, codes):
        for ch, code in zip("RGB", codes):
            self.ch_line[ch].setCurrentIndex(self.ch_line[ch].findData(code))

    def _sync(self, *_):
        mono = self.mode_mono.isChecked()
        self.mono_box.setVisible(mono)
        self.multi_box.setVisible(not mono)
        self.adjustSize()

    def _accept(self):
        if self.mode_mono.isChecked():
            names = {}
            for ch in "RGB":
                code = self.ch_line[ch].currentData()
                names[ch] = name_for([(LINES[code], self.ch_fwhm[ch].value())])
            self.result_names = {"r_filter": names["R"], "g_filter": names["G"], "b_filter": names["B"]}
        else:
            bands = [(LINES[c], self.band_fwhm[c].value()) for c in _LINE_ORDER
                     if self.band_chk[c].isChecked()]
            if not bands:
                QMessageBox.warning(self, self.windowTitle(), _tr("Tick at least one band."))
                return
            self.result_names = {self.slot_combo.currentData(): name_for(bands)}
        self.accept()


def save_to_library(names) -> None:
    """Store NB_ curves in the user's curve file (replacing any of the same
    name) and tell the open windows. Names already there are rewritten: the
    same name always means the same curve."""
    from setiastro.saspro.spectral_curves import (
        notify_library_changed, save_curves, user_curves_path,
    )
    items = []
    for n in dict.fromkeys(names):
        bands = parse_name(n)
        if not bands:
            continue
        wl_ang, t = curve(n)
        items.append({"name": n, "kind": "FILTER", "wl_nm": wl_ang / 10.0, "values": t,
                      "meta": {"origin": f"Narrowband filter (modelled): {describe(n)}",
                               "category": "NB" if len(bands) == 1 else "MULTI",
                               "notes": "Made by the SPCC / SSSC Narrowband dialog from the "
                                        "line and FWHM."}})
    if items:
        save_curves(user_curves_path(), items)
        notify_library_changed()


def open_narrowband(dlg) -> None:
    """The windows' Narrowband… button: build the filters, save them, select them."""
    osc = getattr(dlg, "osc_chooser", None)
    nd = NarrowbandDialog(dlg, osc=bool(osc is not None and osc.is_osc()))
    if nd.exec() != QDialog.DialogCode.Accepted or not nd.result_names:
        return
    try:
        save_to_library(nd.result_names.values())
    except Exception as e:
        QMessageBox.warning(dlg, nd.windowTitle(),
                            _tr("Could not save the filters to your curve library:\n{0}").format(e))
        return
    attrs = {"r_filter": "r_filter_combo", "g_filter": "g_filter_combo", "b_filter": "b_filter_combo",
             "lp_filter": "lp_filter_combo", "lp_filter2": "lp_filter_combo2"}
    if osc is not None and osc.is_osc() and "r_filter" in nd.result_names:
        osc.set_choice(None, save=True)          # one filter per channel: a mono camera
    for key, name in nd.result_names.items():
        cb = getattr(dlg, attrs[key], None)
        if cb is None:
            continue
        ensure_item(cb, name)
        cb.setCurrentIndex(cb.findText(name))
    upd = getattr(dlg, "_nb_balance_update", None)
    if upd is not None:
        upd()
