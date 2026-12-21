# src/setiastro/saspro/spectral_osc.py
# SetiAstro Suite Pro — One-shot-colour (OSC) cameras for SPCC and SSSC
# Copyright (c) Franklin Marek (www.setiastro.com). GPLv3.
"""One-shot-colour (OSC) cameras for SPCC and SSSC.

An OSC camera's R, G and B responses (sensor QE x its Bayer filters x the
camera's own window) are three FILTER curves in the curve files, read by name
like any other. An OSCINDEX table lists the cameras: one row per camera, with
the names of its three curves. Many cameras share a sensor and so share one
set of curves (IMX571: ASI2600MC, QHY268C, Poseidon-C ...).

In the SPCC and SSSC windows the user picks "Mono camera + filters" or
"One-shot colour (OSC) camera". With an OSC camera the R, G and B rows show
that camera's curves, greyed out, and SPCC's sensor row shows the flat
100%_QE_CURVE (the camera curves already hold the sensor). Everything after
that (the run, presets, the session history) reads those rows as before.

The cameras' curves are left out of the R/G/B and LP/Cut lists of a mono
chain: there they would bury the filters among hundreds of camera curves.
"""
from __future__ import annotations

import os
import re

from PyQt6.QtCore import QObject, QSettings, Qt, pyqtSignal
from PyQt6.QtWidgets import QComboBox, QCompleter, QFormLayout, QLabel

INDEX_CTYPE = "OSCINDEX"
MONO, OSC = "mono", "osc"
FLAT_SENSOR = "100%_QE_CURVE"
NONE = "(None)"

_INDEX_CACHE: dict = {}          # path -> ((mtime_ns, size), {camera: info})


def _read_index(path: str) -> dict:
    """{camera: {"R", "G", "B", "sensor", "window", "source"}} from the
    OSCINDEX tables of one curve file; {} when it has none."""
    try:
        st = os.stat(path)
    except OSError:
        return {}
    stamp = (st.st_mtime_ns, st.st_size)
    hit = _INDEX_CACHE.get(path)
    if hit is not None and hit[0] == stamp:
        return hit[1]
    from astropy.io import fits
    cams: dict = {}
    try:
        with fits.open(path, mode="readonly", memmap=False) as hdul:
            for hdu in hdul:
                if not isinstance(hdu, fits.BinTableHDU):
                    continue
                if str(hdu.header.get("CTYPE", "")).upper() != INDEX_CTYPE:
                    continue
                cols = {c.upper(): c for c in hdu.columns.names}
                if not all(k in cols for k in ("CAMERA", "R", "G", "B")):
                    continue
                for row in hdu.data:
                    name = str(row[cols["CAMERA"]]).strip()
                    if not name or name in cams:
                        continue
                    info = {ch: str(row[cols[ch]]).strip() for ch in ("R", "G", "B")}
                    for k in ("SENSOR", "WINDOW", "SOURCE"):
                        info[k.lower()] = str(row[cols[k]]).strip() if k in cols else ""
                    cams[name] = info
    except Exception as ex:
        print(f"[OSC cameras] could not read {path}: {ex}")
        cams = {}
    _INDEX_CACHE[path] = (stamp, cams)
    return cams


def osc_cameras(paths) -> dict:
    """Every OSC camera in the curve files, sorted by name. The first file
    that names a camera wins, so pass the user's own file first."""
    out: dict = {}
    for p in paths:
        if not p:
            continue
        for name, info in _read_index(str(p)).items():
            out.setdefault(name, info)
    return dict(sorted(out.items(), key=lambda kv: kv[0].lower()))


def osc_curve_names(cameras: dict) -> set:
    """The curve names the cameras use: left out of a mono chain's lists."""
    return {info[ch] for info in cameras.values() for ch in ("R", "G", "B") if info.get(ch)}


def is_flat_sensor(name) -> bool:
    """No sensor QE: (None), the flat 100% curve, or not given."""
    return str(name or "").strip() in ("", NONE, FLAT_SENSOR)


# Sensor curves taken out of the library, and the OSC camera that replaces
# each: saved settings and presets naming one move to that camera.
RETIRED_SENSORS = {
    # A hand-drawn composite, not a published curve; the Seestar rows hold the
    # IMX462 colour curves.
    "IMX462_SEESTAR": "ZWO Seestar S50 (UV/IR-cut filter)",
}


def camera_for_retired_sensor(cameras: dict, sensor) -> str | None:
    """The camera that replaces a sensor curve no longer in the library."""
    name = RETIRED_SENSORS.get(str(sensor or "").strip().upper())
    return name if name and name in (cameras or {}) else None


def camera_for_curves(cameras: dict, r, g, b) -> str | None:
    """The camera whose three curves are exactly (r, g, b), else None. Settings
    and presets from before the camera list named the curves themselves."""
    want = (str(r or ""), str(g or ""), str(b or ""))
    if NONE in want or "" in want:
        return None
    for name, info in cameras.items():
        if (info["R"], info["G"], info["B"]) == want:
            return name
    return None


def _norm(s) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(s or "").lower())


def match_camera(cameras: dict, text) -> str | None:
    """A camera by name, forgiving case, spaces and punctuation ("asi533mc pro",
    "Seestar S50"). A unique partial match counts too; an ambiguous one is None."""
    t = str(text or "").strip()
    t = re.sub(r"\s*\[[^\]]*\]\s*$", "", t)    # a line copied from --list-curves: "Name   [IMX571]"
    if not t:
        return None
    if t in cameras:
        return t
    nt = _norm(t)
    exact = [n for n in cameras if _norm(n) == nt]
    if len(exact) == 1:
        return exact[0]
    part = [n for n in cameras if nt and nt in _norm(n)]
    return part[0] if len(part) == 1 else None


def camera_tooltip(info: dict) -> str:
    bits = []
    if info.get("sensor"):
        bits.append(f"Sensor: {info['sensor']}")
    if info.get("window"):
        bits.append(f"Front window: {info['window']}")
    if info.get("source"):
        bits.append(f"Curves: {info['source']}")
    bits.append(f"R / G / B curves: {info['R']}, {info['G']}, {info['B']}")
    return "\n".join(bits)


class OscCameraChooser(QObject):
    """The camera rows of an SPCC / SSSC optical chain.

    Two combos: the camera type (mono + filters, or OSC) and the OSC camera.
    With OSC, the R/G/B combos (and SPCC's sensor combo) are filled with the
    camera's curves and greyed out; back on mono they get the filter list and
    the choices they had. Their signals are blocked while they are refilled,
    so the windows' saved R/G/B/sensor settings keep the mono chain.

    settings_prefix ("SFCC" / "SSSC"): the choice is saved under
    <prefix>/CameraType and <prefix>/OscCamera. None: not saved (the preset
    editor; a headless run passes save=False).
    """
    changed = pyqtSignal()

    def __init__(self, parent, cameras: dict, rgb_combos, *, sens_combo=None,
                 filter_items=None, sensor_items=None, settings_prefix: str | None = None):
        super().__init__(parent)
        self._cams = dict(cameras or {})
        self._rgb = tuple(rgb_combos)
        self._sens = sens_combo
        self._filter_items = filter_items or (lambda: [])
        self._sensor_items = sensor_items or (lambda: [])
        self._prefix = settings_prefix
        self._mode = MONO
        self._mono = None                 # the mono chain's choices while OSC shows
        self._loading = False

        tr = self.tr
        self.type_combo = QComboBox(parent)
        self.type_combo.addItem(tr("Mono camera + filters"), MONO)
        self.type_combo.addItem(tr("One-shot colour (OSC) camera"), OSC)
        self.type_combo.setToolTip(tr(
            "Mono camera + filters: pick your sensor and your R, G and B filters below.\n"
            "One-shot colour (OSC) camera: pick the camera, and its own colour curves are used\n"
            "for R, G and B (sensor and Bayer filters together). DSLRs and smart telescopes\n"
            "are in the OSC camera list."))

        self.cam_combo = QComboBox(parent)
        self.cam_combo.setEditable(True)
        self.cam_combo.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.cam_combo.setMinimumContentsLength(22)
        self.cam_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        comp = self.cam_combo.completer()
        if comp is not None:
            comp.setFilterMode(Qt.MatchFlag.MatchContains)
            comp.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
            comp.setCompletionMode(QCompleter.CompletionMode.PopupCompletion)
        le = self.cam_combo.lineEdit()
        if le is not None:
            le.setPlaceholderText(tr("Type to search, e.g. 533 or Seestar"))
            le.editingFinished.connect(self._typed)
        self.cam_combo.setToolTip(tr(
            "Your one-shot colour camera, DSLR or smart telescope. Type part of its name to\n"
            "search. Cameras with the same sensor share its curves; the tooltip of each\n"
            "entry names the sensor and where its curves came from."))
        self._fill_cameras()

        self.type_combo.currentIndexChanged.connect(self._type_changed)
        self.cam_combo.currentIndexChanged.connect(self._camera_changed)
        self._sync_enabled()

    # ── layout ───────────────────────────────────────────────────────────
    def add_rows(self, form: QFormLayout, before) -> None:
        """Insert the two rows above the row holding `before`."""
        row, _role = form.getWidgetPosition(before)
        if row < 0:
            row = form.rowCount()
        form.insertRow(row, self.tr("Camera:"), self.type_combo)
        form.insertRow(row + 1, self.tr("OSC camera:"), self.cam_combo)
        for w in (self.type_combo, self.cam_combo):
            lbl = form.labelForField(w)
            if lbl is not None and isinstance(lbl, QLabel):
                lbl.setToolTip(w.toolTip())

    # ── state ────────────────────────────────────────────────────────────
    def is_osc(self) -> bool:
        return self._mode == OSC

    def camera(self) -> str:
        return self.cam_combo.currentText().strip() if self._mode == OSC else ""

    def cameras(self) -> dict:
        return self._cams

    def match(self, text) -> str | None:
        return match_camera(self._cams, text)

    def camera_for(self, r, g, b) -> str | None:
        """The camera an older chain meant by naming its three curves."""
        return camera_for_curves(self._cams, r, g, b)

    def camera_for_sensor(self, sensor) -> str | None:
        """The camera that replaces a retired sensor curve (IMX462_SEESTAR)."""
        return camera_for_retired_sensor(self._cams, sensor)

    def set_cameras(self, cameras: dict) -> None:
        """New camera list (the curve library changed); keeps the choice."""
        cur = self.cam_combo.currentText()
        self._cams = dict(cameras or {})
        was = self.cam_combo.blockSignals(True)
        try:
            self._fill_cameras()
            i = self.cam_combo.findText(cur)
            self.cam_combo.setCurrentIndex(i if i >= 0 else 0)
        finally:
            self.cam_combo.blockSignals(was)
        if self._mode == OSC and not self._cams:
            self._switch(MONO)
        self.reapply()

    def set_choice(self, camera: str | None, *, save: bool = True) -> bool:
        """Camera name: OSC with that camera. None or "": mono. False when the
        camera is not in the list (nothing changes)."""
        name = self.match(camera) if camera else None
        if camera and name is None:
            return False
        was = self._loading
        self._loading = not save
        try:
            was_t = self.type_combo.blockSignals(True)
            was_c = self.cam_combo.blockSignals(True)
            try:
                if name:
                    self.cam_combo.setCurrentIndex(self.cam_combo.findText(name))
                self.type_combo.setCurrentIndex(self.type_combo.findData(OSC if name else MONO))
            finally:
                self.type_combo.blockSignals(was_t)
                self.cam_combo.blockSignals(was_c)
            self._switch(OSC if name else MONO)
        finally:
            self._loading = was
        return True

    def load_saved(self) -> None:
        """The saved choice. Settings from before the camera list held the
        camera's three curves as R, G and B: those switch to that camera."""
        if not self._prefix:
            return
        s = QSettings()
        mode = str(s.value(f"{self._prefix}/CameraType", "") or "")
        cam = str(s.value(f"{self._prefix}/OscCamera", "") or "")
        if mode != OSC:
            # A mono chain whose sensor curve was retired cannot run as saved.
            sensor = s.value(f"{self._prefix}/Sensor", "")
            gone = self.camera_for_sensor(sensor)
            if gone:
                print(f"[OSC cameras] The sensor curve {sensor} is no longer in the "
                      f"curve library: using the camera {gone}.")
                mode, cam = OSC, gone
        if not mode:
            old = self.camera_for(s.value(f"{self._prefix}/RFilter", ""),
                                  s.value(f"{self._prefix}/GFilter", ""),
                                  s.value(f"{self._prefix}/BFilter", ""))
            if old:
                # The camera's curves hold its sensor QE; a QE curve chosen with
                # them counted the sensor twice, and is dropped with the move.
                mode, cam = OSC, old
        if mode == OSC and self.match(cam):
            self.set_choice(cam, save=True)

    def reapply(self) -> None:
        """Show the OSC camera's curves again after the window refilled its
        combos (the curve library changed)."""
        if self._mode == OSC:
            self._show_osc()
        self._sync_enabled()

    # ── internals ────────────────────────────────────────────────────────
    def _fill_cameras(self):
        self.cam_combo.clear()
        for name, info in self._cams.items():
            self.cam_combo.addItem(name)
            self.cam_combo.setItemData(self.cam_combo.count() - 1, camera_tooltip(info),
                                       Qt.ItemDataRole.ToolTipRole)

    def _typed(self):
        """A typed name: the camera it matches, else back to the current one."""
        le = self.cam_combo.lineEdit()
        text = le.text() if le is not None else ""
        hit = self.match(text)
        i = self.cam_combo.findText(hit) if hit else -1
        if i >= 0 and i != self.cam_combo.currentIndex():
            self.cam_combo.setCurrentIndex(i)
        elif le is not None and self.cam_combo.currentIndex() >= 0:
            le.setText(self.cam_combo.itemText(self.cam_combo.currentIndex()))

    def _type_changed(self, _i):
        self._switch(self.type_combo.currentData() or MONO)

    def _camera_changed(self, _i):
        if self._mode == OSC:
            self._show_osc()
        self._save()
        self.changed.emit()

    def _switch(self, mode: str):
        if mode == OSC and not self._cams:
            mode = MONO
        was = self._mode
        if mode == OSC and was != OSC:
            self._mono = {"rgb": [cb.currentText() for cb in self._rgb],
                          "sensor": self._sens.currentText() if self._sens is not None else None}
        self._mode = mode
        if mode == OSC:
            self._show_osc()
        elif was == OSC:
            # Already mono: the combos hold the mono chain (a preset's "mono"
            # must not refill them from saved settings the editor doesn't have).
            self._show_mono()
        self._sync_enabled()
        self._save()
        self.changed.emit()

    def _show_osc(self):
        info = self._cams.get(self.cam_combo.currentText().strip())
        if info is None:
            return
        for cb, ch in zip(self._rgb, ("R", "G", "B")):
            self._refill(cb, [info[ch]], info[ch])
        if self._sens is not None:
            items = list(self._sensor_items())
            self._refill(self._sens, [FLAT_SENSOR] if FLAT_SENSOR not in items else [NONE] + items,
                         FLAT_SENSOR)

    def _show_mono(self):
        mono = self._mono or {}
        prev = mono.get("rgb") or [None, None, None]
        if not mono and self._prefix:
            s = QSettings()
            prev = [s.value(f"{self._prefix}/{k}Filter", NONE) for k in ("R", "G", "B")]
        # Signals stay on here, so the window saves the mono chain again
        # (unless a headless run has blocked them; that is left as it is).
        items = [NONE] + list(self._filter_items())
        from setiastro.saspro.spectral_nb import canonical
        for cb, p in zip(self._rgb, prev):
            # A name the library lacks stays when it was showing before (a
            # preset from another computer) or is a narrowband name, which is
            # built from the name.
            keep = bool(p) and p not in items and (bool(mono) or canonical(p) is not None)
            self._refill(cb, items + ([p] if keep else []),
                         p if (p in items or keep) else NONE, quiet=False)
        if self._sens is not None:
            sp = mono.get("sensor")
            if sp is None and self._prefix:
                sp = QSettings().value(f"{self._prefix}/Sensor", NONE)
            sitems = [NONE] + list(self._sensor_items())
            self._refill(self._sens, sitems, sp if sp in sitems else NONE, quiet=False)
        self._mono = None

    @staticmethod
    def _refill(cb: QComboBox, items, current, *, quiet: bool = True):
        """quiet: no signals (the camera's curves must not be saved as the
        window's mono filters). The previous blocked state is put back."""
        was = cb.blockSignals(True) if quiet else None
        try:
            cb.clear()
            cb.addItems(items)
            i = cb.findText(current)
            cb.setCurrentIndex(i if i >= 0 else 0)
        finally:
            if quiet:
                cb.blockSignals(was)

    def _sync_enabled(self):
        osc = self._mode == OSC
        self.cam_combo.setEnabled(osc)
        for cb in self._rgb:
            cb.setEnabled(not osc)
        if self._sens is not None:
            self._sens.setEnabled(not osc)

    def _save(self):
        if not self._prefix or self._loading:
            return
        s = QSettings()
        s.setValue(f"{self._prefix}/CameraType", self._mode)
        cam = self.cam_combo.currentText().strip()
        if cam:
            s.setValue(f"{self._prefix}/OscCamera", cam)
