# src/setiastro/saspro/equipment_profiles.py
# SetiAstro Suite Pro — equipment profiles
# Copyright (c) 2026 Franklin Marek / SetiAstro
"""Named equipment profiles (telescope + camera) shared by What's In My Sky,
the Alt/Az Field Rotation calculator and the Finder Chart.

A profile is a focal length, a pixel pitch and a sensor size in pixels; one
is active across the tools at a time. The store is a JSON list in QSettings.
On first use it is seeded from the fields Field Rotation (sensor in mm) and
the Finder Chart (sensor in px) kept separately before.
"""
from __future__ import annotations

import json
import math

from PyQt6.QtCore import QCoreApplication, QObject, QSettings, pyqtSignal
from PyQt6.QtWidgets import (
    QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout, QGridLayout,
    QHBoxLayout, QLabel, QLineEdit, QListWidget, QPushButton, QSpinBox,
    QVBoxLayout, QWidget,
)

from setiastro.saspro.widgets.guide_hint import point_at

KEY_PROFILES = "equipment/profiles"   # JSON list of profile dicts
KEY_ACTIVE = "equipment/active"       # name of the active profile

# The tools' own fields before profiles existed (read once, to seed the store).
_FR = "wims/field_rotation/"          # focal_length, pixel_pitch, sensor_w/h in mm (text)
_FC = "finder_coord/"                 # focal_mm, pixel_pitch, sensor_w/h in px


def _tr(text: str) -> str:
    return QCoreApplication.translate("EquipmentProfiles", text)


def _store(settings=None) -> QSettings:
    return settings if settings is not None else QSettings()


def _clean(d) -> dict | None:
    """A valid profile dict, or None."""
    try:
        p = {
            "name": str(d.get("name", "")).strip(),
            "focal_mm": float(d.get("focal_mm", 0)),
            "pixel_um": float(d.get("pixel_um", 0)),
            "sensor_w_px": int(d.get("sensor_w_px", 0)),
            "sensor_h_px": int(d.get("sensor_h_px", 0)),
        }
    except (TypeError, ValueError, AttributeError):
        return None
    if (not p["name"] or p["focal_mm"] <= 0 or p["pixel_um"] <= 0
            or p["sensor_w_px"] <= 0 or p["sensor_h_px"] <= 0):
        return None
    return p


def _num(s: QSettings, key: str):
    try:
        v = s.value(key, None)
        return None if v in (None, "") else float(v)
    except (TypeError, ValueError):
        return None


def _seed_from_legacy(s: QSettings) -> list:
    """Profiles from the fields Field Rotation and the Finder Chart kept
    before: one per tool that had them, one in all if they agree."""
    out = []
    fl, px = _num(s, _FR + "focal_length"), _num(s, _FR + "pixel_pitch")
    w_mm, h_mm = _num(s, _FR + "sensor_w"), _num(s, _FR + "sensor_h")
    if None not in (fl, px, w_mm, h_mm) and px > 0:
        p = _clean({"name": _tr("Field Rotation equipment"), "focal_mm": fl, "pixel_um": px,
                    "sensor_w_px": round(w_mm * 1000.0 / px), "sensor_h_px": round(h_mm * 1000.0 / px)})
        if p:
            out.append(p)
    if s.contains(_FC + "focal_mm"):
        p = _clean({"name": _tr("Finder Chart equipment"),
                    "focal_mm": _num(s, _FC + "focal_mm"), "pixel_um": _num(s, _FC + "pixel_pitch"),
                    "sensor_w_px": _num(s, _FC + "sensor_w"), "sensor_h_px": _num(s, _FC + "sensor_h")})
        if p:
            same = out and (abs(out[0]["focal_mm"] - p["focal_mm"]) < 0.5
                            and abs(out[0]["pixel_um"] - p["pixel_um"]) < 0.005
                            and abs(out[0]["sensor_w_px"] - p["sensor_w_px"]) <= 2
                            and abs(out[0]["sensor_h_px"] - p["sensor_h_px"]) <= 2)
            if not same:
                out.append(p)
    if len(out) == 1:
        out[0]["name"] = _tr("My equipment")
    return out


def load_profiles(settings=None) -> list:
    """Every saved profile. The first call ever seeds the store."""
    s = _store(settings)
    raw = s.value(KEY_PROFILES, None)
    if raw is None:
        profs = _seed_from_legacy(s)
        s.setValue(KEY_PROFILES, json.dumps(profs))   # "[]" too: seed only once
        if profs:
            s.setValue(KEY_ACTIVE, profs[0]["name"])
        return profs
    try:
        data = json.loads(str(raw))
    except (TypeError, ValueError):
        data = []
    return [p for p in (_clean(d) for d in data if isinstance(d, dict)) if p]


def save_profiles(profiles: list, settings=None) -> None:
    s = _store(settings)
    s.setValue(KEY_PROFILES, json.dumps([p for p in (_clean(d) for d in profiles) if p]))
    _hub().changed.emit()


def active_profile(settings=None) -> dict | None:
    """The active profile (the first one if none is marked), or None."""
    s = _store(settings)
    profs = load_profiles(s)
    name = str(s.value(KEY_ACTIVE, "") or "")
    for p in profs:
        if p["name"] == name:
            return p
    return profs[0] if profs else None


def set_active(name: str, settings=None) -> None:
    s = _store(settings)
    if str(s.value(KEY_ACTIVE, "") or "") != name:
        s.setValue(KEY_ACTIVE, name)
        _hub().changed.emit()


def sensor_mm(p: dict) -> tuple:
    """Sensor (width, height) in mm."""
    return p["sensor_w_px"] * p["pixel_um"] / 1000.0, p["sensor_h_px"] * p["pixel_um"] / 1000.0


def fov_deg(p: dict) -> tuple:
    """Field of view (width, height) in degrees."""
    w, h = sensor_mm(p)
    f = p["focal_mm"]
    return math.degrees(2 * math.atan(w / (2 * f))), math.degrees(2 * math.atan(h / (2 * f)))


def pixel_scale_arcsec(p: dict) -> float:
    return 206.264806 * p["pixel_um"] / p["focal_mm"]


def summary(p: dict | None) -> str:
    """'600 mm · 3.76 µm · 6248×4176 px → 2.24° × 1.50°' (numbers and units only)."""
    if not p:
        return ""
    fw, fh = fov_deg(p)
    fov = (f"{fw:.2f}° × {fh:.2f}°" if min(fw, fh) >= 1.0
           else f"{fw * 60:.1f}′ × {fh * 60:.1f}′")
    return (f"{p['focal_mm']:g} mm · {p['pixel_um']:g} µm · "
            f"{p['sensor_w_px']}×{p['sensor_h_px']} px → {fov} · {pixel_scale_arcsec(p):.2f}″/px")


class _Hub(QObject):
    """Tells every open picker that the profiles or the active one changed."""
    changed = pyqtSignal()


_HUB = None


def _hub() -> _Hub:
    global _HUB
    if _HUB is None:
        _HUB = _Hub()
    return _HUB


class EquipmentPicker(QWidget):
    """Profile combo + Edit… button, with an optional summary line under it.
    Choosing a profile makes it the active one for every tool."""
    profileChanged = pyqtSignal(object)   # the profile dict, or None

    def __init__(self, parent=None, settings=None, show_summary=True):
        super().__init__(parent)
        self._settings = settings
        self._last = None
        lay = QGridLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setHorizontalSpacing(4)
        lay.setVerticalSpacing(2)
        self.combo = QComboBox()
        self.combo.setMinimumWidth(120)
        self.combo.setToolTip(self.tr(
            "Telescope and camera used for the field of view. The choice is shared by "
            "What's In My Sky, Field Rotation and the Finder Chart."))
        self.btn_edit = QPushButton(self.tr("Edit…"))
        self.btn_edit.setToolTip(self.tr("Add, change or remove equipment profiles"))
        lay.addWidget(self.combo, 0, 0)
        lay.addWidget(self.btn_edit, 0, 1)
        lay.setColumnStretch(0, 1)
        self.lbl_summary = QLabel("")
        self.lbl_summary.setWordWrap(True)
        self.lbl_summary.setEnabled(False)      # the theme's quieter text colour
        self.lbl_summary.setVisible(show_summary)
        lay.addWidget(self.lbl_summary, 1, 0, 1, 2)
        self.combo.currentIndexChanged.connect(self._on_combo)
        self.btn_edit.clicked.connect(self._edit)
        _hub().changed.connect(self.refresh)
        self.refresh()

    def profile(self) -> dict | None:
        return active_profile(self._settings)

    def refresh(self):
        try:
            profs = load_profiles(self._settings)
            act = active_profile(self._settings)
            self.combo.blockSignals(True)
            try:
                self.combo.clear()
                if not profs:
                    self.combo.addItem(self.tr("(no equipment — click Edit…)"), None)
                for p in profs:
                    self.combo.addItem(p["name"], p["name"])
                if act is not None:
                    self.combo.setCurrentIndex(max(0, self.combo.findData(act["name"])))
            finally:
                self.combo.blockSignals(False)
            self.lbl_summary.setText(summary(act))
            self.lbl_summary.setToolTip(summary(act))
            if act != self._last:
                self._last = act
                self.profileChanged.emit(act)
        except RuntimeError:      # this picker's widgets are gone
            pass

    def _on_combo(self, _i):
        name = self.combo.currentData()
        if name:
            set_active(name, self._settings)

    def _edit(self):
        dlg = EquipmentProfilesDialog(self, self._settings)
        dlg.exec()


class EquipmentProfilesDialog(QDialog):
    """Add, change, duplicate and remove equipment profiles."""

    def __init__(self, parent=None, settings=None):
        super().__init__(parent)
        self.setWindowTitle(self.tr("Equipment Profiles"))
        self.resize(560, 320)
        self._settings = settings
        self._profiles = [dict(p) for p in load_profiles(settings)]
        act = active_profile(settings)
        self._filling = False

        root = QHBoxLayout(self)
        left = QVBoxLayout()
        self.lst = QListWidget()
        self.lst.setToolTip(self.tr("Your saved profiles. Click one to edit it; the one selected "
                                    "when you click OK becomes the active profile."))
        left.addWidget(self.lst, 1)
        row = QHBoxLayout()
        self.btn_new = QPushButton(self.tr("New"))
        self.btn_dup = QPushButton(self.tr("Duplicate"))
        self.btn_del = QPushButton(self.tr("Delete"))
        self.btn_new.setToolTip(self.tr("Add a profile with example values for you to change."))
        self.btn_dup.setToolTip(self.tr("Copy the selected profile, for example to make a version "
                                        "with a reducer."))
        self.btn_del.setToolTip(self.tr("Remove the selected profile. Nothing is saved until you "
                                        "click OK."))
        for b in (self.btn_new, self.btn_dup, self.btn_del):
            row.addWidget(b)
        left.addLayout(row)
        root.addLayout(left, 1)

        right = QVBoxLayout()
        form = QFormLayout()
        self.ed_name = QLineEdit()
        self.sp_focal = QDoubleSpinBox()
        self.sp_focal.setRange(1.0, 20000.0)
        self.sp_focal.setDecimals(1)
        self.sp_focal.setSuffix(" mm")
        self.sp_focal.setToolTip(self.tr("Effective focal length, with any reducer or barlow"))
        self.sp_pitch = QDoubleSpinBox()
        self.sp_pitch.setRange(0.5, 30.0)
        self.sp_pitch.setDecimals(2)
        self.sp_pitch.setSingleStep(0.01)
        self.sp_pitch.setSuffix(" µm")
        self.sp_w = QSpinBox()
        self.sp_w.setRange(1, 100000)
        self.sp_w.setSuffix(" px")
        self.sp_h = QSpinBox()
        self.sp_h.setRange(1, 100000)
        self.sp_h.setSuffix(" px")
        form.addRow(self.tr("Name:"), self.ed_name)
        form.addRow(self.tr("Focal length:"), self.sp_focal)
        form.addRow(self.tr("Pixel pitch:"), self.sp_pitch)
        form.addRow(self.tr("Sensor width:"), self.sp_w)
        form.addRow(self.tr("Sensor height:"), self.sp_h)
        for field, tip in (
            (self.sp_focal, self.sp_focal.toolTip()),
            (self.sp_pitch, self.tr("Size of one camera pixel, from the camera's spec sheet "
                                    "(e.g. 3.76 µm). Sets the pixel scale and, with the sensor "
                                    "size, the field of view.")),
            (self.sp_w, self.tr("Sensor width in pixels, from the spec sheet or the width of an "
                                "uncropped image from the camera.")),
            (self.sp_h, self.tr("Sensor height in pixels, from the spec sheet or the height of an "
                                "uncropped image from the camera.")),
        ):
            field.setToolTip(tip)
            lab = form.labelForField(field)
            if lab is not None:
                lab.setToolTip(tip)
        right.addLayout(form)
        self.lbl_derived = QLabel("")
        self.lbl_derived.setWordWrap(True)
        self.lbl_derived.setEnabled(False)
        right.addWidget(self.lbl_derived)
        right.addStretch(1)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        bb.button(QDialogButtonBox.StandardButton.Ok).setText(self.tr("OK"))
        bb.button(QDialogButtonBox.StandardButton.Cancel).setText(self.tr("Cancel"))
        bb.accepted.connect(self._accept)
        bb.rejected.connect(self.reject)
        right.addWidget(bb)
        root.addLayout(right, 2)

        self.lst.currentRowChanged.connect(self._show_row)
        self.btn_new.clicked.connect(self._new)
        self.btn_dup.clicked.connect(self._duplicate)
        self.btn_del.clicked.connect(self._delete)
        self.ed_name.textEdited.connect(self._edited)
        for sp in (self.sp_focal, self.sp_pitch, self.sp_w, self.sp_h):
            sp.valueChanged.connect(self._edited)

        self._rebuild_list()
        names = [p["name"] for p in self._profiles]
        if act and act["name"] in names:
            self.lst.setCurrentRow(names.index(act["name"]))
        elif names:
            self.lst.setCurrentRow(0)
        if not self._profiles:
            self._new()
        self._sync_enabled()

    def _rebuild_list(self):
        r = self.lst.currentRow()
        self.lst.blockSignals(True)
        try:
            self.lst.clear()
            for p in self._profiles:
                self.lst.addItem(p["name"])
            if self._profiles:
                self.lst.setCurrentRow(min(max(r, 0), len(self._profiles) - 1))
        finally:
            self.lst.blockSignals(False)
        self._show_row(self.lst.currentRow())

    def _sync_enabled(self):
        has = 0 <= self.lst.currentRow() < len(self._profiles)
        for w in (self.ed_name, self.sp_focal, self.sp_pitch, self.sp_w, self.sp_h,
                  self.btn_dup, self.btn_del):
            w.setEnabled(has)

    def _show_row(self, r):
        self._sync_enabled()
        if not (0 <= r < len(self._profiles)):
            self.lbl_derived.setText("")
            return
        p = self._profiles[r]
        self._filling = True
        try:
            self.ed_name.setText(p["name"])
            self.sp_focal.setValue(p["focal_mm"])
            self.sp_pitch.setValue(p["pixel_um"])
            self.sp_w.setValue(p["sensor_w_px"])
            self.sp_h.setValue(p["sensor_h_px"])
        finally:
            self._filling = False
        self._derived(p)

    def _derived(self, p):
        w, h = sensor_mm(p)
        self.lbl_derived.setText(self.tr("Sensor {0:.1f} × {1:.1f} mm").format(w, h)
                                 + "\n" + summary(p))

    def _edited(self, *_):
        r = self.lst.currentRow()
        if self._filling or not (0 <= r < len(self._profiles)):
            return
        p = self._profiles[r]
        p.update(name=self.ed_name.text().strip(), focal_mm=self.sp_focal.value(),
                 pixel_um=self.sp_pitch.value(), sensor_w_px=self.sp_w.value(),
                 sensor_h_px=self.sp_h.value())
        item = self.lst.item(r)
        if item is not None:
            item.setText(p["name"])
        self._derived(p)

    def _unique(self, base: str) -> str:
        names = {p["name"] for p in self._profiles}
        if base not in names:
            return base
        n = 2
        while f"{base} {n}" in names:
            n += 1
        return f"{base} {n}"

    def _new(self):
        # A common full-frame-ish starting point; every value is the user's to set.
        self._profiles.append({"name": self._unique(self.tr("New equipment")), "focal_mm": 500.0,
                               "pixel_um": 3.76, "sensor_w_px": 6248, "sensor_h_px": 4176})
        self._rebuild_list()
        self.lst.setCurrentRow(len(self._profiles) - 1)
        self.ed_name.setFocus()
        self.ed_name.selectAll()

    def _duplicate(self):
        r = self.lst.currentRow()
        if not (0 <= r < len(self._profiles)):
            return
        p = dict(self._profiles[r])
        p["name"] = self._unique(p["name"])
        self._profiles.insert(r + 1, p)
        self._rebuild_list()
        self.lst.setCurrentRow(r + 1)

    def _delete(self):
        r = self.lst.currentRow()
        if not (0 <= r < len(self._profiles)):
            return
        del self._profiles[r]
        self._rebuild_list()
        self._sync_enabled()

    def _accept(self):
        names = [p["name"] for p in self._profiles]
        if any(not n for n in names):
            self.lst.setCurrentRow(names.index(""))
            point_at(self.ed_name, self.tr("Every profile needs a name. Type one for this profile here."))
            return
        if len(set(names)) != len(names):
            dup = next(i for i, n in enumerate(names) if n in names[:i])
            self.lst.setCurrentRow(dup)
            point_at(self.ed_name, self.tr("Another profile already has this name. "
                                           "Type a different one here."))
            return
        save_profiles(self._profiles, self._settings)
        r = self.lst.currentRow()
        if 0 <= r < len(self._profiles):
            set_active(self._profiles[r]["name"], self._settings)
        self.accept()


__all__ = ["load_profiles", "save_profiles", "active_profile", "set_active", "sensor_mm",
           "fov_deg", "pixel_scale_arcsec", "summary", "EquipmentPicker", "EquipmentProfilesDialog"]
