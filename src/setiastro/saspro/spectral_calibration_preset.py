# saspro/spectral_calibration_preset.py — headless SPCC (SFCC) and SSSC
# SetiAstro Suite Pro  ·  Franklin Marek  ·  www.setiastro.com
# -----------------------------------------------------------------------------
# The preset half of sfcc.py and sssc.py: run either colour calibration with no
# window (a Function Bundle step, a shortcut dropped on an image, or
# ctx.run_command('sfcc' | 'sssc', {...})), open the window seeded from a
# preset, and the small preset editor both use.
#
# HOW A HEADLESS RUN WORKS
# A hidden SFCCDialog / SSSCDialog does the work, so the star fetch, photometry
# and colour maths are the windows' own; NBExtract's batch does the same. Its
# doc manager is a shim whose active document is the run's target. Where the
# window would show a message, the run stops with that text instead
# (sfcc._HeadlessMessageBox).
#
# WHAT A PRESET HOLDS
# Every key is optional. A missing key takes the value saved by the window, so
# an empty preset means "calibrate with my current SPCC / SSSC settings". The
# windows' grips and the preset editor write every key, so a shortcut or bundle
# step made from them does the same thing after the window's settings change.
# A run never changes the window's saved settings: the preset goes onto the
# hidden window with its signals blocked (each control saves itself on change).
#
# PLATE SOLVING
# An unsolved image is solved first, without asking, as SRGC does: running the
# step is the instruction, and refusing every unsolved file in a bundle would
# only make the step useless.
# -----------------------------------------------------------------------------
from __future__ import annotations

import os
import sys

from PyQt6.QtCore import QCoreApplication, QSettings, QStandardPaths, Qt
from PyQt6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFormLayout, QGroupBox,
    QHBoxLayout, QLabel, QLineEdit, QProgressBar, QPushButton, QSpinBox, QVBoxLayout, QWidget,
)

NONE = "(None)"
TITLES = {"sfcc": "SPCC", "sssc": "SSSC"}

_FILTER_KEYS = ("r_filter", "g_filter", "b_filter", "lp_filter", "lp_filter2")
_COMBO_ATTR = {
    "sensor": "sens_combo",
    "r_filter": "r_filter_combo", "g_filter": "g_filter_combo",
    "b_filter": "b_filter_combo", "lp_filter": "lp_filter_combo",
    "lp_filter2": "lp_filter_combo2",
}

# The windows' own QSettings keys (sfcc.load_settings, sssc._SK_*), read here
# without importing either module: the preset editor opens from a right-click
# and must not wait on sssc's imports.
_SAVED_KEYS = {
    "sfcc": {
        "white_reference": "SFCC/WhiteReference", "sensor": "SFCC/Sensor",
        "r_filter": "SFCC/RFilter", "g_filter": "SFCC/GFilter", "b_filter": "SFCC/BFilter",
        "lp_filter": "SFCC/LPFilter", "lp_filter2": "SFCC/LPFilter2",
        "sep_sigma": "SFCC/SEPThreshold", "auto_sigma": "SFCC/AutoSigma",
        "nb_balance": "SFCC/NBBalance",
    },
    "sssc": {
        "white_reference": "SSSC/WhiteReference",
        "r_filter": "SSSC/RFilter", "g_filter": "SSSC/GFilter", "b_filter": "SSSC/BFilter",
        "lp_filter": "SSSC/LPFilter", "lp_filter2": "SSSC/LPFilter2",
        "sep_sigma": "SSSC/SEPThreshold", "auto_sigma": "SSSC/AutoSigma",
        "n_ctrl": "SSSC/NCtrlPoints", "max_stars": "SSSC/MaxStars",
        "camera_label": "SSSC/CameraLabel", "nb_balance": "SSSC/NBBalance",
    },
}
_DEFAULTS = {
    "sfcc": {"white_reference": "G2V", "sep_sigma": 5, "auto_sigma": True, "neutralize": True,
             "nb_balance": "white"},
    "sssc": {"white_reference": "G2V", "sep_sigma": 15, "auto_sigma": True, "neutralize": True,
             "n_ctrl": 8, "max_stars": 500, "camera_label": "", "nb_balance": "white"},
}
# SSSC saves the white reference's display text, SFCC its SED key.
_WHITE_TEXT_TO_KEY = {"G2V (Solar)": "G2V", "Vega (A0V)": "A0V"}


def _tr(text: str) -> str:
    return QCoreApplication.translate("SpectralCalibrationPreset", text)


def _cid(command_id: str) -> str:
    cid = str(command_id or "").strip().lower()
    if cid not in TITLES:
        raise ValueError(f"not a spectral calibration command: {command_id!r}")
    return cid


# ── Settings <-> window ──────────────────────────────────────────────────────

def dialog_settings(dlg, command_id: str) -> dict:
    """Every setting a preset can hold, read from an SFCC / SSSC window."""
    cid = _cid(command_id)
    out = {"white_reference": str(dlg.star_combo.currentData() or "")}
    chooser = getattr(dlg, "osc_chooser", None)
    out["osc_camera"] = chooser.camera() if chooser is not None else ""
    if cid == "sfcc":
        out["sensor"] = dlg.sens_combo.currentText()
    for k in _FILTER_KEYS:
        out[k] = getattr(dlg, _COMBO_ATTR[k]).currentText()
    out["neutralize"] = bool(dlg.neutralize_chk.isChecked())
    out["auto_sigma"] = bool(dlg.auto_sigma_chk.isChecked())
    out["sep_sigma"] = int(dlg.sep_thr_spin.value())
    from setiastro.saspro.spectral_nb import balance_choice
    out["nb_balance"] = balance_choice(dlg)
    if cid == "sssc":
        out["camera_label"] = dlg.camera_label_edit.text().strip()
        out["n_ctrl"] = int(dlg.nctrl_spin.value())
        out["max_stars"] = int(dlg.max_stars_spin.value())
    return out


def apply_preset_to_dialog(dlg, command_id: str, preset: dict | None, *,
                           keep_saved_settings: bool) -> list:
    """Set the window's controls from the keys `preset` has. Returns the curve
    or SED names it named that the window does not have ("key: name").

    keep_saved_settings: block the controls' signals, so nothing is written to
    the window's saved settings (a headless run). The live window passes False
    and keeps what the shortcut set, as every other tool's window does.
    """
    cid = _cid(command_id)
    p = dict(preset or {})
    missing = []
    widgets = [dlg.star_combo, dlg.neutralize_chk, dlg.auto_sigma_chk, dlg.sep_thr_spin]
    widgets += [getattr(dlg, _COMBO_ATTR[k]) for k in _FILTER_KEYS]
    if cid == "sfcc":
        widgets.append(dlg.sens_combo)
    else:
        widgets += [dlg.camera_label_edit, dlg.nctrl_spin, dlg.max_stars_spin]
    if getattr(dlg, "nb_balance_combo", None) is not None:
        widgets.append(dlg.nb_balance_combo)
    blocked = [(w, w.blockSignals(True)) for w in widgets] if keep_saved_settings else []
    try:
        ref = p.get("white_reference")
        if ref:
            ref = _WHITE_TEXT_TO_KEY.get(str(ref), str(ref))
            i = dlg.star_combo.findData(ref)
            if i < 0:
                i = dlg.star_combo.findText(ref)
            if i < 0:
                missing.append(f"white_reference: {ref}")
            else:
                dlg.star_combo.setCurrentIndex(i)
        chooser = getattr(dlg, "osc_chooser", None)
        if chooser is not None:
            _apply_camera(chooser, p, missing, save=not keep_saved_settings)
        keys = list(_FILTER_KEYS) + (["sensor"] if cid == "sfcc" else [])
        if chooser is not None and chooser.is_osc():
            keys = [k for k in keys if k in ("lp_filter", "lp_filter2")]   # set by the camera
        for k in keys:
            if k not in p or p[k] is None:
                continue
            name = str(p[k]).strip() or NONE
            cb = getattr(dlg, _COMBO_ATTR[k])
            i = cb.findText(name)
            if i < 0 and k != "sensor":
                # A narrowband filter named by line and width (NB_HA_7NM) is
                # built from its name when this library doesn't hold it.
                from setiastro.saspro.spectral_nb import ensure_item
                canon = ensure_item(cb, name)
                i = cb.findText(canon) if canon else -1
            if i < 0:
                missing.append(f"{k}: {name}")
            else:
                cb.setCurrentIndex(i)
        if p.get("nb_balance"):
            from setiastro.saspro.spectral_nb import set_balance
            set_balance(dlg, p["nb_balance"])
        if "neutralize" in p:
            dlg.neutralize_chk.setChecked(bool(p["neutralize"]))
        if "auto_sigma" in p:
            dlg.auto_sigma_chk.setChecked(bool(p["auto_sigma"]))
            dlg.sep_thr_spin.setEnabled(not bool(p["auto_sigma"]))
        if p.get("sep_sigma") is not None:
            dlg.sep_thr_spin.setValue(int(round(float(p["sep_sigma"]))))
        if cid == "sssc":
            if p.get("camera_label") is not None:
                dlg.camera_label_edit.setText(str(p["camera_label"]).strip())
            if p.get("n_ctrl") is not None:
                dlg.nctrl_spin.setValue(int(p["n_ctrl"]))
            if p.get("max_stars") is not None:
                dlg.max_stars_spin.setValue(int(p["max_stars"]))
    finally:
        for w, was in blocked:
            w.blockSignals(was)
    upd = getattr(dlg, "_nb_balance_update", None)
    if callable(upd):
        upd()             # the filter combos' signals were blocked
    return missing


def _apply_camera(chooser, p: dict, missing: list, *, save: bool) -> None:
    """The preset's camera: "osc_camera" names an OSC camera ("" = mono +
    filters). A preset without the key that names a camera's three curves as
    R, G and B (made before the camera list) means that camera; a sensor QE it
    names as well is not used (the camera's curves hold the QE, so it counted
    the sensor twice), and a line says so. One that names other R/G/B curves
    means mono."""
    if "osc_camera" in p and p["osc_camera"] is not None:
        name = str(p["osc_camera"]).strip()
        if name and name.lower() not in ("none", "(none)", "mono"):
            if not chooser.set_choice(name, save=save):
                missing.append(f"osc_camera: {name}")
        else:
            chooser.set_choice(None, save=save)
        return
    gone = chooser.camera_for_sensor(p.get("sensor"))
    if gone:
        chooser.set_choice(gone, save=save)
        print(f"[OSC cameras] The sensor curve {p.get('sensor')} is no longer in the "
              f"curve library: using the camera {gone}.")
        return
    rgb = [p.get(k) for k in ("r_filter", "g_filter", "b_filter")]
    if not any(rgb):
        return
    cam = chooser.camera_for(*rgb)
    if cam:
        chooser.set_choice(cam, save=save)
        from setiastro.saspro.spectral_osc import is_flat_sensor
        if not is_flat_sensor(p.get("sensor")):
            print(f"[OSC cameras] R, G and B name the curves of {cam}: using that camera. "
                  f"Its curves hold the sensor QE, so the sensor {p.get('sensor')} is not used.")
    elif chooser.is_osc():
        chooser.set_choice(None, save=save)


def saved_settings(command_id: str) -> dict:
    """What the window would load: its saved settings, or its defaults."""
    cid = _cid(command_id)
    s = QSettings()
    out = dict(_DEFAULTS[cid])
    for k, key in _SAVED_KEYS[cid].items():
        v = s.value(key, None)
        if v is None or v == "":
            continue
        if k in ("auto_sigma",):
            out[k] = str(v).lower() in ("1", "true", "yes")
        elif k in ("sep_sigma", "n_ctrl", "max_stars"):
            try:
                out[k] = int(v)
            except (TypeError, ValueError):
                pass
        elif k == "white_reference":
            out[k] = _WHITE_TEXT_TO_KEY.get(str(v), "A0V" if "A0V" in str(v) else str(v))
        elif k == "nb_balance":
            out[k] = "line" if str(v).strip().lower() == "line" else "white"
        else:
            out[k] = str(v)
    for k in _FILTER_KEYS + (("sensor",) if cid == "sfcc" else ()):
        out.setdefault(k, NONE)
    # The camera choice (spectral_osc.OscCameraChooser's keys).
    prefix = "SFCC" if cid == "sfcc" else "SSSC"
    out["osc_camera"] = ""
    if str(s.value(f"{prefix}/CameraType", "") or "") == "osc":
        out["osc_camera"] = str(s.value(f"{prefix}/OscCamera", "") or "")
    return out


# ── Headless run ─────────────────────────────────────────────────────────────

class _TargetDocManager:
    """The real doc manager, except that the active document is this run's
    target: the windows calibrate get_active_document(), and a bundle step
    names its own image."""

    def __init__(self, real, doc):
        self._real = real
        self._doc = doc

    def get_active_document(self):
        return self._doc

    def update_active_document(self, updated_image, metadata=None,
                               step_name: str = "Edit", doc=None):
        return self._real.update_active_document(
            updated_image, metadata=metadata, step_name=step_name,
            doc=doc if doc is not None else self._doc)

    def __getattr__(self, name):
        return getattr(self._real, name)


def _sasp_data_path(app) -> str:
    p = getattr(app, "_sasp_data_path", None) or getattr(app, "sasp_data_path", None)
    if p:
        return str(p)
    from setiastro.saspro.resources import sasp_data_path
    return str(sasp_data_path)


def _make_dialog(cid: str, doc_manager, data_path: str, parent):
    if cid == "sfcc":
        from setiastro.saspro.sfcc import SFCCDialog
        return SFCCDialog(doc_manager=doc_manager, sasp_data_path=data_path, parent=parent)
    from setiastro.saspro.sssc import SSSCDialog
    return SSSCDialog(doc_manager=doc_manager, sasp_data_path=data_path, parent=parent)


def _dispose(dlg):
    """Release a hidden window. Not close(): its _cleanup would queue a redraw
    of a canvas that goes with the window, and SSSC's would save this
    never-shown window's geometry over the user's own."""
    try:
        rs = getattr(dlg, "_run_state", None)
        if rs is not None:
            rs.shutdown()
    except Exception:
        pass
    dlg.canvas = None
    dlg._save_geometry = lambda: None
    try:
        dlg._cleanup()
    except Exception:
        pass
    disconnect = getattr(dlg, "_disconnect_curve_library", None)
    if callable(disconnect):
        try:
            disconnect()
        except Exception:
            pass
    try:
        dlg.deleteLater()
    except Exception:
        pass


def _check_chain(dlg, cid: str):
    from setiastro.saspro.sfcc import HeadlessCalibrationError
    if not dlg.star_combo.currentData():
        raise HeadlessCalibrationError("No white reference is selected.")
    if all(getattr(dlg, _COMBO_ATTR[k]).currentText() == NONE
           for k in ("r_filter", "g_filter", "b_filter")):
        raise HeadlessCalibrationError(
            "No R, G or B filter is selected. Choose the filters in the "
            f"{TITLES[cid]} window or in the preset.")
    if cid == "sfcc" and dlg.sens_combo.currentText() == NONE:
        raise HeadlessCalibrationError(
            "No sensor (QE) curve is selected. Choose it in the SPCC window or in the preset.")


def _ensure_solved(dlg, app, doc, log):
    """A celestial WCS on `doc`, solving the image first if it has none."""
    from setiastro.saspro.sfcc import HeadlessCalibrationError
    _img, hdr, _meta = dlg._get_active_image_and_header()
    try:
        if hdr is not None:
            dlg.initialize_wcs_from_header(hdr)
            if getattr(getattr(dlg, "wcs", None), "has_celestial", False):
                return
    except Exception:
        pass
    from setiastro.saspro.plate_solver import plate_solve_doc_inplace
    from setiastro.saspro.sfcc import _sfcc_status
    log("image is not plate-solved; solving it first")
    _sfcc_status(dlg, "Plate solving the image first…")
    ok, res = plate_solve_doc_inplace(app, doc, QSettings())
    if not ok:
        raise HeadlessCalibrationError(f"Plate solving failed: {res}")


class _RunPopup(QDialog):
    """What a headless run is doing. A shortcut dropped on an image otherwise
    shows nothing for 5-40 s and then the colours change. Same shape as the
    plate solver's status popup; the run's status lines (the ones the window
    shows under its settings) go to `status`."""

    def __init__(self, parent, title: str, headline: str):
        super().__init__(parent, Qt.WindowType.Tool)
        self.setWindowTitle(title)
        self.setWindowModality(Qt.WindowModality.NonModal)
        self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, True)
        self.setMinimumWidth(420)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 12, 12, 12)
        lay.setSpacing(8)
        head = QLabel(headline, self)
        head.setWordWrap(True)
        f = head.font()
        f.setBold(True)
        head.setFont(f)
        lay.addWidget(head)
        self.status = QLabel("", self)
        self.status.setWordWrap(True)
        lay.addWidget(self.status)
        bar = QProgressBar(self)
        bar.setRange(0, 0)                 # busy: the run has no step count to show
        bar.setTextVisible(False)
        lay.addWidget(bar)
        row = QHBoxLayout()
        row.addStretch(1)
        hide = QPushButton(_tr("Hide"), self)
        hide.clicked.connect(self.hide)
        row.addWidget(hide)
        lay.addLayout(row)


def _doc_name(doc) -> str:
    try:
        name = doc.display_name()
    except Exception:
        name = None
    if not name:
        meta = getattr(doc, "metadata", None) or {}
        name = meta.get("display_name") or os.path.basename(str(meta.get("file_path") or ""))
    return str(name or "")


def _open_popup(app, cid: str, doc):
    """The run's popup, or None: no window to hang it on, or popups are off for
    this process (the plate-solve CLI turns them off; it prints instead)."""
    ps = sys.modules.get("setiastro.saspro.plate_solver")
    if ps is not None and getattr(ps, "SUPPRESS_STATUS_POPUP", False):
        return None
    if QApplication.instance() is None:
        return None
    try:
        popup = _RunPopup(app if isinstance(app, QWidget) else None, TITLES[cid],
                          _tr("Calibrating {0}…").format(_doc_name(doc) or TITLES[cid]))
        popup.show()
        popup.raise_()
        QApplication.processEvents()
        return popup
    except Exception as e:
        print(f"[{TITLES[cid]}] progress popup unavailable: {e}")
        return None


def _why(dlg, default: str) -> str:
    msg = getattr(dlg, "_headless_msg", None)
    if not msg:
        try:
            msg = dlg.count_label.text().strip()
        except Exception:
            msg = ""
    return msg or default


def run_calibration_via_preset(command_id: str, app=None, doc=None,
                               preset: dict | None = None) -> dict:
    """Calibrate `doc` (default: the active document) with SPCC or SSSC, no
    window, and commit the result as one undoable step. Returns the run's
    summary (star counts, model / stage, gains). Raises
    sfcc.HeadlessCalibrationError with a message worth showing on failure."""
    cid = _cid(command_id)
    from setiastro.saspro.sfcc import HeadlessCalibrationError
    title = TITLES[cid]
    if app is None:
        raise HeadlessCalibrationError(f"{title}: no application window.")
    dm = getattr(app, "doc_manager", None) or getattr(app, "docman", None)
    if dm is None:
        raise HeadlessCalibrationError(f"{title}: the application has no document manager.")
    if doc is None:
        doc = dm.get_active_document()
    img = getattr(doc, "image", None)
    if img is None:
        raise HeadlessCalibrationError("There is no image to calibrate.")
    if img.ndim != 3 or img.shape[2] != 3:
        raise HeadlessCalibrationError(f"{title} calibrates colour images; this one is mono.")

    app_log = getattr(app, "_log", None)

    def log(msg: str):
        if callable(app_log):
            try:
                app_log(f"[{title}] {msg}")
            except Exception:
                pass

    # Up before the hidden window is built: the first SSSC run imports a good
    # deal and takes a few seconds before it has anything to say.
    popup = _open_popup(app, cid, doc)
    dlg = None
    settings = {}
    try:
        dlg = _make_dialog(cid, _TargetDocManager(dm, doc), _sasp_data_path(app), app)
        if popup is not None:
            dlg.count_label = popup.status      # _sfcc_status writes the run's progress here
        dlg._headless = True
        missing = apply_preset_to_dialog(dlg, cid, preset, keep_saved_settings=True)
        if missing:
            raise HeadlessCalibrationError(
                "The preset names curves that are not in your curve library: "
                + "; ".join(missing))
        _check_chain(dlg, cid)
        # Nobody to ask here: say it and go on (sfcc.looks_stretched).
        try:
            from setiastro.saspro.sfcc import looks_stretched
            if looks_stretched(img):
                log("WARNING: this image looks stretched (non-linear). The calibration "
                    "needs linear data, so the colours may come out wrong.")
        except Exception:
            pass
        settings = dialog_settings(dlg, cid)
        _ensure_solved(dlg, app, doc, log)

        dlg._one_click = True               # no completion box; charts are not shown
        dlg._last_result = None
        dlg._headless_msg = None
        dlg.star_list = []
        dlg.fetch_stars()
        if not dlg.star_list:
            raise HeadlessCalibrationError(_why(dlg, "No stars were found to calibrate with."))
        ok = dlg.run_spcc() if cid == "sfcc" else dlg.run_sssc()
        if not ok:
            raise HeadlessCalibrationError(_why(dlg, "The calibration did not finish."))
        result = dict(dlg._last_result or {})
    finally:
        if dlg is not None:
            dlg._one_click = False
            dlg._headless = False
            _dispose(dlg)
        if popup is not None:
            try:
                popup.close()
                popup.deleteLater()
            except RuntimeError:
                pass

    # Remember for Replay, as srgc_preset does: the settings the run used.
    try:
        remember = (getattr(app, "remember_last_headless_command", None)
                    or getattr(app, "_remember_last_headless_command", None))
        if callable(remember):
            remember(cid, dict(settings), description=(
                "Spectrophotometric Flux Color Calibration" if cid == "sfcc"
                else "Spectrophotometric Standard Star Calibration"))
    except Exception:
        pass   # never let bookkeeping sink a calibration that already applied
    n = result.get("n_stars", 0)
    if cid == "sfcc":
        n_fit = result.get("n_fit", n)
        fit = f" ({n_fit} in the fit)" if n_fit != n else ""
        log(f"calibrated with {n} stars{fit}, model {result.get('model', '?')}")
    else:
        log(f"calibrated with {n} stars, {result.get('stage_label', '')}, "
            f"residual RMS {result.get('rms', float('nan')):.4f}")
    return result


def run_sfcc_via_preset(app=None, doc=None, preset: dict | None = None) -> dict:
    """Headless SPCC (ctx.run_command('sfcc', {...}), bundle steps, drops)."""
    return run_calibration_via_preset("sfcc", app, doc, preset)


def run_sssc_via_preset(app=None, doc=None, preset: dict | None = None) -> dict:
    """Headless SSSC (ctx.run_command('sssc', {...}), bundle steps, drops)."""
    return run_calibration_via_preset("sssc", app, doc, preset)


# ── The windows' grip ────────────────────────────────────────────────────────

def make_preset_grip(dlg, command_id: str):
    """The grip for the SPCC / SSSC window: its drag carries the window's
    current settings. Onto the canvas or a Function Bundle: a shortcut or step
    with them. Onto an image: that image calibrated with them, no window."""
    cid = _cid(command_id)
    from setiastro.saspro.shortcuts import PresetDragHandle, _registered_action
    act = _registered_action(cid)
    icon = act.icon() if act is not None else None
    return PresetDragHandle(
        cid, lambda: dialog_settings(dlg, cid), icon=icon,
        tooltip=_tr(
            "Drag to the canvas or into a Function Bundle for a {0} shortcut with these\n"
            "settings, or onto Essentials to add {0}. Drop it on an image to calibrate\n"
            "that image with them.").format(TITLES[cid]),
        parent=dlg)


# ── Open the window from a shortcut ──────────────────────────────────────────

def _seed_live(dlg, cid: str, preset: dict | None):
    if dlg is None or not preset:
        return
    try:
        missing = apply_preset_to_dialog(dlg, cid, preset, keep_saved_settings=False)
    except Exception as e:
        print(f"[{TITLES[cid]}] could not apply the shortcut's settings: {e}")
        return
    if missing:
        try:
            dlg.count_label.setText(_tr(
                "This shortcut names curves that are not in your curve library, so "
                "the window's own choice was kept for them: {0}").format("; ".join(missing)))
        except Exception:
            pass


def open_sfcc_with_preset(main_window, preset: dict | None = None):
    """Open the SPCC window with a shortcut's settings (double-clicked, not
    dropped: the user wants to see them, not run them)."""
    main_window.SFCC_show()
    dlg = getattr(main_window, "SFCC_window", None)
    _seed_live(dlg, "sfcc", preset)
    return dlg


def open_sssc_with_preset(main_window, preset: dict | None = None):
    """Open the SSSC window with a shortcut's settings. SSSC opens behind a
    loader, so the settings go on when the window exists."""
    main_window.SSSC_show(on_window=lambda dlg: _seed_live(dlg, "sssc", preset))
    return getattr(main_window, "SSSC_window", None)


# ── Preset editor ────────────────────────────────────────────────────────────

def _user_custom_path() -> str:
    base = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.AppDataLocation)
    return os.path.join(base, "usercustomcurves.fits")


def osc_camera_list(data_path: str) -> dict:
    """The OSC cameras, as the windows list them (spectral_osc)."""
    from setiastro.saspro.spectral_osc import osc_cameras
    return osc_cameras((_user_custom_path(), data_path))


def curve_names(data_path: str) -> tuple:
    """(SEDs, filters, sensors) as the windows list them: SEDs from the SASP
    data, filters and sensors from it and the user's own curves. The OSC
    cameras' curves are left out of the filters (osc_camera_list)."""
    from astropy.io import fits
    seds, filters, sensors = [], [], []
    for path, own in ((data_path, False), (_user_custom_path(), True)):
        if not path or not os.path.exists(path):
            continue
        try:
            with fits.open(path, mode="readonly", memmap=False) as hdul:
                for hdu in hdul:
                    if not isinstance(hdu, fits.BinTableHDU):
                        continue
                    c = hdu.header.get("CTYPE", "").upper()
                    e = hdu.header.get("EXTNAME", "")
                    if c == "SED" and not own:
                        seds.append(e)
                    elif c == "FILTER":
                        filters.append(e)
                    elif c == "SENSOR":
                        sensors.append(e)
        except Exception as ex:
            print(f"[SpectralCalibrationPreset] could not read {path}: {ex}")
    try:
        from setiastro.saspro.spectral_osc import osc_curve_names
        cam_curves = osc_curve_names(osc_camera_list(data_path))
        filters = [f for f in filters if f not in cam_curves]
    except Exception as ex:
        print(f"[SpectralCalibrationPreset] OSC camera list unavailable: {ex}")
    return sorted(seds), sorted(filters), sorted(sensors)


class SpectralCalibrationPresetDialog(QDialog):
    """Preset form for SPCC or SSSC: the windows' Optical Chain and Options.

    It opens on the window's saved settings with the preset's keys over them,
    so a new bundle step starts from what the user already set up in the
    window. OK stores every setting, so the step does not change when the
    window's settings do.
    """

    def __init__(self, parent=None, command_id: str = "sssc", initial: dict | None = None):
        super().__init__(parent)
        self._cid = _cid(command_id)
        sssc = self._cid == "sssc"
        self.setWindowTitle(self.tr("{0} — Preset").format(TITLES[self._cid]))
        cur = saved_settings(self._cid)
        init = dict(initial or {})
        if "osc_camera" not in init and any(init.get(k) for k in ("r_filter", "g_filter", "b_filter")):
            cur.pop("osc_camera", None)   # a preset from before the camera list: its curves decide
        cur.update({k: v for k, v in init.items() if v is not None})

        try:
            from setiastro.saspro.resources import sasp_data_path
            seds, filters, sensors = curve_names(str(sasp_data_path))
            cameras = osc_camera_list(str(sasp_data_path))
        except Exception as ex:
            print(f"[SpectralCalibrationPreset] curve lists unavailable: {ex}")
            seds, filters, sensors, cameras = [], [], [], {}

        v = QVBoxLayout(self)
        intro = QLabel(self.tr(
            "Starts from the settings saved in the {0} window. A shortcut or bundle step "
            "keeps exactly what is set here, and solves an image that isn't plate-solved "
            "before calibrating it.").format(TITLES[self._cid]))
        intro.setWordWrap(True)
        v.addWidget(intro)

        chain = QGroupBox(self.tr("Optical Chain"))
        form = QFormLayout(chain)
        self.white = QComboBox()
        firsts = [("G2V", "G2V (Solar)"), ("A0V", "Vega (A0V)")]
        for key, text in firsts:
            self.white.addItem(text, userData=key)
        for sed in seds:
            if sed.upper() not in ("G2V", "A0V"):
                self.white.addItem(sed, userData=sed)
        self._select(self.white, str(cur.get("white_reference") or "G2V"), by_data=True)
        self.white.setToolTip(self.tr("The star that should come out white. G2V (the Sun) is the usual choice."))
        form.addRow(self.tr("White Reference:"), self.white)

        rgb_tip = self.tr(
            "This channel's filter (e.g. ANTLIA_V_PRO_SERIES_R) on a mono camera. With a one-shot "
            "colour camera, DSLR or smart telescope, choose it under Camera above: these rows then "
            "show its own colour curves.")
        lp_tip = self.tr(
            "Light-pollution or UV/IR-cut filters you added in the light path, or (None). An OSC "
            "camera's curves already include the cover glass or IR-cut filter built into the camera.")
        tips = {
            "sensor": self.tr(
                "The mono camera's sensor (its chip, e.g. IMX571), applied to every channel. With a "
                "one-shot colour camera this shows 100%_QE_CURVE: the camera's curves already hold "
                "the sensor."),
            "r_filter": rgb_tip, "g_filter": rgb_tip, "b_filter": rgb_tip,
            "lp_filter": lp_tip, "lp_filter2": lp_tip,
        }
        self.combos = {}
        rows = [("r_filter", self.tr("R Filter:")), ("g_filter", self.tr("G Filter:")),
                ("b_filter", self.tr("B Filter:")), ("lp_filter", self.tr("LP/Cut Filter1:")),
                ("lp_filter2", self.tr("LP/Cut Filter2:"))]
        if not sssc:
            rows.insert(0, ("sensor", self.tr("Sensor (QE):")))
        for key, label in rows:
            cb = QComboBox()
            cb.addItem(NONE)
            cb.addItems(sensors if key == "sensor" else filters)
            cb.setMinimumContentsLength(18)
            cb.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            self._select(cb, str(cur.get(key) or NONE))
            cb.setToolTip(tips[key])
            self.combos[key] = cb
            form.addRow(label, cb)
        from setiastro.saspro.spectral_osc import OscCameraChooser
        self.osc = OscCameraChooser(
            chain, cameras, (self.combos["r_filter"], self.combos["g_filter"],
                             self.combos["b_filter"]),
            sens_combo=self.combos.get("sensor"), filter_items=lambda: filters,
            sensor_items=lambda: sensors)
        self.osc.add_rows(form, self.combos.get("sensor") or self.combos["r_filter"])

        def _curve_files():
            from setiastro.saspro.resources import sasp_data_path
            return (_user_custom_path(), str(sasp_data_path))
        from setiastro.saspro.spectral_channels import install as _channel_lists
        _channel_lists(self.combos["r_filter"], self.combos["g_filter"], self.combos["b_filter"],
                       _curve_files, lp_combos=(self.combos["lp_filter"], self.combos["lp_filter2"]))
        _apply_camera(self.osc, cur, [], save=False)
        if sssc:
            self.camera = QLineEdit(str(cur.get("camera_label") or ""))
            self.camera.setMaxLength(80)
            self.camera.setPlaceholderText(self.tr("e.g. IMX492 · EdgeHD f/7"))
            self.camera.setToolTip(self.tr(
                "Camera / Rig: with the filters, it names the session the run is saved under."))
            form.addRow(self.tr("Camera / Rig:"), self.camera)
        for w in [self.white, *self.combos.values()] + ([self.camera] if sssc else []):
            lbl = form.labelForField(w)
            if lbl is not None:
                lbl.setToolTip(w.toolTip())
        v.addWidget(chain)

        opts = QGroupBox(self.tr("Options"))
        of = QFormLayout(opts)
        self.neutralize = QCheckBox(self.tr("Background Neutralization"))
        self.neutralize.setChecked(bool(cur.get("neutralize", True)))
        self.neutralize.setToolTip(self.tr(
            "Before calibrating, remove each channel's pedestal and make the sky background "
            "neutral gray. Calibration keeps the sky's colour as it is, so a sky that isn't "
            "gray going in stays tinted. Untick it if you have already neutralized the "
            "background with a sky sample you picked."))
        of.addRow(self.neutralize)
        sig_row = QHBoxLayout()
        self.sigma = QSpinBox()
        self.sigma.setRange(2, 100)
        self.sigma.setValue(int(cur.get("sep_sigma", 15 if sssc else 5)))
        self.sigma.setToolTip(self.tr(
            "Star detection threshold, in multiples of the background noise, used when Auto is "
            "off. Higher finds fewer, brighter stars; lower finds fainter ones."))
        self.auto_sigma = QCheckBox(self.tr("Auto"))
        self.auto_sigma.setChecked(bool(cur.get("auto_sigma", True)))
        self.auto_sigma.setToolTip(self.tr(
            "Tries σ = 100, 50, 25, 12, 8, 5, 3 and stops at the first that finds\n"
            "1200 stars. Uncheck to use the σ in the box."))
        self.auto_sigma.toggled.connect(lambda on: self.sigma.setEnabled(not on))
        self.sigma.setEnabled(not self.auto_sigma.isChecked())
        sig_row.addWidget(self.sigma)
        sig_row.addWidget(self.auto_sigma)
        sig_row.addStretch(1)
        of.addRow(self.tr("Star detect σ:"), sig_row)
        sig_lbl = of.labelForField(sig_row)
        if sig_lbl is not None:
            sig_lbl.setToolTip(self.sigma.toolTip())
        self.nb_balance = QComboBox()
        self.nb_balance.addItem(self.tr("White stars"), userData="white")
        self.nb_balance.addItem(self.tr("Equal line flux"), userData="line")
        self.nb_balance.setCurrentIndex(max(0, self.nb_balance.findData(
            "line" if str(cur.get("nb_balance", "white")).lower() == "line" else "white")))
        self.nb_balance.setToolTip(self.tr(
            "Used only with one narrowband filter per channel on a mono camera.\n"
            "White stars: the white reference star comes out white.\n"
            "Equal line flux: the same emission-line flux through each filter gives the same signal "
            "in each channel, so the nebula shows its real line ratios; stars come out tinted."))
        of.addRow(self.tr("Narrowband balance:"), self.nb_balance)
        nb_lbl = of.labelForField(self.nb_balance)
        if nb_lbl is not None:
            nb_lbl.setToolTip(self.nb_balance.toolTip())
        if sssc:
            self.nctrl = QSpinBox()
            self.nctrl.setRange(4, 24)
            self.nctrl.setSingleStep(2)
            self.nctrl.setValue(int(cur.get("n_ctrl", 8)))
            self.nctrl.setToolTip(self.tr(
                "How finely Stage 3 solves each channel's response curve, in control points. "
                "8 (default) suits 200–600 stars, 12 about 600+, 16 about 1000+. More points on too "
                "few stars fit noise."))
            of.addRow(self.tr("R(λ) ctrl pts:"), self.nctrl)
            self.max_stars = QSpinBox()
            self.max_stars.setRange(100, 2000)
            self.max_stars.setSingleStep(100)
            self.max_stars.setValue(int(cur.get("max_stars", 500)))
            self.max_stars.setToolTip(self.tr(
                "Most stars measured, brightest first with Gaia XP stars preferred. 500 is "
                "recommended: dim stars add noise, not accuracy."))
            of.addRow(self.tr("Max stars:"), self.max_stars)
            for w in (self.nctrl, self.max_stars):
                lbl = of.labelForField(w)
                if lbl is not None:
                    lbl.setToolTip(w.toolTip())
        v.addWidget(opts)

        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok
                              | QDialogButtonBox.StandardButton.Cancel)
        bb.button(QDialogButtonBox.StandardButton.Ok).setText(self.tr("OK"))
        bb.button(QDialogButtonBox.StandardButton.Cancel).setText(self.tr("Cancel"))
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        v.addWidget(bb)

    def _select(self, cb: QComboBox, value: str, *, by_data: bool = False):
        """Select `value`, adding it if this machine does not have it: a
        shortcut made elsewhere keeps its curve instead of being rewritten to
        another (the run then says the curve is missing)."""
        i = cb.findData(value) if by_data else cb.findText(value)
        if i < 0 and by_data:
            i = cb.findText(value)
        if i < 0 and value:
            cb.addItem(value, userData=value) if by_data else cb.addItem(value)
            i = cb.count() - 1
            from setiastro.saspro.spectral_nb import canonical
            tip = (self.tr("Narrowband filter, built from its name") if canonical(value)
                   else self.tr("Not in your curve library"))
            cb.setItemData(i, tip, Qt.ItemDataRole.ToolTipRole)
        if i >= 0:
            cb.setCurrentIndex(i)

    def result_dict(self) -> dict:
        out = {"white_reference": str(self.white.currentData() or self.white.currentText())}
        out["osc_camera"] = self.osc.camera()
        for key, cb in self.combos.items():
            out[key] = cb.currentText()
        out["neutralize"] = bool(self.neutralize.isChecked())
        out["auto_sigma"] = bool(self.auto_sigma.isChecked())
        out["sep_sigma"] = int(self.sigma.value())
        out["nb_balance"] = str(self.nb_balance.currentData() or "white")
        if self._cid == "sssc":
            out["camera_label"] = self.camera.text().strip()
            out["n_ctrl"] = int(self.nctrl.value())
            out["max_stars"] = int(self.max_stars.value())
        return out


def edit_preset(parent, command_id: str, initial: dict | None):
    """The preset editor for shortcuts and bundle steps: a dict on OK, else None."""
    dlg = SpectralCalibrationPresetDialog(parent, command_id, initial)
    return dlg.result_dict() if dlg.exec() == QDialog.DialogCode.Accepted else None
