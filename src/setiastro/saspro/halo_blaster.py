# src/setiastro/saspro/halo_blaster.py
"""Halo Blaster - the Halo mode of Blemish Blaster: interactive, measured
removal of star halos.

Mark an ellipse around a halo on Blemish Blaster's preview; the halo is
measured in rings around it and the measured model is subtracted (or a
midtones blend applied), with a live preview before anything is committed.
See the Halo Blaster section of docs/blemish_blaster.html. The algorithm lives
in halo_blaster_core.py (no Qt).

Contributed by grm (GitHub PR #155) as a stand-alone dialog, and folded into
Blemish Blaster as a mode, so the tools share one preview, one working image
and one undo history and the user can switch between them without closing
anything.
"""
from __future__ import annotations

import json
import math
from typing import Optional

import numpy as np
from PyQt6.QtCore import QObject, QPointF, QRunnable, QSettings, QThreadPool, QTimer, Qt, pyqtSignal
from PyQt6.QtGui import QBrush, QColor, QPainter, QPainterPath, QPen, QPixmap
from PyQt6.QtWidgets import (
    QCheckBox, QDoubleSpinBox, QGraphicsPathItem, QGraphicsPixmapItem, QGraphicsRectItem,
    QGridLayout, QGroupBox, QHBoxLayout, QLabel, QMessageBox, QPlainTextEdit, QPushButton,
    QSlider, QSpinBox, QVBoxLayout, QWidget,
)

from setiastro.saspro import halo_blaster_core as hb

_SETTINGS_KEY = "halo_blaster/settings"
_PROFILE_DEBOUNCE_MS = 250
_PROFILE_DRAG_DEBOUNCE_MS = 600
_PREVIEW_DEBOUNCE_MS = 80
_HANDLE_PX = 4            # half size of an axis handle, screen pixels
_GRAB_PX = 9

_COL_ELLIPSE = QColor(40, 200, 120)
_COL_STAR = QColor(255, 196, 64)
_COL_CENTER = QColor(40, 200, 120, 160)
_COL_PLOT_BACK = QColor(20, 24, 28)
_COL_PLOT_GRID = QColor(60, 66, 72)
_COL_PLOT_RIM = QColor(130, 136, 140)
_COL_PLOT_HALO = QColor(235, 235, 235)
_COL_PLOT_MASK = QColor(40, 200, 120)
_COL_PLOT_MASK_DIM = QColor(26, 90, 60)


# ──────────────────────────────────────────────────────────────────────────────
# Background jobs
# ──────────────────────────────────────────────────────────────────────────────
class _JobSignals(QObject):
    done = pyqtSignal(str, int, object, object)     # kind, serial, result, error


class _Job(QRunnable):
    def __init__(self, kind: str, serial: int, fn, *args):
        super().__init__()
        self.kind, self.serial, self.fn, self.args = kind, serial, fn, args
        self.signals = _JobSignals()
        self.setAutoDelete(True)

    def run(self):
        try:
            res = self.fn(*self.args)
            err = None
        except Exception as e:     # reported in the message panel
            res, err = None, e
        try:
            self.signals.done.emit(self.kind, self.serial, res, err)
        except RuntimeError:
            pass                   # dialog already gone


# ──────────────────────────────────────────────────────────────────────────────
# Widgets
# ──────────────────────────────────────────────────────────────────────────────
class _ValueControl(QWidget):
    """Slider + spin box for a real value (PixInsight NumericControl look-alike)."""
    valueChanged = pyqtSignal(float)

    def __init__(self, label: str, lo: float, hi: float, step: float, decimals: int,
                 tip: str = "", parent=None, slider_steps: int = 1000):
        super().__init__(parent)
        self._lo, self._hi = lo, hi
        self._steps = slider_steps
        self._busy = False
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.label = QLabel(label)
        self.label.setMinimumWidth(110)
        self.spin = QDoubleSpinBox()
        self.spin.setRange(lo, hi)
        self.spin.setDecimals(decimals)
        self.spin.setSingleStep(step)
        self.spin.setKeyboardTracking(False)
        self.spin.setAccelerated(True)
        self.spin.setMinimumWidth(80)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, slider_steps)
        lay.addWidget(self.label)
        lay.addWidget(self.spin)
        lay.addWidget(self.slider, 1)
        for w in (self.label, self.spin, self.slider):
            w.setToolTip(tip)
        self.spin.valueChanged.connect(self._from_spin)
        self.slider.valueChanged.connect(self._from_slider)

    def _from_spin(self, v):
        if self._busy:
            return
        self._busy = True
        self.slider.setValue(int(round((v - self._lo) / (self._hi - self._lo) * self._steps)))
        self._busy = False
        self.valueChanged.emit(float(v))

    def _from_slider(self, k):
        if self._busy:
            return
        v = self._lo + (self._hi - self._lo) * k / self._steps
        self._busy = True
        self.spin.setValue(v)
        self._busy = False
        self.valueChanged.emit(float(self.spin.value()))

    def value(self) -> float:
        return float(self.spin.value())

    def setValue(self, v: float):
        self._busy = True
        self.spin.setValue(float(v))
        self.slider.setValue(int(round((self.spin.value() - self._lo) / (self._hi - self._lo) * self._steps)))
        self._busy = False


class _ProfilePlot(QWidget):
    """Measured radial excess (white) and what will be subtracted / the mask (green)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(130)
        self.setMinimumWidth(240)
        self.profile: Optional[hb.HaloProfile] = None
        self.table: Optional[hb.HaloTable] = None
        self.semi = 0.0
        self.sigma = 0.0
        self.star_r = 0.0
        self.star_s = 0.0
        self.rho_max = hb.RHO_MAX

    def set_data(self, profile, table, semi, sigma, star_r, star_s):
        self.profile, self.table = profile, table
        self.semi, self.sigma, self.star_r, self.star_s = semi, sigma, star_r, star_s
        if table is not None:
            self.rho_max = table.rho_max
        elif profile is not None:
            self.rho_max = profile.rho_max
        self.update()

    def _mask_curve(self, rho, sector=None):
        tb = self.table
        if tb is not None:
            if sector is not None:
                v = hb.interp_radial(tb.m_sect[sector], tb.bin_width, rho)
            else:
                v = hb.interp_radial(tb.m, tb.bin_width, rho)
            v = hb.tail_of(tb, rho, v)
            if tb.model:
                pk = self.profile.peak if (self.profile is not None and self.profile.peak > 0) else (
                    tb.peak if tb.peak > 0 else 1.0)
                v = v / pk
            if self.star_r > 0:
                v = v * hb.star_hole_at(rho * self.semi, self.star_r, self.star_s)
            return v
        s = max(self.sigma, 1e-6) * math.sqrt(2)
        v = 0.5 * hb._erfc((rho * self.semi - self.semi) / s)
        if self.star_r > 0:
            v = v * hb.star_hole_at(rho * self.semi, self.star_r, self.star_s)
        return v

    def paintEvent(self, ev):
        p = QPainter(self)
        try:
            w, h, m = self.width(), self.height(), 4
            p.fillRect(0, 0, w, h, _COL_PLOT_BACK)
            pw, ph = w - 2 * m, h - 2 * m

            def X(r):
                return m + pw * r / self.rho_max

            def Y(v):
                return m + ph - ph * max(0.0, min(1.0, float(v)))

            p.setPen(QPen(_COL_PLOT_GRID, 1))
            p.drawLine(m, int(Y(0)), w - m, int(Y(0)))
            r = 0.5
            while r < self.rho_max + 0.01:
                if abs(r - 1) > 0.01:
                    p.drawLine(int(X(r)), int(Y(1)), int(X(r)), int(Y(0)))
                r += 0.5
            p.setPen(QPen(_COL_PLOT_RIM, 1))
            p.drawLine(int(X(1)), int(Y(1)), int(X(1)), int(Y(0)))
            p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            if self.semi > 0:
                rho = self.rho_max * np.arange(97) / 96.0
                if self.table is not None and self.table.m_sect is not None:
                    p.setPen(QPen(_COL_PLOT_MASK_DIM, 1))
                    for k in range(self.table.m_sect.shape[0]):
                        self._poly(p, X, Y, rho, self._mask_curve(rho, k))
                p.setPen(QPen(_COL_PLOT_MASK, 1.4))
                self._poly(p, X, Y, rho, self._mask_curve(rho))
            pr = self.profile
            if pr is not None and pr.peak > 0:
                p.setPen(QPen(_COL_PLOT_HALO, 1.2))
                prev = None
                for k in range(pr.rho.size):
                    if not pr.valid[k]:
                        prev = None
                        continue
                    pt = QPointF(X(pr.rho[k]), Y(pr.excess[k] / pr.peak))
                    if prev is not None:
                        p.drawLine(prev, pt)
                    prev = pt
        finally:
            p.end()

    @staticmethod
    def _poly(p, X, Y, rho, vals):
        path = QPainterPath()
        for k in range(rho.size):
            pt = QPointF(X(rho[k]), Y(vals[k]))
            if k == 0:
                path.moveTo(pt)
            else:
                path.lineTo(pt)
        p.drawPath(path)


# ──────────────────────────────────────────────────────────────────────────────
# The mode
# ──────────────────────────────────────────────────────────────────────────────
class HaloBlasterMode(QObject):
    """Halo Blaster as a mode of Blemish Blaster.

    Owns the halo controls (`panel`, which the dialog places in its settings
    column), the marking drawn on the dialog's preview, and the measurement,
    preview and blast jobs. It works on the dialog's working image
    (dlg._image: HxWx3 float32 in [0, 1]; a mono image carries three equal
    channels and is measured on one of them). Blast Halo writes the corrected
    block into that image as one step of the dialog's undo history; Apply to
    Document commits everything, as in the other modes.

    The dialog calls: set_active(), mouse_press/move/release(), overlay_changed()
    after a zoom, image_changed() after any edit, undo or redo,
    display_changed() after the preview stretch is rebuilt, defaults() from
    Reset, and shutdown() when it closes.
    """

    def __init__(self, dlg):
        super().__init__(dlg)
        self.dlg = dlg
        self.active = False
        self._closed = False
        self._busy = False
        self._updating = False

        self.sel = hb.HaloSelection()
        self.st = self._load_settings()
        self.profile: Optional[hb.HaloProfile] = None
        self._profile_serial = 0
        self._profile_pending = False
        self._preview_serial = 0
        self._blast_serial = 0
        self._texture: Optional[hb.TextureField] = None
        self._texture_key = None
        self._texture_serial = 0
        self._auto_strength = None
        self.live_preview = False
        self.show_mask = False
        self.hide_marking = False

        # drag state
        self._drag = None
        self._drag_anchor = (0.0, 0.0)
        self._drag_grab = (0.0, 0.0)

        self._pool = QThreadPool.globalInstance()
        self._jobs = []

        self.panel = self._build_panel()
        self._build_overlay()
        self._set_coord_ranges()
        self._update_all_controls()

        self._profile_timer = QTimer(self)
        self._profile_timer.setSingleShot(True)
        self._profile_timer.timeout.connect(self._measure_profile)
        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.timeout.connect(self._update_preview_now)

        self.panel.setVisible(False)
        self._overlay_changed()

    # ── settings persistence
    def _load_settings(self) -> hb.HaloSettings:
        try:
            raw = QSettings().value(_SETTINGS_KEY, "", type=str)
            if raw:
                return hb.HaloSettings.from_dict(json.loads(raw))
        except Exception:
            pass
        return hb.HaloSettings()

    def _save_settings(self):
        try:
            QSettings().setValue(_SETTINGS_KEY, json.dumps(self.st.to_dict()))
        except Exception:
            pass

    # ── the dialog's image and view
    def _img3(self):
        """The working image as (H, W, C): one channel for a mono image (the
        dialog keeps three equal ones), a view, never a copy."""
        img = getattr(self.dlg, "_image", None)
        if img is None:
            return None
        return img[..., :1] if self.dlg._orig_mono else img

    def _zoom(self) -> float:
        return max(float(getattr(self.dlg, "_zoom", 1.0) or 1.0), 1e-6)

    def _stretch_params(self):
        """The preview's own stretch (None when Auto-stretch is off), so a patch
        matches the image around it."""
        return getattr(self.dlg, "_disp_params", None)

    def _set_coord_ranges(self):
        img = getattr(self.dlg, "_image", None)
        if img is None:
            return
        H, W = img.shape[:2]
        self._updating = True
        try:
            for n in ("left", "right"):
                self.ed[n].setRange(int(-hb.OVERSHOOT * W), int((1 + hb.OVERSHOOT) * W))
            for n in ("top", "bottom"):
                self.ed[n].setRange(int(-hb.OVERSHOOT * H), int((1 + hb.OVERSHOOT) * H))
        finally:
            self._updating = False

    # ── UI
    def _build_panel(self) -> QWidget:
        tr = self.tr
        panel = QWidget()
        iv = QVBoxLayout(panel)
        iv.setContentsMargins(0, 0, 0, 0)

        # Preview toggles
        row = QHBoxLayout()
        self.cb_live = QCheckBox(tr("Live preview"))
        self.cb_live.setToolTip(tr("Show the correction in the preview."))
        self.cb_live.toggled.connect(self._on_live_toggled)
        self.cb_hide = QCheckBox(tr("Hide ellipse"))
        self.cb_hide.setToolTip(tr("Hide the ellipse and its handles to see the result unobstructed."))
        self.cb_hide.toggled.connect(self._on_hide_toggled)
        self.btn_clear = QPushButton(tr("Clear marking"))
        self.btn_clear.setToolTip(tr("Remove the ellipse so a new halo can be marked."))
        self.btn_clear.clicked.connect(self._clear_marking)
        row.addWidget(self.cb_live)
        row.addWidget(self.cb_hide)
        row.addStretch(1)
        row.addWidget(self.btn_clear)
        iv.addLayout(row)

        # Halo group
        g_halo = QGroupBox(tr("Halo"))
        gl = QGridLayout(g_halo)
        self.ed = {}

        def coord(name, label, tip, lo=-10_000_000, hi=10_000_000):
            sp = QSpinBox()
            sp.setRange(lo, hi)
            sp.setAccelerated(True)
            sp.setKeyboardTracking(False)
            sp.setToolTip(tip)
            sp.valueChanged.connect(lambda v, n=name: self._on_coord(n, v))
            self.ed[name] = sp
            return QLabel(label), sp

        rows = [
            ("left", tr("Left:"), tr("Left edge of the halo bounding box, in image pixels. It may sit outside the "
                                     "image: a halo at the frame edge is clipped, not squashed.")),
            ("right", tr("Right:"), tr("Right edge of the halo bounding box, in image pixels.")),
            ("top", tr("Top:"), tr("Top edge of the halo bounding box, in image pixels, measured downward "
                                   "from the top of the image.")),
            ("bottom", tr("Bottom:"), tr("Bottom edge of the halo bounding box, in image pixels, measured "
                                         "downward from the top of the image.")),
        ]
        for i, (n, lab, tip) in enumerate(rows):
            lbl, sp = coord(n, lab, tip)
            gl.addWidget(lbl, i // 2, (i % 2) * 2)
            gl.addWidget(sp, i // 2, (i % 2) * 2 + 1)
        lbl, sp = coord("angle", tr("Angle:"), tr("Rotation of the ellipse, in degrees, clockwise on screen."),
                        -90, 90)
        gl.addWidget(lbl, 2, 0)
        gl.addWidget(sp, 2, 1)
        self.cb_circle = QCheckBox(tr("Circle"))
        self.cb_circle.setToolTip(tr("Keep the marking circular."))
        self.cb_circle.toggled.connect(self._on_circle)
        gl.addWidget(self.cb_circle, 2, 2)
        self.btn_autofit = QPushButton(tr("Auto fit"))
        self.btn_autofit.setToolTip(tr(
            "Measure the halo under a rough marking and set the rest: ellipse, star position and size, "
            "feathering, strength and midtones. Nearby stars and nebulosity are rejected rather than fitted. "
            "Anything that cannot be measured confidently is left alone and explained under Messages."))
        self.btn_autofit.clicked.connect(self._auto_fit)
        gl.addWidget(self.btn_autofit, 2, 3)
        self.sel_label = QLabel("")
        self.sel_label.setWordWrap(True)
        gl.addWidget(self.sel_label, 3, 0, 1, 4)
        iv.addWidget(g_halo)

        # Radial profile group
        g_prof = QGroupBox(tr("Radial profile"))
        pv = QVBoxLayout(g_prof)
        self.plot = _ProfilePlot()
        pv.addWidget(self.plot)
        self.plot_legend = QLabel("")
        self.plot_legend.setWordWrap(True)
        try:
            from setiastro.saspro.widgets.theme_colors import soft_text
            soft_text(self.plot_legend, "font-size: 11px;")
        except Exception:
            pass
        pv.addWidget(self.plot_legend)
        self.profile_box = QLabel(tr("Mark a halo on the preview to measure it."))
        self.profile_box.setWordWrap(True)
        self.profile_box.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.profile_box.setMinimumHeight(60)
        pv.addWidget(self.profile_box)
        self.c_extent = _ValueControl(
            tr("Measure to (x ellipse):"), hb.MIN_EXTENT, hb.MAX_EXTENT, 0.1, 1,
            tr("How far out the halo is measured, as a multiple of the ellipse - and how far the correction "
               "can reach. The background comes from the outer band, so raise it when a corrected halo keeps "
               "a faint outer ring: that ring is halo tail being counted as background."),
            slider_steps=int(round((hb.MAX_EXTENT - hb.MIN_EXTENT) / 0.1)))
        self.c_extent.valueChanged.connect(lambda v: self._set("extent", v, profile=True))
        pv.addWidget(self.c_extent)
        row = QHBoxLayout()
        self.cb_fit = QCheckBox(tr("Fit model"))
        self.cb_fit.setToolTip(tr(
            "Fit a smooth curve to the measurement instead of subtracting it point by point. It cannot leave an "
            "edge, it repairs a halo marked too tightly for its own tail, and it passes under a star spike rather "
            "than following it.\n\nOn the plot, white is measured and green is what will be subtracted."))
        self.cb_fit.toggled.connect(lambda v: self._set("ring_fit", v, profile=True))
        self.cb_sharp = QCheckBox(tr("Sharp rim"))
        self.cb_sharp.setToolTip(tr(
            "Let the fitted curve follow a hard outer edge instead of rounding it off. Tick it when a corrected "
            "halo keeps a thin dark ring at its own boundary, with a faint bright rim just inside - the pair no "
            "Strength setting removes.\n\nThe edge has to be measurably sharper than the curve can already draw, "
            "or this changes nothing at all. The caption under the plot says whether it did.\n\nNeeds Fit model."))
        self.cb_sharp.toggled.connect(lambda v: self._set("sharp_rim", v, profile=True))
        self.cb_azi = QCheckBox(tr("Follow rim (azimuthal)"))
        self.cb_azi.setToolTip(tr(
            "Let the correction vary around the halo as well as outward. Use it when a corrected ring comes out "
            "uneven - brighter arcs on one side, or a polygonal outline from the optics. On an even halo it only "
            "adds noise, which is why it is off by default."))
        self.cb_azi.toggled.connect(lambda v: self._set("azimuthal", v))
        row.addWidget(self.cb_fit)
        row.addWidget(self.cb_sharp)
        row.addWidget(self.cb_azi)
        row.addStretch(1)
        pv.addLayout(row)
        iv.addWidget(g_prof)

        # Mask group
        g_mask = QGroupBox(tr("Mask"))
        mv = QVBoxLayout(g_mask)
        self.c_sigma = _ValueControl(
            tr("Feathering (sigma):"), 0.0, hb.MAX_SIGMA, 0.5, 2,
            tr("How softly the mask edge fades, in pixels. A halo has no hard edge, so the mask should not "
               "either - a few percent of the halo radius usually disappears into the background."))
        self.c_sigma.valueChanged.connect(lambda v: self._set("sigma", v))
        mv.addWidget(self.c_sigma)
        row = QHBoxLayout()
        self.cb_showmask = QCheckBox(tr("Show mask"))
        self.cb_showmask.setToolTip(tr(
            "Block the image where the mask is solid and fade it back in through the feathered edge, so the "
            "falloff can be judged against the halo underneath."))
        self.cb_showmask.toggled.connect(self._on_show_mask)
        self.cb_profmask = QCheckBox(tr("Profile mask"))
        self.cb_profmask.setToolTip(tr(
            "Shape the mask from the measured profile instead of the ellipse, so an annular or wavy halo is "
            "blended the way it really falls off.\n\nThe midtones balance then sets headroom rather than "
            "strength: raise it until the green curve stops flattening against the top of the plot."))
        self.cb_profmask.toggled.connect(lambda v: self._set("profile_mask", v))
        row.addWidget(self.cb_showmask)
        row.addWidget(self.cb_profmask)
        row.addStretch(1)
        mv.addLayout(row)
        iv.addWidget(g_mask)

        # Star group
        g_star = QGroupBox(tr("Star protection"))
        sv = QVBoxLayout(g_star)
        row = QHBoxLayout()
        self.cb_starmodel = QCheckBox(tr("Model the star"))
        self.cb_starmodel.setToolTip(tr("Fit the star at the marker and take it out of the measurement."))
        self.cb_starmodel.toggled.connect(lambda v: self._set("star_model", v, profile=True))
        self.cb_protect = QCheckBox(tr("Protect the star"))
        self.cb_protect.setToolTip(tr(
            "Leave a circular hole at the star marker, so the star is not darkened along with its halo."))
        self.cb_protect.toggled.connect(lambda v: self._set("star_protection", v))
        row.addWidget(self.cb_starmodel)
        row.addWidget(self.cb_protect)
        row.addStretch(1)
        sv.addLayout(row)
        self.c_star_r = _ValueControl(
            tr("Radius:"), 0.0, hb.MAX_STAR_RADIUS, 1.0, 1,
            tr("How much of the star to keep, in pixels - the amber circle. With Model the star on, the star's "
               "own glow is mostly kept inside it and mostly removed outside it, rolled off smoothly so the star "
               "keeps its shape - a smaller radius leaves a smaller star. It is also the smallest radius the "
               "fitted star model reaches. With Protect the star on, nothing is subtracted inside it at all.\n\n"
               "Auto fit sets it from the star's footprint."), slider_steps=2000)
        self.c_star_r.valueChanged.connect(lambda v: self._set("star_radius", v, profile=self.st.star_model))
        sv.addWidget(self.c_star_r)
        self.c_star_s = _ValueControl(
            tr("Feathering:"), 0.0, hb.MAX_STAR_SIGMA, 0.5, 2,
            tr("How softly the protected circle fades in, in pixels. 0 gives a hard circle."))
        self.c_star_s.valueChanged.connect(lambda v: self._set("star_sigma", v))
        sv.addWidget(self.c_star_s)
        row = QHBoxLayout()
        self.sp_starx = QDoubleSpinBox()
        self.sp_stary = QDoubleSpinBox()
        for sp, tip in ((self.sp_starx, tr("Star position along the ellipse's x axis, as a fraction of the "
                                           "semi-axis: 0 is the center, 1 the rim. It rotates with the ellipse.")),
                        (self.sp_stary, tr("Star position along the ellipse's y axis, as a fraction of the "
                                           "semi-axis: 0 is the center, 1 the rim. It rotates with the ellipse."))):
            sp.setRange(-1, 1)
            sp.setDecimals(3)
            sp.setSingleStep(0.02)
            sp.setKeyboardTracking(False)
            sp.setAccelerated(True)
            sp.setToolTip(tip)
        self.sp_starx.valueChanged.connect(lambda v: self._on_star_offset())
        self.sp_stary.valueChanged.connect(lambda v: self._on_star_offset())
        self.btn_center = QPushButton(tr("Center"))
        self.btn_center.setToolTip(tr("Put the star back at the center of the ellipse."))
        self.btn_center.clicked.connect(self._center_star)
        row.addWidget(QLabel(tr("Star X:")))
        row.addWidget(self.sp_starx)
        row.addWidget(QLabel(tr("Star Y:")))
        row.addWidget(self.sp_stary)
        row.addWidget(self.btn_center)
        row.addStretch(1)
        sv.addLayout(row)
        iv.addWidget(g_star)

        # Correction group
        g_cor = QGroupBox(tr("Correction"))
        cv = QVBoxLayout(g_cor)
        self.cb_subtract = QCheckBox(tr("Subtract model"))
        self.cb_subtract.setToolTip(tr(
            "Take away the halo's own brightness instead of darkening through a mask. Nebulosity inside keeps its "
            "brightness, the star keeps its flux, and sky beyond the model is untouched, so it cannot leave a ring.\n\n"
            "Unticked, the midtones blend is used."))
        self.cb_subtract.toggled.connect(lambda v: self._set("method", "subtract" if v else "midtones"))
        cv.addWidget(self.cb_subtract)
        self.c_strength = _ValueControl(
            tr("Strength:"), 0.0, hb.MAX_STRENGTH, 0.01, 3,
            tr("Fraction of the measured halo to subtract; 1.0 removes all of it. If 1.0 looks wrong the "
               "measurement is wrong, and the plot will show it. Lower it when the model overestimates the halo; push "
               "a little past 1 when a faint outer ring is left."), slider_steps=1200)
        self.c_strength.valueChanged.connect(lambda v: self._set("strength", v))
        cv.addWidget(self.c_strength)
        self.c_tail = _ValueControl(
            tr("Tail:"), 0.0, 1.0, 0.05, 2,
            tr("How much of the halo's faint outer tail to remove. 1 removes the whole measured model; lower "
               "values leave the soft glow the halo sits in - outside the ellipse and, at the same level, under "
               "it - while the halo's body still comes off.\n\nLower it when the correction darkens a wide "
               "circle around the halo, or leaves a dark band just outside it."))
        self.c_tail.valueChanged.connect(lambda v: self._set("tail", v))
        cv.addWidget(self.c_tail)
        row = QHBoxLayout()
        self.cb_texture = QCheckBox(tr("Reduce texture"))
        self.cb_texture.setToolTip(tr(
            "After the model is subtracted, smooth the mottled structure left inside the halo - the ghost's own rim "
            "and blotches, which a smooth model cannot remove - down to the texture of the background annulus.\n\n"
            "Details of 4 to 32 pixels are reduced; the pixel-scale noise grain and every star are left as they "
            "are. Real nebulosity of that size inside the halo is reduced with it, so leave this off where the halo "
            "sits on structure you want to keep."))
        self.cb_texture.toggled.connect(lambda v: self._set("texture", v))
        self.texture_label = QLabel("")
        row.addWidget(self.cb_texture)
        row.addWidget(self.texture_label, 1)
        cv.addLayout(row)
        self.c_texture = _ValueControl(
            tr("Texture:"), 0.0, 1.0, 0.05, 2,
            tr("How far to bring the halo's texture toward the background annulus's. 1 matches it; 0 leaves the "
               "texture as the subtraction left it. The reduction never goes below the annulus's own texture."))
        self.c_texture.valueChanged.connect(lambda v: self._set("texture_amount", v))
        cv.addWidget(self.c_texture)
        self.c_mid = _ValueControl(
            tr("Midtones:"), 0.0, 1.0, 0.001, 4,
            tr("How hard the halo is darkened through the mask. 0.5 changes nothing, higher darkens."))
        self.c_mid.valueChanged.connect(self._on_midtones)
        cv.addWidget(self.c_mid)
        iv.addWidget(g_cor)

        self.btn_blast = QPushButton(tr("⚡ Blast Halo"))
        self.btn_blast.setToolTip(tr(
            "Write the measured correction into the working image as one step (Undo takes it back), then clear "
            "the marking for the next halo; the settings are kept.\n\n"
            "Live preview only overlays the result — without this step, Apply to Document "
            "saves the image unchanged. Apply to Document writes every blasted change back."))
        self.btn_blast.clicked.connect(self._blast)
        iv.addWidget(self.btn_blast)

        # Messages (the PixInsight console equivalent; English, like a log)
        g_msg = QGroupBox(tr("Messages"))
        mlay = QVBoxLayout(g_msg)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(500)
        self.log.setFixedHeight(110)
        mlay.addWidget(self.log)
        iv.addWidget(g_msg)
        return panel

    def _build_overlay(self):
        scene = self.dlg.scene
        self.patch = QGraphicsPixmapItem()
        # same filtering as the image under it, or the patch shows as a square
        # when the view is zoomed out (nearest-neighbour vs smooth scaling)
        try:
            self.patch.setTransformationMode(self.dlg.pix.transformationMode())
        except Exception:
            pass
        self.patch.setZValue(1)
        scene.addItem(self.patch)
        self._ell_item = QGraphicsPathItem()
        pen = QPen(_COL_ELLIPSE, 1.2)
        pen.setCosmetic(True)
        self._ell_item.setPen(pen)
        self._ell_item.setZValue(5)
        scene.addItem(self._ell_item)
        self._center_item = QGraphicsPathItem()
        pc = QPen(_COL_CENTER, 1)
        pc.setCosmetic(True)
        self._center_item.setPen(pc)
        self._center_item.setZValue(5)
        scene.addItem(self._center_item)
        self._handles = {}
        for name in ("left", "right", "top", "bottom"):
            it = QGraphicsRectItem(-_HANDLE_PX, -_HANDLE_PX, 2 * _HANDLE_PX, 2 * _HANDLE_PX)
            it.setBrush(QBrush(_COL_ELLIPSE))
            it.setPen(QPen(Qt.PenStyle.NoPen))
            it.setFlag(it.GraphicsItemFlag.ItemIgnoresTransformations, True)
            it.setZValue(6)
            scene.addItem(it)
            self._handles[name] = it
        self._star_item = QGraphicsPathItem()
        ps = QPen(_COL_STAR, 1.2)
        ps.setCosmetic(True)
        self._star_item.setPen(ps)
        self._star_item.setZValue(5)
        scene.addItem(self._star_item)
        self._star_handle = QGraphicsRectItem(-_HANDLE_PX, -_HANDLE_PX, 2 * _HANDLE_PX, 2 * _HANDLE_PX)
        self._star_handle.setBrush(QBrush(_COL_STAR))
        self._star_handle.setPen(QPen(Qt.PenStyle.NoPen))
        self._star_handle.setFlag(self._star_handle.GraphicsItemFlag.ItemIgnoresTransformations, True)
        self._star_handle.setZValue(6)
        scene.addItem(self._star_handle)

    # ── messages (a log: English)
    def _note(self, text: str):
        if not self._closed:
            self.log.appendPlainText(text)

    # ── the dialog's calls
    def set_active(self, on: bool):
        if self._closed:
            return
        on = bool(on)
        self.active = on
        self.panel.setVisible(on)
        if on:
            self._update_selection_controls(False)
            if self.sel.is_defined() and self.profile is None:
                self._request_profile()
            self._request_preview()
        else:
            self._profile_timer.stop()
            self._preview_timer.stop()
            self._preview_serial += 1
            self._drag = None
            self.patch.setPixmap(QPixmap())
            try:
                self.dlg.view.viewport().unsetCursor()
            except Exception:
                pass
            self._overlay_changed()

    def overlay_changed(self):
        if not self._closed:
            self._overlay_changed()

    def image_changed(self):
        """The working image changed (a heal, line, banding pass, eraser
        stroke, undo or redo): what was measured on it no longer holds."""
        if self._closed:
            return
        self._invalidate()
        self._profile_pending = False
        if self.active and self.sel.is_defined():
            self._request_profile()
        else:
            self._refresh_plot()

    def display_changed(self):
        """The preview stretch was rebuilt: re-render the patch with it."""
        if not self._closed and self.active:
            self._request_preview()

    def defaults(self):
        """Every setting back to its factory value (the dialog's Reset)."""
        if self._closed:
            return
        self.st = hb.HaloSettings()
        self._auto_strength = None
        self._texture = None
        self._texture_key = None
        self._save_settings()
        self._update_all_controls()
        if self.sel.is_defined():
            self._request_profile()
        else:
            self._refresh_plot()
        self._note("Settings back to their factory values.")

    def shutdown(self):
        if self._closed:
            return
        self._save_settings()
        for t in (getattr(self, "_profile_timer", None), getattr(self, "_preview_timer", None)):
            if t is not None:
                t.stop()
        self._profile_serial += 1
        self._preview_serial += 1
        self._texture_serial += 1
        self._blast_serial += 1
        self._closed = True
        self.profile = None
        self._texture = None

    # ── state <-> controls
    def _update_all_controls(self):
        self._updating = True
        try:
            st = self.st
            self.c_sigma.setValue(st.sigma)
            self.c_extent.setValue(st.extent)
            self.cb_fit.setChecked(st.ring_fit)
            self.cb_sharp.setChecked(st.sharp_rim)
            self.cb_azi.setChecked(st.azimuthal)
            self.cb_profmask.setChecked(st.profile_mask)
            self.cb_showmask.setChecked(self.show_mask)
            self.cb_starmodel.setChecked(st.star_model)
            self.cb_protect.setChecked(st.star_protection)
            self.c_star_r.setValue(st.star_radius)
            self.c_star_s.setValue(st.star_sigma)
            self.cb_subtract.setChecked(st.subtracts)
            self.c_strength.setValue(st.strength)
            self.c_tail.setValue(st.tail)
            self.cb_texture.setChecked(st.texture)
            self.c_texture.setValue(st.texture_amount)
            self.c_mid.setValue(st.midtones[0])
            self.cb_circle.setChecked(self.sel.circular)
        finally:
            self._updating = False
        self._refresh_enabled()
        self._update_selection_controls(False)

    def _refresh_enabled(self):
        st = self.st
        sub = st.subtracts
        for w in (self.c_strength, self.c_tail):
            w.setEnabled(sub)
        self.cb_texture.setEnabled(sub)
        self.c_texture.setEnabled(sub and st.texture)
        if not (sub and st.texture):
            self.texture_label.setText("")
        self.c_mid.setEnabled(not sub)
        self.cb_profmask.setEnabled(not sub)
        self.cb_azi.setEnabled(sub or st.profile_mask)
        self.c_sigma.setEnabled(not sub and not st.profile_mask)
        self.cb_sharp.setEnabled(st.ring_fit)
        defined = self.sel.is_defined()
        self.btn_autofit.setEnabled(defined and not self._busy)
        self.btn_blast.setEnabled(defined and not self._busy)
        self.btn_center.setEnabled(defined)
        self.btn_clear.setEnabled(defined)
        if sub:
            self.plot_legend.setText(self.tr("white: measured excess · green: what will be subtracted"))
        elif st.profile_mask:
            self.plot_legend.setText(self.tr("white: measured excess · green: profile mask"))
        else:
            self.plot_legend.setText(self.tr("white: measured excess · green: feathered ellipse mask"))

    def _update_selection_controls(self, changed: bool):
        s = self.sel
        self._updating = True
        try:
            self.ed["left"].setValue(int(s.L))
            self.ed["right"].setValue(int(s.R))
            self.ed["top"].setValue(int(s.T))
            self.ed["bottom"].setValue(int(s.B))
            self.ed["angle"].setValue(int(round(s.angle_degrees())))
            self.ed["angle"].setEnabled(not s.circular)
            self.sp_starx.setValue(s.star_off_x)
            self.sp_stary.setValue(s.star_off_y)
            self.cb_circle.setChecked(s.circular)
        finally:
            self._updating = False
        self.sel_label.setText(s.describe() or self.tr("No halo marked."))
        self._overlay_changed()
        self._refresh_enabled()
        if changed:
            self._request_profile(_PROFILE_DRAG_DEBOUNCE_MS if self._drag else _PROFILE_DEBOUNCE_MS)

    def _set(self, name, value, profile=False):
        if self._updating:
            return
        setattr(self.st, name, value)
        if name == "star_radius":
            self._overlay_changed()
        self._refresh_enabled()
        self._save_settings()
        if profile:
            self._request_profile()
        else:
            self._refresh_plot()
            self._request_preview()

    def _on_midtones(self, v):
        if self._updating:
            return
        self.st.midtones = [float(v)]
        self._save_settings()
        self._refresh_plot()
        self._request_preview()

    def _on_coord(self, name, v):
        if self._updating:
            return
        s = self.sel
        if name == "left":
            s.set_left(v)
        elif name == "right":
            s.set_right(v)
        elif name == "top":
            s.set_top(v)
        elif name == "bottom":
            s.set_bottom(v)
        elif name == "angle":
            s.set_angle_degrees(v)
        self._update_selection_controls(True)

    def _on_circle(self, on):
        if self._updating:
            return
        self.sel.set_circular(on)
        self._update_selection_controls(True)

    def _on_star_offset(self):
        if self._updating:
            return
        self.sel.set_star_offset(self.sp_starx.value(), self.sp_stary.value())
        self._update_selection_controls(True)

    def _center_star(self):
        self.sel.set_star_offset(0, 0)
        self._update_selection_controls(True)

    def _on_live_toggled(self, on):
        self.live_preview = bool(on)
        self._request_preview()

    def _on_hide_toggled(self, on):
        self.hide_marking = bool(on)
        self._overlay_changed()

    def _on_show_mask(self, on):
        if self._updating:
            return
        self.show_mask = bool(on)
        self._request_preview()

    def _clear_marking(self):
        self.sel.clear()
        self._invalidate()
        self._update_selection_controls(False)
        self._refresh_plot()
        self.profile_box.setText(self.tr("Mark a halo on the preview to measure it."))
        self._request_preview()

    # ── overlay
    def _overlay_changed(self):
        s = self.sel
        show = self.active and s.is_defined() and not self.hide_marking
        for it in (self._ell_item, self._center_item, *self._handles.values()):
            it.setVisible(show)
        star_show = show and self.st.star_radius > 0
        self._star_item.setVisible(star_show)
        self._star_handle.setVisible(star_show)
        self.patch.setVisible(self.active)
        if not show:
            return
        cx, cy, a, b = s.center_x(), s.center_y(), s.semi_x(), s.semi_y()
        c, sn = math.cos(s.phi), math.sin(s.phi)
        path = QPainterPath()
        for k in range(97):
            t = 2 * math.pi * k / 96
            u, v = a * math.cos(t), b * math.sin(t)
            pt = QPointF(cx + u * c - v * sn, cy + u * sn + v * c)
            if k == 0:
                path.moveTo(pt)
            else:
                path.lineTo(pt)
        self._ell_item.setPath(path)
        arm = 4.0 / self._zoom()
        cp = QPainterPath()
        cp.moveTo(cx - arm, cy)
        cp.lineTo(cx + arm, cy)
        cp.moveTo(cx, cy - arm)
        cp.lineTo(cx, cy + arm)
        self._center_item.setPath(cp)
        for name, x, y in s.axis_points():
            self._handles[name].setPos(x, y)
        sx, sy = s.star_x(), s.star_y()
        r = self.st.star_radius
        sp = QPainterPath()
        sp.addEllipse(QPointF(sx, sy), r, r)
        self._star_item.setPath(sp)
        self._star_handle.setPos(sx, sy)

    def _hit(self, p: QPointF):
        s = self.sel
        if not s.is_defined():
            return None
        z = self._zoom()
        best, bd = None, None

        def consider(name, x, y, grab_scene):
            nonlocal best, bd
            if abs(p.x() - x) > grab_scene or abs(p.y() - y) > grab_scene:
                return
            d = (p.x() - x) ** 2 + (p.y() - y) ** 2
            if best is None or d < bd:
                best, bd = name, d

        def grab(semi):
            px = max(_HANDLE_PX, min(_GRAB_PX, 0.5 * semi * z))
            return px / z

        if self.st.star_radius > 0 and not self.hide_marking:
            consider("star", s.star_x(), s.star_y(), grab(min(s.semi_x(), s.semi_y())))
        for name, x, y in s.axis_points():
            semi = s.semi_x() if name in ("left", "right") else s.semi_y()
            consider(name, x, y, grab(semi))
        if best is not None:
            return best
        return "move" if s.contains(p.x(), p.y()) else None

    def _cursor_for(self, what):
        if what is None:
            return Qt.CursorShape.CrossCursor if not self.sel.is_defined() else Qt.CursorShape.ArrowCursor
        if what == "move":
            return Qt.CursorShape.SizeAllCursor
        if what == "star":
            return Qt.CursorShape.PointingHandCursor
        cx, cy = self.sel.center_x(), self.sel.center_y()
        for name, x, y in self.sel.axis_points():
            if name == what:
                ang = math.degrees(math.atan2(y - cy, x - cx)) % 180
                if ang < 22.5 or ang >= 157.5:
                    return Qt.CursorShape.SizeHorCursor
                if ang < 67.5:
                    return Qt.CursorShape.SizeFDiagCursor
                if ang < 112.5:
                    return Qt.CursorShape.SizeVerCursor
                return Qt.CursorShape.SizeBDiagCursor
        return Qt.CursorShape.ArrowCursor

    def mouse_press(self, p: QPointF, mods):
        if self._busy or self._closed:
            return
        s = self.sel
        what = self._hit(p)
        if what is None and not s.is_defined():
            self._drag = "create"
            self._drag_anchor = (p.x(), p.y())
            s.set_bounds(p.x(), p.x(), p.y(), p.y())
            return
        if what == "move":
            self._drag_grab = (p.x() - s.L, p.y() - s.T)
        self._drag = what

    def mouse_move(self, p: QPointF, mods, pressed: bool):
        if self._closed:
            return
        if not pressed or self._drag is None:
            try:
                self.dlg.view.viewport().setCursor(self._cursor_for(self._hit(p)))
            except Exception:
                pass
            return
        s = self.sel
        d = self._drag
        if d == "star":
            s.set_star_position(p.x(), p.y())
        elif d == "move":
            s.move_to(p.x() - self._drag_grab[0], p.y() - self._drag_grab[1])
        elif d == "create":
            s.set_bounds_from_anchor(self._drag_anchor[0], self._drag_anchor[1], p.x(), p.y())
        elif d in ("left", "right", "top", "bottom"):
            keep = bool(mods & Qt.KeyboardModifier.ShiftModifier)
            self._drag = s.set_axis_from_point(d, p.x(), p.y(), keep)
        self._update_selection_controls(True)

    def mouse_release(self):
        if self._drag is not None:
            self._drag = None
            if self.sel.is_defined():
                self._request_profile(_PROFILE_DEBOUNCE_MS)
            else:
                self._update_selection_controls(False)

    # ── measurement
    def _invalidate(self):
        self.profile = None
        self._texture = None
        self._texture_key = None
        self._auto_strength = None
        self._profile_serial += 1
        self.patch.setPixmap(QPixmap())

    def _request_profile(self, delay_ms=_PROFILE_DEBOUNCE_MS):
        self._refresh_plot()
        self._profile_timer.stop()
        if self.sel.is_defined() and self.active:
            self._profile_pending = True
            self._profile_timer.start(int(delay_ms))
        else:
            self._profile_pending = False
            if not self.sel.is_defined():
                self.profile = None
            self._refresh_plot()

    def _run(self, kind, serial, fn, *args):
        job = _Job(kind, serial, fn, *args)
        job.signals.done.connect(self._job_done)
        self._jobs.append(job.signals)
        self._pool.start(job)

    def _measure_profile(self):
        img3 = self._img3()
        if self._closed or img3 is None or not self.sel.is_defined():
            return
        self._profile_serial += 1
        st = self.st
        self._run("profile", self._profile_serial, hb.measure, img3, self.sel.clone(), st.extent,
                  st.ring_fit, st.star_model, st.star_radius, st.sharp_rim)

    def _job_done(self, kind, serial, res, err):
        sig = self.sender()
        if sig in self._jobs:
            self._jobs.remove(sig)
        if self._closed:
            return
        if kind == "profile":
            if serial != self._profile_serial:
                return
            self._profile_pending = False
            if err is not None:
                self._note(f"Could not measure the radial profile: {err}")
                res = None
            self.profile = res
            self._texture = None
            self._texture_key = None
            self.profile_box.setText("\n".join(hb.describe_profile(res, self.st)))
            self._refresh_plot()
            self._request_preview()
        elif kind == "preview":
            if serial != self._preview_serial or not self.active:
                return
            if err is not None:
                self._note(f"Preview failed: {err}")
                self.patch.setPixmap(QPixmap())
                return
            self._show_patch(res)
        elif kind == "texture":
            if serial != self._texture_serial:
                return
            tex, reason, key = res if res is not None else (None, str(err), None)
            self._texture = tex
            self._texture_key = key
            if tex is None:
                self.texture_label.setText(self.tr("not reduced"))
                if reason:
                    self._note(f"Texture not reduced - {reason}.")
            else:
                self.texture_label.setText(self.tr("from {0:.1f}x the background").format(tex.ratio[0]))
                if reason:
                    self._note(f"Texture {reason}.")
            self._request_preview()
        elif kind == "blast":
            self._blast_done(serial, res, err)

    def _table(self) -> Optional[hb.HaloTable]:
        return hb.current_table(self.profile, self.st)

    def _refresh_plot(self):
        tb = self._table() if self.profile is not None else None
        semi = self.sel.semi_x() if self.sel.is_defined() else 0.0
        if tb is None and self.st.subtracts:
            semi = 0.0
        self.plot.set_data(self.profile, tb, semi, self.st.sigma,
                           hb.star_radius_for(self.st, tb), hb.star_sigma_for(self.st, tb))
        if self.profile is not None:
            self.profile_box.setText("\n".join(hb.describe_profile(self.profile, self.st)))

    # ── preview
    def _needs_composite(self) -> bool:
        if not self.active or not self.sel.is_defined():
            return False
        sub = self.st.subtracts
        if sub and self.profile is None:
            return False
        if self.show_mask:
            return True
        if not self.live_preview:
            return False
        return (self.st.strength > 0 or self.st.texturing) if sub else abs(self.st.midtones[0] - 0.5) > 1e-9

    def _request_preview(self):
        if self._closed:
            return
        self._preview_timer.stop()
        self._preview_timer.start(_PREVIEW_DEBOUNCE_MS)

    def _texture_wanted_key(self):
        s = self.sel
        st = self.st
        return (self._profile_serial, s.L, s.R, s.T, s.B, round(s.phi, 5), round(s.star_off_x, 4),
                round(s.star_off_y, 4), st.star_radius, st.star_model, st.star_protection, st.star_sigma,
                st.azimuthal, st.tail, st.strength, st.texture_amount)

    def _update_preview_now(self):
        self._preview_serial += 1
        img3 = self._img3()
        if self._closed or img3 is None or not self._needs_composite() or self._profile_pending:
            self.patch.setPixmap(QPixmap())
            return
        tb = self._table()
        st = hb.HaloSettings.from_dict(self.st.to_dict())
        tex = None
        if st.texturing and self.live_preview and not self.show_mask and tb is not None:
            key = self._texture_wanted_key()
            if key != self._texture_key:
                self._texture_serial += 1
                self.texture_label.setText(self.tr("computing…"))
                self._run("texture", self._texture_serial, _texture_job, img3, self.sel.clone(), st, tb, key)
            else:
                tex = self._texture
        self._run("preview", self._preview_serial, _preview_job, img3, self.sel.clone(), st, tb, tex,
                  self.show_mask, self._stretch_params())

    def _show_patch(self, res):
        if res is None:
            self.patch.setPixmap(QPixmap())
            return
        x0, y0, rgb = res
        self.patch.setPixmap(self.dlg._np_to_qpix(rgb))
        self.patch.setPos(x0, y0)

    # ── auto fit
    def _auto_fit(self):
        img3 = self._img3()
        if img3 is None or not self.sel.is_defined():
            return
        self.btn_autofit.setEnabled(False)
        try:
            res = hb.auto_fit(img3, self.sel.clone(), self.st.method)
        except Exception as e:
            self._note(f"*** Auto fit failed: {e}")
            self.btn_autofit.setEnabled(True)
            return
        self.btn_autofit.setEnabled(True)
        for n in res["notes"]:
            self._note("* " + n)
        if not res["ok"]:
            return
        s = self.sel
        s.set_bounds(res["L"], res["R"], res["T"], res["B"])
        if res["angle_deg"] is not None and not s.circular:
            s.set_angle_degrees(res["angle_deg"])
        if res["sigma"] is not None:
            self.st.sigma = float(res["sigma"])
        if res["midtone_linked"] is not None:
            self.st.midtones = [float(res["midtone_linked"])]
        if res["strength"] is not None:
            prior = self.st.strength
            if self._auto_strength is not None and self.st.strength == self._auto_strength[0]:
                prior = self._auto_strength[1]
            self._auto_strength = (res["strength"], prior)
            if self.st.azimuthal:
                self._note('* The sector model already follows each direction\'s own brightness, so '
                           'Strength was left as it is. Clearing "Follow rim" puts the fitted value in.')
            else:
                self.st.strength = float(res["strength"])
        else:
            self._auto_strength = None
        if res["star_x"] is not None and res["star_y"] is not None:
            s.set_star_position(res["star_x"], res["star_y"])
            if res["star_radius"] is not None:
                self.st.star_radius = float(min(hb.MAX_STAR_RADIUS, res["star_radius"]))
        self._note(f"Auto fit: {s.describe()}")
        self._save_settings()
        self._update_all_controls()
        self._update_selection_controls(True)

    # ── blast
    def _set_busy(self, on: bool):
        self._busy = on
        try:
            # the other modes' workers disable the whole dialog the same way
            self.dlg.setEnabled(not on)
            if on:
                self.dlg.setCursor(Qt.CursorShape.WaitCursor)
            else:
                self.dlg.unsetCursor()
        except Exception:
            pass
        self._refresh_enabled()

    def has_unblasted_halo(self) -> bool:
        """True when a marking would change pixels but has not been blasted yet.

        Live preview only overlays that correction; Apply to Document writes
        dlg._image, which still holds the pre-blast pixels until Blast Halo.
        """
        if not self.active or not self.sel.is_defined():
            return False
        st = self.st
        if st.subtracts:
            return self.profile is not None and (st.strength > 0 or st.texturing)
        return abs(st.midtones[0] - 0.5) > 1e-9

    def blast_into_image_sync(self) -> tuple[bool, str]:
        """Blast the current marking into dlg._image on this thread.

        Used by Apply to Document when a halo is still only in the live
        preview. Returns (ok, error_message).
        """
        img3 = self._img3()
        if img3 is None or not self.sel.is_defined():
            return False, self.tr("No halo is marked.")
        if self._profile_pending:
            self._profile_timer.stop()
            self._profile_serial += 1
            st = self.st
            try:
                self.profile = hb.measure(img3, self.sel, st.extent, st.ring_fit, st.star_model,
                                          st.star_radius, st.sharp_rim)
            except Exception as e:
                self.profile = None
                return False, self.tr("Could not measure the radial profile: {0}").format(e)
            self._profile_pending = False
            self._refresh_plot()
        tb = self._table()
        st = hb.HaloSettings.from_dict(self.st.to_dict())
        if st.subtracts and tb is None:
            return False, self.tr(
                "Subtracting the model needs a measured halo.\n\nMark a halo and let the radial "
                "profile settle - the model is that measurement.")
        if st.profile_mask and not st.subtracts and tb is None:
            return False, self.tr(
                "The profile mask needs a measured profile and a midtones balance other than 0.5.")
        tex = None
        if st.texturing and self._texture is not None and self._texture_key == self._texture_wanted_key():
            tex = self._texture
        try:
            blk, tex, reason, st = _blast_job(img3, self.sel.clone(), st, tb, tex)
        except Exception as e:
            return False, str(e)
        # invalidate any in-flight async blast so a late result cannot overwrite
        self._blast_serial += 1
        self._blast_done(self._blast_serial, (blk, tex, reason, st), None)
        return True, ""

    def _blast(self):
        img3 = self._img3()
        if img3 is None or self._busy or not self.sel.is_defined():
            return
        if self._profile_pending:
            self._profile_timer.stop()
            self._profile_serial += 1
            st = self.st
            try:
                self.profile = hb.measure(img3, self.sel, st.extent, st.ring_fit, st.star_model,
                                          st.star_radius, st.sharp_rim)
            except Exception as e:
                self._note(f"Could not measure the radial profile: {e}")
                self.profile = None
            self._profile_pending = False
            self._refresh_plot()
        tb = self._table()
        st = self.st
        if st.subtracts and tb is None:
            QMessageBox.warning(self.dlg, self.tr("Halo Blaster"), self.tr(
                "Subtracting the model needs a measured halo.\n\nMark a halo and let the radial profile settle - "
                "the model is that measurement."))
            return
        if st.profile_mask and not st.subtracts and tb is None:
            QMessageBox.warning(self.dlg, self.tr("Halo Blaster"), self.tr(
                "The profile mask needs a measured profile and a midtones balance other than 0.5.\n\nMark a halo, "
                "let the radial profile settle, and move the midtones slider."))
            return
        for w in hb.warnings_for(st, self.profile, tb):
            self._note("** " + w)
        tex = None
        if st.texturing and self._texture is not None and self._texture_key == self._texture_wanted_key():
            tex = self._texture
        self._blast_serial += 1
        self._set_busy(True)
        self._run("blast", self._blast_serial, _blast_job, img3, self.sel.clone(),
                  hb.HaloSettings.from_dict(st.to_dict()), tb, tex)

    def _blast_done(self, serial, res, err):
        if serial != self._blast_serial:
            return
        self._set_busy(False)
        d = self.dlg
        if err is not None or res is None or getattr(d, "_image", None) is None:
            if err is not None:
                QMessageBox.critical(d, self.tr("Halo Blaster"), self.tr("Failed to blast the halo:\n{0}").format(err))
            return
        blk, tex, reason, st = res
        if reason:
            if tex is None:
                self._note(f"** Texture not reduced - {reason}.")
            else:
                self._note(f"** Texture {reason}.")
        bh, bw = blk.data.shape[:2]
        y0, x0 = int(blk.y0), int(blk.x0)
        pre = (y0, x0, d._image[y0:y0 + bh, x0:x0 + bw].copy())
        # a mono image computed on one channel fills all three
        d._image[y0:y0 + bh, x0:x0 + bw, :] = np.clip(blk.data, 0.0, 1.0)
        d._push_undo(pre)
        if st.subtracts:
            msg = f"Model subtracted at strength {st.strength:.3f}"
            if tex is not None:
                msg += f", texture brought from {tex.ratio[0]:.1f}x the background annulus toward it"
        else:
            msg = f"Midtones {st.midtones[0]:.4f} applied"
        self._note(msg + ".")
        if blk.clamped > 0:
            self._note(f"** {blk.clamped} pixels would have gone below zero and were clamped. The model is stronger "
                       "than the data under it - lower the strength, or check the background.")
        self.sel.clear()
        self._invalidate()
        self.profile_box.setText(self.tr("Mark a halo on the preview to measure it."))
        self._update_selection_controls(False)
        self._refresh_plot()
        # the preview (and with it display_changed) last: the marking is gone
        d._update_display_autostretch()


# ──────────────────────────────────────────────────────────────────────────────
# Worker functions (run off the GUI thread)
# ──────────────────────────────────────────────────────────────────────────────
def _texture_job(img3, sel, st, tb, key):
    tex, reason = hb.compute_texture(img3, sel, st, tb)
    return tex, reason, key


def _blast_job(img3, sel, st, tb, tex):
    reason = None
    if st.texturing and tex is None:
        tex, reason = hb.compute_texture(img3, sel, st, tb)
    blk = hb.correct_block(img3, sel, st, tb, texture=tex)
    return blk, tex, reason, st


def _preview_job(img3, sel, st, tb, tex, show_mask, stretch):
    raster = hb.correction_raster(img3.shape, sel, st, tb)
    if raster is None:
        return None
    if show_mask:
        x0, y0 = raster.x0, raster.y0
        h, w = raster.height, raster.width
        crop = img3[y0:y0 + h, x0:x0 + w, :]
        disp = _stretch_block(crop, stretch)
        scale = 1.0
        if st.subtracts and tb is not None and tb.peak > 0:
            scale = 1.0 / tb.peak
        k = 1.0 - np.minimum(1.0, np.maximum(0.0, raster.data) * scale)
        return x0, y0, disp * k[..., None]
    blk = hb.correct_block(img3, sel, st, tb, texture=tex, raster=raster)
    return blk.x0, blk.y0, _stretch_block(blk.data, stretch)


def _stretch_block(a3, stretch):
    """A block through the preview's stretch (the same measured parameters as
    the whole image), or as is when the preview is not stretched."""
    a = a3
    if stretch is not None:
        try:
            from setiastro.saspro.widgets.before_after import apply_display_stretch
            a = apply_display_stretch(a3 if a3.shape[2] != 1 else a3[..., 0], stretch)
        except Exception:
            a = a3
    a = np.asarray(a, np.float32)
    if a.ndim == 2:
        a = a[..., None]
    if a.shape[2] == 1:
        a = np.repeat(a, 3, axis=2)
    return np.ascontiguousarray(a[..., :3])
