#saspro/nbtorgb_stars.py
from __future__ import annotations

import os
import re
import threading
import weakref

import numpy as np
from numba import njit

from PyQt6.QtCore import QSettings, Qt, QThread, QTimer, pyqtSignal
from PyQt6.QtGui import QIcon
from PyQt6.QtWidgets import (
    QCheckBox, QComboBox, QFileDialog, QGridLayout, QHBoxLayout, QLabel, QMessageBox, QPushButton,
    QSlider, QVBoxLayout, QWidget
)

# Legacy I/O (same used elsewhere in SASpro)
from setiastro.saspro.legacy.image_manager import load_image as legacy_load_image

from setiastro.saspro.help_support import make_help_button
from setiastro.saspro.thread_keeper import start_owned_thread
from setiastro.saspro.view_drop import install_view_drop
from setiastro.saspro.widgets.factory_reset import make_reset_button, restore_controls, snapshot_controls
from setiastro.saspro.widgets.guide_hint import point_at
from setiastro.saspro.widgets.image_utils import run_row_blocks
from setiastro.saspro.widgets.theme_colors import soft_text
from setiastro.saspro.widgets.viewport_preview import ViewportPreview


# ---------------------------------------------------------------------------
# The combine, per pixel: mix -> star stretch -> SCNR -> saturation.
#
# One pass over the rows instead of a full-size array per stage, so the preview
# can follow a slider. It gives exactly the pixels of the stages it replaced
# (numpy mixing and stretch, applySCNR_numba, adjust_saturation_numba), which
# is why _saturate repeats that kernel's source, fastmath included.
# It holds no numba threads of its own: run_row_blocks calls it from Python
# threads, so the preview and a push can run at the same time on every platform.
# ---------------------------------------------------------------------------

@njit(fastmath=True, cache=True)
def _saturate(r, g, b, saturation_factor):
    """One pixel of legacy.numba_utils.adjust_saturation_numba."""
    max_val = max(r, g, b)
    min_val = min(r, g, b)
    delta = max_val - min_val

    if delta == 0:
        h = 0
    elif max_val == r:
        h = (60 * ((g - b) / delta) + 360) % 360
    elif max_val == g:
        h = (60 * ((b - r) / delta) + 120) % 360
    else:
        h = (60 * ((r - g) / delta) + 240) % 360

    s = (delta / max_val) if max_val != 0 else 0
    s *= saturation_factor
    s = min(max(s, 0.0), 1.0)

    if s == 0:
        return np.float32(max_val), np.float32(max_val), np.float32(max_val)
    c = s * max_val
    x_val = c * (1 - abs((h / 60) % 2 - 1))
    m = max_val - c
    if 0 <= h < 60:
        r1, g1, b1 = c, x_val, 0.0
    elif 60 <= h < 120:
        r1, g1, b1 = x_val, c, 0.0
    elif 120 <= h < 180:
        r1, g1, b1 = 0.0, c, x_val
    elif 180 <= h < 240:
        r1, g1, b1 = 0.0, x_val, c
    elif 240 <= h < 300:
        r1, g1, b1 = x_val, 0.0, c
    else:
        r1, g1, b1 = c, 0.0, x_val
    return np.float32(r1 + m), np.float32(g1 + m), np.float32(b1 + m)


@njit(cache=True)
def _unit(v):
    """np.clip(v, 0, 1)."""
    if v < np.float32(0.0):
        return np.float32(0.0)
    if v > np.float32(1.0):
        return np.float32(1.0)
    return v


def _star_rows(ra, rb, ga, gb, bb, mix, rest, stretch, t, t1, saturate, sat, out, out8, y0, y1):
    """Rows y0:y1. R = (ra + rb)/2, G = mix*ga + rest*gb, B = bb, each stretched by
    t*x / (t1*x + 1). Written to `out` (float32) and `out8` (uint8), where they have rows."""
    half, one, top = np.float32(0.5), np.float32(1.0), np.float32(255.0)
    floats, bytes8 = out.shape[0] > 0, out8.shape[0] > 0
    for y in range(y0, y1):
        for x in range(ra.shape[1]):
            r = _unit(half * ra[y, x] + half * rb[y, x])
            g = _unit(mix * ga[y, x] + rest * gb[y, x])
            b = _unit(bb[y, x])
            if stretch:
                r = _unit((r * t) / (t1 * r + one))
                g = _unit((g * t) / (t1 * g + one))
                b = _unit((b * t) / (t1 * b + one))
            g = np.float32(min(g, (r + b) / 2))
            if saturate:
                r, g, b = _saturate(r, g, b, sat)
            r, g, b = _unit(r), _unit(g), _unit(b)
            if floats:
                out[y, x, 0], out[y, x, 1], out[y, x, 2] = r, g, b
            if bytes8:
                out8[y, x, 0] = np.uint8(r * top)
                out8[y, x, 1] = np.uint8(g * top)
                out8[y, x, 2] = np.uint8(b * top)


_kernel = None
_kernel_lock = threading.Lock()


def _star_kernel():
    """_star_rows compiled, on first use and not at import: the first time ever takes seconds.
    One signature for whole planes and strided pieces of them."""
    global _kernel
    with _kernel_lock:
        if _kernel is None:
            _kernel = njit("void(f4[:,:],f4[:,:],f4[:,:],f4[:,:],f4[:,:],f4,f4,b1,f4,f4,b1,f8,"
                           "f4[:,:,::1],u1[:,:,::1],i8,i8)", nogil=True, cache=True)(_star_rows)
        return _kernel


def star_planes(ha, oiii, sii, osc):
    """The five planes _star_rows mixes, or None while there is too little to combine:
    R = (1st + 2nd)/2, G = ratio*3rd + (1 - ratio)*4th, B = 5th. A color image is the base
    when there is one, and the narrowband images are mixed into it."""
    if osc is not None:
        r, g, b = (osc, osc, osc) if osc.ndim == 2 else (osc[..., 0], osc[..., 1], osc[..., 2])
        return (r, sii if sii is not None else r, ha if ha is not None else r, g,
                oiii if oiii is not None else b)
    if ha is None or oiii is None:
        return None
    return ha, sii if sii is not None else ha, ha, oiii, oiii


def combine_stars(planes, ratio, star_stretch, stretch_k, sat, *, floats=False, bytes8=False):
    """(float32 image or None, its 8-bit display version or None) of star_planes()."""
    h, w = planes[0].shape
    run = _star_kernel()
    out = np.empty((h if floats else 0, w, 3), np.float32)
    out8 = np.empty((h if bytes8 else 0, w, 3), np.uint8)
    t = 3.0 ** float(stretch_k)
    args = (*planes, np.float32(ratio), np.float32(1.0 - float(ratio)), bool(star_stretch),
            np.float32(t), np.float32(t - 1.0), abs(float(sat) - 1.0) > 1e-3, float(sat), out, out8)
    run_row_blocks(h, lambda y0, y1: run(*args, y0, y1), block=max(16, (1 << 17) // max(1, w)))
    return (out if floats else None), (out8 if bytes8 else None)


def _describe_nbrgb_stars(pc: dict | None, title: str) -> None:
    """Process-console lines for a pushed NB→RGB Stars composite: the
    combine_stars math with the inputs and settings of the combine that made it
    (no pixels read)."""
    try:
        if not pc:
            return
        from setiastro.saspro.process_console import detail
        r = float(pc["ratio"])
        if pc.get("OSC"):
            osc = "OSC" if pc.get("osc_mono") else None
            Ro, Go, Bo = (osc, osc, osc) if osc else ("R_osc", "G_osc", "B_osc")
            sii = "SII" if pc.get("SII") else Ro
            ha = "Ha" if pc.get("Ha") else Ro
            oiii = "OIII" if pc.get("OIII") else Bo
            R = Ro if sii == Ro else f"0.5·{Ro} + 0.5·{sii}"
            G = f"{r:.2f}·{ha} + {1.0 - r:.2f}·{Go}"
            used = ["OSC" + (" (mono)" if osc else "")] + [k for k in ("Ha", "OIII", "SII") if pc.get(k)]
        else:
            sii = "SII" if pc.get("SII") else "Ha"
            R = "Ha" if sii == "Ha" else "0.5·Ha + 0.5·SII"
            G = f"{r:.2f}·Ha + {1.0 - r:.2f}·OIII"
            oiii = "OIII"
            used = [k for k in ("Ha", "OIII", "SII") if pc.get(k)]
        lines = [
            f"R = {R},   G = {G},   B = {oiii},   clipped to [0, 1]",
            f"inputs: {', '.join(used)} · Ha ratio r = {r:.2f}",
        ]
        if pc.get("star_stretch"):
            k = float(pc["stretch_k"])
            lines.append(f"star stretch: x ← t·x / ((t − 1)·x + 1),  t = 3^k = 3^{k:.2f} = {3.0 ** k:.5g}")
        else:
            lines.append("star stretch: off")
        lines.append("SCNR (average neutral): G ← min(G, (R + B)/2)")
        s = float(pc["sat"])
        if abs(s - 1.0) > 1e-3:
            lines.append(f"saturation: HSV S ← clip(S·{s:.2f}, 0, 1), H and V kept;  out = clip(·, 0, 1)")
        else:
            lines.append(f"saturation ×{s:.2f}: skipped;  out = clip(·, 0, 1)")
        lines.append(f"→ new view '{title}'")
        detail(*lines)
    except Exception:
        pass


class _NBCombineJob(QThread):
    """A full-size combine off the GUI thread: fn(**kwargs) -> dict through
    `ready` ({"error": text} if it raised). No parent: started with
    thread_keeper.start_owned_thread, so the window may close mid-run."""
    ready = pyqtSignal(object)

    def __init__(self, fn, kwargs):
        super().__init__(None)
        self._fn = fn
        self._kwargs = kwargs

    def run(self):
        try:
            out = self._fn(**self._kwargs)
        except Exception as e:
            out = {"error": str(e) or type(e).__name__}
        self._kwargs = None
        self.ready.emit(out)


class _SlotCombo(QComboBox):
    """A slot's list of open views. It asks for a fresh list each time it opens."""
    about_to_open = pyqtSignal()

    def showPopup(self):
        self.about_to_open.emit()
        super().showPopup()


class NBtoRGBStars(QWidget):
    """
    SASpro version of NB→RGB Stars:
    - Ha/OIII/SII mono (any subset) and/or a color stars image, filled from the open
      stars-only views
    - Ha↔OIII ratio, optional star stretch, saturation
    - A preview that follows every change; there is nothing to click
    - Push final to a new view via DocManager, with the inputs' header

    The preview: _pixels() hands ViewportPreview the region on screen, from the finished
    full-size result (_shown) when it is up to date, else worked out on the spot from the
    inputs. _settle() makes the full-size one in a worker once the settings rest.
    """
    # input -> the slot name nb_filter_names.palette_slot_for() gives an image for it
    SLOTS = {"Ha": "ha", "OIII": "oiii", "SII": "sii", "OSC": None}
    FILTER_NAME = "NB-RGB Stars"

    # Default adjustment values
    DEFAULT_RATIO        = 30    # Ha:OIII ratio  -> 0.30
    DEFAULT_STAR_STRETCH = True
    DEFAULT_STRETCH      = 500   # stretch factor -> 5.00
    DEFAULT_SAT          = 100   # saturation     -> 1.00x

    def __init__(self, doc_manager=None, parent=None, icon_path: str | None = None):
        super().__init__(parent)
        self.doc_manager = doc_manager
        self.setWindowTitle(self.tr("NB→RGB Stars"))

        if icon_path:
            try:
                self.setWindowIcon(QIcon(icon_path))
            except Exception:
                pass

        # inputs: float32 [0..1], mono ones 2-D; osc is (h, w, 3), or 2-D when it was mono
        self.ha = self.oiii = self.sii = self.osc = None
        self._planes = None                     # star_planes() of them, None = not ready
        self._src_meta: dict[str, tuple] = {}   # input -> (header, (h, w)), merged into the result's
        self._slot_src: dict[str, dict] = {}    # input -> {"title", "view" (weakref) or None for a file}
        self._slot_views: list = []             # weak references, in the order of the lists
        self._hands_off: set[str] = set()       # slots the user emptied: never filled by themselves

        # the preview
        self._rev = 0                           # bumped by every change of an input or a setting
        self._shown = None                      # the full-size 8-bit result ...
        self._shown_rev = -1                    # ... and the _rev it is for
        self._job = None                        # the combine running now ...
        self._job_is = (False, 0)               # ... (for a push, the _rev it is for)
        self._warm = False                      # the kernel is compiled: pieces can be made on the spot
        self._pushing = False
        self._settle_timer = QTimer(self)
        self._settle_timer.setSingleShot(True)
        self._settle_timer.setInterval(150)
        self._settle_timer.timeout.connect(self._settle)

        self._views_dm = None
        self._views_timer = QTimer(self)
        self._views_timer.setSingleShot(True)
        self._views_timer.setInterval(200)
        self._views_timer.timeout.connect(self._on_views_changed)

        self._settings = QSettings()
        self._persist_prefix = "nbtorgb_stars"
        self._geom_restored = False
        self._build_ui()
        self._factory = snapshot_controls(self, exclude=tuple(self._slots.values()))

    def _k(self, key: str) -> str:
        return f"{self._persist_prefix}/{key}"

    def _save_ui_state(self):
        # Don’t save until we have restored once (prevents default geometry overwriting saved one)
        if not self._geom_restored:
            return
        try:
            s = self._settings
            s.setValue(self._k("window_geometry"), self.saveGeometry())
            s.setValue(self._k("ratio"), int(self.sld_ratio.value()))
            s.setValue(self._k("star_stretch"), bool(self.chk_star_stretch.isChecked()))
            s.setValue(self._k("stretch"), int(self.sld_stretch.value()))
            s.setValue(self._k("sat"), int(self.sld_sat.value()))
        except Exception:
            pass

    def _restore_ui_state(self):
        try:
            s = self._settings
            g = s.value(self._k("window_geometry"), None)
            if g is not None:
                self.restoreGeometry(g)
            self.sld_ratio.setValue(int(s.value(self._k("ratio"), self.DEFAULT_RATIO)))
            self.chk_star_stretch.setChecked(bool(s.value(self._k("star_stretch"),
                                                          self.DEFAULT_STAR_STRETCH, type=bool)))
            self.sld_stretch.setValue(int(s.value(self._k("stretch"), self.DEFAULT_STRETCH)))
            self.sld_sat.setValue(int(s.value(self._k("sat"), self.DEFAULT_SAT)))
        except Exception:
            pass

    def showEvent(self, e):
        super().showEvent(e)
        if self._geom_restored:
            return

        def _after():
            if getattr(self, "_memory_released", False):
                return
            self._restore_ui_state()
            self._geom_restored = True
            self._follow_views()
            self._fill_empty_slots()
        QTimer.singleShot(0, _after)

    def closeEvent(self, e):
        try:
            self._save_ui_state()
        except Exception:
            pass
        try:
            self._release_memory()
        except Exception:
            pass
        super().closeEvent(e)

    def _release_memory(self):
        """Drop channel arrays and the preview so RAM can be reclaimed on close."""
        if getattr(self, "_memory_released", False):
            return
        self._memory_released = True
        self._unfollow_views()
        self._settle_timer.stop()
        self.ha = self.oiii = self.sii = self.osc = None
        self._planes = self._shown = None
        self._src_meta = {}
        self._slot_src = {}
        self.doc_manager = None
        try:
            self.preview.clear_image()
        except Exception:
            pass

        try:
            from setiastro.saspro.free_torch_memory import trim_process_memory
            trim_process_memory()
        except Exception:
            pass

    # ---------------- UI ----------------
    def _build_ui(self):
        from setiastro.saspro.shortcuts import ShortcutGrip
        from setiastro.saspro.stat_stretch_ui import SettingsCard, number_box, primary_button
        from setiastro.saspro.widgets.settings_scroll import SettingsScroll
        root = QHBoxLayout(self)
        root.setSpacing(10)

        # -------- left: the images and the settings, in cards that scroll when they must
        cards = QWidget()
        left = QVBoxLayout(cards)
        left.setContentsMargins(0, 0, 4, 0)
        left.setSpacing(8)

        # Images: one list of open views per input
        card = SettingsCard(self.tr("Stars-only images"))
        slots = QGridLayout()
        slots.setHorizontalSpacing(8)
        slots.setVerticalSpacing(6)
        slots.setColumnStretch(1, 1)
        self._slots: dict[str, _SlotCombo] = {}
        self._slot_tips = {
            "Ha": self.tr("The stars-only Ha image: the one Remove Stars makes from your Ha master. "
                          "Needed unless you use a color stars image."),
            "OIII": self.tr("The stars-only OIII image: the one Remove Stars makes from your OIII master. "
                            "Needed unless you use a color stars image."),
            "SII": self.tr(
                "Optional stars-only SII image. It is averaged 50/50 into red; "
                "without it, red comes from Ha (or the OSC red)."),
            "OSC": self.tr(
                "Optional stars-only color image from a one-shot-color camera. Its channels are the base: "
                "a loaded Ha is mixed into green, SII into red, and OIII replaces blue."),
        }
        for row, (which, text) in enumerate((("Ha", "Ha"), ("OIII", "OIII"), ("SII", "SII"),
                                             ("OSC", self.tr("Color stars")))):
            lab, cmb = QLabel(text), _SlotCombo()
            cmb.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            cmb.setMinimumContentsLength(12)
            cmb.setAccessibleName(text)
            lab.setBuddy(cmb)
            slots.addWidget(lab, row, 0)
            slots.addWidget(cmb, row, 1)
            self._slots[which] = cmb
            cmb.about_to_open.connect(self._refresh_slots)
            cmb.activated.connect(lambda i, which=which: self._on_slot_picked(which, i))
            # A view's ⧉ tab dropped on a slot loads it there, as picking it from the list does
            for w in (lab, cmb):
                w.setToolTip(self._slot_tips[which])
                install_view_drop(w, lambda dv, which=which: self._on_view_dropped(which, dv), hint=False)
        card.body.addLayout(slots)
        note = soft_text(QLabel(self.tr("Ha and OIII are enough, or a color stars image alone.")))
        note.setWordWrap(True)
        card.body.addWidget(note)
        row_btn = QHBoxLayout()
        self.btn_reload = QPushButton(self.tr("Reload from Views"))
        self.btn_reload.setToolTip(self.tr(
            "Reads the chosen views again, for example after you changed one, and looks for stars-only "
            "images among the open views for the slots that are empty."))
        self.btn_reload.clicked.connect(self._reload_from_views)
        self.btn_clear = QPushButton(self.tr("Clear Inputs"))
        self.btn_clear.setToolTip(self.tr("Unload all loaded images and clear the preview. Settings stay."))
        self.btn_clear.clicked.connect(self._clear_inputs)
        row_btn.addWidget(self.btn_reload)
        row_btn.addWidget(self.btn_clear)
        row_btn.addStretch(1)
        card.body.addLayout(row_btn)
        left.addWidget(card)

        def slider(grid, row, text, tip, top, value):
            """Name and number on one line, the slider under them."""
            lab, sld = QLabel(text), QSlider(Qt.Orientation.Horizontal)
            sld.setRange(0, top)
            sld.setValue(value)
            sld.setToolTip(tip)
            sld.setAccessibleName(text)
            lab.setToolTip(tip)
            box = number_box(sld)
            box.setAccessibleName(text)
            grid.addWidget(lab, 2 * row, 0)
            grid.addWidget(box, 2 * row, 1)
            grid.addWidget(sld, 2 * row + 1, 0, 1, 2)
            sld.valueChanged.connect(self._changed)
            return sld, (lab, sld, box)

        # Colors
        card = SettingsCard(self.tr("Star colors"))
        grid = QGridLayout()
        grid.setColumnStretch(0, 1)
        self.sld_ratio, _w = slider(grid, 0, self.tr("Ha:OIII ratio"), self.tr(
            "Share of Ha in the green channel; the rest is OIII (or the OSC green). "
            "Higher = warmer, yellower stars; lower = bluer. Default 0.30."), 100, self.DEFAULT_RATIO)
        self.sld_sat, _w = slider(grid, 1, self.tr("Saturation"), self.tr(
            "Color saturation of the final stars. 1.00 = unchanged, higher = more "
            "colorful, 0 = gray."), 300, self.DEFAULT_SAT)
        card.body.addLayout(grid)
        left.addWidget(card)

        # Star stretch
        card = SettingsCard(self.tr("Star stretch"))
        self.chk_star_stretch = QCheckBox(self.tr("Enable star stretch"))
        self.chk_star_stretch.setChecked(self.DEFAULT_STAR_STRETCH)
        self.chk_star_stretch.setToolTip(self.tr(
            "Brighten the stars with a curve whose strength is set by Stretch factor. "
            "Turn it off to keep the input brightness."))
        card.body.addWidget(self.chk_star_stretch)
        grid = QGridLayout()
        grid.setColumnStretch(0, 1)
        self.sld_stretch, self._stretch_row = slider(grid, 0, self.tr("Stretch factor"), self.tr(
            "Strength of the star stretch. Higher = brighter, more compressed stars; 0 = no change. "
            "Default 5.00. Used only when star stretch is on."), 800, self.DEFAULT_STRETCH)
        card.body.addLayout(grid)
        self.chk_star_stretch.toggled.connect(self._on_star_stretch_toggled)
        left.addWidget(card)
        left.addStretch(1)

        self.cards_scroll = SettingsScroll()
        self.cards_scroll.setWidget(cards)
        left_host = QWidget(self)
        lh = QVBoxLayout(left_host)
        lh.setContentsMargins(0, 0, 0, 0)
        lh.addWidget(self.cards_scroll, 1)
        self.btn_reset = make_reset_button(self)
        self.btn_reset.clicked.connect(lambda: restore_controls(self._factory))
        reset_row = QHBoxLayout()
        reset_row.addWidget(self.btn_reset)
        reset_row.addStretch(1)
        lh.addLayout(reset_row)
        # Grip + help: their own row at the bottom of the left column
        self.btn_doc_help = make_help_button("nb_rgb_stars", self)
        grip_row = QHBoxLayout()
        grip_row.setContentsMargins(0, 0, 0, 0)
        grip_row.addWidget(ShortcutGrip("nbtorgb", self))
        grip_row.addStretch(1)
        grip_row.addWidget(self.btn_doc_help)
        lh.addLayout(grip_row)
        # a fixed column: a long view name must not resize the preview
        left_host.setFixedWidth(max(320, cards.minimumSizeHint().width() + 20))
        root.addWidget(left_host, 0)

        # -------- right: the preview, which follows every change, and what to do with it
        right = QVBoxLayout()
        right.setContentsMargins(0, 0, 0, 0)
        bar = QHBoxLayout()
        self.status = QLabel("")
        self.status.setWordWrap(True)
        self.btn_push = primary_button(self.tr("Push Final to New View"))
        self.btn_push.setToolTip(self.tr(
            "Open these stars as a new image at full size, with the header and plate solution of the "
            "images they were made from."))
        self.btn_push.clicked.connect(self._push_final)
        bar.addWidget(self.status, 1)
        bar.addWidget(self.btn_push)
        right.addLayout(bar)
        self.preview = ViewportPreview(self._pixels, self)
        self.preview.setToolTip(self.tr("Mouse wheel zooms at the cursor; left-drag pans."))
        right.addWidget(self.preview, 1)
        right_host = QWidget(self)
        right_host.setLayout(right)
        root.addWidget(right_host, 1)

        self.zoom_bar = self.preview.zoom_bar_under(self)
        self.setMinimumSize(left_host.width() + 540, 480)
        scr = self.screen().availableGeometry()     # the first time; later the saved size
        self.resize(min(1240, int(scr.width() * 0.85)), min(800, int(scr.height() * 0.85)))
        self._refresh_slots()
        self._show_hint()

    def _on_star_stretch_toggled(self, on: bool):
        for w in self._stretch_row:
            w.setEnabled(on)
        self._changed()

    # ---------- the slots ----------
    def _refresh_slots(self, *_):
        """Fill every slot's list with the open views, keeping what each one holds."""
        views = self._list_open_views()
        self._slot_views = [weakref.ref(sub.widget()) for _t, sub in views]
        for which, cmb in self._slots.items():
            src = self._slot_src.get(which)
            held = src["view"]() if src and src["view"] is not None else None
            cmb.blockSignals(True)
            cmb.clear()
            cmb.addItem(self.tr("— none —"), "none")
            at = 0
            for n, (title, sub) in enumerate(views):
                cmb.addItem(title, f"view:{n}")
                if held is not None and sub.widget() is held:
                    at = cmb.count() - 1
                    src["title"] = title
            if src and not at:          # a file, or a view closed since: it stays loaded
                cmb.addItem(src["title"] if src["view"] is None else
                            self.tr("{0} (closed)").format(src["title"]), "kept")
                at = cmb.count() - 1
            cmb.insertSeparator(cmb.count())
            cmb.addItem(self.tr("From a file…"), "file")
            cmb.setCurrentIndex(at)
            cmb.blockSignals(False)
            tip = self._slot_tips[which]
            cmb.setToolTip(f"{src['title']}\n\n{tip}" if src else tip)

    def _on_slot_picked(self, which: str, i: int):
        key = str(self._slots[which].itemData(i) or "")
        if key == "none":
            self._hands_off.add(which)
            self._unload(which)
        elif key == "file":
            got = self._load_from_file(which)
            if got is not None:
                img, header, title = got
                self._store_channel(which, img, header, title)
        elif key.startswith("view:"):
            view = self._slot_views[int(key[5:])]()
            try:
                if view is not None:
                    self._load_view(which, getattr(view, "document", None), self._slots[which].itemText(i), view)
            except RuntimeError:        # closed while the list was open
                pass
        self._refresh_slots()           # a cancelled pick goes back to what the slot holds

    def _unload(self, which: str):
        setattr(self, which.lower(), None)
        self._src_meta.pop(which, None)
        self._slot_src.pop(which, None)
        self._inputs_changed()

    def _load_view(self, which: str, doc, title: str, view=None) -> bool:
        """Load a view's document into a slot; `title` is its name in the list."""
        img = getattr(doc, "image", None) if doc is not None else None
        if img is None:
            QMessageBox.warning(self, self.tr("Empty View"), self.tr("Selected view has no image."))
            return False
        self._store_channel(which, img, self._header_of(doc), title, view)
        return True

    @staticmethod
    def _header_of(doc):
        """The header of a document, its source's for the stars-only image Remove Stars opens."""
        from setiastro.saspro.perfect_palette_picker import _ppp_doc_header
        return _ppp_doc_header(doc)

    def _store_channel(self, which: str, img, header, title: str, view=None):
        """Keep a loaded image as input `which`: the one way in, for a pick from the list, a
        file, a dropped view and a slot that fills itself. `view` = the view it is from."""
        from setiastro.saspro.perfect_palette_picker import _ppp_as_header
        # Ha / OIII / SII: one plane. A color stars image keeps its three; a mono one stays 2-D.
        if img.ndim == 3 and (which != "OSC" or img.shape[2] < 3):
            img = img[..., 0]
        setattr(self, which.lower(), self._as_float01(img[..., :3] if img.ndim == 3 else img))
        # a copy: a view's header must not change under the one a push is made from
        try:
            hdr = _ppp_as_header(header)
            hdr = hdr.copy() if hdr is not None else None
        except Exception:
            hdr = None
        self._src_meta[which] = (hdr, tuple(img.shape[:2]))
        self._slot_src[which] = dict(title=title, view=weakref.ref(view) if view is not None else None)
        self._hands_off.discard(which)
        self._inputs_changed()

    def _load_from_file(self, which):
        """(image, header, file name) from the file dialog, or None."""
        filt = "Images (*.png *.tif *.tiff *.fits *.fit *.xisf)"
        path, _ = QFileDialog.getOpenFileName(self, self.tr("Select {0} File").format(which), "", filt)
        if not path:
            return None
        img, header, _bit_depth, _is_mono = legacy_load_image(path)
        if img is None:
            QMessageBox.critical(self, self.tr("Load Error"), self.tr("Could not load {0}").format(os.path.basename(path)))
            return None
        return img, header, os.path.basename(path)

    def _on_view_dropped(self, which: str, dv):
        """A view's ⧉ tab dropped on a slot: load it as picking it from the slot's list would,
        named as that list names it."""
        choice, view = dv.title, None
        for title, sub in self._list_open_views():
            try:
                if dv.view is not None and sub.widget() is dv.view:
                    choice, view = title, dv.view
                    break
            except Exception:
                continue
        if self._load_view(which, dv.proxy, choice, view):
            self._refresh_slots()

    # ---------- slots that fill themselves ----------
    def _looks_stars_only(self, doc, title) -> bool:
        from setiastro.saspro.imageops.stars_only import looks_stars_only, name_says_stars_only
        md = getattr(doc, "metadata", None) or {}
        source = str(md.get("source") or "")
        if source.startswith("Stars-Only"):         # Remove Stars says so itself
            return True
        path = os.path.basename(str(md.get("file_path") or "").split("::")[0])
        return looks_stars_only(doc.image, named=name_says_stars_only(title, source, path))

    def _fill_empty_slots(self, again: bool = False) -> list:
        """Put the open stars-only views into the empty slots they belong in, by filter keyword
        or name (nb_filter_names.palette_slot_for). Only stars-only images, and all of one size:
        a normal or starless image never loads by itself. A color one is taken when Ha and OIII
        are not both there: it would change the mix unasked. A slot the user emptied stays empty.
        Returns the slots filled."""
        from setiastro.saspro.nb_filter_names import filter_name_from_metadata, palette_slot_for
        from setiastro.saspro.perfect_palette_picker import PerfectPalettePicker
        empty = [w for w in self.SLOTS if getattr(self, w.lower()) is None and w not in self._hands_off]
        if not empty or (self._planes is not None and not again):
            return []
        palettes = {p.lower() for p in PerfectPalettePicker.PALETTES}
        used = [s["view"]() for s in self._slot_src.values() if s["view"] is not None]
        found: dict[str, list] = {}
        for n, (title, sub) in enumerate(self._list_open_views()):
            view = sub.widget()
            doc = getattr(view, "document", None)
            img = getattr(doc, "image", None)
            if img is None or any(view is u for u in used):
                continue
            meta = {"original_header": self._header_of(doc)}
            if img.ndim == 3 and img.shape[2] >= 3:
                # the stars of a finished palette, and this tool's own result, are not camera colors
                said = f"{filter_name_from_metadata(meta) or ''} {title}".lower()
                if self.FILTER_NAME.lower() in said or palettes & set(re.split(r"[^a-z0-9]+", said)):
                    continue
                slot, score = "OSC", 0
            else:
                slot, score = palette_slot_for(meta, title, False)
                slot = next((w for w, s in self.SLOTS.items() if s == slot and s), None)
            if slot in empty and self._looks_stars_only(doc, title):
                found.setdefault(slot, []).append((score, n, title, view, doc))
        size = next((hw for _h, hw in self._src_meta.values()), None)
        filled = []
        for which in empty:
            if which == "OSC" and self.ha is not None and self.oiii is not None:
                continue
            # the surest match, and of several the one opened last
            for _score, _n, title, view, doc in sorted(found.get(which, []), key=lambda c: c[:2], reverse=True):
                hw = tuple(doc.image.shape[:2])
                if size is not None and hw != size:
                    continue
                self._store_channel(which, doc.image, self._header_of(doc), title, view)
                size = hw
                filled.append(which)
                break
        self._refresh_slots()
        return filled

    def _reload_from_views(self):
        """Read the chosen views again (they may have changed) and fill what is empty."""
        for which, src in list(self._slot_src.items()):
            view = src["view"]() if src["view"] is not None else None
            try:
                doc = getattr(view, "document", None) if view is not None else None
                if doc is None or getattr(doc, "image", None) is None:
                    continue            # a file, or closed: it stays as it was loaded
                self._store_channel(which, doc.image, self._header_of(doc), src["title"], view)
            except RuntimeError:
                continue
        self._hands_off.clear()
        self._fill_empty_slots(again=True)

    def _on_views_changed(self):
        if getattr(self, "_memory_released", False):
            return
        self._refresh_slots()
        self._fill_empty_slots()        # until there is a preview: one opened later must not change it

    def _follow_views(self):
        """Keep the lists up to date while images open and close."""
        dm = self._get_doc_manager()
        if self._views_dm is not None or not (hasattr(dm, "documentAdded") and hasattr(dm, "documentRemoved")):
            return
        dm.documentAdded.connect(self._views_timer_start)
        dm.documentRemoved.connect(self._views_timer_start)
        self._views_dm = dm

    def _views_timer_start(self, *_):
        if not getattr(self, "_memory_released", False):
            self._views_timer.start()

    def _unfollow_views(self):
        dm, self._views_dm = self._views_dm, None
        self._views_timer.stop()
        if dm is not None:
            for sig in (dm.documentAdded, dm.documentRemoved):
                try:
                    sig.disconnect(self._views_timer_start)
                except Exception:
                    pass

    def _clear_inputs(self):
        self._hands_off = set(self.SLOTS)       # empty because the user said so
        self.ha = self.oiii = self.sii = self.osc = None
        self._src_meta = {}
        self._slot_src = {}
        self._refresh_slots()
        self._inputs_changed()

    # ---------- the live preview ----------
    def _params(self) -> dict:
        return dict(ratio=self.sld_ratio.value() / 100.0, star_stretch=self.chk_star_stretch.isChecked(),
                    stretch_k=self.sld_stretch.value() / 100.0, sat=self.sld_sat.value() / 100.0)

    def _sizes(self) -> dict:
        return {name: hw for name, (_hdr, hw) in self._src_meta.items()}

    def _inputs_changed(self):
        """An image was loaded or unloaded."""
        same_size = len(set(self._sizes().values())) <= 1
        self._planes = star_planes(self.ha, self.oiii, self.sii, self.osc) if same_size else None
        self._shown = None
        if self._planes is None:
            self.preview.clear_image()
        else:
            h, w = self._planes[0].shape
            self.preview.set_image_size(w, h)
        self._show_hint()
        self._changed()

    def _show_hint(self):
        """What is loaded, or in the empty preview what is still missing."""
        sizes = self._sizes()
        names = [self._label_of(w) for w in self.SLOTS if w in sizes]
        if self._planes is not None:
            h, w = self._planes[0].shape
            self.preview.set_hint("" if self._warm else self.tr("Preparing the preview…"))
            self.status.setText(f"{', '.join(names)} · {w} × {h} px")
            return
        self.status.setText("")
        if len(set(sizes.values())) > 1:
            self.preview.set_hint(self.tr(
                "The loaded images are different sizes: {0}. They are combined pixel by pixel, so "
                "they must be the same size and lined up. Register them to one another first."
            ).format(", ".join(f"{self._label_of(n)} {hw[1]} × {hw[0]}" for n, hw in sizes.items())))
        elif names:
            missing = "OIII" if "Ha" in sizes else "Ha" if "OIII" in sizes else "Ha + OIII"
            self.preview.set_hint(self.tr(
                "{0} is loaded. Choose the stars-only {1} image too, in its list on the left.").format(
                    ", ".join(names), missing))
        else:
            self.preview.set_hint(self.tr(
                "Open your stars-only Ha and OIII images (SII is optional), or a stars-only color image. "
                "Images whose filter or name says which is which load by themselves; pick the others "
                "from the lists on the left. Remove Stars makes them."))

    def _label_of(self, which: str) -> str:
        return self.tr("Color stars") if which == "OSC" else which

    def _changed(self, *_):
        """A setting or an image changed: redraw what is on screen now, the rest shortly."""
        self._rev += 1
        self.preview.refresh()
        self._settle_timer.start()

    def _pixels(self, x0, y0, x1, y1, step):
        """ViewportPreview: the 8-bit pixels of a region."""
        if self._planes is None:
            return None
        if self._shown is None or self._shown_rev != self._rev:
            if self._warm:
                part = tuple(p[y0:y1:step, x0:x1:step] for p in self._planes)
                return combine_stars(part, **self._params(), bytes8=True)[1]
        return None if self._shown is None else self._shown[y0:y1, x0:x1]

    def _settle(self):
        """The settings rest: save them, and make the whole preview."""
        self._save_ui_state()
        if self._planes is None or self._shown_rev == self._rev or self._job is not None:
            return                              # _on_ready looks again
        self._start()

    def _start(self, *, push=False):
        """Combine the whole image in a worker: for the preview, or as a float image to push."""
        planes, params = self._planes, self._params()
        used = {"sources": dict(self._src_meta), "osc_mono": self.osc is not None and self.osc.ndim == 2}

        def work():
            img, img8 = combine_stars(planes, **params, floats=push, bytes8=not push)
            return {"img": img, "img8": img8, "params": params, **used}
        self._job = _NBCombineJob(work, {})
        self._job_is = (push, self._rev)
        self._job.ready.connect(self._on_ready)
        start_owned_thread(self._job)

    def _on_ready(self, res: dict):
        self._job = None
        push, rev = self._job_is
        if getattr(self, "_memory_released", False):
            return                       # closed while it ran
        if push or self._planes is None:
            self._pushing = False
        if "error" in res:
            self.status.setText(self.tr("Could not combine the images: {0}").format(res["error"]))
            if not push:
                self._shown, self._shown_rev = None, rev        # not again until something changes
        else:
            if not self._warm:
                self._warm = True
                self._show_hint()
            if push:
                self._open_result(res)
            elif self._planes is not None and res["img8"].shape[:2] == self._planes[0].shape:
                self._shown, self._shown_rev = res["img8"], rev
                self.preview.refresh()
        self.btn_push.setEnabled(not self._pushing)
        if self._pushing:                       # clicked while the preview was being made
            self._start(push=True)
        elif self._planes is not None and self._shown_rev != self._rev and not self._settle_timer.isActive():
            self._settle_timer.start()

    # ---------- utilities ----------
    @staticmethod
    def _as_float01(arr):
        a = np.asarray(arr)
        if a.dtype == np.uint8:  return a.astype(np.float32)/255.0
        if a.dtype == np.uint16: return a.astype(np.float32)/65535.0
        return np.clip(a.astype(np.float32), 0.0, 1.0)

    def _get_doc_manager(self):
        if self.doc_manager is not None:
            return self.doc_manager
        mw = self._find_main_window()
        return getattr(mw, "docman", None) or getattr(mw, "doc_manager", None)

    def _find_main_window(self):
        from PyQt6.QtWidgets import QMainWindow, QApplication

        # 1) walk parents first
        w = self
        while w is not None:
            if isinstance(w, QMainWindow):
                return w
            w = w.parentWidget()

        app = QApplication.instance()
        if app is None:
            return None

        # 2) prefer active window if it's a QMainWindow
        aw = app.activeWindow()
        if isinstance(aw, QMainWindow):
            return aw

        # 3) prefer one that has an mdi attribute (your real main window does)
        for tlw in app.topLevelWidgets():
            if isinstance(tlw, QMainWindow) and hasattr(tlw, "mdi"):
                return tlw

        # 4) last resort: any QMainWindow
        for tlw in app.topLevelWidgets():
            if isinstance(tlw, QMainWindow):
                return tlw

        return None

    def _list_open_views(self):
        mw = self._find_main_window()
        if mw is None:
            return []

        try:
            from setiastro.saspro.subwindow import ImageSubWindow
        except Exception:
            ImageSubWindow = None

        out = []

        # ── 1) Best source: MDI subWindowList() ─────────────────────────────
        mdi = getattr(mw, "mdi", None)
        if mdi is not None:
            try:
                for sub in mdi.subWindowList():
                    try:
                        view = sub.widget()
                        if ImageSubWindow is not None and not isinstance(view, ImageSubWindow):
                            continue

                        doc = getattr(view, "document", None)
                        img = getattr(doc, "image", None) if doc is not None else None
                        if img is None:
                            continue

                        title = ""
                        try:
                            title = (sub.windowTitle() or "").strip()
                        except Exception:
                            title = ""
                        if not title:
                            try:
                                title = (view._effective_title() or "").strip()
                            except Exception:
                                title = ""
                        if not title:
                            try:
                                title = (doc.display_name() or "").strip()
                            except Exception:
                                title = "Untitled"

                        out.append((title, sub))
                    except Exception:
                        continue
            except Exception:
                pass

        # ── 2) Fallback: registry (if you have it) ──────────────────────────
        if not out and ImageSubWindow is not None:
            try:
                for view in list(ImageSubWindow._registry.values()):
                    try:
                        doc = getattr(view, "document", None)
                        img = getattr(doc, "image", None) if doc is not None else None
                        if img is None:
                            continue

                        sub = None
                        try:
                            sub = view._mdi_subwindow()
                        except Exception:
                            sub = None
                        if sub is None:
                            continue

                        title = ""
                        try:
                            title = (sub.windowTitle() or "").strip()
                        except Exception:
                            title = ""
                        if not title:
                            try:
                                title = (view._effective_title() or "").strip()
                            except Exception:
                                title = ""
                        if not title:
                            try:
                                title = (doc.display_name() or "").strip()
                            except Exception:
                                title = "Untitled"

                        out.append((title, sub))
                    except Exception:
                        continue
            except Exception:
                pass

        # De-dupe titles
        seen = set()
        uniq = []
        for t, sub in out:
            tt = str(t)
            if tt in seen:
                i = 2
                cand = f"{tt} ({i})"
                while cand in seen:
                    i += 1
                    cand = f"{tt} ({i})"
                tt = cand
            seen.add(tt)
            uniq.append((tt, sub))

        return uniq

    # ---------- push ----------
    def _push_final(self):
        if self._planes is None:
            first = next((w for w in ("Ha", "OIII") if w not in self._src_meta), "Ha")
            point_at(self._slots[first], self.tr(
                "Choose the stars-only Ha and OIII images (SII optional), or one color stars image."))
            return
        if self._pushing:
            return
        self._pushing = True
        self.btn_push.setEnabled(False)
        if self._job is None:                   # else _on_ready starts it
            self._start(push=True)

    def _open_result(self, res: dict):
        """Open a full-size combine as a new view, with its inputs' header."""
        from setiastro.saspro.perfect_palette_picker import _ppp_push_metadata
        p, used = res["params"], res["sources"]
        title = "NB→RGB Stars"
        try:
            dm = self._get_doc_manager()
            if dm is None:
                raise RuntimeError("DocManager not available")
            meta = _ppp_push_metadata(used, res["img"], self.FILTER_NAME, order=("OSC", "Ha", "OIII", "SII"),
                                      tool="NB->RGB Stars")
            hdr = meta.get("original_header")
            if hdr is not None:
                hdr.add_history(f"NB->RGB Stars: Ha:OIII ratio {p['ratio']:.2f}, star stretch "
                                + (f"{p['stretch_k']:.2f}" if p["star_stretch"] else "off")
                                + f", saturation {p['sat']:.2f}")
            if hasattr(dm, "open_array"):
                dm.open_array(res["img"], metadata=meta, title=title)
            else:
                dm.create_document(image=res["img"], metadata=meta, name=title)
        except Exception as e:
            QMessageBox.critical(self, self.tr("Error"), self.tr("Failed to open new view:\n{0}").format(e))
            return
        _describe_nbrgb_stars({**p, **{k: k in used for k in self.SLOTS}, "osc_mono": res["osc_mono"]}, title)
        self.status.setText(self.tr("Opened final composite in a new view."))
