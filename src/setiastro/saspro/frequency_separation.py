# src/setiastro/saspro/frequency_separation.py
# SetiAstro Suite Pro  ·  Franklin Marek  ·  www.setiastro.com
"""Frequency Separation: the image as two layers, fine detail and smooth tone.

One live picture shows the finished image, either layer, or both beside each other. Every
slider and brush works on one layer and shows at once in the finished image: there is no step
of splitting and putting together. A layer can also be opened as a view of its own, where any
other tool works on it; what is done there shows up here.

    tool_cores/freqsep.py    the maths (also the command line, scripts and shortcuts)
    freqsep_work.py          the thread that owns the layers
    freqsep_preview.py       the picture
"""
from __future__ import annotations

import html
import json
import math

from PyQt6 import sip
from PyQt6.QtCore import QByteArray, QSettings, QSize, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QFontMetrics, QIcon, QKeySequence, QShortcut
from PyQt6.QtWidgets import (
    QApplication, QButtonGroup, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
    QHBoxLayout, QLabel, QMenu, QMessageBox, QProgressBar, QPushButton, QSizePolicy, QSlider, QToolButton,
    QVBoxLayout, QWidget,
)

from setiastro.saspro.freqsep_preview import LayerPreview
from setiastro.saspro.freqsep_work import Workbench
from setiastro.saspro.help_support import make_help_button
from setiastro.saspro.memory_utils import same_pixels
from setiastro.saspro.ops.apply_result import active_mask_array, apply_result, source_float
from setiastro.saspro.stat_stretch_ui import PresetButtons, SettingsCard, primary_button
from setiastro.saspro.thread_keeper import start_owned_thread
from setiastro.saspro.tool_cores.freqsep import LAYERS, is_neutral, log_line, resolve_params, summary
from setiastro.saspro.view_drop import install_combo_view_drop, install_view_drop
from setiastro.saspro.widgets.factory_reset import make_reset_button
from setiastro.saspro.widgets.flow_layout import FlowLayout
from setiastro.saspro.widgets.hold_preview import HoldPreview
from setiastro.saspro.widgets.settings_scroll import SettingsScroll
from setiastro.saspro.widgets.theme_colors import keep_themed, soft_text, theme_colors


# ─────────────────────────────────────────────────────────────────────────────
# Small controls
# ─────────────────────────────────────────────────────────────────────────────
class Segments(QWidget):
    """A row of joined buttons of which one is on."""
    picked = pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._row = QHBoxLayout(self)
        self._row.setContentsMargins(0, 0, 0, 0)
        self._row.setSpacing(0)
        self._group = QButtonGroup(self)
        self._by_key: dict[str, QToolButton] = {}
        keep_themed(self, self._sheet)

    @staticmethod
    def _sheet() -> str:
        c = theme_colors()
        return ("QToolButton#Seg {{ background: {bg}; border: 1px solid {line}; padding: 4px 9px; margin-left: -1px; }}"
                "QToolButton#Seg:hover {{ background: {hover}; }}"
                "QToolButton#Seg:checked {{ background: {sel}; border-color: {accent}; font-weight: bold; }}"
                "QToolButton#Seg:disabled {{ color: {muted}; }}").format(
                    bg=c.window.name(), line=c.border.name(), hover=c.hover.name(), sel=c.selected.name(),
                    accent=c.accent.name(), muted=c.muted.name())

    def add(self, key: str, text: str, tip: str) -> QToolButton:
        b = QToolButton(self)
        b.setObjectName("Seg")
        b.setText(text)
        b.setToolTip(tip)
        b.setCheckable(True)
        b.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        f = b.font()
        f.setBold(True)                     # wide enough for its name when it is on
        b.setMinimumWidth(QFontMetrics(f).horizontalAdvance(text.replace("&&", "&")) + 24)
        b.clicked.connect(lambda _on, k=key: self.picked.emit(k))
        self._group.addButton(b)
        self._by_key[key] = b
        self._row.addWidget(b)
        return b

    def current(self) -> str:
        return next((k for k, b in self._by_key.items() if b.isChecked()), "")

    def choose(self, key: str):
        """Turn one on without announcing it."""
        if key in self._by_key:
            self._by_key[key].setChecked(True)


class NumberRow(QWidget):
    """Name, slider and number. `curve` spreads the slider's travel: "log" for a radius, where
    1 to 5 matters as much as 20 to 100, "square" for a size that starts at 0."""
    changed = pyqtSignal()

    def __init__(self, text: str, tip: str, lo: float, hi: float, *, curve="linear", decimals=0, step=1.0,
                 suffix="", label_width=92, parent=None):
        super().__init__(parent)
        self._lo, self._hi, self._curve = lo, hi, curve
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(8)
        self.label = QLabel(text)
        self.label.setMinimumWidth(label_width)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, 1000)
        self.box = QDoubleSpinBox()
        self.box.setDecimals(decimals)
        self.box.setRange(lo, hi)
        self.box.setSingleStep(step)
        self.box.setSuffix(suffix)
        self.box.setKeyboardTracking(False)
        self.box.setFixedWidth(78)
        for w in (self.label, self.slider, self.box):
            w.setToolTip(tip)
        self.slider.setAccessibleName(text)
        self.box.setAccessibleName(text)
        row.addWidget(self.label)
        row.addWidget(self.slider, 1)
        row.addWidget(self.box)
        self.slider.valueChanged.connect(self._slid)
        self.box.valueChanged.connect(self._typed)

    def _at(self, v: float) -> int:
        lo, hi = self._lo, self._hi
        t = (math.log(max(v, lo) / lo) / math.log(hi / lo) if self._curve == "log"
             else math.sqrt(max(0.0, (v - lo) / (hi - lo))) if self._curve == "square" else (v - lo) / (hi - lo))
        return int(round(1000 * t))

    def _slid(self, pos: int):
        t, lo, hi = pos / 1000.0, self._lo, self._hi
        self.box.setValue(lo * (hi / lo) ** t if self._curve == "log"
                          else lo + (hi - lo) * (t * t if self._curve == "square" else t))

    def _typed(self, v: float):
        self.slider.blockSignals(True)
        # not while it is being dragged: it would jump to the place of the rounded number
        if not self.slider.isSliderDown():
            self.slider.setValue(self._at(v))
        self.slider.blockSignals(False)
        self.changed.emit()

    def value(self) -> float:
        return float(self.box.value())

    def put(self, v: float):
        """Set it without announcing it."""
        self.box.blockSignals(True)
        self.box.setValue(v)
        self.box.blockSignals(False)
        self.slider.blockSignals(True)
        self.slider.setValue(self._at(self.box.value()))
        self.slider.blockSignals(False)


class FreqSepControls(QWidget):
    """Every setting, as three cards. The window and the shortcut's settings dialog share it."""
    changed = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)

        self.card_split = SettingsCard(self.tr("Split"))
        self.seg_method = Segments()
        self.seg_method.add("gaussian", self.tr("Gaussian"), self.tr(
            "An even blur makes the tone layer. The usual choice."))
        self.seg_method.add("median", self.tr("Median"), self.tr(
            "Ignores small things: stars smaller than the radius go to the detail layer as a whole. "
            "The best choice for taking a glow out from under stars."))
        self.seg_method.add("bilateral", self.tr("Bilateral"), self.tr(
            "Does not blur across strong edges, so sharpening the detail makes no dark or bright rims there."))
        self.card_split.body.addWidget(self.seg_method)
        self.num_radius = NumberRow(self.tr("Radius"), self.tr(
            "Where the image is split. What is smaller than this goes to the detail layer, the rest to the tone layer. "
            "Look at the Tone view: raise the radius until the structure you want to work on has just left it."),
            0.5, 100.0, curve="log", decimals=1, step=0.5, suffix=" px")
        self.num_tol = NumberRow(self.tr("Tolerance"), self.tr(
            "How strong an edge may be and still be blurred. Lower keeps weaker edges in the tone layer."),
            1, 100, suffix=" %", step=5)
        self.card_split.body.addWidget(self.num_radius)
        self.card_split.body.addWidget(self.num_tol)

        self.card_detail = SettingsCard(self.tr("Detail (high frequencies)"))
        self.num_detail = NumberRow(self.tr("Amount"), self.tr(
            "Strength of the whole detail layer. 100 % leaves it as it is, more sharpens, less softens."),
            0, 300, suffix=" %", step=5)
        self.num_fine = NumberRow(self.tr("Finest detail"), self.tr(
            "Strength of the finest detail only, about 1 to 4 pixels. 100 % leaves it as it is."),
            0, 300, suffix=" %", step=5)
        self.num_denoise = NumberRow(self.tr("Less noise"), self.tr(
            "Takes the grain out of the detail layer and leaves what is clearly stronger than the noise."),
            0, 100, suffix=" %", step=5)
        for w in (self.num_detail, self.num_fine, self.num_denoise):
            self.card_detail.body.addWidget(w)

        self.card_tone = SettingsCard(self.tr("Tone (low frequencies)"))
        self.num_smooth = NumberRow(self.tr("Smooth"), self.tr(
            "Evens out blotches in brightness and color. Stars and edges stay where they are."),
            0, 100, curve="square", decimals=1, suffix=" px")
        self.num_color = NumberRow(self.tr("Color"), self.tr(
            "Color saturation of the tone layer. The grain in the detail layer is not raised with it. "
            "100 % leaves it as it is."), 0, 300, suffix=" %", step=5)
        self.card_tone.body.addWidget(self.num_smooth)
        self.card_tone.body.addWidget(self.num_color)

        for c in (self.card_split, self.card_detail, self.card_tone):
            lay.addWidget(c)
        self.seg_method.picked.connect(self._on_method)
        self._rows = dict(radius=(self.num_radius, 1.0), tolerance=(self.num_tol, 1.0), detail=(self.num_detail, 100.0),
                          fine=(self.num_fine, 100.0), denoise=(self.num_denoise, 100.0),
                          smooth=(self.num_smooth, 1.0), color=(self.num_color, 100.0))
        for row, _f in self._rows.values():
            row.changed.connect(self.changed)
        self.set_params({})

    def _on_method(self, key: str):
        self.num_tol.setVisible(key == "bilateral")
        self.changed.emit()

    def params(self) -> dict:
        return resolve_params({"method": self.seg_method.current(),
                               **{k: round(row.value() / f, 4) for k, (row, f) in self._rows.items()}})

    def set_params(self, p: dict | None):
        """Missing settings go to their defaults. Not announced."""
        p = resolve_params(p or {})
        self.seg_method.choose(p["method"])
        self.num_tol.setVisible(p["method"] == "bilateral")
        for k, (row, f) in self._rows.items():
            row.put(p[k] * f)


class _LayerTools(QWidget):
    """Under a layer's sliders: open it as a view, take it from one, undo what was changed in it."""

    def __init__(self, layer: str, parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 2, 0, 0)
        lay.setSpacing(5)
        row = QHBoxLayout()
        row.setSpacing(6)
        self.btn_open = QPushButton(self.tr("Open as View"))
        self.btn_open.setToolTip(self.tr(
            "Opens this layer as an image of its own. Work on it with any tool: what you change there shows up "
            "here at once, and its Undo takes it back."))
        self.btn_use = QPushButton(self.tr("Use a View"))
        self.btn_use.setToolTip(self.tr(
            "Puts an open image in the place of this layer, for example a layer you saved earlier. "
            "You can also drop its ⧉ tab here."))
        self.menu = QMenu(self.btn_use)
        self.btn_use.setMenu(self.menu)
        row.addWidget(self.btn_open, 1)
        row.addWidget(self.btn_use, 1)
        lay.addLayout(row)
        self.edits = QWidget()
        er = QHBoxLayout(self.edits)
        er.setContentsMargins(0, 0, 0, 0)
        er.setSpacing(6)
        self.note = soft_text(QLabel(""))
        self.note.setWordWrap(True)
        self.btn_clear = QToolButton()
        self.btn_clear.setText(self.tr("Discard"))
        self.btn_clear.setToolTip(self.tr("Takes back everything that was changed in this layer. The sliders stay."))
        er.addWidget(self.note, 1)
        er.addWidget(self.btn_clear)
        lay.addWidget(self.edits)
        self.edits.hide()

    def show_state(self, edited: bool, view_title: str):
        text = (self.tr("Linked to the view '{0}'.").format(html.escape(view_title)) if view_title
                else self.tr("Edited by hand."))
        self.note.setText(text)
        self.btn_clear.setEnabled(edited)
        self.edits.setVisible(edited or bool(view_title))
        self.btn_open.setText(self.tr("Go to the View") if view_title else self.tr("Open as View"))


class FreqSepPresetDialog(QDialog):
    """The settings of a Frequency Separation shortcut."""

    def __init__(self, parent=None, initial: dict | None = None):
        super().__init__(parent)
        self.setWindowTitle(self.tr("Frequency Separation — Preset"))
        self.controls = FreqSepControls()
        self.controls.set_params(initial)
        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addWidget(self.controls)
        lay.addStretch(1)
        lay.addWidget(btns)
        self.resize(430, self.sizeHint().height())

    def result_dict(self) -> dict:
        return self.controls.params()


# ─────────────────────────────────────────────────────────────────────────────
# The window
# ─────────────────────────────────────────────────────────────────────────────
class FrequencySeparationWindow(QWidget):
    BRUSHES = ("heal", "smooth", "restore")

    def __init__(self, main, doc, preset: dict | None = None):
        super().__init__(main)
        self.setWindowFlag(Qt.WindowType.Window, True)
        self.setWindowTitle(self.tr("Frequency Separation"))
        self._main = main
        self._dm = getattr(main, "docman", None) or getattr(main, "doc_manager", None)
        self.doc = None
        self._image = None                  # the array the layers were made from
        self._title = ""
        self._gone = False                  # the image's view was closed
        self._edited = {"detail": False, "tone": False, "undo": False, "redo": False}
        self._unsaved = False               # something done by hand is nowhere else yet
        self._links: dict[str, dict] = {}   # layer -> the view it was opened as
        self._busy = self._applying = self._closed = False
        self._stroke_open = False
        self._look_known = False

        self.bench = Workbench()
        self.bench.framed.connect(self._on_frame)
        self.bench.edited.connect(self._on_edited)
        self.bench.progress.connect(self._on_progress)
        self._whole_timer = QTimer(self)
        self._whole_timer.setSingleShot(True)
        self._whole_timer.setInterval(180)
        self._whole_timer.timeout.connect(self._request_whole)
        self._save_timer = QTimer(self)
        self._save_timer.setSingleShot(True)
        self._save_timer.setInterval(400)
        self._save_timer.timeout.connect(self._save_settings)
        self._views_timer = QTimer(self)
        self._views_timer.setSingleShot(True)
        self._views_timer.setInterval(0)
        self._views_timer.timeout.connect(self._refresh_views)

        self._build()
        self._load_settings()
        if preset:
            self.controls.set_params(preset)
            self.presets.mark()
        self._sync_tools()
        if self._dm is not None:
            self._dm.documentAdded.connect(self._on_docs_changed)
            self._dm.documentRemoved.connect(self._on_doc_removed)
        start_owned_thread(self.bench)
        self._take(doc)
        self._refresh_views()

    # ---- building the window ----------------------------------------------------------
    def _build(self):
        from setiastro.saspro.resources import freqsep_path
        from setiastro.saspro.shortcuts import PresetDragHandle
        icon = QIcon(freqsep_path)
        self.setWindowIcon(icon)

        # the left column
        self.cmb_image = QComboBox()
        self.cmb_image.setToolTip(self.tr("The image to split. Apply writes the result back to it."))
        self.cmb_image.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.cmb_image.setMinimumContentsLength(12)
        self.cmb_image.activated.connect(self._on_image_picked)
        install_combo_view_drop(self.cmb_image, repopulate=self._refresh_views,
                                on_selected=lambda i, _dv: self._on_image_picked(i))
        img_row = QHBoxLayout()
        img_row.setSpacing(8)
        lb = QLabel(self.tr("Image"))
        lb.setToolTip(self.cmb_image.toolTip())
        img_row.addWidget(lb)
        img_row.addWidget(self.cmb_image, 1)

        self.controls = FreqSepControls()
        self.controls.changed.connect(self._on_settings)
        self.presets = PresetButtons("freqsep/presets", self.controls.params, summary, self, older=self._starters)
        self.presets.chosen.connect(self._use_preset)
        card_presets = SettingsCard(self.tr("Presets"))
        card_presets.body.addWidget(self.presets.hint_label())
        card_presets.body.addWidget(self.presets)
        self.layer_tools = {}
        for layer, card in (("detail", self.controls.card_detail), ("tone", self.controls.card_tone)):
            t = self.layer_tools[layer] = _LayerTools(layer)
            t.btn_open.clicked.connect(lambda _on, k=layer: self._open_layer(k))
            t.btn_clear.clicked.connect(lambda _on, k=layer: self._clear_layer(k))
            t.menu.aboutToShow.connect(lambda k=layer: self._fill_use_menu(k))
            install_view_drop(card, lambda dv, k=layer: self._use_view(k, dv.base or dv.doc, dv.title))
            card.body.addWidget(t)

        inner = QWidget()
        il = QVBoxLayout(inner)
        il.setContentsMargins(0, 0, 4, 0)
        il.setSpacing(8)
        il.addWidget(card_presets)
        il.addWidget(self.controls)
        il.addStretch(1)
        scroll = SettingsScroll()
        scroll.setWidget(inner)

        self.status = soft_text(QLabel(""))
        self.status.setWordWrap(True)
        self.bar = QProgressBar()
        self.bar.setRange(0, 100)
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(8)
        self.btn_cancel = QToolButton()
        self.btn_cancel.setText(self.tr("Cancel"))
        self.btn_cancel.clicked.connect(self.bench.cancel_run)
        self.busy_row = QWidget()
        bl = QHBoxLayout(self.busy_row)
        bl.setContentsMargins(0, 0, 0, 0)
        bl.addWidget(self.bar, 1)
        bl.addWidget(self.btn_cancel)
        self.busy_row.hide()

        self.btn_reset = make_reset_button()
        self.btn_reset.clicked.connect(self._reset)
        self.btn_new = QPushButton(self.tr("New View"))
        self.btn_new.setToolTip(self.tr("Opens the result as a new image. The image you started from stays as it is."))
        self.btn_new.clicked.connect(self._new_view)
        self.btn_layers = QPushButton(self.tr("Open as Layers"))
        self.btn_layers.setToolTip(self.tr(
            "Opens the two layers as they are now, already stacked in the Layers panel: the tone as the base and the "
            "detail on top with the Linear Light blend, which puts them together to the result."))
        self.btn_layers.clicked.connect(self._as_layers)
        self.btn_apply = primary_button(self.tr("Apply"))
        self.btn_apply.clicked.connect(self._apply)
        actions = QHBoxLayout()
        actions.setSpacing(6)
        actions.addWidget(self.btn_reset)
        actions.addStretch(1)
        actions.addWidget(self.btn_layers)
        actions.addWidget(self.btn_new)
        actions.addWidget(self.btn_apply)
        grip_row = QHBoxLayout()
        self.grip = PresetDragHandle("freqsep", self.controls.params, icon=icon, tooltip=self.tr(
            "Drag to the canvas to create a Frequency Separation shortcut with these settings. Drop it on an image "
            "instead to apply them there without opening this window. What was done by hand is not part of it."),
            parent=self)
        grip_row.addWidget(self.grip)
        grip_row.addStretch(1)
        grip_row.addWidget(make_help_button("frequency_separation", self))

        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        ll.setSpacing(8)
        ll.addLayout(img_row)
        ll.addWidget(scroll, 1)
        ll.addWidget(self.status)
        ll.addWidget(self.busy_row)
        ll.addLayout(actions)
        ll.addLayout(grip_row)
        left.setFixedWidth(max(410, inner.minimumSizeHint().width() + 20, ll.minimumSize().width()))
        self._left = left

        # the right column: what to look at, the picture, the brushes
        self.seg_view = Segments()
        self.seg_view.add("result", self.tr("Result"), self.tr("The finished image, with everything that is set here."))
        self.seg_view.add("detail", self.tr("Detail"), self.tr(
            "The detail layer around mid-grey, with its contrast raised so that it can be seen."))
        self.seg_view.add("tone", self.tr("Tone"), self.tr("The tone layer: what is left without the detail."))
        self.seg_view.add("split", self.tr("Side by Side"), self.tr(
            "The detail layer on the left and the tone layer on the right. Drag the line between them."))
        self.seg_view.choose("result")
        self.seg_view.picked.connect(self._on_view)
        self.chk_stretch = QCheckBox(self.tr("Show stretched"))
        self.chk_stretch.setToolTip(self.tr(
            "Brightens a linear image for this preview only. The result stays linear."))
        self.chk_stretch.toggled.connect(self._request)
        hint = soft_text(QLabel(self.tr("Hold Space: original")))
        top = QHBoxLayout()
        top.setSpacing(10)
        top.addWidget(self.seg_view)
        top.addStretch(1)
        top.addWidget(hint)
        top.addWidget(self.chk_stretch)

        self.preview = LayerPreview()
        self.preview.names = (self.tr("Detail"), self.tr("Tone"))
        self.preview.wanted.connect(self._request)
        self.preview.pressed.connect(self._stroke_start)
        self.preview.dragged.connect(self._stroke_move)
        self.preview.released.connect(self._stroke_stop)
        self.preview.resized_brush.connect(lambda f: self.num_size.box.setValue(self.num_size.value() * f))
        self.preview.setMinimumSize(320, 240)

        self.seg_tool = Segments()
        self.seg_tool.add("move", self.tr("Move"), self.tr("Drag the picture. With a brush chosen, drag with the right button."))
        self.seg_tool.add("heal", self.tr("Heal"), self.tr(
            "Replaces a blemish with the layer's own texture from nearby: a star or hot pixel in the detail, "
            "a glow or stain in the tone. The other layer stays as it is."))
        self.seg_tool.add("smooth", self.tr("Smooth"), self.tr(
            "In the detail layer: takes detail away under the brush. In the tone layer: evens out brightness and color."))
        self.seg_tool.add("restore", self.tr("Restore"), self.tr("Brings the layer back to what it was before it was edited."))
        self.seg_tool.choose("move")
        self.seg_tool.picked.connect(self._on_tool)
        self.seg_layer = Segments()
        self.seg_layer.add("detail", self.tr("on Detail"), self.tr("The brush works on the detail layer."))
        self.seg_layer.add("tone", self.tr("on Tone"), self.tr("The brush works on the tone layer."))
        self.seg_layer.choose("detail")
        self.seg_layer.picked.connect(self._on_brush_layer)
        self.preview.sided.connect(self.seg_layer.choose)
        self.num_size = NumberRow(self.tr("Size"), self.tr("Radius of the brush in image pixels. Keys: [ and ]"),
                                  1, 500, curve="log", suffix=" px", label_width=0)
        self.num_power = NumberRow(self.tr("Strength"), self.tr("How much one stroke does."),
                                   5, 100, suffix=" %", step=5, label_width=0)
        for w in (self.num_size, self.num_power):
            w.box.setFixedWidth(66)
            w.slider.setFixedWidth(88)
            keep = w.sizePolicy()
            keep.setRetainSizeWhenHidden(True)      # the picture must not move when a brush is chosen
            w.setSizePolicy(keep)
        self.num_size.changed.connect(self._sync_tools)
        self.num_power.changed.connect(self._save_timer.start)
        self.btn_undo, self.btn_redo = QToolButton(), QToolButton()
        for b, text, tip, slot, keys in (
                (self.btn_undo, "↶", self.tr("Undo the last brush stroke"), self._undo, ("Ctrl+Z",)),
                (self.btn_redo, "↷", self.tr("Redo"), self._redo, ("Ctrl+Y", "Ctrl+Shift+Z"))):
            b.setText(text)
            b.setToolTip(f"{tip} ({keys[0]})")
            b.setAccessibleName(tip)
            b.clicked.connect(slot)
            b.setEnabled(False)
            for k in keys:
                QShortcut(QKeySequence(k), self, activated=slot)
        sizes = QWidget()
        sl = QHBoxLayout(sizes)
        sl.setContentsMargins(0, 0, 0, 0)
        sl.setSpacing(8)
        for b in (self.num_size, self.num_power, self.btn_undo, self.btn_redo):
            sl.addWidget(b)
        brush = FlowLayout(h_spacing=8, v_spacing=6)        # two lines in a narrow window
        for b in (self.seg_tool, self.seg_layer, sizes):
            brush.addWidget(b)

        right = QVBoxLayout()
        right.setSpacing(8)
        right.addLayout(top)
        right.addLayout(brush)
        right.addWidget(self.preview, 1)
        self.hold = HoldPreview(self, self.preview, self.preview.set_original, self.preview.has_image)

        lay = QHBoxLayout(self)
        lay.setSpacing(10)
        lay.addWidget(left)
        lay.addLayout(right, 1)
        self.zoom_bar = self.preview.zoom_bar_under(self)
        scr = (self.screen() or QApplication.primaryScreen()).availableGeometry().size()
        self.resize(QSize(1320, 880).boundedTo(QSize(int(scr.width() * 0.92), int(scr.height() * 0.9))))

    def _starters(self) -> list:
        """Presets to begin with; they can be changed and deleted like one's own."""
        return [(self.tr("Crisp detail"), resolve_params({"radius": 6.0, "detail": 1.4, "fine": 1.2, "denoise": 0.25})),
                (self.tr("Less noise"), resolve_params({"radius": 8.0, "denoise": 0.5})),
                (self.tr("Even background"), resolve_params({"radius": 10.0, "denoise": 0.3, "smooth": 25.0}))]

    # ---- the image ---------------------------------------------------------------------
    def _views(self) -> list:
        """[(title, document)] of the open images, each once."""
        from setiastro.saspro.stat_stretch import open_reference_views
        out = open_reference_views(self._main)
        if self.doc is not None and not self._gone and not any(d is self.doc for _t, d in out):
            out.insert(0, (self._title, self.doc))          # a Preview tab
        return out

    def _refresh_views(self):
        if self._closed or sip.isdeleted(self):
            return
        cmb = self.cmb_image
        cmb.blockSignals(True)
        cmb.clear()
        at = -1
        for title, d in self._views():
            if d is self.doc:
                at, self._title = cmb.count(), title
            cmb.addItem(title, d)
        if at < 0 and self._title:
            cmb.addItem(self.tr("{0} (closed)").format(self._title), None)
            at = cmb.count() - 1
        cmb.setCurrentIndex(at)
        cmb.blockSignals(False)
        cmb.setToolTip(f"{self._title}\n\n" + self.tr("The image to split. Apply writes the result back to it."))
        self._sync_buttons()

    def _on_docs_changed(self, _doc=None):
        # the main window opens and closes the view in its own slot of the same signal
        self._views_timer.start()

    def _on_doc_removed(self, doc):
        for layer, link in list(self._links.items()):
            if link["doc"] is doc:
                self._unlink(layer)
        if doc is self.doc:
            self._gone = True
            self._watch(None)
        self._views_timer.start()

    def _on_image_picked(self, i: int):
        doc = self.cmb_image.itemData(i)
        if doc is None or doc is self.doc:
            return
        if not self._may_drop_edits():
            self._refresh_views()
            return
        for layer in list(self._links):
            self._unlink(layer)
        self._take(doc)
        self._refresh_views()

    def _may_drop_edits(self) -> bool:
        if not self._unsaved:
            return True
        yes = QMessageBox.StandardButton.Yes
        return QMessageBox.question(
            self, self.tr("Frequency Separation"),
            self.tr("What you changed by hand in the layers has not been applied. Discard it?"),
            yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No) == yes

    def _watch(self, doc):
        """Follow the changes of the image that is split, and of no other."""
        old, self._watched = getattr(self, "_watched", None), doc
        if old is not None:
            try:
                old.changed.disconnect(self._on_source_changed)
            except (TypeError, RuntimeError):
                pass
        if doc is not None:
            doc.changed.connect(self._on_source_changed)

    def _take(self, doc):
        """Split this image from now on."""
        self._watch(doc)
        self.doc, self._gone, self._unsaved, self._look_known = doc, False, False, False
        self._title = str(doc.display_name()) if hasattr(doc, "display_name") else self._title
        self.hold.release()
        self.preview.clear_image()
        self.preview.forget()
        self._load_image(keep=False)

    def _load_image(self, keep: bool):
        image = self.doc.image
        img = source_float(image) if image is not None else None
        if img is None:
            return
        self._image = image
        color = img.ndim == 3 and img.shape[2] >= 3
        self.controls.num_color.setVisible(color)
        mask = active_mask_array(self.doc)
        self._masked = mask is not None
        if not keep:
            self.preview.set_hint(self.tr("Splitting the image…"))
        h, w = img.shape[:2]
        self.bench.post(lambda: self.bench.load(img, mask, keep), lambda r, e: self._loaded(r, e, w, h, keep))

    def _loaded(self, got, error, w, h, keep):
        if error is not None:
            self.preview.set_hint(str(error))
            return
        self.preview.set_hint("")
        if not self._look_known:            # once per image: the user may have changed it since
            self._look_known = True
            self.chk_stretch.blockSignals(True)
            self.chk_stretch.setChecked(bool(got["linear"]))
            self.chk_stretch.blockSignals(False)
        if keep and not got["kept"]:
            self._unsaved = False
            for layer in list(self._links):
                self._unlink(layer)
            self._say(self.tr("The image has another size now. The changes to its layers were dropped."))
        elif self._masked:
            self._say(self.tr("The image has an active mask: the result changes only where it is white."))
        elif not keep:
            self._say("")
        self.preview.set_image_size(w, h)
        self._request_whole()
        self._request()
        self._sync_buttons()

    def _on_source_changed(self):
        """The image was edited, undone, or given a mask while this window is open."""
        if self._applying or self.doc is None or self.doc.image is None:
            return
        if same_pixels(self.doc.image, self._image):
            mask = active_mask_array(self.doc)
            if mask is not None or self._masked:
                if (mask is not None) != self._masked:
                    self._say(self.tr("The image has an active mask: the result changes only where it is white.")
                              if mask is not None else "")
                self._masked = mask is not None
                self.bench.post(lambda: self.bench.set_mask(mask))
                self._request()
            return
        self.hold.release()
        self._load_image(keep=True)

    # ---- the picture ------------------------------------------------------------------
    def _ask(self) -> dict:
        return dict(params=self.controls.params(), view=self.seg_view.current(), stretched=self.chk_stretch.isChecked(),
                    linked=QSettings().value("display/stretch_linked", False, type=bool))

    def _request(self, *_):
        if self._closed or not self.preview.has_image():
            return
        if self.preview.need is not None:
            rect, step = self.preview.need
            self.bench.show(dict(self._ask(), rect=rect, step=step))
        self._whole_timer.start()

    def _request_whole(self):
        if self._closed or not self.preview.has_image():
            return
        w, h = self.preview._size
        self.bench.show_whole(dict(self._ask(), rect=(0, h, 0, w), step=self.preview.coarse_step()))

    def _on_frame(self, frame, whole: bool):
        if not self._closed and self.preview.has_image():
            self.preview.set_frame(frame, whole)

    def _on_view(self, view: str):
        if view in LAYERS:
            self.seg_layer.choose(view)     # the brush works on what is looked at
        self.preview.set_view(view)
        self._sync_tools()
        self._request()

    def _on_settings(self):
        self.presets.mark()
        self._save_timer.start()
        self._sync_buttons()
        self._request()

    def _use_preset(self, p: dict):
        self.controls.set_params(p)
        self._on_settings()

    def _reset(self):
        self.controls.set_params({})
        self.num_size.put(15)
        self.num_power.put(100)
        self._sync_tools()
        self._on_settings()

    # ---- brushes ------------------------------------------------------------------------
    def _on_brush_layer(self, layer: str):
        if self.seg_view.current() in LAYERS:       # look at the layer that is worked on
            self.seg_view.choose(layer)
            self._on_view(layer)

    def _on_tool(self, tool: str):
        if tool == "heal":                  # its first use takes a second to get ready: not under the mouse
            from setiastro.saspro.blemish_heal import warm_up
            self.bench.post(warm_up)
        self._sync_tools()

    def _sync_tools(self, *_):
        on = self.seg_tool.current() in self.BRUSHES
        for w in (self.num_size, self.num_power):
            w.setVisible(on)
        # side by side, the brush works on the layer under it
        self.seg_layer.setEnabled(on and self.seg_view.current() != "split")
        self.preview.set_brush(self.num_size.value() if on else 0.0)
        self._save_timer.start()

    def _stroke_start(self, x: float, y: float):
        if self._busy:
            return
        layer = self.seg_layer.current()
        if self.seg_view.current() == "split":
            layer = self.preview.layer_at(self.preview.brush_at or self.preview.viewport().rect().center())
        tool, r, power = self.seg_tool.current(), self.num_size.value(), self.num_power.value() / 100.0
        p = self.controls.params()
        self._stroke_open = True
        self.bench.post(lambda: self.bench.stroke_begin(layer, tool, r, power, p))
        self._stroke_move(x, y)

    def _stroke_move(self, x: float, y: float):
        if self._stroke_open:
            self.bench.post(lambda: self.bench.stroke_to(x, y))
            self._request()

    def _stroke_stop(self):
        if self._stroke_open:
            self._stroke_open = False
            self._unsaved = True
            self.bench.post(self.bench.stroke_end)
            self._request()

    def _undo(self):
        if not self._busy and not self._stroke_open:
            self.bench.post(self.bench.undo)
            self._request()

    def _redo(self):
        if not self._busy and not self._stroke_open:
            self.bench.post(self.bench.redo)
            self._request()

    def _on_edited(self, state: dict):
        if self._closed:
            return
        self._edited = state
        if not (state["detail"] or state["tone"]):
            self._unsaved = False
        self.btn_undo.setEnabled(state["undo"])
        self.btn_redo.setEnabled(state["redo"])
        self._show_layer_states()
        self._sync_buttons()
        self._request()

    def _clear_layer(self, layer: str):
        self._unlink(layer)                 # its view holds the old layer
        self.bench.post(lambda: self.bench.clear(layer))

    def _show_layer_states(self):
        for layer, t in self.layer_tools.items():
            link = self._links.get(layer)
            t.show_state(bool(self._edited[layer]), link["title"] if link else "")

    # ---- layers as views ------------------------------------------------------------------
    def _metadata(self, mono: bool) -> dict:
        """For a new view: the image's header, with its plate solution."""
        from setiastro.saspro.legacy.image_manager import attach_wcs_to_metadata
        from setiastro.saspro.perfect_palette_picker import _ppp_doc_header
        meta = {"bit_depth": "32-bit floating point", "is_mono": mono, "source": "Frequency Separation"}
        hdr = _ppp_doc_header(self.doc) if self.doc is not None else None
        if hdr is not None:
            meta["original_header"] = hdr = hdr.copy()
            try:
                meta = attach_wcs_to_metadata(meta, hdr)
            except Exception as e:
                print(f"Frequency Separation: the new view has no plate solution: {e}")
        return meta

    def _open_view(self, img, title: str):
        return self._dm.open_array(img, metadata=self._metadata(img.ndim == 2), title=title)

    def _layer_title(self, layer: str) -> str:
        return f"{self._title} — " + (self.tr("Detail") if layer == "detail" else self.tr("Tone"))

    def _go_to(self, doc) -> bool:
        sw = self._main._find_subwindow_for_doc(doc) if hasattr(self._main, "_find_subwindow_for_doc") else None
        if sw is None:
            return False
        if sw.isMinimized():
            sw.showNormal()
        self._main.mdi.setActiveSubWindow(sw)
        self._main.raise_()
        self._main.activateWindow()
        return True

    def _open_layer(self, layer: str):
        link = self._links.get(layer)
        if link is not None and self._go_to(link["doc"]):
            return
        p = self.controls.params()

        def then(img):
            title = self._layer_title(layer)
            self._link(layer, self._open_view(img, title), img, title)
            self._show_layer_states()
            self._say(self.tr("'{0}' is open. What you do there shows up here.").format(title))
        self._run(lambda: self.bench.layer_picture(layer, p), then)

    def _link(self, layer: str, doc, img, title: str):
        self._unlink(layer)

        def changed():
            self._on_link_changed(layer)
        doc.changed.connect(changed)
        self._links[layer] = dict(doc=doc, seen=doc.image if doc.image is not None else img, slot=changed, title=title)

    def _unlink(self, layer: str):
        link = self._links.pop(layer, None)
        if link is not None:
            try:
                link["doc"].changed.disconnect(link["slot"])
            except (TypeError, RuntimeError):
                pass
            self._show_layer_states()

    def _on_link_changed(self, layer: str):
        link = self._links.get(layer)
        after = link["doc"].image if link else None
        if after is None or same_pixels(after, link["seen"]) or self._image is None:
            return
        if after.shape[:2] != self._image.shape[:2]:
            # cropped or resized: undone there, it fits again
            self._say(self.tr("'{0}' has another size than the image now, so its changes are not used.").format(link["title"]))
            return
        before, link["seen"] = link["seen"], after
        self._unsaved = True
        self.bench.post(lambda: self.bench.add_from_view(layer, source_float(before, False), source_float(after, False)),
                        lambda _r, e: self._say(str(e) if e else self.tr("Updated from '{0}'.").format(link["title"])))

    def _fill_use_menu(self, layer: str):
        menu = self.layer_tools[layer].menu
        menu.clear()
        size = self._image.shape[:2] if self._image is not None else None
        mine = [link["doc"] for link in self._links.values()]
        for title, d in self._views():
            if d is not self.doc and not any(d is m for m in mine) and d.image.shape[:2] == size:
                menu.addAction(title.replace("&", "&&"), lambda d=d, t=title: self._use_view(layer, d, t))
        if menu.isEmpty():
            menu.addAction(self.tr("No other image of this size is open")).setEnabled(False)

    def _use_view(self, layer: str, doc, title: str):
        img = getattr(doc, "image", None)
        if img is None or self._busy or self._image is None:
            return
        p = self.controls.params()

        def then(why):
            if why == "size":
                self._say(self.tr("'{0}' has another size than the image.").format(title))
            elif why == "detail":
                self._say(self.tr("'{0}' does not look like a detail layer: that is grey all over, with only fine "
                                  "structure in it.").format(title))
            else:
                self._unsaved = True
                self._say(self.tr("'{0}' is the layer now.").format(title))
            self._request()
        self._unlink(layer)
        self._run(lambda: self.bench.replace(layer, source_float(img, False), p), then)

    # ---- results ----------------------------------------------------------------------------
    def _run(self, fn, then):
        """A full-size job: then(result) when it is done, unless it failed or was cancelled."""
        if self._busy or self._closed:
            return
        self._busy = True
        self.bar.setValue(0)
        self.busy_row.show()
        self._sync_buttons()

        def done(result, error):
            self._busy = False
            self.busy_row.hide()
            self._sync_buttons()
            if error is not None:
                QMessageBox.warning(self, self.tr("Frequency Separation"), f"{type(error).__name__}: {error}")
            elif result is None:
                self._say(self.tr("Cancelled."))
            else:
                then(result)
        self.bench.post(fn, done)

    def _on_progress(self, percent: int):
        self.bar.setValue(percent)

    def _sync_buttons(self):
        ready = self._image is not None and not self._busy
        touched = self._edited["detail"] or self._edited["tone"] or not is_neutral(self.controls.params())
        self.btn_apply.setEnabled(ready and touched and not self._gone)
        self.btn_apply.setToolTip(
            self.tr("Writes the result to the image (one step for Undo) and closes this window.") if touched
            else self.tr("Nothing is changed yet: move a slider or use a brush."))
        for b in (self.btn_new, self.btn_layers, self.btn_reset, self.cmb_image, self.controls, self.presets):
            b.setEnabled(ready)

    def _say(self, text: str):
        self.status.setText(text)
        self.status.setVisible(bool(text))

    def _context(self, notes: list):
        from setiastro.saspro.ops.tool_registry import ToolContext
        tc = ToolContext(is_mono=self._image.ndim == 2, warn=getattr(self._main, "_log", print))
        tc.info.update(changes=notes, mono=self._image.ndim == 2)
        return tc

    def _apply(self):
        from setiastro.saspro.tool_cores.freqsep import SPEC
        doc, image, masked = self.doc, self._image, self._masked
        p = self.controls.params()

        def job():
            out = self.bench.result(p)
            return None if out is None else (out, self.bench.notes())

        def then(got):
            if self._gone or not same_pixels(doc.image, image):
                self._say(self.tr("The image was changed meanwhile. Look at the preview again and press Apply."))
                return
            out, notes = got
            self._applying = True
            # without main: that would also turn the view's own display stretch off
            apply_result(doc, out, spec=SPEC, params=p, tc=self._context(notes), masked=masked)
            log = getattr(self._main, "_log", None)
            if callable(log):
                log("; ".join([log_line(p, masked), *notes]))
            remember = getattr(self._main, "remember_last_headless_command", None)
            if callable(remember) and not is_neutral(p):
                remember(command_id="freqsep", preset=p, description="Frequency Separation")
            self._unsaved = False
            self.close()
        self._run(job, then)

    def _new_view(self):
        p = self.controls.params()

        def then(img):
            title = f"{self._title} — " + self.tr("Frequency Separation")
            self._open_view(img, title)
            self._unsaved = False
            self._say(self.tr("The result is open as '{0}'.").format(title))
        self._run(lambda: self.bench.result(p), then)

    def _as_layers(self):
        p = self.controls.params()

        def then(pair):
            from setiastro.saspro.layers import ImageLayer
            detail, tone = (self._open_view(img, self._layer_title(k)) for k, img in zip(LAYERS, pair))
            sw = self._main._find_subwindow_for_doc(tone)
            dock = getattr(self._main, "layers_dock", None)
            self._unsaved = False
            if sw is None or dock is None:
                return
            view = sw.widget()
            view._layers = [ImageLayer(name=self._layer_title("detail"), src_doc=detail, mode="Linear Light")]
            view._reinstall_layer_watchers()
            self._go_to(tone)
            view._open_layers_for_this_view()
            dock._on_pick_view(0)               # it may have shown this view already, still without layers
            self._say(self.tr("Both layers are open and stacked in the Layers panel."))
        self._run(lambda: self.bench.both_pictures(p), then)

    # ---- keeping things ------------------------------------------------------------------------
    def _load_settings(self):
        s = QSettings()
        try:
            self.controls.set_params(json.loads(s.value("freqsep/settings", "") or "{}"))
        except Exception:
            self.controls.set_params({})
        self.num_size.put(s.value("freqsep/brush_size", 15.0, type=float))
        self.num_power.put(s.value("freqsep/brush_strength", 100.0, type=float))
        self.presets.mark()
        g = s.value("freqsep/window_geometry", None, type=QByteArray)
        if g is not None and not g.isEmpty():
            self.restoreGeometry(g)

    def _save_settings(self):
        s = QSettings()
        s.setValue("freqsep/settings", json.dumps(self.controls.params()))
        s.setValue("freqsep/brush_size", self.num_size.value())
        s.setValue("freqsep/brush_strength", self.num_power.value())

    def closeEvent(self, ev):
        if self._closed:
            ev.accept()
            return
        quitting = bool(getattr(self._main, "_shutting_down", False))
        if not quitting and not self._may_drop_edits():
            ev.ignore()
            return
        self._closed = True
        self._save_settings()
        QSettings().setValue("freqsep/window_geometry", self.saveGeometry())
        for t in (self._whole_timer, self._save_timer, self._views_timer):
            t.stop()
        for layer in list(self._links):
            self._unlink(layer)
        self._watch(None)
        if self._dm is not None:
            for sig, slot in ((self._dm.documentAdded, self._on_docs_changed),
                              (self._dm.documentRemoved, self._on_doc_removed)):
                try:
                    sig.disconnect(slot)
                except (TypeError, RuntimeError):
                    pass
        self.hold.release()
        self.bench.cancel()
        self.preview.forget()
        self.doc = self._image = None
        self.cmb_image.clear()
        super().closeEvent(ev)


# ─────────────────────────────────────────────────────────────────────────────
# Entry points
# ─────────────────────────────────────────────────────────────────────────────
def _active_doc(main):
    """What the active view shows: its image, or the Preview tab that is open on it."""
    dm = getattr(main, "docman", None) or getattr(main, "doc_manager", None)
    try:
        sw = main.mdi.activeSubWindow()
        if sw is not None:
            return dm.get_document_for_view(sw.widget())
    except Exception:
        pass
    return dm.get_active_document() if dm is not None and hasattr(dm, "get_active_document") else None


def open_frequency_separation(main, doc=None, preset: dict | None = None):
    """The window on `doc`, or on the active image."""
    doc = doc if doc is not None else _active_doc(main)
    if doc is None or getattr(doc, "image", None) is None:
        from setiastro.saspro.widgets.action_prompt import offer_open_image
        if not offer_open_image(main, "Frequency Separation"):
            return None
        doc = _active_doc(main)
        if doc is None or getattr(doc, "image", None) is None:
            return None
    win = FrequencySeparationWindow(main, doc, preset)
    win.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
    win.show()
    win.raise_()
    win.activateWindow()
    return win


def open_freqsep_with_preset(main, preset: dict | None = None):
    """Double-clicking a Frequency Separation shortcut: the window with its settings."""
    return open_frequency_separation(main, None, preset or {})


def apply_freqsep_preset_to_doc(main, doc, preset: dict | None = None) -> None:
    """A shortcut dropped on an image, a bundle or Replay: the settings, without the window."""
    from setiastro.saspro.ops.apply_result import run_core_on_document
    from setiastro.saspro.ops.tool_registry import ToolContext
    from setiastro.saspro.tool_cores.freqsep import SPEC
    tc = ToolContext(warn=getattr(main, "_log", None) or print)
    run_core_on_document(SPEC, doc, dict(preset or {}), tc, main=main)
