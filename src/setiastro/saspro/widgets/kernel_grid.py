#saspro/widgets/kernel_grid.py
"""
The custom-kernel editor of the Convolution tab: a grid of weights the user
fills in, a list of ready-made kernels, and the few numbers that go with a
kernel (divisor, offset, passes, absolute value).

    panel = CustomKernelPanel()
    panel.changed.connect(...)         # any setting changed
    panel.value()                      # {"kernel": [[...]], "kernel_divisor": ..., ...}
    panel.setValue(preset_dict)        # the same keys
    panel.reset()                      # factory default

The math is in convo_kernel.py; this file only edits the numbers.
"""
from __future__ import annotations

import numpy as np

from PyQt6.QtCore import Qt, QCoreApplication, pyqtSignal
from PyQt6.QtGui import QBrush, QColor
from PyQt6.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QHBoxLayout,
    QHeaderView, QLabel, QPushButton, QSizePolicy, QSpinBox, QTableWidget, QTableWidgetItem,
    QVBoxLayout, QWidget,
)

from setiastro.saspro.convo_kernel import (
    BUILTIN_KERNELS, DEFAULT_KERNEL_KEY, KERNEL_MAX_PASSES, KERNEL_OFFSET_RANGE,
    KERNEL_SIZES, builtin_kernel, matching_builtin, preset_kernel,
    preset_kernel_settings, resolve_divisor, sums_to_zero,
)

def _row_height(n: int) -> int:
    """Height of a grid row: the 7×7 and 9×9 grids are packed tighter so the
    dialog stays on a laptop screen."""
    return 24 if n <= 5 else 20


_POS = (64, 128, 255)      # weights above 0
_NEG = (255, 80, 80)       # weights below 0


def _tr(text: str) -> str:
    return QCoreApplication.translate("CustomKernelPanel", text)


def shrinkable_combo(combo: QComboBox, chars: int = 12) -> None:
    """Let a filled drop-down be narrower than its longest entry. In a fixed-width
    column a long translated entry otherwise squeezes the row's label down to
    nothing. The box still asks for the width of its longest entry (a window free
    to grow shows every entry in full) but may be squeezed down to `chars`
    characters; the open list always shows every entry in full."""
    fm = combo.fontMetrics()
    # an explicit minimum overrides the size hint as the layout's lower bound only
    combo.setMinimumWidth(fm.averageCharWidth() * chars + 36)
    combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
    longest = max((fm.horizontalAdvance(combo.itemText(i)) for i in range(combo.count())), default=0)
    view = combo.view()
    view.setMinimumWidth(longest + 2 * view.frameWidth()
                         + view.verticalScrollBar().sizeHint().width() + 12)


def builtin_kernel_name(key: str) -> str:
    """The name of a built-in kernel as the list shows it."""
    return {
        "gauss3":   _tr("Gaussian blur 3×3"),
        "gauss5":   _tr("Gaussian blur 5×5"),
        "box3":     _tr("Box blur 3×3"),
        "motion_h": _tr("Motion blur, horizontal (9 px)"),
        "motion_d": _tr("Motion blur, diagonal (5 px)"),
        "sharpen":  _tr("Sharpen"),
        "sharpen2": _tr("Sharpen, strong"),
        "unsharp5": _tr("Unsharp mask 5×5"),
        "edges":    _tr("Edges, all directions"),
        "laplace":  _tr("Edges, Laplacian"),
        "sobel_v":  _tr("Sobel, vertical edges"),
        "sobel_h":  _tr("Sobel, horizontal edges"),
        "emboss":   _tr("Emboss"),
        "log5":     _tr("Small detail (Laplacian of Gaussian 5×5)"),
        "identity": _tr("Identity (no change)"),
    }.get(key, key)


def format_weight(v: float) -> str:
    s = "%.6g" % float(v)
    return "0" if s in ("-0", "0") else s


def parse_weight(text: str):
    """A typed weight as a float, or None. Accepts a decimal comma and a simple
    fraction such as 1/16."""
    t = str(text or "").strip().replace(",", ".")
    if not t:
        return None
    try:
        if "/" in t:
            a, b = t.split("/", 1)
            v = float(a) / float(b)
        else:
            v = float(t)
    except (ValueError, ZeroDivisionError):
        return None
    return v if np.isfinite(v) else None


def kernel_colors(kernel) -> np.ndarray:
    """uint8 (n, n, 4) B, G, R, 255 picture of a kernel: blue above 0, red below,
    brighter for larger weights. For the dialog's 64 px chip."""
    k = np.asarray(kernel, dtype=np.float32)
    peak = float(np.abs(k).max()) or 1.0
    t = np.sqrt(np.abs(k) / peak)[..., None]        # square root: small weights stay visible
    rgb = np.where((k >= 0)[..., None], np.array(_POS, np.float32), np.array(_NEG, np.float32)) * t
    out = np.empty(k.shape + (4,), dtype=np.uint8)
    out[..., 0] = rgb[..., 2]
    out[..., 1] = rgb[..., 1]
    out[..., 2] = rgb[..., 0]
    out[..., 3] = 255
    return out


class CustomKernelPanel(QWidget):
    """Grid of weights + the settings that go with it. See the module docstring."""

    changed = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._kernel = np.zeros((3, 3), dtype=np.float32)
        self._loading = False

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(8)
        form = QFormLayout()
        form.setLabelAlignment(Qt.AlignmentFlag.AlignRight)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        root.addLayout(form)

        # ready-made kernels; the last entry stands for the user's own grid
        self.cb_preset = QComboBox()
        for key, *_ in BUILTIN_KERNELS:
            self.cb_preset.addItem(builtin_kernel_name(key), key)
        self.cb_preset.addItem(self.tr("Custom"), "")
        shrinkable_combo(self.cb_preset)
        form.addRow(self.tr("Kernel:"), self.cb_preset)
        self._tip(form, self.cb_preset, self.tr(
            "Ready-made kernels to start from. Pick one, then change any weight: the list "
            "switches to Custom as soon as the grid is your own."))

        self.cb_size = QComboBox()
        for n in KERNEL_SIZES:
            self.cb_size.addItem(f"{n}×{n}", n)
        self.btn_rotate = QPushButton(self.tr("Rotate 90°"))
        self.btn_rotate.setToolTip(self.tr(
            "Turn the grid a quarter turn clockwise. One Sobel, emboss or motion-blur kernel "
            "gives every direction this way."))
        size_row = QHBoxLayout()
        size_row.addWidget(self.cb_size)
        size_row.addWidget(self.btn_rotate)
        size_row.addStretch(1)
        form.addRow(self.tr("Size:"), size_row)
        _size_tip = self.tr(
            "Size of the grid. The weights you have stay in the middle when the grid grows or "
            "shrinks. Sizes are odd so the grid has a center pixel; an even grid would shift the "
            "image by half a pixel.")
        self.cb_size.setToolTip(_size_tip)
        lab = form.labelForField(size_row)
        if lab is not None:
            lab.setToolTip(_size_tip)

        self.table = QTableWidget(3, 3)
        self.table.horizontalHeader().setVisible(False)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.horizontalHeader().setMinimumSectionSize(8)
        self.table.verticalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Fixed)
        self.table.verticalHeader().setMinimumSectionSize(8)
        self.table.verticalHeader().setDefaultSectionSize(_row_height(3))
        self.table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.table.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.DoubleClicked
                                   | QAbstractItemView.EditTrigger.SelectedClicked
                                   | QAbstractItemView.EditTrigger.AnyKeyPressed
                                   | QAbstractItemView.EditTrigger.EditKeyPressed)
        self.table.setToolTip(self.tr(
            "The weights. The grid is laid over the image as you see it, centered on each pixel "
            "in turn (the bold cell): every pixel under the grid is multiplied by its weight, and "
            "the sum becomes the new pixel. Click a cell and type; Tab moves to the next one. "
            "Fractions such as 1/16 work. Blue = above 0, red = below 0."))
        root.addWidget(self.table)

        form2 = QFormLayout()
        form2.setLabelAlignment(Qt.AlignmentFlag.AlignRight)
        root.addLayout(form2)

        self.sp_divisor = QDoubleSpinBox()
        self.sp_divisor.setDecimals(4)
        self.sp_divisor.setRange(-1e6, 1e6)
        self.sp_divisor.setValue(1.0)
        self.chk_auto = QCheckBox(self.tr("Automatic"))
        self.chk_auto.setChecked(True)
        div_row = QHBoxLayout()
        div_row.addWidget(self.sp_divisor, 1)
        div_row.addWidget(self.chk_auto)
        form2.addRow(self.tr("Divide by:"), div_row)
        _div_tip = self.tr(
            "The sum is divided by this number. Automatic uses the sum of the weights, so the "
            "image keeps its brightness (a 1-2-1 blur is divided by 16). When the weights sum to "
            "0, as in edge kernels, Automatic divides by 1.")
        for w in (self.sp_divisor, self.chk_auto, form2.labelForField(div_row)):
            if w is not None:
                w.setToolTip(_div_tip)

        self.sp_offset = QDoubleSpinBox()
        self.sp_offset.setDecimals(3)
        self.sp_offset.setRange(*KERNEL_OFFSET_RANGE)
        self.sp_offset.setSingleStep(0.05)
        self.sp_passes = QSpinBox()
        self.sp_passes.setRange(1, KERNEL_MAX_PASSES)
        lbl_passes = QLabel(self.tr("Passes:"))
        op_row = QHBoxLayout()                 # Offset and Passes share a row: the tab is short
        op_row.addWidget(self.sp_offset, 1)
        op_row.addSpacing(8)
        op_row.addWidget(lbl_passes)
        op_row.addWidget(self.sp_passes, 1)
        form2.addRow(self.tr("Offset:"), op_row)
        _off_tip = self.tr(
            "Added to every pixel of the result. 0.5 turns an edge or emboss kernel into a gray "
            "relief that shows both sides of an edge. Default 0.")
        for w in (self.sp_offset, form2.labelForField(op_row)):
            if w is not None:
                w.setToolTip(_off_tip)
        _pass_tip = self.tr(
            "How many times the kernel is applied. Several passes of a small blur act like one "
            "larger blur: 8 passes of the 3×3 Gaussian give a blur about 5 pixels wide. Keep 1 for sharpen "
            "and edge kernels, which grow fast when repeated.")
        self.sp_passes.setToolTip(_pass_tip)
        lbl_passes.setToolTip(_pass_tip)

        self.chk_abs = QCheckBox(self.tr("Absolute value"))
        self.chk_abs.setToolTip(self.tr(
            "Keep both sides of an edge: negative results become positive instead of black. "
            "Use it with edge kernels (Sobel, Laplacian), for example to build an edge mask."))
        form2.addRow("", self.chk_abs)

        self.lbl_sum = QLabel("")
        self.lbl_sum.setWordWrap(True)
        root.addWidget(self.lbl_sum)

        self.cb_preset.activated.connect(self._on_preset_chosen)
        self.cb_size.activated.connect(self._on_size_chosen)
        self.btn_rotate.clicked.connect(self._on_rotate)
        self.table.itemChanged.connect(self._on_item_changed)
        self.chk_auto.toggled.connect(self._on_setting_changed)
        self.sp_divisor.valueChanged.connect(self._on_setting_changed)
        self.sp_offset.valueChanged.connect(self._on_setting_changed)
        self.chk_abs.toggled.connect(self._on_setting_changed)
        self.sp_passes.valueChanged.connect(lambda _=None: self._emit())

        self.reset()

    @staticmethod
    def _tip(form, field, tip: str):
        field.setToolTip(tip)
        lab = form.labelForField(field)
        if lab is not None:
            lab.setToolTip(tip)

    # ---- value -----------------------------------------------------------
    def kernel(self) -> np.ndarray:
        return self._kernel.copy()

    def is_blank(self) -> bool:
        """True when every weight is 0 (nothing to run)."""
        return not bool(np.any(self._kernel))

    def divisor(self) -> float:
        """0 = automatic."""
        return 0.0 if self.chk_auto.isChecked() else float(self.sp_divisor.value())

    def value(self) -> dict:
        return {"kernel": self._kernel.tolist(),
                "kernel_divisor": self.divisor(),
                "kernel_offset": float(self.sp_offset.value()),
                "kernel_abs": bool(self.chk_abs.isChecked()),
                "kernel_passes": int(self.sp_passes.value())}

    def setValue(self, p: dict) -> bool:
        """Load the kernel keys of a preset. False (nothing changed) when it
        carries no usable kernel."""
        try:
            k = preset_kernel(p)
        except ValueError:
            k = None
        if k is None:
            return False
        s = preset_kernel_settings(p)
        self._loading = True
        try:
            self._kernel = k.copy()
            self.chk_auto.setChecked(s["divisor"] == 0.0)
            if s["divisor"] != 0.0:
                self.sp_divisor.setValue(s["divisor"])
            self.sp_offset.setValue(s["offset"])
            self.chk_abs.setChecked(s["absolute"])
            self.sp_passes.setValue(s["passes"])
        finally:
            self._loading = False
        self._refresh()
        self._emit()
        return True

    def reset(self):
        """Factory default: the first ready-made kernel, one pass."""
        self.setValue(builtin_kernel(DEFAULT_KERNEL_KEY))

    # ---- slots -----------------------------------------------------------
    def _on_preset_chosen(self, _index: int):
        key = self.cb_preset.currentData()
        p = builtin_kernel(key) if key else None
        if p is not None:
            self.setValue(p)
        else:
            self._refresh()      # "Custom" picked by hand: show what the grid really is

    def _on_size_chosen(self, _index: int):
        n = int(self.cb_size.currentData())
        old = self._kernel
        m = old.shape[0]
        if n == m:
            return
        new = np.zeros((n, n), dtype=np.float32)
        if n > m:
            o = (n - m) // 2
            new[o:o + m, o:o + m] = old
        else:
            o = (m - n) // 2
            new[...] = old[o:o + n, o:o + n]
        self._kernel = new
        self._refresh()
        self._emit()

    def _on_rotate(self):
        self._kernel = np.ascontiguousarray(np.rot90(self._kernel, k=-1))
        self._refresh()
        self._emit()

    def _on_item_changed(self, item: QTableWidgetItem):
        if self._loading:
            return
        r, c = item.row(), item.column()
        v = parse_weight(item.text())
        if v is not None:
            self._kernel[r, c] = v
        self._refresh()          # also puts the old number back after a bad entry
        if v is not None:
            self._emit()

    def _on_setting_changed(self, *_):
        if self._loading:
            return
        if not self.chk_auto.isChecked() and float(self.sp_divisor.value()) == 0.0:
            self._loading = True
            try:
                self.sp_divisor.setValue(1.0)       # dividing by 0 is not a setting
            finally:
                self._loading = False
        self._refresh()
        self._emit()

    def _emit(self):
        if not self._loading:
            self.changed.emit()

    # ---- display ---------------------------------------------------------
    def _refresh(self):
        """Redraw every control from self._kernel and the settings."""
        k = self._kernel
        n = k.shape[0]
        peak = float(np.abs(k).max()) or 1.0
        self._loading = True
        try:
            self.cb_size.setCurrentIndex(max(0, self.cb_size.findData(n)))
            if self.table.rowCount() != n or self.table.columnCount() != n:
                self.table.setRowCount(n)
                self.table.setColumnCount(n)
            self.table.verticalHeader().setDefaultSectionSize(_row_height(n))
            self.table.setFixedHeight(n * _row_height(n) + 2 * self.table.frameWidth())
            for r in range(n):
                for c in range(n):
                    it = self.table.item(r, c)
                    if it is None:
                        it = QTableWidgetItem()
                        it.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                        self.table.setItem(r, c, it)
                    v = float(k[r, c])
                    it.setText(format_weight(v))
                    it.setToolTip(format_weight(v))
                    f = it.font()
                    f.setBold(r == n // 2 and c == n // 2)
                    it.setFont(f)
                    if v == 0.0:
                        it.setBackground(QBrush())
                    else:
                        col = _POS if v > 0 else _NEG
                        it.setBackground(QColor(*col, int(50 + 150 * abs(v) / peak)))
            auto = self.chk_auto.isChecked()
            self.sp_divisor.setEnabled(not auto)
            if auto:
                self.sp_divisor.setValue(resolve_divisor(k, 0.0))
            key = matching_builtin(k, self.divisor(), self.sp_offset.value(), self.chk_abs.isChecked())
            self.cb_preset.setCurrentIndex(self.cb_preset.findData(key))
            self.lbl_sum.setText(self._sum_text())
        finally:
            self._loading = False

    def _sum_text(self) -> str:
        k = self._kernel
        if not np.any(k):
            return self.tr("Every weight is 0: there is nothing to apply.")
        total = format_weight(float(np.asarray(k, dtype=np.float64).sum()))
        d = resolve_divisor(k, self.divisor())
        if sums_to_zero(k):
            return self.tr("Weights sum to {0}: flat areas come out black, only changes "
                           "in brightness remain.").format(total)
        gain = float(np.asarray(k, dtype=np.float64).sum()) / d
        if abs(gain - 1.0) < 1e-6:
            return self.tr("Weights sum to {0}, divided by {1}: the image keeps its "
                           "brightness.").format(total, format_weight(d))
        return self.tr("Weights sum to {0}, divided by {1}: the image comes out {2}× as "
                       "bright.").format(total, format_weight(d), format_weight(round(gain, 4)))
