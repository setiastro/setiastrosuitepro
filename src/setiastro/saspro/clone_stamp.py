#src/setiastro/saspro/clone_stamp.py
from __future__ import annotations

import numpy as np
from typing import Optional, Tuple

from PyQt6.QtCore import Qt, QEvent, QPointF, QTimer, QSettings
from PyQt6.QtGui import QImage, QPixmap, QPen, QBrush, QAction, QKeySequence, QColor, QWheelEvent
from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QFormLayout, QGroupBox, QLabel, QPushButton, QSlider,
    QGraphicsView, QGraphicsScene, QGraphicsPixmapItem, QGraphicsEllipseItem, QMessageBox,
    QScrollArea, QCheckBox, QDoubleSpinBox, QGraphicsLineItem, QWidget, QFrame, QSizePolicy,
    QRadioButton, QButtonGroup, QApplication, QAbstractSpinBox, QLineEdit
)

from setiastro.saspro.imageops.stretch import stretch_color_image, stretch_mono_image
from setiastro.saspro.eraser_brush import EraserFillPicker, fill_dab_inplace, display_fill
from setiastro.saspro.widgets.themed_buttons import themed_toolbtn
from setiastro.saspro.help_support import make_help_button
from setiastro.saspro.widgets.factory_reset import (
    make_reset_button, snapshot_controls, restore_controls)
from setiastro.saspro.widgets.guide_hint import point_at
from setiastro.saspro.widgets.theme_colors import soft_text


def _reset_eraser_fill(picker) -> None:
    """The eraser fill back to its factory default: Black, grey swatch.
    EraserFillPicker reads its remembered choice while it is built, so a
    snapshot cannot see the default; these are the defaults its QSettings
    reads fall back to. The choice is shared by Clone Stamp and Blemish
    Blaster, as it is when the user changes it."""
    if picker is None:
        return
    picker._color = QColor(128, 128, 128)          # KEY_COLOR default "#808080"
    try:
        QSettings().setValue(picker.KEY_COLOR, picker._color.name())
    except Exception:
        pass
    picker._paint_swatch()
    if picker.rb_black.isChecked():
        picker._show_value()
    else:
        picker.rb_black.setChecked(True)            # its toggle handler saves KEY_FILL

def _circle_mask(radius: int, feather: float) -> np.ndarray:
    """
    Returns float32 mask (2r+1, 2r+1) in [0..1], with optional feather falloff.
    feather: 0..1 (0=hard edge, 1=soft)
    """
    r = int(max(1, radius))
    y, x = np.ogrid[-r:r+1, -r:r+1]
    d = np.sqrt(x * x + y * y).astype(np.float32)
    m = (d <= r).astype(np.float32)

    if feather <= 0:
        return m

    inner = float(r) * (1.0 - float(np.clip(feather, 0.0, 1.0)))
    if inner < 0.5:
        inner = 0.5

    fall = np.clip((float(r) - d) / max(1e-6, float(r) - inner), 0.0, 1.0)
    return np.where(d <= inner, 1.0, np.where(d <= r, fall, 0.0)).astype(np.float32)


def _blend_clone_inplace(
    img: np.ndarray,
    tx: int, ty: int,
    sx: int, sy: int,
    mask_full: np.ndarray,
    r: int,
    opacity: float,
) -> None:
    """
    In-place clone dab. img is float32 HxWx3 in [0..1].
    mask_full already includes feather falloff (0..1). We multiply by opacity here.
    """
    h, w = img.shape[:2]

    x0 = tx - r
    x1 = tx + r + 1
    y0 = ty - r
    y1 = ty + r + 1

    cx0 = max(0, x0)
    cx1 = min(w, x1)
    cy0 = max(0, y0)
    cy1 = min(h, y1)
    if cx0 >= cx1 or cy0 >= cy1:
        return

    mx0 = cx0 - x0
    my0 = cy0 - y0
    tw = cx1 - cx0
    th = cy1 - cy0

    sx0 = (sx - r) + mx0
    sy0 = (sy - r) + my0
    sx1 = sx0 + tw
    sy1 = sy0 + th

    adj_cx0, adj_cy0, adj_cx1, adj_cy1 = cx0, cy0, cx1, cy1

    if sx0 < 0:
        d = -sx0
        sx0 = 0
        adj_cx0 += d
    if sy0 < 0:
        d = -sy0
        sy0 = 0
        adj_cy0 += d
    if sx1 > w:
        d = sx1 - w
        sx1 = w
        adj_cx1 -= d
    if sy1 > h:
        d = sy1 - h
        sy1 = h
        adj_cy1 -= d

    if adj_cx0 >= adj_cx1 or adj_cy0 >= adj_cy1:
        return

    tw = adj_cx1 - adj_cx0
    th = adj_cy1 - adj_cy0
    if tw <= 0 or th <= 0:
        return

    mx0 = adj_cx0 - x0
    my0 = adj_cy0 - y0

    tgt = img[adj_cy0:adj_cy1, adj_cx0:adj_cx1, :]
    src = img[sy0:sy0 + th, sx0:sx0 + tw, :]

    a = (mask_full[my0:my0 + th, mx0:mx0 + tw] * float(opacity)).astype(np.float32)
    if a.max() <= 0:
        return

    a3 = a[:, :, None]
    tgt[:] = (1.0 - a3) * tgt + a3 * src


class CloneStampDialogPro(QDialog):
    """
    Interactive Clone Stamp:
    - Ctrl+Click sets source point.
    - Left-drag paints source onto target with classic offset-follow behavior.
    Writes back to the provided document when 'Apply' is pressed.
    """

    def __init__(self, parent, doc):
        super().__init__(parent)
        self.setWindowTitle(self.tr("Clone Stamp"))
        self.setWindowFlag(Qt.WindowType.Window, True)
        import platform
        if platform.system() == "Darwin":
            self.setWindowFlag(Qt.WindowType.Tool, True)  
        self.setWindowModality(Qt.WindowModality.NonModal)
        self.setModal(False)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        self.setMinimumSize(900, 650)
        self._stroke_dirty_patches = []
        self._stroke_dirty_mask = set()
        self._mask_cache_key = None
        self._mask_cache = None
        self._did_initial_fit = False

        self._doc = doc
        base = getattr(doc, "image", None)
        if base is None:
            raise RuntimeError("Document has no image.")

        self._orig_shape = base.shape
        self._orig_mono = (base.ndim == 2) or (base.ndim == 3 and base.shape[2] == 1)

        img = np.asarray(base, dtype=np.float32)
        if img.dtype.kind in "ui":
            maxv = float(np.nanmax(img)) or 1.0
            img = img / max(1.0, maxv)
        img = np.clip(img, 0.0, 1.0).astype(np.float32, copy=False)

        if img.ndim == 2:
            img3 = np.repeat(img[:, :, None], 3, axis=2)
        elif img.ndim == 3 and img.shape[2] == 1:
            img3 = np.repeat(img, 3, axis=2)
        elif img.ndim == 3 and img.shape[2] >= 3:
            img3 = img[:, :, :3]
        else:
            raise ValueError(f"Unsupported image shape: {img.shape}")

        self._image = img3.copy()                 # authoritative linear image for commit
        self._display_raw = self._image.copy()   # raw preview/edit buffer
        self._display_stretched = self._image.copy()  # stretched preview/edit buffer
        self._display = self._display_raw

        self._has_source = False
        self._src_point: Tuple[int, int] = (0, 0)
        self._offset: Tuple[int, int] = (0, 0)
        self._painting = False
        self._stroke_last_pos: Optional[Tuple[float, float]] = None
        self._stroke_spacing_frac = 0.25
        self._eraser = False          # Eraser mode: paint the fill instead of a source
        self._fill = None             # this stroke's fill, image values
        self._fill_st = None          # ... and as the stretched preview shows it

        self.scene = QGraphicsScene(self)
        self.view = QGraphicsView(self.scene)
        self.view.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.pix = QGraphicsPixmapItem()
        self.scene.addItem(self.pix)

        self.circle = QGraphicsEllipseItem()
        self.circle.setPen(QPen(QColor(0, 255, 0), 2, Qt.PenStyle.SolidLine))
        self.circle.setBrush(QBrush(Qt.BrushStyle.NoBrush))
        self.circle.setVisible(False)
        self.scene.addItem(self.circle)

        self.src_x1 = QGraphicsLineItem()
        self.src_x2 = QGraphicsLineItem()
        pen_src = QPen(QColor(0, 255, 0), 2, Qt.PenStyle.SolidLine)
        self.src_x1.setPen(pen_src)
        self.src_x2.setPen(pen_src)
        self.src_x1.setVisible(False)
        self.src_x2.setVisible(False)
        self.scene.addItem(self.src_x1)
        self.scene.addItem(self.src_x2)

        self.link = QGraphicsLineItem()
        self.link.setPen(QPen(QColor(0, 255, 0), 1, Qt.PenStyle.DotLine))
        self.link.setVisible(False)
        self.scene.addItem(self.link)

        self.scroll = QScrollArea(self)
        self.scroll.setWidgetResizable(True)
        self.scroll.setWidget(self.view)
        self.scroll.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        self._zoom = 1.0
        self.btn_zoom_out = themed_toolbtn("zoom-out", self.tr("Zoom Out"))
        self.btn_zoom_in = themed_toolbtn("zoom-in", self.tr("Zoom In"))
        self.btn_zoom_fit = themed_toolbtn("zoom-fit-best", self.tr("Fit to Preview"))

        ctrls = QGroupBox(self.tr("Controls"))
        form = QFormLayout(ctrls)

        self.rb_clone = QRadioButton(self.tr("Clone"))
        self.rb_eraser = QRadioButton(self.tr("Eraser"))
        self.rb_clone.setChecked(True)
        self.rb_eraser.setToolTip(self.tr(
            "Paint black, the image median or a chosen color with the brush, "
            "e.g. to remove nebula left in a stars-only image."))
        self.rb_clone.setToolTip(self.tr(
            "Copy pixels from a source point onto the area you paint. Ctrl+click "
            "(Cmd+click on a Mac) on the preview sets the source."))
        self._tool_group = QButtonGroup(self)
        self._tool_group.addButton(self.rb_clone, 0)
        self._tool_group.addButton(self.rb_eraser, 1)
        _tool_row = QHBoxLayout()
        _tool_row.setContentsMargins(0, 0, 0, 0)
        _tool_row.addWidget(self.rb_clone)
        _tool_row.addWidget(self.rb_eraser)
        _tool_row.addStretch(1)
        _tool_w = QWidget(self)
        _tool_w.setLayout(_tool_row)
        form.addRow(self.tr("Mode:"), _tool_w)

        self.lbl_fill = QLabel(self.tr("Fill:"))
        self.eraser_fill = EraserFillPicker(lambda: self._image, self._orig_mono, self)
        form.addRow(self.lbl_fill, self.eraser_fill)
        self.lbl_fill.setVisible(False)
        self.eraser_fill.setVisible(False)

        self.s_radius = QSlider(Qt.Orientation.Horizontal)
        self.s_radius.setRange(1, 900)
        self.s_radius.setValue(24)

        self.s_feather = QSlider(Qt.Orientation.Horizontal)
        self.s_feather.setRange(0, 100)
        self.s_feather.setValue(50)

        self.s_opacity = QSlider(Qt.Orientation.Horizontal)
        self.s_opacity.setRange(0, 100)
        self.s_opacity.setValue(100)

        form.addRow(self.tr("Radius:"), self.s_radius)
        form.addRow(self.tr("Feather:"), self.s_feather)
        form.addRow(self.tr("Opacity:"), self.s_opacity)
        # one tooltip per row: the slider and its row label
        for _sl, _tip in (
            (self.s_radius, self.tr(
                "Brush size in image pixels, shown as the green circle on the preview. "
                "Keys [ and ] change it by 2 px.")),
            (self.s_feather, self.tr(
                "Soft edge of the brush, as a share of its radius. 0% = hard edge, "
                "100% = fades all the way from the center. 50-70% for smooth "
                "backgrounds, 20-30% for crisp edges.")),
            (self.s_opacity, self.tr(
                "Strength of each dab. 100% replaces fully; lower values build up "
                "gradually, so you can go over an area again to soften a transition.")),
        ):
            _sl.setToolTip(_tip)
            _lbl = form.labelForField(_sl)
            if _lbl is not None:
                _lbl.setToolTip(_tip)

        self.brush_preview = QLabel(self)
        self.brush_preview.setFixedSize(90, 90)
        self.brush_preview.setStyleSheet("background:#000; border:1px solid #333;")
        self.brush_preview.setToolTip(self.tr(
            "The brush's falloff from Feather and Opacity: white = full strength, "
            "black = untouched."))
        form.addRow(self.tr("Brush preview:"), self.brush_preview)
        _lbl = form.labelForField(self.brush_preview)
        if _lbl is not None:
            _lbl.setToolTip(self.brush_preview.toolTip())

        self.lbl_help = QLabel(self._help_text())
        soft_text(self.lbl_help)
        self.lbl_help.setWordWrap(True)
        form.addRow(self.lbl_help)

        self.btn_clear_src = QPushButton(self.tr("Clear Source"))
        self.btn_clear_src.setToolTip(self.tr(
            "Remove the source point (green X). Ctrl+click (Cmd+click on a Mac) on "
            "the preview sets a new one at any time."))
        self.btn_clear_src.clicked.connect(self._clear_source)
        form.addRow(self.btn_clear_src)

        self.cb_autostretch = QCheckBox(self.tr("Auto-stretch preview"))
        self.cb_autostretch.setChecked(False)
        form.addRow(self.cb_autostretch)

        self.s_target_median = QDoubleSpinBox()
        self.s_target_median.setRange(0.01, 0.60)
        self.s_target_median.setSingleStep(0.01)
        self.s_target_median.setDecimals(3)
        self.s_target_median.setValue(0.25)
        form.addRow(self.tr("Target median:"), self.s_target_median)

        self.cb_linked = QCheckBox(self.tr("Linked color channels"))
        self.cb_linked.setChecked(True)
        form.addRow(self.cb_linked)
        self.cb_autostretch.setToolTip(self.tr(
            "Brighten the preview so faint detail shows on linear data. "
            "Display only: the image itself is not changed."))
        _tip = self.tr("How bright the stretched preview is. Higher = brighter; "
                       "default 0.25. Display only.")
        self.s_target_median.setToolTip(_tip)
        _lbl = form.labelForField(self.s_target_median)
        if _lbl is not None:
            _lbl.setToolTip(_tip)
        self.cb_linked.setToolTip(self.tr(
            "Stretch R, G and B together, keeping the color balance. Uncheck to see "
            "through a strong color cast. Display only."))

        self.cb_autostretch.toggled.connect(self._update_display_autostretch)
        self.s_target_median.valueChanged.connect(self._update_display_autostretch)
        self.cb_linked.toggled.connect(self._update_display_autostretch)
        self.cb_autostretch.toggled.connect(
            lambda on: (
                self.s_target_median.setEnabled(on),
                self.cb_linked.setEnabled(on),
            )
        )

        bb = QHBoxLayout()
        self.btn_undo = QPushButton(self.tr("Undo"))
        self.btn_redo = QPushButton(self.tr("Redo"))
        self.btn_apply = QPushButton(self.tr("Apply to Document"))
        self.btn_reset = make_reset_button(self)
        self.btn_close = QPushButton(self.tr("Close"))
        self.btn_undo.setToolTip(self.tr(
            "Undo the last stroke in this window (Ctrl+Z). Up to 20 steps."))
        self.btn_redo.setToolTip(self.tr("Redo the last undone step (Ctrl+Y)."))
        self.btn_apply.setToolTip(self.tr(
            "Write the edited image back to its image window as one undoable step, "
            "then close. Close without applying discards the edits."))

        self.btn_undo.setEnabled(False)
        self.btn_redo.setEnabled(False)

        bb.addStretch()
        bb.addWidget(self.btn_undo)
        bb.addWidget(self.btn_redo)
        bb.addSpacing(12)
        bb.addWidget(self.btn_apply)
        bb.addWidget(self.btn_reset)
        bb.addWidget(self.btn_close)

        root = QHBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(10)

        left = QVBoxLayout()
        left.setSpacing(8)
        left.addWidget(self.scroll, 1)

        sep = QFrame(self)
        sep.setFrameShape(QFrame.Shape.VLine)
        sep.setFrameShadow(QFrame.Shadow.Sunken)

        right = QVBoxLayout()
        right.setSpacing(10)

        zoom_box = QGroupBox(self.tr("Zoom"))
        zoom_lay = QHBoxLayout(zoom_box)
        zoom_lay.addStretch(1)
        zoom_lay.addWidget(self.btn_zoom_out)
        zoom_lay.addWidget(self.btn_zoom_in)
        zoom_lay.addWidget(self.btn_zoom_fit)
        zoom_lay.addStretch(1)

        right.addWidget(zoom_box)
        right.addWidget(ctrls, 0)

        btn_row = QWidget(self)
        btn_row.setLayout(bb)
        right.addWidget(btn_row, 0)

        right.addStretch(1)

        # Grip + help: their own row at the bottom of the controls column
        from setiastro.saspro.shortcuts import ShortcutGrip
        self.btn_help = make_help_button("clone_stamp", self)
        grip_row = QHBoxLayout()
        grip_row.setContentsMargins(0, 0, 0, 0)
        grip_row.addWidget(ShortcutGrip("clone_stamp", self))
        grip_row.addStretch(1)
        grip_row.addWidget(self.btn_help)
        right.addLayout(grip_row)

        right_widget = QWidget(self)
        right_widget.setLayout(right)

        right_scroll = QScrollArea(self)
        right_scroll.setWidgetResizable(True)
        right_scroll.setMinimumWidth(320)
        right_scroll.setWidget(right_widget)

        root.addWidget(right_scroll, 0)
        root.addWidget(sep)
        root.addLayout(left, 1)

        self.view.setMouseTracking(True)
        self.view.viewport().installEventFilter(self)

        # ── Spacebar pan (as in Blemish Blaster) ──────────────────
        # Filtered at the application level because a focused QPushButton
        # (Undo/Apply/...) consumes Space as an activation key, so the dialog's
        # own keyPressEvent never sees it.
        self._space_pan = False
        self._space_prev_drag = None
        try:
            QApplication.instance().installEventFilter(self)
        except Exception:
            pass

        self.btn_zoom_out.clicked.connect(lambda: self._set_zoom(self._zoom / 1.25))
        self.btn_zoom_in.clicked.connect(lambda: self._set_zoom(self._zoom * 1.25))
        self.btn_zoom_fit.clicked.connect(self._fit_view)

        self.btn_apply.clicked.connect(self._commit_to_doc)
        self.btn_reset.clicked.connect(self._reset_to_factory)
        self.btn_close.clicked.connect(self.reject)
        self.btn_undo.clicked.connect(self._undo_step)
        self.btn_redo.clicked.connect(self._redo_step)

        self.s_radius.valueChanged.connect(self._update_brush_preview)
        self.s_feather.valueChanged.connect(self._update_brush_preview)
        self.s_opacity.valueChanged.connect(self._update_brush_preview)
        self.rb_eraser.toggled.connect(self._on_tool_changed)

        self._undo, self._redo = [], []
        self._update_undo_redo_buttons()

        self._paint_refresh_pending = False
        self._paint_refresh_timer = QTimer(self)
        self._paint_refresh_timer.setSingleShot(True)
        self._paint_refresh_timer.timeout.connect(self._do_paint_refresh)

        a_undo = QAction(self)
        a_undo.setShortcut(QKeySequence.StandardKey.Undo)
        a_undo.triggered.connect(self._undo_step)

        a_redo = QAction(self)
        a_redo.setShortcut(QKeySequence.StandardKey.Redo)
        a_redo.triggered.connect(self._redo_step)

        a_radius_down = QAction(self)
        a_radius_down.setShortcut(QKeySequence(Qt.Key.Key_BracketLeft))
        a_radius_down.triggered.connect(lambda: self._adjust_brush_radius(-2))

        a_radius_up = QAction(self)
        a_radius_up.setShortcut(QKeySequence(Qt.Key.Key_BracketRight))
        a_radius_up.triggered.connect(lambda: self._adjust_brush_radius(+2))

        self.addAction(a_undo)
        self.addAction(a_redo)
        self.addAction(a_radius_down)
        self.addAction(a_radius_up)

        self._update_brush_preview()
        self._update_display_autostretch()
        self._fit_view()
        # Factory brush settings. Left alone: the Clone/Eraser mode (the active
        # tool), the preview stretch, and the eraser fill (reset explicitly).
        self._factory = snapshot_controls(self, exclude=(
            self.rb_clone, self.rb_eraser, self.eraser_fill,
            self.cb_autostretch, self.s_target_median, self.cb_linked))

    def _reset_to_factory(self):
        if self._painting:
            return
        restore_controls(self._factory)
        _reset_eraser_fill(self.eraser_fill)

    def _make_stretched_buffer(self, src: np.ndarray) -> np.ndarray:
        src = np.asarray(src, dtype=np.float32)

        tm = float(self.s_target_median.value())
        if not self._orig_mono:
            disp = stretch_color_image(
                src,
                target_median=tm,
                linked=self.cb_linked.isChecked(),
                normalize=False,
                apply_curves=False,
            )
        else:
            mono = src[..., 0]
            mono_st = stretch_mono_image(
                mono,
                target_median=tm,
                normalize=False,
                apply_curves=False,
            )
            disp = np.stack([mono_st] * 3, axis=-1)

        return np.clip(disp, 0.0, 1.0).astype(np.float32, copy=False)

    def _schedule_paint_refresh(self):
        if self._paint_refresh_pending:
            return
        self._paint_refresh_pending = True
        self._paint_refresh_timer.start(33)

    def _do_paint_refresh(self):
        self._paint_refresh_pending = False
        if self._image is None:       # fired after close released the buffers
            return
        self._display = self._display_stretched if self.cb_autostretch.isChecked() else self._display_raw
        self._refresh_pix()

    def _get_mask(self, r: int, feather: float) -> np.ndarray:
        key = (int(r), float(feather))
        if self._mask_cache_key != key or self._mask_cache is None:
            self._mask_cache_key = key
            self._mask_cache = _circle_mask(r, feather)
        return self._mask_cache

    def _clear_source(self):
        self._has_source = False
        self._src_point = (0, 0)
        self.src_x1.setVisible(False)
        self.src_x2.setVisible(False)
        self.link.setVisible(False)

    def _help_text(self) -> str:
        if self._eraser:
            return self.tr(
                "On the preview: press and drag to paint with the fill. "
                "Brush size: [ and ]. Wheel zooms; hold Space and drag to pan."
            )
        return self.tr(
            "On the preview: hold Ctrl (Cmd on a Mac) and click a clean area to set "
            "the source (green X). Then press and drag over the defect to paint; the "
            "source follows the brush. Brush size: [ and ]. Wheel zooms; hold Space "
            "and drag to pan."
        )

    def _on_tool_changed(self, *_):
        """Clone <-> Eraser. The clone source is kept for when Clone comes back."""
        self._eraser = self.rb_eraser.isChecked()
        self.lbl_fill.setVisible(self._eraser)
        self.eraser_fill.setVisible(self._eraser)
        self.btn_clear_src.setVisible(not self._eraser)
        self.lbl_help.setText(self._help_text())
        if self._eraser:
            self.src_x1.setVisible(False)
            self.src_x2.setVisible(False)
            self.link.setVisible(False)
        elif self._has_source:
            sx, sy = self._src_point
            self._draw_source_x(float(sx), float(sy), size=8)
            self.src_x1.setVisible(True)
            self.src_x2.setVisible(True)

    def _update_undo_redo_buttons(self):
        self.btn_undo.setEnabled(len(self._undo) > 0)
        self.btn_redo.setEnabled(len(self._redo) > 0)

    def _update_display_autostretch(self):
        """
        Keep both live display buffers in sync:
        - _display_raw is always the current non-stretched preview
        - _display_stretched is always the current stretched preview
        - _display is whichever one is currently selected
        """
        self._display_raw = self._image.astype(np.float32, copy=False)

        if self.cb_autostretch.isChecked():
            self._display_stretched = self._make_stretched_buffer(self._image)
            self._display = self._display_stretched
        else:
            # Keep stretched buffer valid anyway so the first toggle back on is instant
            self._display_stretched = self._make_stretched_buffer(self._image)
            self._display = self._display_raw

        self._refresh_pix()

    def _update_brush_preview(self):
        w = self.brush_preview.width()
        h = self.brush_preview.height()

        r = min(w, h) * 0.42
        feather = float(self.s_feather.value()) / 100.0
        opacity = float(self.s_opacity.value()) / 100.0

        pr = int(max(1, round(r)))
        mask = _circle_mask(pr, feather)

        canvas = np.zeros((h, w), dtype=np.float32)

        cy, cx = h // 2, w // 2
        y0 = cy - pr
        x0 = cx - pr
        y1 = y0 + mask.shape[0]
        x1 = x0 + mask.shape[1]

        yy0 = max(0, y0)
        xx0 = max(0, x0)
        yy1 = min(h, y1)
        xx1 = min(w, x1)

        my0 = yy0 - y0
        mx0 = xx0 - x0
        my1 = my0 + (yy1 - yy0)
        mx1 = mx0 + (xx1 - xx0)

        canvas[yy0:yy1, xx0:xx1] = mask[my0:my1, mx0:mx1] * opacity

        arr8 = np.ascontiguousarray(np.clip(canvas * 255.0, 0, 255).astype(np.uint8))
        qimg = QImage(arr8.data, w, h, w, QImage.Format.Format_Grayscale8)
        self.brush_preview.setPixmap(QPixmap.fromImage(qimg))

    def _adjust_brush_radius(self, delta: int):
        """Increase/decrease clone stamp radius from keyboard shortcuts."""
        try:
            cur = int(self.s_radius.value())
            new_val = max(self.s_radius.minimum(), min(self.s_radius.maximum(), cur + int(delta)))
            if new_val != cur:
                self.s_radius.setValue(new_val)
                self._update_brush_circle_from_cursor()
        except Exception:
            pass


    def _update_brush_circle_from_cursor(self):
        """Refresh the on-image brush circle at the current mouse position."""
        try:
            vp = self.view.viewport()
            local_pos = vp.mapFromGlobal(self.cursor().pos())
            if not vp.rect().contains(local_pos):
                return

            pos = self.view.mapToScene(local_pos)
            r = int(self.s_radius.value())
            self.circle.setRect(pos.x() - r, pos.y() - r, 2 * r, 2 * r)
            self.circle.setVisible(True)

            # keep source overlay feeling responsive too
            self._update_source_overlay(pos)
        except Exception:
            pass

    def eventFilter(self, src, ev):
        et = ev.type()
        # ── Spacebar pan (app-wide events land here too) ─────────
        if et == QEvent.Type.KeyPress or et == QEvent.Type.KeyRelease:
            if self._handle_space_key(ev):
                return True
        elif et == QEvent.Type.WindowDeactivate or et == QEvent.Type.ApplicationDeactivate:
            # Alt-tabbing away swallows the KeyRelease; don't get stuck panning.
            self._end_space_pan()

        if src is self.view.viewport():
            # While Space is held, let QGraphicsView's ScrollHandDrag own the
            # mouse so a drag pans instead of painting / setting the source.
            if self._space_pan and et in (QEvent.Type.MouseButtonPress,
                                          QEvent.Type.MouseButtonRelease,
                                          QEvent.Type.MouseButtonDblClick,
                                          QEvent.Type.MouseMove):
                return False

            if ev.type() == QEvent.Type.MouseMove:
                pos = self.view.mapToScene(ev.position().toPoint())
                self._on_mouse_move(pos, ev)
                return True

            if ev.type() == QEvent.Type.MouseButtonPress:
                pos = self.view.mapToScene(ev.position().toPoint())
                if ev.button() == Qt.MouseButton.LeftButton:
                    mods = ev.modifiers()
                    if (mods & Qt.KeyboardModifier.ControlModifier) and not self._eraser:
                        self._set_source_at(pos)
                    else:
                        self._start_paint_at(pos)
                    return True

            if ev.type() == QEvent.Type.MouseButtonRelease:
                if ev.button() == Qt.MouseButton.LeftButton:
                    self._end_paint()
                    return True

            if ev.type() == QEvent.Type.Wheel:
                self._wheel_zoom(ev)
                return True

        return super().eventFilter(src, ev)

    # ── Spacebar pan ──────────────────────────────────────────────
    def _handle_space_key(self, ev) -> bool:
        """Begin/end space-pan. Returns True if the key was consumed."""
        try:
            if ev.key() != Qt.Key.Key_Space or ev.isAutoRepeat():
                return False
            if not self.isActiveWindow():
                return False
            # Never steal Space from a field the user is typing into.
            fw = QApplication.focusWidget()
            if isinstance(fw, (QAbstractSpinBox, QLineEdit)):
                return False
            if ev.type() == QEvent.Type.KeyPress:
                self._begin_space_pan()
            else:
                self._end_space_pan()
            return True
        except Exception:
            return False

    def _begin_space_pan(self):
        if getattr(self, "_space_pan", False):
            return
        if getattr(self, "_painting", False):
            self._end_paint()
        self._space_pan = True
        try:
            self._space_prev_drag = self.view.dragMode()
            self.view.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
            self.view.viewport().setCursor(Qt.CursorShape.OpenHandCursor)
            self.circle.setVisible(False)
        except Exception:
            pass

    def _end_space_pan(self):
        if not getattr(self, "_space_pan", False):
            return
        self._space_pan = False
        try:
            prev = self._space_prev_drag
            self.view.setDragMode(prev if prev is not None
                                  else QGraphicsView.DragMode.NoDrag)
            self.view.viewport().unsetCursor()
        except Exception:
            pass
        self._space_prev_drag = None

    def _on_mouse_move(self, scene_pos: QPointF, ev):
        x, y = float(scene_pos.x()), float(scene_pos.y())
        r = int(self.s_radius.value())
        self.circle.setRect(x - r, y - r, 2 * r, 2 * r)
        self.circle.setVisible(True)

        if self._painting and (self._has_source or self._eraser):
            self._paint_segment(scene_pos)

        self._update_source_overlay(scene_pos)

    def _set_source_at(self, scene_pos: QPointF):
        x, y = int(round(scene_pos.x())), int(round(scene_pos.y()))
        if not (0 <= x < self._image.shape[1] and 0 <= y < self._image.shape[0]):
            return

        self._has_source = True
        self._src_point = (x, y)
        self._painting = False
        self._stroke_last_pos = None

        self._draw_source_x(x, y, size=8)
        self.src_x1.setVisible(True)
        self.src_x2.setVisible(True)
        self.link.setVisible(False)

    def _start_paint_at(self, scene_pos: QPointF) -> None:
        if not self._has_source and not self._eraser:
            point_at(self.view, self.tr(
                "Set a source first: hold Ctrl (Cmd on a Mac) and click a clean area "
                "of the image. Then press and drag over the defect to paint."))
            return
        tx, ty = int(round(scene_pos.x())), int(round(scene_pos.y()))
        if not (0 <= tx < self._image.shape[1] and 0 <= ty < self._image.shape[0]):
            return
        if self._eraser:
            self._fill = self.eraser_fill.fill()
            self._fill_st = display_fill(self._image, self._display_stretched, self._fill,
                                         linked=self._orig_mono or self.cb_linked.isChecked())
        else:
            sx, sy = self._src_point
            self._offset = (sx - tx, sy - ty)
        self._redo.clear()
        self._stroke_dirty_patches = []
        self._stroke_dirty_mask = set()
        self._painting = True
        self._stroke_last_pos = (scene_pos.x(), scene_pos.y())
        self._paint_segment(scene_pos)
    TILE = 64

    def _snapshot_tiles_for_dab(self, tx: int, ty: int, r: int) -> None:
        h, w = self._image.shape[:2]
        x0 = max(0, tx - r)
        x1 = min(w, tx + r + 1)
        y0 = max(0, ty - r)
        y1 = min(h, ty + r + 1)
        t0x = x0 // self.TILE
        t1x = (x1 - 1) // self.TILE
        t0y = y0 // self.TILE
        t1y = (y1 - 1) // self.TILE
        for tiy in range(t0y, t1y + 1):
            for tix in range(t0x, t1x + 1):
                key = (tiy, tix)
                if key in self._stroke_dirty_mask:
                    continue
                self._stroke_dirty_mask.add(key)
                py0 = tiy * self.TILE
                px0 = tix * self.TILE
                py1 = min(h, py0 + self.TILE)
                px1 = min(w, px0 + self.TILE)
                self._stroke_dirty_patches.append(
                    (py0, px0, self._image[py0:py1, px0:px1].copy())
                )

    def _end_paint(self) -> None:
        self._painting = False
        self._stroke_last_pos = None
        if self._stroke_dirty_patches:
            self._undo.append(self._stroke_dirty_patches)
            if len(self._undo) > 20:
                self._undo.pop(0)
            self._update_undo_redo_buttons()
        self._stroke_dirty_patches = []
        self._stroke_dirty_mask = set()
        self._display = self._display_stretched if self.cb_autostretch.isChecked() else self._display_raw
        self._refresh_pix()

    def _paint_segment(self, scene_pos: QPointF) -> None:
        if not (self._painting and (self._has_source or self._eraser)):
            return
        x1, y1 = float(scene_pos.x()), float(scene_pos.y())
        if self._stroke_last_pos is None:
            self._stroke_last_pos = (x1, y1)
        x0, y0 = self._stroke_last_pos
        dx = x1 - x0
        dy = y1 - y0
        dist = float((dx * dx + dy * dy) ** 0.5)
        radius = int(self.s_radius.value())
        feather = float(self.s_feather.value()) / 100.0
        opacity = float(self.s_opacity.value()) / 100.0
        spacing = max(1.0, radius * self._stroke_spacing_frac)
        steps = max(1, int(dist / spacing))
        mask = self._get_mask(radius, feather)
        ox, oy = self._offset
        h, w = self._image.shape[:2]
        # _display_raw is normally the very array _image is; blending into it
        # as well would apply every dab twice (50 % opacity came out as 75 %).
        raw_separate = self._display_raw is not self._image
        for i in range(1, steps + 1):
            t = i / steps
            xt = x0 + dx * t
            yt = y0 + dy * t
            tx, ty = int(round(xt)), int(round(yt))
            if not (0 <= tx < w and 0 <= ty < h):
                continue
            self._snapshot_tiles_for_dab(tx, ty, radius)
            if self._eraser:
                fill_dab_inplace(self._image, tx, ty, self._fill, mask, radius, opacity)
                if raw_separate:
                    fill_dab_inplace(self._display_raw, tx, ty, self._fill, mask, radius, opacity)
                fill_dab_inplace(self._display_stretched, tx, ty, self._fill_st, mask, radius, opacity)
                continue
            sx, sy = tx + ox, ty + oy
            _blend_clone_inplace(self._image, tx, ty, sx, sy, mask, radius, opacity)
            if raw_separate:
                _blend_clone_inplace(self._display_raw, tx, ty, sx, sy, mask, radius, opacity)
            _blend_clone_inplace(self._display_stretched, tx, ty, sx, sy, mask, radius, opacity)
        self._stroke_last_pos = (x1, y1)
        self._schedule_paint_refresh()

    def _update_source_overlay(self, tgt_scene_pos: QPointF):
        if not self._has_source or self._eraser:
            self.src_x1.setVisible(False)
            self.src_x2.setVisible(False)
            self.link.setVisible(False)
            return

        tx, ty = float(tgt_scene_pos.x()), float(tgt_scene_pos.y())

        if self._painting:
            sx = tx + float(self._offset[0])
            sy = ty + float(self._offset[1])

            self._draw_source_x(sx, sy, size=8)
            self.src_x1.setVisible(True)
            self.src_x2.setVisible(True)

            self.link.setLine(tx, ty, sx, sy)
            self.link.setVisible(True)
        else:
            sx, sy = self._src_point
            self._draw_source_x(float(sx), float(sy), size=8)
            self.src_x1.setVisible(True)
            self.src_x2.setVisible(True)
            self.link.setVisible(False)

    def _draw_source_x(self, x: float, y: float, size: int = 8):
        s = float(size)
        self.src_x1.setLine(x - s, y - s, x + s, y + s)
        self.src_x2.setLine(x - s, y + s, x + s, y - s)

    def _wheel_zoom(self, ev: QWheelEvent):
        """
        Mouse wheel / trackpad zoom anchored at the cursor position.
        Supports both plain wheel and Ctrl+wheel.
        """
        old_scene_pos = self.view.mapToScene(ev.position().toPoint())

        # Prefer smooth trackpad deltas
        dy = ev.pixelDelta().y()
        if dy != 0:
            abs_dy = abs(dy)
            ctrl_down = bool(ev.modifiers() & Qt.KeyboardModifier.ControlModifier)

            if abs_dy <= 3:
                base_factor = 1.012 if ctrl_down else 1.010
            elif abs_dy <= 10:
                base_factor = 1.025 if ctrl_down else 1.020
            else:
                base_factor = 1.040 if ctrl_down else 1.030

            factor = base_factor if dy > 0 else 1.0 / base_factor
        else:
            dy = ev.angleDelta().y()
            if dy == 0:
                ev.accept()
                return

            ctrl_down = bool(ev.modifiers() & Qt.KeyboardModifier.ControlModifier)
            step = 1.25 if ctrl_down else 1.15
            factor = step if dy > 0 else 1.0 / step

        new_zoom = max(0.05, min(4.0, self._zoom * factor))
        if abs(new_zoom - self._zoom) < 1e-6:
            ev.accept()
            return

        self._set_zoom(new_zoom)

        # Keep point under cursor stable after zoom
        new_scene_pos = self.view.mapToScene(ev.position().toPoint())
        delta = new_scene_pos - old_scene_pos

        hsb = self.view.horizontalScrollBar()
        vsb = self.view.verticalScrollBar()
        hsb.setValue(int(round(hsb.value() + delta.x() * self._zoom)))
        vsb.setValue(int(round(vsb.value() + delta.y() * self._zoom)))

        ev.accept()

    def _set_zoom(self, z: float):
        z = float(max(0.05, min(4.0, z)))
        if abs(z - self._zoom) < 1e-4:
            return
        self._zoom = z
        self.view.resetTransform()
        self.view.scale(self._zoom, self._zoom)

    def _fit_view(self):
        if self.pix is None or self.pix.pixmap().isNull():
            return
        br = self.pix.boundingRect()
        if br.isNull():
            return
        self.scene.setSceneRect(br)
        self.view.resetTransform()
        self.view.fitInView(br, Qt.AspectRatioMode.KeepAspectRatio)
        t = self.view.transform()
        self._zoom = t.m11()

    def _undo_step(self) -> None:
        if not self._undo:
            return
        patches = self._undo.pop()
        redo_patches = []
        for py0, px0, pre in patches:
            ph, pw = pre.shape[:2]
            redo_patches.append((py0, px0, self._image[py0:py0 + ph, px0:px0 + pw].copy()))
            self._image[py0:py0 + ph, px0:px0 + pw] = pre
            self._display_raw[py0:py0 + ph, px0:px0 + pw] = pre
        self._redo.append(redo_patches)
        self._update_display_autostretch()
        self._update_undo_redo_buttons()

    def _redo_step(self) -> None:
        if not self._redo:
            return
        patches = self._redo.pop()
        undo_patches = []
        for py0, px0, post in patches:
            ph, pw = post.shape[:2]
            undo_patches.append((py0, px0, self._image[py0:py0 + ph, px0:px0 + pw].copy()))
            self._image[py0:py0 + ph, px0:px0 + pw] = post
            self._display_raw[py0:py0 + ph, px0:px0 + pw] = post
        self._undo.append(undo_patches)
        self._update_display_autostretch()
        self._update_undo_redo_buttons()

    def _commit_to_doc(self):
        out = self._image
        if self._orig_mono:
            mono = np.mean(out, axis=2, dtype=np.float32)
            if len(self._orig_shape) == 3 and self._orig_shape[2] == 1:
                mono = mono[:, :, None]
            out = mono.astype(np.float32, copy=False)
        else:
            if out.ndim == 2:
                out = np.repeat(out[:, :, None], 3, axis=2)
            elif out.ndim == 3 and out.shape[2] >= 3:
                out = out[:, :, :3]

        out = np.clip(out, 0.0, 1.0).astype(np.float32, copy=False)

        applied = False
        try:
            if hasattr(self._doc, "set_image"):
                self._doc.set_image(out, step_name="Clone Stamp")
                applied = True
            elif hasattr(self._doc, "image"):
                self._doc.image = out
                applied = True
        except Exception as e:
            QMessageBox.critical(self, self.tr("Clone Stamp"), self.tr("Failed to write to document:\n{0}").format(e))
            return

        if applied and hasattr(self.parent(), "_refresh_active_view"):
            try:
                self.parent()._refresh_active_view()
            except Exception:
                pass

        try:
            self._save_window_geometry()
        except Exception:
            pass
        self.accept()

    def _np_to_qpix(self, img: np.ndarray) -> QPixmap:
        arr = np.ascontiguousarray(np.clip(img * 255.0, 0, 255).astype(np.uint8))
        if arr.ndim == 2:
            h, w = arr.shape
            arr = np.repeat(arr[:, :, None], 3, axis=2)
            qimg = QImage(arr.data, w, h, 3 * w, QImage.Format.Format_RGB888)
        else:
            h, w, _ = arr.shape
            qimg = QImage(arr.data, w, h, 3 * w, QImage.Format.Format_RGB888)
        return QPixmap.fromImage(qimg)

    def _refresh_pix(self):
        self.pix.setPixmap(self._np_to_qpix(self._display))
        self.circle.setVisible(False)

        if not getattr(self, "_did_initial_fit", False):
            self._did_initial_fit = True
            QTimer.singleShot(0, self._fit_view)

    def _restore_window_geometry(self):
        try:
            s = QSettings()
            g = s.value("clone_stamp/window_geometry", None)
            if g is not None:
                self.restoreGeometry(g)
        except Exception:
            pass

    def _save_window_geometry(self):
        try:
            s = QSettings()
            s.setValue("clone_stamp/window_geometry", self.saveGeometry())
        except Exception:
            pass

    def showEvent(self, ev):
        super().showEvent(ev)

        if not getattr(self, "_geom_restored", False):
            self._geom_restored = True

            def _after_restore_refit():
                self._restore_window_geometry()
                self._fit_view()

            QTimer.singleShot(0, _after_restore_refit)
            return

        QTimer.singleShot(0, self._fit_view)

    def closeEvent(self, ev) -> None:
        try:
            self._end_space_pan()
            QApplication.instance().removeEventFilter(self)
        except Exception:
            pass
        try:
            self._save_window_geometry()
        except Exception:
            pass
        try:
            self._release_memory()
        except Exception:
            pass
        super().closeEvent(ev)

    def _release_memory(self):
        """Drop full-frame buffers and preview pixmap so RAM can be reclaimed."""
        if getattr(self, "_memory_released", False):
            return
        self._memory_released = True

        self._image = None
        self._display_raw = None
        self._display_stretched = None
        self._display = None
        self._doc = None
        try:
            self._undo.clear()
        except Exception:
            self._undo = []
        try:
            self._redo.clear()
        except Exception:
            self._redo = []
        self._mask_cache = None
        self._stroke_dirty_patches = []
        self._stroke_dirty_mask = set()

        try:
            self.pix.setPixmap(QPixmap())
        except Exception:
            pass
        try:
            self.scene.clear()
        except Exception:
            pass

        try:
            from setiastro.saspro.free_torch_memory import trim_process_memory
            trim_process_memory()
        except Exception:
            pass