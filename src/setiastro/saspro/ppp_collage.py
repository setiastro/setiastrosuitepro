#saspro/ppp_collage.py
# SetiAstro Suite Pro  ·  Franklin Marek  ·  www.setiastro.com
"""
Pop Art Collage for the Perfect Palette Picker: every palette (or the ones
you tick) side by side in one borderless grid, each tile labelled with its
palette name, sized for a print (8 x 10 in ... 20 x 30 in at a chosen DPI)
or a screen, and opened as a new image.

Each tile is exactly what Push Final gives for that palette before
balancing: the same mapping and the same clip / divide-by-maximum
(_ppp_finish_rgb), computed at full resolution, then centre-cropped to fill
its cell and resized. Labels are drawn last, on the GUI thread.
"""
from __future__ import annotations

import threading

import cv2
import numpy as np
from PyQt6.QtCore import QRect, QSettings, Qt, QThread, pyqtSignal
from PyQt6.QtGui import (QBrush, QColor, QFont, QFontMetrics, QImage, QPainter, QPainterPath,
                         QPen, QPixmap)
from PyQt6.QtWidgets import (QCheckBox, QComboBox, QDialog, QGridLayout, QGroupBox, QHBoxLayout,
                             QLabel, QProgressBar, QPushButton, QSpinBox, QVBoxLayout)

from setiastro.saspro.thread_keeper import start_owned_thread
from setiastro.saspro.widgets.viewport_preview import ViewportPreview

_KEY = "perfect_palette_picker/collage/"
_PREVIEW_SIDE = 2600     # longest side of the preview's own picture, in px
_TILE_BOX = 560          # the preview's tiles are made to cover about twice this width
_BIG_MP = 150.0          # above this the size label turns amber


class _Cancelled(Exception):
    pass


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------

def auto_grid(n: int, out_w: int, out_h: int, img_aspect: float, gap: int = 0) -> tuple[int, int]:
    """(cols, rows) for n tiles that crops the images least, with no empty row."""
    best = None
    for cols in range(1, max(1, n) + 1):
        rows = -(-n // cols)
        if cols * rows - n >= cols:
            continue
        cw = (out_w - gap * (cols - 1)) / cols
        ch = (out_h - gap * (rows - 1)) / rows
        if cw < 8 or ch < 8:
            continue
        a = cw / ch
        crop = 1.0 - min(a / img_aspect, img_aspect / a)     # share of each image cut away
        empty = (cols * rows - n) / (cols * rows)
        score = crop + 0.6 * empty
        if best is None or score < best[0] - 1e-9:
            best = (score, cols, rows)
    return (best[1], best[2]) if best else (max(1, n), 1)


def tile_rects(n: int, out_w: int, out_h: int, cols: int, rows: int, gap: int = 0) -> list[tuple]:
    """(x, y, w, h) for each of n tiles, row by row. The cells tile the canvas
    exactly (gap pixels between them); a partial last row is centred."""
    xs = [round(i * (out_w + gap) / cols) for i in range(cols + 1)]
    ys = [round(j * (out_h + gap) / rows) for j in range(rows + 1)]
    rects = []
    for k in range(n):
        r, c = divmod(k, cols)
        in_row = min(cols, n - r * cols)
        shift = round((cols - in_row) / 2 * (out_w + gap) / cols) if in_row < cols else 0
        x0 = xs[c] + shift
        x1 = xs[c + 1] - gap + shift
        y0, y1 = ys[r], ys[r + 1] - gap
        rects.append((int(x0), int(y0), max(1, int(x1 - x0)), max(1, int(y1 - y0))))
    return rects


def _cover(rgb: np.ndarray, w: int, h: int) -> np.ndarray:
    """Centre crop to the w:h aspect, then resize to w x h (area when shrinking)."""
    H, W = rgb.shape[:2]
    a = w / h
    if W / H > a:
        cw = max(1, int(round(H * a)))
        x0 = (W - cw) // 2
        crop = rgb[:, x0:x0 + cw]
    else:
        chh = max(1, int(round(W / a)))
        y0 = (H - chh) // 2
        crop = rgb[y0:y0 + chh]
    crop = np.ascontiguousarray(crop)
    shrink = crop.shape[1] >= w and crop.shape[0] >= h
    out = cv2.resize(crop, (w, h), interpolation=cv2.INTER_AREA if shrink else cv2.INTER_CUBIC)
    return np.clip(out, 0.0, 1.0, out=out) if not shrink else out


# ---------------------------------------------------------------------------
# The build (off the GUI thread)
# ---------------------------------------------------------------------------

def build_collage(mapper, names, picks, out_w, out_h, cols, rows, gap, bg,
                  progress=None, cancelled=None):
    """-> (canvas float32 HxWx3, [(name, x, y, w, h, built)], (src_h, src_w))."""
    from setiastro.saspro.perfect_palette_picker import (
        _ppp_finish_rgb, _ppp_map, _ppp_match_sizes, _ppp_synth)
    ha, oo, si = _ppp_match_sizes(*_ppp_synth(*picks))
    src = next(x for x in (ha, oo, si) if x is not None)
    canvas = np.empty((out_h, out_w, 3), np.float32)
    canvas[:] = np.asarray(bg, np.float32)
    rects = tile_rects(len(names), out_w, out_h, cols, rows, gap)
    placed = []
    for k, (name, (x, y, w, h)) in enumerate(zip(names, rects)):
        if cancelled is not None and cancelled():
            raise _Cancelled()
        if progress is not None:
            progress(k, len(names), name)
        r, g, b = _ppp_map(mapper, name, ha, oo, si)
        if any(c is None for c in (r, g, b)):
            placed.append((name, x, y, w, h, False))
            continue
        rgb = _ppp_finish_rgb(r, g, b)[0]                     # Push Final's preview math
        del r, g, b
        canvas[y:y + h, x:x + w] = _cover(rgb, w, h)
        del rgb
        placed.append((name, x, y, w, h, True))
    if progress is not None:
        progress(len(names), len(names), "")
    return canvas, placed, tuple(src.shape[:2])


def preview_tiles(mapper, names, picks, box_w, box_h):
    """{palette: QImage} for the preview: the collage's own maths on channels shrunk to about
    twice box_w x box_h, whole frame each. A palette that cannot be built is left out."""
    from setiastro.saspro.perfect_palette_picker import (
        _ppp_finish_rgb, _ppp_map, _ppp_thumb_channels)
    ha, oo, si = _ppp_thumb_channels(*picks, box_w, box_h)
    out = {}
    for name in names:
        r, g, b = _ppp_map(mapper, name, ha, oo, si)
        if not any(c is None for c in (r, g, b)):
            out[name] = _ppp_finish_rgb(r, g, b)[2]
    return out


class _CollageJob(QThread):
    progressed = pyqtSignal(int, int, str)
    done = pyqtSignal(object)          # ("ok", result) / ("err", message) / ("cancel", None)

    def __init__(self, args):
        super().__init__(None)
        self._args = args
        self._stop = threading.Event()

    def cancel(self):
        self._stop.set()

    def run(self):
        args, self._args = self._args, None
        try:
            out = ("ok", build_collage(*args, progress=lambda k, n, s: self.progressed.emit(k, n, s),
                                       cancelled=self._stop.is_set))
        except _Cancelled:
            out = ("cancel", None)
        except Exception as e:
            import traceback
            traceback.print_exc()
            out = ("err", f"{type(e).__name__}: {e}")
        del args
        self.done.emit(out)


# ---------------------------------------------------------------------------
# Labels
# ---------------------------------------------------------------------------

def _label_colors(style: int):
    # 0: white text, dark outline; 1: black text, light outline
    return (QColor(255, 255, 255), QColor(0, 0, 0, 200)) if style == 0 else \
           (QColor(0, 0, 0), QColor(255, 255, 255, 210))


def _label_font(px: int) -> QFont:
    f = QFont()
    f.setPixelSize(max(6, int(px)))
    f.setBold(True)
    return f


def _label_box(name, x, y, w, h, pct, pos):
    """(font, path offset x, y, box rect) for a tile's label; pos: 'bl','bc','br','tl','tc'."""
    px = max(8, int(round(h * pct / 100.0)))
    font = _label_font(px)
    fm = QFontMetrics(font)
    ow = max(1, px // 9)
    tw, th = fm.horizontalAdvance(name), fm.height()
    bw, bh = tw + 2 * ow + 2, th + 2 * ow + 2
    pad = max(3, int(0.035 * min(w, h)))
    ty = y + h - pad - bh if pos.startswith("b") else y + pad
    if pos.endswith("l"):
        tx = x + pad
    elif pos.endswith("r"):
        tx = x + w - pad - bw
    else:
        tx = x + (w - bw) // 2
    tx = max(x, min(tx, x + w - bw))
    ty = max(y, min(ty, y + h - bh))
    return font, fm, ow, QRect(int(tx), int(ty), int(min(bw, w)), int(min(bh, h)))


def _paint_label(p: QPainter, name, font, fm, ow, box: QRect, style: int):
    fill, outline = _label_colors(style)
    path = QPainterPath()
    path.addText(box.x() + ow + 1, box.y() + ow + 1 + fm.ascent(), font, name)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    p.strokePath(path, QPen(outline, 2 * ow, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap,
                            Qt.PenJoinStyle.RoundJoin))
    p.fillPath(path, QBrush(fill))


def draw_labels(canvas: np.ndarray, placed, pct: float, pos: str, style: int) -> None:
    """Draw each tile's name into the float canvas (in place), one small
    ARGB patch per label, alpha-composited."""
    for name, x, y, w, h, _ok in placed:
        font, fm, ow, box = _label_box(name, x, y, w, h, pct, pos)
        bw, bh = box.width(), box.height()
        if bw < 2 or bh < 2:
            continue
        img = QImage(bw, bh, QImage.Format.Format_ARGB32_Premultiplied)
        img.fill(0)
        p = QPainter(img)
        _paint_label(p, name, font, fm, ow, QRect(0, 0, bw, bh), style)
        p.end()
        ptr = img.constBits()
        ptr.setsize(img.sizeInBytes())
        a = np.frombuffer(ptr, np.uint8).reshape(bh, img.bytesPerLine())[:, :bw * 4].reshape(bh, bw, 4)
        a = a.astype(np.float32) / 255.0                       # BGRA, premultiplied
        alpha = a[..., 3:4]
        rgb = a[..., 2::-1]
        region = canvas[box.y():box.y() + bh, box.x():box.x() + bw]
        region *= (1.0 - alpha)
        region += rgb


# ---------------------------------------------------------------------------
# The dialog
# ---------------------------------------------------------------------------

class PopArtCollageDialog(QDialog):
    """Options, a live layout preview, and Create Collage. Opened from the
    Perfect Palette Picker (owner), which supplies the channels and mapper."""

    def __init__(self, owner):
        super().__init__(owner)
        self._owner = owner
        self.setWindowTitle(self.tr("Pop Art Collage"))
        self._job = None
        self._settings = QSettings()
        self._tiles: dict = {}          # palette -> QPixmap, sharper than the gallery's thumbnails
        self._tiles_rev = None          # the picker's _inputs_rev they were made from
        self._tiles_job, self._tiles_for = None, None
        self._closed = False
        self._picture = None            # the preview as an (h, w, 3) uint8 array
        self._ratio = 1.0               # its pixels per pixel of the finished collage

        # (key, label, w, h, unit) with w <= h for prints (portrait), screens as landscape
        self._sizes = [
            ("8x10", self.tr("Print 8 × 10 in"), 8.0, 10.0, "in"),
            ("letter", self.tr("Print 8.5 × 11 in (Letter)"), 8.5, 11.0, "in"),
            ("a4", self.tr("Print A4 (8.27 × 11.69 in)"), 8.27, 11.69, "in"),
            ("10x12", self.tr("Print 10 × 12 in"), 10.0, 12.0, "in"),
            ("11x14", self.tr("Print 11 × 14 in"), 11.0, 14.0, "in"),
            ("12x16", self.tr("Print 12 × 16 in"), 12.0, 16.0, "in"),
            ("16x20", self.tr("Print 16 × 20 in"), 16.0, 20.0, "in"),
            ("18x24", self.tr("Print 18 × 24 in"), 18.0, 24.0, "in"),
            ("20x30", self.tr("Print 20 × 30 in"), 20.0, 30.0, "in"),
            ("4k", self.tr("Screen 3840 × 2160 px (4K)"), 3840, 2160, "px"),
            ("hd", self.tr("Screen 1920 × 1080 px (HD)"), 1920, 1080, "px"),
            ("custom", self.tr("Custom size (px)"), 0, 0, "px"),
        ]

        root = QVBoxLayout(self)
        top = QHBoxLayout()
        root.addLayout(top, 1)
        left = QVBoxLayout()
        top.addLayout(left, 0)

        # --- palettes ---------------------------------------------------------
        g_pal = QGroupBox(self.tr("Palettes"), self)
        gl = QGridLayout(g_pal)
        self._pal_chk: dict[str, QCheckBox] = {}
        buildable = self._buildable()
        for i, name in enumerate(owner.PALETTES):
            cb = QCheckBox(name, g_pal)
            cb.setChecked(True)
            if name not in buildable:
                cb.setEnabled(False)
                cb.setToolTip(self.tr("Not possible with the channels loaded now."))
            cb.toggled.connect(self._changed)
            self._pal_chk[name] = cb
            gl.addWidget(cb, i // 3, i % 3)
        row = QHBoxLayout()
        b_all = QPushButton(self.tr("All"), g_pal)
        b_all.setToolTip(self.tr("Tick every palette that can be built."))
        b_all.clicked.connect(lambda: self._set_all(True))
        b_none = QPushButton(self.tr("None"), g_pal)
        b_none.setToolTip(self.tr("Untick every palette, to pick a few by hand."))
        b_none.clicked.connect(lambda: self._set_all(False))
        row.addWidget(b_all)
        row.addWidget(b_none)
        row.addStretch(1)
        gl.addLayout(row, (len(owner.PALETTES) + 2) // 3, 0, 1, 3)
        left.addWidget(g_pal)

        # --- size -------------------------------------------------------------
        g_size = QGroupBox(self.tr("Size"), self)
        gs = QGridLayout(g_size)
        self.cmb_size = QComboBox(g_size)
        for key, label, *_ in self._sizes:
            self.cmb_size.addItem(label, key)
        self.cmb_size.setToolTip(self.tr(
            "The finished size. Print sizes use the DPI below (300 is photo-print quality); "
            "11 × 14 in fits a 14 in frame."))
        self.cmb_orient = QComboBox(g_size)
        self.cmb_orient.addItem(self.tr("Landscape"), "landscape")
        self.cmb_orient.addItem(self.tr("Portrait"), "portrait")
        # Portrait by default: 18 frames of a 3:2 camera fill a tall print as a
        # 3 x 6 grid with almost no cropping and no empty cells
        self.cmb_orient.setCurrentIndex(1)
        self.cmb_orient.setToolTip(self.tr("Wide or tall."))
        self.sp_dpi = QSpinBox(g_size)
        self.sp_dpi.setRange(72, 600)
        self.sp_dpi.setValue(300)
        self.sp_dpi.setSuffix(" DPI")
        self.sp_dpi.setToolTip(self.tr("Pixels per inch for the print sizes. 300 is photo quality; "
                                       "150-200 is plenty for a poster seen from a few feet."))
        self.sp_w = QSpinBox(g_size)
        self.sp_h = QSpinBox(g_size)
        for sp, v in ((self.sp_w, 3000), (self.sp_h, 2000)):
            sp.setRange(200, 20000)
            sp.setValue(v)
            sp.setSuffix(" px")
        self.sp_w.setToolTip(self.tr("Width in pixels (Custom size)."))
        self.sp_h.setToolTip(self.tr("Height in pixels (Custom size)."))
        gs.addWidget(self.cmb_size, 0, 0, 1, 2)
        gs.addWidget(self.cmb_orient, 1, 0)
        gs.addWidget(self.sp_dpi, 1, 1)
        gs.addWidget(self.sp_w, 2, 0)
        gs.addWidget(self.sp_h, 2, 1)
        left.addWidget(g_size)

        # --- layout -----------------------------------------------------------
        g_lay = QGroupBox(self.tr("Layout"), self)
        glay = QGridLayout(g_lay)
        self.sp_cols = QSpinBox(g_lay)
        self.sp_cols.setRange(0, 18)
        self.sp_cols.setSpecialValueText(self.tr("Auto"))
        self.sp_cols.setToolTip(self.tr(
            "Tiles per row. Auto picks the grid that crops the images least for this size."))
        self.sp_gap = QSpinBox(g_lay)
        self.sp_gap.setRange(0, 200)
        self.sp_gap.setSuffix(" px")
        self.sp_gap.setToolTip(self.tr("Space between the tiles. 0 = borderless."))
        self.cmb_bg = QComboBox(g_lay)
        self.cmb_bg.addItem(self.tr("Black"), (0.0, 0.0, 0.0))
        self.cmb_bg.addItem(self.tr("White"), (1.0, 1.0, 1.0))
        self.cmb_bg.addItem(self.tr("Gray"), (0.5, 0.5, 0.5))
        self.cmb_bg.setToolTip(self.tr("Color of the spacing, and of any empty cells."))
        glay.addWidget(QLabel(self.tr("Columns:"), g_lay), 0, 0)
        glay.addWidget(self.sp_cols, 0, 1)
        glay.addWidget(QLabel(self.tr("Spacing:"), g_lay), 1, 0)
        glay.addWidget(self.sp_gap, 1, 1)
        glay.addWidget(self.cmb_bg, 1, 2)
        left.addWidget(g_lay)

        # --- names ------------------------------------------------------------
        g_lab = QGroupBox(self.tr("Names"), self)
        gn = QGridLayout(g_lab)
        self.chk_names = QCheckBox(self.tr("Show palette names"), g_lab)
        self.chk_names.setChecked(True)
        self.chk_names.setToolTip(self.tr("Write each palette's name on its tile."))
        self.cmb_pos = QComboBox(g_lab)
        for label, key in ((self.tr("Bottom left"), "bl"), (self.tr("Bottom center"), "bc"),
                           (self.tr("Bottom right"), "br"), (self.tr("Top left"), "tl"),
                           (self.tr("Top center"), "tc")):
            self.cmb_pos.addItem(label, key)
        self.cmb_pos.setToolTip(self.tr("Where on each tile the name goes."))
        self.sp_pct = QSpinBox(g_lab)
        self.sp_pct.setRange(2, 25)
        self.sp_pct.setValue(7)
        self.sp_pct.setSuffix(" %")
        self.sp_pct.setToolTip(self.tr("Height of the names, as a share of a tile's height."))
        self.cmb_style = QComboBox(g_lab)
        self.cmb_style.addItem(self.tr("White, dark outline"), 0)
        self.cmb_style.addItem(self.tr("Black, light outline"), 1)
        self.cmb_style.setToolTip(self.tr("Text color. The outline keeps it readable on any palette."))
        gn.addWidget(self.chk_names, 0, 0, 1, 2)
        gn.addWidget(self.cmb_pos, 1, 0)
        gn.addWidget(self.sp_pct, 1, 1)
        gn.addWidget(self.cmb_style, 2, 0, 1, 2)
        left.addWidget(g_lab)
        left.addStretch(1)

        # --- preview + info ----------------------------------------------------
        right = QVBoxLayout()
        top.addLayout(right, 1)
        self.preview = ViewportPreview(lambda x0, y0, x1, y1, _step: None if self._picture is None
                                       else self._picture[y0:y1, x0:x1], self)
        self.preview.setMinimumSize(460, 340)
        self.preview.setToolTip(self.tr(
            "Mouse wheel zooms at the cursor; left-drag pans. The preview is made at a reduced size; "
            "the collage itself is built from the full-resolution palettes."))
        right.addWidget(self.preview, 1)
        self.info = QLabel(self)
        self.info.setWordWrap(True)
        right.addWidget(self.info)
        self.progress = QProgressBar(self)
        self.progress.setVisible(False)
        right.addWidget(self.progress)

        # --- buttons ------------------------------------------------------------
        btns = QHBoxLayout()
        from setiastro.saspro.widgets.factory_reset import make_reset_button, snapshot_controls, \
            restore_controls
        self._restore_controls = restore_controls
        self.btn_reset = make_reset_button(self)
        self.btn_reset.clicked.connect(self._reset)
        btns.addWidget(self.btn_reset)
        btns.addStretch(1)
        self.btn_create = QPushButton(self.tr("Create Collage"), self)
        self.btn_create.setToolTip(self.tr(
            "Build every ticked palette at full resolution, lay them out at the chosen size and "
            "open the collage as a new image."))
        try:
            from setiastro.saspro.widgets.action_prompt import style_action_button
            style_action_button(self.btn_create, "recommended")
        except Exception:
            pass
        self.btn_create.clicked.connect(self._create)
        self.btn_cancel = QPushButton(self.tr("Cancel"), self)
        self.btn_cancel.setToolTip(self.tr("Stop building the collage."))
        self.btn_cancel.setVisible(False)
        self.btn_cancel.clicked.connect(self._cancel_job)
        self.btn_close = QPushButton(self.tr("Close"), self)
        self.btn_close.clicked.connect(self.close)
        btns.addWidget(self.btn_create)
        btns.addWidget(self.btn_cancel)
        btns.addWidget(self.btn_close)
        root.addLayout(btns)
        # 100 % is one pixel of the finished collage per screen pixel
        self.zoom_bar = self.preview.zoom_bar_under(
            self, actual=lambda: self.preview.zoom_by(1.0 / max(self.preview.zoom * self._ratio, 1e-9)),
            scale=lambda: self.preview.zoom * self._ratio, reduced=lambda: self._ratio < 1.0)
        scr = self.screen().availableGeometry()
        self.resize(min(1180, int(scr.width() * 0.8)), min(820, int(scr.height() * 0.85)))

        for w in (self.cmb_size, self.cmb_orient, self.cmb_bg, self.cmb_pos, self.cmb_style):
            w.currentIndexChanged.connect(self._changed)
        for w in (self.sp_dpi, self.sp_w, self.sp_h, self.sp_cols, self.sp_gap, self.sp_pct):
            w.valueChanged.connect(self._changed)
        self.chk_names.toggled.connect(self._changed)

        self._factory = snapshot_controls(self)
        self._load()
        self._changed()

    # -- settings ----------------------------------------------------------------
    def _load(self):
        s = self._settings
        try:
            k = s.value(_KEY + "size", "11x14")
            i = self.cmb_size.findData(k)
            if i >= 0:
                self.cmb_size.setCurrentIndex(i)
            for cmb, name in ((self.cmb_orient, "orient"), (self.cmb_pos, "pos")):
                v = s.value(_KEY + name, None)
                i = cmb.findData(v) if v is not None else -1
                if i >= 0:
                    cmb.setCurrentIndex(i)
            self.cmb_bg.setCurrentIndex(max(0, min(2, s.value(_KEY + "bg", 0, type=int))))
            self.cmb_style.setCurrentIndex(max(0, min(1, s.value(_KEY + "style", 0, type=int))))
            self.sp_dpi.setValue(s.value(_KEY + "dpi", 300, type=int))
            self.sp_w.setValue(s.value(_KEY + "w", 3000, type=int))
            self.sp_h.setValue(s.value(_KEY + "h", 2000, type=int))
            self.sp_cols.setValue(s.value(_KEY + "cols", 0, type=int))
            self.sp_gap.setValue(s.value(_KEY + "gap", 0, type=int))
            self.sp_pct.setValue(s.value(_KEY + "pct", 7, type=int))
            self.chk_names.setChecked(s.value(_KEY + "names", True, type=bool))
            off = set(s.value(_KEY + "off", "", type=str).split("|")) - {""}
            for name, cb in self._pal_chk.items():
                if cb.isEnabled():
                    cb.setChecked(name not in off)
        except Exception:
            pass

    def _save(self):
        s = self._settings
        try:
            s.setValue(_KEY + "size", self.cmb_size.currentData())
            s.setValue(_KEY + "orient", self.cmb_orient.currentData())
            s.setValue(_KEY + "pos", self.cmb_pos.currentData())
            s.setValue(_KEY + "bg", self.cmb_bg.currentIndex())
            s.setValue(_KEY + "style", self.cmb_style.currentIndex())
            s.setValue(_KEY + "dpi", self.sp_dpi.value())
            s.setValue(_KEY + "w", self.sp_w.value())
            s.setValue(_KEY + "h", self.sp_h.value())
            s.setValue(_KEY + "cols", self.sp_cols.value())
            s.setValue(_KEY + "gap", self.sp_gap.value())
            s.setValue(_KEY + "pct", self.sp_pct.value())
            s.setValue(_KEY + "names", self.chk_names.isChecked())
            s.setValue(_KEY + "off", "|".join(n for n, cb in self._pal_chk.items()
                                              if cb.isEnabled() and not cb.isChecked()))
        except Exception:
            pass

    def _reset(self):
        self._restore_controls(self._factory)
        self._changed()

    # -- state ---------------------------------------------------------------------
    def _buildable(self) -> set:
        """Palettes the mapper can build from the channels loaded now (tried on 2 x 2 stand-ins)."""
        o = self._owner
        try:
            from setiastro.saspro.perfect_palette_picker import _ppp_synth
            picks = o._picked_inputs()
            tiny = [None if x is None else np.full((2, 2) + tuple(np.shape(x)[2:]), 0.5, np.float32)
                    for x in picks]
            ha, oo, si = _ppp_synth(*tiny)
            ok = set()
            for name in o.PALETTES:
                try:
                    r, g, b = o._map_channels_or_special(name, ha, oo, si)
                    if all(c is not None for c in (r, g, b)):
                        ok.add(name)
                except Exception:
                    pass
            return ok
        except Exception:
            return set(o.PALETTES)

    def _set_all(self, on: bool):
        for cb in self._pal_chk.values():
            if cb.isEnabled():
                cb.blockSignals(True)
                cb.setChecked(on)
                cb.blockSignals(False)
        self._changed()

    def _chosen(self) -> list:
        return [n for n in self._owner.PALETTES
                if self._pal_chk[n].isEnabled() and self._pal_chk[n].isChecked()]

    def _src_aspect(self) -> float:
        try:
            from setiastro.saspro.perfect_palette_picker import _ppp_synth_shapes
            shp = next((s for s in _ppp_synth_shapes(*self._owner._picked_inputs()) if s), None)
            if shp:
                return shp[1] / max(1, shp[0])
        except Exception:
            pass
        return 1.5

    def _out_size(self) -> tuple[int, int]:
        key, _label, a, b, unit = self._sizes[max(0, self.cmb_size.currentIndex())]
        if key == "custom":
            w, h = self.sp_w.value(), self.sp_h.value()
        elif unit == "in":
            dpi = self.sp_dpi.value()
            w, h = int(round(a * dpi)), int(round(b * dpi))      # portrait
            if self.cmb_orient.currentData() == "landscape":
                w, h = h, w
        else:
            w, h = int(a), int(b)                                  # landscape
            if self.cmb_orient.currentData() == "portrait":
                w, h = h, w
        return max(16, w), max(16, h)

    def _grid(self, n, w, h) -> tuple[int, int]:
        cols = self.sp_cols.value()
        if cols <= 0:
            return auto_grid(n, w, h, self._src_aspect(), self.sp_gap.value())
        cols = min(cols, max(1, n))
        return cols, -(-n // cols)

    def _changed(self, *_):
        key = self.cmb_size.currentData()
        unit = next((u for k, *_x, u in self._sizes if k == key), "px")
        self.sp_dpi.setEnabled(unit == "in")
        self.sp_w.setEnabled(key == "custom")
        self.sp_h.setEnabled(key == "custom")
        self.cmb_orient.setEnabled(key != "custom")
        on = self.chk_names.isChecked()
        for w in (self.cmb_pos, self.sp_pct, self.cmb_style):
            w.setEnabled(on)
        names = self._chosen()
        self.btn_create.setEnabled(bool(names) and self._job is None)
        w, h = self._out_size()
        if names:
            cols, rows = self._grid(len(names), w, h)
            rects = tile_rects(len(names), w, h, cols, rows, self.sp_gap.value())
            tw, th = rects[0][2], rects[0][3]
            mp = w * h / 1e6
            text = self.tr("{0} palettes · {1} × {2} grid · {3} × {4} px ({5:.1f} MP) · "
                           "tiles {6} × {7} px").format(len(names), cols, rows, w, h, mp, tw, th)
            unit_in = unit == "in"
            if unit_in:
                text += " · " + self.tr("{0:g} × {1:g} in at {2} DPI").format(
                    round(w / self.sp_dpi.value(), 2), round(h / self.sp_dpi.value(), 2),
                    self.sp_dpi.value())
            empty = cols * rows - len(names)
            if empty:
                text += "\n" + self.tr("{0} empty cell(s) in the last row: the other orientation "
                                       "or another column count may fill the grid.").format(empty)
            if mp > _BIG_MP:
                text += "\n" + self.tr("Large: about {0:.1f} GB of memory while building. "
                                       "A lower DPI makes it lighter.").format(mp * 12 * 2.2 / 1000)
            self.info.setText(text)
        else:
            self.info.setText(self.tr("Tick at least one palette."))
        self._render_preview(names, w, h)

    def _sharpen_tiles(self):
        """Make this window's own tiles from the picker's images, off the GUI thread; until they
        are there, and while the images change, the preview shows the gallery's thumbnails."""
        o = self._owner
        rev = getattr(o, "_inputs_rev", 0)
        if self._tiles_job is not None or self._tiles_rev == rev:
            return
        from setiastro.saspro.perfect_palette_picker import _PPPJob, _ppp_present_count
        picks = o._picked_inputs()
        if _ppp_present_count(*picks) < 2:
            return
        names = [n for n in o.PALETTES if self._pal_chk[n].isEnabled()]
        job = _PPPJob(preview_tiles, o._map_channels_or_special, names, picks,
                      _TILE_BOX, max(1, int(_TILE_BOX / max(0.1, self._src_aspect()))))
        job.result.connect(self._on_tiles)
        self._tiles_job, self._tiles_for = job, rev
        start_owned_thread(job)

    def _on_tiles(self, out):
        self._tiles_job = None
        if self._closed:
            return
        kind, val = out
        self._tiles_rev = self._tiles_for       # a failed one is not tried again either
        self._tiles = {} if kind == "err" else {n: QPixmap.fromImage(q) for n, q in val.items()}
        self._changed()

    def _render_preview(self, names, w, h):
        s = self._ratio = min(1.0, _PREVIEW_SIDE / max(w, h))
        pw, ph = max(16, int(round(w * s))), max(16, int(round(h * s)))
        pm = QImage(pw, ph, QImage.Format.Format_RGB888)
        bg = self.cmb_bg.currentData() or (0.0, 0.0, 0.0)
        pm.fill(QColor.fromRgbF(*bg))
        if names:
            self._sharpen_tiles()
            cols, rows = self._grid(len(names), w, h)
            gap = self.sp_gap.value()
            gp = 0 if gap == 0 else max(1, int(round(gap * s)))
            fresh = self._tiles_rev == getattr(self._owner, "_inputs_rev", 0)
            thumbs = {**(getattr(self._owner, "_thumb_base_pm", {}) or {}), **(self._tiles if fresh else {})}
            p = QPainter(pm)
            p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
            for k, (name, (x, y, cw, ch)) in enumerate(zip(names, tile_rects(len(names), pw, ph,
                                                                              cols, rows, gp))):
                src = thumbs.get(name)
                if src is not None and not src.isNull():
                    sw, sh = src.width(), src.height()
                    a = cw / max(1, ch)
                    if sw / max(1, sh) > a:
                        cw_s = max(1, int(round(sh * a)))
                        sr = QRect((sw - cw_s) // 2, 0, cw_s, sh)
                    else:
                        ch_s = max(1, int(round(sw / a)))
                        sr = QRect(0, (sh - ch_s) // 2, sw, ch_s)
                    p.drawPixmap(QRect(x, y, cw, ch), src, sr)
                else:
                    c = QColor.fromHsvF((k * 0.61803) % 1.0, 0.55, 0.45)
                    p.fillRect(QRect(x, y, cw, ch), c)
                if self.chk_names.isChecked():
                    font, fm, ow, box = _label_box(name, x, y, cw, ch, self.sp_pct.value(),
                                                   self.cmb_pos.currentData())
                    _paint_label(p, name, font, fm, ow, box, self.cmb_style.currentData() or 0)
            p.end()
        ptr = pm.constBits()
        ptr.setsize(pm.sizeInBytes())
        self._picture = np.frombuffer(ptr, np.uint8).reshape(ph, pm.bytesPerLine())[:, :pw * 3] \
            .reshape(ph, pw, 3).copy()
        self.preview.set_image_size(pw, ph)

    # -- build ---------------------------------------------------------------------
    def _create(self):
        o = self._owner
        names = self._chosen()
        picks = o._picked_inputs()
        from setiastro.saspro.perfect_palette_picker import _ppp_present_count
        if not names or _ppp_present_count(*picks) < 2:
            o._guide_to_next_step()
            return
        if not o._confirm_channel_sizes(picks):
            return
        w, h = self._out_size()
        cols, rows = self._grid(len(names), w, h)
        self._save()
        self._run = {"names": names, "w": w, "h": h, "cols": cols, "rows": rows,
                     "gap": self.sp_gap.value(), "dpi": self.sp_dpi.value(),
                     "unit": next((u for k, *_x, u in self._sizes if k == self.cmb_size.currentData()), "px"),
                     "labels": self.chk_names.isChecked(), "pct": self.sp_pct.value(),
                     "pos": self.cmb_pos.currentData(), "style": self.cmb_style.currentData() or 0}
        job = _CollageJob((o._map_channels_or_special, names, picks, w, h, cols, rows,
                           self.sp_gap.value(), self.cmb_bg.currentData() or (0.0, 0.0, 0.0)))
        job.progressed.connect(self._on_progress)
        job.done.connect(self._on_done)
        self._job = job
        self.progress.setRange(0, len(names))
        self.progress.setValue(0)
        self.progress.setVisible(True)
        self.btn_create.setEnabled(False)
        self.btn_cancel.setVisible(True)
        self.info.setText(self.tr("Building {0} palettes at full resolution…").format(len(names)))
        start_owned_thread(job)

    def _on_progress(self, k, n, name):
        self.progress.setValue(k)
        if name:
            self.info.setText(self.tr("Building {0} ({1} of {2})…").format(name, k + 1, n))
            try:
                from setiastro.saspro.process_console import detail
                detail(f"{k + 1}/{n}  {name}")
            except Exception:
                pass

    def _cancel_job(self):
        if self._job is not None:
            self._job.cancel()
            self.info.setText(self.tr("Stopping…"))

    def _on_done(self, out):
        self._job = None
        self.progress.setVisible(False)
        self.btn_cancel.setVisible(False)
        kind, val = out
        if kind == "cancel":
            self._changed()
            self.info.setText(self.tr("Stopped. Nothing was created."))
            return
        if kind == "err":
            self._changed()
            self.info.setText(self.tr("Could not build the collage: {0}").format(val))
            return
        canvas, placed, src_hw = val
        run = self._run
        if run["labels"]:
            draw_labels(canvas, placed, run["pct"], run["pos"], run["style"])
        np.clip(canvas, 0.0, 1.0, out=canvas)       # resize rounding can leave 1.0000002
        self._changed()                             # first: _open_result's message must stay
        self._open_result(canvas, placed, src_hw, run)

    def _open_result(self, canvas, placed, src_hw, run):
        o = self._owner
        dm = o._get_doc_manager()
        built = [p[0] for p in placed if p[5]]
        meta = {"is_mono": False, "bit_depth": "32-bit floating point"}
        try:
            from astropy.io import fits
            hdr = fits.Header()
            hdr["SIMPLE"] = True
            hdr["BITPIX"] = -32
            hdr["NAXIS"] = 3
            hdr["NAXIS1"] = canvas.shape[1]
            hdr["NAXIS2"] = canvas.shape[0]
            hdr["NAXIS3"] = 3
            hdr["FILTER"] = "Pop Art Collage"
            for src in (getattr(o, "_src_meta", {}) or {}).values():
                h0 = src[0] if isinstance(src, tuple) else None
                try:
                    if h0 is not None and "OBJECT" in h0:
                        hdr["OBJECT"] = str(h0["OBJECT"])
                        break
                except Exception:
                    pass
            hdr.add_history("SASpro Perfect Palette Picker: Pop Art Collage of "
                            + ", ".join(built))
            meta["original_header"] = hdr
        except Exception:
            pass
        title = self.tr("Pop Art Collage")
        if dm is None:
            self.info.setText(self.tr("No image window manager found; the collage was not opened."))
            return
        try:
            if hasattr(dm, "open_array"):
                dm.open_array(canvas, metadata=meta, title=title)
            else:
                dm.create_document(image=canvas, metadata=meta, name=title)
        except Exception as e:
            self.info.setText(self.tr("Could not open the collage: {0}").format(e))
            return
        missing = [p[0] for p in placed if not p[5]]
        self.info.setText(self.tr("Opened the collage ({0} × {1} px) as a new image.").format(
            canvas.shape[1], canvas.shape[0]))
        try:
            from setiastro.saspro.process_console import detail
            lines = [f"{len(built)} palettes in a {run['cols']} × {run['rows']} grid, "
                     f"{canvas.shape[1]} × {canvas.shape[0]} px"
                     + (f" ({canvas.shape[1] / run['dpi']:.2f} × {canvas.shape[0] / run['dpi']:.2f} in "
                        f"at {run['dpi']} DPI)" if run["unit"] == "in" else ""),
                     "each tile = that palette's Push Final image (clip to [0,1], ÷ its maximum), "
                     f"from {src_hw[1]} × {src_hw[0]} px, centre-cropped to the cell and resized",
                     f"spacing {run['gap']} px" + (", names drawn" if run["labels"] else "")]
            if missing:
                lines.append("not buildable from the loaded channels: " + ", ".join(missing))
            detail(*lines)
        except Exception:
            pass

    def done(self, r):                          # Esc, which sends no close event
        self._closed = True
        super().done(r)

    def closeEvent(self, e):
        self._closed = True
        self._save()
        if self._job is not None:
            self._job.cancel()
        super().closeEvent(e)


def open_pop_art_collage(owner) -> None:
    """Open the dialog from the Perfect Palette Picker (non-modal, deleted on close)."""
    dlg = PopArtCollageDialog(owner)
    dlg.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
    dlg.show()
    dlg.raise_()
