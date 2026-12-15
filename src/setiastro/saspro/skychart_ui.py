#saspro/skychart_ui.py
# Copyright (C) Franklin Marek / SetiAstro. Part of Seti Astro Suite Pro (GPLv3).
"""
The drawn-chart page of Finder Chart: layer tree, preview with zoom and a live
RA/Dec readout, the Chart / Contents / Rendering / Output tabs, history, and the
SVG / PDF / PNG / new-image outputs.

Based on the Sky Chart Generator dialog by Jean d'Hooghvorst, contributed to
SASpro. As a panel it lives inside Finder Chart rather than as its own window,
so the script-era window management (focus stealing, Escape guards, the
self-reloading entry point, a global excepthook) is gone; settings live in
QSettings instead of a file next to the data.
"""
import json
import logging
import math
import os
import re
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from PyQt6.QtCore import Qt, QRectF, QPointF, QSize, QTimer, pyqtSignal, QObject, QSettings, QCoreApplication
from PyQt6.QtGui import QPainter, QPen, QBrush, QColor, QFont, QPicture, QTransform
from PyQt6.QtWidgets import (
    QApplication, QDialog, QVBoxLayout, QHBoxLayout, QGridLayout, QFormLayout,
    QLabel, QPushButton, QLineEdit, QDoubleSpinBox, QComboBox, QCheckBox,
    QTabWidget, QWidget, QTreeWidget, QTreeWidgetItem, QGraphicsView,
    QGraphicsScene, QGraphicsItem, QFileDialog, QMessageBox, QGroupBox,
    QSplitter, QFontComboBox, QSpinBox, QHeaderView,
    QListWidget, QListWidgetItem, QDialogButtonBox, QColorDialog,
    QMenu, QInputDialog, QGraphicsRectItem, QGraphicsLineItem,
)

from setiastro.saspro.skychart_engine import *          # noqa: F401,F403
from setiastro.saspro.skychart_engine import (           # underscore names
    _PROJ_FOVMAX, _PROJ_TMAX, _kind_label,
)
from setiastro.saspro.widgets.guide_hint import point_at
from setiastro.saspro.widgets.theme_colors import soft_text
from setiastro.saspro.view_drop import install_view_drop

_log = logging.getLogger("setiastro.skychart")
_SETTINGS_KEY = "skychart/params_json"


class _BprpRelay(QObject):
    """Module-lifetime relay for the background online-colour fetch. The worker
    thread emits on this, never on a panel that may have been closed and
    deleted while it ran."""
    done = pyqtSignal(int, str)


_BPRP_RELAY = None


def _bprp_relay() -> _BprpRelay:
    global _BPRP_RELAY
    if _BPRP_RELAY is None:
        _BPRP_RELAY = _BprpRelay()
    return _BPRP_RELAY


def find_main_window(w):
    """Walk up to the window that owns the document manager."""
    while w is not None:
        if getattr(w, "docman", None) is not None or getattr(w, "doc_manager", None) is not None:
            return w
        w = w.parent()
    return None


class AppContext:
    """What the panel needs from SASpro: the open images, the active one, a way
    to open a new document, and the log. (The original script got these from
    SASpro's scripting context.)"""

    def __init__(self, main_window):
        self.app = main_window

    def log(self, msg):
        _log.info(str(msg))

    def _dm(self):
        mw = self.app
        return None if mw is None else (getattr(mw, "docman", None) or getattr(mw, "doc_manager", None))

    def list_image_views(self):
        out = []
        mdi = getattr(self.app, "mdi", None)
        if mdi is None:
            return out
        for sw in mdi.subWindowList():
            w = sw.widget()
            doc = getattr(w, "document", None)
            if doc is not None:
                out.append((sw.windowTitle(), doc))
        return out

    def active_document(self):
        mdi = getattr(self.app, "mdi", None)
        sw = mdi.activeSubWindow() if mdi is not None else None
        return getattr(sw.widget(), "document", None) if sw is not None else None

    def open_new_document(self, arr, metadata=None, name=None):
        dm = self._dm()
        if dm is None or not hasattr(dm, "open_array"):
            raise RuntimeError("SASpro's document manager is not available.")
        return dm.open_array(arr, metadata=metadata, title=name)


# -----------------------------------------------------------------------------
# Preview widgets
# -----------------------------------------------------------------------------
class _PictureItem(QGraphicsItem):
    def __init__(self, pic: QPicture, w: float, h: float):
        super().__init__()
        self.pic, self.w, self.h = pic, w, h
        self.setCacheMode(QGraphicsItem.CacheMode.DeviceCoordinateCache)

    def boundingRect(self):
        return QRectF(0, 0, self.w, self.h)

    def paint(self, painter, option, widget=None):
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.drawPicture(0, 0, self.pic)


class _ChartView(QGraphicsView):
    K = 10.0     # scene units per mm

    def __init__(self, parent=None):
        super().__init__(parent)
        from setiastro.saspro.widgets.preview_gestures import MiddleButtonPan
        self._middle_pan = MiddleButtonPan(self.viewport())
        self.setScene(QGraphicsScene(self))
        self.setBackgroundBrush(QBrush(QColor("#2b2b2b")))
        self.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setMouseTracking(True)
        self.on_move = None
        self._item = None
        # label editing (off unless the user turns it on): labels() gives the boxes of
        # the labels drawn; on_label_moved(box, dx_mm, dy_mm) and
        # on_label_menu(box or None, global_pos) act on them
        self.label_mode = False
        self.labels = None
        self.on_label_moved = None
        self.on_label_menu = None
        self._drag = None

    def set_label_mode(self, on):
        self.label_mode = bool(on)
        self._drag = None
        # left-drag moves labels; the view still pans when dragging elsewhere
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.viewport().unsetCursor()

    def _label_at(self, pos):
        if not self.label_mode or self.labels is None:
            return None
        sp = self.mapToScene(pos)
        x, y = sp.x() / self.K, sp.y() / self.K
        tol = 3.0 / max(self.transform().m11() * self.K, 1e-6)          # 3 px, in mm
        for b in reversed(self.labels() or []):
            x0, y0, x1, y1 = b["box"]
            if x0 - tol <= x <= x1 + tol and y0 - tol <= y <= y1 + tol:
                return b
        return None

    def mousePressEvent(self, e):
        if self.label_mode and e.button() == Qt.MouseButton.LeftButton:
            b = self._label_at(e.position().toPoint())
            if b is not None:
                sp = self.mapToScene(e.position().toPoint())
                K = self.K
                x0, y0, x1, y1 = b["box"]
                pen = QPen(QColor("#e0452a"), 0)
                pen.setStyle(Qt.PenStyle.DashLine)
                rect = QGraphicsRectItem(QRectF(x0 * K, y0 * K, (x1 - x0) * K, (y1 - y0) * K))
                rect.setPen(pen)
                line = QGraphicsLineItem()
                line.setPen(pen)
                self.scene().addItem(rect)
                self.scene().addItem(line)
                self._drag = (b, sp.x(), sp.y(), rect, line)
                self._drag_line(0.0, 0.0)
                self.viewport().setCursor(Qt.CursorShape.ClosedHandCursor)
                e.accept()
                return
        super().mousePressEvent(e)

    def _drag_line(self, dxs, dys):
        b, _sx, _sy, rect, line = self._drag
        K = self.K
        x0, y0, x1, y1 = b["box"]
        cx = min(max(b["x"] * K, x0 * K + dxs), x1 * K + dxs)
        cy = min(max(b["y"] * K, y0 * K + dys), y1 * K + dys)
        line.setLine(b["x"] * K, b["y"] * K, cx, cy)
        line.setVisible(bool(b.get("can_lead")))

    def mouseMoveEvent(self, e):
        if self._drag is not None:
            sp = self.mapToScene(e.position().toPoint())
            b, sx, sy, rect, line = self._drag
            rect.setPos(sp.x() - sx, sp.y() - sy)
            self._drag_line(sp.x() - sx, sp.y() - sy)
            if self.on_move is not None:
                self.on_move(sp.x() / self.K, sp.y() / self.K)
            return
        super().mouseMoveEvent(e)
        if self.label_mode and not (e.buttons() & Qt.MouseButton.LeftButton):
            if self._label_at(e.position().toPoint()) is not None:
                self.viewport().setCursor(Qt.CursorShape.SizeAllCursor)
            else:
                self.viewport().setCursor(Qt.CursorShape.OpenHandCursor)
        if self.on_move is not None:
            sp = self.mapToScene(e.position().toPoint())
            self.on_move(sp.x() / self.K, sp.y() / self.K)

    def mouseReleaseEvent(self, e):
        if self._drag is not None and e.button() == Qt.MouseButton.LeftButton:
            sp = self.mapToScene(e.position().toPoint())
            b, sx, sy, rect, line = self._drag
            self._drag = None
            for it in (rect, line):
                self.scene().removeItem(it)
            self.viewport().setCursor(Qt.CursorShape.SizeAllCursor)
            dx, dy = (sp.x() - sx) / self.K, (sp.y() - sy) / self.K
            moved_px = math.hypot(dx, dy) * self.transform().m11() * self.K
            if moved_px >= 2.0 and self.on_label_moved is not None:
                self.on_label_moved(b, dx, dy)
            e.accept()
            return
        super().mouseReleaseEvent(e)

    def contextMenuEvent(self, e):
        if self.label_mode and self.on_label_menu is not None:
            self.on_label_menu(self._label_at(e.pos()), e.globalPos())
            e.accept()
            return
        super().contextMenuEvent(e)

    def set_picture(self, pic, w_mm, h_mm, keep_view=False):
        self.scene().clear()
        self._item = _PictureItem(pic, w_mm * self.K, h_mm * self.K)
        self.scene().addItem(self._item)
        self.scene().setSceneRect(self._item.boundingRect())
        if not keep_view:
            self.fit()

    def fit(self):
        if self._item is not None:
            self.fitInView(self._item.boundingRect().adjusted(-20, -20, 20, 20),
                           Qt.AspectRatioMode.KeepAspectRatio)

    def zoom(self, f):
        s = self.transform().m11() * f
        if 0.02 < s < 60:
            self.scale(f, f)

    def one_to_one(self):
        # true size on screen
        dpi = self.logicalDpiX() or 96
        s = dpi / 25.4 / self.K
        self.setTransform(QTransform().scale(s, s))

    def wheelEvent(self, e):
        self.zoom(1.25 if e.angleDelta().y() > 0 else 0.8)



# -----------------------------------------------------------------------------
# Dialog
# -----------------------------------------------------------------------------
class ColorButton(QPushButton):
    """A button that shows a colour swatch and opens a colour picker."""

    def __init__(self, color="#ffffff", parent=None):
        super().__init__(parent)
        self.setFixedWidth(70)
        self._color = color
        self.callbacks = []
        self.clicked.connect(self._pick)
        self._paint()

    def color(self):
        return self._color

    def setColor(self, c):
        self._color = QColor(c).name()
        self._paint()

    def _paint(self):
        c = QColor(self._color)
        fg = "#000000" if c.lightness() > 128 else "#ffffff"
        self.setText(self._color)
        self.setStyleSheet(f"QPushButton {{ background:{self._color}; color:{fg}; border:1px solid #777; }}")

    def _pick(self):
        from PyQt6.QtWidgets import QColorDialog
        c = QColorDialog.getColor(QColor(self._color), self, self.tr("Colour"))
        if c.isValid():
            self.setColor(c.name())
            for cb in self.callbacks:
                cb()


class StarNamesDialog(QDialog):
    """Choose which proper star names are written on the chart."""

    def __init__(self, data, chosen, parent=None):
        super().__init__(parent)
        self.setWindowTitle(self.tr("Star Names"))
        self.resize(420, 560)
        v = QVBoxLayout(self)
        self.ck_auto = QCheckBox(self.tr("Automatic (bright stars, by magnitude)"))
        v.addWidget(self.ck_auto)
        self.tree = QTreeWidget()
        self.tree.setHeaderLabels([self.tr("Name"), self.tr("Mag."), self.tr("Constellation")])
        self.tree.setRootIsDecorated(False)
        names = {}
        for i in np.nonzero(data.s_name != "")[0]:
            nm = str(data.s_name[i])
            if nm not in names or data.s_mag[i] < names[nm][0]:
                names[nm] = (float(data.s_mag[i]), str(data.s_con[i]))
        self.items = []
        for nm, (mg, con) in sorted(names.items(), key=lambda kv: kv[1][0]):
            it = QTreeWidgetItem([nm, f"{mg:.2f}", con])
            it.setFlags(it.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            it.setCheckState(0, Qt.CheckState.Checked if (nm in chosen or (not chosen and mg <= 3.5))
                             else Qt.CheckState.Unchecked)
            self.tree.addTopLevelItem(it)
            self.items.append(it)
        self.tree.header().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        v.addWidget(self.tree, 1)
        self.ck_auto.setChecked(not chosen)
        self.ck_auto.toggled.connect(lambda on: self.tree.setEnabled(not on))
        self.tree.setEnabled(bool(chosen))
        row = QHBoxLayout()
        for txt, fn in ((self.tr("All"), lambda: self._set(True)), (self.tr("None"), lambda: self._set(False)),
                        (self.tr("Brighter than 2.5"), lambda: self._by_mag(2.5)),
                        (self.tr("Brighter than 4"), lambda: self._by_mag(4.0))):
            b = QPushButton(txt)
            b.clicked.connect(fn)
            row.addWidget(b)
        v.addLayout(row)
        row = QHBoxLayout()
        row.addStretch(1)
        ok, cancel = QPushButton(self.tr("OK")), QPushButton(self.tr("Cancel"))
        ok.clicked.connect(self.accept)
        cancel.clicked.connect(self.reject)
        row.addWidget(ok)
        row.addWidget(cancel)
        v.addLayout(row)

    def _set(self, on):
        for it in self.items:
            it.setCheckState(0, Qt.CheckState.Checked if on else Qt.CheckState.Unchecked)

    def _by_mag(self, lim):
        for it in self.items:
            it.setCheckState(0, Qt.CheckState.Checked if float(it.text(1)) <= lim else Qt.CheckState.Unchecked)

    def chosen(self):
        if self.ck_auto.isChecked():
            return []
        return [it.text(0) for it in self.items if it.checkState(0) == Qt.CheckState.Checked]

    def total(self):
        return len(self.items)


class DsoStylesDialog(QDialog):
    """Line type, line colour and fill colour of every deep-sky object type."""

    def __init__(self, styles, parent=None):
        super().__init__(parent)
        self.setWindowTitle(self.tr("Deep Sky Object Styles"))
        v = QVBoxLayout(self)
        lab = QLabel(self.tr("The styles of the symbols and outlines of deep sky objects. Nebula shapes "
                             "(H-alpha, dust and OpenNGC outlines) use the colours of their types. "
                             "A fill opacity of zero leaves the objects of a type unfilled."))
        lab.setWordWrap(True)
        v.addWidget(lab)
        g = QGridLayout()
        for c, t in enumerate((self.tr("Object type"), self.tr("Line type"), self.tr("Line color"),
                               self.tr("Opacity"), self.tr("Fill color"), self.tr("Opacity"))):
            g.addWidget(QLabel(f"<i>{t}</i>"), 0, c)
        self.rows = {}
        for r, name in enumerate(DSO_STYLE_DEFAULTS, start=1):
            lt, lc, la, fc, fa = (styles or {}).get(name) or DSO_STYLE_DEFAULTS[name]
            cb = QComboBox()
            cb.addItems(LINE_TYPES)
            cb.setCurrentText(lt)
            lcol, fcol = ColorButton(lc), ColorButton(fc)
            las, fas = QSpinBox(), QSpinBox()
            for sp, val in ((las, la), (fas, fa)):
                sp.setRange(0, 255)
                sp.setValue(int(val))
            g.addWidget(QLabel(_kind_label(name)), r, 0)
            g.addWidget(cb, r, 1)
            g.addWidget(lcol, r, 2)
            g.addWidget(las, r, 3)
            g.addWidget(fcol, r, 4)
            g.addWidget(fas, r, 5)
            self.rows[name] = (cb, lcol, las, fcol, fas)
        v.addLayout(g)
        row = QHBoxLayout()
        bd = QPushButton(self.tr("Defaults"))
        bd.clicked.connect(self._defaults)
        row.addWidget(bd)
        row.addStretch(1)
        ok, cancel = QPushButton(self.tr("OK")), QPushButton(self.tr("Cancel"))
        ok.clicked.connect(self.accept)
        cancel.clicked.connect(self.reject)
        row.addWidget(ok)
        row.addWidget(cancel)
        v.addLayout(row)

    def _defaults(self):
        for name, (cb, lcol, las, fcol, fas) in self.rows.items():
            lt, lc, la, fc, fa = DSO_STYLE_DEFAULTS[name]
            cb.setCurrentText(lt)
            lcol.setColor(lc)
            las.setValue(la)
            fcol.setColor(fc)
            fas.setValue(fa)

    def styles(self):
        return {name: (cb.currentText(), lcol.color(), las.value(), fcol.color(), fas.value())
                for name, (cb, lcol, las, fcol, fas) in self.rows.items()}


# which layers have markers (M) and / or labels (L)
LAYER_ML = {
    "milkyway": (True, False), "halpha": (True, False), "dust": (True, False),
    "reflection": (True, False), "grid": (True, True),
    "ecliptic": (True, False), "galactic": (True, False), "borders": (True, False), "lines": (True, False),
    "connames": (False, True), "messier": (True, True), "ngc": (True, True), "ic": (True, True),
    "other": (True, True), "sharpless": (True, True), "lbn": (True, True), "ldn": (True, True),
    "abell": (True, True), "png": (True, True), "outlines": (True, False), "stars": (True, True),
    "gaia": (True, False), "starnames": (False, True), "bayer": (False, True), "variable": (True, False),
    "double": (True, False), "caldwell": (False, True), "vdb": (True, True), "ced": (True, True),
}

# parameters that are not preferences (never saved / restored)
_NOT_SAVED = ("outline", "outline_name", "image_mag", "image_stars", "ref_grid", "label_edits")


class SkyChartPanel(QWidget):
    """The drawn sky chart, embedded in Finder Chart."""

    def __init__(self, ctx=None, parent=None):
        super().__init__(parent)
        self._bprp_busy = False
        _bprp_relay().done.connect(self._on_bprp_done)
        self.ctx = ctx
        self.data = None
        self.renderer = None
        self._pic = None
        self._loading = False
        self._history = []
        self._hist_pos = -1
        self._completer_ready = False
        self.params = self._load_settings()
        self._build_ui()
        self._params_to_ui(self.params)
        self._save_timer = QTimer(self)
        self._save_timer.setSingleShot(True)
        self._save_timer.setInterval(800)
        self._save_timer.timeout.connect(self._save_settings)

    # ---- logging ---------------------------------------------------------
    def log(self, msg):
        try:
            if self.ctx is not None:
                self.ctx.log(str(msg))
            else:
                _log.info(str(msg))
        except Exception:
            pass

    # ---- settings (all preferences persist between searches and sessions) --
    def _load_settings(self) -> ChartParams:
        p = ChartParams()
        try:
            raw = QSettings().value(_SETTINGS_KEY, "", type=str) or ""
            j = json.loads(raw) if raw else {}
            for k, v in j.items():
                if k in _NOT_SAVED or not hasattr(p, k):
                    continue
                if k == "layers":
                    p.layers.update({a: bool(b) for a, b in v.items() if a in p.layers})
                elif k == "dso_styles":
                    p.dso_styles = {a: tuple(b) for a, b in v.items() if a in DSO_STYLE_DEFAULTS}
                else:
                    setattr(p, k, v)
        except Exception:
            pass
        return p

    def _save_settings(self):
        try:
            j = asdict(self._ui_to_params())
            for k in _NOT_SAVED:
                j.pop(k, None)
            QSettings().setValue(_SETTINGS_KEY, json.dumps(j))
        except Exception as e:
            self.log(f"Settings not saved: {e}")

    def _schedule_save(self):
        if not self._loading and hasattr(self, "_save_timer") and not getattr(self, "_closed", False):
            self._save_timer.start()

    # ---- UI ---------------------------------------------------------------
    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        split = QSplitter(Qt.Orientation.Horizontal)
        root.addWidget(split, 1)

        # ---- left: layers above the preview, in a splitter: the layer panel can be
        # made smaller or folded away for a larger preview
        left = QSplitter(Qt.Orientation.Vertical)
        left.setChildrenCollapsible(True)
        self.vsplit = left
        ltop = QWidget()
        lv = QVBoxLayout(ltop)
        lv.setContentsMargins(0, 0, 0, 0)
        self.layer_label = QLabel(self.tr("Layers"))
        self.layer_label.setToolTip(self.tr(
            "Tick a layer to draw it; M and L turn its markers and its labels on or off. "
            "Clicking a layer's description also ticks or unticks it."))
        lv.addWidget(self.layer_label)
        self.tree = QTreeWidget()
        self.tree.setHeaderLabels([self.tr("Layer"), self.tr("M"), self.tr("L"), self.tr("Description")])
        self.tree.setRootIsDecorated(False)
        self.tree.setMinimumHeight(60)
        hdr = self.tree.header()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.tree.headerItem().setToolTip(1, self.tr("Markers: draw the objects of the layer"))
        self.tree.headerItem().setToolTip(2, self.tr("Labels: write the names of the objects of the layer"))
        self.layer_checks, self.mark_checks, self.label_checks = {}, {}, {}
        for key, name, desc, _on in LAYERS:
            name = QCoreApplication.translate("SkychartEngine", name)
            desc = QCoreApplication.translate("SkychartEngine", desc)
            it = QTreeWidgetItem(["", "", "", desc])
            it.setData(0, Qt.ItemDataRole.UserRole, key)
            it.setToolTip(3, desc)
            self.tree.addTopLevelItem(it)
            cb = QCheckBox(name)
            cb.setToolTip(desc)
            cb.toggled.connect(self._layer_toggled)
            self.tree.setItemWidget(it, 0, cb)
            self.layer_checks[key] = cb
            has_m, has_l = LAYER_ML.get(key, (True, False))
            for col, has, store, tip in ((1, has_m, self.mark_checks, self.tr("Markers of {0}")),
                                         (2, has_l, self.label_checks, self.tr("Labels of {0}"))):
                if has:
                    c = QCheckBox()
                    c.setChecked(True)
                    c.setToolTip(tip.format(name))
                    c.toggled.connect(self._layer_toggled)
                    self.tree.setItemWidget(it, col, c)
                    store[key] = c
        self.tree.itemClicked.connect(self._layer_row_clicked)
        lv.addWidget(self.tree)
        lrow = QHBoxLayout()
        for txt, on, tip in ((self.tr("All"), True, self.tr("Tick every layer")),
                             (self.tr("None"), False, self.tr("Untick every layer"))):
            b = QPushButton(txt)
            b.setFixedWidth(60)
            b.setToolTip(tip)
            b.clicked.connect(lambda _=False, v=on: self._set_all_layers(v))
            lrow.addWidget(b)
        self.ck_auto = QCheckBox(self.tr("Update the preview automatically"))
        self.ck_auto.setToolTip(self.tr("Redraw the preview shortly after every change. Off: "
                                        "click Preview to redraw."))
        self.ck_auto.setChecked(True)
        lrow.addWidget(self.ck_auto)
        lrow.addStretch(1)
        lv.addLayout(lrow)
        left.addWidget(ltop)
        lbot = QWidget()
        lv = QVBoxLayout(lbot)
        lv.setContentsMargins(0, 0, 0, 0)
        left.addWidget(lbot)
        left.setCollapsible(1, False)
        left.setStretchFactor(0, 0)
        left.setStretchFactor(1, 1)
        left.setSizes([250, 700])
        try:
            st = QSettings().value("skychart/layers_split")
            if st is not None:
                left.restoreState(st)
        except Exception:
            pass
        left.splitterMoved.connect(lambda *_: self._layers_split_changed())
        self._auto_timer = QTimer(self)
        self._auto_timer.setSingleShot(True)
        self._auto_timer.setInterval(700)
        self._auto_timer.timeout.connect(lambda: self.preview(keep_view=True))

        bar = QHBoxLayout()
        self.btn_layers = QPushButton()
        self.btn_layers.setToolTip(self.tr("Fold or unfold the layer panel (or drag the bar above the "
                                           "preview) for a larger preview"))
        self.btn_layers.clicked.connect(self._toggle_layers)
        bar.addWidget(self.btn_layers)
        for txt, tip, fn in (("+", self.tr("Zoom in"), lambda: self.view.zoom(1.25)),
                             ("−", self.tr("Zoom out"), lambda: self.view.zoom(0.8)),
                             (self.tr("Fit"), self.tr("Fit the page in the view"), lambda: self.view.fit()),
                             ("1:1", self.tr("True size"), lambda: self.view.one_to_one())):
            b = QPushButton(txt)
            b.setToolTip(tip)
            b.setFixedWidth(44)
            b.clicked.connect(fn)
            bar.addWidget(b)
        self.ck_edit_labels = QCheckBox(self.tr("Edit labels"))
        self.ck_edit_labels.setToolTip(self.tr(
            "Move labels by dragging them; right-click a label to change its text, add or remove "
            "its leader line, hide it or put it back. Off, labels cannot be moved by accident."))
        self.ck_edit_labels.toggled.connect(self._label_mode_toggled)
        bar.addWidget(self.ck_edit_labels)
        self.btn_reset_labels = QPushButton(self.tr("Reset labels"))
        self.btn_reset_labels.setToolTip(self.tr("Undo every change made to the labels by hand"))
        self.btn_reset_labels.clicked.connect(self._reset_labels)
        self.btn_reset_labels.setEnabled(False)
        bar.addWidget(self.btn_reset_labels)
        bar.addStretch(1)
        self.chart_label = QLabel("")
        bar.addWidget(self.chart_label)
        bar.addStretch(1)
        self.btn_preview = QPushButton(self.tr("Preview"))
        self.btn_preview.setToolTip(self.tr("Draw the chart now with the current settings, fitted "
                                            "to the view."))
        self.btn_preview.setDefault(True)
        self.btn_preview.clicked.connect(lambda: self.preview())
        bar.addWidget(self.btn_preview)
        lv.addLayout(bar)

        self.view = _ChartView()
        self.view.on_move = self._on_mouse
        self.view.labels = lambda: (self.renderer.label_boxes
                                    if getattr(self.renderer, "label_boxes", None) else [])
        self.view.on_label_moved = self._label_moved
        self.view.on_label_menu = self._label_menu
        lv.addWidget(self.view, 1)
        self.status = QLabel(" ")
        lv.addWidget(self.status)
        how = QLabel(self.tr(
            "Drag the chart to pan; scroll the wheel to zoom at the mouse pointer. The line above "
            "gives the sky position under the mouse. With Edit labels ticked, drag a label to "
            "move it or right-click it for more."))
        how.setWordWrap(True)
        soft_text(how)
        lv.addWidget(how)
        hrow = QHBoxLayout()
        tip = self.tr("The last 30 charts drawn. Pick one and click Restore to get its settings "
                      "back, or step through them with ◀ and ▶.")
        lbl = QLabel(self.tr("History:"))
        lbl.setToolTip(tip)
        hrow.addWidget(lbl)
        self.cb_hist = QComboBox()
        self.cb_hist.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.cb_hist.setToolTip(tip)
        hrow.addWidget(self.cb_hist, 1)
        self.btn_hprev, self.btn_hnext = QPushButton("◀"), QPushButton("▶")
        self.btn_hprev.setToolTip(self.tr("Go back to the previous chart in the history"))
        self.btn_hnext.setToolTip(self.tr("Go forward to the next chart in the history"))
        for b, d in ((self.btn_hprev, -1), (self.btn_hnext, 1)):
            b.setFixedWidth(34)
            b.clicked.connect(lambda _=False, d=d: self._history_step(d))
            hrow.addWidget(b)
        self.btn_restore = QPushButton(self.tr("Restore"))
        self.btn_restore.setToolTip(self.tr("Restore the chart parameters of the selected history entry"))
        self.btn_restore.clicked.connect(self._history_restore)
        hrow.addWidget(self.btn_restore)
        lv.addLayout(hrow)
        split.addWidget(left)
        self._layers_split_changed()

        # ---- right: tabs
        self.tabs = QTabWidget()
        self.tabs.addTab(self._tab_chart(), self.tr("Chart"))
        self.tabs.addTab(self._tab_contents(), self.tr("Contents"))
        self.tabs.addTab(self._tab_rendering(), self.tr("Rendering"))
        self.tabs.addTab(self._tab_output(), self.tr("Output"))
        self.tabs.setMinimumWidth(430)
        split.addWidget(self.tabs)
        self._wire_auto_preview()
        split.setStretchFactor(0, 1)
        split.setStretchFactor(1, 0)

        # ---- bottom
        bot = QHBoxLayout()
        b_reset = QPushButton(self.tr("Reset"))
        b_reset.setToolTip(self.tr("Restore the default parameters"))
        b_reset.clicked.connect(self._reset)
        bot.addWidget(b_reset)
        bot.addStretch(1)
        self.btn_run = QPushButton(self.tr("Create Outputs"))
        self.btn_run.setToolTip(self.tr("Generate the chart and write the outputs chosen in the Output tab"))
        self.btn_run.clicked.connect(self.run)
        bot.addWidget(self.btn_run)
        root.addLayout(bot)

    def _dspin(self, lo, hi, step, dec=2, suffix=""):
        s = QDoubleSpinBox()
        s.setRange(lo, hi)
        s.setSingleStep(step)
        s.setDecimals(dec)
        if suffix:
            s.setSuffix(suffix)
        return s

    def _ispin(self, lo, hi, suffix=""):
        s = QSpinBox()
        s.setRange(lo, hi)
        if suffix:
            s.setSuffix(suffix)
        return s

    def _tab_chart(self):
        w = QWidget()
        v = QVBoxLayout(w)
        g = QGroupBox(self.tr("Center"))
        f = QGridLayout(g)
        self.sp_rah, self.sp_ram, self.sp_ras = self._ispin(0, 23), self._ispin(0, 59), self._dspin(0, 59.99, 1, 2)
        self.sp_dcd, self.sp_dcm, self.sp_dcs = self._ispin(0, 90), self._ispin(0, 59), self._dspin(0, 59.99, 1, 2)
        self.ck_south = QCheckBox(self.tr("S"))
        self.ck_south.setToolTip(self.tr("Southern declination"))
        ra_row = QHBoxLayout()
        for wdg, unit in ((self.sp_rah, "h"), (self.sp_ram, "m"), (self.sp_ras, "s")):
            ra_row.addWidget(wdg)
            ra_row.addWidget(QLabel(unit))
        dec_row = QHBoxLayout()
        for wdg, unit in ((self.sp_dcd, "°"), (self.sp_dcm, "′"), (self.sp_dcs, "″")):
            dec_row.addWidget(wdg)
            dec_row.addWidget(QLabel(unit))
        dec_row.addWidget(self.ck_south)
        f.addWidget(QLabel(self.tr("Right Ascension:")), 0, 0)
        f.addLayout(ra_row, 0, 1)
        f.addWidget(QLabel(self.tr("Declination:")), 1, 0)
        f.addLayout(dec_row, 1, 1)
        self.ed_search = QLineEdit()
        self.ed_search.setPlaceholderText(self.tr("Object or constellation: M 57, NGC 7000, Heart Nebula, Vega, Lyra..."))
        self.ed_search.setToolTip(self.tr(
            "Type a name or catalog number and press Enter; suggestions appear as you type. The "
            "chart is centered on it, and the field widens if the object doesn't fit."))
        self.ed_search.returnPressed.connect(self.search)
        self.ed_search.textEdited.connect(self._ensure_completer)
        b_s = QPushButton(self.tr("Search"))
        b_s.clicked.connect(self.search)
        b_i = QPushButton(self.tr("From image..."))
        b_i.setToolTip(self.tr("Choose one of the plate-solved images open in SASpro and take its\n"
                               "center, field, orientation and outline (the active one is preselected)"))
        b_i.clicked.connect(lambda: self.from_image())     # not clicked(bool) into doc
        # a plate-solved view dragged by its ⧉ tab: as if picked in From image...
        self.btn_from_image = b_i
        install_view_drop(b_i, lambda dv: self.from_image(dv.proxy, dv.title),
                          accept=lambda dv: self._doc_wcs(self._base_doc(dv.proxy)) is not None)
        srow = QHBoxLayout()
        srow.addWidget(self.ed_search, 1)
        srow.addWidget(b_s)
        f.addLayout(srow, 2, 0, 1, 2)
        f.addWidget(b_i, 3, 1, alignment=Qt.AlignmentFlag.AlignRight)
        v.addWidget(g)

        g = QGroupBox(self.tr("Field"))
        f = QFormLayout(g)
        self.sp_fov = self._dspin(0.05, 300.0, 1.0, 3, " °")
        self.sp_fov.setToolTip(self.tr(
            "Width of the sky shown, in degrees. Higher = more sky at a smaller scale. Each "
            "projection has a maximum (Gnomonic 120°)."))
        self.cb_proj = QComboBox()
        self.cb_proj.addItems(PROJECTIONS)
        self.cb_proj.setToolTip(self.tr(
            "How the curved sky is flattened onto the page. Stereographic keeps shapes, Gnomonic "
            "keeps great circles straight, Lambert keeps areas. Small fields look alike in all."))
        self.sp_rot = self._dspin(-360.0, 360.0, 1.0, 2, " °")
        self.sp_rot.setToolTip(self.tr("Angle of celestial north, counter-clockwise from up"))
        self.ck_mir = QCheckBox(self.tr("Mirrored"))
        self.ck_mir.setToolTip(self.tr("Swap east and west, to match a mirror-reversed view "
                                       "(through a star diagonal) or image."))
        row = QHBoxLayout()
        row.addWidget(self.sp_rot)
        row.addWidget(self.ck_mir)
        f.addRow(self.tr("Field of view:"), self.sp_fov)
        f.addRow(self.tr("Projection:"), self.cb_proj)
        f.addRow(self.tr("Rotation:"), row)
        for wdg in (self.sp_fov, self.cb_proj):
            f.labelForField(wdg).setToolTip(wdg.toolTip())
        v.addWidget(g)

        g = QGroupBox(self.tr("Page"))
        f = QFormLayout(g)
        self.cb_fmt = QComboBox()
        self.cb_fmt.addItems(list(PAGE_FORMATS.keys()))
        self.cb_fmt.setToolTip(self.tr("Paper size of the chart page. Custom unlocks Width and Height."))
        self.cb_orient = QComboBox()
        self.cb_orient.addItems(["Landscape", "Portrait"])
        row = QHBoxLayout()
        row.addWidget(self.cb_fmt, 1)
        row.addWidget(self.cb_orient)
        self.sp_w = self._dspin(40.0, 3000.0, 1.0, 1, " mm")
        self.sp_h = self._dspin(40.0, 3000.0, 1.0, 1, " mm")
        self.sp_margin = self._dspin(0.0, 100.0, 1.0, 1, " mm")
        self.ed_title = QLineEdit()
        self.ed_title.setPlaceholderText(self.tr("(automatic: constellation name)"))
        f.addRow(self.tr("Format:"), row)
        f.addRow(self.tr("Width:"), self.sp_w)
        f.addRow(self.tr("Height:"), self.sp_h)
        f.addRow(self.tr("Margin:"), self.sp_margin)
        f.addRow(self.tr("Title:"), self.ed_title)
        self.cb_fmt.currentTextChanged.connect(self._fmt_changed)
        self.cb_orient.currentTextChanged.connect(self._fmt_changed)
        v.addWidget(g)

        g = QGroupBox(self.tr("Image Outline"))
        h = QHBoxLayout(g)
        self.lb_outline = QLabel(self.tr("No image outline"))
        b_rm = QPushButton(self.tr("Remove"))
        b_rm.setToolTip(self.tr("Remove the outline of the image taken with From image..., "
                                "and the star depth measured on it"))
        b_rm.clicked.connect(self._remove_outline)
        h.addWidget(self.lb_outline, 1)
        h.addWidget(b_rm)
        v.addWidget(g)

        self.lb_info = QLabel("")
        self.lb_info.setWordWrap(True)
        self.lb_info.setStyleSheet("color: gray;")
        v.addWidget(self.lb_info)
        v.addStretch(1)
        return w

    def _tab_contents(self):
        w = QWidget()
        v = QVBoxLayout(w)
        g = QGroupBox(self.tr("Stars"))
        f = QFormLayout(g)
        self.sp_smag = self._dspin(1.0, 18.0, 0.5, 1)
        self.sp_smag.setToolTip(self.tr("Only stars of this magnitude or brighter are drawn.\n"
                                        "Typing a value switches 'Automatic' off."))
        self.ck_smag_auto = QCheckBox(self.tr("Automatic"))
        self.ck_smag_auto.setToolTip(self.tr("Automatic: the faintest magnitude visible in the image when the chart\n"
                                             "was made with 'From image'; otherwise the magnitude that gives the\n"
                                             "star density below."))
        row = QHBoxLayout()
        row.addWidget(self.sp_smag)
        row.addWidget(self.ck_smag_auto)
        self.sp_density = self._dspin(0.5, 200.0, 1.0, 1, self.tr(" stars/cm²"))
        self.sp_density.setToolTip(self.tr(
            "With Automatic on: a ceiling on stars per square centimeter of map. In rich Milky "
            "Way fields the limit is made brighter so the chart never gets crowded."))
        self.btn_names = QPushButton(self.tr("Select..."))
        self.btn_names.setToolTip(self.tr("Choose which star names are written; by default they "
                                          "are picked by brightness."))
        self.btn_names.clicked.connect(self._select_names)
        self.lb_names = QLabel(self.tr("automatic"))
        nrow = QHBoxLayout()
        nrow.addWidget(self.btn_names)
        nrow.addWidget(self.lb_names, 1)
        self.sp_smin = self._dspin(0.05, 5.0, 0.05, 2, " mm")
        self.sp_smax = self._dspin(0.5, 20.0, 0.1, 2, " mm")
        self.ck_halos = QCheckBox(self.tr("Halos"))
        self.sp_halo_w = self._dspin(0.0, 3.0, 0.05, 2, " mm")
        self.bt_halo = ColorButton("#ffffff")
        self.sp_halo_a = self._ispin(0, 255)
        hrow = QHBoxLayout()
        hrow.addWidget(self.bt_halo)
        hrow.addWidget(self.sp_halo_a)
        hrow.addStretch(1)
        self.ck_halo_map = QCheckBox(self.tr("Map background (halos take the map colour)"))
        self.ck_colored = QCheckBox(self.tr("Colored stars (B−V color index)"))
        self.ck_colored.setToolTip(self.tr("Bright stars use the catalog B−V index. Gaia stars are colored from\n"
                                           "their XP spectra when SASpro's Gaia XP spectral library is installed."))
        self.ck_online = QCheckBox(self.tr("Online Gaia colours for stars beyond the local XP library"))
        self.ck_online.setToolTip(self.tr(
            "Stars without a local XP spectrum (fainter than the installed XP groups) take their\n"
            "BP−RP colour from the Gaia archive (ESA). The local library always has priority.\n"
            "The preview is drawn at once and repainted when the colours arrive; every piece of\n"
            "sky is downloaded only once and kept in a local cache. Only sky areas are sent."))
        self.ck_outlined = QCheckBox(self.tr("Outlined stars"))
        self.bt_outline = ColorButton("#000000")
        self.sp_outline_w = self._dspin(0.01, 1.0, 0.02, 2, " mm")
        f.addRow(self.tr("Star magnitude limit:"), row)
        f.addRow(self.tr("Max. density:"), self.sp_density)
        f.addRow(self.tr("Star names:"), nrow)
        f.addRow(self.tr("Smallest star:"), self.sp_smin)
        f.addRow(self.tr("Largest star:"), self.sp_smax)
        f.addRow("", self.ck_halos)
        f.addRow(self.tr("Halo width:"), self.sp_halo_w)
        f.addRow(self.tr("Halo color:"), hrow)
        f.addRow("", self.ck_halo_map)
        f.addRow("", self.ck_colored)
        f.addRow("", self.ck_online)
        f.addRow("", self.ck_outlined)
        f.addRow(self.tr("Outline color:"), self.bt_outline)
        f.addRow(self.tr("Outline width:"), self.sp_outline_w)
        v.addWidget(g)
        g = QGroupBox(self.tr("Deep Sky Objects (galaxies, clusters, nebulae — not stars)"))
        f = QFormLayout(g)
        self.sp_dmag = self._dspin(1.0, 22.0, 0.5, 1)
        self.sp_dmag.setToolTip(self.tr("Applies to galaxies, clusters and nebulae only. The stars use the\n"
                                        "'Star magnitude limit' of the Stars box above."))
        self.ck_dmag_auto = QCheckBox(self.tr("Automatic"))
        self.ck_dmag_auto.setToolTip(self.tr("Automatic: 3.5 magnitudes fainter than the star "
                                             "limit, at most 20. Typing a value switches it off."))
        row = QHBoxLayout()
        row.addWidget(self.sp_dmag)
        row.addWidget(self.ck_dmag_auto)
        self.sp_dmin = self._dspin(0.3, 10.0, 0.1, 2, " mm")
        f.addRow(self.tr("Object magnitude limit:"), row)
        f.addRow(self.tr("Smallest symbol:"), self.sp_dmin)
        v.addWidget(g)
        v.addStretch(1)
        for wdg in (self.ck_smag_auto, self.ck_halos, self.ck_halo_map, self.ck_outlined, self.ck_dmag_auto):
            wdg.toggled.connect(self._update_enabled)
        return w

    def _tab_rendering(self):
        w = QWidget()
        v = QVBoxLayout(w)
        g = QGroupBox(self.tr("Chart"))
        f = QFormLayout(g)
        self.sp_ts = self._dspin(0.4, 4.0, 0.05, 2)
        self.sp_gs = self._dspin(0.4, 4.0, 0.05, 2)
        self.bt_bg, self.bt_map, self.bt_frame = ColorButton(), ColorButton(), ColorButton("#000000")
        self.sp_frame_a = self._ispin(0, 255)
        frow = QHBoxLayout()
        frow.addWidget(self.bt_frame)
        frow.addWidget(self.sp_frame_a)
        frow.addStretch(1)
        self.cb_font = QFontComboBox()
        self.ck_bw = QCheckBox(self.tr("Black and white"))
        self.ck_bw.setToolTip(self.tr("For visual observation sessions and monochrome printed media"))
        self.ck_dupes = QCheckBox(self.tr("Remove duplicate objects"))
        self.ck_labelopt = QCheckBox(self.tr("Label placement optimization"))
        self.ck_overlap = QCheckBox(self.tr("Overlappable stars"))
        self.ck_overlap.setToolTip(self.tr("Labels may be written over faint stars"))
        self.ck_outlabels = QCheckBox(self.tr("Outlined labels"))
        self.ck_leader = QCheckBox(self.tr("Leader lines"))
        self.bt_leader = ColorButton("#303030")
        self.sp_leader_w = self._dspin(0.02, 1.0, 0.02, 2, " mm")
        self.sp_reduction = self._dspin(0.2, 1.0, 0.05, 2)
        self.sp_reduction.setToolTip(self.tr("Labels that do not fit are retried at this fraction of their size"))
        f.addRow(self.tr("Text scale:"), self.sp_ts)
        f.addRow(self.tr("Graphics scale:"), self.sp_gs)
        f.addRow(self.tr("Background:"), self.bt_bg)
        f.addRow(self.tr("Map background:"), self.bt_map)
        f.addRow(self.tr("Frame and legend:"), frow)
        f.addRow(self.tr("Font:"), self.cb_font)
        f.addRow("", self.ck_bw)
        f.addRow("", self.ck_dupes)
        f.addRow("", self.ck_labelopt)
        f.addRow("", self.ck_overlap)
        f.addRow("", self.ck_outlabels)
        f.addRow("", self.ck_leader)
        f.addRow(self.tr("Leader line color:"), self.bt_leader)
        f.addRow(self.tr("Leader line width:"), self.sp_leader_w)
        f.addRow(self.tr("Reduction factor:"), self.sp_reduction)
        v.addWidget(g)
        g = QGroupBox(self.tr("Deep Sky Objects"))
        h = QHBoxLayout(g)
        b = QPushButton(self.tr("Edit..."))
        b.clicked.connect(self._edit_styles)
        self.lb_styles = QLabel("")
        h.addWidget(QLabel(self.tr("Object styles:")))
        h.addWidget(b)
        h.addWidget(self.lb_styles, 1)
        v.addWidget(g)
        self.gb_legend = QGroupBox(self.tr("Legend"))
        self.gb_legend.setCheckable(True)
        f = QFormLayout(self.gb_legend)
        self.cb_legend_pos = QComboBox()
        self.cb_legend_pos.addItems(["Bottom", "Top"])
        self.cb_tfont, self.cb_xfont = QFontComboBox(), QFontComboBox()
        self.sp_tsize, self.sp_xsize = self._dspin(4, 48, 0.5, 1, " pt"), self._dspin(3, 24, 0.5, 1, " pt")
        self.ck_tbold, self.ck_titalic = QCheckBox(self.tr("Bold")), QCheckBox(self.tr("Italic"))
        self.ck_xbold, self.ck_xitalic = QCheckBox(self.tr("Bold")), QCheckBox(self.tr("Italic"))
        for fcb, sp, bb, ii, label in ((self.cb_tfont, self.sp_tsize, self.ck_tbold, self.ck_titalic, self.tr("Title font:")),
                                       (self.cb_xfont, self.sp_xsize, self.ck_xbold, self.ck_xitalic, self.tr("Text font:"))):
            r1 = QHBoxLayout()
            r1.addWidget(fcb, 1)
            r1.addWidget(sp)
            r2 = QHBoxLayout()
            r2.addWidget(bb)
            r2.addWidget(ii)
            r2.addStretch(1)
            f.addRow(label, r1)
            f.addRow("", r2)
        f.insertRow(0, self.tr("Position:"), self.cb_legend_pos)
        v.addWidget(self.gb_legend)
        v.addStretch(1)
        self.ck_leader.toggled.connect(self._update_enabled)
        return w

    def _tab_output(self):
        w = QWidget()
        v = QVBoxLayout(w)

        def file_row(ext):
            ed = QLineEdit()
            b = QPushButton("...")
            b.setToolTip(self.tr("Choose where to save the file"))
            b.setFixedWidth(30)
            b.clicked.connect(lambda: self._browse(ed, ext))
            h = QHBoxLayout()
            h.addWidget(ed, 1)
            h.addWidget(b)
            return ed, h

        self.gb_svg = QGroupBox("SVG")
        self.gb_svg.setCheckable(True)
        f = QFormLayout(self.gb_svg)
        self.ed_svg, h = file_row("svg")
        f.addRow(self.tr("File:"), h)
        self.ck_paths = QCheckBox(self.tr("Convert text to paths"))
        self.ck_paths.setToolTip(self.tr("Recommended: the chart looks the same in every application.\n"
                                         "Disable to keep selectable text (the fonts must be available to the viewer)."))
        f.addRow("", self.ck_paths)
        self.gb_pdf = QGroupBox("PDF")
        self.gb_pdf.setCheckable(True)
        f = QFormLayout(self.gb_pdf)
        self.ed_pdf, h = file_row("pdf")
        f.addRow(self.tr("File:"), h)
        self.gb_png = QGroupBox(self.tr("PNG file"))
        self.gb_png.setCheckable(True)
        f = QFormLayout(self.gb_png)
        self.ed_png, h = file_row("png")
        f.addRow(self.tr("File:"), h)
        self.gb_image = QGroupBox(self.tr("Image (new document in SASpro)"))
        self.gb_image.setCheckable(True)
        f = QFormLayout(self.gb_image)
        self.ed_imgid = QLineEdit()
        self.ed_imgid.setPlaceholderText(self.tr("(automatic: chart title)"))
        f.addRow(self.tr("Identifier:"), self.ed_imgid)
        self.ck_match = QCheckBox(self.tr("Match the reference image (same size and pixel grid)"))
        self.ck_match.setToolTip(self.tr(
            "The chart is drawn exactly on the pixel grid of the image loaded with 'From Image':\n"
            "same size, scale, orientation and projection, without margins or legend, so that\n"
            "Link Pan/Zoom, blinking or overlays line it up pixel for pixel with the image.\n"
            "Every chart sent to SASpro carries its astrometric solution (WCS) anyway."))
        f.addRow("", self.ck_match)
        for gb in (self.gb_svg, self.gb_pdf, self.gb_png, self.gb_image):
            v.addWidget(gb)
        # atlas: the region covered by pages of one field, in one PDF
        ga = QGroupBox(self.tr("Atlas (multi-page PDF)"))
        fa = QFormLayout(ga)
        self.cb_atlas = QComboBox()
        self.cb_atlas.addItem(self.tr("Constellation at the chart centre (or named in the title)"), "constellation")
        self.cb_atlas.addItem(self.tr("Area of the chart"), "field")
        fa.addRow(self.tr("Region:"), self.cb_atlas)
        self.sp_atlas_fov = self._dspin(1.0, 90.0, 1.0, 1, "°")
        self.sp_atlas_fov.setToolTip(self.tr("Horizontal field of every page"))
        fa.addRow(self.tr("Page field:"), self.sp_atlas_fov)
        self.sp_atlas_ov = self._dspin(0.0, 50.0, 5.0, 0, " %")
        self.sp_atlas_ov.setToolTip(self.tr("Overlap between neighbouring pages. It grows by itself\n"
                                            "where it is needed to leave no gap."))
        fa.addRow(self.tr("Overlap:"), self.sp_atlas_ov)
        row = QHBoxLayout()
        self.bt_atlas = QPushButton(self.tr("Make Atlas PDF..."))
        self.bt_atlas.setToolTip(self.tr("An index chart of the region with the pages numbered, then one\n"
                                         "chart per page, north up, with the current settings. Each page\n"
                                         "tells which page continues it beyond every side."))
        self.bt_atlas.clicked.connect(self.make_atlas)
        self.lb_atlas = QLabel("")
        self.lb_atlas.setStyleSheet("color: gray;")
        row.addWidget(self.bt_atlas)
        row.addWidget(self.lb_atlas, 1)
        fa.addRow("", row)
        v.addWidget(ga)
        g = QGroupBox(self.tr("Raster resolution (PNG and image)"))
        f = QFormLayout(g)
        self.sp_res = self._dspin(10.0, 2400.0, 10.0, 2)
        self.cb_resunit = QComboBox()
        self.cb_resunit.addItems(["pixels per inch", "pixels per cm"])
        row = QHBoxLayout()
        row.addWidget(self.sp_res)
        row.addWidget(self.cb_resunit)
        self.lb_px = QLabel("")
        self.lb_px.setStyleSheet("color: gray;")
        f.addRow(self.tr("Resolution:"), row)
        f.addRow("", self.lb_px)
        v.addWidget(g)
        note = QLabel(self.tr("Files with an empty name are asked for when the chart is run.\n\n"
                      "Data: SASpro's local Gaia library (stars), Gaia DR3 (Milky Way), HYG 4.1 (bright stars, "
                      "names and colors, CC BY-SA), OpenNGC (catalog and nebula outlines, CC BY-SA), "
                      "Finkbeiner H-alpha and SFD dust maps (NASA LAMBDA), Dobashi et al. 2011 2MASS "
                      "extinction (dark clouds), RCW, van den Bergh 1966, Cederblad 1946 and Dutra & "
                      "Bica 2002 (nebulae, VizieR), "
                      "d3-celestial (constellations, BSD), SASpro catalogs."))
        note.setWordWrap(True)
        note.setStyleSheet("color: gray;")
        v.addWidget(note)
        v.addStretch(1)
        self.sp_res.valueChanged.connect(self._update_px)
        self.cb_resunit.currentTextChanged.connect(self._update_px)
        return w

    # ---- helpers --------------------------------------------------------------
    def _browse(self, ed, ext):
        start = ed.text().strip() or str(Path(getattr(self, "_last_dir", str(Path.home()))) / f"chart.{ext}")
        fn, _ = QFileDialog.getSaveFileName(self, self.tr("Sky Chart: {0} file").format(ext.upper()), start,
                                            f"{ext.upper()} files (*.{ext})")
        if fn:
            if not fn.lower().endswith("." + ext):
                fn += "." + ext
            ed.setText(fn)
            self._last_dir = str(Path(fn).parent)
            self._schedule_save()

    def _set_center(self, ra, dec):
        ra = ra % 360.0
        tot = round(ra / 15.0 * 3600.0, 2)
        if tot >= 86400:
            tot -= 86400
        self.sp_rah.setValue(int(tot // 3600))
        self.sp_ram.setValue(int((tot % 3600) // 60))
        self.sp_ras.setValue(round(tot % 60, 2))
        t = round(abs(dec) * 3600.0, 2)
        self.sp_dcd.setValue(int(t // 3600))
        self.sp_dcm.setValue(int((t % 3600) // 60))
        self.sp_dcs.setValue(round(t % 60, 2))
        self.ck_south.setChecked(dec < 0)

    def _center(self):
        ra = (self.sp_rah.value() + self.sp_ram.value() / 60.0 + self.sp_ras.value() / 3600.0) * 15.0
        dec = self.sp_dcd.value() + self.sp_dcm.value() / 60.0 + self.sp_dcs.value() / 3600.0
        dec = min(dec, 90.0)
        return ra % 360.0, (-dec if self.ck_south.isChecked() else dec)

    def _update_enabled(self, *_):
        self.sp_density.setEnabled(self.ck_smag_auto.isChecked())
        halos = self.ck_halos.isChecked()
        self.sp_halo_w.setEnabled(halos)
        self.ck_halo_map.setEnabled(halos)
        self.bt_halo.setEnabled(halos and not self.ck_halo_map.isChecked())
        self.sp_halo_a.setEnabled(halos and not self.ck_halo_map.isChecked())
        out = self.ck_outlined.isChecked()
        self.bt_outline.setEnabled(out)
        self.sp_outline_w.setEnabled(out)
        lead = self.ck_leader.isChecked()
        self.bt_leader.setEnabled(lead)
        self.sp_leader_w.setEnabled(lead)

    def _update_px(self, *_):
        try:
            p = self._ui_to_params()
            w, h = p.page_size()
            k = p.dpi() / 25.4
            self.lb_px.setText(f"{int(round(w * k))} × {int(round(h * k))} px")
        except Exception:
            pass

    def _update_styles_label(self):
        n = len(self.params.dso_styles or {})
        self.lb_styles.setText(self.tr("custom") if n else self.tr("defaults"))

    def _update_names_label(self):
        names = self.params.star_names or []
        total = getattr(self, "_n_names", None)
        if not names:
            self.lb_names.setText(self.tr("automatic (by magnitude)"))
        else:
            self.lb_names.setText(self.tr("{0} of {1} names").format(len(names), total) if total
                                  else self.tr("{0} names").format(len(names)))

    def _select_names(self):
        if not self._ensure_data():
            return
        dlg = StarNamesDialog(self.data, set(self.params.star_names or []), self)
        if dlg.exec():
            self.params.star_names = dlg.chosen()
            self._n_names = dlg.total()
            self._update_names_label()
            self.schedule_preview()
            self._schedule_save()

    def _edit_styles(self):
        dlg = DsoStylesDialog(self.params.dso_styles, self)
        if dlg.exec():
            st = dlg.styles()
            self.params.dso_styles = {} if st == {k: tuple(v) for k, v in DSO_STYLE_DEFAULTS.items()} else st
            self._update_styles_label()
            self.schedule_preview()
            self._schedule_save()

    def _fmt_changed(self, *_):
        custom = self.cb_fmt.currentText() == "Custom"
        self.sp_w.setEnabled(custom)
        self.sp_h.setEnabled(custom)
        self.cb_orient.setEnabled(not custom)
        if not custom:
            w, h = PAGE_FORMATS[self.cb_fmt.currentText()]
            land = self.cb_orient.currentText() == "Landscape"
            self.sp_w.setValue(max(w, h) if land else min(w, h))
            self.sp_h.setValue(min(w, h) if land else max(w, h))

    def _toggle_layers(self):
        sz = self.vsplit.sizes()
        total = max(sum(sz), 1)
        if sz[0] > 0:
            self._layers_h = sz[0]
            self.vsplit.setSizes([0, total])
        else:
            h = min(max(getattr(self, "_layers_h", 250), 120), total // 2)
            self.vsplit.setSizes([h, total - h])
        self._layers_split_changed()

    def _layers_split_changed(self):
        folded = self.vsplit.sizes()[0] == 0
        self.btn_layers.setText(self.tr("Layers ▾") if folded else self.tr("Layers ▴"))
        try:
            QSettings().setValue("skychart/layers_split", self.vsplit.saveState())
        except Exception:
            pass

    def _update_layer_label(self, *_):
        n = sum(cb.isChecked() for cb in self.layer_checks.values())
        self.layer_label.setText(self.tr("<b>Layers ({0} of {1} checked)</b>").format(n, len(self.layer_checks)))

    def _layer_row_clicked(self, item, column):
        cb = self.layer_checks.get(item.data(0, Qt.ItemDataRole.UserRole))
        if cb is not None and column == 3:
            cb.toggle()

    def _set_all_layers(self, on):
        self._bulk = True
        try:
            for cb in self.layer_checks.values():
                cb.setChecked(on)
        finally:
            self._bulk = False
        self._layer_toggled()

    def _layer_toggled(self, *_):
        self._update_layer_label()
        for key, cb in self.layer_checks.items():
            for store in (self.mark_checks, self.label_checks):
                if key in store:
                    store[key].setEnabled(cb.isChecked())
        if getattr(self, "_bulk", False) or self._loading:
            return
        self.schedule_preview()

    def _wire_auto_preview(self):
        checks = (self.ck_mir, self.ck_smag_auto, self.ck_halos, self.ck_colored, self.ck_online, self.ck_dmag_auto, self.ck_bw,
                  self.ck_south, self.ck_halo_map, self.ck_outlined, self.ck_dupes, self.ck_labelopt,
                  self.ck_overlap, self.ck_outlabels, self.ck_leader, self.ck_tbold, self.ck_titalic,
                  self.ck_xbold, self.ck_xitalic)
        for cb in checks:
            cb.toggled.connect(lambda *_: self.schedule_preview())
        self.gb_legend.toggled.connect(lambda *_: self.schedule_preview())
        for co in (self.cb_proj, self.cb_fmt, self.cb_orient, self.cb_font, self.cb_legend_pos,
                   self.cb_tfont, self.cb_xfont):
            co.currentTextChanged.connect(lambda *_: self.schedule_preview())
        spins = (self.sp_fov, self.sp_rot, self.sp_w, self.sp_h, self.sp_margin, self.sp_smag, self.sp_smin,
                 self.sp_smax, self.sp_dmag, self.sp_dmin, self.sp_ts, self.sp_gs, self.sp_rah, self.sp_ram,
                 self.sp_ras, self.sp_dcd, self.sp_dcm, self.sp_dcs, self.sp_density, self.sp_halo_w,
                 self.sp_halo_a, self.sp_outline_w, self.sp_frame_a, self.sp_leader_w, self.sp_reduction,
                 self.sp_tsize, self.sp_xsize)
        for sp in spins:
            sp.setKeyboardTracking(True)           # typed values apply after a short pause
            sp.valueChanged.connect(lambda *_: self.schedule_preview())
        # typing a magnitude limit switches its "Automatic" off
        self.sp_smag.valueChanged.connect(lambda *_: self._manual_limit(self.ck_smag_auto))
        self.sp_dmag.valueChanged.connect(lambda *_: self._manual_limit(self.ck_dmag_auto))
        for bt in (self.bt_halo, self.bt_outline, self.bt_bg, self.bt_map, self.bt_frame, self.bt_leader):
            bt.callbacks.append(self.schedule_preview)
        self.ed_title.editingFinished.connect(lambda: self.schedule_preview())
        # output options are preferences too
        for gb in (self.gb_svg, self.gb_pdf, self.gb_png, self.gb_image):
            gb.toggled.connect(lambda *_: self._schedule_save())
        for ed in (self.ed_svg, self.ed_pdf, self.ed_png, self.ed_imgid):
            ed.editingFinished.connect(self._schedule_save)
        self.ck_paths.toggled.connect(lambda *_: self._schedule_save())
        self.sp_res.valueChanged.connect(lambda *_: self._schedule_save())
        self.cb_resunit.currentTextChanged.connect(lambda *_: self._schedule_save())
        self.ck_auto.toggled.connect(lambda *_: self._schedule_save())
        self.cb_atlas.currentIndexChanged.connect(lambda *_: self._atlas_changed())
        self.sp_atlas_fov.valueChanged.connect(lambda *_: self._atlas_changed())
        self.sp_atlas_ov.valueChanged.connect(lambda *_: self._atlas_changed())

    def _manual_limit(self, ck):
        if self._loading or not ck.isChecked():
            return
        self._loading = True
        ck.setChecked(False)
        self._loading = False
        self._update_enabled()

    def _commit_spins(self):
        from PyQt6.QtWidgets import QAbstractSpinBox
        self._loading, was = True, self._loading
        try:
            for sp in self.findChildren(QAbstractSpinBox):
                sp.interpretText()
        finally:
            self._loading = was

    def schedule_preview(self):
        """Regenerate the preview shortly after a change, if one is shown."""
        if self._loading or not hasattr(self, "ck_auto"):
            return
        self._schedule_save()
        if self.renderer is not None and self.ck_auto.isChecked():
            self._auto_timer.start()

    # ---- UI <-> params -----------------------------------------------------
    def _params_to_ui(self, p: ChartParams):
        self._loading = True
        try:
            self._params_to_ui_impl(p)
        finally:
            self._loading = False
        self._update_enabled()
        self._update_px()
        self.schedule_preview()

    def _params_to_ui_impl(self, p: ChartParams):
        keep = getattr(self, "params", None)
        self._set_center(p.ra, p.dec)
        self.sp_fov.setValue(p.fov)
        self.cb_proj.setCurrentText(p.projection)
        self.sp_rot.setValue(p.rotation)
        self.ck_mir.setChecked(p.mirrored)
        self.cb_fmt.setCurrentText(p.page_format if p.page_format in PAGE_FORMATS else "Custom")
        self.cb_orient.setCurrentText("Landscape" if p.landscape else "Portrait")
        self.sp_w.setValue(p.page_w)
        self.sp_h.setValue(p.page_h)
        self._fmt_changed()
        self.sp_margin.setValue(p.margin)
        self.ed_title.setText(p.title)
        for key, cb in self.layer_checks.items():
            cb.setChecked(bool(p.layers.get(key, False)))
        for key, cb in self.mark_checks.items():
            cb.setChecked(bool(p.layer_marks.get(key, True)))
        for key, cb in self.label_checks.items():
            cb.setChecked(bool(p.layer_labels.get(key, True)))
        self._layer_toggled()
        self._update_layer_label()
        self.sp_smag.setValue(p.star_mag)
        self.ck_smag_auto.setChecked(p.star_mag_auto)
        self.sp_density.setValue(p.star_density)
        self.sp_smin.setValue(p.star_min)
        self.sp_smax.setValue(p.star_max)
        self.ck_halos.setChecked(p.halos)
        self.sp_halo_w.setValue(p.halo_width)
        self.bt_halo.setColor(p.halo_color)
        self.sp_halo_a.setValue(int(p.halo_alpha))
        self.ck_halo_map.setChecked(p.halo_map_bg)
        self.ck_colored.setChecked(p.colored_stars)
        self.ck_online.setChecked(p.online_colors)
        self.ck_outlined.setChecked(p.outlined_stars)
        self.bt_outline.setColor(p.star_outline_color)
        self.sp_outline_w.setValue(p.star_outline_width)
        self.sp_dmag.setValue(p.dso_mag)
        self.ck_dmag_auto.setChecked(p.dso_mag_auto)
        self.sp_dmin.setValue(p.dso_min)
        self.sp_ts.setValue(p.text_scale)
        self.sp_gs.setValue(p.graphics_scale)
        self.bt_bg.setColor(p.bg_color)
        self.bt_map.setColor(p.map_color)
        self.bt_frame.setColor(p.frame_color)
        self.sp_frame_a.setValue(int(p.frame_alpha))
        default_family = QApplication.font().family()
        self.cb_font.setCurrentFont(QFont(p.font or default_family))
        self.ck_bw.setChecked(p.black_white)
        self.ck_dupes.setChecked(p.remove_duplicates)
        self.ck_labelopt.setChecked(p.label_opt)
        self.ck_overlap.setChecked(p.overlap_stars)
        self.ck_outlabels.setChecked(p.outlined_labels)
        self.ck_leader.setChecked(p.leader_lines)
        self.bt_leader.setColor(p.leader_color)
        self.sp_leader_w.setValue(p.leader_width)
        self.sp_reduction.setValue(p.reduction)
        self.gb_legend.setChecked(p.legend)
        self.cb_legend_pos.setCurrentText(p.legend_pos)
        for fcb, name in ((self.cb_tfont, p.title_font), (self.cb_xfont, p.text_font)):
            fcb.setCurrentFont(QFont(name or default_family))
        self.sp_tsize.setValue(p.title_size)
        self.sp_xsize.setValue(p.text_size)
        self.ck_tbold.setChecked(p.title_bold)
        self.ck_titalic.setChecked(p.title_italic)
        self.ck_xbold.setChecked(p.text_bold)
        self.ck_xitalic.setChecked(p.text_italic)
        self.gb_svg.setChecked(p.out_svg)
        self.gb_pdf.setChecked(p.out_pdf)
        self.gb_png.setChecked(p.out_png)
        self.gb_image.setChecked(p.out_image)
        self.ed_svg.setText(p.svg_path)
        self.ed_pdf.setText(p.pdf_path)
        self.ed_png.setText(p.png_path)
        self.ed_imgid.setText(p.image_id)
        self.ck_match.setChecked(p.match_image)
        self.sp_res.setValue(p.resolution)
        self.cb_resunit.setCurrentText(p.res_unit)
        self.ck_paths.setChecked(p.text_as_paths)
        i = self.cb_atlas.findData(p.atlas_region)
        self.cb_atlas.setCurrentIndex(max(i, 0))
        self.sp_atlas_fov.setValue(float(p.atlas_fov))
        self.sp_atlas_ov.setValue(float(p.atlas_overlap))
        if keep is not None:
            p.outline, p.outline_name = keep.outline, keep.outline_name
            p.image_mag, p.image_stars = keep.image_mag, keep.image_stars
            p.ref_grid = keep.ref_grid
        self.params = p
        self._update_outline_label()
        self._update_styles_label()
        self._update_names_label()

    def _ui_to_params(self) -> ChartParams:
        self._commit_spins()
        p = ChartParams()
        p.ra, p.dec = self._center()
        p.fov = self.sp_fov.value()
        p.projection = self.cb_proj.currentText()
        p.rotation = self.sp_rot.value()
        p.mirrored = self.ck_mir.isChecked()
        p.page_format = self.cb_fmt.currentText()
        p.landscape = self.cb_orient.currentText() == "Landscape"
        p.page_w, p.page_h = self.sp_w.value(), self.sp_h.value()
        p.margin = self.sp_margin.value()
        p.title = self.ed_title.text().strip()
        for key, cb in self.layer_checks.items():
            p.layers[key] = cb.isChecked()
        p.layer_marks = {k: cb.isChecked() for k, cb in self.mark_checks.items()}
        p.layer_labels = {k: cb.isChecked() for k, cb in self.label_checks.items()}
        p.star_mag, p.star_mag_auto = self.sp_smag.value(), self.ck_smag_auto.isChecked()
        p.star_density = self.sp_density.value()
        p.star_min, p.star_max = self.sp_smin.value(), self.sp_smax.value()
        p.halos, p.colored_stars = self.ck_halos.isChecked(), self.ck_colored.isChecked()
        p.online_colors = self.ck_online.isChecked()
        p.halo_width, p.halo_color = self.sp_halo_w.value(), self.bt_halo.color()
        p.halo_alpha, p.halo_map_bg = self.sp_halo_a.value(), self.ck_halo_map.isChecked()
        p.outlined_stars = self.ck_outlined.isChecked()
        p.star_outline_color, p.star_outline_width = self.bt_outline.color(), self.sp_outline_w.value()
        p.dso_mag, p.dso_mag_auto = self.sp_dmag.value(), self.ck_dmag_auto.isChecked()
        p.dso_min = self.sp_dmin.value()
        p.text_scale, p.graphics_scale = self.sp_ts.value(), self.sp_gs.value()
        p.bg_color, p.map_color = self.bt_bg.color(), self.bt_map.color()
        p.frame_color, p.frame_alpha = self.bt_frame.color(), self.sp_frame_a.value()
        p.font = self.cb_font.currentFont().family()
        p.black_white = self.ck_bw.isChecked()
        p.remove_duplicates, p.label_opt = self.ck_dupes.isChecked(), self.ck_labelopt.isChecked()
        p.overlap_stars, p.outlined_labels = self.ck_overlap.isChecked(), self.ck_outlabels.isChecked()
        p.leader_lines, p.leader_color = self.ck_leader.isChecked(), self.bt_leader.color()
        p.leader_width, p.reduction = self.sp_leader_w.value(), self.sp_reduction.value()
        p.legend, p.legend_pos = self.gb_legend.isChecked(), self.cb_legend_pos.currentText()
        p.title_font, p.text_font = self.cb_tfont.currentFont().family(), self.cb_xfont.currentFont().family()
        p.title_size, p.text_size = self.sp_tsize.value(), self.sp_xsize.value()
        p.title_bold, p.title_italic = self.ck_tbold.isChecked(), self.ck_titalic.isChecked()
        p.text_bold, p.text_italic = self.ck_xbold.isChecked(), self.ck_xitalic.isChecked()
        p.out_svg, p.out_pdf = self.gb_svg.isChecked(), self.gb_pdf.isChecked()
        p.out_png, p.out_image = self.gb_png.isChecked(), self.gb_image.isChecked()
        p.svg_path, p.pdf_path, p.png_path = self.ed_svg.text().strip(), self.ed_pdf.text().strip(), \
            self.ed_png.text().strip()
        p.image_id = self.ed_imgid.text().strip()
        p.match_image = self.ck_match.isChecked()
        p.resolution, p.res_unit = self.sp_res.value(), self.cb_resunit.currentText()
        p.text_as_paths = self.ck_paths.isChecked()
        p.atlas_region = self.cb_atlas.currentData() or "constellation"
        p.atlas_fov, p.atlas_overlap = self.sp_atlas_fov.value(), self.sp_atlas_ov.value()
        cur = self.params
        p.star_names = list(cur.star_names or [])
        p.dso_styles = dict(cur.dso_styles or {})
        p.outline, p.outline_name = cur.outline, cur.outline_name
        p.image_mag, p.image_stars = cur.image_mag, cur.image_stars
        p.ref_grid = cur.ref_grid
        p.label_edits = {k: dict(v) for k, v in (cur.label_edits or {}).items()}
        return p

    def _reset(self):
        d = ChartParams()
        cur = self._ui_to_params()
        d.ra, d.dec, d.fov, d.title = cur.ra, cur.dec, cur.fov, cur.title   # keep the field
        self._params_to_ui(d)

    def _update_outline_label(self):
        if self.params.outline:
            self.lb_outline.setText(self.tr("Outline: {0}").format(self.params.outline_name or self.tr("image")))
        else:
            self.lb_outline.setText(self.tr("No image outline"))
        try:
            g = self.params.ref_grid
            self.ck_match.setEnabled(bool(g))
            self.ck_match.setText(
                self.tr("Match the reference image (same size and pixel grid): {0}, {1} x {2} px").format(
                    self.params.outline_name or self.tr("image"), g['w'], g['h']) if g else
                self.tr("Match the reference image (same size and pixel grid) - load one with 'From Image'"))
        except Exception:
            pass

    def _remove_outline(self):
        self.params.outline, self.params.outline_name = [], ""
        self.params.image_mag, self.params.image_stars = 0.0, 0
        self.params.ref_grid = {}
        self._update_outline_label()
        if self.renderer is not None:
            self.preview(keep_view=True)

    # ---- history ---------------------------------------------------------------
    def _history_add(self, p):
        snap = asdict(p)
        if self._history and self._history[self._hist_pos][1] == snap:
            return
        del self._history[self._hist_pos + 1:]
        label = self.tr("{0}  {1}  {2}, {3:g}°, {4} layers").format(
            len(self._history) + 1, time.strftime('%H:%M:%S'),
            (p.title or fmt_ra(p.ra) + ' ' + fmt_dec(p.dec)), p.fov,
            sum(p.layers.values()))
        self._history.append((label, snap))
        self._history = self._history[-30:]
        self._hist_pos = len(self._history) - 1
        self._refresh_history()

    def _refresh_history(self):
        self.cb_hist.blockSignals(True)
        self.cb_hist.clear()
        for label, _snap in self._history:
            self.cb_hist.addItem(label)
        self.cb_hist.setCurrentIndex(self._hist_pos)
        self.cb_hist.blockSignals(False)
        self.btn_hprev.setEnabled(self._hist_pos > 0)
        self.btn_hnext.setEnabled(0 <= self._hist_pos < len(self._history) - 1)

    def _history_step(self, d):
        i = self._hist_pos + d
        if 0 <= i < len(self._history):
            self.cb_hist.setCurrentIndex(i)
            self._history_restore()

    def _history_restore(self):
        i = self.cb_hist.currentIndex()
        if not (0 <= i < len(self._history)):
            return
        snap = dict(self._history[i][1])
        p = ChartParams()
        for k, v in snap.items():
            setattr(p, k, v)
        self._hist_pos = i
        self._restoring = True
        self._params_to_ui(p)
        self.params.outline, self.params.outline_name = snap.get("outline", []), snap.get("outline_name", "")
        self.params.image_mag, self.params.image_stars = snap.get("image_mag", 0.0), snap.get("image_stars", 0)
        self.params.ref_grid = snap.get("ref_grid", {}) or {}
        self.params.label_edits = {k: dict(v) for k, v in (snap.get("label_edits") or {}).items()}
        self._update_outline_label()
        self.preview(keep_view=True)
        self._restoring = False
        self._refresh_history()

    # ---- actions ------------------------------------------------------------
    def _ensure_data(self) -> bool:
        if self.data is not None:
            return True
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            self.data = get_data(self.log)
        except Exception as e:
            QApplication.restoreOverrideCursor()
            QMessageBox.critical(self, self.tr("Sky Chart"), self.tr("Could not load the catalogs:\n\n{0}").format(e))
            return False
        QApplication.restoreOverrideCursor()
        return True

    def _get_params(self):
        try:
            return self._ui_to_params()
        except Exception as e:
            QMessageBox.warning(self, self.tr("Sky Chart"), self.tr("Invalid parameters: {0}").format(e))
            return None

    def _ensure_completer(self, *_):
        """Suggestions while typing: every name and designation known locally."""
        if self._completer_ready or not self._ensure_data():
            return
        from PyQt6.QtWidgets import QCompleter
        from PyQt6.QtCore import QStringListModel
        names = self.data.search_names()
        comp = QCompleter(self)
        comp.setModel(QStringListModel(names, comp))
        comp.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        comp.setFilterMode(Qt.MatchFlag.MatchContains)
        comp.setMaxVisibleItems(14)
        comp.activated[str].connect(self._completer_pick)
        self.ed_search.setCompleter(comp)
        self._completer_ready = True
        comp.setCompletionPrefix(self.ed_search.text())
        comp.complete()

    def _completer_pick(self, text):
        self.ed_search.setText(text)
        self.search()

    def search(self):
        text = self.ed_search.text().strip()
        if not text:
            point_at(self.ed_search, self.tr("Type an object or constellation name here "
                                             "(M 42, Lyra...), then press Enter."))
            return
        if not self._ensure_data():
            return
        name = re.sub(r"\s+—\s+.*$", "", text)          # "Lyra — constellation" -> "Lyra"
        view = self.data.view_for(name, self._frame_aspect(), self.cb_proj.currentText())
        if view is None:
            sug = self.data.suggestions(name)
            msg = self.tr("Object not found: {0}").format(name)
            if sug:
                msg += self.tr("\n\nDid you mean one of the names below?")
            msg += self.tr("\n\nYou can also type a catalog designation (M 42, NGC 7000, IC 1805, "
                           "Sh2-155, LBN 438, LDN 1622, B 33...) or enter the coordinates.")
            if not sug:
                QMessageBox.information(self, self.tr("Sky Chart"), msg)
                return
            # the close matches, each a button that charts it
            from setiastro.saspro.widgets.action_prompt import Action, ask_action
            pick = ask_action(
                self, self.tr("Sky Chart"), msg,
                [Action(str(i), s.replace("&", "&&"), "neutral",
                        self.tr("Charts {0}.").format(s)) for i, s in enumerate(sug)],
                icon="info", cancel_label=self.tr("Close"))
            if pick is not None:
                self.ed_search.setText(sug[int(pick)])
                self.search()
            return
        ra, dec, title, fov = view
        self._loading = True
        try:
            self._set_center(ra, dec)
            if fov is not None:
                self.sp_rot.setValue(0.0)
                self.sp_fov.setValue(round(fov, 3))
            elif self.data.object_size(name) * 1.25 > self.sp_fov.value():
                self.sp_fov.setValue(round(self.data.object_size(name) * 1.6, 3))
            if title:
                self.ed_title.setText(title)
        finally:
            self._loading = False
        self.preview()          # new chart: view fitted, centred on the object
        self._schedule_save()

    def _frame_aspect(self):
        try:
            p = self._ui_to_params()
            r = ChartRenderer(p, self.data, lambda m: None) if self.data is not None else None
            if r is not None:
                x0, y0, x1, y1 = r.frame
                return (x1 - x0) / (y1 - y0)
        except Exception:
            pass
        return 1.6

    @staticmethod
    def _base_doc(doc):
        """The real document behind a live view or a preview (ROI) wrapper."""
        if doc is None:
            return None
        base = getattr(doc, "_base", None)
        if base is not None:
            doc = base
        parent = getattr(doc, "_parent_doc", None)
        return parent if parent is not None else doc

    @staticmethod
    def _doc_wcs(doc):
        """Celestial WCS of a SASpro document, or None if it is not plate solved."""
        meta = getattr(doc, "metadata", None) or {}
        wcs = None
        try:
            from setiastro.saspro.finder_chart import get_doc_wcs_from_metadata
            wcs = get_doc_wcs_from_metadata(meta)
        except Exception:
            wcs = None
        if wcs is None:
            try:
                from astropy.wcs import WCS
                hdr = meta.get("wcs_header") or meta.get("original_header") or meta.get("header")
                if hdr is not None:
                    wcs = WCS(hdr, relax=True).celestial
            except Exception:
                wcs = None
        if wcs is None or not getattr(wcs, "has_celestial", True):
            return None
        try:
            if not str(wcs.wcs.ctype[0]).strip():
                return None
        except Exception:
            pass
        return wcs

    @staticmethod
    def _doc_object_name(doc):
        """The OBJECT keyword of a SASpro document's FITS header, or ''."""
        meta = getattr(doc, "metadata", None) or {}
        for key in ("original_header", "header", "wcs_header"):
            hdr = meta.get(key) if hasattr(meta, "get") else None
            if hdr is None:
                continue
            try:
                v = hdr.get("OBJECT", "") if hasattr(hdr, "get") else ""
            except Exception:
                v = ""
            v = re.sub(r"\s+", " ", str(v or "")).strip()
            if v:
                return v
        return ""

    def _offer_plate_solve(self, doc, title="", text="") -> bool:
        """`doc` has no plate solution: offer to solve it now. True when solved."""
        from setiastro.saspro.plate_solution_check import offer_plate_solve
        if not text:
            text = (self.tr("'{0}' has no plate solution, so the chart can't take its centre, "
                            "field and orientation from it.").format(title) if title else
                    self.tr("This image has no plate solution, so the chart can't take its "
                            "centre, field and orientation from it."))
        return offer_plate_solve(self, doc, tool="Sky Chart", text=text)

    def _offer_open_image(self):
        """No image is open: offer File > Open, then From image... again."""
        from setiastro.saspro.widgets.action_prompt import Action, ask_action
        act = getattr(getattr(self.ctx, "app", None), "act_open", None)
        text = self.tr("No image is open, so there is none to take the chart's centre, field and "
                       "orientation from.")
        if act is None:
            QMessageBox.information(self, self.tr("Sky Chart"), text)
            return
        if ask_action(
                self, self.tr("Sky Chart"), text,
                [Action("open", self.tr("Open an Image…"), "recommended",
                        self.tr("Opens an image (File > Open), then takes the chart from it."))],
                icon="info") != "open":
            return
        act.trigger()
        try:
            opened = bool(self.ctx.list_image_views()) or self.ctx.active_document() is not None
        except Exception:
            opened = False
        if opened:
            QTimer.singleShot(0, self.from_image)

    def _pick_image_document(self):
        """Ask which open SASpro image to use. Returns (doc, title) or (None, None)."""
        views = []
        try:
            views = list(self.ctx.list_image_views())
        except Exception:
            views = []
        if not views:
            doc = self._base_doc(self.ctx.active_document())
            if doc is None or getattr(doc, "image", None) is None:
                self._offer_open_image()
                return None, None
            return doc, ""
        active = None
        try:
            active = self._base_doc(self.ctx.active_document())
        except Exception:
            active = None
        items, seen = [], set()
        for title, doc in views:
            doc = self._base_doc(doc)
            img = getattr(doc, "image", None)
            if doc is None or img is None or id(doc) in seen:
                continue
            seen.add(id(doc))
            items.append((str(title or self.tr("Untitled")), doc, self._doc_wcs(doc) is not None,
                          int(img.shape[1]), int(img.shape[0])))
        if not items:
            self._offer_open_image()
            return None, None
        solved = [it for it in items if it[2]]
        if not solved:
            # offer to solve the active image (else the first): it is named in the text
            target = next((it for it in items if it[1] is active), items[0])
            text = self.tr("None of the open images is plate-solved, so the chart can't take a "
                           "centre, field and orientation from one. The buttons below act on "
                           "'{0}'.").format(target[0]) if len(items) > 1 else ""
            if not self._offer_plate_solve(target[1], target[0], text):
                return None, None
            return target[1], target[0]
        if len(items) == 1:
            return items[0][1], items[0][0]

        dlg = QDialog(self)
        dlg.setWindowTitle(self.tr("Choose the reference image"))
        v = QVBoxLayout(dlg)
        v.addWidget(QLabel(self.tr("Image whose centre, field, orientation and outline the chart will use:")))
        lst = QListWidget()
        pick = 0
        for n, (title, doc, ok, w, h) in enumerate(items):
            it = QListWidgetItem((self.tr("{0}    {1} x {2} px    plate solved") if ok else
                                  self.tr("{0}    {1} x {2} px    no astrometric solution")).format(title, w, h))
            if not ok:
                it.setFlags(it.flags() & ~Qt.ItemFlag.ItemIsEnabled & ~Qt.ItemFlag.ItemIsSelectable)
            lst.addItem(it)
            if ok and (doc is active or (pick == 0 and not items[0][2])):
                pick = n
        if not items[pick][2]:
            pick = items.index(solved[0])
        lst.setCurrentRow(pick)
        lst.setMinimumWidth(460)
        v.addWidget(lst)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(dlg.accept)
        bb.rejected.connect(dlg.reject)
        lst.itemDoubleClicked.connect(lambda _it: dlg.accept() if _it.flags() & Qt.ItemFlag.ItemIsEnabled else None)
        v.addWidget(bb)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return None, None
        row = lst.currentRow()
        if row < 0 or not items[row][2]:
            return None, None
        return items[row][1], items[row][0]

    def _fit_fov(self, ra0, dec0, rot, mirrored, ora, odec, fallback):
        """Field of view that makes the image fill the chart frame exactly: its outline
        touches the frame on the limiting side (the chart keeps the page proportions)."""
        try:
            if self.data is None:
                self._ensure_data()             # the frame depends on the full layout
            p = self._ui_to_params()
            p = replace(p, ra=ra0, dec=dec0, rotation=rot, mirrored=bool(mirrored),
                        match_image=False, fov=max(fallback, 0.01))
            r = ChartRenderer(p, self.data) if self.data is not None else None
            if r is not None:
                x0, y0, x1, y1 = r.frame
            else:
                pw, ph = p.page_size()
                x0, y0, x1, y1 = 0.0, 0.0, pw, ph
            fw, fh = x1 - x0, y1 - y0
            pr = Projection(ra0, dec0, p.projection, rot, bool(mirrored))
            pr.scale, pr.cx, pr.cy = 1.0, 0.0, 0.0
            X, Y, _t = pr.project(np.asarray(ora), np.asarray(odec))
            need = max(float(np.max(np.abs(X))), float(np.max(np.abs(Y))) * fw / fh)
            half = float(pr.Rinv(np.array([need]))[0])
            if half == half and half > 0:
                return 2.0 * half * R2D
        except Exception as e:
            self.log(f"Exact image fit not computed: {e}")
        return fallback

    def from_image(self, doc=None, title=""):
        """Centre, field, orientation and outline from a plate-solved image: the
        given document, or one picked from the open images."""
        if doc is None and self.ctx is None:
            QMessageBox.information(self, self.tr("Sky Chart"), self.tr("No SASpro context available."))
            return
        try:
            if doc is None:
                doc, picked_title = self._pick_image_document()
            else:
                doc, picked_title = self._base_doc(doc), title
            if doc is None:
                return
            img = getattr(doc, "image", None)
            if img is None:
                raise RuntimeError("The chosen image has no pixel data.")
            wcs = self._doc_wcs(doc)
            if wcs is None:
                if not self._offer_plate_solve(doc, picked_title):
                    return
                wcs = self._doc_wcs(doc)
            if wcs is None:
                raise RuntimeError(
                    self.tr("'{0}' has no astrometric solution (WCS). Plate-solve it with "
                            "Analysis > Plate Solver, then try again.").format(picked_title)
                    if picked_title else
                    self.tr("The image has no astrometric solution (WCS). Plate-solve it with "
                            "Analysis > Plate Solver, then try again."))
            h, w = img.shape[0], img.shape[1]

            def sky(px, py):
                c = wcs.pixel_to_world(px, py)
                c = c.icrs if hasattr(c, "icrs") else c
                return np.atleast_1d(c.ra.deg), np.atleast_1d(c.dec.deg)

            n = 24
            t = np.linspace(0, 1, n)
            ex = np.concatenate([t * (w - 1), np.full(n, w - 1), (1 - t) * (w - 1), np.zeros(n)])
            ey = np.concatenate([np.zeros(n), t * (h - 1), np.full(n, h - 1), (1 - t) * (h - 1)])
            ora, odec = sky(ex, ey)
            cra, cdec = sky(np.array([(w - 1) / 2.0]), np.array([(h - 1) / 2.0]))
            ra0, dec0 = float(cra[0]), float(cdec[0])
            # orientation: pixel direction of north and east at the centre
            wr, wd = sky(np.array([(w - 1) / 2.0 + 1.0, (w - 1) / 2.0]), np.array([(h - 1) / 2.0, (h - 1) / 2.0 + 1.0]))
            cd = math.cos(dec0 * D2R)
            J = np.array([[((wr[0] - ra0 + 180) % 360 - 180) * cd, ((wr[1] - ra0 + 180) % 360 - 180) * cd],
                          [wd[0] - dec0, wd[1] - dec0]])          # d(east,north)/d(px,py)
            Ji = np.linalg.inv(J)
            north = Ji @ np.array([0.0, 1.0])      # pixel vector (x right, y down)
            east = Ji @ np.array([1.0, 0.0])
            rot = math.degrees(math.atan2(-north[0], -north[1]))
            mirrored = (east[0] * north[1] - east[1] * north[0]) < 0
            scale_deg = math.sqrt(abs(np.linalg.det(J)))
            fov_img = scale_deg * w
            name = picked_title or ""
            if not name:
                try:
                    name = str(doc.display_name()) if callable(getattr(doc, "display_name", None)) else ""
                except Exception:
                    name = ""
            self._loading = True
            # the chart now shows this image's field: a title saved from an earlier
            # search would name another object. The image's OBJECT keyword, or the
            # automatic title (constellation name).
            self.ed_title.setText(self._doc_object_name(doc))
            self._set_center(ra0, dec0)
            self.sp_rot.setValue(round(rot, 2))
            self.ck_mir.setChecked(bool(mirrored))
            self.sp_fov.setValue(round(min(self._fit_fov(ra0, dec0, rot, mirrored, ora, odec, fov_img), 240.0), 4))
            self._loading = False
            self.params.outline = [[float(a), float(b)] for a, b in zip(ora, odec)]
            self.params.outline_name = name or f"{w} x {h} px"
            try:
                self.params.ref_grid = ref_grid_from_wcs(wcs, w, h)
            except Exception as e:
                self.params.ref_grid = {}
                self.log(f"Reference image grid not available: {e}")
            prog = self._progress(5)
            try:
                prog.step(self.tr("Measuring how deep the image goes…"))
                QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
                try:
                    # the chart's automatic limit for this field (the FOV just set),
                    # plus a margin: the depth is measured only that far
                    want = min(fov_star_mag(self.sp_fov.value()) + self._DEPTH_MARGIN, 17.0)
                    lim = self._image_limiting_mag(
                        img, sky, ora, odec, want=want,
                        progress=lambda sig: prog.step(self.tr(
                            "Measuring how deep the image goes: stars above {0:g} σ…").format(sig)))
                finally:
                    QApplication.restoreOverrideCursor()
                if lim is not None:
                    self.params.image_mag, self.params.image_stars = lim
                    self.sp_smag.setValue(round(lim[0], 1))
                    self.ck_smag_auto.setChecked(True)
                    self.log(f"Image limiting magnitude: {lim[0]:.1f} ({lim[1]} stars detected)")
                else:
                    self.params.image_mag, self.params.image_stars = 0.0, 0
                self._update_outline_label()
                prog.step(self.tr("Drawing the chart…"))
                self.preview()
            finally:
                prog.close()
        except Exception as e:
            QMessageBox.warning(self, self.tr("Sky Chart"), str(e))

    # Detection thresholds for the image depth, as (sigma, minarea): sep_tiled's
    # STAR_LADDER with two rungs on top, down to the 4 sigma the depth was always
    # measured at. On the IC 1805 master the depth reached (98% of the matched
    # stars) went 12.3, 13.0, 13.7, 14.5, 15.3 ... 16.9 from 400 down to 4 sigma:
    # 0.75 mag per halving of the threshold, the flux ratio, while the cost went
    # from 0.3 s to 8.8 s (on a 3.9 deg field the chart draws only to 13.4).
    # No 7 and 5 sigma rungs: they cost nearly what 4 sigma does (7.2 and 8.0 s
    # there), so one that falls short doubles the time (17.9 s vs 9.4 s).
    _DEPTH_LADDER = ((400.0, 5), (200.0, 5), (100.0, 5), (50.0, 5), (25.0, 5),
                     (12.0, 5), (4.0, 4))
    _DEPTH_MARGIN = 1.0       # mag past the chart's limit, so zooming in keeps the cap right

    def _progress(self, steps):
        """The Finder Chart's step popup (finder_chart.StageProgress), for the
        long jobs: from an image, and Run. Quick previews have none."""
        try:
            from setiastro.saspro.finder_chart import StageProgress
            return StageProgress(self, self.tr("Sky Chart"), steps)
        except Exception:
            class _NoProgress:
                def step(self, text):
                    pass

                def close(self):
                    pass
            return _NoProgress()

    def _image_limiting_mag(self, img, sky, ora, odec, want=None, progress=None):
        """Faintest catalog magnitude actually visible in the image: detect the
        stars, match them with Gaia / HYG and take the magnitude reached by
        98% of the matched stars. Returns (mag, n_detected) or None.

        want: the faintest magnitude the chart needs to know about. Detection
        starts at the top of _DEPTH_LADDER and stops at the first threshold whose
        stars already reach want, since deeper detection cannot change the chart and
        the low thresholds are where SEP's time goes. The magnitude returned is
        then what that threshold reached: a floor of the image's depth, >= want.
        After each rung it jumps to the rung that the 0.75 mag per halving
        predicts will reach want, so a shallow image gets to 4 sigma in a few
        steps and is measured there exactly as before. want=None: 4 sigma only."""
        if not self._ensure_data():
            return None
        a = np.asarray(img, dtype=np.float32)
        if a.ndim == 3:
            a = a[..., :3]
        h, w = a.shape[0], a.shape[1]
        k = max(1, int(math.ceil(max(h, w) / 3000.0)))          # work on <= 3000 px
        if k > 1:
            # k x k block means: cv2's INTER_AREA at an integer factor, per
            # channel, then the channel mean. The same values as the numpy
            # channel mean + reshape (to float rounding, 1e-7), 0.1 s instead
            # of 2.2 s on a 12288 x 8034 RGB image.
            import cv2
            c = a[: h - h % k, : w - w % k]
            if c.ndim == 3 and c.strides[1] != c.shape[2] * c.itemsize:
                c = np.ascontiguousarray(c)                     # > 3 channels: pixels not packed
            a = cv2.resize(c, (c.shape[1] // k, c.shape[0] // k), interpolation=cv2.INTER_AREA)
        if a.ndim == 3:
            a = a.mean(axis=2)
        # catalog stars in the image footprint (HYG + Gaia)
        ra_lo, ra_hi = float(np.min(ora)), float(np.max(ora))
        if ra_hi - ra_lo > 180:
            r2 = (np.asarray(ora) + 180) % 360
            ra_lo, ra_hi = float(r2.min()) - 180, float(r2.max()) - 180
        dec_lo, dec_hi = float(np.min(odec)), float(np.max(odec))
        cra, cdec, cmag = self.data.catalog_box(ra_lo % 360, ra_hi % 360, dec_lo, dec_hi, 17.0)
        if len(cra) < 10:
            return None
        # match each detection with the nearest catalog star (radius: 3 image pixels or 4")
        cd = math.cos(math.radians((dec_lo + dec_hi) / 2))
        scale = abs(dec_hi - dec_lo) / max(h, w) * 3600.0 * max(h, w) / h
        tol = max(4.0, 3.0 * scale) / 3600.0
        cell = tol
        grid = {}
        cx = ((cra - ra_lo + 540) % 360 - 180) * cd
        for i, (u, v) in enumerate(zip(cx, cdec)):
            grid.setdefault((int(u // cell), int(v // cell)), []).append(i)

        def matched_mags(xs, ys):
            """Catalog magnitudes of the detections (working-image pixels) that match a star."""
            xs = (np.asarray(xs, dtype=np.float64) + 0.5) * k - 0.5
            ys = (np.asarray(ys, dtype=np.float64) + 0.5) * k - 0.5
            dra, ddec = sky(xs, ys)
            mags = []
            dx = ((dra - ra_lo + 540) % 360 - 180) * cd
            for u, v in zip(dx, ddec):
                best, bd = None, tol
                gi, gj = int(u // cell), int(v // cell)
                for a1 in (gi - 1, gi, gi + 1):
                    for b1 in (gj - 1, gj, gj + 1):
                        for i in grid.get((a1, b1), ()):
                            dd = math.hypot(cx[i] - u, cdec[i] - v)
                            if dd < bd:
                                best, bd = i, dd
                if best is not None:
                    mags.append(cmag[best])
            return mags

        def result(mags, n):
            if len(mags) >= 15:
                lim = float(np.percentile(mags, 98))
            else:                         # matching failed: equal-count estimate
                srt = np.sort(cmag)
                lim = float(srt[min(n, len(srt)) - 1])
            return round(min(max(lim, 3.0), 17.0), 2), int(n)

        xs = ys = None
        try:
            import sep
            data = np.ascontiguousarray(a, dtype=np.float32)
            bkg = sep.Background(data)
            sub = np.ascontiguousarray(data - bkg.back())
            rms = float(bkg.globalrms)
            ladder = list(self._DEPTH_LADDER) if want else list(self._DEPTH_LADDER[-1:])
            i = 0
            while True:
                sig, area = ladder[i]
                if progress is not None:
                    progress(sig)
                xs, ys = self._detect_stars(sep, sub, rms, thresh=sig, minarea=area)
                if i == len(ladder) - 1:
                    break                         # 4 sigma: measured below, as always
                nxt = i + 1
                if len(xs) >= 15:
                    mags = matched_mags(xs, ys)
                    if len(mags) >= 15:
                        reached = float(np.percentile(mags, 98))
                        if reached >= want:
                            self.log(f"Image depth: {reached:.2f} reached at {sig:g} sigma "
                                     f"({len(xs)} stars detected); the chart needs {want:.1f}, "
                                     "so the lower thresholds were skipped")
                            return result(mags, len(xs))
                        # the threshold that should reach want, at 0.75 mag per halving
                        need = sig * 10.0 ** (-(want - reached) / 2.5)
                        while nxt < len(ladder) - 1 and ladder[nxt][0] > need:
                            nxt += 1
                i = nxt
        except Exception:
            try:
                from scipy.ndimage import gaussian_filter, maximum_filter
                sm = gaussian_filter(a, 1.2)
                med = np.median(sm)
                mad = np.median(np.abs(sm - med)) * 1.4826 + 1e-12
                peaks = (sm == maximum_filter(sm, 7)) & (sm > med + 6.0 * mad)
                ys, xs = np.nonzero(peaks)
            except Exception:
                return None
        n = len(xs)
        if n < 15:
            self.log(f"Only {n} stars detected in the image: magnitude limit not measured.")
            return None
        return result(matched_mags(xs, ys), n)

    # One sep.extract call holds the GIL, and its cost grows faster than the
    # number of objects it finds: on a 12288 x 8034 drizzled IC 1805 master
    # (worked on at 2457 x 1606) one call at 4 sigma took 31 s for 29.5k
    # detections. A dense rung is detected tile by tile instead, as RGB Align
    # does: fixed tiles overlapping by _DETECT_PAD, each star kept by the tile
    # whose core holds its centroid. 9 s there, and the same limiting magnitude
    # (16.92; 99.8% of the detections the same). 512 px was the fastest with the
    # GUI process's 20M pixel stack, which every call pays ~0.23 s to allocate.
    # (The depth ladder above rarely needs to go down that far.)
    _DETECT_ONE_CALL_MAX_ABOVE = 100_000      # pixels over threshold (as RGB Align)
    _DETECT_TILE = 512
    _DETECT_PAD = 32

    @classmethod
    def _detect_stars(cls, sep, sub, rms, thresh=4.0, minarea=4):
        """(x, y) of the sources in the background-subtracted sub, deblending
        overflows (flag 4) left out."""
        from setiastro.saspro.sep_tiled import ensure_pixstack, extract_small_first

        def keep(objs, dx=0.0, dy=0.0, own=None):
            ok = (objs["flag"] & 4) == 0
            if own is not None:
                ok &= own
            return objs["x"][ok] + dx, objs["y"][ok] + dy

        if int(np.count_nonzero(sub > thresh * rms)) <= cls._DETECT_ONE_CALL_MAX_ABOVE:
            objs = extract_small_first(sep, sub, thresh, err=rms, minarea=minarea)
            return keep(objs) if len(objs) else (np.empty(0), np.empty(0))
        H, W = sub.shape
        T, P = cls._DETECT_TILE, cls._DETECT_PAD
        ensure_pixstack(sep, (T + 2 * P) ** 2)          # only ever raises it (see sep_tiled)
        xs, ys, failed, tiles = [], [], 0, 0
        for y0 in range(0, H, T):
            for x0 in range(0, W, T):
                y1, x1 = min(y0 + T, H), min(x0 + T, W)
                py0, px0 = max(0, y0 - P), max(0, x0 - P)
                tile = np.ascontiguousarray(sub[py0:min(H, y1 + P), px0:min(W, x1 + P)])
                tiles += 1
                try:
                    objs = sep.extract(tile, thresh, err=rms, minarea=minarea)
                except Exception:
                    failed += 1
                    continue
                if len(objs) == 0:
                    continue
                ox, oy = objs["x"] + px0, objs["y"] + py0
                own = ((ox >= (x0 - 0.5 if x0 else -np.inf)) & (ox < (x1 - 0.5 if x1 < W else np.inf))
                       & (oy >= (y0 - 0.5 if y0 else -np.inf)) & (oy < (y1 - 0.5 if y1 < H else np.inf)))
                x, y = keep(objs, px0, py0, own)
                xs.append(x)
                ys.append(y)
        if failed == tiles:
            raise RuntimeError("SEP failed on every tile")
        if not xs:
            return np.empty(0), np.empty(0)
        return np.concatenate(xs), np.concatenate(ys)


    def preview(self, keep_view=False):
        if hasattr(self, "_auto_timer"):
            self._auto_timer.stop()
        p = self._get_params()
        if p is None or not self._ensure_data():
            return False
        self.params = p
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            t0 = time.time()
            q = ChartParams(**{**asdict(p), "text_as_paths": True})
            r = ChartRenderer(q, self.data, self.log)
            pic = QPicture()
            painter = QPainter(pic)
            try:
                painter.scale(_ChartView.K, _ChartView.K)
                r.render(painter)
            finally:
                painter.end()
            self.renderer = r
            self._pic = pic
            self.view.set_picture(pic, r.pw, r.ph, keep_view=keep_view)
            i = r.info
            if i.get("bprp_pending"):
                self._start_bprp(i["bprp_pending"])
            faint = self.tr(", faintest {0:.2f}").format(i['faintest']) if i.get("faintest") is not None else ""
            self.chart_label.setText(self.tr("{0} stars (magnitude ≤ {1:.1f}{2}), "
                                             "{3} deep-sky objects").format(i['stars'], i['star_mag'], faint, i['dsos']))
            gaia_txt = ""
            if i.get("gaia"):
                n_xp = i.get("gaia_xp", i.get("gaia_colored", 0))
                n_on = i.get("gaia_colored", 0) - n_xp
                gaia_txt = (self.tr("\nGaia: {0} stars, {1} colored from the local XP spectra").format(i['gaia'], n_xp)
                            + (self.tr(", {0} from the Gaia archive (BP−RP)").format(n_on) if n_on > 0 else "")
                            + (self.tr(" — downloading colours...") if self._bprp_busy else ""))
                if not i.get("gaia_colored") and ChartData.xp_dir() is None and p.colored_stars \
                        and not p.black_white:
                    gaia_txt += self.tr(" (XP library not installed)")
            if not p.star_mag_auto:
                auto_txt = ""
            elif p.image_mag and p.outline and p.image_mag <= i['star_mag'] + 0.05:
                auto_txt = self.tr(" (measured on the image: {0} stars detected)").format(p.image_stars)
            else:
                auto_txt = self.tr(" (automatic, {0:g} stars/cm²)").format(p.star_density)
            if i.get("gaia_capped"):
                gaia_txt += self.tr("\nWide field: Gaia stars shown to G = {0}").format(GAIA_CACHE_MAG)
            k = p.dpi() / 25.4
            x0, y0, x1, y1 = r.frame
            arcsec_px = 3600.0 / (i['mm_per_deg'] * k)
            self.lb_info.setText(
                self.tr("Field {0:.4g}° × {1:.4g}°, 1° = {2:.3g} mm, {3:.2f}″/px").format(
                    i['fov_w'], i['fov_h'], i['mm_per_deg'], arcsec_px) + "\n"
                + self.tr("Page {0:.0f} × {1:.0f} mm ({2} × {3} px), map {4} × {5} px").format(
                    r.pw, r.ph, int(round(r.pw * k)), int(round(r.ph * k)),
                    int(round((x1 - x0) * k)), int(round((y1 - y0) * k))) + "\n"
                + self.tr("Stars to magnitude {0:.1f}{1}, deep-sky objects to {2:.1f}{3}").format(
                    i['star_mag'], auto_txt, i['dso_mag'],
                    self.tr(" (automatic)") if p.dso_mag_auto else "")
                + gaia_txt)
            if p.star_mag_auto:
                self._loading = True
                self.sp_smag.setValue(round(i['star_mag'], 1))
                if p.dso_mag_auto:
                    self.sp_dmag.setValue(round(i['dso_mag'], 1))
                self._loading = False
            self.log(f"Chart: {i['stars']} stars, {i['dsos']} deep-sky objects ({time.time() - t0:.2f} s)")
            if not getattr(self, "_restoring", False):
                self._history_add(p)
            self._schedule_save()
            return True
        except Exception as e:
            import traceback
            self.log(traceback.format_exc())
            QApplication.restoreOverrideCursor()
            QMessageBox.critical(self, self.tr("Sky Chart"), self.tr("Could not generate the chart:\n\n{0}").format(e))
            return False
        finally:
            QApplication.restoreOverrideCursor()

    def _start_bprp(self, want):
        """Fetch the missing Gaia colours in the background; repaint when they arrive."""
        if self._bprp_busy or not want:
            return
        self._bprp_busy = True
        import threading

        data = self.data
        relay = _bprp_relay()

        def job():
            try:
                n = data.fetch_bprp(dict(want))
                relay.done.emit(n, "")
            except Exception as e:
                relay.done.emit(-1, str(e))

        threading.Thread(target=job, daemon=True).start()

    def _on_bprp_done(self, n, err):
        self._bprp_busy = False
        if getattr(self, "_closed", False):
            return
        if n < 0:
            self.log(f"Online Gaia colours not available: {err}")
            return
        self.log(f"Gaia archive: colours for {n} stars downloaded")
        if n > 0:
            was = getattr(self, "_restoring", False)
            self._restoring = True                   # same chart: no new history entry
            try:
                self.preview(keep_view=True)
            finally:
                self._restoring = was

    # ---- labels edited by hand -------------------------------------------------
    def _label_mode_toggled(self, on):
        self.view.set_label_mode(on)
        if on:
            self.status.setText(self.tr("Edit labels: drag a label to move it; right-click it for its "
                                        "text, leader line or to hide it."))

    def _labels_changed(self):
        self.btn_reset_labels.setEnabled(bool(self.params.label_edits))
        self.preview(keep_view=True)

    def _label_moved(self, b, dx, dy):
        ed = self.params.label_edits.setdefault(b["key"], {})
        ed["dx"] = float(b["lx"] - b["x"] + dx)
        ed["dy"] = float(b["ly"] - b["y"] + dy)
        if b.get("can_lead") and "leader" not in ed:
            ed["leader"] = bool(b.get("leader"))      # keeps the line it had
        self._labels_changed()

    def _label_menu(self, b, gpos):
        edits = self.params.label_edits
        m = QMenu(self)
        if b is not None:
            key = b["key"]
            # the line the user asked for (it shows once the label is apart from the object)
            lead_on = bool(edits.get(key, {}).get("leader", b.get("leader")))
            a_txt = m.addAction(self.tr("Edit text..."))
            a_lead = None
            if b.get("can_lead"):
                a_lead = m.addAction(self.tr("Leader line"))
                a_lead.setCheckable(True)
                a_lead.setChecked(lead_on)
            a_hide = m.addAction(self.tr("Hide label"))
            a_reset = m.addAction(self.tr("Reset this label"))
            a_reset.setEnabled(key in edits)
            m.addSeparator()
        hidden = list(getattr(self.renderer, "label_hidden", []) or [])
        sub = m.addMenu(self.tr("Show hidden label"))
        sub.setEnabled(bool(hidden))
        shows = {sub.addAction(txt or key): key for key, txt in hidden}
        a_all = m.addAction(self.tr("Reset all labels"))
        a_all.setEnabled(bool(edits))
        act = m.exec(gpos)
        if act is None:
            return
        if act in shows:
            ed = edits.get(shows[act], {})
            ed.pop("hide", None)
            if not ed:
                edits.pop(shows[act], None)
        elif act is a_all:
            edits.clear()
        elif b is not None and act is a_txt:
            txt, ok = QInputDialog.getText(self, self.tr("Label text"),
                                           self.tr("Text (empty: the automatic one):"), text=b["text"])
            if not ok:
                return
            ed = edits.setdefault(b["key"], {})
            txt = txt.strip()
            if txt and txt != b["auto_text"]:
                ed["text"] = txt
            else:
                ed.pop("text", None)
        elif b is not None and act is a_lead:
            edits.setdefault(b["key"], {})["leader"] = not lead_on
        elif b is not None and act is a_hide:
            edits.setdefault(b["key"], {})["hide"] = True
        elif b is not None and act is a_reset:
            edits.pop(b["key"], None)
        else:
            return
        for k in [k for k, v in edits.items() if not v]:
            edits.pop(k)
        self._labels_changed()

    def _reset_labels(self):
        self.params.label_edits = {}
        self._labels_changed()

    def _on_mouse(self, x_mm, y_mm):
        r = self.renderer
        if r is None:
            return
        x0, y0, x1, y1 = r.frame
        if not (x0 <= x_mm <= x1 and y0 <= y_mm <= y1):
            self.status.setText(f"x: {x_mm:.1f} mm   y: {y_mm:.1f} mm")
            return
        ra, dec = r.proj.inverse(np.array([x_mm]), np.array([y_mm]))
        if ra[0] != ra[0] or dec[0] != dec[0]:
            return
        zoom = self.view.transform().m11() * _ChartView.K / ((self.view.logicalDpiX() or 96) / 25.4)
        self.status.setText(self.tr("Zoom: {0:.2f}   x: {1:.1f} mm   y: {2:.1f} mm      "
                                    "α: {3}   δ: {4}").format(zoom, x_mm, y_mm,
                                                          fmt_ra(float(ra[0]), 1), fmt_dec(float(dec[0]), 0)))

    def _ask_file(self, ext, current, base):
        if current:
            return current
        last = getattr(self, "_last_dir", str(Path.home()))
        fn, _ = QFileDialog.getSaveFileName(self, self.tr("Sky Chart: {0} file").format(ext.upper()),
                                            str(Path(last) / f"{base}.{ext}"), f"{ext.upper()} files (*.{ext})")
        if fn and not fn.lower().endswith("." + ext):
            fn += "." + ext
        if fn:
            self._last_dir = str(Path(fn).parent)
        return fn

    # ---- atlas ------------------------------------------------------------
    def _atlas_changed(self):
        self.lb_atlas.setText("")
        self._schedule_save()

    def make_atlas(self):
        """Write the atlas of the chosen region as one multi-page PDF."""
        p = self._get_params()
        if p is None or not self._ensure_data():
            return
        self.params = p
        try:
            _over, pages, name, _ol = atlas_layout(p, self.data, p.atlas_region, p.atlas_fov,
                                                   p.atlas_overlap / 100.0, self.log)
        except Exception as e:
            QMessageBox.warning(self, self.tr("Sky Chart"), self.tr("No atlas for this region:\n\n{0}").format(e))
            return
        n = len(pages)
        if n > 60:
            ans = QMessageBox.question(
                self, self.tr("Sky Chart"),
                self.tr("The atlas of {0} needs {1} pages at this field. Make it anyway?").format(name, n))
            if ans != QMessageBox.StandardButton.Yes:
                return
        base = re.sub(r"[^\w\-]+", "_", f"{p.title or name} atlas").strip("_") or "atlas"
        fn = self._ask_file("pdf", "", base)
        if not fn:
            return
        from PyQt6.QtWidgets import QProgressDialog
        dlg = QProgressDialog(self.tr("Drawing the atlas of {0}...").format(name), self.tr("Cancel"), 0, n + 1, self)
        dlg.setWindowModality(Qt.WindowModality.WindowModal)
        dlg.setMinimumDuration(0)
        dlg.setValue(0)

        def progress(i, total):
            dlg.setMaximum(total + 1)
            dlg.setValue(i + 1)
            dlg.setLabelText(self.tr("Drawing the atlas of {0}: page {1} of {2}").format(name, min(i + 1, total), total))
            QApplication.processEvents()
            return not dlg.wasCanceled()

        try:
            n = render_atlas_pdf(p, self.data, fn, p.atlas_region, p.atlas_fov, p.atlas_overlap / 100.0,
                                 self.log, progress)
        except Exception as e:
            import traceback
            self.log(traceback.format_exc())
            QMessageBox.critical(self, self.tr("Sky Chart"), self.tr("Could not write the atlas:\n\n{0}").format(e))
            return
        finally:
            dlg.close()
        self.lb_atlas.setText(self.tr("{0} pages + index").format(n))
        self.status.setText(self.tr("Atlas written: {0}").format(fn))
        self.log(f"Atlas written: {fn} ({n} pages and the index)")
        self._save_settings()

    def run(self):
        p = self._get_params()
        if p is None or not self._ensure_data():
            return
        self.params = p
        if not (p.out_svg or p.out_pdf or p.out_png or p.out_image):
            point_at(self.gb_svg, self.tr("Tick at least one output here (SVG, PDF, PNG file or "
                                          "Image), then click Create Outputs again."))
            return
        base = re.sub(r"[^\w\-]+", "_", (p.title or self.data.constellation_at(p.ra, p.dec))).strip("_") or "chart"
        done = []
        try:
            jobs = []
            if p.out_svg:
                fn = self._ask_file("svg", p.svg_path, base)
                if fn:
                    jobs.append(("svg", fn))
            if p.out_pdf:
                fn = self._ask_file("pdf", p.pdf_path, base)
                if fn:
                    jobs.append(("pdf", fn))
            if p.out_png:
                fn = self._ask_file("png", p.png_path, base)
                if fn:
                    jobs.append(("png", fn))
            if p.out_image:
                jobs.append(("image", None))
            QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
            prog = self._progress(len(jobs) + 1)
            try:
                if jobs and p.online_colors and p.colored_stars and not p.black_white:
                    prog.step(self.tr("Completing the star colours from the Gaia archive…"))
                    try:                      # complete the colour cache before writing
                        ChartRenderer(p, self.data, self.log, wait_online=True)._select_stars()
                    except Exception as e:
                        self.log(f"Online Gaia colours not available: {e}")
                steps = {"svg": self.tr("Writing the SVG chart…"), "pdf": self.tr("Writing the PDF chart…"),
                         "png": self.tr("Rendering the PNG chart…"), "image": self.tr("Rendering the chart as a new image…")}
                for kind, fn in jobs:
                    prog.step(steps[kind])
                    if kind == "svg":
                        render_svg(p, self.data, fn, self.log)
                    elif kind == "pdf":
                        render_pdf(p, self.data, fn, self.log)
                    elif kind == "png":
                        img, _r = render_image(p, self.data, p.dpi(), self.log)
                        if not img.save(fn):
                            raise RuntimeError(f"Could not write {fn}")
                    else:
                        if self.ctx is None:
                            raise RuntimeError("No SASpro context available for the image output.")
                        img, _r = render_image(p, self.data, p.dpi(), self.log)
                        arr = qimage_to_array(img)
                        ident = re.sub(r"[^\w\-]+", "_", p.image_id).strip("_") or base
                        meta = {"is_mono": False}
                        hdr = wcs_obj = None
                        try:
                            from astropy.wcs import WCS
                            hdr = chart_wcs_header(_r, p.dpi() / 25.4, arr.shape[1], arr.shape[0])
                            wcs_obj = WCS(hdr)
                            meta.update({"original_header": hdr.copy(), "wcs_header": hdr,
                                         "is_solved": True, "plate_solve_source": "Sky Chart"})
                        except Exception as e:
                            self.log(f"Chart WCS not attached: {e}")
                        doc = self.ctx.open_new_document(arr, metadata=meta, name=ident)
                        if hdr is not None and doc is not None and hasattr(doc, "set_wcs"):
                            try:
                                doc.set_wcs(hdr, source="Sky Chart", wcs_obj=wcs_obj)
                            except Exception as e:
                                self.log(f"Chart WCS not attached: {e}")
                        fn = (f"new image '{ident}' ({arr.shape[1]} x {arr.shape[0]} px"
                              f"{', astrometric solution attached' if hdr is not None else ''}"
                              f"{', on the reference image grid' if _r._match is not None else ''})")
                    done.append(fn)
                    self.log(f"Chart written: {fn}")
            finally:
                prog.close()
                QApplication.restoreOverrideCursor()
            if done:
                self.status.setText(self.tr("Chart written: {0}").format("; ".join(done)))
            self._save_settings()
            self.preview(keep_view=True)
        except Exception as e:
            import traceback
            self.log(traceback.format_exc())
            QMessageBox.critical(self, self.tr("Sky Chart"), self.tr("Could not write the chart:\n\n{0}").format(e))

    # ---- lifetime ---------------------------------------------------------
    def shutdown(self):
        """Called by the host when it closes: stop timers, save the settings, and
        stop listening for an online-colour fetch that may still be running."""
        if getattr(self, "_closed", False):
            return
        for t in ("_save_timer", "_auto_timer"):
            try:
                getattr(self, t).stop()
            except Exception:
                pass
        try:
            _bprp_relay().done.disconnect(self._on_bprp_done)
        except Exception:
            pass
        self._save_settings()
        self._closed = True


class OverlayLayersDialog(QDialog):
    """Which sky-chart layers an overlay draws: Finder Chart over a survey
    image, or an image view's WCS overlay over the photograph.

    Optional: `title` and `note` for the caller's wording; `defaults`, what the
    Defaults button restores (OVERLAY_DEFAULTS otherwise); `options`, a dict
    with any of "dso_mag" (0 = automatic), "text_scale", "graphics_scale" --
    when given, those are editable too and options() returns them, with
    `option_defaults` restored by Defaults."""

    def __init__(self, layers: dict, parent=None, *, title: str | None = None,
                 note: str | None = None, defaults: dict | None = None,
                 options: dict | None = None, option_defaults: dict | None = None):
        super().__init__(parent)
        self.setWindowTitle(title or self.tr("Sky Chart Overlay Layers"))
        defaults = dict(OVERLAY_DEFAULTS if defaults is None else defaults)
        v = QVBoxLayout(self)
        lbl = QLabel(note or self.tr("Drawn over the survey image. The photograph already shows the stars, "
                                     "nebulae and Milky Way, so those are labelled, never painted."))
        lbl.setWordWrap(True)
        v.addWidget(lbl)
        names = {k: (QCoreApplication.translate("SkychartEngine", n),
                     QCoreApplication.translate("SkychartEngine", d)) for k, n, d, _on in LAYERS}
        self._checks = {}
        grid = QGridLayout()
        for i, key in enumerate(OVERLAY_LAYERS):
            n, d = names.get(key, (key, ""))
            cb = QCheckBox(n)
            cb.setToolTip(d)
            cb.setChecked(bool(layers.get(key, defaults.get(key, False))))
            self._checks[key] = cb
            grid.addWidget(cb, i // 2, i % 2)
        v.addLayout(grid)

        self._opts = {}
        self._opt_defaults = dict(option_defaults or {})
        if options is not None:
            from PyQt6.QtWidgets import QDoubleSpinBox, QFormLayout
            form = QFormLayout()
            if "dso_mag" in options:
                sp = QDoubleSpinBox()
                sp.setRange(0.0, 20.0); sp.setDecimals(1); sp.setSingleStep(0.5)
                sp.setSpecialValueText(self.tr("Auto"))
                sp.setToolTip(self.tr("Faintest deep-sky object drawn. Auto follows the field of view."))
                sp.setValue(float(options["dso_mag"]))
                self._opts["dso_mag"] = sp
                form.addRow(self.tr("Faintest deep-sky object, mag ≤"), sp)
            for key, label, tip in (
                    ("text_scale", self.tr("Label size"),
                     self.tr("Size of names and labels on screen; they stay this size while you zoom.")),
                    ("graphics_scale", self.tr("Line weight"),
                     self.tr("Thickness of constellation lines, borders and object outlines."))):
                if key in options:
                    sp = QDoubleSpinBox()
                    sp.setRange(0.5, 4.0); sp.setDecimals(1); sp.setSingleStep(0.1)
                    sp.setSuffix(" ×")
                    sp.setToolTip(tip)
                    sp.setValue(float(options[key]))
                    self._opts[key] = sp
                    form.addRow(label, sp)
            v.addLayout(form)

        row = QHBoxLayout()
        for txt, on in ((self.tr("All"), True), (self.tr("None"), False)):
            b = QPushButton(txt)
            b.clicked.connect(lambda _=False, val=on: [c.setChecked(val) for c in self._checks.values()])
            row.addWidget(b)
        b = QPushButton(self.tr("Defaults"))

        def _defaults():
            for k, c in self._checks.items():
                c.setChecked(bool(defaults.get(k, False)))
            for k, sp in self._opts.items():
                if k in self._opt_defaults:
                    sp.setValue(float(self._opt_defaults[k]))
        b.clicked.connect(_defaults)
        row.addWidget(b)
        row.addStretch(1)
        v.addLayout(row)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        v.addWidget(bb)

    def layers(self) -> dict:
        return {k: cb.isChecked() for k, cb in self._checks.items()}

    def options(self) -> dict:
        return {k: float(sp.value()) for k, sp in self._opts.items()}
