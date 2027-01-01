# src/setiastro/saspro/planet_maps_dialog.py
# Copyright (c) Franklin Marek / SetiAstro (www.setiastro.com). GPLv3.
"""Planetary Ephemeris and Maps: where a planet is and which way it faces, and
what can be done with finished planet images once that is known: derotate
several stacks or filters to one instant, unroll them into maps, measure
positions, follow drifting features and write a report."""
from __future__ import annotations

import datetime as _dt
import math
import os
import traceback

import numpy as np
from PyQt6.QtCore import QElapsedTimer, QPointF, QSettings, Qt, QTimer
from PyQt6.QtGui import QColor, QImage, QPainter, QPen
from PyQt6.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QGroupBox, QHeaderView,
    QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem, QMessageBox, QPlainTextEdit, QProgressBar,
    QPushButton, QTabWidget, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget,
)

from setiastro.saspro import planet_geometry as G
from setiastro.saspro import planet_images as I
from setiastro.saspro import planet_report as R
from setiastro.saspro.help_support import make_help_button
from setiastro.saspro.planet_canvas import (
    GRID, MARK, Mapper, PlanetCanvas, display_rgb8, label, paint_grid, paint_outline, to_qimage,
)
from setiastro.saspro.planet_maps_ui import (
    CHANNELS, KEYS, EphemerisTab, Job, Table, _tr, add_row, body_name, channel_name, column, dspin, fit_error_text,
    get_time, grid_combo, image_channel, image_planet, image_time, ispin, lat_text, name_grid, note, position_text,
    save_rows, set_time, spin_name, split, system_name, time_edit,
)
from setiastro.saspro.widgets.action_prompt import style_action_button
from setiastro.saspro.widgets.collapsible_section import CollapsibleSection
from setiastro.saspro.widgets.factory_reset import make_reset_button, restore_controls, snapshot_controls
from setiastro.saspro.widgets.preview_zoom import PreviewZoomBar

_S = "planet_maps/"
_FILE_TYPES = "*.fit *.fits *.fts *.fz *.xisf *.tif *.tiff *.png *.jpg *.jpeg *.webp *.jxl"


class Item:
    """One image of the set."""

    def __init__(self, image, name, utc, src, channel, path=""):
        self.image, self.name, self.utc, self.src = image, name, utc, src
        self.channel, self.path = channel, path
        self.use = True
        self.mirror = False
        self.pi: I.PlanetImage | None = None
        self.state = ""                       # "", "auto", "hand"
        self.error = ""
        self.meta = {}

    @property
    def ready(self):
        return self.pi is not None and self.pi.frame is not None


def _header_text(meta, *keys) -> str:
    from setiastro.saspro.lunar_solver import _header_get
    for k in ("original_header", "fits_header", "header"):
        h = (meta or {}).get(k)
        if h is None:
            continue
        for key in keys:
            v = _header_get(h, key)
            if v not in (None, ""):
                return str(v).strip()
    return ""


# ---------------------------------------------------------------------------
# Images tab
# ---------------------------------------------------------------------------

class ImagesTab(QWidget):
    def __init__(self, dlg):
        super().__init__()
        self.d = dlg
        sc, left = column()
        r = QHBoxLayout()
        self.btn_open = QPushButton(_tr("Add Open Images…"))
        self.btn_open.setToolTip(_tr("Choose from the images open in SetiAstro Suite Pro"))
        self.btn_files = QPushButton(_tr("Add Files…"))
        style_action_button(self.btn_open, "recommended")
        r.addWidget(self.btn_open)
        r.addWidget(self.btn_files)
        r.addStretch(1)
        left.addLayout(r)
        self.tree = QTreeWidget()
        self.tree.setHeaderLabels([_tr("Image"), _tr("Time (UTC)"), _tr("Filter"), _tr("Outline")])
        self.tree.setRootIsDecorated(False)
        self.tree.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.tree.setMinimumHeight(190)
        h = self.tree.header()
        h.setStretchLastSection(False)
        h.setMinimumSectionSize(40)
        h.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        h.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.tree.setToolTip(_tr("Finished images of one planet. Untick an image to leave it out of derotation, "
                                 "maps and movies."))
        left.addWidget(self.tree, 1)
        r = QHBoxLayout()
        self.btn_remove = QPushButton(_tr("Remove"))
        self.btn_all = QPushButton(_tr("Find All Outlines"))
        self.btn_all.setToolTip(_tr("Find the planet in every image again, except where you placed the outline by hand"))
        r.addWidget(self.btn_remove)
        r.addWidget(self.btn_all)
        r.addStretch(1)
        left.addLayout(r)
        self.chk_same = QCheckBox(_tr("All from the same camera and telescope"))
        self.chk_same.setChecked(True)
        self.chk_same.setToolTip(_tr("The images share one scale and one orientation, so they can check each other. "
                                     "Turning or mirroring one image then turns or mirrors them all. Turn it off for "
                                     "images from different setups."))
        left.addWidget(self.chk_same)
        self.lbl_note = note()
        left.addWidget(self.lbl_note)

        self.box = QGroupBox(_tr("Selected image"))
        f = QFormLayout(self.box)
        self.edit = time_edit()
        self.edit.setToolTip(_tr("When it was taken, in UTC: the middle of the capture. Jupiter turns 0.6° a minute, so "
                                 "a minute matters."))
        add_row(f, _tr("Time (UTC):"), self.edit)
        self.lbl_src = note()
        f.addRow(self.lbl_src)
        self.cmb_ch = QComboBox()
        for c in CHANNELS[1:]:
            self.cmb_ch.addItem(c, c)
        self.cmb_ch.setToolTip(_tr("The filter of a mono image. R, G and B images become one colour picture when "
                                   "derotated."))
        add_row(f, _tr("Filter:"), self.cmb_ch)
        self.chk_mirror = QCheckBox(_tr("Mirror image of the sky"))
        self.chk_mirror.setToolTip(_tr("Tick it when the image was taken through an odd number of mirrors (a star "
                                       "diagonal, for example) and never flipped. Mars is checked for you."))
        f.addRow(self.chk_mirror)
        left.addWidget(self.box)

        self.gb = QGroupBox(_tr("Outline"))
        v = QVBoxLayout(self.gb)
        r = QHBoxLayout()
        self.btn_one = QPushButton(_tr("Find Outline"))
        self.btn_flip = QPushButton(_tr("Turn North Around"))
        self.btn_flip.setToolTip(_tr("Swap the north and south ends. One image of Jupiter or Saturn can look the same "
                                     "both ways; two images half an hour apart settle it."))
        r.addWidget(self.btn_one)
        r.addWidget(self.btn_flip)
        r.addStretch(1)
        v.addLayout(r)
        f = QFormLayout()
        self.sp_x = dspin(-1e5, 1e5, 2, 0.25, 0, " px")
        self.sp_y = dspin(-1e5, 1e5, 2, 0.25, 0, " px")
        self.sp_r = dspin(3, 1e5, 2, 0.25, 50, " px", _tr("Half the planet's width along its equator"))
        self.sp_n = dspin(-180, 180, 2, 0.25, 0, "°", _tr("Direction of the planet's north pole, clockwise from up"))
        self.sp_n.setWrapping(True)
        add_row(f, _tr("Centre, across:"), self.sp_x)
        add_row(f, _tr("Centre, down:"), self.sp_y)
        add_row(f, _tr("Radius:"), self.sp_r)
        add_row(f, _tr("North:"), self.sp_n)
        v.addLayout(f)
        self.btn_sky = QPushButton(_tr("North From the Sky"))
        self.btn_sky.setToolTip(_tr("For an image with the sky's north up: sets the planet's north from the ephemeris"))
        v.addWidget(self.btn_sky, 0, Qt.AlignmentFlag.AlignLeft)
        v.addWidget(note(_tr("By hand: drag the disk to move the outline, the dot on its edge to resize it, and the dot "
                             "beyond the north pole to turn it.")))
        left.addWidget(self.gb)

        self.canvas = PlanetCanvas(_tr("Add finished images of a planet: open images, files, or drag an image's tab here. "
                                       "Each needs the time it was taken."))
        self.canvas.painter = self._paint
        self.canvas.setToolTip(_tr("Wheel: zoom. Drag beside the planet: pan. Double-click: fit."))
        right = QWidget()
        rv = QVBoxLayout(right)
        rv.setContentsMargins(0, 0, 0, 0)
        rv.addWidget(self.canvas, 1)
        bar = QHBoxLayout()
        bar.addWidget(dlg.zoom_bar(self, self.canvas))
        self.chk_lines = QCheckBox(_tr("Show outline"))
        self.chk_lines.setChecked(True)
        bar.addWidget(self.chk_lines)
        self.cmb_grid = grid_combo()
        bar.addWidget(self.cmb_grid)
        self.lbl_hover = note(" ")
        bar.addWidget(self.lbl_hover, 1)
        rv.addLayout(bar)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(split(sc, right, (400, 800)))

        self._filling = False
        self._outline = None
        self._busy = (self.btn_open, self.btn_files, self.btn_remove, self.btn_all, self.box, self.gb, self.chk_same)
        self.btn_open.clicked.connect(self._pick_open)
        self.btn_files.clicked.connect(self._pick_files)
        self.btn_remove.clicked.connect(self._remove)
        self.btn_all.clicked.connect(lambda: self.find([i for i, it in enumerate(self.d.items) if it.state != "hand"]))
        self.btn_one.clicked.connect(lambda: self.find([self.d.items.index(it) for it in self._selected()]))
        self.btn_flip.clicked.connect(self._flip)
        self.btn_sky.clicked.connect(self._north_from_sky)
        self.tree.currentItemChanged.connect(lambda *_a: self._selected_one())
        self.tree.itemChanged.connect(self._ticked)
        self.edit.editingFinished.connect(self._time_edited)
        self.cmb_ch.activated.connect(self._channel_edited)
        self.chk_mirror.clicked.connect(self._mirror_edited)
        for s in (self.sp_x, self.sp_y, self.sp_r, self.sp_n):
            s.valueChanged.connect(self._numbers_edited)
        self.chk_lines.toggled.connect(lambda _on: self.canvas.update())
        self.cmb_grid.currentIndexChanged.connect(lambda _i: (self._regrid(), self.canvas.update()))
        self.canvas.adjusted.connect(self._dragged)
        self.canvas.hovered.connect(self._hover)
        self.canvas.left_area.connect(lambda: self.lbl_hover.setText(" "))
        self.show_current()

    # ---- adding ----
    def _pick_open(self):
        docs = self.d.open_docs()
        if not docs:
            self.d.say(_tr("No images are open. Use Add Files, or open them first."))
            return
        dlg = QDialog(self)
        dlg.setWindowTitle(_tr("Add Open Images"))
        v = QVBoxLayout(dlg)
        v.addWidget(QLabel(_tr("Images to add:")))
        lst = QListWidget()
        have = {id(it.meta.get("_doc")) for it in self.d.items}
        for title, doc in docs:
            w = QListWidgetItem(title)
            w.setFlags(w.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            meta = getattr(doc, "metadata", None) or {}
            fit = id(doc) not in have and image_time(meta, meta.get("file_path") or "", title)[0] is not None
            w.setCheckState(Qt.CheckState.Checked if fit else Qt.CheckState.Unchecked)
            lst.addItem(w)
        v.addWidget(lst, 1)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        bb.button(QDialogButtonBox.StandardButton.Ok).setText(_tr("Add"))
        bb.accepted.connect(dlg.accept)
        bb.rejected.connect(dlg.reject)
        v.addWidget(bb)
        dlg.resize(460, 360)
        ok = dlg.exec() == QDialog.DialogCode.Accepted
        chosen = [docs[i] for i in range(lst.count()) if lst.item(i).checkState() == Qt.CheckState.Checked]
        dlg.deleteLater()
        if ok and chosen:
            self.add([(getattr(d, "image", None), getattr(d, "metadata", None) or {}, t, d) for t, d in chosen])

    def _pick_files(self):
        s = QSettings()
        paths, _f = QFileDialog.getOpenFileNames(self, _tr("Add planet images"), s.value(_S + "folder", "", type=str),
                                                 _tr("Images ({0})").format(_FILE_TYPES))
        if not paths:
            return
        s.setValue(_S + "folder", os.path.dirname(paths[0]))
        self.add_files(paths)

    def add_files(self, paths):
        from setiastro.saspro.legacy.image_manager import load_image

        def work(progress, cancelled):
            out = []
            for i, p in enumerate(paths):
                if cancelled():
                    raise I.Cancelled()
                try:
                    r = load_image(p, return_metadata=True)
                    img, hdr = r[0], r[1]
                    meta = dict(r[4]) if len(r) > 4 and isinstance(r[4], dict) else {}
                except Exception as e:
                    print(f"[Planet maps] {p}: {e}")
                    img, hdr, meta = None, None, {}
                if hdr is not None:
                    meta.setdefault("original_header", hdr)
                meta.setdefault("file_path", p)
                out.append((None if img is None else np.asarray(img), meta, os.path.basename(p), None))
                progress((i + 1) / len(paths))
            return out

        self.d.start(work, self.add, _tr("Opening images…"), self._busy)

    def drop(self, dv):
        self.d.tabs.setCurrentWidget(self)
        meta = getattr(dv.doc, "metadata", None) or {}
        self.d.when_free(lambda: self.add([(dv.image, meta, dv.title, dv.doc)]))

    @staticmethod
    def _pixels(img):
        """A float copy, grey or RGB"""
        a = np.array(img, dtype=np.float32, copy=True)
        if a.ndim == 3:
            a = a[..., 0].copy() if a.shape[2] < 3 else a[..., :3].copy()
        if np.asarray(img).dtype.kind in "ui":
            a /= float(np.iinfo(np.asarray(img).dtype).max)
        return np.nan_to_num(a)

    def _again(self, img, doc) -> bool:
        """An open image that is already in the list, sent again (sharpened since, for
        example): it gets the new pixels and keeps its outline."""
        for it in self.d.items:
            if doc is not None and it.meta.get("_doc") is doc and it.pi is not None:
                a = self._pixels(img)
                if a.shape != it.image.shape:
                    return False
                it.image = it.pi.image = a
                self._shown = None
                self.refill(it)
                self.d.images_changed()
                return True
        return False

    def add(self, found: list):
        """found: [(image, metadata, name, document or None)]"""
        new, bad = [], []
        for img, meta, name, doc in found:
            if img is None or np.ndim(img) not in (2, 3):
                bad.append(name)
                continue
            path = str(meta.get("file_path") or "")
            a = self._pixels(img)
            t, src = image_time(meta, path, name)
            it = Item(a, name, t, src, image_channel(a, meta, name, path), path)
            it.meta = dict(meta)
            it.meta["_doc"] = doc
            if not self.d.items:
                k = image_planet(meta, name, path)
                if k and k != self.d.key:
                    self.d.set_planet(k)
            self.d.items.append(it)
            new.append(it)
        if bad:
            self.d.say(_tr("Could not open: {0}").format(", ".join(bad)))
        if not new:
            return
        self.d.make_views(new)
        self.refill(new[0])
        self.d.ephemeris.follow(next((it for it in new if it.utc is not None), None), True)
        idx = [self.d.items.index(it) for it in new if it.pi is not None]
        if idx:
            self.find(idx)
        elif len(new) > 0:
            self.lbl_note.setText(_tr("Enter the time each image was taken, then find the outlines."))

    def _remove(self):
        for it in self._selected():
            self.d.items.remove(it)
        self.refill()
        self.d.ephemeris.follow(self.current())
        self.d.images_changed()

    # ---- the list ----
    def _selected(self):
        sel = [self.d.items[self.tree.indexOfTopLevelItem(w)] for w in self.tree.selectedItems()]
        cur = self.current()
        return sel or ([cur] if cur else [])

    def current(self):
        i = self.tree.indexOfTopLevelItem(self.tree.currentItem()) if self.tree.currentItem() else -1
        return self.d.items[i] if 0 <= i < len(self.d.items) else None

    def refill(self, select=None):
        select = select or self.current()
        self._filling = True
        self.tree.clear()
        for it in self.d.items:
            w = QTreeWidgetItem(["", "", "", ""])
            w.setFlags(w.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            self.tree.addTopLevelItem(w)
            self._row(it, w)
        self._filling = False
        if self.d.items:
            i = self.d.items.index(select) if select in self.d.items else 0
            self.tree.setCurrentItem(self.tree.topLevelItem(i))
        self.show_current()

    def _row(self, it, w=None):
        w = w or self.tree.topLevelItem(self.d.items.index(it))
        was, self._filling = self._filling, True
        w.setCheckState(0, Qt.CheckState.Checked if it.use else Qt.CheckState.Unchecked)
        w.setText(0, it.name)
        w.setToolTip(0, it.path or it.name)
        w.setText(1, it.utc.strftime("%Y-%m-%d %H:%M:%S") if it.utc else _tr("no time"))
        w.setText(2, channel_name(it.channel))
        w.setText(3, {"auto": _tr("found"), "hand": _tr("by hand")}.get(it.state, "") if it.ready else
                  (_tr("not found") if it.error else "–"))
        w.setToolTip(3, it.error)
        self._filling = was

    def _ticked(self, w, _c):
        if self._filling:
            return
        i = self.tree.indexOfTopLevelItem(w)
        on = w.checkState(0) == Qt.CheckState.Checked
        if 0 <= i < len(self.d.items) and self.d.items[i].use != on:
            self.d.items[i].use = on
            self.d.images_changed()

    def _selected_one(self):
        self.show_current()
        if not self._filling:
            self.d.ephemeris.follow(self.current())

    def show_current(self):
        it = self.current()
        self._filling = True
        try:
            for w in (self.box, self.gb, self.btn_remove):
                w.setEnabled(it is not None and self.d.job is None)
            self.btn_all.setEnabled(bool(self.d.items) and self.d.job is None)
            if it is None:
                self.canvas.frame = None
                self._outline = None
                self.canvas.set_picture(None)
                self.lbl_src.setText("")
                self._shown = None
                return
            if it.utc is not None:
                set_time(self.edit, it.utc)
            self.lbl_src.setText(it.src)
            self.cmb_ch.setCurrentIndex(self.cmb_ch.findData(it.channel))
            self.cmb_ch.setEnabled(it.image.ndim == 2)
            self.chk_mirror.setChecked(it.mirror)
            same = getattr(self, "_shown", None)
            if same is not it:
                keep = same is not None and same.image.shape[:2] == it.image.shape[:2]
                self.canvas.set_picture(to_qimage(display_rgb8(it.image)), keep_view=keep)
                self._shown = it
                if it.ready and not keep:
                    self._look(it)
            self._frame_to_controls(it)
        finally:
            self._filling = False

    _shown = None

    def _look(self, it):
        f = it.pi.frame
        self.canvas.look_at(f.cx, f.cy, f.r * (5.6 if it.pi.view.body.rings else 3.1))

    def _frame_to_controls(self, it):
        on = it.pi is not None
        self.btn_one.setEnabled(on)
        self.btn_sky.setEnabled(on)
        self.btn_flip.setEnabled(it.ready)
        for s in (self.sp_x, self.sp_y, self.sp_r, self.sp_n):
            s.setEnabled(on)
        if it.ready:
            f = it.pi.frame
            for s, v in ((self.sp_x, f.cx), (self.sp_y, f.cy), (self.sp_r, f.r), (self.sp_n, f.north)):
                s.blockSignals(True)
                s.setValue(v)
                s.blockSignals(False)
            self.canvas.frame = f.copy()
            self._outline = I.outline(it.pi.view, f)
        else:
            self.canvas.frame = None
            self._outline = None
        self._regrid()
        self.canvas.update()

    def _regrid(self):
        it = self.current()
        self._grid = I.grid(it.pi.view, it.pi.frame, self.cmb_grid.currentData(), G.BODIES[self.d.key].systems[0]) \
            if it is not None and it.ready else ([], [])

    _grid = ([], [])

    def _paint(self, p, m):
        if self._outline is not None and self.cmb_grid.currentData():
            paint_grid(p, m, *self._grid, self.canvas.frame)
        if self._outline is not None and self.chk_lines.isChecked():
            paint_outline(p, m, self._outline, handles=self.canvas.frame)

    def _hover(self, x, y):
        it = self.current()
        pos = I.position_at(it.pi.view, it.pi.frame, x, y) if it is not None and it.ready else None
        self.lbl_hover.setText(" " if pos is None else position_text(self.d.key, pos))

    # ---- edits ----
    def _time_edited(self):
        it = self.current()
        if it is None or self._filling:
            return
        t = get_time(self.edit)
        if it.utc is not None and abs((t - it.utc).total_seconds()) < 1.0:
            return
        first = it.pi is None
        it.utc, it.src = t, _tr("Entered by you")
        self.lbl_src.setText(it.src)
        self.d.make_views([it])
        self._row(it)
        self.d.ephemeris.follow(it, first)
        if first:
            self.find([self.d.items.index(it)])
        else:
            self._frame_to_controls(it)
            self.d.images_changed()

    def _channel_edited(self, _i):
        for it in self._selected():
            if it.image.ndim == 2:
                it.channel = self.cmb_ch.currentData()
                if it.pi is not None:
                    it.pi.channel = it.channel
                self._row(it)
        self.d.images_changed()

    def _peers(self):
        """What a turn or a mirror applies to."""
        return list(self.d.items) if self.chk_same.isChecked() else self._selected()

    def _mirror_edited(self, on):
        its = self._peers()
        for it in its:
            it.mirror = bool(on)
            if it.ready:
                it.pi.frame = it.pi.frame.copy(mirror=it.mirror)
        self.find([self.d.items.index(it) for it in its if it.pi is not None and it.state != "hand"], keep_mirror=True)
        self.show_current()

    def _flip(self):
        its = [it for it in self._peers() if it.ready]
        for it in its:
            it.pi.frame = it.pi.frame.copy(north=(it.pi.frame.north + 360.0) % 360.0 - 180.0)
        # the planet's shaded edge is now on the other side: settle the outlines again
        self._settle([it for it in its if it.state != "hand"])

    def _settle(self, its):
        def work(progress, cancelled):
            out = []
            for i, it in enumerate(its):
                if cancelled():
                    raise I.Cancelled()
                try:
                    out.append((it, I.fit_disk(it.image, it.pi.view, start=it.pi.frame, mirror=it.pi.frame.mirror,
                                               north_hint=it.pi.frame.north)))
                except I.FitError:
                    pass                      # the turned outline stays as it is
                progress((i + 1) / len(its))
            return out

        def done(res):
            for it, (f, info) in res:
                it.pi.frame, it.pi.k, it.pi.north_sigma = f, info["k"], info["north_sigma"]
            self.show_current()
            self.d.images_changed()

        if its:
            self.d.start(work, done, _tr("Fitting outlines…"), self._busy)
        else:
            self.show_current()
            self.d.images_changed()

    def _north_from_sky(self):
        for it in self._selected():
            if it.pi is None:
                continue
            pa = it.pi.view.pole_pa
            n = (pa if it.mirror else -pa)
            n = (n + 180.0) % 360.0 - 180.0
            if it.pi.frame is None:
                h, w = it.image.shape[:2]
                it.pi.frame = G.DiskFrame((w - 1) / 2, (h - 1) / 2, min(h, w) / 4, n, it.mirror)
                it.state = "hand"
            it.pi.frame = it.pi.frame.copy(north=n)
            self._row(it)
        self.show_current()
        self.d.images_changed()

    def _numbers_edited(self, _v):
        it = self.current()
        if self._filling or it is None or it.pi is None:
            return
        self._by_hand(it, G.DiskFrame(self.sp_x.value(), self.sp_y.value(), self.sp_r.value(), self.sp_n.value(),
                                      it.mirror), True)

    def _dragged(self, frame, finished):
        it = self.current()
        if it is None or it.pi is None:
            return
        n = (frame.north + 180.0) % 360.0 - 180.0
        self._by_hand(it, frame.copy(north=n), finished)

    def _by_hand(self, it, frame, finished):
        it.pi.frame = frame
        it.state, it.error = "hand", ""
        self._frame_to_controls(it)
        if finished:
            self._row(it)
            self.d.images_changed()

    # ---- finding ----
    def find(self, idx, keep_mirror=False):
        idx = [i for i in idx if self.d.items[i].pi is not None]
        if not idx:
            return
        items = [it for it in self.d.items if it.pi is not None]
        pos = {id(it): j for j, it in enumerate(items)}
        only = [pos[id(self.d.items[i])] for i in idx]
        # work on copies: the window keeps the old outlines until the new ones are ready
        pis = [I.PlanetImage(it.image, it.pi.view, None if j in only else it.pi.frame, it.channel, it.name, it.pi.k)
               for j, it in enumerate(items)]
        sun = self.d.key == "sun"
        hints = [it.pi.frame.north if it.ready else (-it.pi.view.pole_pa if sun else 0.0) for it in items]
        mir = [it.mirror for it in items]
        same = self.chk_same.isChecked()
        work = lambda progress, cancelled: I.find_disks(pis, mirrors=mir, hints=hints, only=only, same_camera=same,
                                                        progress=progress, cancel=cancelled, fixed_mirror=keep_mirror)

        def done(res):
            for j in only:
                it, p = items[j], pis[j]
                if it not in self.d.items or it.pi is None:
                    continue
                e = res["errors"].get(j)
                if e is not None or p.frame is None:
                    it.error = fit_error_text(e) if e is not None else ""
                else:
                    it.pi.frame, it.pi.k, it.pi.north_sigma = p.frame, p.k, p.north_sigma
                    it.mirror, it.state, it.error = p.frame.mirror, "auto", ""
                self._row(it)
            cur = self.current()
            self.show_current()
            if cur in items and cur.ready and items.index(cur) in only:
                self._look(cur)
            self.lbl_note.setText(self._report(res, [items[j] for j in only]))
            self.d.images_changed()

        self.d.start(work, done, _tr("Finding the planet…"), self._busy)

    def _report(self, res, its) -> str:
        ok = [it for it in its if it.ready and not it.error]
        every = [it for it in self.d.items if it.ready and not it.error]      # the list, not only this search
        t = [_tr("Outlines found: {0} of {1}.").format(len(every), len(self.d.items))]
        errs = sorted({it.error for it in its if it.error})
        t += errs
        if res["surface"] is not None:
            t.append(_tr("North was set by matching the surface with a map of Mars."))
            if res["mirrored"]:
                t.append(_tr("The image is a mirror image of the sky."))
        elif ok and self.d.key == "sun":
            t.append(_tr("North was set from the ephemeris, for an image with the sky's north up. Check it."))
        elif res["flipped"]:
            t.append(_tr("The planet turns the right way in these images with north where it is marked now."))
        elif ok and self.d.key in ("jupiter", "saturn") and len(self.d.ready()) < 2:
            t.append(_tr("One image can't tell north from south. If they are swapped, press Turn North Around."))
        elif ok and self.d.key not in ("jupiter", "saturn") and max(it.pi.north_sigma for it in ok) > 3:
            t.append(_tr("The outline alone hardly shows where north is on this planet. Check it, or use North From the "
                         "Sky."))
        return " ".join(t)


# ---------------------------------------------------------------------------
# Derotate tab
# ---------------------------------------------------------------------------

class DerotateTab(QWidget):
    def __init__(self, dlg):
        super().__init__()
        self.d = dlg
        self.results = []                     # [(channel, image, number)]
        self.info = None
        sc, left = column()
        self.lbl_set = note()
        left.addWidget(self.lbl_set)
        gb = QGroupBox(_tr("Turn every image to"))
        f = QFormLayout(gb)
        self.cmb_when = QComboBox()
        for t, k in ((_tr("The middle of the set"), "mid"), (_tr("The first image"), "first"),
                     (_tr("The last image"), "last"), (_tr("Another time"), "other")):
            self.cmb_when.addItem(t, k)
        f.addRow(self.cmb_when)
        self.edit = time_edit()
        add_row(f, _tr("Time (UTC):"), self.edit)
        self.cmb_spin = QComboBox()
        self.cmb_spin.setToolTip(_tr("How the planet is turned. The clouds of Jupiter and Saturn move faster near the "
                                     "equator, so each latitude is turned at its own rate unless you choose a system."))
        add_row(f, _tr("Rotation:"), self.cmb_spin)
        left.addWidget(gb)

        gb = QGroupBox(_tr("Result"))
        v = QVBoxLayout(gb)
        self.cmb_make = QComboBox()
        for t, k in ((_tr("Colour from R, G and B when all three are there"), "auto"),
                     (_tr("One image for each filter"), "channels"), (_tr("Everything into one mono image"), "all")):
            self.cmb_make.addItem(t, k)
        self.cmb_make.setToolTip(_tr("With an L image as well, it gives the colour picture its brightness"))
        self.cmb_make.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        v.addWidget(self.cmb_make)
        self.chk_up = QCheckBox(_tr("Planet's north up"))
        self.chk_up.setChecked(True)
        v.addWidget(self.chk_up)
        self.chk_unmirror = QCheckBox(_tr("Undo a mirror image"))
        self.chk_unmirror.setChecked(True)
        v.addWidget(self.chk_unmirror)
        self.btn_go = QPushButton(_tr("Derotate"))
        style_action_button(self.btn_go, "recommended")
        self.btn_new = QPushButton(_tr("Create Image"))
        self.btn_new.setToolTip(_tr("Open the result as a new image, with its time in the name and the header"))
        r = QHBoxLayout()
        r.addWidget(self.btn_go)
        r.addWidget(self.btn_new)
        r.addStretch(1)
        v.addLayout(r)
        left.addWidget(gb)

        gb = QGroupBox(_tr("Rotation movie"))
        f = QFormLayout(gb)
        self.chk_between = QCheckBox(_tr("Fill in between the images"))
        self.chk_between.setChecked(True)
        self.chk_between.setToolTip(_tr("Every frame is made from the two images around it, each turned to that moment, so "
                                        "the planet turns evenly. Off: the recorded images one after another."))
        f.addRow(self.chk_between)
        self.sp_frames = ispin(2, 2000, 10, 60)
        self.sp_fps = ispin(1, 60, 1, 15)
        add_row(f, _tr("Frames:"), self.sp_frames)
        add_row(f, _tr("Frames per second:"), self.sp_fps)
        self.chk_back = QCheckBox(_tr("Forward and back"))
        self.chk_back.setChecked(True)
        f.addRow(self.chk_back)
        self.chk_stamp = QCheckBox(_tr("Write the time in the corner"))
        self.chk_stamp.setChecked(True)
        f.addRow(self.chk_stamp)
        self.btn_movie = QPushButton(_tr("Save Movie…"))
        f.addRow(self.btn_movie)
        left.addWidget(gb)
        left.addStretch(1)

        self.canvas = PlanetCanvas(_tr("The derotated image appears here."))
        right = QWidget()
        rv = QVBoxLayout(right)
        rv.setContentsMargins(0, 0, 0, 0)
        rv.addWidget(self.canvas, 1)
        bar = QHBoxLayout()
        bar.addWidget(dlg.zoom_bar(self, self.canvas))
        self.cmb_show = QComboBox()
        self.cmb_show.setMinimumContentsLength(18)
        self.cmb_show.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        bar.addWidget(self.cmb_show)
        self.lbl_res = note()
        bar.addWidget(self.lbl_res, 1)
        rv.addLayout(bar)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(split(sc, right))

        self._busy = (self.btn_go, self.btn_new, self.btn_movie)
        self.btn_go.clicked.connect(lambda: self.run())
        self.btn_new.clicked.connect(self._create)
        self.btn_movie.clicked.connect(self._movie)
        self.cmb_show.activated.connect(lambda _i: self._show())
        self.cmb_when.currentIndexChanged.connect(lambda _i: self._when_changed())
        for s in (self.cmb_spin.currentIndexChanged, self.cmb_make.currentIndexChanged, self.chk_up.toggled,
                  self.chk_unmirror.toggled, self.edit.dateTimeChanged):
            s.connect(lambda *_a: self._stale())

    def planet_changed(self):
        self.cmb_spin.blockSignals(True)
        self.cmb_spin.clear()
        for s in G.BODIES[self.d.key].spins:
            self.cmb_spin.addItem(spin_name(self.d.key, s), s)
        self.cmb_spin.blockSignals(False)
        self.cmb_spin.setEnabled(self.cmb_spin.count() > 1)

    def images_changed(self):
        pi = self.d.chosen()
        if not pi:
            self.lbl_set.setText(_tr("Add images in the Images tab first. Two or more images of the same planet can be "
                                     "turned to one moment and combined."))
        else:
            t = [p.utc for p in pi]
            sp = (max(t) - min(t)).total_seconds() / 60.0
            rate = abs(float(G.spin_rate(self.d.key, G.BODIES[self.d.key].spins[-1], 0.0)))
            g = I.by_channel(pi)
            if len(pi) > 1:
                span = (_tr("{0} minutes").format("%.0f" % sp) if sp < 600 else _tr("{0} hours").format("%.0f" % (sp / 60))
                        if sp < 4320 else _tr("{0} days").format("%.0f" % (sp / 1440)))
                x = _tr("{0} images over {1}; the planet turned {2}° between the first and the last.").format(
                    len(pi), span, "%.0f" % (rate * sp / 1440.0))
            else:
                x = _tr("One image. Add more of the same planet to combine them.")
            self.lbl_set.setText(x + "  " + ", ".join("%s: %d" % (channel_name(c), len(x)) for c, x in g.items()))
        for b in (self.btn_go, self.btn_new, self.btn_movie):
            b.setEnabled(bool(pi) and self.d.job is None)
        self.btn_movie.setEnabled(len(pi) > 1 and self.d.job is None)
        self._when_changed()

    def _when_changed(self):
        k = self.cmb_when.currentData()
        pi = self.d.chosen()
        self.edit.setEnabled(k == "other")
        if pi and k != "other":
            t = [p.utc for p in pi]
            a, b = min(t), max(t)
            self.edit.blockSignals(True)
            set_time(self.edit, {"mid": a + (b - a) / 2, "first": a, "last": b}[k])
            self.edit.blockSignals(False)
        self._stale()

    def _stale(self):
        self._fresh = False
        if self.results:
            self.lbl_res.setText(_tr("Settings changed. Press Derotate to update."))

    _fresh = False

    def _setup(self, pi):
        """(reference index, output frame, shape)"""
        when = get_time(self.edit)
        ref = min(range(len(pi)), key=lambda i: (abs((pi[i].utc - when).total_seconds()), i))
        f = pi[ref].frame
        H, W = pi[ref].image.shape[:2]
        v = G.planet_view(self.d.key, when, self.d.site())
        r = f.r / pi[ref].view.diam_eq * v.diam_eq
        mir = f.mirror and not self.chk_unmirror.isChecked()
        if self.chk_up.isChecked():
            return ref, when, G.DiskFrame((W - 1) / 2.0, (H - 1) / 2.0, r, 0.0, mir), (H, W)
        n = f.north if mir == f.mirror else -f.north
        return ref, when, G.DiskFrame(f.cx if mir == f.mirror else W - 1 - f.cx, f.cy, r, n, mir), (H, W)

    def run(self, then=None):
        pi = self.d.chosen()
        if not pi:
            return
        _ref, when, frame, shape = self._setup(pi)
        spin, color, site = self.cmb_spin.currentData(), self.cmb_make.currentData(), self.d.site()
        pi = [I.PlanetImage(p.image, p.view, p.frame.copy(), p.channel, p.name, p.k) for p in pi]

        def work(progress, cancelled):
            return I.derotate_set(pi, when, frame, shape, site=site, spin=spin, color=color, progress=progress,
                                  cancel=cancelled)

        def done(res):
            self.results = res
            self.info = dict(when=when, frame=frame, n=len(pi), images=pi, spin=spin)
            self._fresh = True
            self.cmb_show.clear()
            for c, _a, n in res:
                self.cmb_show.addItem(_tr("{0}, images: {1}").format("LRGB" if c == "LRGB" else channel_name(c), n))
            self._show()
            self.lbl_res.setText(_tr("Turned to {0} UTC.").format(when.strftime("%Y-%m-%d %H:%M:%S")))
            self.d.measure.images_changed("result")
            if then is not None:
                then()

        self.d.start(work, done, _tr("Derotating…"), self._busy)

    def _show(self):
        i = self.cmb_show.currentIndex()
        if 0 <= i < len(self.results):
            self.canvas.set_picture(to_qimage(display_rgb8(self.results[i][1])), keep_view=True)

    def result_image(self):
        """The shown result as a PlanetImage, for measuring and the report."""
        i = self.cmb_show.currentIndex()
        if not (0 <= i < len(self.results)) or self.info is None:
            return None
        c, a, _n = self.results[i]
        v = G.planet_view(self.d.key, self.info["when"], self.d.site())
        k = float(np.median([p.k for p in self.info["images"]]))
        return I.PlanetImage(a, v, self.info["frame"], "RGB" if a.ndim == 3 else c, _tr("Derotated image"), k)

    def _create(self):
        if not self._fresh or not self.results:
            self.run(self._create)
            return
        for c, a, n in self.results:
            ok = self.d.new_image(a, self.info["when"], self.info["images"], c if len(self.results) > 1 else "",
                                  "derotated", ["Derotated from %d images to %s UTC, rotation: %s" % (
                                      n, self.info["when"].strftime("%Y-%m-%d %H:%M:%S"), self.info["spin"] or "solid")])
            if not ok:
                return
        self.d.say(_tr("New images opened: {0}").format(len(self.results)))

    def _movie(self):
        pi = self.d.chosen()
        if len(pi) < 2:
            return
        a, b = I.movie_span(I.movie_groups(pi))
        if (b - a).total_seconds() < 1:
            QMessageBox.information(self, self.d.windowTitle(), _tr("A movie needs two images taken at different times."))
            return
        base = "%s_%s.mp4" % (G.BODIES[self.d.key].name, min(p.utc for p in pi).strftime("%Y-%m-%d"))
        path, _f = QFileDialog.getSaveFileName(
            self, _tr("Save Movie"), os.path.join(QSettings().value(_S + "folder", "", type=str), base),
            _tr("MP4 movie (*.mp4)") + ";;" + _tr("GIF animation (*.gif)"))
        if not path:
            return
        if not os.path.splitext(path)[1]:
            path += ".gif" if "gif" in _f.lower() else ".mp4"
        _ref, _w, frame, shape = self._setup(pi)
        # one camera scale, whatever the time: the planet keeps its size
        args = dict(spin=self.cmb_spin.currentData(), site=self.d.site(), between=self.chk_between.isChecked())
        frames, fps = self.sp_frames.value(), self.sp_fps.value()
        back, stamp = self.chk_back.isChecked(), self.chk_stamp.isChecked()
        pi = [I.PlanetImage(p.image, p.view, p.frame.copy(), p.channel, p.name, p.k) for p in pi]

        def work(progress, cancelled):
            return write_movie(path, I.make_movie(pi, frame, shape, frames, progress=progress, cancel=cancelled, **args),
                               fps, back, stamp)

        self.d.start(work, lambda p: self.d.say(_tr("Movie saved: {0}").format(p)), _tr("Making the movie…"), self._busy)


def write_movie(path, pictures, fps, back=True, stamp=True) -> str:
    """Write (time, picture) pairs as MP4 or GIF. Pictures in 8 bits are used
    as they are, others get one brightness scale. -> the file written"""
    import cv2
    import itertools

    def frames():
        top = None
        for t, a in pictures:
            if top is None and a.dtype != np.uint8:
                v = a[a > 0]
                top = float(np.percentile(v, 99.9)) if v.size else 1.0
            u = a if a.dtype == np.uint8 else np.rint(np.clip(a / top, 0, 1) * 255).astype(np.uint8)
            if u.ndim == 2:
                u = np.repeat(u[..., None], 3, 2)
            u = np.ascontiguousarray(u[: u.shape[0] // 2 * 2, : u.shape[1] // 2 * 2])
            if stamp:
                s = max(0.35, u.shape[0] / 900.0)
                cv2.putText(u, t.strftime("%Y-%m-%d %H:%M UT"), (int(14 * s) + 2, u.shape[0] - int(14 * s) - 2),
                            cv2.FONT_HERSHEY_SIMPLEX, s, (205, 205, 205), max(1, int(round(1.4 * s))), cv2.LINE_AA)
            yield u

    gif = path.lower().endswith(".gif")
    seq = frames()
    if gif or back:                           # otherwise each picture goes to the file as it is made
        seq = list(seq)
        if back and len(seq) > 2:
            seq = seq + seq[-2:0:-1]
    if gif:
        from PIL import Image
        pal = Image.fromarray(np.vstack(seq[:: max(1, len(seq) // 4)][:4])).quantize(255)
        fr = [Image.fromarray(u).quantize(palette=pal, dither=Image.Dither.FLOYDSTEINBERG) for u in seq]
        fr[0].save(path, save_all=True, append_images=fr[1:], duration=int(round(1000.0 / fps)), loop=0, optimize=False)
        return path
    from setiastro.saspro.flythrough import _open_video_writer_portable
    seq = iter(seq)
    first = next(seq)
    h, w = first.shape[:2]
    wr, real, _nm = _open_video_writer_portable(path, (w, h), float(fps))
    if wr is None:
        raise OSError(_tr("No video encoder works on this computer. Save a GIF instead."))
    whole = False
    try:
        for u in itertools.chain([first], seq):
            if hasattr(wr, "append_data"):
                wr.append_data(u)
            else:
                wr.write(u[..., ::-1])
        whole = True
    finally:
        wr.close() if hasattr(wr, "append_data") else wr.release()
        if not whole:                         # cancelled: no half a movie
            try:
                os.remove(real)
            except OSError:
                pass
    return real


# ---------------------------------------------------------------------------
# Map tab
# ---------------------------------------------------------------------------

class MapTab(QWidget):
    def __init__(self, dlg):
        super().__init__()
        self.d = dlg
        self.map = None                       # (array, spec, channel, number, epoch)
        self._lines = ([], [])
        self._auto = QTimer(self)
        self._auto.setSingleShot(True)
        self._auto.setInterval(450)
        self._auto.timeout.connect(self.run)
        sc, left = column()
        self.lbl_set = note()
        left.addWidget(self.lbl_set)
        gb = QGroupBox(_tr("Map"))
        f = QFormLayout(gb)
        self.cmb_proj = QComboBox()
        names = {"cylindrical": _tr("Cylindrical (even degrees)"), "mercator": _tr("Mercator"),
                 "sinusoidal": _tr("Sinusoidal (equal area)"), "mollweide": _tr("Mollweide (equal area)"),
                 "hammer": _tr("Hammer (equal area)"), "globe": _tr("Globe, seen from far away"),
                 "north_polar": _tr("North pole"), "south_polar": _tr("South pole")}
        for p in I.PROJECTIONS:
            self.cmb_proj.addItem(names[p], p)
        add_row(f, _tr("Projection:"), self.cmb_proj)
        self.cmb_sys = QComboBox()
        add_row(f, _tr("Longitudes:"), self.cmb_sys)
        self.sp_lon = dspin(0, 359.9, 1, 10, 180, "°", _tr("The longitude in the middle of the map"))
        self.sp_lon.setWrapping(True)
        self.btn_mid = QPushButton(_tr("Middle of Images"))
        self.btn_mid.setToolTip(_tr("Put the longitude the images show best in the middle"))
        r = QHBoxLayout()
        r.addWidget(self.sp_lon)
        r.addWidget(self.btn_mid)
        f.addRow(_tr("Centre:"), r)
        self.sp_lat = dspin(-90, 90, 1, 5, 0, "°", _tr("The latitude in the middle of the globe"))
        add_row(f, _tr("Centre latitude:"), self.sp_lat)
        self.sp_edge = dspin(0, 80, 0, 5, 30, "°", _tr("The latitude at the edge of a polar map"))
        add_row(f, _tr("Edge latitude:"), self.sp_edge)
        self.cmb_lat = QComboBox()
        self.cmb_lat.addItem(_tr("Planetographic"), True)
        self.cmb_lat.addItem(_tr("Planetocentric"), False)
        self.cmb_lat.setToolTip(_tr("Planetographic latitudes are the ones observers use. Planetocentric latitudes are "
                                    "angles at the centre of the planet; on Jupiter they are up to 4° smaller."))
        add_row(f, _tr("Latitudes:"), self.cmb_lat)
        self.cmb_up = QComboBox()
        self.cmb_up.addItem(_tr("North up"), False)
        self.cmb_up.addItem(_tr("South up"), True)
        add_row(f, _tr("Orientation:"), self.cmb_up)
        self.sp_w = ispin(360, 8000, 120, 1440, " px")
        add_row(f, _tr("Width:"), self.sp_w)
        left.addWidget(gb)
        gb = QGroupBox(_tr("From the images"))
        v = QVBoxLayout(gb)
        self.chk_clouds = QCheckBox(_tr("Follow the clouds"))
        self.chk_clouds.setChecked(True)
        self.chk_clouds.setToolTip(_tr("Images from different times join up at every latitude: each one is placed where its "
                                       "clouds were at the middle of the set. Off: everything turns with the longitude "
                                       "system of the map."))
        self.chk_flat = QCheckBox(_tr("Remove the darkening toward the edge"))
        self.chk_flat.setChecked(True)
        v.addWidget(self.chk_clouds)
        v.addWidget(self.chk_flat)
        left.addWidget(gb)
        self.btn_go = QPushButton(_tr("Make Map"))
        style_action_button(self.btn_go, "recommended")
        self.btn_new = QPushButton(_tr("Create Image"))
        self.btn_new.setToolTip(_tr("Open the map as a new image, without the grid"))
        self.btn_fig = QPushButton(_tr("Save Figure…"))
        self.btn_fig.setToolTip(_tr("The map with its grid and labels on a white page, as PNG, PDF or SVG"))
        r = QHBoxLayout()
        for b in (self.btn_go, self.btn_new, self.btn_fig):
            r.addWidget(b)
        r.addStretch(1)
        left.addLayout(r)
        left.addStretch(1)

        self.canvas = PlanetCanvas(_tr("The map appears here."))
        self.canvas.margin = (44.0, 24.0)     # room for the numbers around the map
        self.canvas.painter = self._paint
        right = QWidget()
        rv = QVBoxLayout(right)
        rv.setContentsMargins(0, 0, 0, 0)
        rv.addWidget(self.canvas, 1)
        bar = QHBoxLayout()
        bar.addWidget(dlg.zoom_bar(self, self.canvas))
        self.cmb_grid = grid_combo()
        bar.addWidget(self.cmb_grid)
        self.lbl_hover = note(" ")
        bar.addWidget(self.lbl_hover, 1)
        rv.addLayout(bar)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(split(sc, right))

        self._busy = (self.btn_go, self.btn_new, self.btn_fig)
        self.btn_go.clicked.connect(lambda: self.run())
        self.btn_new.clicked.connect(self._create)
        self.btn_fig.clicked.connect(self._figure)
        self.btn_mid.clicked.connect(self._middle)
        self.cmb_grid.currentIndexChanged.connect(lambda _i: self._regrid())
        self.canvas.hovered.connect(self._hover)
        self.canvas.left_area.connect(lambda: self.lbl_hover.setText(" "))
        self.cmb_proj.currentIndexChanged.connect(lambda _i: self._projection())
        for s in (self.cmb_sys.currentIndexChanged, self.sp_lon.valueChanged, self.sp_lat.valueChanged,
                  self.sp_edge.valueChanged, self.cmb_lat.currentIndexChanged, self.cmb_up.currentIndexChanged,
                  self.sp_w.valueChanged, self.chk_clouds.toggled, self.chk_flat.toggled):
            s.connect(lambda *_a: self._changed())
        self._form = gb
        self._projection()

    def planet_changed(self):
        self.cmb_sys.blockSignals(True)
        self.cmb_sys.clear()
        for s in G.BODIES[self.d.key].systems:
            self.cmb_sys.addItem(system_name(self.d.key, s), s)
        self.cmb_sys.blockSignals(False)
        self.cmb_sys.setEnabled(self.cmb_sys.count() > 1)
        self.chk_clouds.setVisible(G.BODIES[self.d.key].spins[0] == "belts")
        self.chk_clouds.setText(_tr("Follow the sunspots") if self.d.key == "sun" else _tr("Follow the clouds"))
        self.map = None
        self.canvas.set_picture(None)

    def images_changed(self):
        pi = self.d.chosen()
        self.lbl_set.setText(_tr("Images in the map: {0}. Each one counts most where the planet faced it.").format(len(pi)) if pi else
                             _tr("Add images in the Images tab first. One is enough for a map of the side it shows; "
                                 "images from other hours fill in the rest."))
        for b in self._busy:
            b.setEnabled(bool(pi) and self.d.job is None)
        if pi and self.map is None:
            self._middle(quiet=True)
        if self.map is not None:
            self._changed()

    def _middle(self, _c=False, quiet=False):
        pi = self.d.chosen()
        if not pi:
            return
        a = np.radians([p.view.cm[self.cmb_sys.currentData() or ""] for p in pi])
        L = math.degrees(math.atan2(np.sin(a).sum(), np.cos(a).sum())) % 360.0
        self.sp_lon.blockSignals(quiet)
        self.sp_lon.setValue(round(L))
        self.sp_lon.blockSignals(False)

    def _projection(self):
        p = self.cmb_proj.currentData()
        self.sp_lat.setEnabled(p == "globe")
        self.sp_edge.setEnabled(p.endswith("polar"))
        self._changed()

    def _changed(self):
        if self.map is not None:              # a map is on show: keep it up to date
            self._auto.start()

    def spec(self) -> I.MapSpec:
        return I.MapSpec(projection=self.cmb_proj.currentData(), width=self.sp_w.value(), center_lon=self.sp_lon.value(),
                         center_lat=self.sp_lat.value(), polar_edge=self.sp_edge.value(),
                         graphic=bool(self.cmb_lat.currentData()), south_up=bool(self.cmb_up.currentData()),
                         system=self.cmb_sys.currentData() or "", east_positive=G.BODIES[self.d.key].east_positive)

    def run(self, then=None):
        pi = self.d.chosen()
        if not pi or self.d.closed:
            return
        if self.d.job is not None:            # still drawing the last one
            self._auto.start()
            return
        spec = self.spec()
        kw = dict(follow_clouds=self.chk_clouds.isChecked(), flatten=self.chk_flat.isChecked())
        t0 = min(p.utc for p in pi)
        epoch = t0 + _dt.timedelta(seconds=float(np.mean([(p.utc - t0).total_seconds() for p in pi])))
        pi = [I.PlanetImage(p.image, p.view, p.frame.copy(), p.channel, p.name, p.k) for p in pi]

        def work(progress, cancelled):
            return I.make_map_set(pi, spec, epoch=epoch, progress=progress, cancel=cancelled, **kw)

        def done(r):
            m, cov, ch, n = r
            self.map = (m, spec, ch, n, epoch, pi)
            self._regrid()
            self.canvas.set_picture(to_qimage(display_rgb8(m)), keep_view=True)
            self.d.say(_tr("Map made. Images used: {0} ({1}).").format(n, channel_name(ch)))
            if then is not None:
                then()

        self.d.start(work, done, _tr("Drawing the map…"), self._busy)

    def _regrid(self):
        if self.map is not None and self.cmb_grid.currentData():
            self._lines = I.graticule(self.map[1], G.BODIES[self.d.key], *map_steps(self.cmb_grid.currentData()))
        self.canvas.update()

    def _paint(self, p, m):
        if self.map is None or not self.cmb_grid.currentData():
            return
        spec = self.map[1]
        p.setPen(QPen(GRID, 1.0))
        for x, y in self._lines[0]:
            m.line(p, x, y)
        for x, y in I.rim(spec):
            m.line(p, x, y)
        for x, y, t, kind in self._lines[1]:
            dx, dy = I.label_side(spec, x, y, kind)
            q = m.point(x, y)
            far = 15 if spec.projection.endswith("polar") else 6
            label(p, QPointF(q.x() + far * dx, q.y() + (11 if far == 6 else far) * dy), t, QColor(225, 235, 250), 11,
                  "center" if far == 15 or not dx else "right" if dx < 0 else "left")

    def _hover(self, x, y):
        if self.map is None:
            return
        spec = self.map[1]
        lo, la = spec.inverse(x, y)
        if not np.isfinite(lo) or not np.isfinite(la):
            self.lbl_hover.setText(" ")
            return
        self.lbl_hover.setText(_tr("Longitude {0}   Latitude {1}").format(
            "%.1f°" % float(spec.lon(lo)), lat_text(la)))

    def _create(self):
        if self.map is None:
            self.run(self._create)
            return
        m, spec, ch, n, epoch, pi = self.map
        s = ("System %s" % spec.system) if spec.system else "planet longitudes"
        self.d.new_image(m, epoch, pi, "", "map", ["Map from %d images, %s projection, %s, %.1f deg in the middle" % (
            n, spec.projection, s, spec.center_lon)])

    def _figure(self):
        if self.map is None:
            self.run(self._figure)
            return
        m, spec, _ch, _n, epoch, _pi = self.map
        name = "%s_%s_map.png" % (G.BODIES[self.d.key].name, epoch.strftime("%Y-%m-%d-%H%M"))
        path, _f = QFileDialog.getSaveFileName(
            self, _tr("Save Figure"), os.path.join(QSettings().value(_S + "folder", "", type=str), name),
            "PNG (*.png);;PDF (*.pdf);;SVG (*.svg)")
        if not path:
            return
        if not os.path.splitext(path)[1]:
            path += ".png"
        try:
            save_map_figure(path, self.d.key, self.map, self.cmb_grid.currentData())
        except Exception as e:
            traceback.print_exc()
            QMessageBox.warning(self, self.d.windowTitle(), _tr("Could not save the figure: {0}").format(e))
            return
        self.d.say(_tr("Figure saved: {0}").format(path))


def map_title(key, mp) -> str:
    _m, spec, _ch, n, epoch, _pi = mp
    return "%s, %s UT, %d image%s" % (G.BODIES[key].name, epoch.strftime("%Y-%m-%d %H:%M"), n, "" if n == 1 else "s")


def map_size(spec) -> tuple:
    W, H = spec.size()
    return (9.0, max(3.2, 9.0 * H / W + 1.0)) if W > 1.3 * H else (7.0, 7.4)


def map_steps(step) -> tuple:
    """Degrees between the longitude and the latitude lines of a map, which is
    twice as wide as it is high."""
    return float(step), min(15.0, float(step))


def save_map_figure(path, key, mp, grid=30):
    """grid: degrees between the lines, 0 for none"""
    import matplotlib as mpl
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    with mpl.rc_context({"svg.fonttype": "none", "pdf.fonttype": 42}):
        fig = Figure(figsize=map_size(mp[1]), layout="constrained", facecolor="white")
        FigureCanvasAgg(fig)
        R.draw_map(fig, mp[0], mp[1], key, map_title(key, mp), None, *map_steps(grid or 30), grid=bool(grid))
        fig.savefig(path, dpi=300, facecolor="white", bbox_inches="tight")


# ---------------------------------------------------------------------------
# 3D Globe tab
# ---------------------------------------------------------------------------
class GlobeTab(QWidget):
    """The images wrapped around the planet, turned with the mouse. Drawn by
    planet_images.draw_globe at the size of the screen, so it stays sharp when
    zoomed; no OpenGL."""
    SCENE = 1000.0

    def __init__(self, dlg):
        super().__init__()
        self.d = dlg
        self.globe = None
        self._stale = True
        self._gen = 0                         # counts what made the globe out of date
        self._home = True                     # show the side that was photographed
        self._u8 = None
        self._lines = ([], [])
        self._pool = None
        self._auto = QTimer(self)             # the images changed: wrap them again
        self._auto.setSingleShot(True)
        self._auto.setInterval(350)
        self._auto.timeout.connect(self.run)
        self._soon = QTimer(self)             # one picture for a burst of changes
        self._soon.setSingleShot(True)
        self._soon.setInterval(0)
        self._soon.timeout.connect(self.draw)
        self._spin = QTimer(self)
        self._spin.setInterval(33)
        self._spin.timeout.connect(self._step)
        self._clock = QElapsedTimer()

        sc, left = column()
        self.lbl_set = note()
        left.addWidget(self.lbl_set)
        gb = QGroupBox(_tr("Side in View"))
        f = QFormLayout(gb)
        self.cmb_sys = QComboBox()
        add_row(f, _tr("Longitudes:"), self.cmb_sys)
        self.sp_lon = dspin(0, 359.9, 1, 5, 0, "°", _tr("The longitude in the middle of the globe"))
        self.sp_lon.setWrapping(True)
        self.sp_lat = dspin(-90, 90, 1, 5, 0, "°", _tr("The latitude in the middle of the globe"))
        add_row(f, _tr("Longitude:"), self.sp_lon)
        add_row(f, _tr("Latitude:"), self.sp_lat)
        self.btn_home = QPushButton(_tr("As Photographed"))
        self.btn_home.setToolTip(_tr("Turn the globe back to the side the images show, with the tilt it had then"))
        f.addRow(self.btn_home)
        left.addWidget(gb)
        gb = QGroupBox(_tr("Surface"))
        v = QVBoxLayout(gb)
        self.chk_clouds = QCheckBox(_tr("Follow the clouds"))
        self.chk_clouds.setChecked(True)
        self.chk_clouds.setToolTip(_tr("Images from different times join up at every latitude: each one is placed where its "
                                       "clouds were at the middle of the set. Off: everything turns with the longitude "
                                       "system of the map."))
        self.chk_shade = QCheckBox(_tr("Darken toward the edge"))
        self.chk_shade.setChecked(True)
        self.chk_shade.setToolTip(_tr("Shades the globe so that it looks round. Off: every part is equally bright."))
        v.addWidget(self.chk_clouds)
        v.addWidget(self.chk_shade)
        left.addWidget(gb)
        gb = QGroupBox(_tr("Rotation"))
        f = QFormLayout(gb)
        self.btn_spin = QPushButton(_tr("Turn the Globe"))
        self.btn_spin.setCheckable(True)
        self.sp_turn = ispin(4, 120, 2, 16, " s", _tr("How long one turn takes, here and in the movie"))
        f.addRow(self.btn_spin)
        add_row(f, _tr("One turn:"), self.sp_turn)
        left.addWidget(gb)
        self.btn_new = QPushButton(_tr("Create Image"))
        self.btn_new.setToolTip(_tr("Open this view of the globe as a new image, without the grid"))
        self.btn_movie = QPushButton(_tr("Save Movie…"))
        self.btn_movie.setToolTip(_tr("One full turn from this view, as MP4 or GIF. The grid is in it when it is shown here."))
        r = QHBoxLayout()
        r.addWidget(self.btn_new)
        r.addWidget(self.btn_movie)
        r.addStretch(1)
        left.addLayout(r)
        left.addStretch(1)

        self.canvas = PlanetCanvas(_tr("The globe appears here. Add images in the Images tab first."))
        self.canvas.turnable = True
        self.canvas.painter = self._paint
        self.canvas.setToolTip(_tr("Drag: turn the globe. Wheel: zoom. Middle button: move. Double-click: fit."))
        right = QWidget()
        rv = QVBoxLayout(right)
        rv.setContentsMargins(0, 0, 0, 0)
        rv.addWidget(self.canvas, 1)
        bar = QHBoxLayout()
        bar.addWidget(dlg.zoom_bar(self, self.canvas))
        self.cmb_grid = grid_combo()
        bar.addWidget(self.cmb_grid)
        self.lbl_hover = note(" ")
        bar.addWidget(self.lbl_hover, 1)
        rv.addLayout(bar)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(split(sc, right))

        self._busy = (self.btn_new, self.btn_movie)
        self.canvas.turned.connect(self._drag)
        self.canvas.zoomed.connect(lambda _s: self._soon.start())
        self.canvas.panned.connect(self._soon.start)
        self.canvas.hovered.connect(self._hover)
        self.canvas.left_area.connect(lambda: self.lbl_hover.setText(" "))
        for s in (self.chk_shade.toggled, self.cmb_grid.currentIndexChanged):
            s.connect(lambda *_a: self._soon.start())
        for s in (self.sp_lon, self.sp_lat):
            s.valueChanged.connect(lambda _v: self._typed())
        self.cmb_sys.currentIndexChanged.connect(lambda _i: self._system())
        self.chk_clouds.toggled.connect(lambda _on: self._outdated())
        self.btn_home.clicked.connect(self._go_home)
        self.btn_spin.toggled.connect(self._turning)
        self.btn_new.clicked.connect(self._create)
        self.btn_movie.clicked.connect(self._movie)

    # ---- contents ----
    def planet_changed(self):
        b = G.BODIES[self.d.key]
        self.cmb_sys.blockSignals(True)
        self.cmb_sys.clear()
        for s in b.systems:
            self.cmb_sys.addItem(system_name(self.d.key, s), s)
        self.cmb_sys.blockSignals(False)
        self.cmb_sys.setEnabled(self.cmb_sys.count() > 1)
        self.chk_clouds.setVisible(b.spins[0] == "belts")
        self.chk_clouds.setText(_tr("Follow the sunspots") if self.d.key == "sun" else _tr("Follow the clouds"))
        name_grid(self.cmb_grid, self.d.key, self.cmb_sys.currentData() or "")
        self._clear()

    def _clear(self):
        self.globe, self._home, self._stale = None, True, True
        self.btn_spin.setChecked(False)
        self.canvas.set_picture(None)

    def images_changed(self):
        pi = self.d.chosen()
        self.lbl_set.setText(_tr("Images on the globe: {0}. The side none of them shows stays dark.").format(len(pi)) if pi else
                             _tr("Add images in the Images tab first. One is enough for the side it shows; images from other "
                                 "hours fill in the rest."))
        for w in (self.btn_new, self.btn_movie, self.btn_home, self.btn_spin):
            w.setEnabled(bool(pi) and self.d.job is None)
        if not pi:
            self._clear()
        self._outdated()

    def _outdated(self):
        self._stale = True
        self._gen += 1
        if self.isVisible():
            self._auto.start()

    def showEvent(self, e):
        super().showEvent(e)
        if self._stale:
            self._auto.start(0)
        self._turning(self.btn_spin.isChecked())

    def hideEvent(self, e):
        self._spin.stop()
        super().hideEvent(e)

    def run(self, then=None):
        """Wrap the ticked images around the planet."""
        self._auto.setInterval(350)
        pi = self.d.chosen()
        if not pi or self.d.closed or not (self._stale or then):
            return
        if self.d.job is not None:            # busy with something else: as soon as it is done
            self._auto.start()
            return
        system, clouds = self.cmb_sys.currentData() or "", self.chk_clouds.isChecked()
        pi = [I.PlanetImage(p.image, p.view, p.frame.copy(), p.channel, p.name, p.k) for p in pi]
        gen = self._gen

        def work(progress, cancelled):
            return I.make_globe(pi, system, follow_clouds=clouds, progress=progress, cancel=cancelled)

        def done(gl):
            first = self.globe is None
            self.globe, self._stale = gl, gen != self._gen
            self.d.say(_tr("Globe made. Images used: {0} ({1}).").format(gl.number, channel_name(gl.channel)))
            if self._home:
                self._go_home()
            self.draw()
            if first:
                self.canvas.fit()
            if then is not None:
                then()

        self.d.start(work, done, _tr("Wrapping the images around the globe…"), self._busy)

    # ---- the view ----
    def _system(self):
        """Another longitude system: the same side of the planet stays in view."""
        name_grid(self.cmb_grid, self.d.key, self.cmb_sys.currentData() or "")
        if self.globe is not None and self.globe.system != (self.cmb_sys.currentData() or ""):
            cm = G.planet_view(self.d.key, self.globe.epoch).cm
            self._set_side(self.sp_lon.value() + cm[self.cmb_sys.currentData()] - cm[self.globe.system], self.sp_lat.value())
        self._outdated()

    def _set_side(self, lon, lat):
        for s, v in ((self.sp_lon, float(lon) % 360.0), (self.sp_lat, min(90.0, max(-90.0, float(lat))))):
            s.blockSignals(True)
            s.setValue(0.0 if s is self.sp_lon and round(v, 1) >= 360.0 else v)
            s.blockSignals(False)
        self._at = (float(lon) % 360.0, min(90.0, max(-90.0, float(lat))))
        self._soon.start()

    def _typed(self):
        self._home = False
        self._soon.start()

    _at = (0.0, 0.0)                          # the exact side; the boxes round it

    def side(self) -> tuple:
        lon, lat = self.sp_lon.value(), self.sp_lat.value()
        a = abs((self._at[0] - lon + 180.0) % 360.0 - 180.0)
        return self._at if a <= 0.051 and abs(self._at[1] - lat) <= 0.051 else (lon, lat)

    def _go_home(self, _c=False):
        if self.globe is None:
            return
        self._home = True
        im = self.globe.images
        z = np.mean(np.exp(1j * np.radians([p.view.cm[self.globe.system] for p in im])))
        if abs(z) < 0.3:                      # from all around: no middle
            z = np.exp(1j * math.radians(im[0].view.cm[self.globe.system]))
        self._set_side(math.degrees(np.angle(z)), float(np.mean([p.view.sub_lat_g for p in im])))

    def _view(self, lon=None) -> I.GlobeView:
        lo, la = self.side()
        return I.GlobeView(self.globe.body, self.globe.system, lo if lon is None else lon, la)

    def _frame(self, size=None) -> G.DiskFrame:
        """The globe in a square of `size`, with room for the rings."""
        n = self.SCENE if size is None else float(size)
        return G.DiskFrame((n - 1) / 2.0, (n - 1) / 2.0, 0.43 * n / (G.RING_OUT if self.globe.ring is not None else 1.0))

    def _drag(self, dx, dy):
        if self.globe is None:
            return
        k = math.degrees(1.0 / max(1.0, self._frame().r * self.canvas.scale()))
        lo, la = self.side()
        s = 1.0 if self.globe.body.east_positive else -1.0
        self._home = False
        self._set_side(lo - s * dx * k, la + dy * k)

    def _turning(self, on):
        if on and self.globe is not None and self.isVisible():
            self._clock.start()
            self._spin.start()
        else:
            self._spin.stop()

    def _sense(self) -> float:
        """+1 when the longitude in the middle grows as the planet turns."""
        b = self.globe.body
        w = float(G.spin_rate(b.key, self.globe.system, 0.0))
        return -math.copysign(1.0, w) if b.east_positive else math.copysign(1.0, w)

    def _step(self):
        if self.globe is None:
            return
        lo, la = self.side()
        self._home = False
        self._set_side(lo + self._sense() * 360.0 * self._clock.restart() / 1000.0 / self.sp_turn.value(), la)

    def draw(self):
        """The part of the globe that is on the screen, one pixel for one."""
        c = self.canvas
        if self.globe is None or self.d.closed or c.width() < 2 or c.height() < 2:
            return
        if not c.has_picture():               # the first one gives the canvas its size
            c.set_picture(QImage(2, 2, QImage.Format.Format_RGB888), scene=(self.SCENE, self.SCENE), rect=(0, 0, 1, 1))
        dpr = c.devicePixelRatioF()
        m = c.mapper()
        W, H = int(c.width() * dpr), int(c.height() * dpr)
        st = 1.0 / (m.s * dpr)
        x0, y0 = -m.ox / m.s, -m.oy / m.s                        # the corner, from the scene's corner
        view, fr = self._view(), self._frame()
        if self._pool is None:
            self._pool = I._pool()
        a = I.draw_globe(self.globe, view, fr, (H, W), origin=(x0 + st / 2 - 0.5, y0 + st / 2 - 0.5), step=st,
                         shade=self.chk_shade.isChecked(), pool=self._pool)
        self._seen = (view, fr)
        self._lines = I.grid(view, fr, self.cmb_grid.currentData(), self.globe.system)
        c.set_picture(to_qimage(I.to_screen(a, self.globe.top)), scene=(self.SCENE, self.SCENE),
                      rect=(x0, y0, W * st, H * st), keep_view=True)

    _seen = None

    def _paint(self, p, m):
        if self._seen is not None and self.cmb_grid.currentData():
            paint_grid(p, m, *self._lines, self._seen[1])

    def _hover(self, x, y):
        t = " "
        if self.globe is not None and self._seen is not None:
            view, fr = self._seen
            P = G.DiskCamera(view, fr).surface(np.float64(x), np.float64(y))
            if np.isfinite(P[0]):
                lo, la = G.lonlat(view, P, self.globe.system)
                t = _tr("Longitude {0}   Latitude {1}").format("%.1f°" % float(lo), lat_text(la))
        self.lbl_hover.setText(t)

    # ---- results ----
    def _create(self):
        if self.globe is None or self._stale:
            self.run(self._create)
            return
        gl = self.globe
        r = max(p.frame.r for p in gl.images) * 1.25
        n = int(np.clip(2.0 * r * (G.RING_OUT if gl.ring is not None else 1.0) / 0.86, 400, 4000)) // 2 * 2
        a = I.draw_globe(gl, self._view(), self._frame(n), (n, n), shade=self.chk_shade.isChecked(), unseen=0.0, pool=self._pool)
        if gl.channel != "RGB":
            a = a[..., 0]
        lo, la = self.side()
        s = ("System %s" % gl.system) if gl.system else "planet longitudes"
        self.d.new_image(a, gl.epoch, gl.images, "", "globe", [
            "Globe from %d images, seen from longitude %.1f (%s), latitude %.1f" % (gl.number, lo, s, la)])

    def _movie(self):
        if self.globe is None or self._stale:
            self.run(self._movie)
            return
        gl = self.globe
        base = "%s_%s_globe.mp4" % (gl.body.name, gl.epoch.strftime("%Y-%m-%d"))
        path, flt = QFileDialog.getSaveFileName(
            self, _tr("Save Movie"), os.path.join(QSettings().value(_S + "folder", "", type=str), base),
            _tr("MP4 movie (*.mp4)") + ";;" + _tr("GIF animation (*.gif)"))
        if not path:
            return
        if not os.path.splitext(path)[1]:
            path += ".gif" if "gif" in flt.lower() else ".mp4"
        size = 720
        n = self.sp_turn.value() * 30
        if path.lower().endswith(".gif"):     # large files: fewer pictures
            n = min(240, self.sp_turn.value() * 12)
        fps = n / self.sp_turn.value()
        (lo, la), sense, step = self.side(), self._sense(), self.cmb_grid.currentData()
        fr, shade = self._frame(size), self.chk_shade.isChecked()

        def pictures(progress, cancelled):
            with I._pool() as pool:
                for i in range(n):
                    if cancelled():
                        raise I.Cancelled()
                    v = I.GlobeView(gl.body, gl.system, lo + sense * 360.0 * i / n, la)
                    u = I.to_screen(I.draw_globe(gl, v, fr, (size, size), shade=shade, pool=pool), gl.top)
                    if step:
                        q = to_qimage(u)
                        p = QPainter(q)
                        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
                        paint_grid(p, Mapper(1.0, 0.0, 0.0), *I.grid(v, fr, step, gl.system), fr)
                        p.end()
                        b = q.constBits()
                        b.setsize(q.sizeInBytes())
                        u = np.frombuffer(b, np.uint8).reshape(size, q.bytesPerLine())[:, :3 * size].reshape(size, size, 3).copy()
                    yield gl.epoch, u
                    progress((i + 1) / n)

        self.d.start(lambda progress, cancelled: write_movie(path, pictures(progress, cancelled), fps, back=False, stamp=False),
                     lambda p: self.d.say(_tr("Movie saved: {0}").format(p)), _tr("Making the movie…"), self._busy)

    def stop(self):
        for t in (self._auto, self._soon, self._spin):
            t.stop()
        if self._pool is not None:
            self._pool.shutdown(wait=False)
            self._pool = None


# ---------------------------------------------------------------------------
# Measure and Report tab
# ---------------------------------------------------------------------------

class MeasureTab(QWidget):
    def __init__(self, dlg):
        super().__init__()
        self.d = dlg
        self._shown = None
        self._pos = None                      # Position waiting to be stored
        self._xy = None
        self._size = None                     # (width deg, height deg, km)
        sc, left = column()
        f = QFormLayout()
        self.cmb_img = QComboBox()
        self.cmb_img.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.cmb_img.setMinimumContentsLength(18)
        add_row(f, _tr("Image:"), self.cmb_img)
        self.cmb_sys = QComboBox()
        self.cmb_sys.setToolTip(_tr("The longitude system of the list and of the drift"))
        add_row(f, _tr("Longitudes:"), self.cmb_sys)
        left.addLayout(f)
        gb = QGroupBox(_tr("Measure"))
        v = QVBoxLayout(gb)
        v.addWidget(note(_tr("Click a feature in the picture. Shift+drag across it for its size.")))
        f = QFormLayout()
        self.cmb_name = QComboBox()
        self.cmb_name.setEditable(True)
        self.cmb_name.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.cmb_name.setToolTip(_tr("Use the same name on every night: the drift is worked out from all measurements of "
                                     "one name"))
        self.cmb_name.lineEdit().setPlaceholderText(_tr("Name of the feature"))
        add_row(f, _tr("Feature:"), self.cmb_name)
        v.addLayout(f)
        self.lbl_pos = QLabel("–")
        self.lbl_pos.setWordWrap(True)
        v.addWidget(self.lbl_pos)
        self.btn_add = QPushButton(_tr("Add to List"))
        style_action_button(self.btn_add, "recommended")
        v.addWidget(self.btn_add, 0, Qt.AlignmentFlag.AlignLeft)
        left.addWidget(gb)
        self.table = Table((_tr("Feature"), _tr("Time (UTC)"), _tr("Longitude"), _tr("Latitude"), _tr("Length")))
        self.table.setMinimumHeight(170)
        self.table.setToolTip(_tr("All your measurements of this planet. They are kept between sessions."))
        left.addWidget(self.table, 1)
        r = QHBoxLayout()
        self.btn_del = QPushButton(_tr("Delete"))
        self.btn_csv = QPushButton(_tr("Save CSV…"))
        self.btn_eph = QPushButton(_tr("When to See It"))
        self.btn_eph.setToolTip(_tr("Look up when this feature is in the middle of the disk, using its measured drift"))
        for b in (self.btn_del, self.btn_csv, self.btn_eph):
            r.addWidget(b)
        r.addStretch(1)
        left.addLayout(r)
        self.lbl_drift = note()
        left.addWidget(self.lbl_drift)

        self.sec = CollapsibleSection(_tr("Report"), expanded=False)
        v = self.sec.body_layout()
        f = QFormLayout()
        self.ed_obs = QLineEdit()
        self.ed_gear = QLineEdit()
        self.ed_see = QLineEdit()
        self.ed_notes = QPlainTextEdit()
        self.ed_notes.setMaximumHeight(80)
        for t, w in ((_tr("Observer:"), self.ed_obs), (_tr("Equipment:"), self.ed_gear), (_tr("Conditions:"), self.ed_see),
                     (_tr("Notes:"), self.ed_notes)):
            f.addRow(t, w)
        self.ed_see.setPlaceholderText(_tr("Seeing and transparency"))
        v.addLayout(f)
        self.chk_site = QCheckBox(_tr("Include the site's coordinates"))
        self.chk_site.setToolTip(_tr("Off by default: a shared report would show where you observe from"))
        v.addWidget(self.chk_site)
        v.addWidget(note(_tr("The report holds the ephemeris for the night, the derotated image, the map if you made one, "
                             "your measurements, drift charts and the brightness profile.")))
        self.btn_rep = QPushButton(_tr("Save Report…"))
        self.btn_rep.setToolTip(_tr("As PDF, or as one HTML file with the pictures inside"))
        v.addWidget(self.btn_rep, 0, Qt.AlignmentFlag.AlignLeft)
        left.addWidget(self.sec)

        self.tabs = QTabWidget()
        pic = QWidget()
        rv = QVBoxLayout(pic)
        rv.setContentsMargins(0, 4, 0, 0)
        self.canvas = PlanetCanvas(_tr("Add images in the Images tab first."))
        self.canvas.painter = self._paint
        self.canvas.can_measure = True
        self.canvas.click_cursor = True
        self.canvas.setToolTip(_tr("Click: measure a position. Shift+drag: measure a length. Wheel: zoom. Drag: pan."))
        rv.addWidget(self.canvas, 1)
        bar = QHBoxLayout()
        bar.addWidget(dlg.zoom_bar(self, self.canvas))
        self.chk_marks = QCheckBox(_tr("Show measured features"))
        self.chk_marks.setChecked(True)
        bar.addWidget(self.chk_marks)
        self.cmb_grid = grid_combo(0)
        bar.addWidget(self.cmb_grid)
        self.lbl_hover = note(" ")
        bar.addWidget(self.lbl_hover, 1)
        rv.addLayout(bar)
        self.tabs.addTab(pic, _tr("Picture"))
        self._plots = {}
        for k, t in (("drift", _tr("Drift")), ("profile", _tr("Brightness by Latitude"))):
            w = QWidget()
            pv = QVBoxLayout(w)
            pv.setContentsMargins(0, 4, 0, 0)
            self._plots[k] = [w, pv, None]
            self.tabs.addTab(w, t)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(split(sc, self.tabs, (400, 800)))

        self._busy = (self.btn_rep,)
        self.cmb_img.activated.connect(lambda _i: self._show())
        self.cmb_sys.activated.connect(lambda _i: self.refill())
        self.cmb_name.editTextChanged.connect(lambda _t: self._name_changed())
        self.btn_add.clicked.connect(self._add)
        self.btn_del.clicked.connect(self._delete)
        self.btn_csv.clicked.connect(self._csv)
        self.btn_eph.clicked.connect(self._to_ephemeris)
        self.btn_rep.clicked.connect(self._report)
        self.table.itemSelectionChanged.connect(self._row_selected)
        self.canvas.clicked.connect(self._clicked)
        self.canvas.ruler_changed.connect(self._ruler)
        self.canvas.hovered.connect(self._hover)
        self.canvas.left_area.connect(lambda: self.lbl_hover.setText(" "))
        self.chk_marks.toggled.connect(lambda _on: self.canvas.update())
        self.cmb_grid.currentIndexChanged.connect(lambda _i: self.canvas.update())
        self.tabs.currentChanged.connect(lambda _i: self._plot())

    # ---- contents ----
    def planet_changed(self):
        b = G.BODIES[self.d.key]
        self.cmb_sys.clear()
        for s in b.systems:
            self.cmb_sys.addItem(system_name(self.d.key, s), s)
        self.cmb_sys.setEnabled(len(b.systems) > 1)
        self._names()
        self.refill()

    def _names(self):
        t = self.cmb_name.currentText()
        self.cmb_name.blockSignals(True)
        self.cmb_name.clear()
        names = self.d.store.features(self.d.key)
        if self.d.key == "jupiter" and _tr("Great Red Spot") not in names:
            names.append(_tr("Great Red Spot"))
        self.cmb_name.addItems(names)
        self.cmb_name.setEditText(t)
        self.cmb_name.blockSignals(False)

    def images_changed(self, show=None):
        cur = show or self.cmb_img.currentData()
        self.cmb_img.clear()
        if self.d.derotate.results:
            self.cmb_img.addItem(_tr("Derotated image"), "result")
        for i, it in enumerate(self.d.items):
            if it.ready:
                self.cmb_img.addItem(it.name, i)
        j = self.cmb_img.findData(cur)
        self.cmb_img.setCurrentIndex(j if j >= 0 and cur is not None else 0)
        self._show()

    def image(self):
        k = self.cmb_img.currentData()
        if k == "result":
            return self.d.derotate.result_image()
        if isinstance(k, int) and k < len(self.d.items) and self.d.items[k].ready:
            return self.d.items[k].pi
        return None

    def _show(self):
        im = self.image()
        self._im = im
        self._clear_pos()
        if im is None:
            self._shown = None
            self.canvas.set_picture(None)
        else:
            new = self._shown is not im.image
            self.canvas.ruler = None
            if new:
                self.canvas.set_picture(to_qimage(display_rgb8(im.image)))
                f = im.frame
                self.canvas.look_at(f.cx, f.cy, f.r * (5.2 if im.view.body.rings else 2.5))
                self._shown = im.image
        self.canvas.update()
        self._plot()

    _im = None

    def system(self) -> str:
        return self.cmb_sys.currentData() or ""

    def refill(self):
        rows = self.d.store.of(self.d.key)
        s = self.system()
        self.table.blockSignals(True)
        self.table.fill([(r.get("feature", ""), r["utc"].replace("T", " ")[:16],
                          "%.1f°" % r["lon"][s] if s in r["lon"] else "–", lat_text(r.get("lat")),
                          "–" if r.get("km") is None else _tr("{0} km").format("%.0f" % r["km"])) for r in rows],
                        [r["id"] for r in rows])
        self.table.blockSignals(False)
        for b in (self.btn_del, self.btn_csv):
            b.setEnabled(bool(rows))
        self._name_changed()

    def _name_changed(self):
        name = self.cmb_name.currentText().strip()
        rows = self.d.store.of(self.d.key, name) if name else []
        self.btn_eph.setEnabled(bool(rows))
        fit = self.d.store.drift(self.d.key, name, self.system()) if rows else None
        t = ""
        if fit is not None and fit["days"][-1] >= 0.5:
            sg = "" if not np.isfinite(fit["sigma"]) else " ± %.1f" % fit["sigma"]
            t = _tr("{0}: drift {1}° in 30 days, one turn in {2}, from {3} measurements over {4} days.").format(
                name, "%+.1f%s" % (fit["drift"], sg), R.hms(fit["period_h"]), fit["n"], "%.1f" % fit["days"][-1])
        elif rows:
            t = _tr("{0}: measure it again on another night to get its drift.").format(name)
        self.lbl_drift.setText(t)
        self.btn_add.setEnabled(self._pos is not None and bool(name))
        self.canvas.update()
        if self.tabs.currentIndex() == 1:
            self._plot()

    def _row_selected(self):
        r = self._selected_rows()
        if len(r) == 1:
            row = next((x for x in self.d.store.rows if x["id"] == r[0]), None)
            if row is not None and row.get("feature") != self.cmb_name.currentText():
                self.cmb_name.setEditText(row.get("feature", ""))

    def _selected_rows(self):
        return [self.table.row_data(i) for i in sorted({x.row() for x in self.table.selectedIndexes()})]

    # ---- measuring ----
    def _clear_pos(self):
        self._pos = self._xy = self._size = None
        self.canvas.ruler = None
        self.canvas.ruler_text = ""
        self.lbl_pos.setText("–")
        self.btn_add.setEnabled(False)

    def _clicked(self, x, y):
        im = self._im
        pos = I.position_at(im.view, im.frame, x, y) if im is not None else None
        if pos is None:
            self._clear_pos()
            self.canvas.update()
            return
        self._pos, self._xy = pos, (x, y)
        self._texts()

    def _texts(self):
        t = []
        if self._pos is not None:
            p = self._pos
            t.append(position_text(self.d.key, p))
            t.append(_tr("One pixel is {0}° of longitude and {1}° of latitude here.").format("%.1f" % p.lon_err,
                                                                                           "%.1f" % p.lat_err))
        if self._size is not None:
            t.append(_tr("Length {0} km, {1}° in longitude, {2}° in latitude").format(
                "%.0f" % self._size[2], "%.1f" % self._size[0], "%.1f" % self._size[1]))
        self.lbl_pos.setText("\n".join(t) or "–")
        self.btn_add.setEnabled(self._pos is not None and bool(self.cmb_name.currentText().strip()))
        self.canvas.update()

    def _ruler(self):
        im, r = self._im, self.canvas.ruler
        self._size = None
        self.canvas.ruler_text = ""
        if im is not None and r is not None:
            a = I.position_at(im.view, im.frame, r[0], r[1])
            b = I.position_at(im.view, im.frame, r[2], r[3])
            if a is not None and b is not None:
                s = im.view.body.systems[0]
                km = G.surface_distance_km(im.view.body, a.lat_graphic, a.lon[s], b.lat_graphic, b.lon[s])
                dlon = abs((a.lon[s] - b.lon[s] + 180.0) % 360.0 - 180.0)
                self._size = (dlon, abs(a.lat_graphic - b.lat_graphic), km)
                self.canvas.ruler_text = _tr("{0} km").format("%.0f" % km)
                if self._pos is None:         # the middle of the ruler is the feature
                    x, y = (r[0] + r[2]) / 2, (r[1] + r[3]) / 2
                    self._pos, self._xy = I.position_at(im.view, im.frame, x, y), (x, y)
        self._texts()

    def _add(self):
        im, p, name = self._im, self._pos, self.cmb_name.currentText().strip()
        if im is None or p is None or not name:
            return
        row = dict(planet=self.d.key, feature=name, utc=im.utc.isoformat(timespec="seconds"),
                   lon={k: round(v, 3) for k, v in p.lon.items()}, lat=round(p.lat_graphic, 3), lat_c=round(p.lat_centric, 3),
                   lon_err=round(p.lon_err, 3), lat_err=round(p.lat_err, 3), source=im.name)
        if self._size is not None:
            row.update(width=round(self._size[0], 3), height=round(self._size[1], 3), km=round(self._size[2], 1))
        try:
            self.d.store.add(**row)
        except OSError as e:
            QMessageBox.warning(self, self.d.windowTitle(), _tr("Could not save the measurement: {0}").format(e))
            return
        self._clear_pos()
        self._names()
        self.refill()
        self.d.ephemeris.features_changed()
        self.canvas.update()

    def _delete(self):
        ids = self._selected_rows()
        if not ids:
            self.d.say(_tr("Select the measurements to delete in the list first."))
            return
        if len(ids) > 1 and QMessageBox.question(
                self, self.d.windowTitle(), _tr("Delete the selected measurements ({0})?").format(len(ids))) \
                != QMessageBox.StandardButton.Yes:
            return
        self.d.store.remove(ids)
        self._names()
        self.refill()
        self.d.ephemeris.features_changed()

    def _csv(self):
        from PyQt6.QtWidgets import QFileDialog as FD
        path, _f = FD.getSaveFileName(self, _tr("Save CSV"), "%s_measurements.csv" % G.BODIES[self.d.key].name,
                                      _tr("CSV files (*.csv)"))
        if not path:
            return
        path += "" if path.lower().endswith(".csv") else ".csv"
        try:
            R.write_csv(path, self.d.store.of(self.d.key))
        except OSError as e:
            QMessageBox.warning(self, self.d.windowTitle(), str(e))
            return
        self.d.say(_tr("Saved: {0}").format(path))

    def _to_ephemeris(self):
        name = self.cmb_name.currentText().strip()
        self.d.ephemeris.features_changed()
        self.d.ephemeris.choose_feature(name)
        self.d.ephemeris.tabs.setCurrentIndex(0)
        self.d.tabs.setCurrentWidget(self.d.ephemeris)

    # ---- drawing ----
    def _paint(self, p, m):
        im = self._im
        if im is None:
            return
        if self.cmb_grid.currentData():
            paint_grid(p, m, *I.grid(im.view, im.frame, self.cmb_grid.currentData(), self.system()), im.frame)
        if self.chk_marks.isChecked():
            s = self.system()
            for name in self.d.store.features(self.d.key):
                rows = [r for r in self.d.store.of(self.d.key, name) if s in r["lon"]]
                if not rows:
                    continue
                near = min(rows, key=lambda r: abs((G._naive_utc(r["utc"]) - im.utc).total_seconds()))
                dt = (im.utc - G._naive_utc(near["utc"])).total_seconds() / 86400.0
                if abs(dt) > 45:
                    continue                  # too long ago to say where it is
                fit = self.d.store.drift(self.d.key, name, s) if len(rows) > 1 else None
                rate = fit["rate"] if fit is not None and fit["days"][-1] >= 2.0 else 0.0
                xy = I.pixel_of(im.view, im.frame, s, near["lon"][s] + rate * dt, float(near["lat"]))
                if xy is None:
                    continue
                q = m.point(*xy)
                p.setPen(QPen(MARK, 1.4))
                p.drawEllipse(q, 7.0, 7.0)
                q.setY(q.y() - 16)
                label(p, q, name, MARK, 12)
        if self._xy is not None:
            q = m.point(*self._xy)
            p.setPen(QPen(QColor(255, 255, 255), 1.3))
            for a, b in ((-10, -3), (3, 10)):
                p.drawLine(int(q.x() + a), int(q.y()), int(q.x() + b), int(q.y()))
                p.drawLine(int(q.x()), int(q.y() + a), int(q.x()), int(q.y() + b))

    def _hover(self, x, y):
        pos = I.position_at(self._im.view, self._im.frame, x, y) if self._im is not None else None
        self.lbl_hover.setText(" " if pos is None else position_text(self.d.key, pos))

    def _plot(self):
        i = self.tabs.currentIndex()
        if i < 1 or self.d.closed:
            return
        kind = "drift" if i == 1 else "profile"
        slot = self._plots[kind]
        if slot[2] is None:
            from setiastro.saspro.exoplanet_sciplot import SciPlotWidget
            slot[2] = SciPlotWidget()
            slot.append(note())               # what to do first, while there is nothing to draw
            slot[1].addWidget(slot[3])
            slot[1].addWidget(slot[2], 1)
            b = QPushButton(_tr("Save Figure…"))
            b.clicked.connect(lambda _c, k=kind: self._save_plot(k))
            slot[1].addWidget(b, 0, Qt.AlignmentFlag.AlignLeft)
            slot[1].addStretch(0)
            slot.append(b)
        fig, msg = slot[2].figure, ""
        if kind == "drift":
            name = self.cmb_name.currentText().strip()
            fit = self.d.store.drift(self.d.key, name, self.system()) if name else None
            if fit is None:
                msg = _tr("Measure one feature on two or more nights to see its drift.")
            else:
                R.draw_drift(fig, fit, name, self.system(), self.d.key)
        elif self._im is None:
            msg = _tr("Add images in the Images tab first.")
        else:
            lat, v = I.latitude_profile(self._im)
            R.draw_profile(fig, lat, v, self.d.key, "%s, %s UT" % (G.BODIES[self.d.key].name,
                                                                  self._im.utc.strftime("%Y-%m-%d %H:%M")))
        slot[3].setText(msg)
        slot[3].setVisible(bool(msg))
        slot[2].setVisible(not msg)
        slot[4].setVisible(not msg)
        slot[2].refresh()

    def _save_plot(self, kind):
        path, _f = QFileDialog.getSaveFileName(self, _tr("Save Figure"), "%s_%s.png" % (G.BODIES[self.d.key].name, kind),
                                               "PNG (*.png);;PDF (*.pdf);;SVG (*.svg)")
        if path:
            path += "" if os.path.splitext(path)[1] else ".png"
            try:
                self._plots[kind][2].save(path)
            except Exception as e:
                QMessageBox.warning(self, self.d.windowTitle(), _tr("Could not save the figure: {0}").format(e))
                return
            self.d.say(_tr("Figure saved: {0}").format(path))

    # ---- report ----
    def _report(self):
        im = self.d.derotate.result_image() or self.image()
        when = im.utc if im is not None else self.d.ephemeris.when()
        name = "%s_%s_report.pdf" % (G.BODIES[self.d.key].name, when.strftime("%Y-%m-%d"))
        path, flt = QFileDialog.getSaveFileName(
            self, _tr("Save Report"), os.path.join(QSettings().value(_S + "folder", "", type=str), name),
            _tr("PDF document (*.pdf)") + ";;" + _tr("Web page (*.html)"))
        if not path:
            return
        if not os.path.splitext(path)[1]:
            path += ".html" if "html" in flt else ".pdf"
        try:
            title, sub, sections, foot = self._sections(im, when)
            R.save_report(path, title, sub, sections, foot)
        except Exception as e:
            traceback.print_exc()
            QMessageBox.warning(self, self.d.windowTitle(), _tr("Could not save the report: {0}").format(e))
            return
        self.d.say(_tr("Report saved: {0}").format(path))

    def _sections(self, im, when):
        key = self.d.key
        site = self.d.site()
        v = G.planet_view(key, when, site)
        used = self.d.chosen()
        T = [(_tr("Observer"), self.ed_obs.text().strip()), (_tr("Equipment"), self.ed_gear.text().strip()),
             (_tr("Conditions"), self.ed_see.text().strip())]
        if site is not None and self.chk_site.isChecked():
            T.append((_tr("Site"), "%.3f°, %.3f°" % (site[0], site[1])))
        if used:
            t = [p.utc for p in used]
            T.append((_tr("Images"), "%d (%s)" % (len(used), ", ".join("%s: %d" % (channel_name(c), len(g)) for c, g in
                                                                      I.by_channel(used).items()))))
            T.append((_tr("Taken (UTC)"), min(t).strftime("%Y-%m-%d %H:%M") + (
                " – " + max(t).strftime("%H:%M") if max(t) > min(t) else "")))
        sec = [("table", _tr("Observation"), [x for x in T if x[1]])]
        E = [(_tr("Central meridian") if not s else _tr("Central meridian, {0}").format(system_name(key, s)),
              "%.1f°" % v.cm[s]) for s in sorted(v.body.systems)]
        E += [(_tr("Tilt (latitude at the centre)"), "%+.1f°" % v.sub_lat_g),
              (_tr("Apparent diameter"), "%.1f″" % v.diam_eq), (_tr("Magnitude"), "%.1f" % v.mag),
              (_tr("Distance"), _tr("{0} au").format("%.4f" % v.dist_au))]
        if key != "sun":
            E += [(_tr("Phase angle"), "%.1f°" % v.phase), (_tr("Elongation from the Sun"), "%.0f°" % v.elong)]
        if site is not None:
            E.append((_tr("Altitude"), "%.0f°" % v.altitude()))
        ls = G.mars_season(v)
        if ls is not None:
            E.append((_tr("Season on Mars (Ls)"), "%.1f°" % ls))
        sec.append(("table", _tr("{0} at {1} UTC").format(body_name(key), when.strftime("%Y-%m-%d %H:%M")), E))
        if im is not None:
            sec.append(("image", _tr("Image"), R.image_png(self._crop(im)), self._caption(im), 62))
        if self.d.map.map is not None:
            mp = self.d.map.map
            sec.append(("image", _tr("Map"), R.figure_png(
                lambda f: R.draw_map(f, mp[0], mp[1], key, map_title(key, mp), grid=True), map_size(mp[1]), 200), "", 100))
        rows = self.d.store.of(key)
        s = self.system()
        if rows:
            near = [r for r in rows if abs((G._naive_utc(r["utc"]) - when).total_seconds()) < 86400 * 400][-60:]
            sec.append(("grid", _tr("Measurements"), [
                _tr("Feature"), _tr("Time (UTC)"), _tr("Longitude ({0})").format(system_name(key, s)),
                _tr("Latitude (planetographic)"), _tr("Length")], [
                (r.get("feature", ""), r["utc"].replace("T", " ")[:16], "%.1f°" % r["lon"].get(s, float("nan")),
                 lat_text(r.get("lat")), "–" if r.get("km") is None else _tr("{0} km").format("%.0f" % r["km"]))
                for r in near]))
            for name in self.d.store.features(key)[:8]:
                fit = self.d.store.drift(key, name, s)
                if fit is not None and fit["days"][-1] >= 1.0:
                    sec.append(("image", "", R.figure_png(lambda f, fit=fit, name=name: R.draw_drift(
                        f, fit, name, s, key), (8.0, 3.8)), "", 88))
        if im is not None:
            lat, val = I.latitude_profile(im)
            if np.isfinite(val).any():
                sec.append(("image", _tr("Brightness by latitude"),
                            R.figure_png(lambda f: R.draw_profile(f, lat, val, key), (7.0, 4.6)), "", 78))
        if self.ed_notes.toPlainText().strip():
            sec.append(("text", _tr("Notes"), self.ed_notes.toPlainText().strip()))
        foot = _tr("Made with SetiAstro Suite Pro. Longitudes use the rotation elements of the International Astronomical "
                   "Union (2015). Times are UTC.")
        return "%s, %s" % (body_name(key), when.strftime("%Y-%m-%d")), self.ed_obs.text().strip(), sec, foot

    def _caption(self, im) -> str:
        t = "%s UTC" % im.utc.strftime("%Y-%m-%d %H:%M:%S")
        if im is not None and self.d.derotate.info is not None and im.frame is self.d.derotate.info["frame"]:
            t = _tr("Derotated to {0}. Images used: {1}.").format(t, self.d.derotate.info["n"])
        return t

    @staticmethod
    def _crop(im) -> np.ndarray:
        f = im.frame
        w = f.r * (2.55 if im.view.body.rings else 1.25)
        h = f.r * 1.25 if abs(math.cos(math.radians(f.north))) > 0.9 else w
        H, W = im.image.shape[:2]
        x0, x1 = int(max(0, f.cx - w)), int(min(W, f.cx + w))
        y0, y1 = int(max(0, f.cy - h)), int(min(H, f.cy + h))
        u = display_rgb8(im.image)[y0:y1, x0:x1]
        if u.shape[1] < 700:
            import cv2
            k = 700 / max(1, u.shape[1])
            u = cv2.resize(u, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
        return u


# ---------------------------------------------------------------------------
# the window
# ---------------------------------------------------------------------------

class PlanetMapsDialog(QDialog):
    def __init__(self, parent=None, doc_manager=None):
        super().__init__(parent)
        self.setWindowTitle(_tr("Planetary Ephemeris and Maps"))
        self._main = parent
        self.dm = doc_manager
        self.closed = False
        self.job = None
        self._busy = ()
        self._later = []                      # what waits for the running job to end
        self.items: list[Item] = []
        self.key = "jupiter"
        self.store = R.Measurements()

        top = QHBoxLayout()
        top.addWidget(QLabel(_tr("Planet:")))
        self.cmb_planet = QComboBox()
        for k in KEYS:
            self.cmb_planet.addItem(body_name(k), k)
        self.cmb_planet.setCurrentIndex(KEYS.index("jupiter"))
        top.addWidget(self.cmb_planet)
        top.addSpacing(18)
        self.chk_site = QCheckBox(_tr("Observing site:"))
        self.chk_site.setToolTip(_tr("Gives altitudes, rise and set times and whether an event can be seen from there. "
                                     "Shared with the Lunar Solver."))
        self.sp_lat = dspin(-90, 90, 4, 0.1, 0, "°", _tr("Latitude. North is positive, south negative."))
        self.sp_lon = dspin(-180, 180, 4, 0.1, 0, "°", _tr("Longitude. East is positive, west negative."))
        top.addWidget(self.chk_site)
        for t, w in ((_tr("Latitude:"), self.sp_lat), (_tr("Longitude (E+):"), self.sp_lon)):
            q = QLabel(t)
            q.setToolTip(w.toolTip())
            top.addWidget(q)
            top.addWidget(w)
        top.addStretch(1)

        self.tabs = QTabWidget()
        self.ephemeris = EphemerisTab(self)
        self.images = ImagesTab(self)
        self.derotate = DerotateTab(self)
        self.map = MapTab(self)
        self.globe = GlobeTab(self)
        self.measure = MeasureTab(self)
        for w, t in ((self.ephemeris, _tr("Ephemeris")), (self.images, _tr("Images")), (self.derotate, _tr("Derotate")),
                     (self.map, _tr("Map")), (self.globe, _tr("3D Globe")), (self.measure, _tr("Measure and Report"))):
            self.tabs.addTab(w, t)

        from setiastro.saspro.shortcuts import ShortcutGrip
        bottom = QHBoxLayout()
        bottom.addWidget(ShortcutGrip("planet_maps", self))
        self.btn_reset = make_reset_button(self)
        bottom.addWidget(self.btn_reset)
        self.lbl_status = QLabel("")
        self.lbl_status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        bottom.addWidget(self.lbl_status, 1)
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.setMaximumWidth(240)
        self.btn_cancel = QPushButton(_tr("Cancel"))
        bottom.addWidget(self.bar)
        bottom.addWidget(self.btn_cancel)
        self.bar.hide()
        self.btn_cancel.hide()
        bottom.addWidget(make_help_button("planet_maps", self))

        lay = QVBoxLayout(self)
        lay.addLayout(top)
        lay.addWidget(self.tabs, 1)
        lay.addLayout(bottom)
        for b in self.findChildren(QPushButton):
            b.setAutoDefault(False)           # Enter in a field must not press a button
        self.resize(1240, 860)

        self._factory = snapshot_controls(self, exclude=(
            self.cmb_planet, self.chk_site, self.sp_lat, self.sp_lon, self.images.box, self.images.gb,
            self.measure.cmb_name, self.measure.cmb_img, self.derotate.cmb_show, self.ephemeris.cmb_feat,
            self.ephemeris.sp_lon, self.ephemeris.sp_drift, self.ephemeris.cmb_sys, self.map.cmb_sys,
            self.measure.cmb_sys, self.derotate.cmb_spin, self.map.sp_lon, self.globe.cmb_sys,
            self.globe.sp_lon, self.globe.sp_lat, self.globe.btn_spin))
        self._keep = {
            "up": self.ephemeris.cmb_up, "mirror": self.ephemeris.chk_mirror, "grid_step": self.ephemeris.cmb_grid,
            "moons": self.ephemeris.chk_moons, "wide": self.ephemeris.chk_wide, "min_alt": self.ephemeris.sp_alt,
            "dark": self.ephemeris.chk_dark, "north_up": self.derotate.chk_up, "make": self.derotate.cmb_make,
            "unmirror": self.derotate.chk_unmirror, "frames": self.derotate.sp_frames, "fps": self.derotate.sp_fps,
            "back": self.derotate.chk_back, "stamp": self.derotate.chk_stamp, "between": self.derotate.chk_between,
            "projection": self.map.cmb_proj, "map_graphic": self.map.cmb_lat, "map_south": self.map.cmb_up,
            "map_width": self.map.sp_w, "map_edge": self.map.sp_edge, "map_clouds": self.map.chk_clouds,
            "map_flat": self.map.chk_flat, "map_grid_step": self.map.cmb_grid,
            "images_grid_step": self.images.cmb_grid, "measure_grid_step": self.measure.cmb_grid,
            "globe_grid_step": self.globe.cmb_grid, "globe_clouds": self.globe.chk_clouds, "globe_shade": self.globe.chk_shade,
            "globe_turn": self.globe.sp_turn, "report_site": self.measure.chk_site,
            "observer": self.measure.ed_obs, "equipment": self.measure.ed_gear}
        self._load()
        self.btn_reset.clicked.connect(self._reset)
        self.btn_cancel.clicked.connect(self._cancel)
        self.cmb_planet.currentIndexChanged.connect(lambda _i: self._planet_changed())
        self.chk_site.toggled.connect(lambda _on: self._site_changed())
        self.sp_lat.valueChanged.connect(lambda _v: self._site_changed())
        self.sp_lon.valueChanged.connect(lambda _v: self._site_changed())
        from setiastro.saspro.view_drop import install_view_drop
        for w in (self.images.tree, self.images.canvas):
            install_view_drop(w, self.images.drop, hint=w is self.images.tree)
        self._site_controls()
        self._planet_changed()
        if self.store.error:
            self.say(_tr("The saved measurements could not be read. The file was kept as {0}.").format(
                os.path.basename(self.store.path) + ".unreadable"))

    # ---- shared by the tabs ----
    def zoom_bar(self, host, canvas):
        return PreviewZoomBar(host, canvas, zoom_in=lambda: canvas.set_scale(canvas.scale() * 1.25),
                              zoom_out=lambda: canvas.set_scale(canvas.scale() / 1.25),
                              actual=lambda: canvas.set_scale(1.0), fit=canvas.fit, scale=canvas.scale, auto_refit=False)

    def say(self, text: str):
        self.lbl_status.setText(text)
        self.lbl_status.setToolTip(text)

    def site(self):
        return (self.sp_lat.value(), self.sp_lon.value(), 0.0) if self.chk_site.isChecked() else None

    def ready(self):
        return [it for it in self.items if it.ready]

    def chosen(self):
        """PlanetImages that are ticked and have an outline."""
        return [it.pi for it in self.items if it.use and it.ready]

    def feature_system(self, name) -> str:
        """The system a measured feature moves least in: Jupiter's System I near
        the equator, II elsewhere."""
        rows = self.store.of(self.key, name)
        la = abs(float(np.median([float(r.get("lat") or 0.0) for r in rows]))) if rows else 90.0
        if self.key == "jupiter":
            return "I" if la < 9.0 else "II"
        if self.key == "saturn":
            return "I" if la < 15.0 else "III"
        return ""

    def set_planet(self, key):
        self.cmb_planet.setCurrentIndex(KEYS.index(key))

    def _planet_changed(self):
        self.key = self.cmb_planet.currentData()
        QSettings().setValue(_S + "planet", self.key)
        for it in self.items:
            it.pi, it.state, it.error = None, "", ""
        self.make_views(self.items)
        self.derotate.results, self.derotate.info = [], None
        self.derotate.cmb_show.clear()
        self.derotate.canvas.set_picture(None)
        for t in (self.ephemeris, self.derotate, self.map, self.globe, self.measure):
            t.planet_changed()
        name_grid(self.images.cmb_grid, self.key, G.BODIES[self.key].systems[0])
        self.images.refill()
        self.images_changed()

    def _site_controls(self):
        for w in (self.sp_lat, self.sp_lon):
            w.setEnabled(self.chk_site.isChecked())

    def _site_changed(self):
        s = QSettings()
        s.setValue("lunar_solver/use_site", self.chk_site.isChecked())
        s.setValue("lunar_solver/lat", self.sp_lat.value())
        s.setValue("lunar_solver/lon", self.sp_lon.value())
        self._site_controls()
        self.make_views(self.items)
        self.ephemeris.site_changed()

    def make_views(self, items):
        """Work out how the planet faced each image; outlines stay."""
        for it in items:
            if it.utc is None:
                it.pi = None
                continue
            try:
                v = G.planet_view(self.key, it.utc, self.site())
            except Exception as e:
                traceback.print_exc()
                it.pi, it.error = None, str(e)
                continue
            if it.pi is None:
                it.pi = I.PlanetImage(it.image, v, None, it.channel, it.name)
            else:
                it.pi.view = v

    def images_changed(self):
        self.derotate.images_changed()
        self.map.images_changed()
        self.globe.images_changed()
        self.measure.images_changed()

    def open_docs(self) -> list:
        """[(title, document)] of the open images"""
        out, seen = [], set()
        mdi = getattr(self._main, "mdi", None)
        for sw in (mdi.subWindowList() if mdi is not None else []):
            w = sw.widget()
            doc = getattr(w, "document", None)
            if doc is None or getattr(doc, "image", None) is None:
                continue
            from setiastro.saspro.headless_utils import unwrap_docproxy
            d = unwrap_docproxy(doc)
            if id(d) in seen:
                continue
            seen.add(id(d))
            t = ""
            try:
                t = doc.display_name()
            except Exception:
                t = sw.windowTitle()
            out.append((t or _tr("Untitled"), d))
        return out

    def new_image(self, arr, when, images, channel, what, history) -> bool:
        """Open a result as a new image. The name carries the WinJUPOS time
        stamp, the header the time and where it came from."""
        from astropy.io import fits
        from setiastro.saspro.planetary_metadata import clean_text, fits_time, winjupos_stamp
        if self.dm is None:
            self.say(_tr("No open workspace to put the new image in."))
            return False
        name = G.BODIES[self.key].name
        h = fits.Header()
        h["OBJECT"] = name
        src = next((it.meta for it in self.items if it.pi is not None and it.name == images[0].name), {})
        for k in ("TELESCOP", "INSTRUME", "OBSERVER", "FOCALLEN", "APTDIA", "XPIXSZ", "YPIXSZ"):
            v = clean_text(_header_text(src, k))
            if v:
                try:
                    h[k] = float(v) if k in ("FOCALLEN", "APTDIA", "XPIXSZ", "YPIXSZ") else v[:68]
                except ValueError:
                    pass
        t = [p.utc for p in images]
        h["DATE-OBS"] = (fits_time(min(t)), "First image (UTC)")
        h["DATE-END"] = (fits_time(max(t)), "Last image (UTC)")
        h["DATE-AVG"] = (fits_time(when), "Time the planet is shown at (UTC)")
        h["TIMESYS"] = "UTC"
        if channel:
            h["FILTER"] = channel
        h["NCOMBINE"] = (len(images), "Images combined")
        for x in history:
            h.add_history("SASpro Planetary Maps: " + clean_text(x))
        title = "_".join(x for x in (winjupos_stamp(when), name, channel, what) if x)
        try:
            self.dm.open_array(np.asarray(arr, np.float32), metadata={"original_header": h, "is_mono": arr.ndim == 2,
                                                                      "bit_depth": "32-bit floating point"}, title=title)
        except Exception as e:
            traceback.print_exc()
            self.say(_tr("Unexpected error: {0}").format(e))
            return False
        return True

    def save_table(self, table, what):
        try:
            p = save_rows(self, table.rows(), "%s_%s.csv" % (G.BODIES[self.key].name, what))
        except OSError as e:
            QMessageBox.warning(self, self.windowTitle(), str(e))
            return
        if p:
            self.say(_tr("Saved: {0}").format(p))

    # ---- background work: one job at a time ----
    def start(self, work, done, text, busy=()):
        if self.job is not None or self.closed:
            return
        j = Job(work)
        self.job, self._busy = j, busy
        for w in busy:
            w.setEnabled(False)
        self.say(text)
        self.bar.setValue(0)
        self.bar.show()
        self.btn_cancel.setEnabled(True)
        self.btn_cancel.show()
        j.progressed.connect(lambda f, j=j: self.bar.setValue(int(1000 * f)) if j is self.job else None)
        j.done.connect(lambda r, j=j: self._finished(j, done, r))
        j.failed.connect(lambda e, j=j: self._finished(j, None, e))
        j.start()

    def _finished(self, j, done, r):
        if j is not self.job:
            return
        self.job = None
        if self.closed:
            return
        self.bar.hide()
        self.btn_cancel.hide()
        for w in self._busy:
            w.setEnabled(True)
        self.say("" if done is not None else (r or _tr("Cancelled.")))
        self.images.show_current()
        if done is not None:
            try:
                done(r)
            except Exception as e:
                traceback.print_exc()
                self.say(_tr("Unexpected error: {0}").format(e))
        while self._later and self.job is None:
            self._later.pop(0)()

    def when_free(self, fn):
        """Do it now, or once the running job has ended."""
        if self.job is None:
            fn()
        else:
            self._later.append(fn)

    def receive(self, found=(), files=(), planet=""):
        """Images sent by another tool: see open_planet_maps."""
        def add():
            if planet and not self.items:
                self.set_planet(planet)
            new = [f for f in found if not self.images._again(f[0], f[3])]
            if new:
                self.images.add(new)
            if files:
                self.when_free(lambda: self.images.add_files(list(files)))
        self.tabs.setCurrentWidget(self.images)
        self.when_free(add)

    def _cancel(self):
        if self.job is not None:
            self.job.cancel()
            self.btn_cancel.setEnabled(False)
            self.say(_tr("Stopping…"))

    # ---- settings ----
    def _load(self):
        s = QSettings()
        k = s.value(_S + "planet", "", type=str)
        if k in KEYS:
            self.cmb_planet.setCurrentIndex(KEYS.index(k))
        for n, w in self._keep.items():
            v = s.value(_S + n, None)
            if v is None:
                continue
            try:
                if isinstance(w, QCheckBox):
                    w.setChecked(s.value(_S + n, w.isChecked(), type=bool))
                elif isinstance(w, QComboBox):
                    i = next((i for i in range(w.count()) if str(w.itemData(i)) == str(v)), -1)
                    if i >= 0:
                        w.setCurrentIndex(i)
                elif isinstance(w, QLineEdit):
                    w.setText(str(v))
                else:
                    w.setValue(type(w.value())(float(v)))
            except (TypeError, ValueError):
                pass
        lat, lon = s.value("lunar_solver/lat", None), s.value("lunar_solver/lon", None)
        try:
            if lat is None or lon is None:    # first use: the What's In My Sky location
                lat, lon = float(s.value("latitude", 0.0)), float(s.value("longitude", 0.0))
                use = abs(lat) > 1e-9 or abs(lon) > 1e-9
            else:
                lat, lon, use = float(lat), float(lon), s.value("lunar_solver/use_site", True, type=bool)
        except (TypeError, ValueError):
            lat, lon, use = 0.0, 0.0, False
        self.sp_lat.setValue(lat)
        self.sp_lon.setValue(lon)
        self.chk_site.setChecked(bool(use))

    def _save(self):
        s = QSettings()
        for n, w in self._keep.items():
            s.setValue(_S + n, w.isChecked() if isinstance(w, QCheckBox) else w.currentData() if isinstance(w, QComboBox)
                       else w.text() if isinstance(w, QLineEdit) else w.value())

    def _reset(self):
        restore_controls(self._factory)
        self.map._middle(quiet=False)
        self.globe._go_home()
        self.say(_tr("Settings are back to their defaults. Images, outlines and measurements stay."))

    # ---- lifetime ----
    def reject(self):
        self.close()

    def closeEvent(self, e):
        self.closed = True
        self._save()
        self.ephemeris.stop()
        self.map._auto.stop()
        self.globe.stop()
        if self.job is not None:              # it ends on its own; Job keeps itself alive until then
            self.job.cancel()
            self.job = None
        e.accept()                            # not QDialog's: it calls reject(), which comes back here


def open_planet_maps(main, found=(), files=(), planet=""):
    """Open the window, or hand it images: found = [(image, metadata, name, document or
    None)], files = paths. They go into a window that is already open on that planet, so
    stacks sent one after another end up together. planet: used when nothing in the
    images says which one it is."""
    w = None
    if found or files:
        k = next((k for k in [image_planet(m, n, str((m or {}).get("file_path") or "")) for _a, m, n, _d in found]
                  + [image_planet({}, os.path.basename(p), p) for p in files] if k), "")
        hint = str(planet or "").split(" ")[0].lower()        # "Jupiter (System III)" in the stacker
        planet = k or (hint if hint in KEYS else "")
        w = next((x for x in main.findChildren(PlanetMapsDialog)
                  if not x.closed and (not x.items or not planet or x.key == planet)), None)
    if w is None:
        from PyQt6.QtGui import QIcon
        from setiastro.saspro.resources import planetmaps_path
        w = PlanetMapsDialog(parent=main, doc_manager=getattr(main, "docman", None) or getattr(main, "doc_manager", None))
        w.setWindowFlag(Qt.WindowType.Window, True)
        w.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        w.setWindowIcon(QIcon(planetmaps_path))
        w.show()
    elif w.isMinimized():
        w.showNormal()
    if found or files:
        w.receive(found, files, planet)
        w.raise_()
        w.activateWindow()
    return w
