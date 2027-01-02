#saspro.fitsmodifier.py
from __future__ import annotations
import os
import copy
import gzip
import re
import shutil
import uuid
from typing import Optional, Tuple

import numpy as np
from astropy.io import fits
try:
    from astropy.io.fits.verify import VerifyError
except Exception:
    # Fallback for older Astropy – same pattern as in legacy.image_manager
    class VerifyError(Exception):
        pass
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QDialog, QFileDialog, QHBoxLayout,
    QLabel, QLineEdit, QMessageBox, QPushButton, QTreeWidget, QTreeWidgetItem,
    QVBoxLayout
)
from PyQt6.QtCore import QSettings
from setiastro.saspro.legacy.image_manager import (
    load_image as legacy_load_image,
    save_image as legacy_save_image,
    _drop_invalid_cards,    # ← new
    _apply_roworder_flip,
    _flip_vertical_wcs_header,
)
from setiastro.saspro.widgets.factory_reset import (
    make_reset_button, snapshot_controls, restore_controls)
from setiastro.saspro.widgets.guide_hint import point_at
from setiastro.saspro.widgets.action_prompt import Action, ask_action

# File names load_image reads as FITS (legacy.image_manager.load_image).
_FITS_EXTS = ('.fits', '.fit', '.fts', '.fits.gz', '.fit.gz', '.fts.gz', '.fz')


def _looks_like_fits(path) -> bool:
    return bool(path) and str(path).lower().endswith(_FITS_EXTS)


def _same_path(a, b) -> bool:
    if not a or not b:
        return False
    return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


def _file_signature(path):
    """(size, mtime) to tell whether a file changed on disk; None if unreadable."""
    try:
        st = os.stat(path)
        return (st.st_size, st.st_mtime_ns)
    except OSError:
        return None


class _HeaderOnlyHDU:
    """One HDU's header, held in memory after its file was closed."""
    __slots__ = ("header", "name")

    def __init__(self, header, name):
        self.header = header
        self.name = name


# Keywords that say how a data unit is laid out or scaled: the mandatory
# structure, BZERO/BSCALE/BLANK, table columns and tile compression. Writing a
# header back keeps the file's own cards for these, so no edit can change how
# the (untouched) data bytes are read.
_DATA_KEYWORD_RE = re.compile(
    r"^(SIMPLE|XTENSION|BITPIX|NAXIS\d*|EXTEND|PCOUNT|GCOUNT|GROUPS|BZERO|BSCALE|"
    r"BLANK|DATASUM|TFIELDS|THEAP|T(TYPE|FORM|BCOL|SCAL|ZERO|NULL|DIM|UNIT|DISP)\d+|"
    r"P(TYPE|SCAL|ZERO)\d+|Z(IMAGE|CMPTYPE|BITPIX|NAXIS\d*|TILE\d+|NAME\d+|VAL\d+|"
    r"MASKCMP|SIMPLE|TENSION|EXTEND|BLOCKED|PCOUNT|GCOUNT|HECKSUM|DATASUM|QUANTIZ|"
    r"DITHER0|BLANK|SCALE|ZERO|THEAP))$")


def _is_data_keyword(key) -> bool:
    return bool(_DATA_KEYWORD_RE.match(str(key or "").strip().upper()))


def _listed_cards(header):
    """(keyword, value, comment) of the cards a user can change, in file order.
    Left out: blank lines, data-layout cards and CHECKSUM, which a save drops."""
    out = []
    for card in header.cards:
        key = card.keyword
        if not key or key.upper() == "CHECKSUM" or _is_data_keyword(key):
            continue
        val = card.value
        if isinstance(val, fits.card.Undefined):
            val = ""
        out.append((key, val, card.comment or ""))
    return out


def _main_hdu_index(hdul, one_compressed: bool) -> int:
    """The HDU whose header describes the image: 0, unless the primary HDU is
    only the empty stub in front of an image extension, as in a .fz file
    (one_compressed: nothing but that stub and one compressed image)."""
    for i, hdu in enumerate(hdul):
        h = hdu.header
        if (int(h.get("NAXIS", 0) or 0) > 0
                and str(h.get("XTENSION", "IMAGE")).strip().upper() == "IMAGE"):
            break
    else:
        return 0
    if i == 0 or one_compressed:
        return i
    # several extensions: the shared keywords usually sit in the primary HDU
    own = any(k not in ("HISTORY", "COMMENT") for k, _v, _c in _listed_cards(hdul[0].header))
    return 0 if own else i


def _read_headers(path):
    """(headers of every HDU, detached and sanitized; index of the main one)."""
    with fits.open(path, mode='readonly', memmap=False, lazy_load_hdus=False) as f:
        hdus = [_HeaderOnlyHDU(_drop_invalid_cards(fits.Header(h.header.cards)), h.name)
                for h in f]
        one_compressed = len(f) == 2 and isinstance(f[1], fits.CompImageHDU)
    return hdus, _main_hdu_index(hdus, one_compressed)


def _data_keyword_edits(baseline, edited) -> set:
    """Data-layout keywords that differ between two headers."""
    keys = {k for k in list(baseline.keys()) + list(edited.keys()) if _is_data_keyword(k)}
    return {k for k in keys
            if (k in baseline) != (k in edited) or baseline.get(k) != edited.get(k)}


def _header_for_disk(raw_hdr, edited_hdr, compressed: bool):
    """The header to write for one HDU: the file's own data-layout cards (in
    file order, so the mandatory ones stay first), then every other card as
    edited. CHECKSUM is dropped because it stops matching once the header
    changes; DATASUM still matches, as the data is not touched."""
    out = fits.Header()
    for card in raw_hdr.cards:
        if _is_data_keyword(card.keyword):
            out.append(copy.copy(card), end=True)
    # a tile-compressed image does not show its table's EXTNAME
    if compressed and "EXTNAME" in raw_hdr and "EXTNAME" not in edited_hdr:
        out.append(copy.copy(raw_hdr.cards["EXTNAME"]), end=True)
    for card in edited_hdr.cards:
        key = str(card.keyword).upper()
        if _is_data_keyword(key) or key == "CHECKSUM":
            continue
        out.append(copy.copy(card), end=True)
    return out


def _copy_bytes(src, dst, start, length=None, chunk=8 << 20):
    """Copy `length` bytes of src from `start` into dst (None: to the end)."""
    src.seek(start)
    while length is None or length > 0:
        buf = src.read(chunk if length is None else min(chunk, length))
        if not buf:
            break
        dst.write(buf)
        if length is not None:
            length -= len(buf)


def _write_fits_with_headers(src_path, out_path, new_headers):
    """Write the FITS file src_path to out_path with new HDU headers.

    new_headers[i] replaces HDU i's header; None keeps the file's own header
    bytes. Every data unit is copied byte for byte, so bit depth, BZERO/BSCALE
    and tile compression come out exactly as they were (astropy's update mode
    recompresses a quantized .fz image, which changes its pixels). out_path may
    be src_path.
    """
    with open(src_path, "rb") as f:
        magic = f.read(4)
    if magic[:3] == b"BZh" or magic == b"PK\x03\x04":
        raise ValueError("bzip2/zip-compressed FITS files can't be written here")
    src_gz = magic[:2] == b"\x1f\x8b"

    with fits.open(src_path, mode="readonly", memmap=False, lazy_load_hdus=False,
                   disable_image_compression=True) as raw:
        if len(raw) != len(new_headers):
            raise ValueError(f"the file now has {len(raw)} HDUs, not {len(new_headers)}; reload it")
        locs, blobs = [], []
        for hdu, new in zip(raw, new_headers):
            info = hdu.fileinfo()
            locs.append((info["hdrLoc"], info["datLoc"]))
            if new is None:
                blobs.append(None)
            else:
                hdr = _header_for_disk(hdu.header, new, bool(hdu.header.get("ZIMAGE", False)))
                blobs.append(hdr.tostring(sep="", endcard=True, padding=True).encode("ascii"))

    same = _same_path(src_path, out_path)
    if same and not src_gz and all(b is None or len(b) == d - h
                                   for b, (h, d) in zip(blobs, locs)):
        # every new header fills exactly the blocks of the old one: rewrite
        # only those bytes, as astropy does, instead of the whole file
        with open(src_path, "r+b") as f:
            for b, (h, _d) in zip(blobs, locs):
                if b is not None:
                    f.seek(h)
                    f.write(b)
        return

    gz_out = src_gz if same else out_path.lower().endswith(".gz")
    tmp = f"{out_path}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        with (gzip.open if src_gz else open)(src_path, "rb") as src, \
                (gzip.open if gz_out else open)(tmp, "xb") as dst:
            for i, (hdr_loc, dat_loc) in enumerate(locs):
                if blobs[i] is None:
                    _copy_bytes(src, dst, hdr_loc, dat_loc - hdr_loc)
                else:
                    dst.write(blobs[i])
                nxt = locs[i + 1][0] if i + 1 < len(locs) else None
                _copy_bytes(src, dst, dat_loc, None if nxt is None else nxt - dat_loc)
        if same and os.name != "nt":
            shutil.copymode(src_path, tmp)
        os.replace(tmp, out_path)
    except Exception:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


class FITSModifier(QDialog):
    def __init__(self, file_path: Optional[str], header,
                 image_manager=None,
                 doc_manager=None, active_document=None,   # <— rename param
                 parent=None):
        super().__init__(parent)
        self.setWindowTitle(self.tr("FITS Header Editor"))
        self.resize(800, 600)

        self._doc_manager = doc_manager
        self._active_document = active_document
        self.image_manager = None  # stop using old ImageManager path

        self.file_path = file_path if (file_path and os.path.isfile(file_path)) else None
        # Only a FITS file is edited on disk here. A TIFF, XISF, PNG... image
        # shows the document's own header, held in memory.
        if self.file_path and not _looks_like_fits(self.file_path):
            self.file_path = None

        # The headers live in memory (_HeaderOnlyHDU); the file is closed once
        # read and written only by Save. _baseline: the headers as read, to
        # tell which HDUs were edited. _file_sig: the file as it was then.
        self.hdul = None
        self._baseline = []
        self._file_sig = None
        self.current_hdu_index = 0
        self._fallback_header = header

        self._populating = False
        self._dirty = False

        # UI
        top = QHBoxLayout()
        self.path_label = QLabel(self.file_path or self.tr("(no file)"))
        self.open_btn = QPushButton(self.tr("Open FITS…"))
        self.reload_btn = QPushButton(self.tr("Reload"))
        self.hdu_combo = QComboBox()
        self.save_btn = QPushButton(self.tr("Save"))
        self.saveas_btn = QPushButton(self.tr("Save a Copy As…"))
        # self.apply_to_slot_btn = QPushButton("Apply to Slot Metadata")  # optional

        hdu_tip = self.tr("A FITS file can hold several header-data units (HDUs). Pick which "
                          "one's header to show and edit; 0 is the main image.")
        self.hdu_combo.setToolTip(hdu_tip)
        lbl_hdu = QLabel(self.tr("HDU:"))
        lbl_hdu.setToolTip(hdu_tip)
        self.open_btn.setToolTip(self.tr("Edit the header of another FITS file on disk instead "
                                         "of the active image's."))
        self.saveas_btn.setToolTip(self.tr("Write a new file you choose (FITS, TIFF, PNG, JPEG or "
                                           "XISF) with the header shown here and the pixels of the "
                                           "image it belongs to."))
        self.save_btn.setToolTip(self.tr("Write the edited header into this FITS file. The pixel "
                                         "data is copied unchanged. Nothing is written until you "
                                         "click Save. An image already open in SASpro keeps its "
                                         "old header until you open the file again."))
        top.addWidget(QLabel(self.tr("File:")))
        top.addWidget(self.path_label, 1)
        top.addWidget(lbl_hdu)
        top.addWidget(self.hdu_combo)
        top.addWidget(self.open_btn)
        top.addWidget(self.reload_btn)
        top.addWidget(self.save_btn)
        top.addWidget(self.saveas_btn)
        # top.addWidget(self.apply_to_slot_btn)

        batch = QHBoxLayout()
        self.batch_btn = QPushButton(self.tr("Batch Modify..."))
        self.batch_btn.setToolTip(self.tr("Apply one keyword change to many FITS files at once. "
                                          "The selected row's keyword, value and comment are "
                                          "filled in for you."))
        batch.addStretch()
        batch.addWidget(self.batch_btn)
        batch.addStretch()

        self.tree = QTreeWidget()
        self.tree.setColumnCount(3)
        self.tree.setHeaderLabels([self.tr("Keyword"), self.tr("Value"), self.tr("Comment")])
        self.tree.setAlternatingRowColors(True)
        self.tree.setRootIsDecorated(False)
        self.tree.setEditTriggers(QTreeWidget.EditTrigger.DoubleClicked | QTreeWidget.EditTrigger.SelectedClicked)
        self.tree.setUniformRowHeights(True)
        self.tree.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.tree.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.tree.setToolTip(self.tr("Double-click a cell to edit it in place. Clicking a row also "
                                     "copies it into the fields below for Add/Update or Delete Selected."))
        self.tree.setStyleSheet("""
        QTreeWidget::item:selected:active { background-color: #1E90FF; color: white; }
        QTreeWidget::item:selected:!active { background-color: #5AA7FF; color: white; }
        QTreeWidget::item:hover { background-color: rgba(30,144,255,0.18); }
        QTreeWidget::item { padding: 2px 6px; }
        """)

        bottom = QHBoxLayout()
        self.add_key_edit = QLineEdit(); self.add_key_edit.setPlaceholderText(self.tr("KEYWORD"))
        self.add_val_edit = QLineEdit(); self.add_val_edit.setPlaceholderText(self.tr("Value"))
        self.add_com_edit = QLineEdit(); self.add_com_edit.setPlaceholderText(self.tr("Comment (optional)"))
        self.add_btn = QPushButton(self.tr("Add/Update"))
        self.del_btn = QPushButton(self.tr("Delete Selected"))
        self.all_hdus_chk = QCheckBox(self.tr("Apply add/update/delete to all HDUs"))
        self.add_key_edit.setToolTip(self.tr("Keyword to add or change, e.g. OBJECT or FILTER. "
                                             "Standard keywords are up to 8 characters."))
        self.add_val_edit.setToolTip(self.tr("Value to store. Numbers and True/False are stored as "
                                             "such, anything else as text. Put text in quotes to "
                                             "keep a number as text."))
        self.add_btn.setToolTip(self.tr("Set the keyword to this value in the header shown: added "
                                        "if missing, replaced if present."))
        self.del_btn.setToolTip(self.tr("Remove the selected row's keyword from the header shown."))
        self.all_hdus_chk.setToolTip(self.tr("Make Add/Update and Delete Selected change every HDU "
                                             "in the file, not only the one shown."))
        # shown with the checkbox: it is the only setting here
        self.btn_reset = make_reset_button(self)
        bottom.addWidget(self.add_key_edit)
        bottom.addWidget(self.add_val_edit)
        bottom.addWidget(self.add_com_edit)
        bottom.addWidget(self.all_hdus_chk)
        bottom.addWidget(self.add_btn)
        bottom.addWidget(self.del_btn)
        bottom.addWidget(self.btn_reset)

        layout = QVBoxLayout(self)
        layout.addLayout(top)
        layout.addLayout(batch)
        layout.addWidget(self.tree, 1)
        layout.addLayout(bottom)

        # Signals
        self.open_btn.clicked.connect(self._choose_file)
        self.reload_btn.clicked.connect(self._reload)
        self.hdu_combo.currentIndexChanged.connect(self._on_hdu_changed)
        self.save_btn.clicked.connect(self._save_in_place)
        self.saveas_btn.clicked.connect(self._save_as_copy)
        # self.apply_to_slot_btn.clicked.connect(self._apply_to_slot_metadata)
        self.add_btn.clicked.connect(self._add_or_update_keyword)
        self.del_btn.clicked.connect(self._delete_selected)
        self.btn_reset.clicked.connect(self._reset_to_factory)

        # the HDU picker chooses what is shown; the keyword fields are input
        self._factory = snapshot_controls(self, exclude=(self.hdu_combo,))

        # Initial content
        if self.file_path:
            ok = self._load_file(self.file_path)
            if not ok and header is not None:
                self._init_from_header(header)
        elif header is not None:
            self._init_from_header(header)
        else:
            self._init_from_header(fits.Header())

        self.tree.itemChanged.connect(self._on_item_changed)
        self.tree.currentItemChanged.connect(self._on_row_selected)
        self.batch_btn.clicked.connect(self._open_batch_modifier)

    # ---- helpers ----
    def _get_active_doc(self):
        """
        Prefer the explicitly passed active_document; fall back to doc_manager.
        This avoids accidentally selecting the last opened document when MDI focus
        detection is flaky.
        """
        # 1) if caller passed a doc, use it
        if getattr(self, "_active_document", None) is not None:
            return self._active_document

        # 2) otherwise ask the doc manager
        try:
            if self._doc_manager and hasattr(self._doc_manager, "get_active_document"):
                d = self._doc_manager.get_active_document()
                if d is not None:
                    return d
        except Exception:
            pass

        return None

    def _update_multi_hdu_ui(self):
        n = len(self.hdul) if self.hdul else 0
        self.all_hdus_chk.setVisible(n > 1)
        self.btn_reset.setVisible(n > 1)
        # Save writes into the FITS file; an in-memory header has only Save a Copy As
        self.save_btn.setVisible(bool(self.file_path))

    def _reset_to_factory(self):
        restore_controls(self._factory)

    def _on_row_selected(self, curr, prev):
        if not curr:
            return
        self.add_key_edit.setText(curr.text(0))
        self.add_val_edit.setText(curr.text(1))
        self.add_com_edit.setText(curr.text(2))

    def _selected_row_triplet(self) -> Tuple[str, str, str]:
        it = self.tree.currentItem()
        if not it:
            return "", "", ""
        return (it.text(0).strip(), it.text(1), it.text(2))

    def _open_batch_modifier(self):
        key, val, com = self._selected_row_triplet()
        it = self.tree.currentItem()
        orig = it.data(1, Qt.ItemDataRole.UserRole) if it else None
        if isinstance(orig, str) and orig == val:
            val = BatchFITSHeaderDialog.value_as_typed(orig)
        dlg = BatchFITSHeaderDialog(parent=self,
                                    preset_keyword=key,
                                    preset_value=val,
                                    preset_comment=com)
        dlg.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        dlg.show()

    def _init_from_header(self, header):
        phdu = fits.PrimaryHDU()
        if isinstance(header, fits.Header):
            clean = _drop_invalid_cards(header)
            phdu.header = clean.copy()
        elif isinstance(header, dict):
            for k, v in header.items():
                try:
                    phdu.header[k] = v
                except Exception:
                    pass
        self.hdul = fits.HDUList([phdu])
        self._baseline = []
        self._file_sig = None
        self._refresh_hdu_combo()
        self._populate_tree_from_header(phdu.header)
        self._set_dirty(False)

    def _apply_to_slot_metadata(self):
        try:
            hdr = self.hdul[self.current_hdu_index].header.copy()
            hdr = _drop_invalid_cards(hdr)
            doc = self._get_active_doc()
            if doc is not None and hasattr(doc, "metadata"):
                doc.metadata["original_header"] = hdr
                if hasattr(doc, "changed"):
                    doc.changed.emit()
        except Exception as e:
            print(f"[FITSModifier] _apply_to_slot_metadata error: {e}")


    def _set_dirty(self, dirty=True):
        self._dirty = dirty
        self.setWindowTitle(self.tr("FITS Header Editor") + (" *" if dirty else ""))

    def _sync_tree_to_header(self):
        if not self.hdul:
            return
        hdr = self.hdul[self.current_hdu_index].header
        self._collect_tree_into_header(hdr)

    def _choose_file(self):
        fn, _ = QFileDialog.getOpenFileName(self, self.tr("Open FITS"), self._last_dir(), self.tr("FITS files (*.fits *.fit *.fts *.fz)"))
        if not fn:
            return
        if not self._ok_to_leave():
            return
        self._load_file(fn)

    def _load_file(self, path) -> bool:
        # Read the headers and close the file at once (never update mode):
        # edits live in memory and reach the disk only through Save.
        try:
            hdus = []
            with fits.open(path, mode='readonly', memmap=False, lazy_load_hdus=False) as f:
                for hdu in f:
                    hdr = fits.Header(hdu.header.cards)   # plain, detached Header
                    # Sanitize to drop invalid cards (e.g. bad TELESCOP); this copies
                    try:
                        hdr = _drop_invalid_cards(hdr)
                    except Exception as e:
                        print(f"[FITSModifier] Header sanitize failed for HDU: {e}")
                        hdr = hdr.copy()
                    hdus.append(_HeaderOnlyHDU(hdr, getattr(hdu, 'name', 'UNKNOWN')))
        except Exception as e:
            self.hdul = None
            self._baseline = []
            self._file_sig = None
            self.file_path = None
            self.path_label.setText(self.tr("(no file)"))
            self.hdu_combo.clear()
            self._update_multi_hdu_ui()
            self._set_dirty(False)
            actions = [Action("open", self.tr("Open Another FITS File…"), "recommended",
                              self.tr("Picks a different FITS file to edit."))]
            if self._fallback_header is not None:
                actions.append(Action("image", self.tr("Edit the Image's Header"), "neutral",
                                      self.tr("Shows the open image's own header (held in "
                                              "memory) instead.")))
            choice = ask_action(
                self, self.tr("Invalid FITS"),
                self.tr("This file does not appear to be a valid FITS:\n\n{0}\n\n{1}").format(path, e),
                actions, icon="error")
            if choice == "open":
                from PyQt6.QtCore import QTimer
                QTimer.singleShot(0, self._choose_file)      # after this load has unwound
            elif choice == "image":
                self._init_from_header(self._fallback_header)
            return False

        self.hdul = hdus
        self._baseline = [h.header.copy() for h in hdus]
        self._file_sig = _file_signature(path)
        self.file_path = path
        self.path_label.setText(path)
        self._save_last_dir(os.path.dirname(path))
        self._refresh_hdu_combo()

        # Use the sanitized header for the current HDU
        hdr = self.hdul[self.current_hdu_index].header
        self._populate_tree_from_header(hdr)
        self._set_dirty(False)
        return True


    def _reload(self):
        if not self.hdul and not self.file_path:
            return
        if not self._ok_to_leave():
            return
        if self.file_path:
            self._load_file(self.file_path)
        else:
            # back to the image's own header, as when the editor opened
            self._init_from_header(self._fallback_header if self._fallback_header is not None
                                   else fits.Header())

    def _ok_to_leave(self) -> bool:
        """Before unsaved edits would be dropped (close, Reload, Open FITS…):
        ask Save / Discard / Cancel. True means go ahead."""
        if not self._dirty:
            return True
        if self.file_path:
            text = self.tr("The header changes are not saved to {0} yet. "
                           "Save them?").format(os.path.basename(self.file_path))
            save_a = Action("save", self.tr("Save"), "recommended",
                            self.tr("Writes the changes into {0}, then carries on."
                                    ).format(os.path.basename(self.file_path)))
        else:
            text = self.tr("The header changes are not saved yet. Save them to a new file?")
            save_a = Action("save", self.tr("Save to a New File…"), "recommended",
                            self.tr("Saves a copy with these changes, then carries on."))
        clicked = ask_action(self, self.tr("Unsaved Header Changes"), text, [
            save_a,
            Action("discard", self.tr("Discard Changes"), "risky",
                   self.tr("Drops the header changes made here.")),
        ])
        if clicked == "save":
            return bool(self._save_in_place())
        return clicked == "discard"

    def _refresh_hdu_combo(self):
        self.hdu_combo.blockSignals(True)
        self.hdu_combo.clear()
        for i, hdu in enumerate(self.hdul):
            name = getattr(hdu, 'name', 'UNKNOWN')
            self.hdu_combo.addItem(f"{i}: {name}")
        self.hdu_combo.setCurrentIndex(0)
        self.current_hdu_index = 0
        self.hdu_combo.blockSignals(False)
        self._update_multi_hdu_ui()

    def _on_hdu_changed(self, idx):
        if not self.hdul or not (0 <= int(idx) < len(self.hdul)):
            return   # combo cleared after a failed open
        self.current_hdu_index = int(idx)
        hdr = self.hdul[self.current_hdu_index].header
        hdr = _drop_invalid_cards(hdr)
        self._populate_tree_from_header(hdr)

    def _populate_tree_from_header(self, header: fits.Header):
        self._populating = True
        try:
            self.tree.blockSignals(True)
            self.tree.clear()
            for card in header.cards:
                key = card.keyword
                orig = None
                if key in ("HISTORY", "COMMENT"):
                    # show the line's text: shown blank, any edit then saved
                    # the header without a single HISTORY/COMMENT line
                    val = str(card.value)
                    com = ""
                else:
                    try:
                        orig = card.value
                        val = self._val_to_str(orig)
                        com = card.comment or ""
                    except VerifyError as e:
                        print(f"[FITSModifier] Skipping invalid card {key!r}: {e}")
                        continue  # Don't add this card to the tree
                it = QTreeWidgetItem([key, val, com])
                it.setFlags(it.flags() | Qt.ItemFlag.ItemIsEditable)
                if orig is not None:
                    try:  # so an untouched value keeps its type (see _collect_tree_into_header)
                        it.setData(1, Qt.ItemDataRole.UserRole, orig)
                    except Exception:
                        pass
                self.tree.addTopLevelItem(it)
            self.tree.resizeColumnToContents(0)
        finally:
            self.tree.blockSignals(False)
            self._populating = False



    def _collect_tree_into_header(self, header: fits.Header):
        new_header = fits.Header()
        for i in range(self.tree.topLevelItemCount()):
            it = self.tree.topLevelItem(i)
            key = (it.text(0) or "").strip()
            val_txt = it.text(1)
            com = it.text(2)
            if not key:
                continue
            if key in ("HISTORY", "COMMENT"):
                if key == "HISTORY" and val_txt:
                    new_header.add_history(val_txt)
                elif key == "COMMENT" and val_txt:
                    new_header.add_comment(val_txt)
                else:
                    if key == "COMMENT" and not val_txt and com:
                        new_header.add_comment(com)
                continue
            try:
                # an untouched value keeps its type: text '0012' stays text
                orig = it.data(1, Qt.ItemDataRole.UserRole)
                if orig is not None and val_txt == self._val_to_str(orig):
                    val = orig
                else:
                    val = self._parse_val(val_txt)
                new_header[key] = (val, com if com else None)
            except Exception:
                new_header[key] = (val_txt, com if com else None)

        header.clear()
        header.update(new_header)




    def _on_item_changed(self, item, column):
        if self._populating:
            return
        self._sync_tree_to_header()
        self._set_dirty(True)

    def _edited_primary_header(self) -> fits.Header:
        """Header we’ll write back out (primary HDU for single-image saves)."""
        if self.hdul is not None and len(self.hdul) > 0:
            return self.hdul[self._image_hdu_index()].header.copy()
        if isinstance(self._fallback_header, fits.Header):
            return self._fallback_header.copy()
        return fits.Header()

    def _image_hdu_index(self) -> int:
        """The HDU holding the image: 0, unless the primary is empty (as in .fz)."""
        for i, hdu in enumerate(self.hdul or []):
            try:
                h = hdu.header
                if (int(h.get("NAXIS", 0) or 0) > 0
                        and str(h.get("XTENSION", "IMAGE")).strip().upper() == "IMAGE"):
                    return i
            except Exception:
                pass
        return 0

    def _changed_headers(self):
        """Per HDU: its edited header if that differs from the file's, else None."""
        out = []
        for i, hdu in enumerate(self.hdul or []):
            base = self._baseline[i] if i < len(self._baseline) else None
            try:
                same = base is not None and hdu.header.tostring() == base.tostring()
            except Exception:
                same = False
            out.append(None if same else hdu.header)
        return out

    def _active_doc(self):
        return self._doc_manager.get_active_document() if self._doc_manager else None

    def _header_for_topdown_rows(self, edited_hdr, height):
        """(header, file_is_bottom_up): the edited header turned to describe
        top-down rows the way load_image turned the file's. The file's header
        as read decides, not as edited here: a ROWORDER or PROGRAM edit re-tags
        (as Save does) and must never re-order a copy's rows or mirror its WCS."""
        idx = self._image_hdu_index()
        as_read = self._baseline[idx] if idx < len(self._baseline) else edited_hdr
        _img, as_read_td = _apply_roworder_flip(np.zeros((height, 1), np.float32), as_read)
        if as_read_td is as_read:   # a new header only when it flipped
            return edited_hdr, False
        hdr = _flip_vertical_wcs_header(edited_hdr, height)
        hdr["ROWORDER"] = (as_read_td["ROWORDER"], as_read_td.comments["ROWORDER"])
        return hdr, True

    # 1) Change _write_to_path to optionally NOT touch the active doc
    def _write_to_path(self, out_path: str, *, update_doc_metadata: bool = True) -> bool:
        """
        Save the active document’s pixels with the edited header to `out_path`
        using legacy.save_image.

        If update_doc_metadata=False, this is a pure 'Save Copy' and we leave the
        active document + dialog state untouched (no open, no rename).
        """
        # the image this editor was opened from, not whichever is active now
        doc = self._get_active_doc()
        # A FITS file opened here that is not that image's own file: the copy
        # gets the file's own pixels, not the image's.
        if self.file_path and not _same_path(
                self.file_path, doc.metadata.get("file_path") if doc is not None else None):
            return self._write_copy_of_file(out_path)
        if doc is None or doc.image is None:
            from setiastro.saspro.widgets.action_prompt import offer_open_image
            offer_open_image(self, self.tr("No Image"))
            return False

        edited_hdr = self._edited_primary_header()
        save_hdr, bottom_up = edited_hdr, False
        if self.file_path:
            # The header shown is the image's own FITS file as stored. load_image
            # turned a BOTTOM-UP file's pixels top-down, so turn its header (WCS,
            # ROWORDER) the same way; a FITS copy then goes back BOTTOM-UP like
            # the file, as Save As does.
            save_hdr, bottom_up = self._header_for_topdown_rows(edited_hdr, doc.image.shape[0])

        # pick format from the extension (fallback to doc’s current)
        ext = os.path.splitext(out_path)[1].lower().lstrip(".")
        if not ext:
            ext = doc.metadata.get("original_format", "fits")
            out_path = out_path + f".{ext}"

        bit_depth = doc.metadata.get("bit_depth")
        is_mono   = doc.metadata.get("is_mono", (doc.image.ndim == 2))
        image_meta = doc.metadata.get("image_meta")
        file_meta  = doc.metadata.get("file_meta")

        try:
            legacy_save_image(
                img_array=doc.image,
                filename=out_path,
                original_format=ext,
                bit_depth=bit_depth,
                original_header=save_hdr,
                is_mono=is_mono,
                image_meta=image_meta,
                file_meta=file_meta,
                fits_bottom_up=bottom_up,   # FITS only; other formats stay top-down
            )
        except Exception as e:
            QMessageBox.critical(self, self.tr("Save Error"), self.tr("Could not save:\n{0}").format(e))
            return False

        if update_doc_metadata:
            # Only in true “Save” (not Save As copy)
            self.file_path = out_path
            self.path_label.setText(out_path)
            doc.metadata["file_path"] = out_path
            doc.metadata["original_format"] = ext
            doc.metadata["original_header"] = save_hdr
            doc.changed.emit()
            self._set_dirty(False)

        return True


    def _write_copy_of_file(self, out_path: str) -> bool:
        """Save a Copy As for the FITS file opened here: its own pixels with
        the edited header(s). FITS out: the file's bytes, every data unit as it
        is. Other formats: the pixels as load_image reads them."""
        src = self.file_path
        if not os.path.splitext(out_path)[1]:
            out_path += next((e for e in _FITS_EXTS if src.lower().endswith(e)), ".fits")
        try:
            if _looks_like_fits(out_path):
                _write_fits_with_headers(src, out_path, self._changed_headers())
            else:
                img, _hdr, bit_depth, is_mono = legacy_load_image(src)[:4]
                if img is None:
                    raise ValueError(f"could not read the pixels of {src}")
                # load_image turned a BOTTOM-UP file top-down: turn its header the same way
                hdr, _bu = self._header_for_topdown_rows(self._edited_primary_header(), img.shape[0])
                ext = os.path.splitext(out_path)[1].lower().lstrip(".")
                legacy_save_image(
                    img_array=img,
                    filename=out_path,
                    original_format=ext,
                    bit_depth=bit_depth,
                    original_header=hdr,
                    is_mono=is_mono,
                )
        except Exception as e:
            QMessageBox.critical(self, self.tr("Save Error"), self.tr("Could not save:\n{0}").format(e))
            return False
        return True

    def _save_in_place(self) -> bool:
        """Save: write the edited header(s) into the FITS file opened here.
        Only header bytes change; every data unit is copied as it is."""
        if not self.file_path:
            # No FITS file open (the header is the image's own, in memory):
            # a copy is the only place these edits can go.
            return self._save_as_copy()
        path = self.file_path
        if _file_signature(path) != self._file_sig:
            choice = ask_action(
                self, self.tr("File Changed"),
                self.tr("{0} changed on disk after it was opened here. Saving replaces "
                        "its header with the one shown here.").format(os.path.basename(path)),
                [Action("copy", self.tr("Save a Copy Instead…"), "recommended",
                        self.tr("Writes the changes to a new file; {0} stays as it is now."
                                ).format(os.path.basename(path))),
                 Action("anyway", self.tr("Save Anyway"), "risky",
                        self.tr("Writes the header shown here into {0}; header changes made "
                                "to the file since it was opened here are lost."
                                ).format(os.path.basename(path)))])
            if choice == "copy":
                return self._save_as_copy()
            if choice != "anyway":
                return False

        changed = self._changed_headers()
        kept = set()
        for base, new in zip(self._baseline, changed):
            if new is not None:
                kept |= _data_keyword_edits(base, new)
        idx = self.current_hdu_index
        if any(h is not None for h in changed):
            try:
                _write_fits_with_headers(path, path, changed)
            except Exception as e:
                QMessageBox.critical(self, self.tr("Save Error"), self.tr("Could not save:\n{0}").format(e))
                return False
            print(f"[FITSModifier] Saved header(s) to {path}")
        # show what the file holds now (kept data keywords, no stale CHECKSUM)
        self._load_file(path)
        if 0 < idx < self.hdu_combo.count():
            self.hdu_combo.setCurrentIndex(idx)
        if kept:
            QMessageBox.information(
                self, self.tr("Header Saved"),
                self.tr("These keywords describe how the pixel data is stored, so the file keeps "
                        "its own values for them:\n{0}").format(", ".join(sorted(kept))))
        return True


    def _save_as_copy(self) -> bool:
        last = self._settings().value("fits_modifier/last_dir", "", type=str) or ""
        path, _ = QFileDialog.getSaveFileName(
            self, self.tr("Save Image As"),
            last,
            self.tr("FITS (*.fits *.fit);;TIFF (*.tif *.tiff);;PNG (*.png);;JPEG (*.jpg *.jpeg);;XISF (*.xisf)")
        )
        if not path:
            return False
        ok = self._write_to_path(path, update_doc_metadata=False)  # <<— key change
        if ok:
            self._save_last_dir(os.path.dirname(path))
            if not self.file_path:
                self._set_dirty(False)   # the in-memory header's only save is a copy
            # Optional: toast confirmation only
            QMessageBox.information(self, self.tr("Saved Copy"), self.tr("Saved a copy to:\n{0}").format(path))
        return bool(ok)


    def _save_to_path(self, path: str) -> bool:
        """Write image+updated header to 'path' using legacy save if available; else fall back to astropy."""
        try:
            hdr = self.hdul[self.current_hdu_index].header.copy()
        except Exception:
            hdr = fits.Header()

        img, bit_depth, is_mono, src = self._grab_image_for_save(self.file_path)

        # Prefer legacy save_image if available and we have image data
        if legacy_save_image and img is not None:
            try:
                if bit_depth is not None and is_mono is not None:
                    legacy_save_image(path, img, hdr, bit_depth=bit_depth, is_mono=is_mono)
                else:
                    # permissive fallback if legacy signature is simpler
                    legacy_save_image(path, img, hdr)
                return True
            except TypeError:
                # Try positional signature: (path, img, hdr, bit_depth, is_mono)
                try:
                    legacy_save_image(path, img, hdr, bit_depth, is_mono)
                    return True
                except Exception:
                    pass
            except Exception:
                pass

        # Fall back: write a FITS with astropy
        try:
            phdu = fits.PrimaryHDU(data=img, header=hdr)
            hdul = fits.HDUList([phdu])
            hdul.writeto(path, overwrite=True)
            return True
        except Exception:
            return False

    def _grab_image_for_save(self, fallback_path: Optional[str]):
        doc = self._get_active_doc()   # <— new
        img = getattr(doc, "image", None) if doc is not None else None
        bit_depth = (doc.metadata.get("bit_depth") if (doc and hasattr(doc, "metadata")) else None)
        is_mono = (doc.metadata.get("is_mono") if (doc and hasattr(doc, "metadata")) else None)
        src = ((doc.metadata.get("file_path") if (doc and hasattr(doc, "metadata")) else None) 
            or fallback_path)

        if img is None and src and legacy_load_image:
            try:
                # common signature from your WIMI usage
                img, orig_hdr, bit_depth, is_mono = legacy_load_image(src)
            except TypeError:
                # try alternate signatures
                try:
                    img, orig_hdr = legacy_load_image(src)
                except Exception:
                    pass
            except Exception:
                pass

        # As a last resort, use data from opened HDUList if present
        if img is None and self.hdul is not None:
            try:
                img = self.hdul[0].data
            except Exception:
                pass

        return img, bit_depth, is_mono, src

    def _add_or_update_keyword(self):
        key = self.add_key_edit.text().strip()
        if not key:
            point_at(self.add_key_edit, self.tr("Type a keyword here first, or click a row in the "
                                                "list above to fill it in."))
            return
        val = self.add_val_edit.text()
        com = self.add_com_edit.text()
        try:
            parsed_val = self._parse_val(val)
        except Exception:
            parsed_val = val  # leave as string if parsing fails

        targets = range(len(self.hdul)) if self.all_hdus_chk.isChecked() and self.hdul else [self.current_hdu_index]
        for idx in targets:
            hdr = self.hdul[idx].header
            hdr[key] = (parsed_val, com if com else None)

        # always: a stale tree's next cell edit would rebuild the header without it
        self._populate_tree_from_header(self.hdul[self.current_hdu_index].header)
        self._set_dirty(True)

    def _delete_selected(self):
        items = self.tree.selectedItems()
        if not items:
            point_at(self.tree, self.tr("Click the row you want to delete in this list first."))
            return
        targets = range(len(self.hdul)) if self.all_hdus_chk.isChecked() and self.hdul else [self.current_hdu_index]
        for it in items:
            key = it.text(0).strip()
            for idx in targets:
                hdr = self.hdul[idx].header
                if key in ("HISTORY", "COMMENT"):
                    rebuilt = fits.Header()
                    for c in hdr.cards:
                        if c.keyword == key:
                            if (key == "HISTORY" and c.value == it.text(1)) or \
                               (key == "COMMENT" and (c.value == it.text(1) or c.comment == it.text(2))):
                                continue
                        rebuilt.append(c)
                    hdr.clear(); hdr.update(rebuilt)
                else:
                    if key in hdr:
                        del hdr[key]
        self._populate_tree_from_header(self.hdul[self.current_hdu_index].header)
        self._set_dirty(True)

    # ---- value parsing helpers ----
    def _parse_val(self, s: str):
        if s is None:
            return ""
        t = s.strip()
        if t.lower() in ("true", "t"): return True
        if t.lower() in ("false", "f"): return False
        if t.lower() in ("nan",): return np.nan
        try:
            if t.startswith("0x"):
                return int(t, 16)
            return int(t)
        except ValueError:
            pass
        try:
            return float(t)
        except ValueError:
            pass
        if (t.startswith('"') and t.endswith('"')) or (t.startswith("'") and t.endswith("'")):
            return t[1:-1]
        return t

    def _val_to_str(self, v):
        if isinstance(v, (float, np.floating)) and np.isnan(v):
            return "nan"
        return str(v)

    def reject(self):
        # Esc lands here, and so does the window's X (QDialog.closeEvent calls
        # reject() and keeps the dialog open if it is still visible after).
        # No file is held open, so there is nothing else to close.
        if not self._ok_to_leave():
            return
        self._set_dirty(False)   # asked once; don't ask again on the way out
        super().reject()

    # ---- QSettings helpers ----
    def _settings(self):
        return self.parent().settings if (self.parent() and hasattr(self.parent(), "settings")) else QSettings()
    def _last_dir(self):
        return self._settings().value("fits_modifier/last_dir", "", type=str) or ""
    def _save_last_dir(self, d):
        self._settings().setValue("fits_modifier/last_dir", d)


class BatchFITSHeaderDialog(QDialog):
    def __init__(self, parent=None, preset_keyword: str = "", preset_value: str = "", preset_comment: str = ""):
        super().__init__(parent)
        self.setWindowTitle(self.tr("Batch Modify FITS Headers"))
        self.setWindowFlag(Qt.WindowType.Window, True)
        import platform
        if platform.system() == "Darwin":
            self.setWindowFlag(Qt.WindowType.Tool, True)  
        self.setWindowModality(Qt.WindowModality.NonModal)
        self.setModal(False)
        self.resize(760, 560)

        self.files = []
        self._headers = []      # the listed file's headers, one per HDU
        self._main_hdu = 0
        self._picked = None     # (keyword, value text) as last filled in from the list

        v = QVBoxLayout(self)

        row1 = QHBoxLayout()
        self.files_edit = QLineEdit(); self.files_edit.setPlaceholderText(self.tr("No files selected"))
        self.files_edit.setReadOnly(True)   # a summary only: the files come from Choose FITS Files…
        self.pick_btn = QPushButton(self.tr("Choose FITS Files…"))
        self.pick_btn.setToolTip(self.tr("Pick the FITS files to change. They are edited in place, "
                                         "so keep a backup."))
        row1.addWidget(self.files_edit, 1); row1.addWidget(self.pick_btn)

        # the header of one of the files, to pick the keyword from
        row_hdr = QHBoxLayout()
        file_tip = self.tr("Whose header the list shows: the first file's, until you pick "
                           "another here. Run still changes every selected file.")
        self.lbl_list_file = QLabel(self.tr("Header of:"))
        self.lbl_list_file.setToolTip(file_tip)
        self.list_file_combo = QComboBox()
        self.list_file_combo.setToolTip(file_tip)
        self.list_file_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.list_file_combo.setMinimumContentsLength(20)
        self.list_file_combo.setEnabled(False)
        self.find_edit = QLineEdit()
        self.find_edit.setPlaceholderText(self.tr("Search keywords, values and comments…"))
        self.find_edit.setClearButtonEnabled(True)
        row_hdr.addWidget(self.lbl_list_file)
        row_hdr.addWidget(self.list_file_combo, 1)
        row_hdr.addWidget(self.find_edit, 1)

        self.tree = QTreeWidget()
        self.tree.setColumnCount(3)
        self.tree.setHeaderLabels([self.tr("Keyword"), self.tr("Value"), self.tr("Comment")])
        self.tree.setAlternatingRowColors(True)
        self.tree.setRootIsDecorated(False)
        self.tree.setUniformRowHeights(True)
        self.tree.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.tree.setToolTip(self.tr("Click a row to copy it into the fields below. Double-click "
                                     "it to start typing the new value. Keywords that describe how "
                                     "the pixel data is stored are not listed."))

        row2 = QHBoxLayout()
        self.key_edit = QLineEdit(); self.key_edit.setPlaceholderText(self.tr("KEYWORD"))
        self.val_edit = QLineEdit(); self.val_edit.setPlaceholderText(self.tr("Value"))
        self.com_edit = QLineEdit(); self.com_edit.setPlaceholderText(self.tr("Comment (optional)"))
        self.key_edit.setToolTip(self.tr("Keyword to change in every selected file, e.g. OBJECT "
                                         "or FILTER."))
        self.val_edit.setToolTip(self.tr(
            "Value to write in Add/Update mode; put text in quotes to keep a number as text. Delete "
            "mode ignores it, except for HISTORY or COMMENT: then only lines with this text go "
            "(leave value and comment blank to remove all)."))
        row2.addWidget(self.key_edit); row2.addWidget(self.val_edit); row2.addWidget(self.com_edit)

        row3 = QHBoxLayout()
        self.mode_combo = QComboBox()
        self.mode_combo.addItem(self.tr("Add/Update"), "Add/Update")
        self.mode_combo.addItem(self.tr("Delete"), "Delete")
        self.mode_combo.setToolTip(self.tr("Add/Update writes the keyword into each file; Delete "
                                           "removes it."))
        self.all_hdus_chk = QCheckBox(self.tr("Apply to all HDUs"))
        self.all_hdus_chk.setToolTip(self.tr("Change every HDU (extension) in each file, not only "
                                             "the primary header."))
        self.add_if_missing_chk = QCheckBox(self.tr("Add if missing (for Add/Update)"))
        self.add_if_missing_chk.setChecked(True)
        self.add_if_missing_chk.setToolTip(self.tr("Ticked, files without the keyword get it added. "
                                                   "Unticked, only files that already have it are changed."))
        row3.addWidget(self.mode_combo)
        row3.addWidget(self.all_hdus_chk)
        row3.addWidget(self.add_if_missing_chk)
        row3.addStretch()

        row4 = QHBoxLayout()
        self.run_btn = QPushButton(self.tr("Run"))
        self.run_btn.setToolTip(self.tr("Edit the selected files on disk now. This cannot be undone."))
        self.reset_btn = make_reset_button(self)
        self.close_btn = QPushButton(self.tr("Close"))
        row4.addStretch(); row4.addWidget(self.run_btn); row4.addWidget(self.reset_btn); row4.addWidget(self.close_btn)

        # Enter in a field presses no button: Qt would pick Reset, and Run can't be undone
        for btn in (self.pick_btn, self.run_btn, self.reset_btn, self.close_btn):
            btn.setAutoDefault(False)

        v.addLayout(row1)
        v.addLayout(row_hdr)
        v.addWidget(self.tree, 1)
        v.addLayout(row2)
        v.addLayout(row3)
        v.addLayout(row4)
        # files and the keyword / value / comment are line edits (input), not captured;
        # the file picker only chooses what the list shows
        self._factory = snapshot_controls(self, exclude=(self.list_file_combo,))

        if preset_keyword:
            self.key_edit.setText(preset_keyword)
        if preset_value:
            self.val_edit.setText(preset_value)
        if preset_comment:
            self.com_edit.setText(preset_comment)

        self.pick_btn.clicked.connect(self._pick_files)
        self.run_btn.clicked.connect(self._run)
        self.reset_btn.clicked.connect(self._reset_to_factory)
        self.close_btn.clicked.connect(self.close)
        self.list_file_combo.currentIndexChanged.connect(self._load_list)
        self.find_edit.textChanged.connect(self._filter_list)
        self.all_hdus_chk.toggled.connect(self._fill_list)
        self.tree.currentItemChanged.connect(self._use_row)
        self.tree.itemClicked.connect(self._use_row)   # a second click on the same row
        self.tree.itemDoubleClicked.connect(self._edit_row_value)

        self._list_note(self.tr("Choose FITS files, and the keywords in the first one's header "
                                "are listed here."))

    def _reset_to_factory(self):
        restore_controls(self._factory)

    def _settings(self):
        return self.parent().settings if (self.parent() and hasattr(self.parent(), "settings")) else QSettings()

    def _pick_files(self):
        last = self._settings().value("fits_modifier/batch_dir", "", type=str) or ""
        files, _ = QFileDialog.getOpenFileNames(self, self.tr("Select FITS files"), last, self.tr("FITS files (*.fits *.fit *.fts *.fz)"))
        if not files:
            return
        self.files = files
        self.files_edit.setText(self.tr("{0} files selected").format(len(files)))
        self._settings().setValue("fits_modifier/batch_dir", os.path.dirname(files[0]))

        self.list_file_combo.blockSignals(True)
        self.list_file_combo.clear()
        self.list_file_combo.addItems([os.path.basename(f) for f in files])
        self.list_file_combo.setCurrentIndex(0)
        self.list_file_combo.setEnabled(len(files) > 1)
        self.list_file_combo.blockSignals(False)
        self._load_list()

    # ---- the list of header keywords ----
    def _listed_path(self):
        i = self.list_file_combo.currentIndex()
        return self.files[i] if 0 <= i < len(self.files) else None

    def _list_note(self, text):
        """Show one line of text in place of the keywords."""
        self.tree.clear()
        it = QTreeWidgetItem([text])
        it.setFlags(Qt.ItemFlag.NoItemFlags)
        self.tree.addTopLevelItem(it)
        it.setFirstColumnSpanned(True)

    def _load_list(self, *_):
        """Read the picked file's headers and list them."""
        path = self._listed_path()
        if path is None:
            return
        try:
            self._headers, self._main_hdu = _read_headers(path)
        except Exception as e:
            print(f"[Batch FITS] Could not read the header of {path}: {e}")
            self._headers, self._main_hdu = [], 0
            self._list_note(self.tr("This file's header could not be read: {0}").format(e))
            return
        self._fill_list()

    def _fill_list(self, *_):
        """List the headers Run would change, keeping the current keyword's row."""
        if not self._headers:
            return
        cur = self.tree.currentItem()
        keep = cur.text(0) if cur else self.key_edit.text().strip().upper()
        order = [self._main_hdu]
        if self.all_hdus_chk.isChecked():
            order += [i for i in range(len(self._headers)) if i != self._main_hdu]

        self.tree.blockSignals(True)     # listing a file must not touch the fields below
        try:
            self.tree.clear()
            listed, again = set(), None
            for i in order:
                cards = _listed_cards(self._headers[i].header)
                for key, val, com in cards:
                    # a keyword found in several HDUs is listed once
                    tag = (key, str(val)) if key in ("HISTORY", "COMMENT") else key
                    if i != self._main_hdu and tag in listed:
                        continue
                    it = QTreeWidgetItem([key, str(val), com])
                    it.setData(1, Qt.ItemDataRole.UserRole, val)
                    self.tree.addTopLevelItem(it)
                    if again is None and key == keep:
                        again = it
                listed.update((k, str(v)) if k in ("HISTORY", "COMMENT") else k
                              for k, v, _c in cards)
            self.tree.resizeColumnToContents(0)
            self.tree.setColumnWidth(1, max(self.tree.columnWidth(1), 240))
            if self.tree.topLevelItemCount() == 0:
                self._list_note(self.tr("This file's header has no keywords that can be changed "
                                        "here. You can still add one below."))
            elif again is not None:
                self.tree.setCurrentItem(again)
        finally:
            self.tree.blockSignals(False)
        self._filter_list()

    def _filter_list(self, *_):
        if not self._headers:
            return   # only the note is shown
        words = self.find_edit.text().lower().split()
        for i in range(self.tree.topLevelItemCount()):
            it = self.tree.topLevelItem(i)
            if it.flags() == Qt.ItemFlag.NoItemFlags:
                continue
            text = " ".join(it.text(c) for c in range(3)).lower()
            it.setHidden(not all(w in text for w in words))

    def _use_row(self, it, *_):
        """Copy a row into the keyword, value and comment fields."""
        if it is None or it.flags() == Qt.ItemFlag.NoItemFlags:
            return
        key, val = it.text(0), it.data(1, Qt.ItemDataRole.UserRole)
        text = it.text(1)
        if isinstance(val, str) and key not in ("HISTORY", "COMMENT"):
            text = self.value_as_typed(val)
        for edit, text_ in ((self.key_edit, key), (self.val_edit, text), (self.com_edit, it.text(2))):
            edit.setText(text_)
            edit.setCursorPosition(0)
        self._picked = (key, text)

    def _edit_row_value(self, it, *_):
        if it is None or it.flags() == Qt.ItemFlag.NoItemFlags:
            return
        self.val_edit.setFocus(Qt.FocusReason.OtherFocusReason)
        self.val_edit.selectAll()

    @classmethod
    def value_as_typed(cls, text: str) -> str:
        """`text` as it has to be typed to stay text: '0012' needs its quotes,
        or it would be written as the number 12."""
        back = cls._parse_val(text)
        return text if isinstance(back, str) and back == text else f"'{text}'"

    @staticmethod
    def _parse_val(s: str):
        t = (s or "").strip()
        if t == "": return ""
        if t.lower() in ("true", "t"): return True
        if t.lower() in ("false", "f"): return False
        if t.lower() in ("nan",): return np.nan
        try:
            if t.startswith("0x"):
                return int(t, 16)
            return int(t)
        except ValueError:
            pass
        try:
            return float(t)
        except ValueError:
            pass
        if (t.startswith('"') and t.endswith('"')) or (t.startswith("'") and t.endswith("'")):
            return t[1:-1]
        return t

    def _run(self):
        if not self.files:
            point_at(self.pick_btn, self.tr("Click Choose FITS Files… and select the files to "
                                            "change first."))
            return
        key = self.key_edit.text().strip()
        if not key:
            point_at(self.key_edit, self.tr("Type a keyword here first, or click a row in the "
                                            "list above to fill it in."))
            return
        if _is_data_keyword(key):
            point_at(self.key_edit, self.tr("{0} describes how the pixel data is stored, so it "
                                            "can't be changed here.").format(key.upper()))
            return

        mode = self.mode_combo.currentData()
        apply_all_hdus = self.all_hdus_chk.isChecked()
        add_if_missing = self.add_if_missing_chk.isChecked()
        com = self.com_edit.text().strip()
        value_txt = self.val_edit.text()
        is_text_line = key.upper() in ("HISTORY", "COMMENT")

        # A row was picked and its value left alone: one file's DATE-OBS, say,
        # would silently replace every other file's.
        if (mode != "Delete" and len(self.files) > 1 and not is_text_line
                and self._picked == (key, value_txt)):
            if ask_action(
                    self, self.tr("Value Not Changed"),
                    self.tr("The value is still the one copied from the list:\n\n{0} = {1}\n\n"
                            "Write it to all {2} files? Files with a different value lose theirs, "
                            "and this cannot be undone.").format(key, value_txt, len(self.files)),
                    [Action("write", self.tr("Write to All Files"), "risky")]) != "write":
                self.val_edit.setFocus(Qt.FocusReason.OtherFocusReason)
                self.val_edit.selectAll()
                return

        n_ok, n_err = 0, 0
        for fp in self.files:
            try:
                # Edit detached copies of the headers, then write them back with
                # every data unit copied as it is (astropy's update mode
                # recompresses a quantized .fz image, changing its pixels).
                hdul, main_hdu = _read_headers(fp)
                before = [h.header.tostring() for h in hdul]
                targets = range(len(hdul)) if apply_all_hdus else [main_hdu]
                if mode == "Delete":
                    for i in targets:
                        hdr = hdul[i].header
                        if is_text_line:
                            rebuilt = fits.Header()
                            for c in hdr.cards:
                                if c.keyword == key.upper():
                                    if value_txt and str(c.value) == value_txt:
                                        continue
                                    if (not value_txt) and (not com):
                                        continue
                                    if com and (c.comment == com):
                                        continue
                                rebuilt.append(c)
                            hdr.clear(); hdr.update(rebuilt)
                        else:
                            if key in hdr:
                                del hdr[key]
                else:
                    try:
                        val = value_txt if is_text_line else self._parse_val(value_txt)
                    except Exception:
                        val = value_txt
                    for i in targets:
                        hdr = hdul[i].header
                        if key in hdr or add_if_missing:
                            hdr[key] = (val, com if com else None)
                changed = [h.header if h.header.tostring() != b else None
                           for h, b in zip(hdul, before)]
                if any(c is not None for c in changed):
                    _write_fits_with_headers(fp, fp, changed)
                n_ok += 1
            except Exception as e:
                print(f"[Batch FITS] Error on {fp}: {e}")
                n_err += 1

        self._picked = None
        self._load_list()    # show what the file holds now
        QMessageBox.information(self, self.tr("Batch Complete"), self.tr("Updated {0} file(s); {1} error(s).").format(n_ok, n_err))
