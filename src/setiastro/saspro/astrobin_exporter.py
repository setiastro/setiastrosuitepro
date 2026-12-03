#saspro/astrobin_exporter.py
from __future__ import annotations

import os
from setiastro.saspro.file_utils import is_appledouble
import re
import io
import csv
import webbrowser
import shutil
from typing import List, Dict, Tuple, Optional
from collections import defaultdict
from datetime import datetime, timezone, timedelta

import numpy as np
from astropy.io import fits

from PyQt6.QtCore import Qt, QTimer, QSettings, QCoreApplication
from PyQt6.QtGui import (
    QFontMetrics, QIntValidator, QDoubleValidator,
    QStandardItemModel, QStandardItem
)
from PyQt6.QtWidgets import (
    QDialog, QWidget, QVBoxLayout, QHBoxLayout, QLabel, QLineEdit, QPushButton,
    QGroupBox, QGridLayout, QSplitter, QListWidget, QListWidgetItem, QFileDialog,
    QTreeWidget, QTreeWidgetItem, QHeaderView, QAbstractItemView, QTableWidget,
    QTableWidgetItem, QTextEdit, QDialogButtonBox, QComboBox, QSpinBox, QCheckBox,
    QSpacerItem, QSizePolicy, QStyledItemDelegate, QToolButton, QMessageBox, QCompleter
)
from PyQt6.QtGui import QGuiApplication
from setiastro.saspro.widgets.factory_reset import (
    make_reset_button, snapshot_controls, restore_controls)
from setiastro.saspro.widgets.guide_hint import point_at
from setiastro.saspro.widgets.action_prompt import Action, ask_action

# Optional XISF support (skip .xisf if not importable)
try:
    from setiastro.saspro.legacy.xisf import XISF
except Exception:
    XISF = None  # handled gracefully below


def _tr(text: str) -> str:
    return QCoreApplication.translate("AstrobinExporter", text)

# ---- constants --------------------------------------------------------------

ASTROBIN_FILTER_URL = "https://app.astrobin.com/equipment/explorer/filter?page=1"

# AstroBin "temperature" is ambient air °C and is only accepted in this range.
# https://welcome.astrobin.com/importing-acquisitions-from-csv
_AMBIENT_MIN_C = -88.0
_AMBIENT_MAX_C = 58.0
# FOCTEMP first. A ZWO EAF with no probe reports -127 and NINA still writes it;
# that value is outside the range above, so we fall back to AMBTEMP.
_FOCUSER_TEMP_KEYS = ("FOCTEMP", "FOCUSTEM")
_AMBIENT_KEYS = (
    "AMBTEMP", "AMBIENT", "ATEMP", "AMB-TEMP", "AIRTEMP", "ENVTEMP", "EXTTEMP",
)


def _finite_float(x) -> Optional[float]:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    if v != v or v == float("inf") or v == float("-inf"):
        return None
    return v


def plausible_ambient_c(x) -> Optional[float]:
    """Ambient °C inside AstroBin's accepted range, otherwise None."""
    v = _finite_float(x)
    if v is None or v < _AMBIENT_MIN_C or v > _AMBIENT_MAX_C:
        return None
    return v


def _header_ambient_key(header, keys) -> Optional[float]:
    for key in keys:
        try:
            present = key in header
        except Exception:
            present = False
        if not present:
            continue
        v = plausible_ambient_c(header.get(key))
        if v is not None:
            return v
    return None


def ambient_celsius_from_header(header) -> Optional[float]:
    """°C for the AstroBin temperature column, or None.

    Uses FOCTEMP / FOCUSTEM when the value is inside AstroBin's ambient range.
    Otherwise falls back to AMBTEMP (and the other air-temperature keywords),
    which drops the ZWO EAF sentinel -127.
    """
    if header is None:
        return None
    foc = _header_ambient_key(header, _FOCUSER_TEMP_KEYS)
    if foc is not None:
        return foc
    return _header_ambient_key(header, _AMBIENT_KEYS)

# Try to honor your project path name if present; otherwise, fall back next to this file.


# ---- delegates / completer -------------------------------------------------

class _IdOnlyCompleter(QCompleter):
    """
    Shows 'ID — Brand — Name' in the popup, but inserts only the numeric ID.
    """
    def pathFromIndex(self, index):
        return index.data(Qt.ItemDataRole.UserRole) or super().pathFromIndex(index)

class _AstrobinIdDelegate(QStyledItemDelegate):
    """
    QLineEdit with int validator + optional completer for the AstroBin ID column.
    """
    def __init__(self, parent=None, completer: Optional[QCompleter] = None):
        super().__init__(parent)
        self._completer = completer

    def createEditor(self, parent, option, index):
        editor = QLineEdit(parent)
        editor.setPlaceholderText(self.tr("e.g. 4408"))
        editor.setValidator(QIntValidator(1, 999_999_999, editor))
        if self._completer is not None:
            editor.setCompleter(self._completer)
        return editor

# ---- Filter ID editor ------------------------------------------------------



class FilterIdDialog(QDialog):
    """
    Editable table: local filter name ↔ AstroBin numeric ID.
    Loads/saves mapping in QSettings key: astrobin_exporter/filter_map
    Also supports an offline CSV for ID lookup / completion.
    """

    BLANK_ROWS = 6

    def __init__(self, parent, filters_in_data: List[str], settings: QSettings,
                 current_map: Optional[Dict[str, str]] = None,
                 offline_csv_default: Optional[str] = None):
        super().__init__(parent)
        self.setWindowTitle(self.tr("AstroBin Filter IDs"))
        self.settings = settings
        self._offline_csv_default = offline_csv_default
        base_names = sorted({f for f in (filters_in_data or []) if f and f != "Unknown"}, key=str.lower)
        stored_map = self._load_mapping()
        if current_map:
            stored_map = {**stored_map, **current_map}
        all_names = sorted(set(base_names) | set(stored_map.keys()), key=str.lower)

        root = QVBoxLayout(self)

        # Help row
        help_row = QHBoxLayout()
        help_label = QLabel(self.tr("Type each filter name as your FITS headers write it, "
                                    "then its AstroBin ID. Click a cell to edit it."))
        help_btn = QToolButton(self)
        help_btn.setText("?")
        help_btn.setToolTip(self.tr("Open AstroBin Equipment Explorer (Filters)"))
        help_btn.clicked.connect(lambda: webbrowser.open(ASTROBIN_FILTER_URL))

        self.load_db_btn = QPushButton(self)
        self.load_db_btn.setToolTip(self.tr(
            "Load a CSV of AstroBin filters (columns id, brand, name) so ID cells suggest "
            "matches as you type. Once it is loaded, this button searches it."))
        self.load_db_btn.clicked.connect(self._on_offline_action)

        help_row.addWidget(help_label)
        help_row.addStretch(1)
        help_row.addWidget(self.load_db_btn)
        help_row.addWidget(help_btn)
        root.addLayout(help_row)

        # Table
        self.table = QTableWidget(self)
        self.table.setColumnCount(2)
        self.table.setHorizontalHeaderLabels([self.tr("Filter name"), self.tr("AstroBin ID")])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.AllEditTriggers)
        self.table.setToolTip(self.tr(
            "Filter names must match the FILTER value in your headers exactly, including case. "
            "With the offline database loaded, typing in an ID cell lists matching filters."))

        # Offline DB → completer
        self._load_offline_db()
        self._id_completer = self._make_id_completer()
        self.table.setItemDelegateForColumn(1, _AstrobinIdDelegate(self.table, completer=self._id_completer))
        self._update_offline_button_text()

        # Fill rows
        rows = len(all_names) + self.BLANK_ROWS
        self.table.setRowCount(rows)
        r = 0
        for name in all_names:
            name_item = QTableWidgetItem(name)
            name_item.setFlags(name_item.flags() | Qt.ItemFlag.ItemIsEditable)
            id_item = QTableWidgetItem(str(stored_map.get(name, "")))
            id_item.setFlags(id_item.flags() | Qt.ItemFlag.ItemIsEditable)
            id_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            self.table.setItem(r, 0, name_item)
            self.table.setItem(r, 1, id_item)
            r += 1

        while r < rows:
            self.table.setItem(r, 0, QTableWidgetItem(""))
            self.table.setItem(r, 1, QTableWidgetItem(""))
            self.table.item(r, 0).setFlags(self.table.item(r, 0).flags() | Qt.ItemFlag.ItemIsEditable)
            self.table.item(r, 1).setFlags(self.table.item(r, 1).flags() | Qt.ItemFlag.ItemIsEditable)
            self.table.item(r, 1).setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            r += 1

        root.addWidget(self.table, 1)

        # Row actions
        row_actions = QHBoxLayout()
        self.btn_add = QPushButton(self.tr("Add row"));    self.btn_add.clicked.connect(self._add_row)
        self.btn_del = QPushButton(self.tr("Delete selected")); self.btn_del.clicked.connect(self._delete_selected_rows)
        self.btn_del.setToolTip(self.tr("Remove the selected rows. Ctrl-click or Shift-click "
                                        "rows to select several."))
        row_actions.addWidget(self.btn_add); row_actions.addWidget(self.btn_del); row_actions.addStretch(1)
        root.addLayout(row_actions)

        # OK/Cancel
        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, parent=self)
        btns.accepted.connect(self.accept); btns.rejected.connect(self.reject)
        root.addWidget(btns)

        self.table.setCurrentCell(0, 0)

    # --- settings map helpers ---
    def _load_mapping(self) -> Dict[str, str]:
        self.settings.beginGroup("astrobin_exporter")
        raw = self.settings.value("filter_map", "")
        self.settings.endGroup()
        mapping: Dict[str, str] = {}
        if isinstance(raw, str) and raw:
            for chunk in raw.split(";"):
                if "=" in chunk:
                    k, v = chunk.split("=", 1)
                    k, v = k.strip(), v.strip()
                    if k:
                        mapping[k] = v
        return mapping

    def mapping(self) -> Dict[str, str]:
        mp: Dict[str, str] = {}
        rows = self.table.rowCount()
        for r in range(rows):
            name_item = self.table.item(r, 0)
            id_item = self.table.item(r, 1)
            name = (name_item.text().strip() if name_item else "")
            fid = (id_item.text().strip() if id_item else "")
            if not name:
                continue
            if fid and fid.isdigit():
                mp[name] = fid
        return mp

    def _add_row(self):
        r = self.table.rowCount()
        self.table.insertRow(r)
        self.table.setItem(r, 0, QTableWidgetItem(""))
        self.table.setItem(r, 1, QTableWidgetItem(""))
        # make editable + center the ID
        self.table.item(r, 0).setFlags(self.table.item(r, 0).flags() | Qt.ItemFlag.ItemIsEditable)
        self.table.item(r, 1).setFlags(self.table.item(r, 1).flags() | Qt.ItemFlag.ItemIsEditable)
        self.table.item(r, 1).setTextAlignment(Qt.AlignmentFlag.AlignCenter)
        self.table.scrollToBottom()
        self.table.setCurrentCell(r, 0)

    def _delete_selected_rows(self):
        rows = sorted({i.row() for i in self.table.selectedIndexes()}, reverse=True)
        for r in rows:
            self.table.removeRow(r)

    def save_to_settings(self):
        mp = self.mapping()
        blob = ";".join(f"{k}={v}" for k, v in mp.items())
        self.settings.beginGroup("astrobin_exporter")
        self.settings.setValue("filter_map", blob)
        self.settings.endGroup()

    # --- offline DB (CSV) ---
    def _find_offline_csv(self) -> Optional[str]:
        # 0) explicit override from parent
        if self._offline_csv_default and os.path.isfile(self._offline_csv_default):
            return self._offline_csv_default

        # 1) user-specified in settings
        self.settings.beginGroup("astrobin_exporter")
        saved = self.settings.value("offline_filters_csv", "")
        self.settings.endGroup()
        if isinstance(saved, str) and saved and os.path.isfile(saved):
            return saved

        # 2) module default (if you kept it)
        if os.path.isfile(self._offline_csv_default):
            return self._offline_csv_default
        return None

    def _update_offline_button_text(self):
        self.load_db_btn.setText(self.tr("Search offline DB…") if getattr(self, "_offline_rows", None) else self.tr("Load offline DB…"))

    def _on_offline_action(self):
        if getattr(self, "_offline_rows", None):
            self._open_offline_search()
        else:
            self._browse_offline_db()
            self._id_completer = self._make_id_completer()
            self.table.setItemDelegateForColumn(1, _AstrobinIdDelegate(self.table, completer=self._id_completer))
            self._update_offline_button_text()

    def _browse_offline_db(self):
        path, _ = QFileDialog.getOpenFileName(self, self.tr("Select AstroBin Filters CSV"), "", self.tr("CSV files (*.csv);;All files (*)"))
        if not path:
            return
        self._load_offline_db(path)
        self._id_completer = self._make_id_completer()
        self.table.setItemDelegateForColumn(1, _AstrobinIdDelegate(self.table, completer=self._id_completer))

    def _load_offline_db(self, csv_path: Optional[str] = None) -> List[Dict]:
        if not csv_path:
            csv_path = self._find_offline_csv()
        self._offline_rows = []
        if not csv_path:
            return self._offline_rows

        try:
            with open(csv_path, newline="", encoding="utf-8") as f:
                rdr = csv.DictReader(f)
                for row in rdr:
                    fid = (row.get("id") or "").strip()
                    if not fid.isdigit():
                        continue
                    self._offline_rows.append({
                        "id": fid,
                        "brand": (row.get("brand") or "").strip(),
                        "name": (row.get("name") or "").strip()
                    })
            self.settings.beginGroup("astrobin_exporter")
            self.settings.setValue("offline_filters_csv", csv_path)
            self.settings.endGroup()
        except Exception as e:
            print(f"[WARN] Failed to load offline CSV: {e}")
        return self._offline_rows

    def _make_id_completer(self) -> Optional[QCompleter]:
        rows = getattr(self, "_offline_rows", None) or []
        if not rows:
            return None
        model = QStandardItemModel()
        for r in rows:
            fid = r["id"]; brand = r.get("brand") or ""; name = r.get("name") or ""
            disp = f"{fid} — {brand} — {name}".strip(" —")
            it = QStandardItem(disp)
            it.setData(fid, Qt.ItemDataRole.UserRole)
            model.appendRow(it)
        comp = _IdOnlyCompleter(model, self)
        comp.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        comp.setFilterMode(Qt.MatchFlag.MatchContains)
        comp.setCompletionRole(Qt.ItemDataRole.DisplayRole)
        return comp

    def _open_offline_search(self):
        if not getattr(self, "_offline_rows", None):
            if ask_action(self, self.tr("No DB"), self.tr(
                    "The offline AstroBin filters database isn't loaded yet."),
                    [Action("load", self.tr("Load the Filters CSV…"), "recommended",
                            self.tr("Picks the AstroBin filters CSV, loads it, then opens "
                                    "the search."))], icon="info") != "load":
                return
            self._on_offline_action()
            if not getattr(self, "_offline_rows", None):
                return

        dlg = QDialog(self); dlg.setWindowTitle(self.tr("Search AstroBin Filters (offline)"))
        v = QVBoxLayout(dlg)
        q = QLineEdit(dlg); q.setPlaceholderText(self.tr("Search ID, brand, or name…"))
        v.addWidget(q)

        tbl = QTableWidget(dlg); tbl.setColumnCount(3)
        tbl.setHorizontalHeaderLabels([self.tr("ID"), self.tr("Brand"), self.tr("Name")])
        hdr = tbl.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        tbl.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        tbl.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        tbl.setToolTip(self.tr("Double-click a filter, or select it and click OK, to put its ID "
                               "into the row you had selected."))
        v.addWidget(tbl, 1)

        rows = sorted(self._offline_rows, key=lambda r: (r.get("brand","").lower(), r.get("name","").lower()))
        tbl.setRowCount(len(rows))
        for r, data in enumerate(rows):
            for c, key in enumerate(("id","brand","name")):
                it = QTableWidgetItem(data.get(key,""))
                if c == 0: it.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                tbl.setItem(r, c, it)

        dlg.resize(520, 360)
        tbl.resizeColumnsToContents()
        hdr.resizeSection(0, 90)
        hdr.resizeSection(1, 120)

        def apply_filter(text: str):
            t = (text or "").lower()
            for r in range(tbl.rowCount()):
                row_txt = " ".join((tbl.item(r, c).text() if tbl.item(r, c) else "") for c in range(3)).lower()
                tbl.setRowHidden(r, t not in row_txt)

        q.textChanged.connect(apply_filter)

        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, parent=dlg)
        v.addWidget(btns)
        btns.accepted.connect(dlg.accept)
        btns.rejected.connect(dlg.reject)
        tbl.doubleClicked.connect(lambda *_: dlg.accept())

        if dlg.exec() == QDialog.DialogCode.Accepted:
            r = tbl.currentRow()
            if r >= 0:
                fid = tbl.item(r, 0).text()
                cur = self.table.currentRow()
                if cur < 0: cur = 0
                item = QTableWidgetItem(fid)
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.table.setItem(cur, 1, item)
                self.table.setCurrentCell(cur, 1)
                self.table.editItem(item)

class FilterProfileDialog(QDialog):
    """
    Save / load / delete named filter map profiles.
    Profiles are stored in QSettings under astrobin_exporter/filter_profiles/<name>.

    On accept: selected_map is set to the loaded profile's mapping (or None if
    the user just saved/deleted without loading).
    """

    def __init__(self, parent, current_map: Dict[str, str],
                 get_profiles_fn, save_profile_fn, delete_profile_fn):
        super().__init__(parent)
        self.setWindowTitle(self.tr("Filter Profiles"))
        self.setMinimumWidth(500)

        self.current_map      = current_map
        self._get_profiles    = get_profiles_fn
        self._save_profile_fn = save_profile_fn
        self._del_profile_fn  = delete_profile_fn
        self.selected_map: Optional[Dict[str, str]] = None

        self._build_ui()
        self._refresh_list()

    def _build_ui(self):
        outer = QVBoxLayout(self)
        outer.setSpacing(8)

        # ── Save current mapping as a new profile ─────────────────────────
        save_box = QGroupBox(self.tr("Save current filter map as a profile"))
        save_lay = QHBoxLayout(save_box)
        save_lay.addWidget(QLabel(self.tr("Profile name:")))
        self._name_edit = QLineEdit()
        self._name_edit.setPlaceholderText(self.tr("e.g. Takahashi FSQ + ASI2600"))
        self._name_edit.setMinimumWidth(220)
        save_lay.addWidget(self._name_edit, 1)
        save_btn = QPushButton(self.tr("Save"))
        save_btn.setToolTip(self.tr("Save the current active filter map (shown at the bottom) "
                                    "under this name."))
        save_btn.clicked.connect(self._on_save)
        save_lay.addWidget(save_btn)
        outer.addWidget(save_box)

        # ── Saved profiles list ───────────────────────────────────────────
        list_box = QGroupBox(self.tr("Saved profiles"))
        list_lay = QVBoxLayout(list_box)

        self._list = QListWidget()
        self._list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self._list.itemDoubleClicked.connect(self._on_load)
        self._list.setToolTip(self.tr("Click a profile to preview it below. Double-click it to "
                                      "load it as the active filter map."))
        list_lay.addWidget(self._list, 1)

        # Preview of selected profile's mappings
        self._preview = QTextEdit()
        self._preview.setReadOnly(True)
        self._preview.setFixedHeight(90)
        self._preview.setPlaceholderText(self.tr("Select a profile to preview its filter mappings…"))
        list_lay.addWidget(self._preview)
        self._list.currentItemChanged.connect(self._on_selection_changed)

        btn_row = QHBoxLayout()
        load_btn   = QPushButton(self.tr("Load selected"))
        load_btn.setToolTip(self.tr("Make the selected profile the active filter map and "
                                    "close this window."))
        load_btn.clicked.connect(self._on_load)
        delete_btn = QPushButton(self.tr("Delete selected"))
        delete_btn.clicked.connect(self._on_delete)
        btn_row.addWidget(load_btn)
        btn_row.addWidget(delete_btn)
        btn_row.addStretch()
        list_lay.addLayout(btn_row)

        outer.addWidget(list_box, 1)

        # ── Current active mapping preview ────────────────────────────────
        cur_box = QGroupBox(self.tr("Current active filter map"))
        cur_lay = QVBoxLayout(cur_box)
        self._current_preview = QTextEdit()
        self._current_preview.setReadOnly(True)
        self._current_preview.setFixedHeight(70)
        cur_lay.addWidget(self._current_preview)
        self._current_preview.setPlainText(self._map_to_text(self.current_map))
        outer.addWidget(cur_box)

        # ── Buttons ───────────────────────────────────────────────────────
        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        btns.rejected.connect(self.reject)
        outer.addWidget(btns)

    # ── Helpers ───────────────────────────────────────────────────────────
    @staticmethod
    def _map_to_text(mapping: Dict[str, str]) -> str:
        if not mapping:
            return _tr("(empty)")
        return "  " + "\n  ".join(
            f"{k}  →  {v}"
            for k, v in sorted(mapping.items(), key=lambda kv: kv[0].lower())
        )

    def _refresh_list(self):
        self._list.clear()
        profiles = self._get_profiles()
        for name in sorted(profiles.keys(), key=str.lower):
            self._list.addItem(QListWidgetItem(name))
        if self._list.count() == 0:
            self._preview.setPlainText(self.tr("No saved profiles yet."))

    def _on_selection_changed(self, current, _previous):
        if current is None:
            self._preview.clear()
            return
        profiles = self._get_profiles()
        mp = profiles.get(current.text(), {})
        self._preview.setPlainText(self._map_to_text(mp))

    # ── Actions ───────────────────────────────────────────────────────────
    def _on_save(self):
        name = self._name_edit.text().strip()
        if not name:
            point_at(self._name_edit,
                     self.tr("Type a name for this profile here first, then click Save."))
            return

        if not self.current_map:
            QMessageBox.warning(self, self.tr("Nothing to save"),
                                self.tr("The current filter map is empty — nothing was saved."))
            return

        profiles = self._get_profiles()
        if name in profiles:
            ans = ask_action(
                self, self.tr("Overwrite profile?"),
                self.tr("A profile named '{0}' already exists.").format(name),
                [Action("rename", self.tr("Save Under Another Name"), "recommended",
                        self.tr("Keeps the existing profile; type a new name, then click Save.")),
                 Action("overwrite", self.tr("Overwrite"), "risky",
                        self.tr("Replaces the saved profile '{0}' with the current filter "
                                "map.").format(name))])
            if ans == "rename":
                self._name_edit.setFocus()
                self._name_edit.selectAll()
                point_at(self._name_edit, self.tr("Type a new name for this profile, then click Save."))
            if ans != "overwrite":
                return

        self._save_profile_fn(name, self.current_map)
        self._name_edit.clear()
        self._refresh_list()

        # Select the newly saved item
        for i in range(self._list.count()):
            if self._list.item(i).text() == name:
                self._list.setCurrentRow(i)
                break

        QMessageBox.information(self, self.tr("Saved"),
                                self.tr("Profile '{0}' saved with "
                                        "{1} filter mapping(s).").format(name, len(self.current_map)))

    def _on_load(self):
        item = self._list.currentItem()
        if item is None:
            point_at(self._list,
                     self.tr("Click a profile in this list first, then Load selected "
                             "(or double-click the profile)."))
            return
        profiles = self._get_profiles()
        mp = profiles.get(item.text(), {})
        if not mp:
            QMessageBox.warning(self, self.tr("Empty profile"),
                                self.tr("Profile '{0}' has no filter mappings.").format(item.text()))
            return

        self.selected_map = mp
        self._current_preview.setPlainText(self._map_to_text(mp))
        self.accept()

    def _on_delete(self):
        item = self._list.currentItem()
        if item is None:
            point_at(self._list,
                     self.tr("Click the profile you want to delete in this list first."))
            return
        name = item.text()
        ans = ask_action(
            self, self.tr("Delete profile?"),
            self.tr("Delete profile '{0}'? This cannot be undone.").format(name),
            [Action("delete", self.tr("Delete Profile"), "risky",
                    self.tr("Removes the saved profile '{0}'.").format(name))],
            cancel_label=self.tr("Keep Profile"))
        if ans != "delete":
            return
        self._del_profile_fn(name)
        self._refresh_list()
        self._preview.clear()

# ---- Main Exporter ---------------------------------------------------------

class AstrobinExportTab(QWidget):
    """
    Left: file picker + tree (Object→Filter→Exposure)
    Right: global inputs + aggregated table + CSV preview + copy CSV.
    """
    def __init__(self, parent=None, offline_filters_csv: Optional[str] = None):
        super().__init__(parent)
        self.settings = QSettings()
        self.file_paths: List[str] = []
        self.records: List[dict] = []
        self.rows: List[dict] = []
        self._filter_map: Dict[str, str] = self._load_filter_map()
        self._offline_csv_default = offline_filters_csv 

        self._build_ui()
        # The global inputs (f/number, calibration counts, Bortle, SQM, FWHM)
        # describe the user's own session; as line edits they are not captured.
        # Filter IDs and profiles are user data and stay too.
        self._factory = snapshot_controls(self)
        self._load_defaults()

    def _reset_to_factory(self):
        restore_controls(self._factory)     # noon->noon recomputes and saves on toggle

    # ---------- UI ----------
    def _build_ui(self):
        root = QHBoxLayout(self)
        splitter = QSplitter(Qt.Orientation.Horizontal, self)
        root.addWidget(splitter)

        # LEFT
        left = QWidget(self); lyt = QVBoxLayout(left)
        self.info_lbl = QLabel(self.tr("Load FITS via 'Select Folder…' or 'Add Files…' to begin."))
        lyt.addWidget(self.info_lbl)

        btn_row = QHBoxLayout()
        self.btn_open = QPushButton(self.tr("Select Folder…")); self.btn_open.clicked.connect(self.open_directory)
        self.btn_add_files = QPushButton(self.tr("Add Files…")); self.btn_add_files.clicked.connect(self.open_files)
        self.btn_clear = QPushButton(self.tr("Clear")); self.btn_clear.clicked.connect(self.clear_images)
        self.btn_open.setToolTip(self.tr("Choose a folder of light frames. Every .fit, .fits and "
                                         ".xisf file in it and its subfolders is read, replacing "
                                         "the current list."))
        self.btn_add_files.setToolTip(self.tr("Add individual FITS or XISF files to the current "
                                              "list. Files already listed are skipped."))
        self.btn_clear.setToolTip(self.tr("Remove all files from the list, the table and the "
                                          "CSV preview. No files are changed."))
        btn_row.addWidget(self.btn_open); btn_row.addWidget(self.btn_add_files); btn_row.addWidget(self.btn_clear)
        btn_row.addStretch(1)
        lyt.addLayout(btn_row)

        self.tree = QTreeWidget(self)
        self.tree.setColumnCount(1)
        self.tree.setHeaderLabels([self.tr("Files (Object → Filter → Exposure)")])
        hdr = self.tree.header()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Interactive)
        hdr.setStretchLastSection(False)
        self.tree.setTextElideMode(Qt.TextElideMode.ElideNone)
        self.tree.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.tree.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.tree.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.tree.setToolTip(self.tr("Your frames grouped by the OBJECT, FILTER and exposure in "
                                     "their headers. Untick a group or a file to leave it out "
                                     "of the CSV."))
        self.tree.itemChanged.connect(self._on_tree_item_changed)
        lyt.addWidget(self.tree)

        splitter.addWidget(left)

        # RIGHT
        right = QWidget(self); rlyt = QVBoxLayout(right)

        form_box = QGroupBox(self.tr("Global inputs (used if FITS headers are missing/zero)"))
        grid = QGridLayout(form_box)

        # row 0
        grid.addWidget(QLabel(self.tr("f/number")), 0, 0)
        self.fnum_edit = QLineEdit(self); self.fnum_edit.setPlaceholderText(self.tr("e.g. 4.0"))
        self.fnum_edit.setValidator(QDoubleValidator(0.0, 999.0, 2, self)); self.fnum_edit.textChanged.connect(self._recompute)
        grid.addWidget(self.fnum_edit, 0, 1)

        grid.addWidget(QLabel(self.tr("Darks (#)")), 0, 2)
        self.darks_edit = QLineEdit(self); self._setup_int_line(self.darks_edit, 0, 999999)
        grid.addWidget(self.darks_edit, 0, 3)

        grid.addWidget(QLabel(self.tr("Flats (#)")), 0, 4)
        self.flats_edit = QLineEdit(self); self._setup_int_line(self.flats_edit, 0, 999999)
        grid.addWidget(self.flats_edit, 0, 5)

        # row 1
        grid.addWidget(QLabel(self.tr("Flat-darks (#)")), 1, 0)
        self.flatdarks_edit = QLineEdit(self); self._setup_int_line(self.flatdarks_edit, 0, 999999)
        grid.addWidget(self.flatdarks_edit, 1, 1)

        grid.addWidget(QLabel(self.tr("Bias (#)")), 1, 2)
        self.bias_edit = QLineEdit(self); self._setup_int_line(self.bias_edit, 0, 999999)
        grid.addWidget(self.bias_edit, 1, 3)

        grid.addWidget(QLabel(self.tr("Bortle")), 1, 4)
        self.bortle_edit = QLineEdit(self); self.bortle_edit.setPlaceholderText(self.tr("0–9"))
        self.bortle_edit.setValidator(QIntValidator(0, 9, self)); self.bortle_edit.textChanged.connect(self._recompute)
        grid.addWidget(self.bortle_edit, 1, 5)

        # row 2
        grid.addWidget(QLabel(self.tr("Mean SQM")), 2, 0)
        self.mean_sqm_edit = QLineEdit(self); self.mean_sqm_edit.setPlaceholderText(self.tr("e.g. 21.30"))
        self.mean_sqm_edit.setValidator(QDoubleValidator(0.0, 25.0, 2, self)); self.mean_sqm_edit.textChanged.connect(self._recompute)
        grid.addWidget(self.mean_sqm_edit, 2, 1)

        grid.addWidget(QLabel(self.tr("Mean FWHM")), 2, 2)
        self.mean_fwhm_edit = QLineEdit(self); self.mean_fwhm_edit.setPlaceholderText(self.tr("e.g. 2.10"))
        self.mean_fwhm_edit.setValidator(QDoubleValidator(0.0, 50.0, 2, self)); self.mean_fwhm_edit.textChanged.connect(self._recompute)
        grid.addWidget(self.mean_fwhm_edit, 2, 3)

        self.noon_cb = QCheckBox(self.tr("Group nights noon → noon (local time)"))
        self.noon_cb.setToolTip(self.tr("Frames taken after midnight keep the previous evening's "
                                        "date, so one night is not split in two. Uses your "
                                        "computer's time zone."))
        self.noon_cb.setChecked(True)       # the saved value is applied by _load_defaults
        self.noon_cb.toggled.connect(self._recompute)
        grid.addWidget(self.noon_cb, 2, 4, 1, 2)

        grid.addItem(QSpacerItem(0, 0, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum), 2, 4, 1, 2)

        # one tooltip per input, shared with the label to its left
        for (r, c), ed, tip in (
            ((0, 0), self.fnum_edit, self.tr(
                "Your telescope's focal ratio, for example 5.6. It is not read from the "
                "headers; this value goes into every row.")),
            ((0, 2), self.darks_edit, self.tr(
                "How many dark frames you calibrated with. Used when the frames' headers "
                "have no DARK value.")),
            ((0, 4), self.flats_edit, self.tr(
                "How many flat frames you calibrated with. Used when the frames' headers "
                "have no FLAT value.")),
            ((1, 0), self.flatdarks_edit, self.tr(
                "How many flat-darks (dark flats) you calibrated with. Used when the "
                "frames' headers have no FLATDARK value.")),
            ((1, 2), self.bias_edit, self.tr(
                "How many bias frames you calibrated with. Used when the frames' headers "
                "have no BIAS value.")),
            ((1, 4), self.bortle_edit, self.tr(
                "Bortle class of your sky, 1 (darkest) to 9 (inner city). Used when the "
                "frames' headers have no BORTLE value.")),
            ((2, 0), self.mean_sqm_edit, self.tr(
                "Average sky quality meter reading in magnitudes per square arcsecond; higher "
                "is darker (about 21.5 is a dark rural sky). Used when the headers have no MEAN_SQM.")),
            ((2, 2), self.mean_fwhm_edit, self.tr(
                "Average star FWHM (seeing) for the session. Used when the frames' headers "
                "have no MEAN_FWHM value.")),
        ):
            ed.setToolTip(tip)
            lbl = grid.itemAtPosition(r, c)
            if lbl is not None and lbl.widget() is not None:
                lbl.widget().setToolTip(tip)

        # Filter mapping row
        map_row = QHBoxLayout()
        self.filter_summary = QLabel(self._filters_summary_text()); map_row.addWidget(self.filter_summary)
        self.btn_edit_filters = QPushButton(self.tr("Manage Filter IDs…")); self.btn_edit_filters.clicked.connect(self._edit_filters)
        self.btn_edit_filters.setToolTip(self.tr(
            "Match the filter names in your headers to AstroBin's numeric filter IDs. "
            "A filter shown in red in the table has no ID yet."))
        map_row.addWidget(self.btn_edit_filters)
        self.btn_profiles = QPushButton(self.tr("Filter Profiles…"))
        self.btn_profiles.setToolTip(self.tr(
            "Save the current filter ID map under a name, or load a saved one, for example "
            "one per filter wheel."))
        self.btn_profiles.clicked.connect(self._manage_profiles)
        map_row.addWidget(self.btn_profiles)        
        qmark = QToolButton(self); qmark.setText("?")
        qmark.setToolTip(self.tr("Open AstroBin Equipment Explorer (Filters)"))
        qmark.clicked.connect(lambda: webbrowser.open(ASTROBIN_FILTER_URL))
        map_row.addWidget(qmark); map_row.addStretch(1)
        map_wrap = QWidget(self); map_wrap.setLayout(map_row)
        grid.addWidget(map_wrap, 3, 0, 1, 6)

        rlyt.addWidget(form_box)

        # Aggregated table
        self.table = QTableWidget(self)
        cols = [self.tr('date'), self.tr('filter'), self.tr('number'), self.tr('duration'), self.tr('gain'), self.tr('iso'), self.tr('binning'), self.tr('sensorCooling'),
                self.tr('fNumber'), self.tr('darks'), self.tr('flats'), self.tr('flatDarks'), self.tr('bias'), self.tr('bortle'), self.tr('meanSqm'), self.tr('meanFwhm'), self.tr('temperature')]
        self.table.setColumnCount(len(cols)); self.table.setHorizontalHeaderLabels(cols)
        hdr_tbl = self.table.horizontalHeader()
        hdr_tbl.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        hdr_tbl.setStretchLastSection(False)
        hdr_tbl.setMinimumSectionSize(50)
        self.table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.table.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.table.setToolTip(self.tr(
            "One row per night, filter and exposure length, as AstroBin will import it. "
            "A filter in red has no AstroBin ID yet; set it with Manage Filter IDs…"))
        rlyt.addWidget(self.table, 1)

        # CSV preview
        rlyt.addWidget(QLabel(self.tr("CSV Preview:")))
        self.csv_view = QTextEdit(self); self.csv_view.setReadOnly(True)
        rlyt.addWidget(self.csv_view, 1)

        # Actions
        act_row = QHBoxLayout()
        self.btn_refresh = QPushButton(self.tr("Recompute")); self.btn_refresh.clicked.connect(self._recompute)
        self.btn_copy_csv = QPushButton(self.tr("Copy CSV")); self.btn_copy_csv.clicked.connect(self._copy_csv_to_clipboard)
        self.btn_refresh.setToolTip(self.tr("Rebuild the table and CSV from the ticked files. "
                                            "This normally happens on its own when you change anything."))
        self.btn_copy_csv.setToolTip(self.tr("Copy the CSV to the clipboard, ready to paste into "
                                             "the acquisition CSV import on AstroBin."))
        act_row.addWidget(self.btn_refresh); act_row.addWidget(self.btn_copy_csv); act_row.addStretch(1)
        rlyt.addLayout(act_row)

        splitter.addWidget(right)
        splitter.setSizes([360, 680])
        self.setLayout(root)

        self.info_lbl.setText(self.tr("Load FITS/XISF via 'Select Folder…' or 'Add Files…' to begin."))

    def _setup_int_line(self, line: QLineEdit, lo: int, hi: int):
        line.setValidator(QIntValidator(lo, hi, self))
        line.setPlaceholderText("0")
        line.textChanged.connect(self._recompute)

    # ---------- settings ----------
    def _load_defaults(self):
        # Loading never saves: each field's change signal runs _recompute ->
        # _save_defaults, which would write while this group is still open
        # (stray astrobin_exporter/astrobin_exporter/* keys).
        quiet = (self.fnum_edit, self.darks_edit, self.flats_edit, self.flatdarks_edit,
                 self.bias_edit, self.bortle_edit, self.mean_sqm_edit, self.mean_fwhm_edit,
                 self.noon_cb)
        for w in quiet:
            w.blockSignals(True)
        try:
            self._apply_defaults()
        finally:
            for w in quiet:
                w.blockSignals(False)

    def _apply_defaults(self):
        self.settings.beginGroup("astrobin_exporter")
        self.fnum_edit.setText(str(self.settings.value("fnumber", "")))
        self.darks_edit.setText(str(self.settings.value("darks", "")))
        self.flats_edit.setText(str(self.settings.value("flats", "")))
        self.flatdarks_edit.setText(str(self.settings.value("flatdarks", "")))
        self.bias_edit.setText(str(self.settings.value("bias", "")))
        self.bortle_edit.setText(str(self.settings.value("bortle", "")))
        self.mean_sqm_edit.setText(str(self.settings.value("mean_sqm", "")))
        self.mean_fwhm_edit.setText(str(self.settings.value("mean_fwhm", "")))
        self.noon_cb.setChecked(self.settings.value("noon_to_noon", True, type=bool))
        self._last_dir = str(self.settings.value("last_dir", "")) or ""
        self.settings.endGroup()

    def _save_defaults(self):
        self.settings.beginGroup("astrobin_exporter")
        self.settings.setValue("fnumber", self.fnum_edit.text().strip())
        self.settings.setValue("darks", self.darks_edit.text().strip())
        self.settings.setValue("flats", self.flats_edit.text().strip())
        self.settings.setValue("flatdarks", self.flatdarks_edit.text().strip())
        self.settings.setValue("bias", self.bias_edit.text().strip())
        self.settings.setValue("bortle", self.bortle_edit.text().strip())
        self.settings.setValue("mean_sqm", self.mean_sqm_edit.text().strip())
        self.settings.setValue("mean_fwhm", self.mean_fwhm_edit.text().strip())
        self.settings.setValue("noon_to_noon", self.noon_cb.isChecked())
        self.settings.endGroup()

    def _get_last_dir(self) -> str:
        return getattr(self, "_last_dir", "") or ""

    def _save_last_dir(self, path: str):
        if not path: return
        self._last_dir = path
        self.settings.beginGroup("astrobin_exporter")
        self.settings.setValue("last_dir", path)
        self.settings.endGroup()

    # ---------- file I/O ----------
    def clear_images(self):
        self.file_paths.clear(); self.records.clear(); self.rows.clear()
        self.tree.blockSignals(True); self.tree.clear(); self.tree.blockSignals(False)
        self.table.setRowCount(0); self.csv_view.clear()
        self.info_lbl.setText(self.tr("Cleared. Load FITS via 'Select Folder…' or 'Add Files…' to begin."))

    def open_directory(self):
        start = self._get_last_dir() or ""
        directory = QFileDialog.getExistingDirectory(self, self.tr("Select Folder Containing FITS/XISF Files"), start)
        if not directory: return
        self._save_last_dir(directory)

        paths = []
        for root, _, files in os.walk(directory):
            for fn in files:
                if fn.lower().endswith((".fit", ".fits", ".xisf")) and not is_appledouble(fn):
                    paths.append(os.path.join(root, fn))
        paths.sort(key=self._natural_key)
        if not paths:
            QMessageBox.information(self, self.tr("No Images"), self.tr(
                "No .fit, .fits or .xisf files were found in that folder or its subfolders. "
                "Choose the folder that holds your light frames."))
            return
        self.file_paths = paths
        self._read_headers(); self._build_tree(); self._recompute()

    def open_files(self):
        start = self._get_last_dir() or ""
        paths, _ = QFileDialog.getOpenFileNames(
            self, self.tr("Select FITS/XISF Files"), start, self.tr("FITS/XISF (*.fit *.fits *.xisf);;All Files (*)")
        )
        if not paths: return
        self._save_last_dir(os.path.dirname(paths[0]))

        new_paths = [p for p in paths if p not in self.file_paths]
        if not new_paths:
            QMessageBox.information(self, self.tr("No New Files"), self.tr("All selected files are already in the list."))
            return

        self.file_paths = sorted(set(self.file_paths + new_paths), key=self._natural_key)
        self._read_headers(); self._build_tree(); self._recompute()

    # ---------- header reading ----------
    def _xisf_first_kw(self, image_meta: dict, key: str, default=None):
        try:
            vals = (image_meta.get("FITSKeywords") or {}).get(key, [])
            if vals: return vals[0].get("value", default)
        except Exception:
            pass
        return default

    def _xisf_search_props(self, image_meta: dict, substrings, default=None):
        props = image_meta.get("XISFProperties") or {}
        if isinstance(substrings, str):
            substrings = [substrings]
        for k, v in props.items():
            lk = k.lower()
            if any(s in lk for s in substrings):
                return v.get("value", default)
        return default

    def _xisf_flatten_fits_keywords(self, image_meta: dict) -> dict:
        out = {}
        try:
            kmap = image_meta.get("FITSKeywords") or {}
            for k, arr in kmap.items():
                if arr:
                    out[k] = arr[0].get("value", None)
        except Exception:
            pass
        return out

    def _read_headers(self):
        from pathlib import Path
        self.records.clear()
        ok, bad, skipped_xisf = 0, 0, 0

        for fp in self.file_paths:
            try:
                ext = Path(fp).suffix.lower()
                if ext in (".fit", ".fits"):
                    with fits.open(fp, memmap=False) as hdul:
                        h = hdul[0].header

                    exposure = h.get("EXPOSURE", h.get("EXPTIME", 0.0))
                    binning = self._derive_binning(h)
                    rec = {
                        "PATH": fp, "NAME": os.path.basename(fp),
                        "OBJECT": str(h.get("OBJECT", "Unknown")),
                        "FILTER": str(h.get("FILTER", "Unknown")),
                        "EXPOSURE": self._safe_float(exposure),
                        "GAIN": str(h.get("GAIN", "0")),
                        "ISO": str(h.get("ISO", "0")),
                        "BINNING": binning,
                        "CCD_TEMP": self._safe_float(h.get("CCD-TEMP", 0.0)),
                        "AMBIENT": ambient_celsius_from_header(h),
                        "DARK": str(h.get("DARK", "0")),
                        "FLAT": str(h.get("FLAT", "0")),
                        "FLATDARK": str(h.get("FLATDARK", "0")),
                        "BIAS": str(h.get("BIAS", "0")),
                        "BORTLE": str(h.get("BORTLE", "0")),
                        "MEAN_SQM": str(h.get("MEAN_SQM", "0")),
                        "MEAN_FWHM": str(h.get("MEAN_FWHM", "0")),
                        "DATE": self._to_date_only(str(h.get("DATE-OBS", "0"))),
                        "DATEOBS": str(h.get("DATE-OBS", "")),
                    }
                    self.records.append(rec); ok += 1

                elif ext == ".xisf":
                    if XISF is None:
                        skipped_xisf += 1
                        continue
                    xisf = XISF(fp)
                    image_meta = xisf.get_images_metadata()[0]
                    flat = self._xisf_flatten_fits_keywords(image_meta)
                    exposure = flat.get("EXPOSURE", flat.get("EXPTIME", 0.0))
                    filt_name = str(flat.get("FILTER", "")) or \
                                str(self._xisf_search_props(image_meta, ["filter", "channel", "band"], default="Unknown"))
                    gain_val = flat.get("GAIN", None)
                    if gain_val is None:
                        gain_val = self._xisf_search_props(image_meta, "gain", default="0")
                    iso_val = flat.get("ISO", None)
                    if iso_val is None:
                        iso_val = self._xisf_search_props(image_meta, "iso", default="0")
                    binning = self._derive_binning(flat)
                    ccd_temp = self._safe_float(
                        flat.get("CCD-TEMP", self._xisf_search_props(image_meta, ["ccd-temp","sensor","temperature"], default=0.0))
                    )
                    ambient = ambient_celsius_from_header(flat)
                    if ambient is None:
                        ambient = plausible_ambient_c(self._xisf_search_props(
                            image_meta, ["ambtemp", "ambient", "airtemp", "envtemp"], default=None
                        ))
                    dateobs = str(flat.get("DATE-OBS", "")) or ""

                    rec = {
                        "PATH": fp, "NAME": os.path.basename(fp),
                        "OBJECT": str(flat.get("OBJECT", self._xisf_search_props(image_meta, "object", default="Unknown"))),
                        "FILTER": filt_name or "Unknown",
                        "EXPOSURE": self._safe_float(exposure),
                        "GAIN": str(gain_val if gain_val is not None else "0"),
                        "ISO": str(iso_val if iso_val is not None else "0"),
                        "BINNING": binning,
                        "CCD_TEMP": ccd_temp,
                        "AMBIENT": ambient,
                        "DARK": str(flat.get("DARK", "0")),
                        "FLAT": str(flat.get("FLAT", "0")),
                        "FLATDARK": str(flat.get("FLATDARK", "0")),
                        "BIAS": str(flat.get("BIAS", "0")),
                        "BORTLE": str(flat.get("BORTLE", "0")),
                        "MEAN_SQM": str(flat.get("MEAN_SQM", "0")),
                        "MEAN_FWHM": str(flat.get("MEAN_FWHM", "0")),
                        "DATE": self._to_date_only(dateobs) if dateobs else "0",
                        "DATEOBS": dateobs,
                    }
                    self.records.append(rec); ok += 1

            except Exception as e:
                print(f"[WARN] Failed to read {fp}: {e}")
                bad += 1

        msg = self.tr("Loaded {0} file(s)").format(ok)
        if bad: msg += self.tr(" ({0} failed)").format(bad)
        if skipped_xisf: msg += self.tr(" — skipped {0} XISF (reader unavailable)").format(skipped_xisf)
        self.info_lbl.setText(msg + ".")

    # ---------- helpers ----------
    @staticmethod
    def _natural_key(path: str):
        name = os.path.basename(path)
        return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r'(\d+)', name)]

    @staticmethod
    def _safe_float(x, default=0.0) -> float:
        try: return float(x)
        except Exception: return float(default)

    @staticmethod
    def _derive_binning(h) -> str:
        for k in ("XBINNING", "XBIN", "CCDXBIN"):
            if k in h:
                try: return str(int(float(h[k])))
                except Exception: return str(h[k])
        return "0"

    @staticmethod
    def _to_date_only(date_obs: str) -> str:
        if not date_obs or date_obs == "0":
            return "0"
        return date_obs.split("T")[0].strip()

    def _parse_date_obs(self, s: str) -> Optional[datetime]:
        s = (s or "").strip()
        if not s or s == "0": return None
        s = s.replace("Z", "+00:00")
        try:
            dt = datetime.fromisoformat(s)
        except Exception:
            return None
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt

    def _night_date_str(self, date_obs: str, noon_to_noon: bool) -> str:
        dt = self._parse_date_obs(date_obs)
        if not dt:
            return (date_obs.split("T")[0] if date_obs else "0")
        local_tz = datetime.now().astimezone().tzinfo
        ldt = dt.astimezone(local_tz)
        if noon_to_noon:
            ldt = ldt - timedelta(hours=12)
        return ldt.date().isoformat()

    def _build_tree(self):
        self.tree.blockSignals(True); self.tree.clear()

        grouped: Dict[Tuple[str, str, float], List[dict]] = defaultdict(list)
        for rec in self.records:
            key = (rec["OBJECT"], rec["FILTER"], rec["EXPOSURE"])
            grouped[key].append(rec)

        by_obj: Dict[str, Dict[str, Dict[float, List[dict]]]] = defaultdict(lambda: defaultdict(dict))
        for (obj, filt, exp), lst in grouped.items():
            by_obj[obj].setdefault(filt, {})
            by_obj[obj][filt][exp] = lst

        for obj in sorted(by_obj, key=str.lower):
            obj_item = QTreeWidgetItem([self.tr("Object: {0}").format(obj)])
            obj_item.setFlags(obj_item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            obj_item.setCheckState(0, Qt.CheckState.Checked)
            self.tree.addTopLevelItem(obj_item); obj_item.setExpanded(True)

            for filt in sorted(by_obj[obj], key=str.lower):
                filt_item = QTreeWidgetItem([self.tr("Filter: {0}").format(filt)])
                filt_item.setFlags(filt_item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                filt_item.setCheckState(0, Qt.CheckState.Checked)
                obj_item.addChild(filt_item); filt_item.setExpanded(True)

                for exp in sorted(by_obj[obj][filt].keys(), key=lambda e: str(e)):
                    exp_item = QTreeWidgetItem([self.tr("Exposure: {0}").format(exp)])
                    exp_item.setData(0, Qt.ItemDataRole.UserRole, float(exp))
                    exp_item.setFlags(exp_item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                    exp_item.setCheckState(0, Qt.CheckState.Checked)
                    filt_item.addChild(exp_item)
                    for rec in by_obj[obj][filt][exp]:
                        leaf = QTreeWidgetItem([rec["NAME"]])
                        leaf.setData(0, Qt.ItemDataRole.UserRole, rec["PATH"])
                        leaf.setFlags(leaf.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                        leaf.setCheckState(0, Qt.CheckState.Checked)
                        exp_item.addChild(leaf)

        self.tree.blockSignals(False)
        self.tree.header().setStretchLastSection(False)
        self.tree.resizeColumnToContents(0)
        self.tree.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.tree.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.tree.setTextElideMode(Qt.TextElideMode.ElideNone)

    def _has_gain(self, v) -> bool:
        s = str(v).strip()
        if not s: return False
        try: return float(s) > 0.0
        except Exception: return False

    def _on_tree_item_changed(self, item: QTreeWidgetItem, _col: int):
        state = item.checkState(0)
        for i in range(item.childCount()):
            ch = item.child(i)
            ch.setCheckState(0, state)
        self._recompute()

    # ---------- aggregation & CSV ----------
    def _included_paths(self) -> set:
        paths = set()
        def recurse(node: QTreeWidgetItem):
            if node.childCount() == 0:
                if node.checkState(0) == Qt.CheckState.Checked:
                    p = node.data(0, Qt.ItemDataRole.UserRole)
                    if isinstance(p, str): paths.add(p)
                return
            for i in range(node.childCount()):
                recurse(node.child(i))
        root = self.tree.invisibleRootItem()
        for i in range(root.childCount()):
            recurse(root.child(i))
        return paths

    def _fallback(self, header_val: str, global_val: str) -> str:
        hv = (header_val or "").strip(); gv = (global_val or "").strip()
        if hv in ("", "0", "0.0") and gv != "": return gv
        return hv or "0"

    def _recompute(self):
        self._save_defaults()
        noon_to_noon = self.noon_cb.isChecked()

        selected = self._included_paths()
        if not selected:
            self.rows = []; self._refresh_table(); self._refresh_csv_text(); return

        agg = defaultdict(lambda: {
            'date': '0', 'filter': '0', 'number': 0, 'duration': 0, 'gain': '0', 'iso': '0',
            'binning': '0', 'sensorCooling': 0, 'fNumber': '0', 'darks': '0', 'flats': '0',
            'flatDarks': '0', 'bias': '0', 'bortle': '0', 'meanSqm': '0', 'meanFwhm': '0',
            'temperature_sum': 0.0, 'temp_count': 0
        })

        fnum = self.fnum_edit.text().strip() or "0"
        g_darks = self.darks_edit.text().strip()
        g_flats = self.flats_edit.text().strip()
        g_flatdarks = self.flatdarks_edit.text().strip()
        g_bias = self.bias_edit.text().strip()
        g_bortle = self.bortle_edit.text().strip()
        g_sqm = self.mean_sqm_edit.text().strip()
        g_fwhm = self.mean_fwhm_edit.text().strip()

        for rec in self.records:
            if rec["PATH"] not in selected: continue
            date = self._night_date_str(rec.get("DATEOBS",""), noon_to_noon)
            filt_name = rec["FILTER"] or "0"
            filt_id = self._filter_map.get(filt_name, filt_name)
            exposure = rec["EXPOSURE"] or 0.0
            key = (date, str(filt_id), float(exposure))

            item = agg[key]
            item['date'] = date
            item['filter'] = str(filt_id)
            item['duration'] = exposure
            item['gain'] = rec["GAIN"]
            item['iso'] = rec["ISO"]
            item['binning'] = rec["BINNING"]
            item['sensorCooling'] = int(round(rec["CCD_TEMP"])) if rec["CCD_TEMP"] else 0
            item['fNumber'] = fnum

            item['darks'] = self._fallback(rec["DARK"], g_darks)
            item['flats'] = self._fallback(rec["FLAT"], g_flats)
            item['flatDarks'] = self._fallback(rec["FLATDARK"], g_flatdarks)
            item['bias'] = self._fallback(rec["BIAS"], g_bias)
            item['bortle'] = self._fallback(rec["BORTLE"], g_bortle)
            item['meanSqm'] = self._fallback(rec["MEAN_SQM"], g_sqm)
            item['meanFwhm'] = self._fallback(rec["MEAN_FWHM"], g_fwhm)

            amb = rec.get("AMBIENT")
            if amb is not None:
                item['temperature_sum'] += float(amb)
                item['temp_count'] += 1
            item['number'] += 1

        out = []
        for (_date, _fid, _exp), v in agg.items():
            # Blank when no physical ambient was found (e.g. only FOCTEMP=-127),
            # so a missing probe is not published as 0 °C or as the EAF sentinel.
            temp = int(round(v['temperature_sum'] / v['temp_count'])) if v['temp_count'] > 0 else ""
            row = {
                'date': v['date'], 'filter': v['filter'], 'number': v['number'],
                'duration': v['duration'], 'gain': v['gain'], 'iso': v['iso'],
                'binning': v['binning'], 'sensorCooling': v['sensorCooling'], 'fNumber': v['fNumber'],
                'darks': v['darks'], 'flats': v['flats'], 'flatDarks': v['flatDarks'],
                'bias': v['bias'], 'bortle': v['bortle'], 'meanSqm': v['meanSqm'],
                'meanFwhm': v['meanFwhm'], 'temperature': temp
            }
            if self._has_gain(row['gain']):
                row['iso'] = ""  # if gain is present, blank ISO
            out.append(row)

        out.sort(key=lambda r: (r['date'], r['filter'], float(r['duration'])))
        self.rows = out
        self._refresh_table(); self._refresh_csv_text()

    def _refresh_table(self):
        # Row-dict keys (English, never translated) in column order; `cols` are the header labels.
        keys = ['date', 'filter', 'number', 'duration', 'gain', 'iso', 'binning', 'sensorCooling',
                'fNumber', 'darks', 'flats', 'flatDarks', 'bias', 'bortle', 'meanSqm', 'meanFwhm', 'temperature']
        cols = [self.tr('date'), self.tr('filter'), self.tr('number'), self.tr('duration'), self.tr('gain'), self.tr('iso'), self.tr('binning'), self.tr('sensorCooling'),
                self.tr('fNumber'), self.tr('darks'), self.tr('flats'), self.tr('flatDarks'), self.tr('bias'), self.tr('bortle'), self.tr('meanSqm'), self.tr('meanFwhm'), self.tr('temperature')]
        self.table.setRowCount(len(self.rows))
        self.table.setColumnCount(len(cols))
        self.table.setHorizontalHeaderLabels(cols)
        for r, row in enumerate(self.rows):
            for c, key in enumerate(keys):
                item = QTableWidgetItem(str(row.get(key, "")))
                if key == "filter" and not str(row.get(key, "")).isdigit():
                    item.setForeground(Qt.GlobalColor.red)
                self.table.setItem(r, c, item)
        self.table.resizeColumnsToContents()

    def _rows_to_csv_str(self) -> str:
        base_fields = ['date','filter','number','duration','gain','iso','binning',
                       'sensorCooling','fNumber','darks','flats','flatDarks','bias',
                       'bortle','meanSqm','meanFwhm','temperature']
        drop_iso = any(self._has_gain(r.get('gain', '')) for r in (self.rows or []))
        fieldnames = [f for f in base_fields if f != 'iso'] if drop_iso else base_fields
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=fieldnames, extrasaction='ignore')
        writer.writeheader(); writer.writerows(self.rows or [])
        return buf.getvalue()

    def _refresh_csv_text(self):
        self.csv_view.setPlainText(self._rows_to_csv_str())

    def _copy_csv_to_clipboard(self):
        txt = self._rows_to_csv_str()
        if not self.rows or not txt.strip():
            # the CSV always has its header line, so "no rows" is the real test
            if self.records:
                point_at(self.tree, self.tr("Tick at least one file in this list; only ticked "
                                            "files go into the CSV."))
            else:
                point_at(self.btn_open, self.tr("There is nothing to copy yet. Load your light "
                                                "frames first: click Select Folder… or Add Files…"))
            return
        QGuiApplication.clipboard().setText(txt)
        QMessageBox.information(self, self.tr("Copied"), self.tr("CSV copied to clipboard."))

    # ---------- filter map ----------
    def _load_filter_map(self) -> Dict[str, str]:
        defaults = {"Ha":"4408", "OIII":"4413", "SII":"4418", "L":"4450", "R":"4455", "G":"4445", "B":"4440"}
        self.settings.beginGroup("astrobin_exporter")
        raw = self.settings.value("filter_map", "")
        self.settings.endGroup()
        if not raw:
            blob = ";".join(f"{k}={v}" for k, v in defaults.items())
            self.settings.beginGroup("astrobin_exporter")
            self.settings.setValue("filter_map", blob)
            self.settings.endGroup()
            return defaults.copy()
        mapping: Dict[str, str] = {}
        for chunk in str(raw).split(";"):
            if "=" in chunk:
                k, v = chunk.split("=", 1)
                k, v = k.strip(), v.strip()
                if k and v.isdigit():
                    mapping[k] = v
        return mapping

    def _filters_summary_text(self) -> str:
        if not self._filter_map: return self.tr("No mappings set")
        pairs = sorted(self._filter_map.items(), key=lambda kv: kv[0].lower())
        return ", ".join(f"{k}→{v}" for k, v in pairs)

    def _edit_filters(self):
        names_in_data = sorted({rec.get("FILTER","Unknown") for rec in self.records if rec.get("FILTER")}, key=str.lower)
        dlg = FilterIdDialog(
            self,
            names_in_data,
            self.settings,
            current_map=self._filter_map,
            offline_csv_default=self._offline_csv_default  # <— pass override
        )
        if dlg.exec() == QDialog.DialogCode.Accepted:
            dlg.save_to_settings()
            self._filter_map = self._load_filter_map()
            self.filter_summary.setText(self._filters_summary_text())
            self._recompute()

    def _get_all_profiles(self) -> Dict[str, Dict[str, str]]:
        """Load all saved filter profiles from QSettings."""
        import json
        self.settings.beginGroup("astrobin_exporter/filter_profiles")
        keys = self.settings.childKeys()
        profiles = {}
        for k in keys:
            raw = self.settings.value(k, "")
            try:
                profiles[k] = json.loads(raw)
            except Exception:
                pass
        self.settings.endGroup()
        return profiles

    def _save_profile(self, name: str, mapping: Dict[str, str]):
        """Save a named filter profile to QSettings."""
        import json
        self.settings.beginGroup("astrobin_exporter/filter_profiles")
        self.settings.setValue(name, json.dumps(mapping))
        self.settings.endGroup()

    def _delete_profile(self, name: str):
        """Delete a named filter profile from QSettings."""
        self.settings.beginGroup("astrobin_exporter/filter_profiles")
        self.settings.remove(name)
        self.settings.endGroup()

    def _manage_profiles(self):
        """Open the Save/Load filter profile manager dialog."""
        dlg = FilterProfileDialog(
            parent=self,
            current_map=self._filter_map,
            get_profiles_fn=self._get_all_profiles,
            save_profile_fn=self._save_profile,
            delete_profile_fn=self._delete_profile,
        )
        if dlg.exec() == QDialog.DialogCode.Accepted and dlg.selected_map is not None:
            # User loaded a profile — apply it
            self._filter_map = dlg.selected_map
            # Persist as the active filter map
            blob = ";".join(f"{k}={v}" for k, v in self._filter_map.items())
            self.settings.beginGroup("astrobin_exporter")
            self.settings.setValue("filter_map", blob)
            self.settings.endGroup()
            self.filter_summary.setText(self._filters_summary_text())
            self._recompute()

# ---- wrapper dialog ---------------------------------------------------------

class AstrobinExporterDialog(QDialog):
    def __init__(self, parent=None, offline_filters_csv: Optional[str] = None):
        super().__init__(parent)
        self.setWindowTitle(self.tr("AstroBin Exporter"))
        self.setWindowFlag(Qt.WindowType.Window, True)
        import platform
        if platform.system() == "Darwin":
            self.setWindowFlag(Qt.WindowType.Tool, True)  
        self.setWindowModality(Qt.WindowModality.NonModal)
        self.setModal(False)
        self.resize(980, 640)
        v = QVBoxLayout(self)
        self.tab = AstrobinExportTab(self, offline_filters_csv=offline_filters_csv)
        v.addWidget(self.tab, 1)
        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Close, parent=self)
        btn_reset = make_reset_button(self)
        btns.addButton(btn_reset, QDialogButtonBox.ButtonRole.ActionRole)
        btn_reset.clicked.connect(self.tab._reset_to_factory)
        btns.rejected.connect(self.reject)
        btns.accepted.connect(self.accept)
        v.addWidget(btns)
