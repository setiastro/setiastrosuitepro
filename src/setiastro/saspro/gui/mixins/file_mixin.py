# saspro/gui/mixins/file_mixin.py
"""
File operations mixin for AstroSuiteProMainWindow.
"""
from __future__ import annotations
import os
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional, List, Tuple

from PyQt6.QtCore import Qt, QT_TRANSLATE_NOOP
from PyQt6.QtWidgets import (
    QFileDialog, QMessageBox, QProgressDialog, QApplication,
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QListWidget, QListWidgetItem,
    QPushButton, QDialogButtonBox
)

if TYPE_CHECKING:
    pass

from typing import Sequence



class FitsBundleExportDialog(QDialog):
    """
    Lets the user choose which open image/table views to include in a bundled FITS export.
    Each row is checkable. Checked items will be written as HDUs.
    """

    def __init__(self, parent, entries: Sequence[dict], active_doc=None):
        super().__init__(parent)
        self.setWindowTitle(self.tr("Export Bundled FITS"))
        self.resize(620, 460)

        self._entries = list(entries)
        self._active_doc = active_doc

        lay = QVBoxLayout(self)

        info = QLabel(
            self.tr("Choose which open views to include in the FITS bundle.\n"
            "Checked items will be written as HDUs.\n"
            "Image views become image HDUs. Table views become FITS table HDUs.")
        )
        info.setWordWrap(True)
        lay.addWidget(info)

        self.list_docs = QListWidget(self)
        lay.addWidget(self.list_docs, 1)

        for ent in self._entries:
            doc = ent.get("doc")
            title = str(ent.get("title") or "Untitled")
            tag = self.tr(str(ent.get("tag") or QT_TRANSLATE_NOOP("FitsBundleExportDialog", "View")))

            label = f"[{tag}] {title}"
            if doc is active_doc:
                label += self.tr("  [Active]")

            item = QListWidgetItem(label, self.list_docs)
            item.setFlags(
                item.flags()
                | Qt.ItemFlag.ItemIsUserCheckable
                | Qt.ItemFlag.ItemIsEnabled
                | Qt.ItemFlag.ItemIsSelectable
            )
            item.setCheckState(Qt.CheckState.Checked)
            item.setData(Qt.ItemDataRole.UserRole, ent)

        row = QHBoxLayout()

        self.btn_all = QPushButton(self.tr("Select All"), self)
        self.btn_none = QPushButton(self.tr("Select None"), self)
        self.btn_active = QPushButton(self.tr("Active Only"), self)

        self.btn_all.clicked.connect(self._select_all)
        self.btn_none.clicked.connect(self._select_none)
        self.btn_active.clicked.connect(self._select_active_only)

        row.addWidget(self.btn_all)
        row.addWidget(self.btn_none)
        row.addWidget(self.btn_active)
        row.addStretch(1)
        lay.addLayout(row)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel,
            parent=self,
        )
        buttons.accepted.connect(self._accept_if_valid)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)

    def _select_all(self):
        for i in range(self.list_docs.count()):
            self.list_docs.item(i).setCheckState(Qt.CheckState.Checked)

    def _select_none(self):
        for i in range(self.list_docs.count()):
            self.list_docs.item(i).setCheckState(Qt.CheckState.Unchecked)

    def _select_active_only(self):
        for i in range(self.list_docs.count()):
            item = self.list_docs.item(i)
            ent = item.data(Qt.ItemDataRole.UserRole) or {}
            doc = ent.get("doc")
            item.setCheckState(
                Qt.CheckState.Checked if doc is self._active_doc else Qt.CheckState.Unchecked
            )

    def _accept_if_valid(self):
        if not self.selected_entries():
            return
        self.accept()

    def selected_entries(self):
        out = []
        for i in range(self.list_docs.count()):
            item = self.list_docs.item(i)
            if item.checkState() == Qt.CheckState.Checked:
                ent = item.data(Qt.ItemDataRole.UserRole)
                if ent is not None:
                    out.append(dict(ent))
        return out

class _FitsBundleDialog(QDialog):
    def __init__(self, parent, entries: list[dict], active_index: int = -1):
        super().__init__(parent)
        self.setWindowTitle(self.tr("Export FITS Bundle"))

        self._entries = list(entries)

        lay = QVBoxLayout(self)

        lbl = QLabel(
            self.tr("Choose which open image views to bundle into the FITS file.\n"
            "The first checked item becomes the Primary HDU.")
        )
        lbl.setWordWrap(True)
        lay.addWidget(lbl)

        self.listw = QListWidget(self)
        lay.addWidget(self.listw, 1)

        for i, ent in enumerate(self._entries):
            title = ent.get("title") or self.tr("Image {0}").format(i+1)
            item = QListWidgetItem(title)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsSelectable | Qt.ItemFlag.ItemIsEnabled)

            # default: check all, but put active item first in selection focus
            item.setCheckState(Qt.CheckState.Checked)
            self.listw.addItem(item)

        if 0 <= active_index < self.listw.count():
            self.listw.setCurrentRow(active_index)

        row = QHBoxLayout()
        btn_all = QPushButton(self.tr("Select All"), self)
        btn_none = QPushButton(self.tr("Select None"), self)
        btn_up = QPushButton(self.tr("Move Up"), self)
        btn_down = QPushButton(self.tr("Move Down"), self)

        btn_all.clicked.connect(self._select_all)
        btn_none.clicked.connect(self._select_none)
        btn_up.clicked.connect(self._move_up)
        btn_down.clicked.connect(self._move_down)

        row.addWidget(btn_all)
        row.addWidget(btn_none)
        row.addStretch(1)
        row.addWidget(btn_up)
        row.addWidget(btn_down)
        lay.addLayout(row)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, self)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)

        self.resize(520, 420)

    def _select_all(self):
        for i in range(self.listw.count()):
            self.listw.item(i).setCheckState(Qt.CheckState.Checked)

    def _select_none(self):
        for i in range(self.listw.count()):
            self.listw.item(i).setCheckState(Qt.CheckState.Unchecked)

    def _move_up(self):
        row = self.listw.currentRow()
        if row <= 0:
            return
        item = self.listw.takeItem(row)
        self.listw.insertItem(row - 1, item)
        self.listw.setCurrentRow(row - 1)

    def _move_down(self):
        row = self.listw.currentRow()
        if row < 0 or row >= self.listw.count() - 1:
            return
        item = self.listw.takeItem(row)
        self.listw.insertItem(row + 1, item)
        self.listw.setCurrentRow(row + 1)

    def selected_entries(self) -> list[dict]:
        out = []
        for i in range(self.listw.count()):
            item = self.listw.item(i)
            if item.checkState() == Qt.CheckState.Checked:
                ent = dict(item.data(Qt.ItemDataRole.UserRole) or {})
                ent["title"] = item.text()
                out.append(ent)
        return out


class FileMixin:
    """
    Mixin for file operations.
    
    Provides methods for opening, saving, importing, and exporting files.
    """
    
    @staticmethod
    def _filter_for_ext(filters: str, ext: str) -> Optional[str]:
        """
        The entry in a ";;"-joined filter string that accepts *ext*.

        Used so Save As can pre-select the filter matching the file the
        document came from. Without it Qt falls back to the FIRST filter and
        appends ITS first pattern, which is how a ".fit" comes back ".fits".
        """
        e = (ext or "").lower().lstrip(".")
        if not e:
            return None
        for entry in (filters or "").split(";;"):
            # A label can carry parentheses of its own -- "SYQ (SyQon)
            # (*.syq)" -- so take the group holding the patterns, not simply
            # the first one.
            for grp in re.findall(r"\(([^)]*)\)", entry):
                if "*" not in grp:
                    continue
                pats = [q.strip().lower().lstrip("*.") for q in grp.split()]
                if e in pats:
                    return entry
        return None

    @staticmethod
    def _with_ext(stem: str, ext: str) -> str:
        """stem + ext, except that a compressed FITS keeps an inner FITS
        extension: "name.fit.fz", the spelling Siril and fpack write."""
        if (ext or "").lower() == ".fz" and \
                os.path.splitext(stem)[1].lower() not in (".fit", ".fits", ".fts"):
            return stem + ".fit.fz"
        return stem + ext

    @staticmethod
    def _doc_original_ext(doc) -> str:
        """The extension the document was opened from, '' if unknown."""
        meta = (getattr(doc, "metadata", {}) or {})
        fp = str(meta.get("file_path", "") or "")
        if "::" in fp:                     # "/x/y.fits::HDU 2"
            fp = fp.split("::", 1)[0]
        ext = os.path.splitext(fp)[1].lower()
        if ext:
            return ext
        fmt = str(meta.get("original_format", "") or "").lower().lstrip(".")
        if fmt and fmt not in ("internal", ""):
            return "." + fmt
        return ""

    def _confirm_adjusted_filename(self, before: str, path: str) -> bool:
        """The name typed in the save dialog was changed to a safe form, so the
        dialog's own overwrite question was about a different file. Confirm the
        name that will be written; overwriting is red. True = save."""
        from setiastro.saspro.widgets.action_prompt import Action, ask_action
        final = os.path.basename(path)
        text = self.tr("The filename was changed to a safe form:\n\n  {typed}\n-> {final}") \
            .replace("{typed}", os.path.basename(before)).replace("{final}", final)
        if os.path.exists(path):
            text += "\n\n" + self.tr('"{name}" already exists in that folder.').replace("{name}", final)
            act = Action("save", self.tr("Overwrite"), "risky",
                         self.tr('Replaces the existing "{name}".').replace("{name}", final))
        else:
            act = Action("save", self.tr("Save"), "recommended",
                         self.tr('Saves it as "{name}".').replace("{name}", final))
        return ask_action(self, self.tr("Filename adjusted"), text, [act]) == "save"

    def _pick_moved_file(self, old_path: str, title: str, filters: str) -> str:
        """File picker for a file that is no longer where a list remembers it,
        opened in the nearest folder that still exists. '' = cancelled."""
        start = os.path.dirname(old_path)
        while start and not os.path.isdir(start):
            parent = os.path.dirname(start)
            start = "" if parent == start else parent
        name = os.path.basename(old_path)
        path, _ = QFileDialog.getOpenFileName(
            self, title, os.path.join(start, name) if start else name, filters)
        return path or ""

    def _load_recent_lists(self):
        """Load recent files and projects from settings."""
        if not hasattr(self, "settings"):
            return
        
        self._recent_image_paths = self.settings.value("recent/images", [], type=list) or []
        self._recent_project_paths = self.settings.value("recent/projects", [], type=list) or []
    
    def _save_recent_lists(self):
        """Save recent files and projects to settings."""
        if not hasattr(self, "settings"):
            return
        
        self.settings.setValue("recent/images", self._recent_image_paths[:self._recent_max])
        self.settings.setValue("recent/projects", self._recent_project_paths[:self._recent_max])
    
    def _open_recent_image(self, path: str):
        """
        Open a recent image file.
        
        Args:
            path: Path to the image file
        """
        if hasattr(self, "open_files"):
            self.open_files([path])
    
    def _open_recent_project(self, path: str):
        """
        Open a recent project file.
        
        Args:
            path: Path to the project file
        """
        if hasattr(self, "load_project"):
            self.load_project(path)
    
    def _add_to_recent_images(self, path: str):
        """
        Add a path to recent images list.
        
        Args:
            path: Path to add
        """
        if path in self._recent_image_paths:
            self._recent_image_paths.remove(path)
        self._recent_image_paths.insert(0, path)
        self._recent_image_paths = self._recent_image_paths[:self._recent_max]
        self._save_recent_lists()
        if hasattr(self, "_rebuild_recent_menus"):
            self._rebuild_recent_menus()
    
    def _collect_open_bundle_entries(self) -> tuple[list[dict], object | None]:
        """
        Return (entries, active_doc) for currently open bundle-capable views.
        Supports:
        - image docs
        - table docs

        Each entry:
            {
                "title": str,
                "doc": object,
                "subwindow": QMdiSubWindow | None,
                "kind": "image" | "table",
                "tag": "Image" | "Table" | "Vector Table",
            }
        """
        entries: list[dict] = []
        active_doc = None

        mdi = getattr(self, "mdi", None)
        if mdi is None:
            return entries, active_doc

        active_sw = None
        try:
            active_sw = mdi.activeSubWindow()
        except Exception:
            active_sw = None

        for sw in mdi.subWindowList():
            try:
                w = sw.widget()
            except Exception:
                w = None

            doc = None
            try:
                doc = getattr(w, "document", None) or getattr(sw, "document", None)
            except Exception:
                doc = None

            if doc is None:
                continue

            meta = getattr(doc, "metadata", {}) or {}
            img = getattr(doc, "image", None)
            rows = getattr(doc, "rows", None)
            headers = getattr(doc, "headers", None)

            kind = None
            tag = None

            if img is not None:
                kind = "image"
                tag = QT_TRANSLATE_NOOP("FitsBundleExportDialog", "Image")
            elif rows is not None and headers is not None:
                kind = "table"
                if str(meta.get("doc_subtype", "")).lower() == "vector":
                    tag = QT_TRANSLATE_NOOP("FitsBundleExportDialog", "Vector Table")
                else:
                    tag = QT_TRANSLATE_NOOP("FitsBundleExportDialog", "Table")
            else:
                continue

            try:
                title = (sw.windowTitle() or "").strip()
            except Exception:
                title = ""

            if not title:
                try:
                    if hasattr(doc, "display_name") and callable(doc.display_name):
                        title = str(doc.display_name())
                    else:
                        title = str(meta.get("display_name", "Untitled"))
                except Exception:
                    title = "Untitled"

            ent = {
                "title": title,
                "doc": doc,
                "subwindow": sw,
                "kind": kind,
                "tag": tag,
            }
            entries.append(ent)

            if sw is active_sw:
                active_doc = doc

        return entries, active_doc

    def create_table(self):
        from setiastro.saspro.subwindow import CreateTableDialog
        import traceback

        dlg = CreateTableDialog(self)
        if dlg.exec() != dlg.DialogCode.Accepted:
            return

        specs = dlg.column_specs()
        headers = [c.name for c in specs]
        kinds = [c.kind for c in specs]
        nrows = dlg.row_count()

        rows = []
        for _ in range(nrows):
            row = []
            for kind in kinds:
                if kind == "bool":
                    row.append(False)
                else:
                    row.append("")
            rows.append(row)

        meta = {
            "doc_type": "table",
            "editable": True,
            "column_kinds": kinds,
            "display_name": dlg.table_name(),
            "original_format": "internal",
        }

        try:
            doc = self.docman.create_table_document(
                headers=headers,
                rows=rows,
                metadata=meta,
                title=dlg.table_name(),
            )
        except Exception as e:
            traceback.print_exc()
            QMessageBox.critical(
                self,
                self.tr("Create Table"),
                self.tr("Failed to create table document:\n\n{0}: {1}").format(type(e).__name__, e),
            )
            return

        self._log(
            f"Created table: {dlg.table_name()} "
            f"(rows={len(rows)}, cols={len(headers)}, editable=True)"
        )

        # Only spawn manually if your app really needs it.
        # But DO NOT swallow errors.
        try:
            if hasattr(self, "_spawn_subwindow_for"):
                self._spawn_subwindow_for(doc)
        except Exception as e:
            traceback.print_exc()
            QMessageBox.critical(
                self,
                self.tr("Create Table"),
                self.tr("Table document was created, but the table view failed to open:\n\n{0}: {1}").format(type(e).__name__, e),
            )
            return
    
    def export_fits_bundle(self):
        from setiastro.saspro.main_helpers import (
            best_doc_name as _best_doc_name,
            normalize_save_path_chosen_filter as _normalize_save_path_chosen_filter,
        )
        from setiastro.saspro.file_utils import _sanitize_filename
        from setiastro.saspro.save_options import ExportDialog

        entries, active_doc = self._collect_open_bundle_entries()
        if not entries:
            QMessageBox.information(
                self,
                self.tr("Export FITS Bundle"),
                self.tr("There are no open image or table views to export.")
            )
            return

        chooser = FitsBundleExportDialog(
            self,
            entries,
            active_doc=active_doc,
        )
        if chooser.exec() != chooser.DialogCode.Accepted:
            return

        selected_entries = chooser.selected_entries()
        if not selected_entries:
            QMessageBox.information(
                self,
                self.tr("Export FITS Bundle"),
                self.tr("No views were selected.")
            )
            return

        candidate_dir = self.settings.value("paths/last_save_dir", "", type=str) or ""
        if not candidate_dir or not os.path.isdir(candidate_dir):
            try:
                doc = active_doc or (selected_entries[0].get("doc") if selected_entries else None)
                if doc is not None:
                    orig_path = (getattr(doc, "metadata", {}) or {}).get("file_path", "") or ""
                    if "::" in orig_path:
                        orig_path = orig_path.split("::", 1)[0]
                    if orig_path:
                        pdir = os.path.dirname(orig_path)
                        if pdir and os.path.isdir(pdir):
                            candidate_dir = pdir
            except Exception:
                pass

        if not candidate_dir or not os.path.isdir(candidate_dir):
            from pathlib import Path
            candidate_dir = str(Path.home())

        try:
            base_doc = active_doc or selected_entries[0].get("doc")
            suggested = _best_doc_name(base_doc) if base_doc else "fits_bundle"
        except Exception:
            suggested = "fits_bundle"

        suggested = os.path.splitext(suggested)[0] + "_bundle"
        suggested = _sanitize_filename(suggested)
        suggested_path = os.path.join(candidate_dir, suggested)

        path, selected_filter = QFileDialog.getSaveFileName(
            self,
            self.tr("Export FITS Bundle"),
            suggested_path,
            "FITS (*.fits *.fit)"
        )
        if not path:
            return

        before = path
        path, ext_norm = _normalize_save_path_chosen_filter(path, selected_filter)

        if os.path.basename(before) != os.path.basename(path):
            if not self._confirm_adjusted_filename(before, path):
                return
            self._log(f"Adjusted filename for safety:\n  {before}\n-> {path}")

        dlg = ExportDialog(
            self,
            ext_norm,
            "32-bit floating point",
            current_jpeg_quality=None,
            settings=self.settings,
            row_order_option=False,     # bundles are written top-down
        )
        if dlg.exec() != dlg.DialogCode.Accepted:
            return

        chosen_bd = dlg.selected_bit_depth()
        export_opts = dlg.export_options()

        try:
            self.docman.save_fits_bundle(
                selected_entries,
                path,
                bit_depth_override=chosen_bd,
                export_opts=export_opts,
            )
            self._log(
                f"Exported FITS bundle: {path} "
                f"({chosen_bd}, {len(selected_entries)} view(s))"
            )
            self._add_recent_image(path)
            self.settings.setValue("paths/last_save_dir", os.path.dirname(path))
        except Exception as e:
            QMessageBox.critical(
                self,
                self.tr("Export FITS Bundle failed"),
                str(e),
            )

    def _add_to_recent_projects(self, path: str):
        """
        Add a path to recent projects list.
        
        Args:
            path: Path to add
        """
        if path in self._recent_project_paths:
            self._recent_project_paths.remove(path)
        self._recent_project_paths.insert(0, path)
        self._recent_project_paths = self._recent_project_paths[:self._recent_max]
        self._save_recent_lists()
        if hasattr(self, "_rebuild_recent_menus"):
            self._rebuild_recent_menus()

    def open_files(self):
        # One-stop "All Supported" plus focused groups the user can switch to
        filters = (
            "All Supported (*.png *.jpg *.jpeg *.webp *.jxl *.tif *.tiff "
            "*.fits *.fit *.fts *.fits.gz *.fit.gz *.fz *.xisf *.syq *.asdf *.pdf "
            "*.cr2 *.cr3 *.nef *.arw *.dng *.raf *.orf *.rw2 *.pef *.psb *.psd);;"
            "PDF (*.pdf);;"
            "Astro (FITS/XISF/SYQ/ASDF) (*.xisf *.syq *.asdf *.fits *.fit *.fts *.fits.gz *.fit.gz *.fz);;"
            "SYQ (SyQon) (*.syq);;"
            "ASDF (Roman Space Telescope) (*.asdf);;"
            "RAW Images (*.cr2 *.cr3 *.nef *.arw *.dng *.raf *.orf *.rw2 *.pef);;"
            "Photoshop Documents (*.psb *.psd);;"
            "Common Images (*.png *.jpg *.jpeg *.webp *.jxl *.tif *.tiff);;"
            "All Files (*)"
        )

        # read last dir; validate it still exists
        last_dir = self.settings.value("paths/last_open_dir", "", type=str) or ""
        if last_dir and not os.path.isdir(last_dir):
            last_dir = ""

        paths, _ = QFileDialog.getOpenFileNames(self, self.tr("Open Images"), last_dir, filters)
        if not paths:
            return

        # store the directory of the first picked file
        try:
            self.settings.setValue("paths/last_open_dir", os.path.dirname(paths[0]))
        except Exception:
            pass

        self._open_image_paths(paths)

    def _open_image_paths(self, paths):
        """Open image files the File > Open way: PDFs, the .syq busy popup, one
        warning per file that fails (the rest still open), recent images, and
        cascade placement. Files dropped on the workspace or on a view come
        here too (shortcuts.ShortcutCanvas.open_dropped_files)."""
        # ---- BEGIN batch open (stable placement) ----
        try:
            self._mdi_begin_open_batch(mode="cascade")
        except Exception:
            pass

        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            # open each path (doc_manager should emit documentAdded; no manual spawn)
            for p in paths:
                try:
                    if p.lower().endswith(".pdf"):
                        self._open_pdf(p)
                        continue
                    _syq_busy = (
                        self._show_bundle_busy(self.tr("Unpacking and Opening Bundled File..."))
                        if p.lower().endswith(".syq") else None
                    )
                    try:
                        _ = self.docman.open_path(p)
                    finally:
                        if _syq_busy is not None:
                            try:
                                _syq_busy.close()
                            except Exception:
                                pass
                    self._log(f"Opened: {p}")
                    self._add_recent_image(p)

                    # Increment statistics
                    try:
                        count = self.settings.value("stats/opened_images_count", 0, type=int)
                        self.settings.setValue("stats/opened_images_count", count + 1)
                    except Exception:
                        pass

                    # Let Qt paint newly spawned subwindows as we go
                    QApplication.processEvents()

                except Exception as e:
                    QMessageBox.warning(self, self.tr("Open failed"), f"{p}\n\n{e}")
                    QApplication.processEvents()
        finally:
            QApplication.restoreOverrideCursor()
            try:
                self._mdi_end_open_batch()
            except Exception:
                pass

    def _show_bundle_busy(self, text: str = "Unpacking and Opening Bundled File..."):
        """
        Indeterminate busy popup shown while a bundled container (.syq) is
        unpacked and its image layers are opened — same idiom as the project
        load/save dialog. Returns the QProgressDialog (call .close() when done),
        or None if it couldn't be created. A processEvents() forces it to paint
        before the (synchronous) open blocks the event loop.
        """
        try:
            dlg = QProgressDialog(self.tr(text), "", 0, 0, self)
            dlg.setWindowTitle(self.tr("Opening"))
            try:
                dlg.setWindowModality(Qt.WindowModality.ApplicationModal)
            except AttributeError:
                dlg.setWindowModality(Qt.ApplicationModal)  # PyQt5 fallback
            try:
                dlg.setCancelButton(None)
            except TypeError:
                dlg.setCancelButtonText("")
            dlg.setMinimumDuration(0)
            dlg.setAutoClose(False)
            dlg.setAutoReset(False)
            dlg.show()
            QApplication.processEvents()
            return dlg
        except Exception:
            return None

    def _open_pdf(self, path: str):
        try:
            import pypdfium2 as pdfium
        except ImportError:
            QMessageBox.warning(
                self, self.tr("PDF Support"),
                self.tr("pypdfium2 is required to open PDF files.\n\n"
                "Install it with:  pip install pypdfium2")
            )
            return

        try:
            pdf = pdfium.PdfDocument(path)
        except Exception as e:
            QMessageBox.critical(self, self.tr("Open PDF"), self.tr("Failed to open PDF:\n{0}").format(e))
            return

        n_pages = len(pdf)
        stem = os.path.splitext(os.path.basename(path))[0]

        # Ask DPI if multi-page so user knows what they're getting into
        dpi = 150
        if n_pages > 1:
            from PyQt6.QtWidgets import QInputDialog
            dpi, ok = QInputDialog.getInt(
                self, self.tr("Open PDF"),
                self.tr("PDF has {0} pages. Render DPI:").format(n_pages),
                150, 72, 600, 50
            )
            if not ok:
                return

        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            for i, page in enumerate(pdf):
                try:
                    bitmap = page.render(scale=dpi / 72.0)
                    pil_img = bitmap.to_pil()
                    import numpy as np
                    arr = np.asarray(pil_img, dtype=np.float32) / 255.0
                    # ensure HWC RGB
                    if arr.ndim == 2:
                        arr = np.stack([arr] * 3, axis=-1)
                    elif arr.shape[2] == 4:
                        arr = arr[:, :, :3]

                    title = f"{stem}_page{i + 1}" if n_pages > 1 else stem
                    meta = {
                        "display_name": title,
                        "file_path": f"{path}::page{i + 1}",
                        "original_format": "pdf",
                        "bit_depth": "8-bit",
                        "is_mono": False,
                        "pdf_page": i + 1,
                        "pdf_dpi": dpi,
                    }
                    page_doc = self.docman.open_array(arr, metadata=meta, title=title)
                    if page_doc is not None:
                        page_doc.saved_to_file = True   # the PDF on disk has it
                    QApplication.processEvents()
                except Exception as e:
                    print(f"[PDF] Page {i + 1} failed: {e}")
        finally:
            QApplication.restoreOverrideCursor()

    def save_active(self):
        from setiastro.saspro.main_helpers import (
            best_doc_name as _best_doc_name,
            normalize_save_path_chosen_filter as _normalize_save_path_chosen_filter,
        )
        from setiastro.saspro.file_utils import _sanitize_filename
        
        doc = self._active_doc()
        if not doc:
            return

        filters = (
            "FITS (*.fits *.fit *.fts);;"
            "Compressed FITS (*.fz);;"
            "XISF (*.xisf);;"
            "SYQ (SyQon) (*.syq);;"
            "TIFF (*.tif *.tiff);;"
            "PNG (*.png);;"
            "JPEG (*.jpg *.jpeg);;"
            "WebP (*.webp);;"
            "JPEG XL (*.jxl);;"
            "Photoshop Large Doc (*.psb)"
        )

        # --- Determine initial directory nicely -----------------------------
        # 1) Try the document's original file path (strip any "::HDU" or "::XISF[...]" suffix)
        orig_path = (doc.metadata or {}).get("file_path", "") or ""
        if "::" in orig_path:
            # e.g. "/foo/bar/file.fits::HDU 2" or "...::XISF[3]"
            orig_path_fs = orig_path.split("::", 1)[0]
        else:
            orig_path_fs = orig_path

        candidate_dir = ""
        try:
            if orig_path_fs:
                pdir = os.path.dirname(orig_path_fs)
                if pdir and os.path.isdir(pdir):
                    candidate_dir = pdir
        except Exception:
            candidate_dir = ""

        # 2) Else, fall back to last save dir setting
        if not candidate_dir:
            candidate_dir = self.settings.value("paths/last_save_dir", "", type=str) or ""

        # 3) Else, home directory
        if not candidate_dir or not os.path.isdir(candidate_dir):
            from pathlib import Path
            candidate_dir = str(Path.home())

        # --- Suggest a sane filename ---------------------------------------
        suggested = _best_doc_name(doc)
        suggested_safe = _sanitize_filename(os.path.splitext(suggested)[0])

        # Offer the extension the document came in with, and pre-select the
        # filter that owns it. Stripping the extension and letting the dialog
        # default meant a file opened as ".fit" was offered back as ".fits" --
        # a different filename, so Save As quietly produced a second copy
        # beside the original rather than overwriting it.
        _orig_ext = self._doc_original_ext(doc)
        _sel_filter = self._filter_for_ext(filters, _orig_ext)
        if _sel_filter:
            suggested_safe = self._with_ext(suggested_safe, _orig_ext)
        suggested_path = os.path.join(candidate_dir, suggested_safe)

        # --- Open dialog ----------------------------------------
        path, selected_filter = QFileDialog.getSaveFileName(
            self, self.tr("Save As"), suggested_path, filters, _sel_filter or ""
        )
        if not path:
            return

        before = path
        _typed_ext = os.path.splitext(before)[1].lower()
        path, ext_norm = _normalize_save_path_chosen_filter(path, selected_filter)
        # Normalisation may swap a perfectly valid extension for the filter's
        # first pattern. If what the user had is also accepted by the filter
        # they chose, keep theirs.
        if _typed_ext and os.path.splitext(path)[1].lower() != _typed_ext:
            if self._filter_for_ext(selected_filter or "", _typed_ext):
                path = os.path.splitext(path)[0] + _typed_ext

        # If sanitization changed the filename, the native dialog's own overwrite
        #sasprompt fired on the name the user TYPED — which may differ from what we're
        # about to write. Warn here so we don't silently clobber a different file.
        if os.path.basename(before) != os.path.basename(path):
            if not self._confirm_adjusted_filename(before, path):
                return
            self._log(f"Adjusted filename for safety:\n  {before}\n-> {path}")

        # --- Bit depth selection ----------------------------------------
        from setiastro.saspro.save_options import ExportDialog
        from setiastro.saspro.doc_manager import document_source_bottom_up
        current_bd = doc.metadata.get("bit_depth")
        current_jq = (doc.metadata or {}).get("jpeg_quality", None)

        dlg = ExportDialog(
            self, ext_norm, current_bd,
            current_jpeg_quality=current_jq,
            settings=self.settings,   # so it remembers per-format defaults
            source_bottom_up=document_source_bottom_up(doc.metadata),
        )
        if dlg.exec() != dlg.DialogCode.Accepted:
            return

        chosen_bd = dlg.selected_bit_depth()
        chosen_jq = dlg.selected_jpeg_quality()
        export_opts = dlg.export_options()

        # --- Save & remember folder ----------------------------------------
        try:
            retargeted = self.docman.save_document(
                doc, path,
                bit_depth_override=chosen_bd,
                jpeg_quality=chosen_jq,
                export_opts=export_opts,
            )
            if retargeted is False:
                self._log(f"Saved a copy: {path} ({chosen_bd}). "
                          "The open image keeps its full bit depth and its source file.")
            else:
                self._log(f"Saved: {path} ({chosen_bd})")
            self._add_recent_image(path)
            self.settings.setValue("paths/last_save_dir", os.path.dirname(path))
        except Exception as e:
            QMessageBox.critical(self, self.tr("Save failed"), str(e))

    def _load_recent_lists(self):
        """Load MRU lists from QSettings."""
        def _as_list(val):
            if val is None:
                return []
            if isinstance(val, list):
                return [str(v) for v in val if v]
            if isinstance(val, str):
                if not val:
                    return []
                # allow ";;" separated fallback if ever needed
                return [s for s in val.split(";;") if s]
            return []

        self._recent_image_paths = _as_list(
            self.settings.value("recent/image_paths", [])
        )
        self._recent_project_paths = _as_list(
            self.settings.value("recent/project_paths", [])
        )

        # Enforce max + uniqueness (most recent first)
        def _dedupe_keep_order(seq):
            seen = set()
            out = []
            for p in seq:
                if p in seen:
                    continue
                seen.add(p)
                out.append(p)
            return out[: self._recent_max]

        self._recent_image_paths = _dedupe_keep_order(self._recent_image_paths)
        self._recent_project_paths = _dedupe_keep_order(self._recent_project_paths)

    def _save_recent_lists(self):
        try:
            self.settings.setValue("recent/image_paths", self._recent_image_paths)
            self.settings.setValue("recent/project_paths", self._recent_project_paths)
        except Exception:
            pass

    def _open_recent_image(self, path: str):
        if not path:
            return
        if not os.path.exists(path):
            from setiastro.saspro.widgets.action_prompt import Action, ask_action
            choice = ask_action(
                self, self.tr("File not found"),
                self.tr("This file is no longer there (moved, renamed or deleted):\n{path}").replace("{path}", path),
                [Action("remove", self.tr("Remove from List"), "recommended",
                        self.tr("Takes it off the recent images list.")),
                 Action("locate", self.tr("Locate…"), "neutral",
                        self.tr("Pick the file where it is now. It opens and takes this "
                                "entry's place in the list."))])
            if choice == "locate":
                new_path = self._pick_moved_file(path, self.tr("Locate Image"), "All Files (*)")
                if not new_path:
                    return
            elif choice != "remove":
                return
            self._recent_image_paths = [p for p in self._recent_image_paths if p != path]
            self._save_recent_lists()
            self._rebuild_recent_menus()
            if choice == "locate":
                self._open_recent_image(new_path)
            return

        try:
            self.docman.open_path(path)
            self._log(f"Opened (recent): {path}")
            # bump to front
            self._add_recent_image(path)
        except Exception as e:
            QMessageBox.warning(self, self.tr("Open failed"), f"{path}\n\n{e}")

    def _open_recent_images(self, paths):
        """Several recent images at once (the start panel's Open Selected), the
        File > Open way: one batch, cascaded, one warning per file that fails.
        `paths` in recent-list order; opened oldest first, so the list keeps its
        order and the newest is in front. One that is no longer there gets
        _open_recent_image's Remove / Locate question first."""
        here = []
        for p in reversed([p for p in paths if p]):
            if os.path.exists(p):
                here.append(p)
            else:
                self._open_recent_image(p)       # asks; Locate opens it from there
        if here:
            self._open_image_paths(here)

    def _open_recent_project(self, path: str):
        if not path:
            return
        if not os.path.exists(path):
            from setiastro.saspro.widgets.action_prompt import Action, ask_action
            choice = ask_action(
                self, self.tr("Project not found"),
                self.tr("This project file is no longer there (moved, renamed or deleted):\n{path}").replace("{path}", path),
                [Action("remove", self.tr("Remove from List"), "recommended",
                        self.tr("Takes it off the recent projects list.")),
                 Action("locate", self.tr("Locate…"), "neutral",
                        self.tr("Pick the project where it is now. It loads and takes this "
                                "entry's place in the list."))])
            if choice == "locate":
                new_path = self._pick_moved_file(path, self.tr("Locate Project"),
                                                 "SetiAstro Project (*.sas)")
                if not new_path:
                    return
            elif choice != "remove":
                return
            self._recent_project_paths = [p for p in self._recent_project_paths if p != path]
            self._save_recent_lists()
            self._rebuild_recent_menus()
            if choice == "locate":
                self._open_recent_project(new_path)
            return

        if not self._prepare_for_project_load(self.tr("Load Project")):
            return

        self._do_load_project_path(path)

    def _add_recent_image(self, path: str):
        p = os.path.abspath(path)
        self._recent_image_paths = [p] + [
            x for x in self._recent_image_paths if x != p
        ]
        self._recent_image_paths = self._recent_image_paths[: self._recent_max]
        self._save_recent_lists()
        self._rebuild_recent_menus()

    def _add_recent_project(self, path: str):
        p = os.path.abspath(path)
        self._recent_project_paths = [p] + [
            x for x in self._recent_project_paths if x != p
        ]
        self._recent_project_paths = self._recent_project_paths[: self._recent_max]
        self._save_recent_lists()
        self._rebuild_recent_menus()

    def _save_project(self):
        path, _ = QFileDialog.getSaveFileName(
            self, self.tr("Save Project"), "", "SetiAstro Project (*.sas)"
        )
        if not path:
            return
        if not path.lower().endswith(".sas"):
            path += ".sas"

        docs = self._collect_open_documents()
        if not docs:
            QMessageBox.warning(self, self.tr("Save Project"), self.tr("No documents to save."))
            return

        try:
            compress = self._ask_project_compress()  # your existing yes/no dialog
        except Exception as e:
            QMessageBox.critical(self, self.tr("Save Project"), self.tr("Failed to save:\n{e}").replace("{e}", str(e)))
            return
        self._start_project_save(path, docs, compress)

    def _start_project_save(self, path: str, docs: list, compress: bool, *,
                            allow_missing_history: bool = False):
        try:
            # Busy dialog (indeterminate)
            dlg = QProgressDialog(self.tr("Saving project..."), "", 0, 0, self)
            dlg.setWindowTitle(self.tr("Saving"))
            # PyQt6 (with PyQt5 fallback if you ever run it there)
            try:
                dlg.setWindowModality(Qt.WindowModality.ApplicationModal)
            except AttributeError:
                dlg.setWindowModality(Qt.ApplicationModal)  # PyQt5

            # Hide the cancel button (API differs across versions)
            try:
                dlg.setCancelButton(None)
            except TypeError:
                dlg.setCancelButtonText("")

            dlg.setAutoClose(False)
            dlg.setAutoReset(False)
            dlg.setMinimumDuration(0)
            dlg.show()

            # Threaded save
            from setiastro.saspro.widgets.common_utilities import ProjectSaveWorker as _ProjectSaveWorker

            self._proj_save_worker = _ProjectSaveWorker(
                path,
                docs,
                getattr(self, "shortcuts", None),
                getattr(self, "mdi", None),
                compress,
                getattr(self, "window_shelf", None),
                parent=self,
                allow_missing_history=allow_missing_history,
            )
            worker = self._proj_save_worker

            def _on_proj_save_progress(done, total, view, _step):
                # one step per image: current images plus undo/redo states
                try:
                    if total > 0 and dlg.maximum() != total:
                        dlg.setRange(0, total)
                    dlg.setLabelText(
                        self.tr("Saving project: image {0} of {1}").format(done, total)
                        + (f"\n{view}" if view else ""))
                    dlg.setValue(min(done, total))
                except RuntimeError:
                    pass        # the dialog is gone

            self._proj_save_worker.progress.connect(_on_proj_save_progress)

            def _on_proj_save_ok():
                dlg.close()
                for d in docs:   # in the project file now (Exit's "never saved")
                    try:
                        d.saved_to_file = True
                    except Exception:
                        pass
                self._log("Project saved.")
                self._add_recent_project(path)

            def _on_proj_history_missing(missing):
                dlg.close()
                if self._ask_save_without_steps(missing):
                    self._start_project_save(path, docs, compress, allow_missing_history=True)

            self._proj_save_worker.ok.connect(_on_proj_save_ok)
            self._proj_save_worker.history_missing.connect(_on_proj_history_missing)
            self._proj_save_worker.error.connect(
                lambda msg: (
                    dlg.close(),
                    # the console flags a run that printed an error
                    print(f"[Project] Save failed: {msg}", flush=True),
                    QMessageBox.critical(self, self.tr("Save Project"), self.tr("Failed to save:\n{msg}").replace("{msg}", msg)),
                )
            )
            def _on_proj_save_finished():
                if getattr(self, "_proj_save_worker", None) is worker:
                    self._proj_save_worker = None

            self._proj_save_worker.finished.connect(_on_proj_save_finished)
            # The process console follows the save: started inside activity(),
            # the worker thread keeps it open until it ends ("✓ finished").
            try:
                from setiastro.saspro.process_console import activity as _pc_activity
            except Exception:
                _pc_activity = None
            if _pc_activity is not None:
                with _pc_activity("Save Project", os.path.basename(path), parent=self, image=""):
                    self._proj_save_worker.start()
            else:
                self._proj_save_worker.start()

        except Exception as e:
            QMessageBox.critical(self, self.tr("Save Project"), self.tr("Failed to save:\n{e}").replace("{e}", str(e)))

    def _ask_save_without_steps(self, missing: list) -> bool:
        """Undo/redo images are gone from the swap folder: save the project
        without them? `missing` is [(view, "undo 3/12", step name), ...]."""
        lines = [f"{view}: {step} ({name})" for view, step, name in missing]
        for line in lines:
            print(f"[Project] Could not read back {line}", flush=True)
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle(self.tr("Save Project"))
        box.setText(self.tr("Some undo steps could not be read back, so the project was not saved."))
        info = self.tr(
            "Nothing has been written, and an earlier save under this name is unchanged.\n\n"
            "You can save the project without these steps. Your images are saved as they are now. "
            "In each image listed here, the undo steps older than the missing one are left out too, "
            "because undo could not get past the gap.")
        shown = lines[:8]
        if len(lines) > len(shown):
            shown.append(self.tr("... and {0} more").format(len(lines) - len(shown)))
        box.setInformativeText(info + "\n\n" + "\n".join(shown))
        save = box.addButton(self.tr("Save Without Them"), QMessageBox.ButtonRole.AcceptRole)
        cancel = box.addButton(QMessageBox.StandardButton.Cancel)
        box.setDefaultButton(cancel)
        box.exec()
        return box.clickedButton() is save

    def _load_project(self):
        # warn / clear current desktop
        if not self._prepare_for_project_load(self.tr("Load Project")):
            return

        path, _ = QFileDialog.getOpenFileName(
            self, self.tr("Load Project"), "", "SetiAstro Project (*.sas)"
        )
        if not path:
            return

        self._do_load_project_path(path)

    def _new_project(self):
        if not self._confirm_discard(title=self.tr("New Project"),
                                    msg=self.tr("Start a new project? This closes all views and clears desktop shortcuts."),
                                    action_label=self.tr("Start New Project")):
            return

        # Close views + docs + shelf
        self._close_all_subwindows()
        self._clear_all_documents()
        self._clear_minimized_shelf()

        # Clear desktop shortcuts (widgets + persisted positions)
        try:
            if getattr(self, "shortcuts", None):
                self.shortcuts.clear()
            else:
                # Fallback: wipe persisted layout so nothing reloads later
                from PyQt6.QtCore import QSettings
                from setiastro.saspro.shortcuts import SET_KEY_V1, SET_KEY_V2
                s = QSettings()
                s.setValue(SET_KEY_V2, "[]")
                s.remove(SET_KEY_V1)
                s.sync()
        except Exception:
            pass

        # (Optional) keep canvas ready for fresh adds
        try:
            if getattr(self, "shortcuts", None):
                self.shortcuts.canvas.raise_()
                self.shortcuts.canvas.show()
                self.shortcuts.canvas.setFocus()
        except Exception:
            pass

        self._log("New project workspace ready.")

    def _collect_open_documents(self):
        # Prefer DocManager if present
        dm = getattr(self, "doc_manager", None) or getattr(self, "docman", None)
        if dm is not None and getattr(dm, "_docs", None) is not None:
            return list(dm._docs)

        # Fallback: harvest from open subwindows
        docs = []
        for sw in self.mdi.subWindowList():
            try:
                view = sw.widget()
                doc = getattr(view, "document", None)
                if doc is not None:
                    docs.append(doc)
            except Exception:
                pass
        return docs

    def _checkpoint_now(self):
        """One-click Checkpoint Save: a numbered copy (…_proc1, …_proc2) written
        beside the source file, same format, including the paired _stars view.
        The full options (destination, format, tag, folder export, bundles) live
        in the Save Checkpoint / Export dialog on the toolbar dropdown."""
        from setiastro.saspro.export_fits import run_checkpoint_now
        run_checkpoint_now(self)

    def save_active_as_format(self, fmt: str):
        """
        Save active document directly in a specific format,
        pre-populating the file dialog with the right extension.
        fmt: 'fits', 'xisf', 'syq', 'tiff', 'png', 'jpeg', 'webp', 'jxl', 'psb'
        """
        from setiastro.saspro.main_helpers import (
            best_doc_name as _best_doc_name,
            normalize_save_path_chosen_filter as _normalize_save_path_chosen_filter,
        )
        from setiastro.saspro.file_utils import _sanitize_filename

        doc = self._active_doc()
        if not doc:
            return

        fmt_map = {
            "fits":  ("FITS (*.fits *.fit *.fts)",         ".fits"),
            "fz":    ("Compressed FITS (*.fz)",           ".fz"),
            "xisf":  ("XISF (*.xisf)",                   ".xisf"),
            "syq":   ("SYQ (SyQon) (*.syq)",             ".syq"),
            "tiff":  ("TIFF (*.tif *.tiff)",              ".tiff"),
            "png":   ("PNG (*.png)",                      ".png"),
            "jpeg":  ("JPEG (*.jpg *.jpeg)",              ".jpg"),
            "webp":  ("WebP (*.webp)",                    ".webp"),
            "jxl":   ("JPEG XL (*.jxl)",                  ".jxl"),
            "psb":   ("Photoshop Large Doc (*.psb)",      ".psb"),
        }
        if fmt not in fmt_map:
            self.save_active()
            return

        selected_filter, ext = fmt_map[fmt]

        # If the document already came from a file this very format accepts,
        # keep that spelling rather than the map's default -- ".fit" stays
        # ".fit" instead of becoming a second file called ".fits".
        _orig_ext = self._doc_original_ext(doc)
        if _orig_ext and self._filter_for_ext(selected_filter, _orig_ext):
            ext = _orig_ext

        # Build all filters with the chosen one first
        all_filters = [
            "FITS (*.fits *.fit *.fts)",
            "Compressed FITS (*.fz)",
            "XISF (*.xisf)",
            "SYQ (SyQon) (*.syq)",
            "TIFF (*.tif *.tiff)",
            "PNG (*.png)",
            "JPEG (*.jpg *.jpeg)",
            "WebP (*.webp)",
            "JPEG XL (*.jxl)",
            "Photoshop Large Doc (*.psb)",
        ]
        # Move chosen filter to top
        ordered = [selected_filter] + [f for f in all_filters if f != selected_filter]
        filters = ";;".join(ordered)

        # Directory
        meta = getattr(doc, "metadata", {}) or {}
        orig_path = meta.get("file_path", "") or ""
        if "::" in orig_path:
            orig_path = orig_path.split("::", 1)[0]

        candidate_dir = ""
        try:
            if orig_path:
                pdir = os.path.dirname(orig_path)
                if pdir and os.path.isdir(pdir):
                    candidate_dir = pdir
        except Exception:
            pass

        if not candidate_dir:
            candidate_dir = self.settings.value("paths/last_save_dir", "", type=str) or ""
        if not candidate_dir or not os.path.isdir(candidate_dir):
            from pathlib import Path
            candidate_dir = str(Path.home())

        # Suggested filename with pre-applied extension
        suggested = _best_doc_name(doc)
        suggested = os.path.splitext(suggested)[0]
        suggested = self._with_ext(_sanitize_filename(suggested), ext)
        suggested_path = os.path.join(candidate_dir, suggested)

        path, chosen_filter = QFileDialog.getSaveFileName(
            self, self.tr("Save As"), suggested_path, filters
        )
        if not path:
            return

        before = path
        _typed_ext = os.path.splitext(before)[1].lower()
        path, ext_norm = _normalize_save_path_chosen_filter(path, chosen_filter)
        if _typed_ext and os.path.splitext(path)[1].lower() != _typed_ext:
            if self._filter_for_ext(chosen_filter or "", _typed_ext):
                path = os.path.splitext(path)[0] + _typed_ext

        if os.path.basename(before) != os.path.basename(path):
            if not self._confirm_adjusted_filename(before, path):
                return
            self._log(f"Adjusted filename for safety:\n  {before}\n-> {path}")

        from setiastro.saspro.save_options import ExportDialog
        from setiastro.saspro.doc_manager import document_source_bottom_up
        current_bd = meta.get("bit_depth")
        current_jq = meta.get("jpeg_quality", None)

        dlg = ExportDialog(
            self, ext_norm, current_bd,
            current_jpeg_quality=current_jq,
            settings=self.settings,
            source_bottom_up=document_source_bottom_up(meta),
        )
        if dlg.exec() != dlg.DialogCode.Accepted:
            return

        try:
            retargeted = self.docman.save_document(
                doc, path,
                bit_depth_override=dlg.selected_bit_depth(),
                jpeg_quality=dlg.selected_jpeg_quality(),
                export_opts=dlg.export_options(),
            )
            if retargeted is False:
                self._log(f"Saved a copy: {path} ({dlg.selected_bit_depth()}). "
                          "The open image keeps its full bit depth and its source file.")
            else:
                self._log(f"Saved: {path} ({dlg.selected_bit_depth()})")
            self._add_recent_image(path)
            self.settings.setValue("paths/last_save_dir", os.path.dirname(path))
        except Exception as e:
            QMessageBox.critical(self, self.tr("Save failed"), str(e))

    def _open_export_fits(self, preset=None):
        from setiastro.saspro.export_fits import open_export_fits_with_preset
        open_export_fits_with_preset(self, preset)

    def _apply_export_fits_to_doc(self, doc, preset=None):
        from setiastro.saspro.export_fits import export_document_as_fits
        dm = getattr(self, "docman", None) or getattr(self, "doc_manager", None)
        if dm is None:
            raise RuntimeError("Document manager not available.")
        result = export_document_as_fits(dm, doc, preset or {})
        if result.ok:
            self._log(f"Exported FITS: {result.path}")
            return
        self._log(f"Export FITS skipped: {result.reason}")