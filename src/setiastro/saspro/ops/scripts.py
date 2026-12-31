# ops/scripts.py
from __future__ import annotations

import os
import sys
import uuid
import traceback
import types
import hashlib
import importlib.util
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Any
import numpy as np
from PyQt6.QtCore import QStandardPaths, QObject, QSettings, Qt, QCoreApplication
from PyQt6.QtGui import QAction, QDesktopServices
from PyQt6.QtWidgets import QMessageBox
from PyQt6.QtCore import QUrl

from setiastro.saspro.ops.command_runner import run_command as _run_command

# -----------------------------------------------------------------------------
# Scripts folder  (FIXED ROOT: SASpro/scripts)
# -----------------------------------------------------------------------------
def get_scripts_dir() -> Path:
    """
    Per-user scripts folder, pinned to a stable 'SASpro/scripts' root.

      Windows: %LOCALAPPDATA%/SASpro/scripts
      macOS:   ~/Library/Application Support/SASpro/scripts
      Linux:   ~/.local/share/SASpro/scripts   (or $XDG_DATA_HOME)

    This intentionally does NOT use Qt's AppLocalDataLocation so it won't
    land under SetiAstro/Seti Astro Suite Pro.
    """
    # Windows
    if sys.platform.startswith("win"):
        base = os.getenv("LOCALAPPDATA")
        if base:
            root = Path(base)
        else:
            root = Path.home() / "AppData" / "Local"
        scripts = root / "SASpro" / "scripts"

    # macOS
    elif sys.platform == "darwin":
        root = Path.home() / "Library" / "Application Support"
        scripts = root / "SASpro" / "scripts"

    # Linux / other
    else:
        root = Path(os.getenv("XDG_DATA_HOME", Path.home() / ".local" / "share"))
        scripts = root / "SASpro" / "scripts"

    scripts.mkdir(parents=True, exist_ok=True)
    return scripts

def migrate_old_scripts_if_needed():
    """
    One-time best-effort migration from the old Qt-derived folder into
    the new SASpro/scripts folder.

    Safe: only copies *.py that don't already exist in new location.
    """
    try:
        new_dir = get_scripts_dir()

        old_dirs: list[Path] = []

        if sys.platform.startswith("win"):
            old_dirs.append(
                Path.home() / "AppData" / "Local" / "SetiAstro" / "Seti Astro Suite Pro" / "scripts"
            )
        elif sys.platform == "darwin":
            old_dirs.append(
                Path.home() / "Library" / "Application Support" / "SetiAstro" / "Seti Astro Suite Pro" / "scripts"
            )
        else:
            old_dirs.append(
                Path.home() / ".local" / "share" / "SetiAstro" / "Seti Astro Suite Pro" / "scripts"
            )

        for old in old_dirs:
            if not old.exists() or not old.is_dir():
                continue
            for p in old.glob("*.py"):
                dest = new_dir / p.name
                if not dest.exists():
                    try:
                        dest.write_text(p.read_text(encoding="utf-8"), encoding="utf-8")
                    except Exception:
                        # fallback binary copy if encoding chokes
                        import shutil
                        shutil.copy2(p, dest)

    except Exception:
        pass


# -----------------------------------------------------------------------------
# Script context exposed to user scripts
# -----------------------------------------------------------------------------
class ScriptContext:
    """
    Minimal, stable API for user scripts.
    Add helpers over time; try not to break existing ones.
    """
    def __init__(self, app_window, *, on_base: bool = False):
        self.app = app_window
        self._on_base = bool(on_base)

    def main_window(self):
        """Return the main SASpro window (stable helper for scripts)."""
        return self.app

    # ---- logging ----
    def log(self, msg: str):
        try:
            self.app._log(f"[Script] {msg}")
        except Exception:
            print("[Script]", msg)

    # ------------------------------------------------------------------
    # File-based image I/O (canonical SASpro routes)
    # ------------------------------------------------------------------
    def load_image(self, filename: str, *, return_metadata: bool = False,
                   max_retries: int = 3, wait_seconds: int = 3):
        """
        Load an image from disk using SASpro's canonical loader.

        This does NOT open or register a document or subwindow.
        It is purely file I/O.

        Returns:
            If return_metadata=False (default):
                (img, original_header, bit_depth, is_mono)
            If return_metadata=True:
                whatever legacy.image_manager.load_image returns in metadata mode
                (typically includes image_meta/file_meta)
        """
        from setiastro.saspro.legacy import image_manager  # canonical route
        return image_manager.load_image(
            filename,
            max_retries=max_retries,
            wait_seconds=wait_seconds,
            return_metadata=bool(return_metadata),
        )

    def save_image(self, img_array, filename: str, *,
                   original_format: str | None = None,
                   bit_depth=None,
                   original_header=None,
                   is_mono: bool = False,
                   image_meta=None,
                   file_meta=None):
        """
        Save an image to disk using SASpro's canonical saver.

        This does NOT require an open document.
        It writes exactly through legacy.image_manager.save_image.

        Args:
            img_array: numpy array (mono or RGB). Any dtype accepted; saver handles it.
            filename: output path
            original_format: e.g. "fits", "tiff", "png". If None, inferred from suffix.
            bit_depth/original_header/is_mono/image_meta/file_meta:
                passed through to legacy saver.

        Returns:
            Whatever legacy.image_manager.save_image returns (often None or success flag).
        """
        from setiastro.saspro.legacy import image_manager  # canonical route
        from pathlib import Path

        p = Path(filename)
        fmt = original_format
        if fmt is None or not str(fmt).strip():
            # infer from extension (".fits", ".fit", ".fz", ".tif", ".tiff", ".png", etc.)
            ext = p.suffix.lower().lstrip(".")
            if ext in ("fit", "fits", "fz", "fits.gz", "fit.gz"):
                fmt = "fits"
            elif ext in ("tif", "tiff"):
                fmt = "tiff"
            else:
                fmt = ext  # png/jpg/x

        return image_manager.save_image(
            img_array,
            str(p),
            fmt,
            bit_depth=bit_depth,
            original_header=original_header,
            is_mono=bool(is_mono),
            image_meta=image_meta,
            file_meta=file_meta,
        )

    # Friendly aliases (optional, but nice UX)
    open_image = load_image
    write_image = save_image

    # ---- active view/doc access ----
    def active_subwindow(self):
        try:
            return self.app.mdi.activeSubWindow()
        except Exception:
            return None

    def active_view(self):
        sw = self.active_subwindow()
        return sw.widget() if sw else None

    def base_document(self):
        """Full-image document behind the active view (never an ROI preview),
        or None when nothing is open."""
        sw = self.active_subwindow()
        if sw and hasattr(self.app, "_target_doc_from_subwindow"):
            try:
                return self.app._target_doc_from_subwindow(sw)
            except Exception:
                pass
        # No active subwindow (e.g. a script launched with no view focused).
        # Ask DocManager directly; active_document() calls back into here when
        # running on base, so it must not be used as the fallback.
        dm = self._docman()
        if dm is None:
            return None
        try:
            base = dm.get_focused_base_document()
            if base is not None:
                return base
        except Exception:
            pass
        try:
            doc = dm.get_active_document()
        except Exception:
            doc = None
        return getattr(doc, "_parent_doc", None) or doc

    def _docman(self):
        return getattr(self.app, "doc_manager", None)

    def active_document(self):
        """
        Normal run:
          - return DocManager.get_active_document() so Preview tabs yield _RoiViewDocument.
        Run-on-base:
          - force base doc even if Preview is active.
        """
        dm = self._docman()

        if dm and hasattr(dm, "get_active_document"):
            if self._on_base:
                # focused base is sticky and ignores ROI wrappers
                base = None
                try:
                    base = dm.get_focused_base_document()
                except Exception:
                    base = None
                return base or self.base_document()

            # normal run: ROI-aware
            try:
                return dm.get_active_document()
            except Exception:
                pass

        # fallback (should rarely happen)
        view = self.active_view()
        return getattr(view, "document", None) if view else None

    def get_image(self):
        doc = self.active_document()
        return getattr(doc, "image", None) if doc else None

    def set_image(self, img, step_name: str = "Script"):
        dm = self._docman()
        if dm is None:
            raise RuntimeError("DocManager not available.")

        img = np.asarray(img)
        if img.dtype != np.float32:
            img = img.astype(np.float32, copy=False)

        if self._on_base:
            # ✅ Bypass ROI branch: write to base doc directly
            base_doc = None
            try:
                base_doc = dm.get_focused_base_document()
            except Exception:
                base_doc = None
            base_doc = base_doc or self.base_document()

            if base_doc is None:
                raise RuntimeError("No base document to update.")

            base_doc.apply_edit(img, metadata={}, step_name=step_name)

            # force full repaint, including any preview
            try:
                dm.imageRegionUpdated.emit(base_doc, None)
            except Exception:
                pass

            # if a preview is active, ask it to repaint too
            try:
                roi = dm._active_preview_roi()  # returns (x,y,w,h) or None
                if roi:
                    dm.previewRepaintRequested.emit(base_doc, roi)
            except Exception:
                pass
            return

        # ✅ Normal run: let DocManager decide (ROI preview vs full)
        dm.update_active_document(img, metadata={}, step_name=step_name)

    def _find_subwindow_for_doc(self, base_doc):
        """Return (sw, widget) for the first subwindow showing base_doc."""
        for sw, w in self._iter_open_subwindows():
            d = self._base_doc_for_widget(w)
            if d is base_doc:
                return sw, w
        return None, None

    def rename_active_view(self, new_title: str) -> bool:
        """Rename only the active MDI view title (this window)."""
        w = self.active_view()
        if w is None:
            return False

        t = (new_title or "").strip()
        if not t:
            return False

        try:
            # ImageSubWindow convention
            setattr(w, "_view_title_override", t)
            if hasattr(w, "_sync_host_title"):
                w._sync_host_title()
            return True
        except Exception:
            return False

    def rename_active_document(self, new_name: str) -> bool:
        """Rename the underlying document display name (affects explorer + other views)."""
        doc = self.active_document()
        if doc is None:
            return False

        n = (new_name or "").strip()
        if not n:
            return False

        try:
            old = ""
            try:
                old = str(doc.display_name() or "")
            except Exception:
                old = str(getattr(doc, "metadata", {}).get("display_name", "") or "")

            doc.metadata["display_name"] = n
            try:
                doc.changed.emit()
            except Exception:
                pass

            # If the active view had an override equal to the old doc name, drop it (matches your UI behavior)
            w = self.active_view()
            if w is not None:
                try:
                    if getattr(w, "_view_title_override", None) == old:
                        setattr(w, "_view_title_override", None)
                except Exception:
                    pass
                try:
                    if hasattr(w, "_sync_host_title"):
                        w._sync_host_title()
                except Exception:
                    pass

            return True
        except Exception:
            return False

    def rename_view(self, view_name_or_uid: str, new_title: str) -> bool:
        """Rename a specific *view/window* by name/title/uid (first match)."""
        doc = self.get_document(view_name_or_uid)
        if doc is None:
            return False

        sw, w = self._find_subwindow_for_doc(doc)
        if w is None:
            return False

        t = (new_title or "").strip()
        if not t:
            return False

        try:
            setattr(w, "_view_title_override", t)
            if hasattr(w, "_sync_host_title"):
                w._sync_host_title()
            return True
        except Exception:
            return False

    def rename_document(self, view_name_or_uid: str, new_name: str) -> bool:
        """Rename a specific *document* by view name/title/uid."""
        doc = self.get_document(view_name_or_uid)
        if doc is None:
            return False
        n = (new_name or "").strip()
        if not n:
            return False

        try:
            doc.metadata["display_name"] = n
            try:
                doc.changed.emit()
            except Exception:
                pass

            # resync any window currently showing it
            sw, w = self._find_subwindow_for_doc(doc)
            if w is not None and hasattr(w, "_sync_host_title"):
                try:
                    w._sync_host_title()
                except Exception:
                    pass

            return True
        except Exception:
            return False


    # ---- convenience wrappers into main window ----
    def run_command(self, command_id: str, preset=None, **kwargs):
        return _run_command(self, command_id, preset, **kwargs)

    def is_frozen(self) -> bool:
        return bool(getattr(sys, "frozen", False))

    # ------------------------------------------------------------------
    # View / document lookup helpers for scripts
    # ------------------------------------------------------------------
    def _iter_open_subwindows(self):
        """Yield (subwindow, widget) for all open MDI subwindows."""
        try:
            mdi = getattr(self.app, "mdi", None)
            if mdi is None:
                return
            for sw in mdi.subWindowList():
                try:
                    w = sw.widget()
                except Exception:
                    w = None
                if w is not None:
                    yield sw, w
        except Exception:
            return

    def _base_doc_for_widget(self, w):
        """
        Best-effort unwrap:
        - ImageSubWindow.base_document / _base_document / document
        - LiveViewDocument -> underlying base (_base)
        - ROI wrapper -> parent
        """
        doc = (
            getattr(w, "base_document", None)
            or getattr(w, "_base_document", None)
            or getattr(w, "document", None)
        )
        if doc is None:
            return None

        # LiveViewDocument exposes _base
        base = getattr(doc, "_base", None)
        if base is not None:
            doc = base

        # ROI wrapper -> parent base
        parent = getattr(doc, "_parent_doc", None)
        if parent is not None:
            doc = parent

        return doc

    def list_views(self):
        """
        Return list of open views with stable info.
        Each item:
          {
            "title": <window title>,
            "name": <doc display name>,
            "uid": <doc uid or None>,
            "file_path": <metadata file_path or ''>,
            "is_active": bool
          }
        """
        out = []
        active_sw = None
        try:
            active_sw = self.active_subwindow()
        except Exception:
            active_sw = None

        for sw, w in self._iter_open_subwindows():
            base_doc = self._base_doc_for_widget(w)
            if base_doc is None:
                continue

            # titles / names
            try:
                title = str(sw.windowTitle() or "")
            except Exception:
                title = ""
            try:
                name = str(base_doc.display_name())
            except Exception:
                name = str(getattr(base_doc, "metadata", {}).get("display_name", title) or title)

            uid = getattr(base_doc, "uid", None)
            file_path = ""
            try:
                file_path = str(getattr(base_doc, "metadata", {}).get("file_path", "") or "")
            except Exception:
                pass

            out.append({
                "title": title,
                "name": name,
                "uid": uid,
                "file_path": file_path,
                "is_active": (sw is active_sw),
            })
        return out

    def list_view_names(self):
        """Convenience: return a list of human-visible names for open views."""
        return [v["name"] or v["title"] for v in self.list_views()]

    def get_document(self, view_name_or_uid: str, *, prefer_title: bool = False):
        """
        Look up an open document by:
          - display name (doc.display_name())
          - or window title (subwindow.windowTitle())
          - or uid (exact)
        Matching is case-insensitive for names/titles.
        Returns base ImageDocument (never a ROI wrapper).
        """
        if not view_name_or_uid:
            return None

        key = str(view_name_or_uid).strip()
        key_low = key.lower()

        for sw, w in self._iter_open_subwindows():
            base_doc = self._base_doc_for_widget(w)
            if base_doc is None:
                continue

            uid = getattr(base_doc, "uid", None)
            if uid is not None and str(uid) == key:
                return base_doc

            # compare names/titles
            try:
                doc_name = str(base_doc.display_name() or "").strip()
            except Exception:
                doc_name = str(getattr(base_doc, "metadata", {}).get("display_name", "") or "").strip()

            try:
                title = str(sw.windowTitle() or "").strip()
            except Exception:
                title = ""

            if prefer_title:
                if title and title.lower() == key_low:
                    return base_doc
                if doc_name and doc_name.lower() == key_low:
                    return base_doc
            else:
                if doc_name and doc_name.lower() == key_low:
                    return base_doc
                if title and title.lower() == key_low:
                    return base_doc

        return None

    def get_image_for(self, view_name_or_uid: str):
        """Get image ndarray for a named/uid view (base doc)."""
        doc = self.get_document(view_name_or_uid)
        return getattr(doc, "image", None) if doc else None

    def set_image_for(self, view_name_or_uid: str, img, step_name: str = "Script"):
        """
        Set image on a named/uid view (base doc), with undo + repaint.
        This updates the full doc, not an ROI preview.
        """
        dm = self._docman()
        if dm is None:
            raise RuntimeError("DocManager not available.")

        doc = self.get_document(view_name_or_uid)
        if doc is None:
            raise RuntimeError(f"No open view matches '{view_name_or_uid}'")

        arr = np.asarray(img)
        if arr.dtype != np.float32:
            arr = arr.astype(np.float32, copy=False)

        # Apply edit to that doc directly (full-image semantics)
        doc.apply_edit(arr, metadata={}, step_name=step_name)

        # Clear/invalidate any ROI caches for this base doc so previews don't stale
        try:
            dm._invalidate_roi_cache(doc, None)
        except Exception:
            pass

        # Repaint any views showing this doc
        try:
            dm.imageRegionUpdated.emit(doc, None)
        except Exception:
            pass

    def activate_view(self, view_name_or_uid: str) -> bool:
        """
        Bring a view to front by name/title/uid.
        Returns True if activated.
        """
        key = str(view_name_or_uid).strip().lower()
        mdi = getattr(self.app, "mdi", None)
        if mdi is None:
            return False

        for sw, w in self._iter_open_subwindows():
            base_doc = self._base_doc_for_widget(w)
            if base_doc is None:
                continue

            uid = getattr(base_doc, "uid", None)
            try:
                doc_name = str(base_doc.display_name() or "").strip().lower()
            except Exception:
                doc_name = ""
            try:
                title = str(sw.windowTitle() or "").strip().lower()
            except Exception:
                title = ""

            if (uid is not None and str(uid) == view_name_or_uid) or doc_name == key or title == key:
                try:
                    mdi.setActiveSubWindow(sw)
                except Exception:
                    pass
                try:
                    sw.show()
                    sw.raise_()
                except Exception:
                    pass
                return True
        return False

    # ---- view enumeration / lookup by user-visible view name ----
    def list_image_views(self):
        """
        Return a list of (view_title, doc) for all open image subwindows.
        The title is the current MDI window title (what the user renamed it to).
        """
        out = []
        mdi = getattr(self.app, "mdi", None)
        if mdi is None:
            return out

        try:
            subwins = mdi.subWindowList()
        except Exception:
            subwins = []

        for sw in subwins:
            try:
                w = sw.widget()
            except Exception:
                continue

            doc = (
                getattr(w, "document", None)
                or getattr(w, "base_document", None)
                or getattr(w, "_base_document", None)
            )
            if doc is None or getattr(doc, "image", None) is None:
                continue

            try:
                title = sw.windowTitle() or ""
            except Exception:
                title = ""

            if not title:
                # fallback to doc display name if window title missing
                try:
                    title = doc.display_name()
                except Exception:
                    title = "Untitled"

            out.append((title, doc))

        return out

    def get_document_by_view_name(self, name: str):
        """
        Find the first open image doc whose *view title* matches name.
        Matching is case-insensitive; exact match preferred, else unique prefix.
        """
        name_l = (name or "").strip().lower()
        if not name_l:
            return None

        views = self.list_image_views()

        # exact match
        for title, doc in views:
            if title.strip().lower() == name_l:
                return doc

        # unique prefix match
        pref = [(t, d) for (t, d) in views if t.strip().lower().startswith(name_l)]
        if len(pref) == 1:
            return pref[0][1]

        return None

    def get_image_by_view_name(self, name: str):
        doc = self.get_document_by_view_name(name)
        return getattr(doc, "image", None) if doc else None

    def save_document(self, path: str, doc=None, *, bit_depth: str | None = None,
                      jpeg_quality: int | None = None, export_opts: dict | None = None) -> bool:
        """
        Save a document exactly like File > Save As, minus the dialog: the
        document's current header and plate solution are written, and the
        same per-format options are accepted.

        Args:
            path: output file; the extension picks the format.
            doc: the document to save (default: the active view's base document).
            bit_depth: e.g. "32-bit floating point", "16-bit", "8-bit".
                Default: the document's own depth when the format allows it.
            jpeg_quality: 1-100, JPEG only.
            export_opts: the Save As options dict (ICC, DPI, TIFF compression,
                resize ...), see save_options.export_opts_from_state.

        Returns:
            True if the document now points at the new file. False if the file
            is a lower-fidelity copy (JPEG, WebP, lossy JPEG XL or a lower bit
            depth): like Save As, the open document then keeps its full-depth
            source.
        """
        dm = self._docman()
        if dm is None:
            raise RuntimeError("DocManager not available.")
        if doc is None:
            doc = self.base_document()
        if doc is None:
            raise RuntimeError("No document to save.")
        doc = getattr(doc, "_parent_doc", None) or doc   # ROI preview -> its image
        retargeted = dm.save_document(
            doc, str(path),
            bit_depth_override=bit_depth,
            jpeg_quality=jpeg_quality,
            export_opts=export_opts,
        )
        if retargeted is not False:
            sw, w = self._find_subwindow_for_doc(doc)
            if w is not None and hasattr(w, "_sync_host_title"):
                try:
                    w._sync_host_title()
                except Exception:
                    pass
        return retargeted is not False

    def close_document(self, doc=None, *, force: bool = False) -> bool:
        """
        Close every view of a document, which closes the document and frees
        its memory.

        Args:
            doc: the document (default: the active view's base document).
            force: close without asking even if it has unsaved edits. When
                False, an edited image asks the user first, as in the GUI.

        Returns:
            True if the document is closed, False if the user kept it open.
        """
        dm = self._docman()
        if doc is None:
            doc = self.base_document()
        if doc is None:
            return True
        doc = getattr(doc, "_parent_doc", None) or doc
        prev_force = getattr(self.app, "_force_close_all", False)
        if force:
            self.app._force_close_all = True
        try:
            while True:
                sw, _w = self._find_subwindow_for_doc(doc)
                if sw is None:
                    break
                if not sw.close():
                    return False        # the user answered "No"
                QCoreApplication.processEvents()
        finally:
            if force:
                self.app._force_close_all = prev_force
        # A document with no view (e.g. one a script never displayed).
        if dm is not None and doc in getattr(dm, "_docs", []):
            dm.close_document(doc)
        return True

    def open_new_document(self, img, metadata=None, name: str | None = None):
        """
        Convenience for scripts: create/register a new ImageDocument from an array.
        """
        dm = self._docman()
        if dm is None:
            raise RuntimeError("DocManager not available.")
        return dm.open_array(np.asarray(img, dtype=np.float32), metadata=metadata, title=name)


# -----------------------------------------------------------------------------
# Script registry entries
# -----------------------------------------------------------------------------
@dataclass
class ScriptEntry:
    script_id: str          # NEW
    path: Path
    name: str
    group: str = ""
    shortcut: Optional[str] = None   # default shortcut from script
    module: Any = None
    run: Optional[Callable[[ScriptContext], None]] = None
    package: str = ""                # id of the installed package it came in (script_repos.py)



# -----------------------------------------------------------------------------
# Script manager
# -----------------------------------------------------------------------------
class ScriptManager(QObject):
    """
    Owns script discovery/loading and menu binding.
    Main window delegates to this.
    """
    def __init__(self, app_window):
        super().__init__(app_window)
        self.app = app_window
        self.registry: list[ScriptEntry] = []

    # ---- internal log ----
    def _log(self, msg: str):
        try:
            self.app._log(msg)
        except Exception:
            print(msg)

    # ---- loading ----
    def load_registry(self):
        """
        Discover scripts recursively under SASpro/scripts, load them, and build registry.
        Skips __pycache__, hidden/underscore-prefixed files, and __init__.py.
        """
        migrate_old_scripts_if_needed()
        scripts_dir = get_scripts_dir()
        self.registry = []
        # helper files that scripts imported: read them again too
        self._forget_modules("saspro_pkg_", "saspro_user_dir_")

        try:
            candidates = sorted(scripts_dir.rglob("*.py"))
        except Exception:
            candidates = []

        for path in candidates:
            # Skip pycache anywhere in path
            parts_l = {p.lower() for p in path.parts}
            if "__pycache__" in parts_l:
                continue

            # Skip hidden/private python files and package init
            if path.name == "__init__.py":
                continue
            if path.name.startswith((".", "_")):
                continue

            try:
                entry = self._load_one_script(path, scripts_dir)
                if entry:
                    self.registry.append(entry)
            except Exception:
                self._log(f"[Scripts] Failed to load {path.name}:\n{traceback.format_exc()}")
        self._load_packages()
        # what the folder watch compares against
        self._snapshot = self._folder_snapshot()

    def _load_packages(self):
        """The scripts installed from script repositories (script_repos.py)."""
        try:
            from setiastro.saspro.ops import script_repos
            root = script_repos.packages_dir()
            packages = script_repos.installed()
        except Exception:
            self._log(f"[Scripts] Could not list the installed script packages:\n{traceback.format_exc()}")
            return
        for pid, rec in packages.items():
            for rel in rec["scripts"]:
                try:
                    entry = self._load_one_script(root / pid / rel, root / pid, package=rec)
                except Exception:
                    self._log(f"[Scripts] Failed to load {pid}/{rel}:\n{traceback.format_exc()}")
                    continue
                if entry is None:
                    continue
                # A script id is what pinned icons and workflows point at. The
                # loose copy a package replaces shares it on purpose; another
                # package must not take it over.
                if any(e.package and e.script_id == entry.script_id for e in self.registry):
                    entry.script_id = f"{pid}/{rel}"
                self.registry.append(entry)

    def loose_copies_of(self, pid: str) -> list[ScriptEntry]:
        """Scripts in the user's own Scripts folder that package `pid` also
        brings (same id or same name), so both would be in the menu."""
        mine = [e for e in self.registry if e.package == pid]
        ids = {e.script_id for e in mine}
        names = {e.name.strip().casefold() for e in mine}
        return [e for e in self.registry if not e.package
                and (e.script_id in ids or e.name.strip().casefold() in names)]

    # ---- helper files: "from . import helper" -------------------------------
    # A script in a package, or in a subfolder of the Scripts folder, can import
    # the files next to it with a relative import. Each package or subfolder is
    # its own Python package, so two scripts can both have a helpers.py. A plain
    # "import helpers" can't tell them apart and does not work.
    @staticmethod
    def _forget_modules(*prefixes: str):
        for m in [m for m in sys.modules if m.startswith(prefixes)]:
            sys.modules.pop(m, None)

    @staticmethod
    def _user_dir_module(path: Path, scripts_root: Path) -> tuple[str, Path] | None:
        """(module name, folder) for a script in a subfolder of the Scripts folder."""
        try:
            parts = path.relative_to(scripts_root).parts
        except ValueError:
            return None
        if len(parts) < 2:
            return None
        return "saspro_user_dir_" + hashlib.sha1(parts[0].encode("utf-8")).hexdigest()[:10], scripts_root / parts[0]

    @staticmethod
    def _make_python_package(name: str, folder: Path, run_init: bool):
        if name in sys.modules:
            return
        init = folder / "__init__.py"
        if run_init and init.is_file():
            spec = importlib.util.spec_from_file_location(name, init, submodule_search_locations=[str(folder)])
            mod = importlib.util.module_from_spec(spec)
            sys.modules[name] = mod
            try:
                spec.loader.exec_module(mod)
            except BaseException:
                sys.modules.pop(name, None)
                raise
        else:
            mod = types.ModuleType(name)
            mod.__path__ = [str(folder)]
            sys.modules[name] = mod

    def _exec_in_package(self, path: Path, name: str, folder: Path, run_init: bool):
        """Import `path` as a module of the Python package `name` (= `folder`)."""
        self._make_python_package(name, folder, run_init)
        here = folder
        for sub in path.relative_to(folder).parts[:-1]:
            here = here / sub
            name = f"{name}.{sub.replace('.', '_')}"
            self._make_python_package(name, here, run_init)
        name = f"{name}.{path.stem.replace('.', '_')}"
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        try:
            spec.loader.exec_module(mod)
        except BaseException:
            sys.modules.pop(name, None)
            raise
        return mod

    def load_script_from_path(self, path: Path) -> ScriptEntry | None:
        scripts_root = get_scripts_dir()
        path = Path(path)
        try:
            from setiastro.saspro.ops import script_repos
            root = script_repos.packages_dir()
            if path.is_relative_to(root):           # an installed script, open in the editor
                pid = path.relative_to(root).parts[0]
                rec = script_repos.installed().get(pid)
                if rec:
                    self._forget_modules(script_repos.script_module_name(pid))
                    return self._load_one_script(path, root / pid, package=rec)
        except Exception:
            self._log(f"[Scripts] {path.name}:\n{traceback.format_exc()}")
        own = self._user_dir_module(path, scripts_root)
        if own:
            self._forget_modules(own[0])
        return self._load_one_script(path, scripts_root)

    def _load_one_script(self, path: Path, scripts_root: Path, *, package: dict | None = None) -> ScriptEntry | None:
        """
        Load a single user script from disk.

        - Creates a unique module name based on mtime so reload picks up changes.
        - Imports module.
        - Determines stable script_id (prefer SCRIPT_ID in module, else persisted id).
        - Pulls metadata: SCRIPT_NAME/GROUP/SHORTCUT.
        Group defaults to relative folder under scripts_root.

        `package` is the record of the installed package the script is in
        (script_repos.py); scripts_root is then that package's folder.
        """
        # Unique module name so reloading actually re-imports
        try:
            mtime_ns = path.stat().st_mtime_ns
        except Exception:
            mtime_ns = 0
        module_name = f"saspro_user_script_{path.stem}_{mtime_ns}"

        if package is not None:
            from setiastro.saspro.ops.script_repos import script_module_name
            in_package = script_module_name(package["id"]), scripts_root
        else:
            in_package = self._user_dir_module(path, scripts_root)

        mod = None
        if in_package is None:
            spec = importlib.util.spec_from_file_location(module_name, path)
            if not spec or not spec.loader:
                return None
            mod = importlib.util.module_from_spec(spec)

        # Import module first (so SCRIPT_ID / metadata exists).
        # A script that calls sys.exit()/exit() at import ("PyTorch is not
        # installed" -> sys.exit(1)) raises SystemExit, which `except Exception`
        # lets through. Scripts load while the main window is being built, so
        # that closed SASpro before it ever appeared. Skip it like any other
        # script that fails to import.
        try:
            if in_package is None:
                spec.loader.exec_module(mod)  # type: ignore
            else:
                mod = self._exec_in_package(path, *in_package, run_init=package is not None)
        except SystemExit as e:
            self._log(f"[Scripts] {path.name} called sys.exit({e.code!r}) while loading; "
                      f"skipped. A script must not exit when it is imported.")
            return None
        except Exception:
            self._log(f"[Scripts] Error importing {path.name}:\n{traceback.format_exc()}")
            return None

        # ---- entrypoint: allow run(ctx) OR main(ctx) ----
        run_func = getattr(mod, "run", None)
        if not callable(run_func):
            run_func = getattr(mod, "main", None)

        if not callable(run_func):
            self._log(f"[Scripts] {path.name} has no run(ctx) or main(ctx); skipping.")
            return None

        # ---- helper: allow CAPS or lowercase ----
        def _pick(*names, default=None):
            for n in names:
                if hasattr(mod, n):
                    return getattr(mod, n)
            return default

        name = _pick("SCRIPT_NAME", "script_name", default=path.stem)

        # Prefer explicit group; else derive group from relative folder
        group = _pick("SCRIPT_GROUP", "script_group", default=None)
        if group is None or not str(group).strip():
            try:
                rel_parent = path.parent.relative_to(scripts_root)
                group = "" if str(rel_parent) in ("", ".") else rel_parent.as_posix()
            except Exception:
                group = ""
            if package is not None:
                # several scripts in one package share a submenu named after it
                group = str(package.get("name") or "") if len(package["scripts"]) > 1 else ""

        shortcut = _pick("SCRIPT_SHORTCUT", "script_shortcut", default=None)

        # Stable script id (prefer explicit SCRIPT_ID; else persisted by rel-path)
        if package is not None:
            sid = _pick("SCRIPT_ID", "script_id")
            script_id = (sid.strip() if isinstance(sid, str) and sid.strip() else
                         f"{package['id']}/{path.relative_to(scripts_root).as_posix()}")
        else:
            script_id = self._script_id_for_path(path, scripts_root, mod)

        entry = ScriptEntry(
            script_id=str(script_id),
            path=path,
            name=str(name),
            group=str(group or ""),
            shortcut=str(shortcut) if shortcut else None,
            module=mod,
            run=run_func,
            package=str(package["id"]) if package is not None else "",
        )
        return entry



    # ---- menu wiring ----
    def rebuild_menu(self, menu_scripts):
        """
        Clears and rebuilds the Scripts menu from registry.

        Expects base actions already created on app window:
        act_script_editor, act_open_scripts_folder, act_reload_scripts, act_create_sample_script
        (optionally) act_script_repositories, act_publish_scripts,
        act_open_user_scripts_github, act_open_scripts_discord

        Integrates scripts into ShortcutManager using command ids:
        "script:<script_id>"

        Also adds "Pin Script to Canvas" submenu to create desktop shortcuts for scripts.
        """
        from typing import Any
        from PyQt6.QtCore import Qt
        from PyQt6.QtGui import QAction

        menu_scripts.clear()

        # --- fixed top actions ---
        if getattr(self.app, "act_add_script", None):
            menu_scripts.addAction(self.app.act_add_script)
        if getattr(self.app, "act_script_repositories", None):
            menu_scripts.addAction(self.app.act_script_repositories)
        if getattr(self.app, "act_script_editor", None):
            menu_scripts.addAction(self.app.act_script_editor)
        if getattr(self.app, "act_publish_scripts", None):
            menu_scripts.addAction(self.app.act_publish_scripts)
        menu_scripts.addSeparator()

        if getattr(self.app, "act_open_user_scripts_github", None):
            menu_scripts.addAction(self.app.act_open_user_scripts_github)
        if getattr(self.app, "act_open_scripts_discord", None):
            menu_scripts.addAction(self.app.act_open_scripts_discord)

        menu_scripts.addSeparator()

        if getattr(self.app, "act_open_scripts_folder", None):
            menu_scripts.addAction(self.app.act_open_scripts_folder)
        if getattr(self.app, "act_reload_scripts", None):
            menu_scripts.addAction(self.app.act_reload_scripts)
        if getattr(self.app, "act_create_sample_script", None):
            menu_scripts.addAction(self.app.act_create_sample_script)

        menu_scripts.addSeparator()

        # ShortcutManager (optional)
        sc = getattr(self.app, "shortcuts", None)
        can_register = callable(getattr(sc, "register_action", None))
        can_add_sc   = callable(getattr(sc, "add_shortcut", None))

        # Helper: pin a command id to canvas at cursor pos
        def _pin_to_canvas(cmdid: str):
            if not (sc and can_add_sc):
                return
            try:
                sc.add_shortcut(cmdid, sc.point_for_new_chip())
            except Exception:
                pass

        # "Pin Script to Canvas" submenu (grouped)
        pin_root = menu_scripts.addMenu(self.tr("Pin Script to Canvas"))
        pin_group_menus: dict[str, Any] = {}

        # group -> submenu for run items
        group_menus: dict[str, Any] = {}

        for entry in self.registry:
            script_id = getattr(entry, "script_id", None)
            if not script_id:
                # If a script entry has no id, we can still show it in the menu,
                # but it can't be pinned/registered reliably.
                cmdid = None
            else:
                cmdid = f"script:{script_id}"

            group = (entry.group or "").strip()

            # ---- RUN menu placement ----
            if group:
                run_sub = group_menus.get(group)
                if run_sub is None:
                    run_sub = menu_scripts.addMenu(group)
                    group_menus[group] = run_sub
                target_menu = run_sub
            else:
                target_menu = menu_scripts

            from PyQt6.QtGui import QIcon
            from setiastro.saspro.resources import get_icons

            icons = get_icons()

            act = QAction(entry.name, self.app)
            act.setIcon(QIcon(icons.SCRIPT))  # NEW

            # IMPORTANT: make shortcuts/global binds work regardless of focus
            act.setShortcutContext(Qt.ShortcutContext.ApplicationShortcut)

            # store command_id on the action if we have one
            if cmdid:
                act.setProperty("command_id", cmdid)

            # Default shortcut from script metadata (optional)
            if getattr(entry, "shortcut", None):
                try:
                    act.setShortcut(entry.shortcut)
                except Exception:
                    pass

            # Register with ShortcutManager so persisted overrides can apply
            if cmdid and can_register:
                try:
                    sc.register_action(cmdid, act)
                except Exception:
                    pass

            act.triggered.connect(lambda _=False, e=entry: self.run_entry(e))
            target_menu.addAction(act)

            # ---- PIN menu placement ----
            # Only add to pin menu if we have a stable cmdid
            if cmdid:
                if group:
                    pin_sub = pin_group_menus.get(group)
                    if pin_sub is None:
                        pin_sub = pin_root.addMenu(group)
                        pin_group_menus[group] = pin_sub
                    pin_menu = pin_sub
                else:
                    pin_menu = pin_root

                act_pin = QAction(entry.name, self.app)
                act_pin.setIcon(QIcon(icons.SCRIPT))  # NEW
                # Same name as the run action: Command Search listed every
                # script twice, and this one pins instead of running.
                act_pin.setProperty("cmdp_exclude", True)
                act_pin.triggered.connect(lambda _=False, c=cmdid: _pin_to_canvas(c))
                pin_menu.addAction(act_pin)

        # If there are no pinnable scripts, disable the pin root nicely
        if pin_root.actions() == []:
            a = pin_root.addAction(self.tr("No scripts to pin"))
            a.setEnabled(False)


    def _script_command_id(self, entry: ScriptEntry, *, on_base: bool = False) -> str:
        # Keep it stable and unique. Path is perfect because scripts are per-user.
        p = entry.path.as_posix()
        return f"script:{'base:' if on_base else ''}{p}"

    def _pin_command_to_canvas(self, command_id: str):
        mgr = getattr(self.app, "shortcuts", None)
        if mgr is None:
            return
        mgr.add_shortcut(command_id, mgr.point_for_new_chip())

    # ---- running ----
    def run_entry(self, entry: ScriptEntry, *, on_base: bool = False):
        ctx = ScriptContext(self.app, on_base=on_base)
        try:
            self._log(f"[Scripts] Running '{entry.name}' ({entry.path.name}) on_base={on_base}")
            entry.run(ctx)  # type: ignore
            self._log(f"[Scripts] Finished '{entry.name}'")
        except SystemExit as e:
            # sys.exit()/exit() ends the script, not SASpro: uncaught, a
            # SystemExit leaving a Qt slot exits the whole process.
            code = e.code
            if code is None or code == 0:
                self._log(f"[Scripts] '{entry.name}' ended with sys.exit()")
            else:
                self._log(f"[Scripts] '{entry.name}' ended with sys.exit({code!r})")
                try:
                    QMessageBox.warning(self.app, self.tr("Script Stopped"),
                                        self.tr("{0} stopped:\n\n{1}").format(entry.name, code))
                except Exception:
                    pass
        except Exception as e:
            tb = traceback.format_exc()
            self._log(f"[Scripts] ERROR in '{entry.name}':\n{tb}")
            try:
                if not hasattr(self.app, "_show_script_editor"):
                    QMessageBox.critical(self.app, self.tr("Script Error"),
                                         self.tr("{0} failed:\n\n{1}").format(entry.name, e))
                    return
                # The script's own line that raised, if the traceback reaches it.
                lineno = None
                try:
                    me = Path(entry.path).resolve()
                    for fr in traceback.extract_tb(e.__traceback__):
                        if Path(fr.filename).resolve() == me:
                            lineno = fr.lineno
                except Exception:
                    lineno = None
                from setiastro.saspro.widgets.action_prompt import Action, ask_action
                detail = (self.tr("Opens {0} at line {1}, where it failed.").format(
                              entry.path.name, lineno) if lineno else
                          self.tr("Opens {0}, to fix it.").format(entry.path.name))
                if entry.package:
                    detail += " " + self.tr("The script's next update replaces anything you change.")
                ask_action(self.app, self.tr("Script Error"),
                           self.tr("{0} failed:\n\n{1}").format(entry.name, e), [
                    Action("edit", self.tr("Open in Script Editor"), "recommended", detail,
                           run=lambda: self._open_in_editor(entry.path, lineno)),
                ], details=tb, icon="error", cancel_label=self.tr("Close"))
            except Exception:
                pass

    def _open_in_editor(self, path: Path, lineno: int | None = None):
        """Show the Script Editor with this script open, at `lineno` if given."""
        show = getattr(self.app, "_show_script_editor", None)
        if show is None:
            return
        show()
        dock = getattr(self.app, "script_editor_dock", None)
        if dock is None:
            return
        try:
            def _is_open() -> bool:
                cur = getattr(dock, "_current_path", None)
                return cur is not None and Path(cur).resolve() == Path(path).resolve()
            if not _is_open():
                dock.open_script(Path(path))     # may ask to save the open one first
            if lineno and _is_open() and hasattr(dock, "goto_line"):
                dock.goto_line(lineno)
        except Exception as ex:
            self._log(f"[Scripts] Could not open {path} in the Script Editor: {ex}")


    # ---- convenience actions ----
    def open_scripts_folder(self):
        folder = get_scripts_dir()
        try:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))
        except Exception:
            # OS fallback
            try:
                if sys.platform.startswith("win"):
                    os.startfile(folder)  # type: ignore
                elif sys.platform == "darwin":
                    os.system(f'open "{folder}"')
                else:
                    os.system(f'xdg-open "{folder}"')
            except Exception:
                self._log(f"[Scripts] Couldn't open scripts folder: {folder}")

    # ---- script repositories: install, update, publish (script_repos.py) ----
    def _show_tool_window(self, attr: str, make):
        """One of each window; asking again brings it forward."""
        win = getattr(self, attr, None)
        try:
            if win is not None and win.isVisible():
                win.raise_()
                win.activateWindow()
                return win
        except RuntimeError:                        # closed and deleted meanwhile
            pass
        win = make()
        win.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        setattr(self, attr, win)
        win.show()
        return win

    def open_repositories(self):
        from setiastro.saspro.ops.script_repos_dialog import ScriptRepositoriesDialog
        return self._show_tool_window("_repos_window", lambda: ScriptRepositoriesDialog(self, self.app))

    def open_publisher(self):
        from setiastro.saspro.ops.script_repos_dialog import PublishScriptsDialog
        return self._show_tool_window("_publish_window", lambda: PublishScriptsDialog(self, self.app))

    # ---- adding scripts: Scripts > Add Script..., or a .py dropped on SASpro ----
    @staticmethod
    def _norm(path) -> str:
        return os.path.normcase(os.path.realpath(str(path)))

    def script_problem(self, path: Path) -> str | None:
        """Why `path` cannot be a Scripts-menu script, found by reading it --
        nothing in it runs. None if it can be one."""
        import ast
        if path.name == "__init__.py" or path.name.startswith((".", "_")):
            return self.tr("the Scripts menu skips files whose names start with '_' or '.'")
        try:
            tree = ast.parse(path.read_bytes(), filename=str(path))
        except SyntaxError as e:
            return self.tr("Python can't read it (line {0}: {1})").format(e.lineno, e.msg)
        except Exception as e:
            return self.tr("it could not be read ({0})").format(e)
        names = set()
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                names.add(node.name)
            elif isinstance(node, ast.Assign):
                names.update(t.id for t in node.targets if isinstance(t, ast.Name))
            elif isinstance(node, ast.ImportFrom):
                names.update(a.asname or a.name for a in node.names)
        if not names & {"run", "main"}:
            return self.tr("it has no run(ctx) function, which is what the Scripts menu calls")
        return None

    def add_script_files(self, paths, parent=None) -> None:
        """Copy scripts into the Scripts folder, refresh the menu, and offer to
        run the new script."""
        import filecmp
        import shutil
        from PyQt6.QtCore import QTimer
        from setiastro.saspro.widgets.action_prompt import Action, ask_action

        parent = parent or self.app
        title = self.tr("Add Script")
        root = get_scripts_dir()

        good: list[Path] = []
        skipped: list[str] = []
        for raw in paths:
            src = Path(raw)
            why = self.script_problem(src) if src.is_file() else self.tr("it is not a file")
            if why:
                skipped.append(self.tr("{0}: {1}").format(src.name, why))
            else:
                good.append(src)
        if not good:
            QMessageBox.warning(parent, title, self.tr(
                "Nothing was added. A SASpro script is a .py file with a run(ctx) "
                "function.\n\n{0}").format("\n".join(skipped)))
            return

        replaces = []
        for src in good:
            dst = root / src.name
            if (dst.exists() and self._norm(src) != self._norm(dst)
                    and not filecmp.cmp(src, dst, shallow=False)):
                replaces.append(src.name)

        if len(good) == 1:
            text = self.tr("Add {0} to the Scripts menu?").format(good[0].name)
        else:
            text = self.tr("Add these {0} scripts to the Scripts menu?\n{1}").format(
                len(good), "\n".join(p.name for p in good))
        text += "\n\n" + self.tr(
            "A script is a Python program: it can do anything SASpro can do on "
            "this computer. Add scripts only from people you trust.")
        if replaces:
            text += "\n\n" + self.tr(
                "Your Scripts folder already has a different {0}. Adding replaces it."
            ).format(", ".join(replaces))
        if skipped:
            text += "\n\n" + self.tr("Not added:\n{0}").format("\n".join(skipped))

        if len(good) == 1:
            actions = [
                Action("run", self.tr("Add and Run"), "recommended",
                       self.tr("Copies it to your Scripts folder, then runs it.")),
                Action("add", self.tr("Add"), "neutral",
                       self.tr("Copies it to your Scripts folder. Run it any time "
                               "from the Scripts menu.")),
            ]
        else:
            actions = [Action("add", self.tr("Add Scripts"), "recommended",
                              self.tr("Copies them to your Scripts folder."))]
        choice = ask_action(parent, title, text, actions, icon="question",
                            cancel_label=self.tr("Cancel"))
        if choice is None:
            return

        added: list[Path] = []
        failed: list[str] = []
        for src in good:
            dst = root / src.name
            try:
                if self._norm(src) != self._norm(dst):
                    # copyfile, not copy2: a fresh mtime, so the loader's
                    # mtime-based module name is new and the import is too.
                    shutil.copyfile(src, dst)
                added.append(dst)
            except Exception as e:
                failed.append(self.tr("{0}: {1}").format(src.name, e))
        if added:
            self._log("[Scripts] Added " + ", ".join(p.name for p in added) + f" to {root}")
            self.refresh()
        if failed:
            QMessageBox.warning(parent, title, self.tr(
                "These could not be copied to your Scripts folder:\n{0}").format("\n".join(failed)))

        by_path = {self._norm(e.path): e for e in self.registry}
        loaded = [by_path[self._norm(p)] for p in added if self._norm(p) in by_path]
        broken = [p for p in added if self._norm(p) not in by_path]
        if broken:
            first = broken[0]
            ask_action(parent, title, self.tr(
                "{0} is in your Scripts folder, but SASpro could not load it. The "
                "error is in the log.").format(", ".join(p.name for p in broken)), [
                Action("edit", self.tr("Open in Script Editor"), "recommended",
                       self.tr("Opens {0}, to fix it.").format(first.name),
                       run=lambda: self._open_in_editor(first)),
            ], icon="warning", cancel_label=self.tr("Close"))
        if not loaded:
            return
        if choice == "run" and len(loaded) == 1:
            entry = loaded[0]
            QTimer.singleShot(0, lambda: self.run_entry(entry))
            return
        where = ", ".join(f"{e.group} > {e.name}" if e.group else e.name for e in loaded)
        try:
            self.app.statusBar().showMessage(
                self.tr("Added to Scripts & Workflows > Scripts: {0}").format(where), 10000)
        except Exception:
            pass

    def refresh(self):
        """Reload the scripts and rebuild the Scripts menu -- and the Script
        Editor's list, when the editor has been opened."""
        dock = getattr(self.app, "script_editor_dock", None)
        if dock is not None and callable(getattr(dock, "reload_scripts", None)):
            try:
                dock.reload_scripts()     # its list, load_registry, rebuild_menu
                return
            except Exception:
                pass                      # a deleted dock: fall through
        self.load_registry()
        menu = getattr(self.app, "menu_scripts", None)
        if menu is not None:
            self.rebuild_menu(menu)

    # ---- the folder watch: scripts copied in by hand appear without Reload ----
    def _folder_snapshot(self) -> dict:
        snap = {}
        try:
            for p in get_scripts_dir().rglob("*.py"):
                if "__pycache__" in {x.lower() for x in p.parts}:
                    continue
                try:
                    snap[str(p)] = p.stat().st_mtime_ns
                except OSError:
                    pass
        except Exception:
            pass
        return snap

    def watch_scripts_folder(self):
        from PyQt6.QtCore import QFileSystemWatcher, QTimer
        if getattr(self, "_watcher", None) is not None:
            return
        self._watcher = QFileSystemWatcher(self)
        # A copy fires several changes; reload once it has settled.
        self._watch_settle = QTimer(self)
        self._watch_settle.setSingleShot(True)
        self._watch_settle.setInterval(800)
        self._watch_settle.timeout.connect(self._on_scripts_folder_settled)
        self._watcher.directoryChanged.connect(lambda _p: self._watch_settle.start())
        self._watch_dirs()

    def _watch_dirs(self):
        root = get_scripts_dir()
        dirs = [str(root)] + [str(p) for p in root.rglob("*")
                              if p.is_dir() and "__pycache__" not in p.parts]
        have = set(self._watcher.directories())
        new = [d for d in dirs if d not in have]
        if new:
            self._watcher.addPaths(new)

    def _on_scripts_folder_settled(self):
        try:
            self._watch_dirs()
        except Exception:
            pass
        # Only a change to the .py files themselves: not __pycache__, and not
        # a copy SASpro made and already loaded (load_registry records it).
        if self._folder_snapshot() == getattr(self, "_snapshot", None):
            return
        self._log("[Scripts] Scripts folder changed; reloading scripts.")
        try:
            self.refresh()
        except Exception:
            self._log(f"[Scripts] Reload failed:\n{traceback.format_exc()}")

    def create_sample_script(self):
        folder = get_scripts_dir()

        samples: dict[str, str] = {}

        # ------------------------------------------------------------------
        # 1) sample_invert.py  (existing)
        # ------------------------------------------------------------------
        samples["sample_invert.py"] = """\
# Sample SASpro script
# Put scripts in this folder; they appear in Scripts menu.
# Required entrypoint:
#   def run(ctx):
#       ...

SCRIPT_NAME = "Invert Image (Sample)"
SCRIPT_GROUP = "Samples"

import numpy as np

def run(ctx):
    img = ctx.get_image()
    if img is None:
        ctx.log("No active image.")
        return

    ctx.log(f"Inverting image... shape={img.shape}, dtype={img.dtype}")

    f = img.astype(np.float32)
    mx = float(np.nanmax(f)) if f.size else 1.0
    if mx > 1.0:
        f = f / mx
    f = np.clip(f, 0.0, 1.0)

    out = 1.0 - f
    ctx.set_image(out, step_name="Invert via Script")
    ctx.log("Done.")
"""

        # ------------------------------------------------------------------
        # 2) sample_star_preview_ui.py  (SEP demo)
        # ------------------------------------------------------------------
        samples["sample_star_preview_ui.py"] = """\
from __future__ import annotations

# =========================
# SASpro Script Metadata
# =========================
SCRIPT_NAME     = "Star Preview UI (SEP Demo)"
SCRIPT_GROUP    = "Samples"
SCRIPT_SHORTCUT = ""   # optional

# -------------------------
# Star Preview UI sample
# -------------------------

import numpy as np

from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QSlider, QCheckBox, QMessageBox, QApplication, QWidget
)

# your libs already bundled in SASpro
from setiastro.saspro.imageops.stretch import stretch_color_image, stretch_mono_image
from setiastro.saspro.imageops.starbasedwhitebalance import apply_star_based_white_balance

# (optional) for applying result back to active doc
from setiastro.saspro.whitebalance import apply_white_balance_to_doc

# Shared utilities
from setiastro.saspro.widgets.image_utils import to_float01 as _to_float01


class StarPreviewDialog(QDialog):
    \"""
    Sample script UI:
    - Shows active image (auto-updates when subwindow changes)
    - Runs SEP detection + ellipse overlay
    - Zoom controls + Fit/1:1
    - Demo Apply WB to active image
    \"""
    def __init__(self, ctx, parent: QWidget | None = None):
        super().__init__(parent)
        self.ctx = ctx
        self.setWindowTitle("Sample Script: Star Preview UI")
        self.resize(980, 640)

        self._zoom = 1.0
        self._img01: np.ndarray | None = None
        self._overlay01: np.ndarray | None = None

        self._build_ui()
        self._wire()

        # debounce for slider/checkbox
        self._debounce = QTimer(self)
        self._debounce.setSingleShot(True)
        self._debounce.setInterval(500)
        self._debounce.timeout.connect(self._rebuild_overlay)

        # watch active base doc so preview isn't blank
        try:
            dm = getattr(self.ctx.app, "doc_manager", None)
            if dm is not None and hasattr(dm, "activeBaseChanged"):
                dm.activeBaseChanged.connect(lambda _=None: self._load_active_image())
        except Exception:
            pass

        # initial load
        QTimer.singleShot(0, self._load_active_image)

    # ---------------- UI ----------------
    def _build_ui(self):
        root = QVBoxLayout(self)

        self.preview = QLabel("No active image.")
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview.setStyleSheet("border: 1px solid #333; background:#1f1f1f;")
        self.preview.setMinimumSize(720, 420)
        root.addWidget(self.preview, stretch=1)

        # Zoom bar
        zrow = QHBoxLayout()
        self.btn_zoom_in  = QPushButton("Zoom +")
        self.btn_zoom_out = QPushButton("Zoom −")
        self.btn_fit      = QPushButton("Fit")
        self.btn_1to1     = QPushButton("1:1")
        zrow.addWidget(self.btn_zoom_in)
        zrow.addWidget(self.btn_zoom_out)
        zrow.addWidget(self.btn_fit)
        zrow.addWidget(self.btn_1to1)
        zrow.addStretch(1)
        root.addLayout(zrow)

        # SEP controls
        ctrl = QHBoxLayout()
        ctrl.addWidget(QLabel("SEP threshold (σ):"))
        self.thr_slider = QSlider(Qt.Orientation.Horizontal)
        self.thr_slider.setRange(1, 100)
        self.thr_slider.setValue(50)
        self.thr_slider.setTickInterval(10)
        self.thr_slider.setTickPosition(QSlider.TickPosition.TicksBelow)
        ctrl.addWidget(self.thr_slider, stretch=1)

        self.thr_label = QLabel("50")
        self.thr_label.setFixedWidth(30)
        ctrl.addWidget(self.thr_label)

        self.chk_autostretch = QCheckBox("Autostretch preview")
        self.chk_autostretch.setChecked(True)
        ctrl.addWidget(self.chk_autostretch)

        root.addLayout(ctrl)

        # bottom buttons
        brow = QHBoxLayout()
        brow.addStretch(1)
        self.btn_apply_demo = QPushButton("Apply WB to Active Image (demo)")
        self.btn_close = QPushButton("Close")
        brow.addWidget(self.btn_apply_demo)
        brow.addWidget(self.btn_close)
        root.addLayout(brow)

    def _wire(self):
        self.btn_close.clicked.connect(self.reject)

        self.btn_zoom_in.clicked.connect(lambda: self._set_zoom(self._zoom * 1.25))
        self.btn_zoom_out.clicked.connect(lambda: self._set_zoom(self._zoom / 1.25))
        self.btn_fit.clicked.connect(self._zoom_fit)
        self.btn_1to1.clicked.connect(lambda: self._set_zoom(1.0))

        self.thr_slider.valueChanged.connect(self._on_thr_changed)
        self.chk_autostretch.toggled.connect(lambda _=None: self._debounce.start())

        self.btn_apply_demo.clicked.connect(self._apply_demo_wb)

    # ------------- Active image -------------
    def _load_active_image(self):
        try:
            doc = self.ctx.active_document()
        except Exception:
            doc = None

        if doc is None or getattr(doc, "image", None) is None:
            self._img01 = None
            self._overlay01 = None
            self.preview.setText("No active image.")
            self.preview.setPixmap(QPixmap())
            return

        img = _to_float01(np.asarray(doc.image))
        self._img01 = img
        self._zoom_fit()
        self._rebuild_overlay()

    # ------------- SEP overlay -------------
    def _on_thr_changed(self, v: int):
        self.thr_label.setText(str(v))
        self._debounce.start()

    def _rebuild_overlay(self):
        if self._img01 is None:
            return
        try:
            thr = float(self.thr_slider.value())
            auto = bool(self.chk_autostretch.isChecked())

            img = self._img01
            # if mono, make a fake RGB for visualization / SEP expects gray anyway
            if img.ndim == 2:
                rgb = np.repeat(img[..., None], 3, axis=2)
            elif img.ndim == 3 and img.shape[2] == 1:
                rgb = np.repeat(img, 3, axis=2)
            else:
                rgb = img

            # Use your WB star detector just for overlay
            # (balanced output ignored; we only want overlay + count)
            _balanced, count, overlay = apply_star_based_white_balance(
                rgb, threshold=thr, autostretch=auto,
                reuse_cached_sources=False, return_star_colors=False
            )

            self._overlay01 = overlay
            self._render_pixmap()
            self.setWindowTitle(f"Sample Script: Star Preview UI  —  {count} stars")

        except Exception as e:
            self._overlay01 = None
            self.preview.setText(f"Star detection failed:\\n{e}")

    # ------------- Rendering / zoom -------------
    def _render_pixmap(self):
        if self._overlay01 is None:
            return
        ov = np.clip(self._overlay01, 0, 1)
        h, w, c = ov.shape
        qimg = QImage((ov * 255).astype(np.uint8).data, w, h, 3*w, QImage.Format.Format_RGB888)
        pm = QPixmap.fromImage(qimg)

        # apply zoom
        zw = int(pm.width() * self._zoom)
        zh = int(pm.height() * self._zoom)
        pmz = pm.scaled(zw, zh, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        self.preview.setPixmap(pmz)

    def _set_zoom(self, z: float):
        self._zoom = float(np.clip(z, 0.05, 20.0))
        self._render_pixmap()

    def _zoom_fit(self):
        if self._overlay01 is None and self._img01 is None:
            return
        # fit based on raw image size
        base = self._overlay01 if self._overlay01 is not None else self._img01
        h, w = base.shape[:2]
        vw = max(1, self.preview.width())
        vh = max(1, self.preview.height())
        self._zoom = min(vw / w, vh / h)
        self._render_pixmap()

    # ------------- Demo apply -------------
    def _apply_demo_wb(self):
        try:
            doc = self.ctx.active_document()
            if doc is None:
                raise RuntimeError("No active document.")
            # Reuse your headless preset WB as an example of applying edits
            preset = {"mode": "star", "threshold": float(self.thr_slider.value())}
            apply_white_balance_to_doc(doc, preset)
            QMessageBox.information(self, "Demo", "White Balance applied to active image.")
            # refresh preview after edit
            self._load_active_image()
        except Exception as e:
            QMessageBox.critical(self, "Demo", f"Failed to apply WB:\\n{e}")


def run(ctx):
    \"""
    SASpro entry point.
    \"""
    w = StarPreviewDialog(ctx, parent=ctx.app)
    w.exec()
"""

        # ------------------------------------------------------------------
        # 3) sample_average_two_docs_ui.py  (NEW)
        # ------------------------------------------------------------------
        samples["sample_average_two_docs_ui.py"] = """\
# Sample SASpro script
# UI with two dropdowns listing open views by their CURRENT window titles.
# Averages the two selected documents and opens a new document.

from __future__ import annotations

SCRIPT_NAME  = "Average Two Documents (UI Sample)"
SCRIPT_GROUP = "Samples"

import numpy as np

from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QComboBox,
    QPushButton, QMessageBox
)


class AverageTwoDocsDialog(QDialog):
    def __init__(self, ctx):
        super().__init__(parent=ctx.app)
        self.ctx = ctx
        self.setWindowTitle("Average Two Documents")
        self.resize(520, 180)

        self._title_to_doc = {}

        root = QVBoxLayout(self)

        # Row A
        row_a = QHBoxLayout()
        row_a.addWidget(QLabel("Document A:"))
        self.combo_a = QComboBox()
        row_a.addWidget(self.combo_a, 1)
        root.addLayout(row_a)

        # Row B
        row_b = QHBoxLayout()
        row_b.addWidget(QLabel("Document B:"))
        self.combo_b = QComboBox()
        row_b.addWidget(self.combo_b, 1)
        root.addLayout(row_b)

        # Buttons
        brow = QHBoxLayout()
        self.btn_refresh = QPushButton("Refresh List")
        self.btn_avg = QPushButton("Average → New Doc")
        self.btn_close = QPushButton("Close")
        brow.addStretch(1)
        brow.addWidget(self.btn_refresh)
        brow.addWidget(self.btn_avg)
        brow.addWidget(self.btn_close)
        root.addLayout(brow)

        self.btn_refresh.clicked.connect(self._populate)
        self.btn_avg.clicked.connect(self._do_average)
        self.btn_close.clicked.connect(self.reject)

        self._populate()

    def _populate(self):
        self.combo_a.clear()
        self.combo_b.clear()
        self._title_to_doc.clear()

        try:
            views = self.ctx.list_image_views()
        except Exception:
            views = []

        for title, doc in views:
            # if duplicate names exist, disambiguate slightly
            key = title
            if key in self._title_to_doc:
                # add uid or a counter suffix
                try:
                    uid = getattr(doc, "uid", "")[:6]
                    key = f"{title} [{uid}]"
                except Exception:
                    n = 2
                    while f"{title} ({n})" in self._title_to_doc:
                        n += 1
                    key = f"{title} ({n})"

            self._title_to_doc[key] = doc
            self.combo_a.addItem(key)
            self.combo_b.addItem(key)

        if self.combo_a.count() == 0:
            self.combo_a.addItem("<no image views>")
            self.combo_b.addItem("<no image views>")
            self.btn_avg.setEnabled(False)
        else:
            self.btn_avg.setEnabled(True)

    def _do_average(self):
        key_a = self.combo_a.currentText()
        key_b = self.combo_b.currentText()

        doc_a = self._title_to_doc.get(key_a)
        doc_b = self._title_to_doc.get(key_b)

        if doc_a is None or doc_b is None:
            QMessageBox.warning(self, "Average", "Please select two valid documents.")
            return

        img_a = getattr(doc_a, "image", None)
        img_b = getattr(doc_b, "image", None)

        if img_a is None or img_b is None:
            QMessageBox.warning(self, "Average", "One of the selected documents has no image.")
            return

        a = np.asarray(img_a, dtype=np.float32)
        b = np.asarray(img_b, dtype=np.float32)

        # reconcile mono/color
        if a.ndim == 2:
            a = a[..., None]
        if b.ndim == 2:
            b = b[..., None]
        if a.shape[2] == 1 and b.shape[2] == 3:
            a = np.repeat(a, 3, axis=2)
        if b.shape[2] == 1 and a.shape[2] == 3:
            b = np.repeat(b, 3, axis=2)

        if a.shape != b.shape:
            QMessageBox.warning(
                self, "Average",
                f"Shape mismatch:\\nA: {a.shape}\\nB: {b.shape}\\n\\n"
                "For this sample, images must match exactly."
            )
            return

        out = 0.5 * (a + b)

        # name the new doc based on view titles
        new_name = f"Average({key_a}, {key_b})"

        try:
            self.ctx.open_new_document(out, metadata={}, name=new_name)
            QMessageBox.information(self, "Average", f"Created new document:\\n{new_name}")
        except Exception as e:
            QMessageBox.critical(self, "Average", f"Failed to create new doc:\\n{e}")


def run(ctx):
    dlg = AverageTwoDocsDialog(ctx)
    dlg.exec()
"""

        created = []
        skipped = []

        for fname, text in samples.items():
            path = folder / fname
            if path.exists():
                skipped.append(fname)
                continue
            try:
                path.write_text(text, encoding="utf-8")
                created.append(fname)
                self._log(f"[Scripts] Wrote sample script: {path}")
            except Exception:
                self._log(f"[Scripts] Failed to write {fname}:\n{traceback.format_exc()}")

        # user message
        try:
            if created:
                # In the menu now: no Reload Scripts needed.
                self.refresh()
                text = (self.tr("Created sample scripts:\n\n{0}").format("\n".join(created))
                        if not skipped else
                        self.tr("Created:\n{0}\n\nAlready existed:\n{1}").format(
                            "\n".join(created), "\n".join(skipped)))
                text += "\n\n" + self.tr("They are in the Scripts menu, under Samples.")
                QMessageBox.information(self.app, self.tr("Sample Scripts Created"), text)
            else:
                QMessageBox.information(
                    self.app, self.tr("Sample Scripts"),
                    self.tr("All sample scripts already exist:\n\n{0}").format("\n".join(skipped))
                )
        except Exception:
            pass

            self._log(f"[Scripts] Failed to write sample script:\n{traceback.format_exc()}")


    def _script_id_for_path(self, path: Path, scripts_root: Path, mod=None) -> str:
        """
        Determine a stable script_id.

        Priority:
        1) SCRIPT_ID / script_id defined in the script (best; survives renames/moves)
        2) Persisted id in QSettings keyed by *relative path inside scripts_root*
            (stable across machines if folder structure is same)

        NOTE: We intentionally DO NOT key by absolute path.
        """
        # 1) Prefer explicit SCRIPT_ID in the script file (best)
        if mod is not None:
            sid = getattr(mod, "SCRIPT_ID", None) or getattr(mod, "script_id", None)
            if isinstance(sid, str) and sid.strip():
                return sid.strip()

        # 2) Persist per-relative-path (not absolute)
        try:
            rel = path.relative_to(scripts_root).as_posix()
        except Exception:
            rel = path.as_posix()

        s = QSettings()
        key = f"Scripts/ids_rel/{rel}"
        sid = s.value(key, "", type=str) or ""
        if sid:
            return sid

        sid = uuid.uuid4().hex
        s.setValue(key, sid)
        s.sync()
        return sid
