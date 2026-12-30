#saspro/gui/mixins/dock_mixin.py
"""
Dock management mixin for AstroSuiteProMainWindow.

This mixin contains all dock-related functionality: initialization, 
visibility management, and registration in menus.
"""
from __future__ import annotations
from typing import TYPE_CHECKING

from PyQt6.QtCore import Qt, QTimer, QSettings
from PyQt6.QtWidgets import (
    QDockWidget, QPlainTextEdit, QTreeWidget, QTreeWidgetItem,
    QVBoxLayout, QWidget, QTextEdit, QListWidget, QListWidgetItem,
    QAbstractItemView, QApplication, QLineEdit, QMenu, QMainWindow
)

from setiastro.saspro.dock_host_window import DockHostWindow
from PyQt6.QtGui import QTextCursor, QAction, QGuiApplication

if TYPE_CHECKING:
    from PyQt6.QtWidgets import QAction

import os


from PyQt6.QtWidgets import QStyledItemDelegate
from PyQt6.QtGui import QPainter, QColor
from PyQt6.QtCore import QRect

class ActiveDocDelegate(QStyledItemDelegate):
    """Draws a teal left-bar accent on the row whose doc is the active document."""

    def __init__(self, get_active_fn, parent=None):
        super().__init__(parent)
        self._get_active = get_active_fn   # callable → current active doc

    def paint(self, painter: QPainter, option, index):
        super().paint(painter, option, index)
        doc = index.data(Qt.ItemDataRole.UserRole)
        if doc is None:
            return
        active = self._get_active()
        if active is None:
            return
        if doc is active or getattr(doc, "_base_doc", doc) is getattr(active, "_base_doc", active):
            painter.save()
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor("#3dbf9f"))   # teal accent
            bar = QRect(option.rect.left(), option.rect.top(), 3, option.rect.height())
            painter.drawRect(bar)
            painter.restore()

GLYPHS = "■●◆▲▪▫•◼◻◾◽🔗"


def _dock_open_in_state(state, name: str):
    """Whether a QMainWindow.saveState() blob has dock ``name`` open.

    Qt writes each dock as its objectName (QDataStream QString: big-endian
    byte length, then UTF-16BE) followed by a flags byte whose bit 0 is
    "visible", for docked, tabbed and floating docks alike. Returns None
    when the name isn't in the blob.
    """
    try:
        raw = bytes(state.data()) if hasattr(state, "data") else bytes(state)
    except Exception:
        return None
    enc = name.encode("utf-16-be")
    i = raw.find(len(enc).to_bytes(4, "big") + enc)
    if i < 0:
        return None
    j = i + 4 + len(enc)
    if j >= len(raw):
        return None
    return bool(raw[j] & 0x01)

def _strip_ui_decorations(text: str) -> str:
    """
    Strip UI-only decorations from titles:
    - Qt mnemonics (&)
    - link badges like "[LINK]"
    - your glyph badges
    - file extension (optional, but nice for Explorer)
    """
    if not text:
        return ""
    s = str(text)

    # remove mnemonics
    s = s.replace("&", "")

    # remove common prefixes/badges
    s = s.replace("[LINK]", "").strip()

    # remove glyph badges
    s = s.translate({ord(ch): None for ch in GLYPHS})

    # collapse whitespace
    s = " ".join(s.split())

    return s



class DockMixin:
    """
    Mixin for dock widget management.
    
    Provides methods for creating, managing, and synchronizing dock widgets
    in the main window.
    """
    
    def _init_log_dock(self):
        """The one log panel. Called by _init_console_dock too (the Console /
        Status panel is merged into it), so the second call is a no-op."""
        if isinstance(getattr(self, "system_log_dock", None), QDockWidget):
            return
        from setiastro.saspro.system_log_dock import SystemLogDock, ConsoleCompat
        self.system_log_dock = SystemLogDock(self)
        self.log_text = self.system_log_dock.log_text  # keeps _append_log_text compat
        # The hook: everything that wrote to the Console / Status panel
        # (main_window._log -> self.console.addItem) now posts here.
        self.console = ConsoleCompat(self.system_log_dock)
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, self.system_log_dock)
        self.act_toggle_log = self.system_log_dock.toggleViewAction()
        self.act_toggle_log.setText(self.tr("Show System Log Panel"))

    @property
    def console_dock(self):
        """The Console / Status panel is merged into the System Log: anything
        that still asks for it gets the System Log."""
        return getattr(self, "system_log_dock", None)

    # A saved layout from before the merge still names ConsoleDock (Qt keeps
    # a placeholder for it in every later save too, so this runs once).
    _CONSOLE_MERGED_KEY = "ui/console_merged_into_system_log"

    def restoreState(self, state, version=0):
        # a floating panel restored at its saved size keeps that size
        # (DockFloatSizer leaves restores alone)
        self._restoring_layout = True
        try:
            ok = super().restoreState(state, version)
        finally:
            self._restoring_layout = False
        try:
            self._carry_console_panel_over(state)
        except Exception:
            pass
        return ok

    def addDockWidget(self, *args):
        """Every panel the main window adds is watched by DockFloatSizer:
        pulled off a dock edge, it floats at a sensible size instead of the
        whole width or height it had docked."""
        super().addDockWidget(*args)
        try:
            dock = args[1] if len(args) > 1 else None
            if isinstance(dock, QDockWidget):
                sizer = getattr(self, "_dock_float_sizer", None)
                if sizer is None:
                    from setiastro.saspro.gui.dock_float_sizer import DockFloatSizer
                    sizer = self._dock_float_sizer = DockFloatSizer(self)
                sizer.watch(dock)
        except Exception:
            pass

    def _carry_console_panel_over(self, state):
        """Whoever kept the Console / Status panel open finds the System Log
        open in its place. Decided once per install, then applied to every
        restore in that session (startup restores the layout twice)."""
        active = getattr(self, "_console_carry_active", None)
        if active is None:
            s = getattr(self, "settings", None) or QSettings()
            active = not s.value(self._CONSOLE_MERGED_KEY, False, type=bool)
            self._console_carry_active = active
            if active:
                s.setValue(self._CONSOLE_MERGED_KEY, True)
        if not active:
            return
        dock = getattr(self, "system_log_dock", None)
        if not isinstance(dock, QDockWidget) or dock.isVisibleTo(self):
            return
        if _dock_open_in_state(state, "ConsoleDock"):
            dock.show()
            dock.raise_()
    
    def _ensure_dock_host(self):
        if getattr(self, "dock_host", None) is None:
            self.dock_host = DockHostWindow(None)  # None = proper top-level, own taskbar entry
            try:
                self.dock_host.setWindowIcon(self.app_icon)
            except Exception:
                pass
        return self.dock_host

    def _secondary_host_candidate_docks(self) -> list[QDockWidget]:
        docks = []
        for name in (
            "explorer_dock",
            "system_log_dock",   # also stands in for the merged console_dock
            "status_log_dock",
            "layers_dock",
            "header_dock",
            "log_dock",
            "window_shelf",
            "resource_monitor_dock",
            "icon_table_dock",
        ):
            d = getattr(self, name, None)
            if isinstance(d, QDockWidget):
                docks.append(d)
        return docks

    def _append_log_text(self, text: str):
        try:
            self.system_log_dock.append_text(text)
        except Exception:
            pass
    
    def _hook_stdout_stderr(self):
        """Hook stdout/stderr to redirect to the system log dock."""
        import sys
        from setiastro.saspro.mdi_widgets import QtLogStream

        # Remember original streams so we still print to real console.
        self._orig_stdout = sys.stdout
        self._orig_stderr = sys.stderr

        self._qt_stdout = QtLogStream(self._orig_stdout, self)
        self._qt_stderr = QtLogStream(self._orig_stderr, self)

        self._qt_stdout.text_emitted.connect(self._append_log_text)
        self._qt_stderr.text_emitted.connect(self._append_log_text)

        # PI-style process console: a small floating console (or the System
        # Log when it's already open) shows what a tool is doing while it runs.
        try:
            from setiastro.saspro.process_console import ProcessConsoleFollower
            self._process_console = ProcessConsoleFollower(self, self.system_log_dock)
            self._qt_stdout.text_emitted.connect(self._process_console.on_log_text)
            self._qt_stderr.text_emitted.connect(self._process_console.on_log_text)
        except Exception:
            self._process_console = None

        sys.stdout = self._qt_stdout
        sys.stderr = self._qt_stderr
    
    def _register_dock_in_view_menu(self, dock: QDockWidget, action: QAction | None = None):
        """
        Register a dock widget's toggle action in the View → Panels menu.
        
        Args:
            dock: The QDockWidget to register
            action: Optional custom action (if None, uses dock.toggleViewAction())
        """
        if not hasattr(self, "_view_panels_menu"):
            return
        
        if action is None:
            action = dock.toggleViewAction()
        
        self._view_panels_menu.addAction(action)
    
    def _remove_dock_from_view_menu(self, action: QAction):
        """
        Remove a dock's toggle action from the View → Panels menu.
        
        Args:
            action: The action to remove
        """
        if not hasattr(self, "_view_panels_menu"):
            return
        
        self._view_panels_menu.removeAction(action)
    
    def _init_explorer_dock(self):
        host = QWidget(self)
        lay = QVBoxLayout(host)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.setSpacing(4)

        # Optional filter box (super useful)
        self.explorer_filter = QLineEdit(host)
        self.explorer_filter.setPlaceholderText(self.tr("Filter open documents…"))
        self.explorer_filter.textChanged.connect(self._explorer_apply_filter)
        lay.addWidget(self.explorer_filter)

        self.explorer = QTreeWidget(host)
        self.explorer.setObjectName("ExplorerTree")
        self.explorer.setColumnCount(3)
        self.explorer.setHeaderLabels([self.tr("Document"), self.tr("Dims"), self.tr("Type")])

        # Sorting
        self.explorer.setSortingEnabled(True)
        self.explorer.header().setSortIndicatorShown(True)
        self.explorer.sortByColumn(0, Qt.SortOrder.AscendingOrder)

        # Selection/activation behavior
        self.explorer.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.explorer.itemActivated.connect(self._activate_or_open_from_explorer)

        # Inline rename support
        self.explorer.setEditTriggers(
            QAbstractItemView.EditTrigger.EditKeyPressed |
            QAbstractItemView.EditTrigger.SelectedClicked
        )
        self.explorer.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.explorer.customContextMenuRequested.connect(self._on_explorer_context_menu)
        self.explorer.itemChanged.connect(self._on_explorer_item_changed)

        lay.addWidget(self.explorer)

        self.explorer_dock = QDockWidget(self.tr("Explorer"), self)
        self.explorer_dock.setWidget(host)
        self.explorer_dock.setObjectName("ExplorerDock")
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, self.explorer_dock)

        self._active_doc_delegate = ActiveDocDelegate(
            lambda: getattr(self, "_current_active_doc", None),
            self.explorer
        )
        self.explorer.setItemDelegate(self._active_doc_delegate)

    def _init_console_dock(self):
        """The Console / Status panel is merged into the System Log: one
        panel with both what tools post and what the program prints. This
        builds the System Log in the Console's place (first on the bottom
        edge); ``self.console`` and ``console_dock`` stay as hooks into it."""
        self._init_log_dock()

    def _init_status_log_dock(self):
        from setiastro.saspro.status_log_dock import StatusLogDock
        from setiastro.saspro.log_bus import LogBus
        
        # Create the dock
        self.status_log_dock = StatusLogDock(self)            # your dock widget class
        self.status_log_dock.setObjectName("StatusLogDock")   # stable name for restoreState/menu
        self.status_log_dock.setAllowedAreas(
            Qt.DockWidgetArea.LeftDockWidgetArea
            | Qt.DockWidgetArea.RightDockWidgetArea
            | Qt.DockWidgetArea.BottomDockWidgetArea
            | Qt.DockWidgetArea.TopDockWidgetArea
        )
        # Default area (will be overridden by restoreState if present)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.status_log_dock)

        # Expose the dock globally so dialogs can show/raise it
        app = QApplication.instance()
        app._sasd_status_console = self.status_log_dock

        # Ensure a global log bus and wire bus -> dock (queued; thread-safe)
        if not hasattr(app, "_sasd_log_bus"):
            app._sasd_log_bus = LogBus()
        app._sasd_log_bus.posted.connect(
            self.status_log_dock.append_line,
            type=Qt.ConnectionType.QueuedConnection
        )

        # First-run placement (only if no prior saved layout)
        self._first_place_status_log_if_needed()

    def _init_layers_dock(self):
        from setiastro.saspro.layers_dock import LayersDock
        
        self.layers_dock = LayersDock(self)
        self.layers_dock.setObjectName("LayersDock") 
        # put it on the right, *below* header viewer if you dock that at right too
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.layers_dock)
        # ensure the header viewer sits above, layers below
        try:
            self.splitDockWidget(self.header_dock, self.layers_dock, Qt.Orientation.Vertical)
        except Exception:
            pass

    def _init_header_viewer_dock(self):
        from setiastro.saspro.header_viewer import HeaderViewerDock
        
        self.header_dock = HeaderViewerDock(self)
        self.header_dock.setObjectName("HeaderViewerDock")
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.header_dock)

        self.header_dock.attach_doc_manager(self.doc_manager)

        try:
            self.header_dock.set_document(self.doc_manager.get_active_document())
        except Exception:
            pass

    def _init_minimap_dock(self):
        """Workspace overview: the canvas drawn to scale, with the visible
        part as a box you can drag."""
        try:
            from setiastro.saspro.widgets.minimap_dock import MinimapDock
        except Exception as e:
            print(f"WARNING: Could not initialize Workspace Map dock: {e}")
            self.minimap_dock = None
            return

        self.minimap_dock = MinimapDock(self)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea,
                           self.minimap_dock)
        # Its own panel, under the System Monitor, like every other panel on
        # this edge. It used to be tabbed with the System Monitor, so opening
        # the right rail showed the two as tabs of one panel. The anchor must
        # not be in a tab group: splitDockWidget would make this a tab of it.
        try:
            anchor = (getattr(self, "resource_monitor_dock", None)
                      or getattr(self, "header_dock", None)
                      or getattr(self, "layers_dock", None))
            if anchor is not None:
                self.splitDockWidget(anchor, self.minimap_dock, Qt.Orientation.Vertical)
        except Exception:
            pass
        # Off by default: it is a navigation aid for a workspace that has
        # grown, not something every session needs taking up a panel.
        self.minimap_dock.hide()

    def _init_icon_table_dock(self):
        """The Function Icon Table: tools, shortcuts and bundle chips in the
        user's own categories. After the toolbar, whose commands its icons
        come from, and before the rails. Closed until opened."""
        self.icon_table_dock = self._icon_table = None
        try:
            from setiastro.saspro.icon_table import IconTableDock
            dock = IconTableDock(self, self.shortcuts)
        except Exception as e:
            print(f"WARNING: Could not initialize the Function Icon Table: {e}")
            return
        self.icon_table_dock = dock
        self._icon_table = dock.panel
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock)
        dock.hide()

    def _init_resource_monitor_dock(self):
        """Initialize the System Resource Monitor as a standard utility dock."""
        try:
            from setiastro.saspro.widgets.resource_monitor import ResourceMonitorDock
        except Exception as e:
            print(f"WARNING: Could not initialize System Monitor dock: {e}")
            self.resource_monitor_dock = None
            self.resource_monitor = None
            return

        self.resource_monitor_dock = ResourceMonitorDock(self)
        self.resource_monitor_dock.setObjectName("ResourceMonitorDock")
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea,
                           self.resource_monitor_dock)

        # Its own panel, like every other panel on this edge, not a tab of the
        # Header Viewer. That tab group also caught the Workspace Map: Qt's
        # splitDockWidget adds a dock to a tabbed anchor as one more tab. A
        # saved layout still restores over this (restoreState).

        # Legacy alias: the floating-overlay attribute is gone. Keep the name
        # defined (None) so any lingering `self.resource_monitor` truthiness
        # checks elsewhere just skip cleanly instead of raising.
        self.resource_monitor = None

    # Back-compat: older call sites (e.g. MainWindow setup) may still invoke
    # the previous overlay entry point. It now builds the dock.
    _init_resource_monitor_overlay = _init_resource_monitor_dock

    def _toggle_resource_monitor(self, checked: bool):
        """Show/hide the resource-monitor dock. Kept for any legacy menu wiring;
        the dock's own toggleViewAction now drives it from View -> Panels."""
        dock = getattr(self, "resource_monitor_dock", None)
        if dock is not None:
            dock.setVisible(bool(checked))

    def _update_monitor_position(self):
        """No-op. The monitor is a docked panel now, not a floating overlay;
        retained so any resizeEvent hook that still calls it won't crash."""
        return

    # We need to hook resizeEvent to call _update_monitor_position.
    # Since this is a mixin, we can't easily override resizeEvent of the MainWindow without being careful.
    # Best way: install an event filter on self, or since we are a mixin mixed into MainWindow, 
    # we can rely on MainWindow calling a specific method or we can patch it... 
    # Actually, MainWindow likely has resizeEvent. 
    # simpler: QTimer check? No.
    # Correct way for Mixin: The MainWindow class should call something. 
    # BUT, I can just installEventFilter(self) ? No, infinite loop risk.
    # 
    # Let's use the 'GeometryMixin' or just add a standard method `_on_resize_for_monitor` 
    # and assume I can hook it in MainWindow.py.


        # âŒ Remove this old line; it let random mouse-over updates hijack the dock:
        # self.currentDocumentChanged.disconnect(self.header_viewer.set_document)  # if previously connected
        # (If you prefer to keep the signal for explicit tab switches, it's fine to leave
        #  it connected--the dock's new guard will ignore non-active/hover docs.)

    def _sync_explorer_to_active_doc(self, doc):
        """Called whenever the active MDI document changes."""
        # Normalize to base doc
        base = self._normalize_base_doc(doc) if doc else None
        self._current_active_doc = base

        # Repaint explorer so the delegate re-draws the accent bar
        self.explorer.viewport().update()

        # Also scroll the active row into view (but don't change selection)
        if base is None:
            return
        for i in range(self.explorer.topLevelItemCount()):
            it = self.explorer.topLevelItem(i)
            if it.data(0, Qt.ItemDataRole.UserRole) is base:
                self.explorer.scrollToItem(it, QAbstractItemView.ScrollHint.EnsureVisible)
                break

    def _all_known_docks(self) -> list[QDockWidget]:
        docks = []
        for name in (
            "explorer_dock",
            "system_log_dock",   # also stands in for the merged console_dock
            "status_log_dock",
            "layers_dock",
            "header_dock",
            "log_dock",
            "window_shelf",
            "resource_monitor_dock",
            "icon_table_dock",
        ):
            d = getattr(self, name, None)
            if isinstance(d, QDockWidget):
                docks.append(d)

        out = []
        seen = set()
        for d in docks:
            if id(d) not in seen:
                seen.add(id(d))
                out.append(d)
        return out

    def _populate_view_panels_menu(self):
        """Rebuild 'View Panels' with all current dock widgets (ordered nicely)."""
        menu = self._ensure_view_panels_menu()
        menu.clear()
        self._view_panels_actions = {}

        # Collect every QDockWidget that exists right now
        docks = self._all_known_docks()

        # Friendly ordering for common ones; others follow alphabetically.
        order_hint = {
            self.tr("Explorer"): 10,
            self.tr("System Log"): 20,     # in the merged Console / Status panel's place
            self.tr("Header Viewer"): 30,
            self.tr("Layers"): 40,
            self.tr("Function Icon Table"): 45,
            self.tr("Window Shelf"): 50,
            self.tr("System Monitor"): 55,
            self.tr("Command Search"): 60,
            self.tr("Stacking Log"): 80,   # status_log_dock
        }
        
        # The resource monitor is a normal utility dock now, so it is registered
        # through the standard dock loop below (it's listed in _all_known_docks).
        # Keep act_toggle_monitor pointing at its toggle for any legacy callers.
        rmd = getattr(self, "resource_monitor_dock", None)
        self.act_toggle_monitor = rmd.toggleViewAction() if rmd is not None else None

        def key_fn(d: QDockWidget):
            t = d.windowTitle()
            return (order_hint.get(t, 1000), t.lower())

        for dock in sorted(docks, key=key_fn):
            self._register_dock_in_view_menu(dock)
        # System Monitor is included in the loop above, like every other dock.

    def _add_doc_to_explorer(self, doc):
        base = self._normalize_base_doc(doc)

        # de-dupe by identity on base
        for i in range(self.explorer.topLevelItemCount()):
            it = self.explorer.topLevelItem(i)
            if it.data(0, Qt.ItemDataRole.UserRole) is base:
                self._refresh_explorer_row(it, base)
                return

        it = QTreeWidgetItem()
        it.setData(0, Qt.ItemDataRole.UserRole, base)

        # Make name editable; other columns read-only
        it.setFlags(it.flags() | Qt.ItemFlag.ItemIsEditable | Qt.ItemFlag.ItemIsSelectable | Qt.ItemFlag.ItemIsEnabled)

        self._refresh_explorer_row(it, base)

        fp = (base.metadata or {}).get("file_path")
        if fp:
            it.setToolTip(0, fp)

        self.explorer.addTopLevelItem(it)

        # keep row label in sync with edits/resizes/renames
        try:
            base.changed.connect(lambda *_, d=base: self._update_explorer_item_for_doc(d))
        except Exception:
            pass


    def _remove_doc_from_explorer(self, doc):
        base = self._normalize_base_doc(doc)
        for i in range(self.explorer.topLevelItemCount()):
            it = self.explorer.topLevelItem(i)
            d = it.data(0, Qt.ItemDataRole.UserRole)
            if d is doc or d is base:
                self.explorer.takeTopLevelItem(i)
                break


    def _update_explorer_item_for_doc(self, doc):
        for i in range(self.explorer.topLevelItemCount()):
            it = self.explorer.topLevelItem(i)
            if it.data(0, Qt.ItemDataRole.UserRole) is doc:
                self._refresh_explorer_row(it, doc)
                return

    def _refresh_explorer_row(self, item, doc):
        # Column 0: display name (NO glyph decorations)
        name = _strip_ui_decorations(doc.display_name() or "Untitled")

        name_no_ext, _ext = os.path.splitext(name)
        if name_no_ext:
            name = name_no_ext

        item.setText(0, name)

        # Column 1: dims
        dims = ""
        try:
            import numpy as np
            arr = getattr(doc, "image", None)
            if isinstance(arr, np.ndarray) and arr.size:
                h, w = arr.shape[:2]
                c = arr.shape[2] if arr.ndim == 3 else 1
                dims = f"{h}×{w}×{c}"
        except Exception:
            pass
        item.setText(1, dims)

        # Column 2: type/bit-depth (whatever you have available)
        md = (doc.metadata or {})
        bit = md.get("bit_depth") or md.get("dtype") or ""
        kind = md.get("format") or md.get("doc_type") or ""
        t = " / ".join([s for s in (str(kind), str(bit)) if s and s != "None"])
        item.setText(2, t)

    def _on_explorer_item_changed(self, item, col: int):
        if col != 0:
            return

        doc = item.data(0, Qt.ItemDataRole.UserRole)
        if doc is None:
            return

        new_name = (item.text(0) or "").strip()
        if not new_name:
            # revert to current doc name
            self._refresh_explorer_row(item, doc)
            return

        # Avoid infinite loops: only apply if changed
        cur = _strip_ui_decorations(doc.display_name() or "Untitled")
        cur_no_ext, _ = os.path.splitext(cur)
        cur = cur_no_ext or cur
        if new_name == cur:
            return

        try:
            doc.metadata["display_name"] = new_name
        except Exception:
            # if metadata missing or immutable, revert
            self._refresh_explorer_row(item, doc)
            return

        try:
            doc.changed.emit()
        except Exception:
            pass

    def _on_explorer_context_menu(self, pos):
        it = self.explorer.itemAt(pos)
        if it is None:
            return
        doc = it.data(0, Qt.ItemDataRole.UserRole)
        if doc is None:
            return

        menu = QMenu(self.explorer)
        a_rename = menu.addAction(self.tr("Rename Document…"))
        a_close  = menu.addAction(self.tr("Close Document"))
        menu.addSeparator()
        a_copy_path = menu.addAction(self.tr("Copy File Path"))
        a_reveal = menu.addAction(self.tr("Reveal in File Manager"))
        menu.addSeparator()
        a_send_shelf = menu.addAction(self.tr("Send View to Shelf"))  # acts on active view for this doc

        act = menu.exec(self.explorer.viewport().mapToGlobal(pos))
        if act == a_rename:
            # Start inline editing
            self.explorer.editItem(it, 0)

        elif act == a_close:
            # close only if no other subwindows show it: you already do that in _on_view_about_to_close,
            # but Explorer close is explicit; just close all views of this doc then docman.close_document.
            try:
                self._close_all_views_for_doc(doc)
            except Exception:
                pass

        elif act == a_copy_path:
            fp = (doc.metadata or {}).get("file_path", "")
            if fp:
                QGuiApplication.clipboard().setText(fp)

        elif act == a_reveal:
            fp = (doc.metadata or {}).get("file_path", "")
            if fp:
                self._reveal_in_file_manager(fp)

        elif act == a_send_shelf:
            sw = self._find_subwindow_for_doc(doc)
            if sw and hasattr(sw.widget(), "_send_to_shelf"):
                try:
                    sw.widget()._send_to_shelf()
                except Exception:
                    pass

    def _close_all_views_for_doc(self, doc):
        base = self._normalize_base_doc(doc)
        subs = list(self.mdi.subWindowList())
        for sw in subs:
            w = sw.widget()
            if getattr(w, "base_document", None) is base:
                try:
                    # NEW: make sure the shelf cannot keep a stale reference
                    if hasattr(self, "window_shelf") and self.window_shelf:
                        self.window_shelf.remove_for_subwindow(sw)
                except Exception:
                    pass

                try:
                    sw.close()
                except Exception:
                    pass

        try:
            self.docman.close_document(base)
        except Exception:
            pass

    def _reveal_in_file_manager(self, path: str):
        import sys, os, subprocess
        try:
            if sys.platform.startswith("win"):
                subprocess.Popen(["explorer", "/select,", os.path.normpath(path)])
            elif sys.platform == "darwin":
                subprocess.Popen(["open", "-R", path])
            else:
                # best-effort on Linux
                subprocess.Popen(["xdg-open", os.path.dirname(path)])
        except Exception:
            pass

    def _explorer_apply_filter(self, text: str):
        t = (text or "").strip().lower()
        for i in range(self.explorer.topLevelItemCount()):
            it = self.explorer.topLevelItem(i)
            name = (it.text(0) or "").lower()
            fp = (it.toolTip(0) or "").lower()
            hide = bool(t) and (t not in name) and (t not in fp)
            it.setHidden(hide)

    def _move_dock_to_host(self, dock: QDockWidget, area=Qt.DockWidgetArea.LeftDockWidgetArea):
        if dock is None:
            return

        host = self._ensure_dock_host()

        try:
            self.removeDockWidget(dock)
        except Exception:
            pass

        try:
            old_win = self._dock_owner(dock)
            if isinstance(old_win, QMainWindow) and old_win is not self and old_win is not host:
                old_win.removeDockWidget(dock)
            elif isinstance(old_win, QMainWindow) and old_win is host:
                old_win.removeDockWidget(dock)
        except Exception:
            pass

        host.addDockWidget(area, dock)
        dock.show()
        host.show()
        host.raise_()
        host.activateWindow()

    def _move_dock_to_main(self, dock: QDockWidget, area=Qt.DockWidgetArea.LeftDockWidgetArea):
        if dock is None:
            return

        try:
            old_win = self._dock_owner(dock)
            if isinstance(old_win, QMainWindow) and old_win is not self:
                old_win.removeDockWidget(dock)
        except Exception:
            pass

        self.addDockWidget(area, dock)
        dock.show()
        self.raise_()
        self.activateWindow()

    @staticmethod
    def _dock_owner(dock: QDockWidget):
        """The window a panel belongs to, docked in it or floating off it (a
        floating panel's window() is the panel itself)."""
        parent = dock.parent()
        return parent if isinstance(parent, QMainWindow) else dock.window()

    def _dock_is_in_host(self, dock: QDockWidget) -> bool:
        host = getattr(self, "dock_host", None)
        if dock is None or host is None:
            return False
        try:
            return self._dock_owner(dock) is host
        except Exception:
            return False

    def _move_icon_table_to_host(self, to_host: bool):
        """The Function Icon Table's own button: into the secondary window, or
        back. The other panels stay where they are."""
        dock = getattr(self, "icon_table_dock", None)
        if dock is None:
            return
        if to_host:
            self._move_dock_to_host(dock, Qt.DockWidgetArea.LeftDockWidgetArea)
        else:
            self._move_dock_to_main(dock, Qt.DockWidgetArea.RightDockWidgetArea)
            host = getattr(self, "dock_host", None)
            if host is not None and not any(self._dock_is_in_host(d) for d in self._all_known_docks()):
                host.close()           # that was its last panel
                self.dock_host = None
        dock.setFloating(False)
        dock.panel.sync_host_button()

    def _send_default_docks_to_host(self):
        host = self._ensure_dock_host()

        # Save the current main window dock layout BEFORE moving docks out
        # so we can restore it if the user returns panels to main
        try:
            s = self.settings
            k = self._mw_key()
            s.setValue(f"{k}/pre_host_dock_state", self.saveState())
            s.sync()
        except Exception:
            pass

        mapping = [
            (getattr(self, "explorer_dock", None), Qt.DockWidgetArea.LeftDockWidgetArea),
            (getattr(self, "layers_dock", None), Qt.DockWidgetArea.RightDockWidgetArea),
            (getattr(self, "header_dock", None), Qt.DockWidgetArea.RightDockWidgetArea),
            (getattr(self, "system_log_dock", None), Qt.DockWidgetArea.BottomDockWidgetArea),
            (getattr(self, "status_log_dock", None), Qt.DockWidgetArea.BottomDockWidgetArea),
            (getattr(self, "log_dock", None), Qt.DockWidgetArea.BottomDockWidgetArea),
            (getattr(self, "resource_monitor_dock", None), Qt.DockWidgetArea.RightDockWidgetArea),
        ]

        # Only when it is in use: moving a panel also opens it
        table = getattr(self, "icon_table_dock", None)
        if isinstance(table, QDockWidget) and not table.isHidden():
            mapping.append((table, Qt.DockWidgetArea.LeftDockWidgetArea))

        for dock, area in mapping:
            if isinstance(dock, QDockWidget):
                self._move_dock_to_host(dock, area)

        try:
            if getattr(self, "header_dock", None) and getattr(self, "layers_dock", None):
                host.splitDockWidget(self.header_dock, self.layers_dock, Qt.Orientation.Vertical)
        except Exception:
            pass

    def _show_dock_host(self):
        host = self._ensure_dock_host()
        # If minimized, restore it properly
        if host.isMinimized():
            host.setWindowState(
                host.windowState() & ~Qt.WindowState.WindowMinimized
                | Qt.WindowState.WindowActive
            )
        host.show()
        host.raise_()
        host.activateWindow()

    def save_dock_host_state(self):
        host = getattr(self, "dock_host", None)
        s = self.settings
        k = self._mw_key()

        # Check if any docks are actually in the host right now
        in_host = []
        if host is not None:
            for dock in self._all_known_docks():
                if self._dock_is_in_host(dock):
                    in_host.append(dock.objectName())

        if not in_host:
            # No docks in host — mark as inactive so we don't restore it next launch
            s.setValue(f"{k}/dock_host/active", False)
            s.sync()
            return

        # Docks are in host — save everything
        try:
            s.setValue(f"{k}/dock_host/active", True)
            s.setValue(f"{k}/dock_host/geometry", host.saveGeometry())
            s.setValue(f"{k}/dock_host/state", host.saveState())
        except Exception:
            pass

        s.setValue(f"{k}/dock_host/docks", in_host)
        s.sync()

    def restore_dock_host_state(self):
        s = self.settings
        k = self._mw_key()

        was_active = s.value(f"{k}/dock_host/active", False, type=bool)
        if not was_active:
            return

        in_host = s.value(f"{k}/dock_host/docks", [], type=list)
        if not in_host:
            return

        name_map = {d.objectName(): d for d in self._all_known_docks()}
        # a Console / Status panel kept in the second window: the System Log
        # (it was merged in) goes there instead
        if "ConsoleDock" in in_host and "SystemLogDock" not in in_host:
            sld = getattr(self, "system_log_dock", None)
            if isinstance(sld, QDockWidget):
                name_map["ConsoleDock"] = sld
        host = self._ensure_dock_host()
        host.hide()

        for name in in_host:
            dock = name_map.get(name)
            if dock is not None:
                self._move_dock_to_host(dock)

        geom = s.value(f"{k}/dock_host/geometry", None)
        if geom is not None and len(geom) > 0:
            try:
                host.restoreGeometry(geom)
            except Exception:
                pass

        # Show first, then restoreState — Qt needs window visible for layout
        host.show()

        state = s.value(f"{k}/dock_host/state", None)
        if state is not None and len(state) > 0:
            self._restoring_layout = True    # see restoreState
            try:
                host.restoreState(state)
            except Exception:
                pass
            finally:
                self._restoring_layout = False

    def _return_all_host_docks_to_main(self):
        default_areas = {
            "ExplorerDock": Qt.DockWidgetArea.LeftDockWidgetArea,
            "SystemLogDock": Qt.DockWidgetArea.BottomDockWidgetArea,
            "StatusLogDock": Qt.DockWidgetArea.RightDockWidgetArea,
            "LayersDock": Qt.DockWidgetArea.RightDockWidgetArea,
            "HeaderViewerDock": Qt.DockWidgetArea.RightDockWidgetArea,
            "LogDock": Qt.DockWidgetArea.BottomDockWidgetArea,
            "ResourceMonitorDock": Qt.DockWidgetArea.RightDockWidgetArea,
        }

        for dock in self._all_known_docks():
            if self._dock_is_in_host(dock):
                area = default_areas.get(dock.objectName(), Qt.DockWidgetArea.LeftDockWidgetArea)
                self._move_dock_to_main(dock, area)

        try:
            if getattr(self, "header_dock", None) and getattr(self, "layers_dock", None):
                self.splitDockWidget(self.header_dock, self.layers_dock, Qt.Orientation.Vertical)
        except Exception:
            pass

        # Restore the main window dock layout from before panels were sent to host
        try:
            s = self.settings
            k = self._mw_key()
            pre_state = s.value(f"{k}/pre_host_dock_state", None)
            if pre_state is not None and len(pre_state) > 0:
                self.restoreState(pre_state)
            # Used up: a later return, of a panel sent on its own, must not
            # bring this layout back
            s.remove(f"{k}/pre_host_dock_state")
        except Exception:
            pass

        # Close the secondary dock host — it's empty now
        try:
            host = getattr(self, "dock_host", None)
            if host is not None:
                host.hide()
                host.close()
                self.dock_host = None
        except Exception:
            pass