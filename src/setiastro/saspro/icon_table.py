# src/setiastro/saspro/icon_table.py
"""
Icon Table — PixInsight-style categorised shortcut panel.

A panel (dock) that lets the user organise process icons into named,
collapsible categories.  Every icon in the table:
  - Opens its tool (with any attached preset) on a single click.
  - Can be dragged to a view / canvas / anywhere the existing MIME_CMD
    consumers accept.  Dropping on the MDI creates a canvas shortcut;
    dropping directly on an image applies headlessly — same as the
    toolbar buttons do today.
  - Has a right-click menu: Run, Edit Preset…, Rename…, Copy to Canvas,
    Move to Category…, Remove from Table.

Adding items:
  - The "+ Add Item" button below any category opens a searchable menu of
    every registered command; picking one appends it to that category.
  - Dragging a toolbar button (which emits MIME_CMD or MIME_ACTION) onto
    a category also adds it there.
  - Desktop shortcuts and function / view bundle chips come in whole, by a
    drag or by their "Move to Icon Table" menu item (to a "Chips"
    category): name, preset, and for a bundle the bundle itself. A bundle
    item opens its bundle on a click and takes the same drops as its chip.

Reordering / moving:
  - Drag an item within its category to reorder.
  - Drag it onto another category's header (or body) to move it.

Categories:
  - "+ Add Category" button at the bottom of the window creates a new one.
  - The × at the right of a category header deletes it (it asks first when
    the category has icons).
  - Right-click a category header for Rename / Delete / Move Up / Move
    Down / Collapse.

Persistence:
  - Serialised as JSON under QSettings key `icon_table/v1`.
  - Whether the panel is open: `icon_table/visible` (see IconTableDock). Its
    place is part of the main window's saved layout, like any panel's.

The main window owns one IconTableDock (`icon_table_dock`), made by
DockMixin._init_icon_table_dock; `_icon_table` is the IconTablePanel in it.
"""
from __future__ import annotations
import json
from typing import Optional, List, Dict, Any

from PyQt6.QtCore import (
    Qt, QSize, QMimeData, QPoint, QRect, QSettings, QCoreApplication, QTimer, QEvent,
)
from PyQt6.QtGui import (
    QAction, QIcon, QPixmap, QDrag, QDragEnterEvent, QDropEvent,
    QMouseEvent, QContextMenuEvent,
)
from PyQt6.QtWidgets import (
    QDockWidget, QWidget, QLabel, QVBoxLayout, QHBoxLayout, QToolButton,
    QMenu, QMessageBox, QInputDialog, QPushButton, QScrollArea, QFrame,
    QSizePolicy, QLayout, QStyle, QLineEdit, QGridLayout,
)
from setiastro.saspro.widgets.action_prompt import Action, ask_action

# Reuse the same MIME vocabulary the toolbar / canvas already speak.
try:
    from setiastro.saspro.dnd_mime import MIME_CMD, MIME_ACTION
except Exception:
    # Fallback strings if that module isn't importable in dev — must match
    # the actual mime types shortcuts.py uses at runtime for drop-target
    # interop.
    MIME_CMD = "application/x-saspro-cmd"
    MIME_ACTION = "application/x-saspro-action"

# --- QSettings namespace --------------------------------------------------
_QS_KEY = "icon_table/v1"
_DEFAULT_ICON_PX = 32


# =========================================================================
# Flow layout — reflows child widgets on resize (classic Qt example)
# =========================================================================
class _FlowLayout(QLayout):
    def __init__(self, parent=None, margin=6, h_spacing=6, v_spacing=6):
        super().__init__(parent)
        if parent is not None:
            self.setContentsMargins(margin, margin, margin, margin)
        self._h = h_spacing
        self._v = v_spacing
        self._items: list = []

    def __del__(self):
        while self._items:
            self._items.pop()

    def addItem(self, item):
        self._items.append(item)

    def count(self):
        return len(self._items)

    def itemAt(self, idx):
        if 0 <= idx < len(self._items):
            return self._items[idx]
        return None

    def takeAt(self, idx):
        if 0 <= idx < len(self._items):
            return self._items.pop(idx)
        return None

    def expandingDirections(self):
        return Qt.Orientation(0)

    def hasHeightForWidth(self):
        return True

    def heightForWidth(self, width: int) -> int:
        return self._do_layout(QRect(0, 0, width, 0), test_only=True)

    def setGeometry(self, rect: QRect):
        super().setGeometry(rect)
        self._do_layout(rect, test_only=False)

    def sizeHint(self):
        # The natural size for a flow layout depends on the target width,
        # which we don't know here.  Report the widest single item as the
        # width hint and let heightForWidth() drive the actual height.
        w = 0
        h = 0
        for item in self._items:
            hint = item.sizeHint()
            w = max(w, hint.width())
            h = max(h, hint.height())
        m = self.contentsMargins()
        # At minimum, give parent a size that fits one row.  The real height
        # comes from heightForWidth() once the parent has been given a width.
        return QSize(w + m.left() + m.right(), h + m.top() + m.bottom())

    def minimumSize(self):
        size = QSize()
        for item in self._items:
            size = size.expandedTo(item.minimumSize())
        m = self.contentsMargins()
        size += QSize(m.left() + m.right(), m.top() + m.bottom())
        return size

    def _do_layout(self, rect: QRect, test_only: bool) -> int:
        m = self.contentsMargins()
        eff = rect.adjusted(+m.left(), +m.top(), -m.right(), -m.bottom())
        x = eff.x()
        y = eff.y()
        line_h = 0
        for item in self._items:
            w = item.widget()
            # Use isHidden() (True only when setHidden(True) was called
            # explicitly) rather than `not isVisible()`.  A freshly added
            # widget hasn't been through its first showEvent yet, so
            # isVisible() would return False and we'd skip positioning it
            # — leaving it at (0, 0), overlapping earlier icons.
            if w is not None and w.isHidden():
                continue
            # An item wider than the whole row gets the row, not more
            hint = item.sizeHint()
            hint.setWidth(min(hint.width(), max(eff.width(), item.minimumSize().width())))
            next_x = x + hint.width() + self._h
            if next_x - self._h > eff.right() and line_h > 0:
                x = eff.x()
                y = y + line_h + self._v
                next_x = x + hint.width() + self._h
                line_h = 0
            if not test_only:
                item.setGeometry(QRect(QPoint(x, y), hint))
            x = next_x
            line_h = max(line_h, hint.height())
        return y + line_h - rect.y() + m.bottom()


# =========================================================================
# A single icon in the table
# =========================================================================
class _TableIcon(QToolButton):
    """Icon+text button that lives inside a category body.

    Left-drag  → moves the item within/between categories or drops on the
                 canvas / a view (using MIME_CMD so it works with the
                 existing ShortcutCanvas handler).
    Click        → opens the tool (with its preset if any); a double-click
                   still opens it only once.
    Right-click  → context menu (Run / Edit Preset / Move / etc).
    """
    _CELL_W = 74            # narrowest cell; a longer name makes it wider
    _CELL_H = 74            # visual height (icon + 1 line of text)
    _LABEL_PAD = 16         # cell width beyond the text (button margins)

    def __init__(self, panel: "IconTablePanel", command_id: str,
                 preset: dict | None, label: str,
                 icon: QIcon, parent: QWidget, bundle: dict | None = None):
        super().__init__(parent)
        self._panel = panel
        self.command_id = command_id
        self._preset: dict | None = dict(preset) if preset else None
        self._label = label
        # A function or view bundle this item stands for, like its chip on the
        # workspace: {"kind": "function_bundle", "name": ...} or
        # {"kind": "view_bundle", "uuid": ...}. None for a tool or script.
        self._bundle: dict | None = dict(bundle) if bundle else None
        self.setIcon(icon)
        self.setIconSize(QSize(_DEFAULT_ICON_PX, _DEFAULT_ICON_PX))
        self.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextUnderIcon)
        self.setAutoRaise(True)
        # As wide as the full name, like the chips on the workspace; the flow
        # layout may give less, down to _CELL_W, in a panel narrower than that.
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.customContextMenuRequested.connect(self._context_menu)
        # A bundle takes the same drops as its chip
        self.setAcceptDrops(self._bundle is not None)
        # Full label goes in the tooltip; visible text is elided to fit.
        self.setToolTip(self._tooltip())
        self._apply_label_text()
        self._press_pos: QPoint | None = None

    def kind(self) -> str:
        """'function_bundle', 'view_bundle', or 'command' (a tool or script)."""
        return (self._bundle or {}).get("kind") or "command"

    def bundle(self) -> dict | None:
        return dict(self._bundle) if self._bundle else None

    def _tooltip(self) -> str:
        kind = self.kind()
        if kind == "function_bundle":
            return self.tr(
                "{0}\n"
                "• Click: open this function bundle\n"
                "• Drag onto an image: run the bundle on that image\n"
                "• Drag onto the empty workspace: put the bundle's chip there\n"
                "• Drop a tool or shortcut on it: add it to the bundle\n"
                "• Right-click: rename, move or remove").format(self._label)
        if kind == "view_bundle":
            return self.tr(
                "{0}\n"
                "• Click: open this view bundle\n"
                "• Drop a tool or shortcut on it: run it on every image in the bundle\n"
                "• Drop an image or files on it: add them to the bundle\n"
                "• Drag onto the empty workspace: put the bundle's chip there\n"
                "• Right-click: rename, move or remove").format(self._label)
        return self.tr(
            "{0}\n"
            "• Click: open the tool, with its preset if it has one\n"
            "• Drag onto an image: apply it straight away, without opening the tool\n"
            "• Drag onto the empty workspace: make a desktop shortcut\n"
            "• Right-click: rename, edit the preset, move or remove").format(self._label)

    def _apply_label_text(self):
        """Show the full name, or as much as fits when the panel is narrower
        than the name (QToolButton doesn't clip its own text)."""
        # (2 px back: horizontalAdvance rounds, elidedText doesn't)
        room = self.width() - self._LABEL_PAD + 2 if self.testAttribute(
            Qt.WidgetAttribute.WA_Resized) else self.sizeHint().width()
        text = self.fontMetrics().elidedText(
            self._label, Qt.TextElideMode.ElideRight, room)
        text = text.replace("&", "&&")      # shown as typed, not as a mnemonic
        if text != self.text():
            self.setText(text)

    def _label_changed(self):
        self.updateGeometry()               # the cell follows the name
        self._apply_label_text()

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        self._apply_label_text()

    def changeEvent(self, ev):
        super().changeEvent(ev)
        if ev.type() in (QEvent.Type.FontChange, QEvent.Type.StyleChange):
            self._label_changed()

    def sizeHint(self) -> QSize:
        # From the name, never from the text shown, which may be shortened.
        fm = self.fontMetrics()
        return QSize(max(self._CELL_W, fm.horizontalAdvance(self._label) + self._LABEL_PAD),
                     max(self._CELL_H, _DEFAULT_ICON_PX + fm.height() + 20))

    def minimumSizeHint(self) -> QSize:
        return QSize(self._CELL_W, self.sizeHint().height())

    # ---- preset access ------------------------------------------------
    def preset(self) -> dict | None:
        return dict(self._preset) if self._preset else None

    def set_preset(self, preset: dict | None):
        self._preset = dict(preset) if preset else None
        self._panel.save()

    def label(self) -> str:
        return self._label

    def set_label(self, label: str):
        self._label = label
        self._label_changed()
        # Keep the full name available in the tooltip
        self.setToolTip(self._tooltip())
        self._panel.save()

    def set_bundle(self, bundle: dict | None):
        self._bundle = dict(bundle) if bundle else None
        self.setToolTip(self._tooltip())
        self._panel.save()

    # ---- interactions -------------------------------------------------
    def mouseDoubleClickEvent(self, ev: QMouseEvent):
        # Single-click activation runs from mouseReleaseEvent below.
        # QAbstractButton's default double-click routes back through
        # mousePressEvent, which would re-capture _press_pos and trigger
        # a SECOND _run() on the trailing release. Accept the event here
        # to swallow it cleanly — the first release of a double-click
        # sequence already ran the tool once, that's enough.
        ev.accept()

    def mousePressEvent(self, ev: QMouseEvent):
        if ev.button() == Qt.MouseButton.LeftButton:
            self._press_pos = ev.position().toPoint()
        super().mousePressEvent(ev)

    def mouseMoveEvent(self, ev: QMouseEvent):
        if not (ev.buttons() & Qt.MouseButton.LeftButton) or self._press_pos is None:
            return super().mouseMoveEvent(ev)
        d = (ev.position().toPoint() - self._press_pos).manhattanLength()
        if d < QApplication_startDragDistance():
            return
        self._start_drag()
        self._press_pos = None

    def mouseReleaseEvent(self, ev: QMouseEvent):
        # Left-click without a drag → single-click activates the tool.
        # `_press_pos` was captured in mousePressEvent and cleared by
        # mouseMoveEvent the moment a drag actually started, so a
        # non-None value on release means the press-release cycle never
        # crossed the drag-start threshold. That's a genuine click.
        if (ev.button() == Qt.MouseButton.LeftButton
                and self._press_pos is not None):
            self._press_pos = None
            self._run()
            ev.accept()
            return
        self._press_pos = None
        super().mouseReleaseEvent(ev)

    # ---- drag ---------------------------------------------------------
    def drag_payload(self) -> dict:
        """What a drag carries, the same as the chip's: a function bundle
        brings its current steps, so an image it lands on runs them."""
        kind = self.kind()
        if kind == "function_bundle":
            name = self._bundle.get("name", "")
            steps = []
            try:
                from setiastro.saspro.function_bundle import (
                    function_bundle_panel, function_bundle_index)
                fpanel = function_bundle_panel(self._panel.main_window)
                steps = fpanel.steps_for_index(function_bundle_index(fpanel, name))
            except Exception:
                pass
            return {"command_id": "function_bundle", "steps": steps,
                    "inherit_target": True, "bundle_name": name, "name": self._label}
        if kind == "view_bundle":
            return {"command_id": "bundle", "steps": [],
                    "bundle_uuid": self._bundle.get("uuid", ""), "name": self._label}
        payload = {"command_id": self.command_id, "preset": self._preset or {}}
        if self._label:
            payload["name"] = self._label
        return payload

    def _start_drag(self):
        md = QMimeData()
        # Full command payload — ShortcutCanvas + view drop handlers speak this.
        # No MIME_ACTION: with it the workspace made a bare shortcut and lost
        # the preset and the name; MIME_CMD alone keeps both (the toolbar reads
        # MIME_CMD first anyway).
        md.setData(MIME_CMD, json.dumps(self.drag_payload()).encode("utf-8"))
        # Internal marker so drop-targets INSIDE the table can distinguish
        # a table-originated drag (for reorder/move) from an external drag
        md.setData(_INTRA_TABLE_MIME, self._panel._uid_for(self).encode("utf-8"))

        drag = QDrag(self)
        drag.setMimeData(md)
        pm = self.icon().pixmap(_DEFAULT_ICON_PX, _DEFAULT_ICON_PX)
        if pm.isNull():
            pm = QPixmap(_DEFAULT_ICON_PX, _DEFAULT_ICON_PX)
            pm.fill(Qt.GlobalColor.darkGray)
        drag.setPixmap(pm)
        drag.setHotSpot(pm.rect().center())
        drag.exec(Qt.DropAction.CopyAction | Qt.DropAction.MoveAction)

    # ---- context menu -------------------------------------------------
    def _context_menu(self, pos: QPoint):
        m = QMenu(self)
        if self._bundle is not None:
            m.addAction(self.tr("Open Bundle"), self._run)
            m.addSeparator()
        else:
            m.addAction(self.tr("Run"), self._run)
            m.addSeparator()
            m.addAction(self.tr("Edit Preset…"), self._edit_preset)
            if self._preset:
                m.addAction(self.tr("Clear Preset"), lambda: self.set_preset(None))
        m.addAction(self.tr("Rename…"), self._rename)
        m.addSeparator()
        m.addAction(self.tr("Copy to Canvas"), self._copy_to_canvas)
        move_m = m.addMenu(self.tr("Move to Category"))
        cats = self._panel.categories()
        my_cat = self._panel.category_of(self)
        for c in cats:
            act = move_m.addAction(c.name())
            act.setEnabled(c is not my_cat)
            act.triggered.connect(lambda _=False, target=c: self._panel.move_icon(self, target))
        m.addSeparator()
        m.addAction(self.tr("Remove from Table"), self._delete)
        m.exec(self.mapToGlobal(pos))

    # ---- actions ------------------------------------------------------
    def _run(self):
        if self._bundle is not None:
            self._open_bundle()
            return
        mgr = self._panel.manager
        if mgr is None:
            return
        if self._preset:
            try:
                mgr.trigger_with_preset(self.command_id, self._preset)
                return
            except Exception:
                pass
        mgr.trigger(self.command_id)

    def _edit_preset(self):
        """Open the same preset editor the canvas shortcuts use, if any."""
        try:
            from setiastro.saspro.shortcuts import _open_preset_editor_for_command
        except Exception:
            _open_preset_editor_for_command = None
        if _open_preset_editor_for_command is None:
            QMessageBox.information(self, self.tr("Edit Preset"),
                                    self.tr("No preset editor available for this command."))
            return
        try:
            new_preset = _open_preset_editor_for_command(
                self._panel, self.command_id, self._preset or {}
            )
        except Exception as e:
            QMessageBox.warning(self, self.tr("Edit Preset"), self.tr("Editor failed:\n{0}").format(e))
            return
        if new_preset is not None:
            self.set_preset(new_preset)

    def _rename(self):
        new_name, ok = QInputDialog.getText(
            self, self.tr("Rename Icon"), self.tr("Label:"), text=self._label,
        )
        if ok and new_name.strip():
            self.set_label(new_name.strip())

    # ---- bundles ------------------------------------------------------
    def _bundle_window(self):
        """The bundle's window (made hidden if needed) and whether the
        bundle is still there: (window, index or uuid) or (window, None)."""
        mw = self._panel.main_window
        kind = self.kind()
        if kind == "function_bundle":
            from setiastro.saspro.function_bundle import (
                function_bundle_panel, function_bundle_index)
            win = function_bundle_panel(mw)
            i = function_bundle_index(win, self._bundle.get("name", ""))
            return win, (i if i >= 0 else None)
        from setiastro.saspro.view_bundle import view_bundle_panel
        win = view_bundle_panel(mw)
        u = self._bundle.get("uuid", "")
        return win, (u if win._get_bundle(u) else None)

    def _say_bundle_missing(self):
        if self.kind() == "function_bundle":
            msg = self.tr("The function bundle “{0}” was not found. It may have been "
                          "renamed or deleted in the Function Bundles window.")
            name = self._bundle.get("name", "")
        else:
            msg = self.tr("The view bundle “{0}” was not found. It may have been "
                          "deleted in the View Bundles window.")
            name = self._label
        QMessageBox.information(self, self._label, msg.format(name))

    def _open_bundle(self):
        """Click: open the bundle's window on this bundle (the chip opens it
        on a double-click)."""
        try:
            win, key = self._bundle_window()
        except Exception as e:
            QMessageBox.warning(self, self._label, self.tr("Failed:\n{0}").format(e))
            return
        if key is None:
            self._say_bundle_missing()
            return
        if self.kind() == "function_bundle":
            win.list.setCurrentRow(key)
        else:
            win.select_uuid(key)
        win.showNormal()
        win.raise_()
        win.activateWindow()

    def _drop_target(self, md):
        """(window, key) when a drop with md would go into this bundle, else None."""
        if self._bundle is None or md.hasFormat(_INTRA_TABLE_MIME):
            return None          # moving items around the table: the body takes it
        try:
            win, key = self._bundle_window()
        except Exception:
            return None
        if key is None:
            return None
        if self.kind() == "function_bundle":
            from setiastro.saspro.function_bundle import function_bundle_accepts
            ok = function_bundle_accepts(md)
        else:
            from setiastro.saspro.view_bundle import view_bundle_accepts
            ok = view_bundle_accepts(win, md)
        return (win, key) if ok else None

    def dragEnterEvent(self, ev: QDragEnterEvent):
        if self._drop_target(ev.mimeData()) is not None:
            ev.acceptProposedAction()
        else:
            ev.ignore()      # passes on to the category body

    def dragMoveEvent(self, ev):
        if self._drop_target(ev.mimeData()) is not None:
            ev.acceptProposedAction()
        else:
            ev.ignore()

    def dropEvent(self, ev: QDropEvent):
        md = ev.mimeData()
        tgt = self._drop_target(md)
        if tgt is None:
            ev.ignore()
            return
        win, key = tgt
        if self.kind() == "function_bundle":
            from setiastro.saspro.function_bundle import drop_on_function_bundle
            ok = drop_on_function_bundle(win, key, md)
        else:
            from setiastro.saspro.view_bundle import drop_on_view_bundle
            ok = drop_on_view_bundle(win, key, md, self)
        if ok:
            ev.acceptProposedAction()
        else:
            ev.ignore()

    def _copy_to_canvas(self):
        if self._bundle is not None:
            # the bundle's own chip, as the Compress button makes it
            try:
                mw = self._panel.main_window
                if self.kind() == "function_bundle":
                    from setiastro.saspro.function_bundle import place_function_bundle_chip
                    ok = place_function_bundle_chip(mw, self._bundle.get("name", ""))
                else:
                    from setiastro.saspro.view_bundle import place_view_bundle_chip
                    ok = place_view_bundle_chip(mw, self._bundle.get("uuid", ""))
            except Exception as e:
                QMessageBox.warning(self, self.tr("Copy to Canvas"), self.tr("Failed:\n{0}").format(e))
                return
            if not ok:
                self._say_bundle_missing()
            return
        mgr = self._panel.manager
        if mgr is None:
            return
        try:
            # near the top-left of what is on screen, so the user sees it
            sid = mgr.add_shortcut(self.command_id, mgr.to_canvas(QPoint(40, 40)), label=self._label)
            if self._preset:
                # Attach preset to the newly created canvas shortcut, using the
                # same mechanism the drag-and-drop payload path uses. By the
                # sid add_shortcut returns: it nudges a chip off an occupied
                # spot, so matching on the requested position missed it.
                w = mgr.widgets.get(sid) if sid else None
                if w is not None:
                    try:
                        w._save_preset(self._preset)
                    except Exception:
                        pass
                mgr.save_shortcuts()
        except Exception as e:
            QMessageBox.warning(self, self.tr("Copy to Canvas"), self.tr("Failed:\n{0}").format(e))

    def _delete(self):
        self._panel.remove_icon(self)


def QApplication_startDragDistance() -> int:
    """Lazy import to avoid a top-level QApplication import for this constant."""
    from PyQt6.QtWidgets import QApplication
    return QApplication.startDragDistance()


# Marker mime for intra-table drags (holds the icon's runtime uid so the
# panel can identify which item is being moved).
_INTRA_TABLE_MIME = "application/x-saspro-icon-table-item"


# =========================================================================
# Category header + body (collapsible group)
# =========================================================================
class _CategoryHeader(QLabel):
    """Clickable centered label; toggles the body's visibility."""
    def __init__(self, panel: "IconTablePanel", cat: "_Category", parent=None):
        super().__init__(parent)
        self._panel = panel
        self._cat = cat
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setContentsMargins(6, 4, 6, 4)
        self.setStyleSheet(
            "QLabel {"
            "  background-color: rgba(90,110,150,140);"
            "  color: #eaf1ff;"
            "  font-weight: bold;"
            "  border-radius: 3px;"
            "  padding: 4px 2px;"
            "}"
            "QLabel:hover { background-color: rgba(110,135,180,170); }"
        )
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setAcceptDrops(True)
        # A long name must not set the panel's narrowest width
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.setToolTip(self.tr(
            "Click to fold or unfold this category. Right-click to rename, move or delete it. "
            "Drop a toolbar button here to add it, or an icon from the table to move it here."))

        self._btn_delete = QToolButton(self)
        self._btn_delete.setText("×")
        self._btn_delete.setFixedSize(20, 18)
        self._btn_delete.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._btn_delete.setAccessibleName(self.tr("Delete Category"))
        self._btn_delete.setToolTip(self.tr(
            "Delete this category. If it has icons, you are asked first."))
        self._btn_delete.setStyleSheet(
            "QToolButton { border: none; background: transparent; color: #c3d0ea;"
            "  font-weight: bold; font-size: 15px; padding: 0px; }"
            "QToolButton:hover { background: #b8433f; color: white; border-radius: 3px; }"
        )
        # Later, not in the click itself: deleting rebuilds the table, and
        # this button goes with it.
        self._btn_delete.clicked.connect(lambda: QTimer.singleShot(0, self._delete))
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 4, 0)
        row.addStretch(1)
        row.addWidget(self._btn_delete)
        self.refresh_text()

    def refresh_text(self):
        arrow = "" if self._cat.expanded else "  ▸"
        self.setText(f"{self._cat.name()}{arrow}")

    def mousePressEvent(self, ev: QMouseEvent):
        if ev.button() == Qt.MouseButton.LeftButton:
            self._cat.set_expanded(not self._cat.expanded)
            self.refresh_text()
            ev.accept()
            return
        super().mousePressEvent(ev)

    def contextMenuEvent(self, ev: QContextMenuEvent):
        m = QMenu(self)
        m.addAction(self.tr("Rename…"), self._rename)
        m.addSeparator()
        m.addAction(self.tr("Move Up"), lambda: self._panel.move_category(self._cat, -1))
        m.addAction(self.tr("Move Down"), lambda: self._panel.move_category(self._cat, +1))
        m.addSeparator()
        m.addAction(
            self.tr("Collapse") if self._cat.expanded else self.tr("Expand"),
            lambda: (self._cat.set_expanded(not self._cat.expanded), self.refresh_text()),
        )
        m.addSeparator()
        m.addAction(self.tr("Delete Category"), self._delete)
        m.exec(ev.globalPos())

    def _rename(self):
        new_name, ok = QInputDialog.getText(
            self, self.tr("Rename Category"), self.tr("Name:"),
            text=self._cat.name(),
        )
        if ok and new_name.strip():
            self._cat.set_name(new_name.strip())
            self.refresh_text()

    def _delete(self):
        n = len(self._cat._icons)
        if n > 0:
            ret = ask_action(
                self, self.tr("Delete Category"),
                (self.tr("Delete “{0}” and its icon?") if n == 1 else
                 self.tr("Delete “{0}” and its {1} icons?")).format(self._cat.name(), n), [
                    Action("delete", self.tr("Delete Category"), "risky",
                           self.tr("Removes the category and its icons and presets. "
                                   "There is no undo.")),
                ], icon="question", cancel_label=self.tr("Keep It"),
            )
            if ret != "delete":
                return
        self._panel.delete_category(self._cat)

    # ---- drop-on-header: move item into this category ----------------
    def dragEnterEvent(self, ev: QDragEnterEvent):
        if ev.mimeData().hasFormat(MIME_CMD) or ev.mimeData().hasFormat(MIME_ACTION):
            ev.acceptProposedAction()
        else:
            ev.ignore()

    def dropEvent(self, ev: QDropEvent):
        self._panel._handle_drop_on_category(self._cat, ev)


class _CategoryBody(QFrame):
    """The area beneath a category header that hosts the icons."""
    def __init__(self, panel: "IconTablePanel", cat: "_Category", parent=None):
        super().__init__(parent)
        self._panel = panel
        self._cat = cat
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setAcceptDrops(True)
        self._flow = _FlowLayout(self, margin=6, h_spacing=6, v_spacing=6)
        self.setLayout(self._flow)
        # CRITICAL: without a height-for-width size policy, the surrounding
        # QVBoxLayout ignores heightForWidth() and gives us a 0-tall slot —
        # every icon then lands at (0,0) on top of each other.
        sp = QSizePolicy(QSizePolicy.Policy.Expanding,
                        QSizePolicy.Policy.Minimum)
        sp.setHeightForWidth(True)
        self.setSizePolicy(sp)
        # Reserve at least one icon row so a freshly created (empty)
        # category still has a visible drop target.
        self.setMinimumHeight(_DEFAULT_ICON_PX + 24)

    def hasHeightForWidth(self) -> bool:
        return True

    def heightForWidth(self, w: int) -> int:
        # Forward to the flow layout so the parent QVBoxLayout can size us
        # correctly for the current width.
        return self._flow.heightForWidth(w)

    def add_icon_widget(self, icon: _TableIcon):
        self._flow.addWidget(icon)
        # Force an immediate show so the first _do_layout pass positions
        # it correctly.  Without this, the widget's first showEvent may
        # not fire until AFTER the layout pass that added it, leaving it
        # at its default (0, 0) position on top of the first icon.
        icon.show()
        # New icon → recompute our size hint so the parent QVBoxLayout
        # gives us more vertical space if needed.
        self.updateGeometry()

    def remove_icon_widget(self, icon: _TableIcon):
        # QLayout.removeWidget only unparents from the layout; explicit hide
        # + setParent(None) is required to actually detach.
        self._flow.removeWidget(icon)
        icon.setParent(None)
        self.updateGeometry()

    # ---- drop-on-body: same handling as header (append to this cat) --
    def dragEnterEvent(self, ev: QDragEnterEvent):
        if ev.mimeData().hasFormat(MIME_CMD) or ev.mimeData().hasFormat(MIME_ACTION):
            ev.acceptProposedAction()
        else:
            ev.ignore()

    def dragMoveEvent(self, ev):
        if ev.mimeData().hasFormat(MIME_CMD) or ev.mimeData().hasFormat(MIME_ACTION):
            ev.acceptProposedAction()

    def dropEvent(self, ev: QDropEvent):
        # Pass the drop position so the handler can compute an insertion
        # index for intra-table reorders. Widget-local coords — icon
        # geometries live in the same frame.
        self._panel._handle_drop_on_category(self._cat, ev, at_pos=ev.position().toPoint())


# =========================================================================
# Category — data + widget owner
# =========================================================================
class _Category:
    def __init__(self, panel: "IconTablePanel", name: str, expanded: bool = True):
        self._panel = panel
        self._name = name
        self.expanded = expanded
        self._icons: list[_TableIcon] = []
        self._header: _CategoryHeader | None = None
        self._body: _CategoryBody | None = None
        self._add_btn: QToolButton | None = None
        self._container: QWidget | None = None

    # ---- data ----
    def name(self) -> str:
        return self._name

    def set_name(self, s: str):
        self._name = s
        if self._header is not None:
            self._header.refresh_text()
        self._panel.save()

    def set_expanded(self, on: bool):
        self.expanded = bool(on)
        if self._body is not None:
            self._body.setVisible(self.expanded)
        if self._add_btn is not None:
            self._add_btn.setVisible(self.expanded)
        self._panel.save()

    def icons(self) -> list[_TableIcon]:
        return list(self._icons)

    def build_widget(self, parent: QWidget) -> QWidget:
        self._container = QWidget(parent)
        v = QVBoxLayout(self._container)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(2)

        self._header = _CategoryHeader(self._panel, self, self._container)
        v.addWidget(self._header)

        self._body = _CategoryBody(self._panel, self, self._container)
        v.addWidget(self._body)

        # Per-category "add" button — appears at the end of the body
        self._add_btn = QToolButton(self._container)
        self._add_btn.setText(QCoreApplication.translate("IconTablePanel", "+ Add item"))
        self._add_btn.setToolTip(QCoreApplication.translate(
            "IconTablePanel",
            "Pick a tool from a list to add to this category. You can also drag a toolbar button onto it."))
        self._add_btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        self._add_btn.setStyleSheet("QToolButton { color: #8fb8ff; padding: 2px 6px; }")
        self._add_btn.clicked.connect(lambda: self._panel._prompt_add_item(self))
        v.addWidget(self._add_btn, 0, Qt.AlignmentFlag.AlignLeft)

        # Re-attach existing icons if this is a rebuild
        for ic in self._icons:
            self._body.add_icon_widget(ic)

        self._body.setVisible(self.expanded)
        self._add_btn.setVisible(self.expanded)
        return self._container

    def append_icon(self, icon: _TableIcon):
        self._icons.append(icon)
        if self._body is not None:
            self._body.add_icon_widget(icon)

    def remove_icon(self, icon: _TableIcon):
        if icon in self._icons:
            self._icons.remove(icon)
        if self._body is not None:
            self._body.remove_icon_widget(icon)

    def insert_icon(self, icon: _TableIcon, index: int):
        index = max(0, min(index, len(self._icons)))
        self._icons.insert(index, icon)
        # We rebuild the body to respect ordering; QLayout doesn't have a
        # cheap insertAt for flow layouts.
        if self._body is not None:
            # Detach all, re-add in order.
            for ic in self._icons:
                self._body._flow.removeWidget(ic)
            for ic in self._icons:
                self._body.add_icon_widget(ic)


# =========================================================================
# The panel itself
# =========================================================================
class IconTablePanel(QWidget):
    """The categorised process icons: the contents of IconTableDock.

    Constructed with a reference to the running ShortcutManager so it can
    look up icons + trigger commands without needing to reach through the
    main window.
    """
    def __init__(self, main_window, manager, parent=None):
        super().__init__(parent)
        self.main_window = main_window
        self.manager = manager
        self.setAcceptDrops(True)

        self._categories: list[_Category] = []
        # Runtime uid → _TableIcon, for identifying intra-table drags
        self._uid_map: dict[str, _TableIcon] = {}
        self._next_uid = 0

        self._build_ui()
        if not self._load_from_settings():
            self._install_defaults()
        self._rebuild()

    def sizeHint(self) -> QSize:
        return QSize(340, 600)

    # -----------------------------------------------------------------
    # Public API — used by the icons/headers/callers
    # -----------------------------------------------------------------
    def categories(self) -> list[_Category]:
        return list(self._categories)

    def category_of(self, icon: _TableIcon) -> _Category | None:
        for c in self._categories:
            if icon in c._icons:
                return c
        return None

    def save(self):
        """Persist the current state to QSettings."""
        try:
            s = QSettings()
            s.setValue(_QS_KEY, json.dumps(self._to_json()))
            s.sync()
        except Exception:
            pass

    def _uid_for(self, icon: _TableIcon) -> str:
        """Return the runtime uid registered for this icon (assigned at
        creation time in _make_icon)."""
        for uid, w in self._uid_map.items():
            if w is icon:
                return uid
        return ""

    # -----------------------------------------------------------------
    # UI construction
    # -----------------------------------------------------------------
    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(4, 4, 4, 4)
        root.setSpacing(4)

        self._empty_hint = QLabel(self.tr(
            "No categories yet. Click “+ Add Category”, or drop a toolbar button, "
            "a desktop shortcut or a bundle chip here."))
        self._empty_hint.setWordWrap(True)
        self._empty_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._empty_hint.setContentsMargins(12, 16, 12, 8)
        self._empty_hint.hide()
        root.addWidget(self._empty_hint)

        # Scrollable body — categories stack vertically
        self._scroll = QScrollArea(self)
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._scroll_inner = QWidget()
        self._scroll_layout = QVBoxLayout(self._scroll_inner)
        self._scroll_layout.setContentsMargins(2, 2, 2, 2)
        self._scroll_layout.setSpacing(4)
        self._scroll_layout.addStretch(1)  # trailing stretch pushes everything up
        self._scroll.setWidget(self._scroll_inner)
        root.addWidget(self._scroll, 1)

        # Bottom row: [+ Add Category] [Load ▾] [Save…] [Clear] [Move to …],
        # wrapped when the panel is docked narrow
        btn_row = _FlowLayout(None, h_spacing=4, v_spacing=4)
        btn_row.setContentsMargins(0, 0, 0, 0)
        self.btn_add_cat = QPushButton(self.tr("+ Add Category"))
        self.btn_add_cat.setToolTip(self.tr("Add a new, empty category at the bottom of the table."))
        self.btn_add_cat.clicked.connect(self._on_add_category)
        btn_row.addWidget(self.btn_add_cat)

        self.btn_load = QToolButton()
        self.btn_load.setText(self.tr("Load ▾"))
        self.btn_load.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        self.btn_load.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.btn_load.setToolTip(self.tr(
            "Load a saved icon table.  The menu also lets you delete saved\n"
            "tables you no longer need."
        ))
        self.btn_load.clicked.connect(self._show_load_menu)
        btn_row.addWidget(self.btn_load)

        self.btn_save = QPushButton(self.tr("Save…"))
        self.btn_save.setToolTip(self.tr(
            "Save the current table layout under a name so you can restore it\n"
            "later.  Existing names are offered as an autocomplete when saving."
        ))
        self.btn_save.clicked.connect(self._on_save_table)
        btn_row.addWidget(self.btn_save)

        self.btn_clear = QPushButton(self.tr("Clear"))
        self.btn_clear.setToolTip(self.tr(
            "Remove all categories and icons from the current table.\n"
            "This does not delete any saved tables."
        ))
        self.btn_clear.clicked.connect(self._on_clear_table)
        btn_row.addWidget(self.btn_clear)

        self.btn_host = QPushButton()
        self.btn_host.clicked.connect(self._toggle_host)
        btn_row.addWidget(self.btn_host)
        self.sync_host_button()
        root.addLayout(btn_row)

    def _in_second_window(self) -> bool:
        mw = self.main_window
        fn = getattr(mw, "_dock_is_in_host", None)
        return bool(fn(getattr(mw, "icon_table_dock", None))) if callable(fn) else False

    def sync_host_button(self):
        if self._in_second_window():
            self.btn_host.setText(self.tr("Move to Main Window"))
            self.btn_host.setToolTip(self.tr("Put this panel back in the main window."))
        else:
            self.btn_host.setText(self.tr("Move to Secondary Window"))
            self.btn_host.setToolTip(self.tr(
                "Put this panel in the Secondary Panel Window, for example on another "
                "screen (View → Open Secondary Panel Window)."))

    def _toggle_host(self):
        self.main_window._move_icon_table_to_host(not self._in_second_window())

    def _rebuild(self):
        """Re-render every category from scratch."""
        # Remove existing category widgets (keep the trailing stretch)
        while self._scroll_layout.count() > 1:
            item = self._scroll_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.setParent(None)
                w.deleteLater()

        # Rebuild — this constructs fresh header/body widgets AND
        # re-parents the existing _TableIcon widgets into the new bodies.
        for cat in self._categories:
            container = cat.build_widget(self._scroll_inner)
            # Insert BEFORE the trailing stretch (index count-1)
            self._scroll_layout.insertWidget(self._scroll_layout.count() - 1, container)
        self._empty_hint.setVisible(not self._categories)

    # -----------------------------------------------------------------
    # Defaults — installed only when no persisted layout exists yet (a table
    # whose categories were all deleted stays empty)
    # -----------------------------------------------------------------
    def _install_defaults(self):
        """Seed with a sensible starter set of categories (empty)."""
        for name in ("Calibration", "Preprocessing", "Linear",
                     "Stretching", "Non-Linear", "Utilities"):
            self._categories.append(_Category(self, name, expanded=True))

    # -----------------------------------------------------------------
    # JSON persistence
    # -----------------------------------------------------------------
    def _to_json(self) -> dict:
        cats = []
        for c in self._categories:
            items = []
            for ic in c._icons:
                item = {
                    "command_id": ic.command_id,
                    "label": ic.label(),
                    "preset": ic.preset(),
                }
                if ic.bundle():
                    item["bundle"] = ic.bundle()
                items.append(item)
            cats.append({
                "name": c.name(),
                "expanded": bool(c.expanded),
                "items": items,
            })
        return {"categories": cats}

    def _load_from_settings(self) -> bool:
        """True when a saved table was read, even one with no categories."""
        try:
            s = QSettings()
            raw = s.value(_QS_KEY, "", type=str) or ""
            if not raw:
                return False
            data = json.loads(raw)
        except Exception:
            return False
        try:
            for cd in data["categories"]:
                cat = _Category(self, str(cd.get("name", "Untitled")),
                                expanded=bool(cd.get("expanded", True)))
                for item in cd.get("items", []):
                    cat._icons.extend(self._icons_from_item(item))
                self._categories.append(cat)
        except Exception:
            # If persisted state is corrupt, start clean
            self._categories = []
            return False
        return True

    def _icons_from_item(self, item: dict) -> list[_TableIcon]:
        """The icon(s) for one saved item. Items saved before chips were
        understood hold a chip's whole payload as text in command_id
        ("{'command_id': 'function_bundle', ...}"): those are read back as
        the steps or bundle they carried."""
        cid = item.get("command_id", "")
        if isinstance(cid, str) and cid.startswith("{"):
            try:
                import ast
                payload = ast.literal_eval(cid)
            except Exception:
                payload = None
            specs = self._specs_from_payload(payload) if isinstance(payload, dict) else []
        else:
            cid = str(cid or "")
            if not cid:
                return []
            bundle = item.get("bundle") if isinstance(item.get("bundle"), dict) else None
            specs = [(cid, item.get("preset") or None,
                      str(item.get("label", "") or ""), bundle)]
        icons = []
        for cid, preset, label, bundle in specs:
            icon = self._make_icon(cid, preset, label, bundle)
            if icon is not None:
                icons.append(icon)
        return icons

    @staticmethod
    def _specs_from_payload(payload) -> list[tuple]:
        """(command_id, preset, label, bundle) for each item a dropped payload
        makes: a tool or script keeps its preset and name; a named function
        bundle or a view bundle becomes one bundle item; a History selection
        (steps, no bundle) becomes one item per step."""
        p = payload
        if isinstance(p, dict) and isinstance(p.get("command_id"), dict):
            p = p["command_id"]          # a chip's {'command_id': {payload}} wrapping
        if not isinstance(p, dict):
            return []
        cid = p.get("command_id") or p.get("cid")
        if not isinstance(cid, str) or not cid:
            return []
        name = str(p.get("name") or "").strip()
        if cid == "function_bundle":
            bname = str(p.get("bundle_name") or "").strip()
            if bname:
                return [(cid, None, name or bname,
                         {"kind": "function_bundle", "name": bname})]
            specs = []
            for st in p.get("steps") or []:
                if isinstance(st, dict) and st.get("command_id") != "function_bundle":
                    specs.extend(IconTablePanel._specs_from_payload(st))
            return specs
        if cid == "bundle":
            u = str(p.get("bundle_uuid") or "").strip()
            if not u:
                return []
            return [(cid, None, name, {"kind": "view_bundle", "uuid": u})]
        preset = p.get("preset") if isinstance(p.get("preset"), dict) else None
        return [(cid, preset or None, name, None)]

    # -----------------------------------------------------------------
    # Icon construction — asks the ShortcutManager for the QAction/icon
    # -----------------------------------------------------------------
    def _make_icon(self, command_id: str, preset: dict | None,
                   label: str | None, bundle: dict | None = None) -> _TableIcon | None:
        mgr = self.manager
        if mgr is None:
            return None
        act = mgr.registry.get(command_id)
        if bundle:
            # a bundle shows the Function / View Bundles icon and its own name
            try:
                from setiastro.saspro.resources import functionbundles_path, viewbundles_path
                ico = QIcon(functionbundles_path if bundle.get("kind") == "function_bundle"
                            else viewbundles_path)
            except Exception:
                ico = QIcon()
            lbl = (label or bundle.get("name")
                   or self._view_bundle_name(bundle.get("uuid")) or command_id).strip() or command_id
        elif act is None:
            # Registration might come later; still create a stub so the user's
            # layout isn't silently dropped. Uses a blank icon + command_id
            # as label.
            ico = QIcon()
            lbl = label or command_id
        else:
            try:
                ico = mgr._icon_for_command(command_id, act)
            except Exception:
                ico = act.icon() if act is not None else QIcon()
            lbl = (label or (act.text() or command_id)).strip() or command_id
        icon_w = _TableIcon(self, command_id, preset, lbl, ico, self._scroll_inner,
                            bundle=bundle)
        # register a uid so intra-table drags can identify this widget
        self._next_uid += 1
        uid = f"it_{self._next_uid}"
        self._uid_map[uid] = icon_w
        return icon_w

    # -----------------------------------------------------------------
    # Save / load / clear whole tables
    # -----------------------------------------------------------------
    _SAVED_KEY_PREFIX = "icon_table/saved/"    # value = JSON blob (same schema as _to_json)
    _SAVED_INDEX_KEY  = "icon_table/saved_names"   # ordered list of saved-table names

    def _load_saved_index(self) -> list[str]:
        """Return the ordered list of saved-table names."""
        try:
            s = QSettings()
            raw = s.value(self._SAVED_INDEX_KEY, "", type=str) or ""
            if not raw:
                return []
            names = json.loads(raw)
            return [str(n) for n in names if isinstance(n, str)]
        except Exception:
            return []

    def _write_saved_index(self, names: list[str]):
        try:
            s = QSettings()
            s.setValue(self._SAVED_INDEX_KEY, json.dumps(names))
            s.sync()
        except Exception:
            pass

    def _on_save_table(self):
        """Save the current layout under a user-supplied name."""
        existing = self._load_saved_index()
        # QInputDialog doesn't have autocomplete out of the box, but the
        # existing names appear in the Load menu so users can see them.
        default = ""
        name, ok = QInputDialog.getText(
            self, self.tr("Save Table"),
            self.tr("Name for this table:") + (
                "\n\n" + self.tr("Existing: ") + ", ".join(existing) if existing else ""
            ),
            text=default,
        )
        if not ok:
            return
        name = name.strip()
        if not name:
            return

        # Confirm overwrite
        if name in existing:
            ret = ask_action(
                self, self.tr("Overwrite Table"),
                self.tr("“{0}” already exists.  Overwrite it?").format(name), [
                    Action("rename", self.tr("Save Under Another Name"), "recommended",
                           self.tr("Asks for a name again; “{0}” stays as it is.").format(name)),
                    Action("overwrite", self.tr("Overwrite"), "risky",
                           self.tr("Replaces the saved “{0}” with this layout. There is "
                                   "no undo.").format(name)),
                ], icon="question",
            )
            if ret == "rename":
                self._on_save_table()
                return
            if ret != "overwrite":
                return

        # Write blob + update index
        try:
            s = QSettings()
            s.setValue(f"{self._SAVED_KEY_PREFIX}{name}", json.dumps(self._to_json()))
            if name not in existing:
                existing.append(name)
                # Keep the index sorted for a predictable menu order
                existing.sort(key=str.lower)
                self._write_saved_index(existing)
            s.sync()
        except Exception as e:
            QMessageBox.warning(self, self.tr("Save Table"),
                                self.tr("Save failed:\n{0}").format(e))
            return

        # Bookkeeping
        try:
            if hasattr(self.main_window, "_log"):
                self.main_window._log(f"Icon Table: saved “{name}”")
        except Exception:
            pass

    def _show_load_menu(self):
        """Popup the list of saved tables — pick one to replace the current
        layout, or use the Manage submenu to delete."""
        names = self._load_saved_index()
        m = QMenu(self)

        if not names:
            act = m.addAction(self.tr("(no saved tables yet)"))
            act.setEnabled(False)
        else:
            for name in names:
                act = m.addAction(name)
                act.triggered.connect(lambda _=False, n=name: self._load_table(n))
            m.addSeparator()
            del_m = m.addMenu(self.tr("Delete saved table"))
            for name in names:
                dact = del_m.addAction(name)
                dact.triggered.connect(lambda _=False, n=name: self._delete_saved_table(n))

        gp = self.btn_load.mapToGlobal(self.btn_load.rect().bottomLeft())
        m.exec(gp)

    def _load_table(self, name: str):
        """Replace the current layout with the saved table `name`."""
        try:
            s = QSettings()
            raw = s.value(f"{self._SAVED_KEY_PREFIX}{name}", "", type=str) or ""
            if not raw:
                QMessageBox.warning(self, self.tr("Load Table"),
                                    self.tr("“{0}” could not be found.").format(name))
                return
            data = json.loads(raw)
        except Exception as e:
            QMessageBox.warning(self, self.tr("Load Table"),
                                self.tr("Load failed:\n{0}").format(e))
            return

        # Loading replaces the current layout, which lives nowhere else unless
        # it was saved: ask first when it has icons to lose.
        if any(c._icons for c in self._categories):
            if ask_action(
                self, self.tr("Load Table"),
                self.tr("Load “{0}”? It replaces the current table. To keep the current "
                        "one, cancel and save it first with Save….").format(name), [
                    Action("replace", self.tr("Replace Current Table"), "risky",
                           self.tr("Shows “{0}” instead of the current categories and icons. "
                                   "Saved tables are not affected.").format(name)),
                ], icon="question",
            ) != "replace":
                return

        # Wipe current state (widgets + uid map) — but don't touch saved
        # blobs.  This mirrors _load_from_settings but works from the
        # already-parsed dict.
        self._wipe_current_state()
        try:
            for cd in data.get("categories", []):
                cat = _Category(self, str(cd.get("name", "Untitled")),
                                expanded=bool(cd.get("expanded", True)))
                for item in cd.get("items", []):
                    cat._icons.extend(self._icons_from_item(item))
                self._categories.append(cat)
        except Exception as e:
            QMessageBox.warning(self, self.tr("Load Table"),
                                self.tr("Layout parse failed:\n{0}").format(e))
            self._categories = []
        self._rebuild()
        self.save()   # persist the newly-loaded layout as "current"

        try:
            if hasattr(self.main_window, "_log"):
                self.main_window._log(f"Icon Table: loaded “{name}”")
        except Exception:
            pass

    def _delete_saved_table(self, name: str):
        ret = ask_action(
            self, self.tr("Delete Saved Table"),
            self.tr("Delete the saved table “{0}”?  This cannot be undone.").format(name), [
                Action("delete", self.tr("Delete Table"), "risky",
                       self.tr("Removes the saved table. This can't be undone.")),
            ], icon="question", cancel_label=self.tr("Keep It"),
        )
        if ret != "delete":
            return
        try:
            s = QSettings()
            s.remove(f"{self._SAVED_KEY_PREFIX}{name}")
            names = [n for n in self._load_saved_index() if n != name]
            self._write_saved_index(names)
            s.sync()
        except Exception as e:
            QMessageBox.warning(self, self.tr("Delete Saved Table"),
                                self.tr("Delete failed:\n{0}").format(e))
            return
        try:
            if hasattr(self.main_window, "_log"):
                self.main_window._log(f"Icon Table: deleted saved “{name}”")
        except Exception:
            pass

    def _on_clear_table(self):
        """Wipe all icons from every category.  Categories themselves are
        preserved — clearing is about resetting the *contents*, not the
        user's organisational structure."""
        total_icons = sum(len(c._icons) for c in self._categories)
        if total_icons == 0:
            return
        ret = ask_action(
            self, self.tr("Clear Table"),
            (self.tr(
                "Remove the icon from the current table?\n\n"
                "Categories will be kept.  Saved tables are not affected — "
                "you can restore them from Load ▾."
            ) if total_icons == 1 else self.tr(
                "Remove all {0} icons from the current table?\n\n"
                "Categories will be kept.  Saved tables are not affected — "
                "you can restore them from Load ▾."
            )).format(total_icons), [
                Action("clear", self.tr("Remove All Icons"), "risky",
                       self.tr("Empties every category. Unsaved icons and their presets "
                               "can't be brought back.")),
            ], icon="question", cancel_label=self.tr("Keep Them"),
        )
        if ret != "clear":
            return

        # Detach every icon widget but leave the categories in place.
        for cat in self._categories:
            for ic in list(cat._icons):
                for uid, w in list(self._uid_map.items()):
                    if w is ic:
                        del self._uid_map[uid]
                cat.remove_icon(ic)
                ic.setParent(None)
                ic.deleteLater()
        self._next_uid = 0
        self._uid_map.clear()
        self.save()

    def _wipe_current_state(self):
        """Detach every icon widget and drop every category — used by
        Load and Clear before installing a fresh layout."""
        for cat in self._categories:
            for ic in list(cat._icons):
                for uid, w in list(self._uid_map.items()):
                    if w is ic:
                        del self._uid_map[uid]
                ic.setParent(None)
                ic.deleteLater()
            cat._icons.clear()
        self._categories.clear()
        # Reset uid counter so numbers stay tidy across load cycles
        self._next_uid = 0
        self._uid_map.clear()

    # -----------------------------------------------------------------
    # Category management
    # -----------------------------------------------------------------
    def _on_add_category(self):
        name, ok = QInputDialog.getText(
            self, self.tr("New Category"), self.tr("Category name:"),
            text=self.tr("New Category"),
        )
        if not ok or not name.strip():
            return
        cat = _Category(self, name.strip(), expanded=True)
        self._categories.append(cat)
        self._rebuild()
        self.save()

    def delete_category(self, cat: _Category):
        # Remove icons' uid registrations first
        for ic in list(cat._icons):
            for uid, w in list(self._uid_map.items()):
                if w is ic:
                    del self._uid_map[uid]
            ic.setParent(None)
            ic.deleteLater()
        if cat in self._categories:
            self._categories.remove(cat)
        self._rebuild()
        self.save()

    def move_category(self, cat: _Category, delta: int):
        try:
            i = self._categories.index(cat)
        except ValueError:
            return
        j = i + delta
        if j < 0 or j >= len(self._categories):
            return
        self._categories[i], self._categories[j] = self._categories[j], self._categories[i]
        self._rebuild()
        self.save()

    # -----------------------------------------------------------------
    # Icon add / move / remove
    # -----------------------------------------------------------------
    def _prompt_add_item(self, cat: _Category):
        """Popup a searchable menu of every registered command."""
        mgr = self.manager
        if mgr is None:
            return
        # Build items list
        items: list[tuple[str, str, QIcon]] = []  # (label, cid, icon)
        for cid, act in mgr.registry.items():
            try:
                ico = mgr._icon_for_command(cid, act)
            except Exception:
                ico = act.icon() if act is not None else QIcon()
            lbl = (act.text() or cid).strip() or cid
            items.append((lbl, cid, ico))
        items.sort(key=lambda t: t[0].lower())

        # Simple searchable dialog: a QLineEdit + a menu-like listing.
        # For a minimal footprint we use a QMenu, and let the user just scroll.
        m = QMenu(self)
        m.setStyleSheet("QMenu { menu-scrollable: 1; }")
        m.addAction(self.tr("(pick a command to add)")).setEnabled(False)
        m.addSeparator()
        for lbl, cid, ico in items:
            act = m.addAction(ico, lbl)
            act.triggered.connect(lambda _=False, c=cid, l=lbl:
                                  self.add_item(cat, c, preset=None, label=l))
        # Show near the "+ Add item" button of that category
        anchor = cat._add_btn if cat._add_btn is not None else self
        gp = anchor.mapToGlobal(anchor.rect().bottomLeft())
        m.exec(gp)

    def add_item(self, cat: _Category, command_id: str,
                 preset: dict | None = None, label: str | None = None,
                 bundle: dict | None = None):
        icon = self._make_icon(command_id, preset, label, bundle)
        if icon is None:
            return
        cat.append_icon(icon)
        self.save()

    def add_from_payload(self, cat: _Category, payload) -> bool:
        """Add what a dragged or moved chip, shortcut, tool or History step
        carries, whole: name, preset, a function bundle by name, a view
        bundle by its id. True when at least one item went in."""
        added = False
        for cid, preset, label, bundle in self._specs_from_payload(payload):
            icon = self._make_icon(cid, preset, label or None, bundle)
            if icon is not None:
                cat.append_icon(icon)
                added = True
        if added:
            self.save()
        return added

    def _view_bundle_name(self, u) -> str:
        if not u:
            return ""
        try:
            from setiastro.saspro.view_bundle import view_bundle_panel
            b = view_bundle_panel(self.main_window)._get_bundle(u)
            return str((b or {}).get("name") or "")
        except Exception:
            return ""

    def chips_category(self) -> _Category:
        """The category chips moved from the workspace go to; made if missing."""
        names = {"Chips", self.tr("Chips")}
        for c in self._categories:
            if c.name() in names:
                return c
        cat = _Category(self, self.tr("Chips"), expanded=True)
        self._categories.append(cat)
        self._rebuild()
        self.save()
        return cat

    def rename_function_bundle(self, old: str, new: str):
        """A function bundle was renamed: its items follow it (and their
        label too, unless the user gave the item its own name)."""
        changed = False
        for c in self._categories:
            for ic in c._icons:
                b = ic.bundle()
                if b and b.get("kind") == "function_bundle" and b.get("name") == old:
                    b["name"] = new
                    ic._bundle = b
                    if ic.label() == old:
                        ic._label = new
                        ic._label_changed()
                    ic.setToolTip(ic._tooltip())
                    changed = True
        if changed:
            self.save()

    def rename_view_bundle(self, u: str, old: str, new: str):
        """A view bundle was renamed: its items take the new name unless the
        user gave the item its own name."""
        changed = False
        for c in self._categories:
            for ic in c._icons:
                b = ic.bundle()
                if b and b.get("kind") == "view_bundle" and b.get("uuid") == u \
                        and ic.label() == old:
                    ic._label = new
                    ic._label_changed()
                    ic.setToolTip(ic._tooltip())
                    changed = True
        if changed:
            self.save()

    def remove_icon(self, icon: _TableIcon):
        cat = self.category_of(icon)
        if cat is None:
            icon.setParent(None)
            icon.deleteLater()
            return
        # unregister uid
        for uid, w in list(self._uid_map.items()):
            if w is icon:
                del self._uid_map[uid]
        cat.remove_icon(icon)
        icon.setParent(None)
        icon.deleteLater()
        self.save()

    def move_icon(self, icon: _TableIcon, target: _Category, index: int | None = None):
        cur = self.category_of(icon)
        if cur is None or target is None:
            return
        if cur is target:
            # Reorder within the same category — actually move the icon
            # this time. `index` is what the caller derived from the drop
            # position (see _compute_insert_index). None still means "no
            # positional info was provided", which for a same-category
            # drag would be a no-op anyway.
            if index is None:
                return
            try:
                cur_idx = cur._icons.index(icon)
            except ValueError:
                return
            # Two no-op cases: dropping exactly at your own position, or
            # at the adjacent slot that would leave you exactly where you
            # started after the remove-then-insert dance. Skip the layout
            # rebuild and the save in those cases.
            if index == cur_idx or index == cur_idx + 1:
                return
            cur._icons.remove(icon)
            # Removing shifts positions ABOVE the source down by one, so
            # a requested target past the source needs to compensate to
            # land where the user visually dropped.
            if index > cur_idx:
                index -= 1
            cur.insert_icon(icon, index)
        else:
            cur.remove_icon(icon)
            if index is None:
                target.append_icon(icon)
            else:
                target.insert_icon(icon, index)
        self.save()

    def _compute_insert_index(self, cat: _Category, pos) -> int:
        """Return the index at which to insert an icon dropped at `pos`
        (in the category body's local coordinates).

        Finds the icon whose geometric centre is closest to `pos`, then
        decides before/after based on which side of the icon's horizontal
        midpoint the drop landed on. Handles the flow layout's multiple
        rows implicitly — closest-by-Euclidean-distance naturally picks
        the icon on the same row when there is one, and falls to the
        nearest icon on an adjacent row when the drop is between rows.

        Returns 0 for an empty category, or len(icons) if the drop is
        past the last icon."""
        icons = cat._icons
        if not icons:
            return 0
        best_i = 0
        best_d = None
        for i, ic in enumerate(icons):
            r = ic.geometry()
            cx = r.center().x()
            cy = r.center().y()
            d = (pos.x() - cx) ** 2 + (pos.y() - cy) ** 2
            if best_d is None or d < best_d:
                best_d = d
                best_i = i
        r = icons[best_i].geometry()
        return best_i if pos.x() < r.center().x() else best_i + 1

    # -----------------------------------------------------------------
    # Panel-level drop (external drops go to the last category)
    # -----------------------------------------------------------------
    def dragEnterEvent(self, ev: QDragEnterEvent):
        md = ev.mimeData()
        if md.hasFormat(MIME_CMD) or md.hasFormat(MIME_ACTION):
            ev.acceptProposedAction()

    def dropEvent(self, ev: QDropEvent):
        # Drop landing on empty space in the panel — append to last cat
        if not self._categories:
            self._categories.append(_Category(self, self.tr("Uncategorised"), expanded=True))
            self._rebuild()
        self._handle_drop_on_category(self._categories[-1], ev)

    def _handle_drop_on_category(self, cat: _Category, ev: QDropEvent, at_pos=None):
        md = ev.mimeData()

        # 1) Intra-table drag (reorder or move between categories).
        # If a drop position was passed (body drop), turn it into an
        # insertion index — that's what actually enables drag-reorder
        # within a group. Header drops and panel-empty-space drops pass
        # at_pos=None and keep the old append-to-category behaviour.
        if md.hasFormat(_INTRA_TABLE_MIME):
            uid = bytes(md.data(_INTRA_TABLE_MIME)).decode("utf-8", "ignore")
            src_icon = self._uid_map.get(uid)
            if src_icon is not None:
                insert_index = None
                if at_pos is not None:
                    insert_index = self._compute_insert_index(cat, at_pos)
                self.move_icon(src_icon, cat, index=insert_index)
                ev.acceptProposedAction()
                return

        # 2) External MIME_CMD (full payload): a tool, a desktop shortcut or a
        #    bundle chip, kept whole (name, preset, the bundle it stands for)
        if md.hasFormat(MIME_CMD):
            try:
                payload = json.loads(bytes(md.data(MIME_CMD)).decode("utf-8"))
                if self.add_from_payload(cat, payload):
                    ev.acceptProposedAction()
                    return
            except Exception:
                pass

        # 3) External MIME_ACTION (bare command_id)
        if md.hasFormat(MIME_ACTION):
            cid = bytes(md.data(MIME_ACTION)).decode("utf-8", "ignore").strip()
            if cid:
                self.add_item(cat, cid)
                ev.acceptProposedAction()
                return


def move_chip_to_icon_table(chip: QWidget, payload: dict) -> bool:
    """Put a workspace chip (a desktop shortcut or a function / view bundle
    chip, described by its drag payload) into the Function Icon Table's
    "Chips" category, opening the table. True when it went in; the caller
    then takes the chip off the workspace."""
    mw = chip
    while mw is not None and not callable(getattr(mw, "_open_icon_table", None)):
        mw = mw.parent()
    if mw is None:
        return False
    try:
        mw._open_icon_table()
        panel = getattr(mw, "_icon_table", None)
        if panel is None:
            return False
        return panel.add_from_payload(panel.chips_category(), payload)
    except Exception:
        return False


# =========================================================================
# The panel SASpro docks
# =========================================================================
class IconTableDock(QDockWidget):
    """The Function Icon Table as a SASpro panel: it docks on any edge, floats,
    has a button on the edge rail and an entry in View > View Panels, and can
    live in the Secondary Panel Window.

    Its place is in the main window's saved layout. Whether it is open is also
    kept in `icon_table/visible`, written as it changes: when SASpro quits
    through QApplication.quit() (the in-app updaters, the macOS Dock), Windows
    closes a floating panel BEFORE the main window (measured 2026-12-11), so
    the layout saved then has it closed. A crash keeps the right value too.
    """
    VISIBLE_KEY = "icon_table/visible"
    # From when it was a window of its own; read once, for its first place
    OLD_GEOMETRY_KEY = "icon_table/geometry"

    def __init__(self, main_window, manager):
        super().__init__(QCoreApplication.translate("IconTablePanel", "Function Icon Table"),
                         main_window)
        self.setObjectName("IconTableDock")     # in saved layouts: never rename
        self._main = main_window
        self.panel = IconTablePanel(main_window, manager, self)
        self.setWidget(self.panel)
        self.setAllowedAreas(Qt.DockWidgetArea.AllDockWidgetAreas)
        try:
            from setiastro.saspro.resources import get_icon_path
            self.setWindowIcon(QIcon(get_icon_path("icontable")))
        except Exception:
            pass
        # On the next event-loop turn: a quit closes this panel first and only
        # then the main window, which sets _shutting_down within the same call.
        self._state_timer = QTimer(self)
        self._state_timer.setSingleShot(True)
        self._state_timer.setInterval(0)
        self._state_timer.timeout.connect(self._save_open_state)

    def showEvent(self, ev):
        super().showEvent(ev)
        self.panel.sync_host_button()
        self._state_timer.start()

    def hideEvent(self, ev):
        super().hideEvent(ev)
        self._state_timer.start()

    def _save_open_state(self):
        if getattr(self._main, "_shutting_down", False):
            return
        # isHidden(), not isVisible(): a panel behind another's tab, or in a
        # closed or minimized window, is still open
        QSettings().setValue(self.VISIBLE_KEY, not self.isHidden())

    def restore_open_state(self, known: bool):
        """After a saved layout was restored. `known`: that layout has this
        panel in it. One saved before the table was a panel doesn't: the table
        then floats where its own window was."""
        s = QSettings()
        geo = s.value(self.OLD_GEOMETRY_KEY, None)
        if not known and geo is not None and len(geo) > 0:
            self.setFloating(True)
            self.restoreGeometry(geo)
            self.setWindowState(Qt.WindowState.WindowNoState)
        if s.contains(self.VISIBLE_KEY):
            self.setVisible(s.value(self.VISIBLE_KEY, False, type=bool))
