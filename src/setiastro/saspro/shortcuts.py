# saspro/shortcuts.py
from __future__ import annotations
import json
import time
from dataclasses import dataclass
from typing import Dict, Optional
import uuid
import numpy as np

from PyQt6.QtCore import (Qt, QPoint, QRect, QMimeData, QSettings, QByteArray,
                          QDataStream, QIODevice, QEvent, QSize, QTimer,
                          QCoreApplication, QT_TRANSLATE_NOOP)
from PyQt6.QtGui import (QAction, QDrag, QIcon, QMouseEvent, QPixmap, QKeyEvent, QKeyEvent, QCursor, QKeySequence)
from PyQt6.QtWidgets import (QToolBar, QWidget, QToolButton, QMenu, QApplication, QVBoxLayout, QHBoxLayout, QComboBox, QGroupBox, QGridLayout, QDoubleSpinBox, QSpinBox,
                             QInputDialog, QMessageBox, QDialog, QSlider,
    QFormLayout, QDialogButtonBox, QDoubleSpinBox, QCheckBox, QLabel, QRubberBand, QRadioButton, QPlainTextEdit, QTabWidget, QLineEdit, QPushButton, QFileDialog)

from PyQt6.QtWidgets import QMdiArea, QMdiSubWindow
# _LinearFitPresetDialog loaded on demand (see line ~334)



try:
    from PyQt6 import sip
except Exception:
    sip = None
    
from setiastro.saspro.dnd_mime import (MIME_VIEWSTATE, MIME_CMD, MIME_MASK,
                                       MIME_ACTION, MIME_SHORTCUT_MOVE)

from pathlib import Path
import os  # ← NEW
from setiastro.saspro.shortcut_registry import declare_key, declare_gesture
from setiastro.saspro.file_utils import is_appledouble


def _tr(text: str) -> str:
    return QCoreApplication.translate("Shortcuts", text)


def _tr_ctx(context: str, text: str) -> str:
    """Translate display text from another module's QT_TRANSLATE_NOOP table
    (fx_module EFFECTS, syqon_studio STUDIO_MODELS, survey_gradient
    _AVAILABILITY) in that module's own context."""
    return QCoreApplication.translate(context, text) if text else text


def _label_tips(root: QWidget) -> None:
    """Give each label the tooltip of the control it names, so hovering
    either one explains it: a QFormLayout row's label, a QGridLayout cell's
    left neighbour, a QBoxLayout item's predecessor. Labels that already
    have a tooltip, and controls without one, are left alone."""
    from PyQt6.QtWidgets import QBoxLayout, QLayout

    def _tip_of(item, nested: bool = False) -> str:
        # nested: a form row's field may be a row layout; take its first control
        if item is None:
            return ""
        w = item.widget()
        if w is None and nested and item.layout() is not None:
            sub = item.layout()
            w = next((sub.itemAt(i).widget() for i in range(sub.count())
                      if sub.itemAt(i).widget() is not None
                      and not isinstance(sub.itemAt(i).widget(), QLabel)), None)
        if w is None or isinstance(w, QLabel):
            return ""
        return w.toolTip()

    def _give(item, tip: str) -> None:
        lab = item.widget() if item is not None else None
        if tip and isinstance(lab, QLabel) and not lab.toolTip():
            lab.setToolTip(tip)

    for lay in root.findChildren(QLayout):
        try:
            if isinstance(lay, QFormLayout):
                for r in range(lay.rowCount()):
                    _give(lay.itemAt(r, QFormLayout.ItemRole.LabelRole),
                          _tip_of(lay.itemAt(r, QFormLayout.ItemRole.FieldRole), nested=True))
            elif isinstance(lay, QGridLayout):
                for r in range(lay.rowCount()):
                    for c in range(lay.columnCount() - 1):
                        _give(lay.itemAtPosition(r, c), _tip_of(lay.itemAtPosition(r, c + 1)))
            elif isinstance(lay, QBoxLayout):
                for i in range(lay.count() - 1):
                    _give(lay.itemAt(i), _tip_of(lay.itemAt(i + 1)))
        except Exception:
            pass


# Cheat sheet. Keys: ShortcutCanvas.keyPressEvent. Toolbar drags:
# DraggableToolBar.eventFilter -> _start_unified_drag_for_button (no modifier
# needed; the drop target decides what happens). Canvas: ShortcutButton handlers.
declare_key("Delete", QT_TRANSLATE_NOOP("CheatSheet", "Delete the selected desktop shortcuts"), QT_TRANSLATE_NOOP("CheatSheet", "Desktop shortcuts"))
declare_key("Backspace", QT_TRANSLATE_NOOP("CheatSheet", "Delete the selected desktop shortcuts"), QT_TRANSLATE_NOOP("CheatSheet", "Desktop shortcuts"))
declare_key("Ctrl+A", QT_TRANSLATE_NOOP("CheatSheet", "Select all desktop shortcuts"), QT_TRANSLATE_NOOP("CheatSheet", "Desktop shortcuts"))
declare_gesture(QT_TRANSLATE_NOOP("CheatSheet", "Drag a toolbar button onto empty canvas"), QT_TRANSLATE_NOOP("CheatSheet", "Toolbar"), QT_TRANSLATE_NOOP("CheatSheet", "Create a desktop shortcut for that command"))
declare_gesture(QT_TRANSLATE_NOOP("CheatSheet", "Drag a toolbar button onto a view"), QT_TRANSLATE_NOOP("CheatSheet", "Toolbar"), QT_TRANSLATE_NOOP("CheatSheet", "Run that command on the view"))
declare_gesture(QT_TRANSLATE_NOOP("CheatSheet", "Double-click a desktop shortcut"), QT_TRANSLATE_NOOP("CheatSheet", "Desktop shortcuts"), QT_TRANSLATE_NOOP("CheatSheet", "Open its tool, with its preset if it has one"))
declare_gesture(QT_TRANSLATE_NOOP("CheatSheet", "Drag a desktop shortcut onto a view"), QT_TRANSLATE_NOOP("CheatSheet", "Desktop shortcuts"), QT_TRANSLATE_NOOP("CheatSheet", "Run its command and preset on that view"))
declare_gesture(QT_TRANSLATE_NOOP("CheatSheet", "Drag desktop shortcuts"), QT_TRANSLATE_NOOP("CheatSheet", "Desktop shortcuts"), QT_TRANSLATE_NOOP("CheatSheet", "Move them; a selection moves together"))
declare_gesture(QT_TRANSLATE_NOOP("CheatSheet", "Ctrl/Shift+click a desktop shortcut"), QT_TRANSLATE_NOOP("CheatSheet", "Desktop shortcuts"), QT_TRANSLATE_NOOP("CheatSheet", "Add it to or remove it from the selection"))
declare_gesture(QT_TRANSLATE_NOOP("CheatSheet", "Drag on empty canvas"), QT_TRANSLATE_NOOP("CheatSheet", "Desktop shortcuts"), QT_TRANSLATE_NOOP("CheatSheet", "Rubber-band select; hold Ctrl/Shift to add"))
declare_gesture(QT_TRANSLATE_NOOP("CheatSheet", "Drag a tool window's grip, a desktop shortcut or a History step onto Essentials"), QT_TRANSLATE_NOOP("CheatSheet", "Toolbar"), QT_TRANSLATE_NOOP("CheatSheet", "Add that tool to Essentials"))
declare_gesture(QT_TRANSLATE_NOOP("CheatSheet", "Drag a desktop shortcut or a tool window's grip onto an All Tools toolbar"), QT_TRANSLATE_NOOP("CheatSheet", "Toolbar"), QT_TRANSLATE_NOOP("CheatSheet", "Put that tool there (a pinned script too)"))
declare_gesture(QT_TRANSLATE_NOOP("CheatSheet", "Right-click a toolbar button"), QT_TRANSLATE_NOOP("CheatSheet", "Toolbar"), QT_TRANSLATE_NOOP("CheatSheet", "Add or remove a divider beside it"))

SASS_KIND   = "sas.shortcuts"
SASS_VER    = 1

TOOLBAR_REORDER_MIME = "application/x-saspro-toolbar-reorder"

# A saved toolbar order (DraggableToolBar._persist_order) lists command ids. An
# item with none -- Essentials' search box and Start Panel button -- goes in it
# by this token property ("@search", "@start_panel"), and a divider as "|".
TOOLBAR_TOKEN_PROP = "toolbar_token"
DIVIDER_SLOT = "|"


def toolbar_slot(act: QAction) -> str:
    """What a saved toolbar order calls this item: its command id, its token,
    or "|" for a divider. "" for an item it can't name (kept at the end)."""
    if act.isSeparator():
        return DIVIDER_SLOT
    return str(act.property("command_id") or act.objectName()
               or act.property(TOOLBAR_TOKEN_PROP) or "")


# Accept these endings (case-insensitive)
# What a file dropped on the workspace or on a view may be: everything File >
# Open lists (file_mixin.open_files) plus .fts.gz, which load_image reads.
OPENABLE_ENDINGS = (
    ".png", ".jpg", ".jpeg", ".webp", ".jxl",
    ".tif", ".tiff",
    ".fits", ".fit", ".fts",
    ".fits.gz", ".fit.gz", ".fts.gz", ".fz",
    ".xisf",
    ".psb", ".psd",
    ".syq",
    ".asdf",
    ".pdf",
    ".cr2", ".cr3", ".nef", ".arw", ".dng", ".raf", ".orf", ".rw2", ".pef",
)

_ICONS = None

def _get_icons():
    """Lazy-load icons so shortcuts.py can be imported early without circular deps."""
    global _ICONS
    if _ICONS is not None:
        return _ICONS

    # Find where get_icons() lives in your project and import it here.
    # Try a couple common locations; keep the first that exists in your tree.
    try:
        from setiastro.saspro.resources import get_icons as _gi
    except Exception:
        _gi = None
        
    _ICONS = _gi() if _gi else None
    return _ICONS


def _is_dead(w) -> bool:
    """True if widget is None or its C++ has been destroyed."""
    if w is None:
        return True
    if sip is not None:
        try:
            return sip.isdeleted(w)
        except Exception:
            return False
    # sip not available: best-effort heuristic
    try:
        _ = w.parent()  # will raise on dead wrappers
        return False
    except RuntimeError:
        return True

# ---------- constants / helpers ----------

SET_KEY_V1 = "Shortcuts/v1"   # legacy (id-less)
SET_KEY_V2 = "Shortcuts/v2"   # new: stores id, label, etc.
SET_KEY = SET_KEY_V2
KEYBINDS_KEY = "Keybinds/v1"   # JSON dict: {command_id: "Ctrl+Alt+S"}

# Used when dragging a DESKTOP shortcut onto a view for headless run


def _pack_cmd_payload(command_id: str, preset: dict | None = None,
                      name: str | None = None, **extra) -> bytes:
    payload = {"command_id": command_id, "preset": preset or {}}
    if name:
        payload["name"] = str(name)
    payload.update(extra)        # e.g. a ShortcutGrip's open_tool
    return json.dumps(payload).encode("utf-8")

def _unpack_cmd_payload(b: bytes) -> dict:
    return json.loads(b.decode("utf-8"))


def _dragged_command_id(md: QMimeData) -> str | None:
    """The command a drag carries: a tool window's grip, a desktop shortcut or
    a History step (MIME_CMD), or a toolbar button (MIME_ACTION)."""
    if md.hasFormat(MIME_CMD):
        try:
            payload = _unpack_cmd_payload(bytes(md.data(MIME_CMD)))
            cid = payload.get("command_id") if isinstance(payload, dict) else None
            if cid:
                return str(cid)
        except Exception:
            pass
    if md.hasFormat(MIME_ACTION):
        cid = bytes(md.data(MIME_ACTION)).decode("utf-8", "replace").strip()
        if cid:
            return cid
    return None


@dataclass
class ShortcutEntry:
    shortcut_id: str
    command_id: str
    x: int
    y: int
    label: str

# ---------- a QToolBar that supports Alt+drag to create shortcuts ----------
class DraggableToolBar(QToolBar):
    """
    Alt/Ctrl/Shift + Left-drag a toolbar button to create a desktop shortcut.
    We hook QToolButton children (not the toolbar itself), because
    mouse events go to the buttons.
    """
    # The Essentials toolbars (EssentialsToolBar) show the same actions as
    # these; the main window leaves them out of memberships and Hidden.
    is_essentials = False

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self._press_pos: dict[QToolButton, QPoint] = {}
        self._dragging_from: QToolButton | None = None
        self._press_had_mod: dict[QToolButton, bool] = {}
        self._suppress_release: set[QToolButton] = set()
        self._settings_key: str | None = None
        self.setAcceptDrops(True)

    def window(self):
        """Always return the main window, even when this toolbar is floating.

        QToolBar.window() returns self when floating (because a floating
        toolbar is its own top-level widget).  Every method that calls
        self.window() expecting the main window — settings, hide/unhide,
        shortcut creation, toolbar reset — silently breaks or crashes
        in that state.  parent() always points to the main window
        regardless of dock/float state.
        """
        p = self.parent()
        return p if p is not None else super().window()

    def _mods_ok(self, mods: Qt.KeyboardModifiers) -> bool:
        return bool(mods & (
            Qt.KeyboardModifier.AltModifier |
            Qt.KeyboardModifier.ControlModifier |
            Qt.KeyboardModifier.ShiftModifier
        ))

    # NEW: called by main window / mixin
    def setSettingsKey(self, key: str):
        self._settings_key = str(key)

    def _settings(self):
        mw = self.window()
        s = getattr(mw, "settings", None)
        if s is None:
            from PyQt6.QtCore import QSettings
            s = QSettings()
        return s

    def _action_id(self, act: QAction) -> str | None:
        cid = act.property("command_id") or act.objectName()
        return str(cid) if cid else None

    def _hidden_key(self) -> str | None:
        if not self._settings_key:
            return None
        return f"{self._settings_key}/Hidden"

    def _load_hidden_set(self) -> set[str]:
        k = self._hidden_key()
        if not k:
            return set()
        s = self._settings()
        raw = s.value(k, [], type=list)
        # QSettings sometimes returns strings instead of list depending on backend
        if isinstance(raw, str):
            return {raw}
        return {str(x) for x in (raw or [])}

    def _save_hidden_set(self, hidden: set[str]):
        k = self._hidden_key()
        if not k:
            return
        s = self._settings()
        s.setValue(k, sorted(hidden))

    def _set_action_hidden(self, act: QAction, hide: bool):
        cid = self._action_id(act)
        if not cid:
            return
        hidden = self._load_hidden_set()
        if hide:
            hidden.add(cid)
            act.setVisible(False)
        else:
            hidden.discard(cid)
            act.setVisible(True)
        self._save_hidden_set(hidden)

    def apply_hidden_state(self):
        """Call after toolbar is populated / order restored."""
        hidden = self._load_hidden_set()
        if not hidden:
            return
        for act in self.actions():
            cid = self._action_id(act)
            if cid and cid in hidden:
                act.setVisible(False)


    def _persist_order(self):
        """Persist the current order to QSettings: command ids, the tokens of
        items without one, and "|" for each divider (toolbar_slot)."""
        if not self._settings_key:
            return

        # Prefer main-window settings if available
        mw = self.window()
        s = getattr(mw, "settings", None)
        if s is None:
            from PyQt6.QtCore import QSettings
            s = QSettings()

        ids = [slot for slot in (toolbar_slot(a) for a in self.actions()) if slot]
        s.setValue(self._settings_key, ids)

    # ── dividers ──
    def _add_divider_items(self, m: QMenu, act: QAction):
        """Right-click on an item: a divider before it and after it, Add or
        Remove by whether there is one."""
        if self.objectName() == "Hidden":
            return
        acts = self.actions()
        if act not in acts:
            return
        i = acts.index(act)
        prev = acts[i - 1] if i > 0 else None
        nxt = acts[i + 1] if i + 1 < len(acts) else None
        m.addSeparator()
        if prev is not None and prev.isSeparator():
            m.addAction(self.tr("Remove Divider Before"), lambda: self._remove_divider(prev))
        else:
            m.addAction(self.tr("Add Divider Before"), lambda: self._insert_divider(act))
        if nxt is not None and nxt.isSeparator():
            m.addAction(self.tr("Remove Divider After"), lambda: self._remove_divider(nxt))
        else:
            m.addAction(self.tr("Add Divider After"), lambda: self._insert_divider(nxt))

    def _insert_divider(self, before: QAction | None):
        if before is None or before not in self.actions():
            self.addSeparator()
        else:
            self.insertSeparator(before)
        self._persist_order()

    def _remove_divider(self, sep: QAction):
        if sep in self.actions():
            self.removeAction(sep)
            sep.deleteLater()
            self._persist_order()

    def _divider_menu_item(self, m: QMenu, pos: QPoint):
        """Right-click on a divider itself: Remove Divider, first."""
        act = self.actionAt(pos)
        if act is not None and act.isSeparator():
            m.addAction(self.tr("Remove Divider"), lambda: self._remove_divider(act))
            m.addSeparator()


    def _is_locked(self) -> bool:
        """Check if toolbar icon movement is locked globally."""
        s = self._settings()
        # Default to False (unlocked)
        return s.value("UI/ToolbarLocked", False, type=bool)

    def _set_locked(self, locked: bool):
        """Set the global lock state."""
        s = self._settings()
        s.setValue("UI/ToolbarLocked", locked)

    # install/remove our event filter when actions are added/removed
    def actionEvent(self, e):
        super().actionEvent(e)
        t = e.type()
        if t == QEvent.Type.ActionAdded:
            act = e.action()
            btn = self.widgetForAction(act)
            if isinstance(btn, QToolButton):
                btn.installEventFilter(self)
            elif act.isSeparator() and btn is not None:
                # A divider is dragged like a button (_divider_mouse).
                btn.installEventFilter(self)
                btn.setCursor(Qt.CursorShape.OpenHandCursor)
        elif t == QEvent.Type.ActionRemoved:
            act = e.action()
            btn = self.widgetForAction(act)
            if isinstance(btn, QToolButton) or (act.isSeparator() and btn is not None):
                try:
                    btn.removeEventFilter(self)
                except Exception:
                    pass

    def eventFilter(self, obj, ev):
        if (not isinstance(obj, QToolButton) and ev.type() in (
                QEvent.Type.MouseButtonPress, QEvent.Type.MouseMove,
                QEvent.Type.MouseButtonRelease)
                and isinstance(obj, QWidget) and obj.parent() is self):
            act = self._find_action_for_button(obj)
            if act is not None and act.isSeparator():
                return self._divider_mouse(obj, ev)
        if isinstance(obj, QToolButton):
            # RIGHT CLICK → show "Create Desktop Shortcut"
            if ev.type() == QEvent.Type.MouseButtonPress and ev.button() == Qt.MouseButton.RightButton:
                act = self._find_action_for_button(obj)
                if act:
                    self._show_toolbutton_context_menu(obj, act, ev.globalPosition().toPoint())
                    return True  # consume
                return False

            # Keyboard/trackpad context menu event
            if ev.type() == QEvent.Type.ContextMenu:
                act = self._find_action_for_button(obj)
                if act:
                    self._show_toolbutton_context_menu(obj, act, ev.globalPos())
                    return True
                return False            

            # L-press: remember start + whether a drag-modifier was held
            if ev.type() == QEvent.Type.MouseButtonPress and ev.button() == Qt.MouseButton.LeftButton:
                self._press_pos[obj] = ev.globalPosition().toPoint()
                self._press_had_mod[obj] = self._mods_ok(QApplication.keyboardModifiers())
                return False  # allow normal press visuals

            # Move with L held → start ONE unified drag. No modifier required.
            #
            # The drag carries every payload the possible drop targets know how
            # to read, and the TARGET decides what happens on drop:
            #   • dropped on a View           → runs the command      (MIME_CMD)
            #   • dropped on the empty canvas → creates a shortcut     (MIME_ACTION)
            #   • dropped back on a toolbar   → reorders the button    (TOOLBAR_REORDER_MIME)
            #
            # Alt/Ctrl/Shift are no longer needed. The only thing the lock still
            # changes is whether the reorder payload is offered.
            if ev.type() == QEvent.Type.MouseMove and (ev.buttons() & Qt.MouseButton.LeftButton):
                start = self._press_pos.get(obj)
                if start is not None:
                    delta = ev.globalPosition().toPoint() - start
                    if delta.manhattanLength() > QApplication.startDragDistance():
                        act = self._find_action_for_button(obj)
                        if act is not None:
                            if self._action_id(act):
                                self._start_unified_drag_for_button(
                                    obj, act, allow_reorder=not self._is_locked()
                                )
                            elif act.property(TOOLBAR_TOKEN_PROP) and not self._is_locked():
                                # Essentials' Start Panel: no command to run or
                                # make a shortcut of; it only moves (along its
                                # bar, or to the other Essentials bar).
                                self._start_reorder_drag_for_button(obj)
                            self._suppress_release.add(obj)
                        self._press_pos.pop(obj, None)
                        self._press_had_mod.pop(obj, None)
                        return True  # consume
                return False

            # Release: if we started any drag, swallow the release so click won't fire
            if ev.type() == QEvent.Type.MouseButtonRelease and ev.button() == Qt.MouseButton.LeftButton:
                self._press_pos.pop(obj, None)
                self._press_had_mod.pop(obj, None)
                if obj in self._suppress_release:
                    self._suppress_release.discard(obj)
                    return True   # eat release → no click
                return False

        return super().eventFilter(obj, ev)

    def _start_unified_drag_for_button(self, btn: QToolButton, act: QAction,
                                       allow_reorder: bool = True):
        act_id = act.property("command_id") or act.objectName()
        if not act_id:
            return
        act_id = str(act_id)

        md = QMimeData()

        # 1) run-on-view payload (carries per-command preset if one is stored)
        s = QSettings()
        raw = s.value(f"presets/{act_id}", "", type=str) or ""
        try:
            preset = json.loads(raw) if raw else {}
        except Exception:
            preset = {}
        md.setData(MIME_CMD, _pack_cmd_payload(act_id, preset, name=act.text() or None))

        # 2) create-shortcut-on-canvas payload
        md.setData(MIME_ACTION, act_id.encode("utf-8"))

        # 3) reorder handshake — only when the toolbar is unlocked
        if allow_reorder:
            md.setData(TOOLBAR_REORDER_MIME, b"1")

        drag = QDrag(btn)  # source MUST be the button for reorder drops
        drag.setMimeData(md)
        pm = act.icon().pixmap(32, 32) if not act.icon().isNull() else QPixmap(32, 32)
        if pm.isNull():
            pm = QPixmap(32, 32); pm.fill(Qt.GlobalColor.darkGray)
        drag.setPixmap(pm)
        drag.setHotSpot(pm.rect().center())
        drag.exec(Qt.DropAction.CopyAction | Qt.DropAction.MoveAction,
                  Qt.DropAction.CopyAction)

    def _start_drag_for_action(self, act: QAction):
        act_id = act.property("command_id") or act.objectName()
        if not act_id:
            return

        mods = QApplication.keyboardModifiers()
        alt = bool(mods & Qt.KeyboardModifier.AltModifier)

        md = QMimeData()
        if alt:
            # Put BOTH payloads on the drag:
            # 1) MIME_CMD → lets you drop directly on a View or Function Bundle chip
            #    (use per-command preset if available, else empty dict)
            s = QSettings()
            raw = s.value(f"presets/{act_id}", "", type=str) or ""
            try:
                preset = json.loads(raw) if raw else {}
            except Exception:
                preset = {}
            md.setData(MIME_CMD, _pack_cmd_payload(act_id, preset))

            # 2) MIME_ACTION → canvas still interprets this to create a desktop shortcut
            md.setData(MIME_ACTION, act_id.encode("utf-8"))
        else:
            # Ctrl/Shift (legacy): only create a desktop shortcut
            md.setData(MIME_ACTION, act_id.encode("utf-8"))

        drag = QDrag(self)
        drag.setMimeData(md)
        pm = act.icon().pixmap(32, 32) if not act.icon().isNull() else QPixmap(32, 32)
        if pm.isNull():
            pm = QPixmap(32, 32); pm.fill(Qt.GlobalColor.darkGray)
        drag.setPixmap(pm)
        drag.setHotSpot(pm.rect().center())
        drag.exec(Qt.DropAction.CopyAction)

    def _start_reorder_drag_for_button(self, btn: QToolButton):
        """
        Start a drag whose only purpose is to reorder actions within THIS toolbar.
        No presets, no desktop shortcuts.
        """
        act = self._find_action_for_button(btn)
        if act is None:
            return

        md = QMimeData()
        # Tag this as an internal toolbar-reorder drag
        md.setData(TOOLBAR_REORDER_MIME, b"1")

        drag = QDrag(btn)
        drag.setMimeData(md)

        pm = act.icon().pixmap(32, 32) if not act.icon().isNull() else QPixmap(32, 32)
        if pm.isNull():
            pm = QPixmap(32, 32)
            pm.fill(Qt.GlobalColor.darkGray)
        drag.setPixmap(pm)
        drag.setHotSpot(pm.rect().center())
        drag.exec(Qt.DropAction.MoveAction)

    def _divider_mouse(self, w: QWidget, ev) -> bool:
        """A divider's mouse events: a left drag moves it along this bar or to
        another bar of the same set (Essentials, or All Tools), unless Lock
        Toolbar Icons is on. Right-click reaches contextMenuEvent (Remove)."""
        t = ev.type()
        if t == QEvent.Type.MouseButtonPress:
            if ev.button() == Qt.MouseButton.LeftButton:
                self._press_pos[w] = ev.globalPosition().toPoint()
                return True
            return False
        if t == QEvent.Type.MouseMove:
            start = self._press_pos.get(w)
            if start is None or not (ev.buttons() & Qt.MouseButton.LeftButton):
                return False
            if (ev.globalPosition().toPoint() - start).manhattanLength() <= QApplication.startDragDistance():
                return True
            self._press_pos.pop(w, None)
            if not self._is_locked():
                md = QMimeData()
                md.setData(TOOLBAR_REORDER_MIME, b"1")
                drag = QDrag(w)                  # _reorder_source finds the divider from here
                drag.setMimeData(md)
                pm = QPixmap(max(6, w.width()), max(16, w.height()))
                pm.fill(Qt.GlobalColor.transparent)
                w.render(pm)
                drag.setPixmap(pm)
                drag.setHotSpot(QPoint(pm.width() // 2, pm.height() // 2))
                drag.exec(Qt.DropAction.MoveAction)
            return True
        self._press_pos.pop(w, None)             # release
        return False

    def _find_action_for_button(self, btn: QToolButton) -> QAction | None:
        # Find the QAction that owns this toolbutton
        for a in self.actions():
            if self.widgetForAction(a) is btn:
                return a
        return None

    def _accepts_reorder_from(self, src_tb) -> bool:
        """A tool's button dragged from src_tb may be dropped here: any full
        toolbar. Not an Essentials one, which another Essentials bar takes as
        an add (_dropped_tool). Dividers and the search box: _accepts_reorder."""
        return isinstance(src_tb, DraggableToolBar) and not src_tb.is_essentials

    # ── where a drag comes from and where a drop goes ──
    def _item_action_for_widget(self, w) -> QAction | None:
        """The item whose widget on this bar is w or holds w (a widget item,
        such as the search box, has children under the mouse)."""
        while isinstance(w, QWidget) and w.parent() is not self:
            w = w.parent()
        return self._find_action_for_button(w) if isinstance(w, QWidget) else None

    def _action_at(self, pos: QPoint) -> QAction | None:
        """actionAt(), also over a widget item."""
        act = self.actionAt(pos)
        if act is None:
            act = self._item_action_for_widget(self.childAt(pos))
        return act

    def _insert_point(self, pos: QPoint) -> QAction | None:
        """The item a drop at pos goes before: the one under it, or the next
        one when pos is past its middle. None means the end of the bar."""
        target = self._action_at(pos)
        if target is None:
            return None
        w = self.widgetForAction(target)
        if w is not None:
            g = w.geometry()
            past = (pos.y() > g.center().y() if self.orientation() == Qt.Orientation.Vertical
                    else pos.x() > g.center().x())
            if past:
                acts = self.actions()
                i = acts.index(target) + 1
                return acts[i] if i < len(acts) else None
        return target

    @staticmethod
    def _reorder_source(e):
        """(toolbar, item) a move drag comes from: a toolbar button, or the
        grip of a widget item. (None, None) for anything else."""
        w = e.source()
        while isinstance(w, QWidget):
            p = w.parent()
            if isinstance(p, DraggableToolBar):
                return p, p._find_action_for_button(w)
            w = p
        return None, None

    def _accepts_reorder(self, e) -> bool:
        if not e.mimeData().hasFormat(TOOLBAR_REORDER_MIME):
            return False
        src_tb, act = self._reorder_source(e)
        if act is None or src_tb is None:
            return False
        if src_tb is self:
            return True
        if act.isSeparator() or not self._action_id(act):
            # A divider, the search box or Essentials' Start Panel: to another
            # bar of the same set (Essentials, or All Tools), never Hidden.
            return (src_tb.is_essentials == self.is_essentials
                    and self.objectName() != "Hidden")
        return self._accepts_reorder_from(src_tb)

    def _dropped_command(self, e) -> QAction | None:
        """A tool dragged here from outside the toolbars -- a desktop shortcut
        (a pinned script too), a tool window's grip, a History step -- to put
        on this full toolbar, as Essentials takes them. A toolbar button's own
        drag is a move (the reorder payload, which the lock leaves out)."""
        if self.is_essentials or self.objectName() == "Hidden":
            return None
        w = e.source()
        while isinstance(w, QWidget):
            if isinstance(w, QToolBar):
                return None
            w = w.parent()
        cid = _dragged_command_id(e.mimeData())
        act = getattr(self.window(), "_toolbar_candidate", lambda c: None)(cid)
        if act is None or act in self.actions():
            return None
        return act

    def _toolbar_edited(self):
        """A move rebuilds the moved button, and with it any dropdown menu."""
        fn = getattr(self.window(), "_after_toolbar_edit", None)
        if fn is not None:
            fn()

    def dragEnterEvent(self, e):
        # Moves from any DraggableToolBar that may drop here
        if self._accepts_reorder(e):
            e.acceptProposedAction()
            return
        if self._dropped_command(e) is not None:
            e.setDropAction(Qt.DropAction.CopyAction)
            e.accept()
            return
        super().dragEnterEvent(e)

    def dragMoveEvent(self, e):
        if self._accepts_reorder(e):
            e.acceptProposedAction()
            return
        if self._dropped_command(e) is not None:
            e.setDropAction(Qt.DropAction.CopyAction)
            e.accept()
            return
        super().dragMoveEvent(e)

    def dropEvent(self, e):
        pos = e.position().toPoint()
        if self._accepts_reorder(e):
            src_tb, src_act = self._reorder_source(e)
            before = self._insert_point(pos)
            if before is not src_act:            # dropped on its own left half: stays
                # Remove from source toolbar and insert into this one
                src_tb.removeAction(src_act)
                if src_act.isSeparator() and src_tb is not self:
                    # A divider belongs to its bar (addSeparator): a new one here.
                    src_act.deleteLater()
                    src_act = QAction(self)
                    src_act.setSeparator(True)
                if before is None or before not in self.actions():
                    self.addAction(src_act)
                else:
                    self.insertAction(before, src_act)
                if src_act.isSeparator():
                    # Dropped next to a divider: the two are one.
                    acts = self.actions()
                    i = acts.index(src_act)
                    if ((i > 0 and acts[i - 1].isSeparator())
                            or (i + 1 < len(acts) and acts[i + 1].isSeparator())):
                        self.removeAction(src_act)
                        src_act.deleteLater()

                # Persist order for both toolbars
                self._persist_order()
                if src_tb is not self:
                    src_tb._persist_order()
                    # Also persist the cross-toolbar assignment
                    self._update_assignment_for_action(src_act)
                self._toolbar_edited()
            e.acceptProposedAction()
            return

        act = self._dropped_command(e)
        if act is not None:
            self.window()._add_to_toolbar(act, self, self._insert_point(pos))
            e.setDropAction(Qt.DropAction.CopyAction)
            e.accept()
            return

        super().dropEvent(e)


    def _update_assignment_for_action(self, act: QAction):
        """
        Persist that this action now belongs to this toolbar (cross-toolbar move).
        Stored as: Toolbar/Assignments → JSON {command_id: settings_key}.
        """
        if not self._settings_key:
            return

        cid = act.property("command_id") or act.objectName()
        if not cid:
            return

        mw = self.window()
        s = getattr(mw, "settings", None)
        if s is None:
            s = QSettings()

        raw = s.value("Toolbar/Assignments", "", type=str) or ""
        try:
            mapping = json.loads(raw) if raw else {}
        except Exception:
            mapping = {}

        mapping[str(cid)] = self._settings_key
        s.setValue("Toolbar/Assignments", json.dumps(mapping))


    def _add_shortcut_for_action(self, act: QAction):
        # Resolve command id
        act_id = act.property("command_id") or act.objectName()
        if not act_id:
            return
        # Find ShortcutManager on the main window
        mw = self.window()
        mgr = getattr(mw, "shortcuts", None)
        mdi = getattr(mw, "mdi", None)
        if mgr is None or mdi is None:
            return
        mgr.add_shortcut(str(act_id), mgr.point_for_new_chip())

    def _show_toolbutton_context_menu(self, btn: QToolButton, act: QAction, gpos: QPoint):
        m = QMenu(btn)

        m.addAction(self.tr("Create Desktop Shortcut"), lambda: self._add_shortcut_for_action(act))
        self._add_to_essentials_menu(m, act)

        # Hide this icon
        cid = self._action_id(act)
        if cid:
            m.addSeparator()
            m.addAction(self.tr("Hide this icon"), lambda: self.parent()._hide_action_to_hidden_toolbar(act))
        self._add_divider_items(m, act)


        # Teach the drag: no modifier needed (eventFilter / unified drag)
        m.addSeparator()
        tip = m.addAction(self.tr("Tip: drag this button onto empty canvas to create a shortcut, or onto an image to run it there"))
        tip.setEnabled(False)

        m.exec(gpos)

    def _add_to_essentials_menu(self, m: QMenu, act: QAction):
        """Add to Essentials > one entry per Essentials toolbar: how a tool
        with no grip gets there, from All Tools. Not for the View toolbar's
        buttons, which show in both modes."""
        mw = self.window()
        if getattr(mw, "_essentials_candidate", lambda c: None)(self._action_id(act)) is None:
            return
        bars = mw.findChildren(EssentialsToolBar)
        if not bars:
            return
        sub = m.addMenu(self.tr("Add to Essentials"))
        for tb in bars:
            a = sub.addAction(tb.windowTitle(), lambda t=tb: mw._add_to_essentials(act, t))
            a.setEnabled(act not in tb.actions())

    def contextMenuEvent(self, ev):
        # Right-click on empty toolbar area, or on a divider
        m = QMenu(self)
        self._divider_menu_item(m, ev.pos())

        # 0. Essentials / All Tools
        mode_acts = getattr(self.window(), "_toolbar_mode_actions", None)
        if mode_acts:
            for a in mode_acts:
                m.addAction(a)
            m.addSeparator()

        # 1. Lock/Unlock Action
        is_locked = self._is_locked()
        act_lock = m.addAction(self.tr("Lock Toolbar Icons"))
        act_lock.setCheckable(True)
        act_lock.setChecked(is_locked)

        def _toggle_lock(checked):
            self._set_locked(checked)

        act_lock.triggered.connect(_toggle_lock)

        m.addSeparator()

        # Submenu listing hidden actions for this toolbar
        sub = m.addMenu(self.tr("Show hidden…"))

        mw = self.window()
        tb_hidden = getattr(mw, "_hidden_toolbar", lambda: None)()
        any_hidden = False
        if tb_hidden:
            for act in tb_hidden.actions():
                if act.isSeparator():
                    continue
                any_hidden = True
                sub.addAction(
                    act.text() or (act.property("command_id") or act.objectName() or "item"),
                    lambda a=act: mw._unhide_action_from_hidden_toolbar(a)
                )

        if not any_hidden:
            sub.setEnabled(False)

        m.addSeparator()
        m.addAction(self.tr("Reset hidden icons"), self._reset_hidden_icons)

        # ✅ NEW: Factory reset for all toolbars
        m.addSeparator()
        reset_all = m.addAction(self.tr("Reset to Factory Layout..."))
        reset_all.setStatusTip(self.tr("Toolbars, panels, theme and background go back to how a new install starts"))
        reset_all.triggered.connect(lambda: getattr(self.window(), "_reset_all_toolbars_to_factory", lambda: None)())

        m.addSeparator()
        tip = m.addAction(self.tr("Tip: drag a desktop shortcut or a tool window's grip here "
                                  "to add the tool (Scripts > Pin Script to Canvas makes one "
                                  "for a script)"))
        tip.setEnabled(False)

        m.exec(ev.globalPos())


    def _reset_hidden_icons(self):
        mw = self.window()
        tb_hidden = getattr(mw, "_hidden_toolbar", lambda: None)()
        if not tb_hidden:
            return
        # copy list because we'll mutate
        acts = [a for a in tb_hidden.actions() if not a.isSeparator()]
        for a in acts:
            mw._unhide_action_from_hidden_toolbar(a)


class EssentialsToolBar(DraggableToolBar):
    """
    One of the Essentials toolbars: the tools of the beginner workflows, with
    names under the icons, shown instead of the full toolbars in Essentials
    mode (Toolbar > Essentials / All Tools).

    Its actions are the same QActions the full toolbars hold, so a tool is
    one action wherever it shows. That means this bar must keep out of what
    moves actions between the full toolbars: its buttons can be dragged onto
    a view, onto the workspace (desktop shortcut), along this bar and to the
    other Essentials bar, but not onto a full toolbar; right-click has no
    Hide, which moves a tool to the Hidden toolbar of the full set. The main
    window leaves it out of memberships and Hidden (_full_toolbars).

    What it holds is the user's: a tool dropped on it (a tool window's grip,
    a desktop shortcut, a History step) is added, without its preset, and
    right-click takes one off. The main window keeps the list
    (_add_to_essentials, _save_essentials).
    """
    is_essentials = True

    def _accepts_reorder_from(self, src_tb) -> bool:
        return src_tb is self

    # ── adding a tool by dropping it here ──
    def _dropped_tool(self, e) -> QAction | None:
        """The tool this drag would add to this bar, or None (then it may be
        a move along the bar, which DraggableToolBar handles)."""
        src = e.source()
        if isinstance(src, QToolButton):
            src_tb = src.parent()
            if src_tb is self:
                return None
            if isinstance(src_tb, EssentialsToolBar) and self._is_locked():
                return None                      # from the other row: a move
        cid = _dragged_command_id(e.mimeData())
        act = getattr(self.window(), "_essentials_candidate", lambda c: None)(cid)
        if act is None or act in self.actions():
            return None
        return act

    def _drop_before(self, pos: QPoint) -> QAction | None:
        """Where a tool dropped at pos goes: before the item under it, or
        after it past its middle. Dropped on no item: at the end of the tools,
        ahead of the search box and Start Panel when they end the bar."""
        if self._action_at(pos) is not None:
            return self._insert_point(pos)
        return getattr(self.window(), "_essentials_tail", lambda tb: None)(self)

    def dragEnterEvent(self, e):
        if self._dropped_tool(e) is not None:
            e.setDropAction(Qt.DropAction.CopyAction)
            e.accept()
            return
        super().dragEnterEvent(e)

    def dragMoveEvent(self, e):
        if self._dropped_tool(e) is not None:
            e.setDropAction(Qt.DropAction.CopyAction)
            e.accept()
            return
        super().dragMoveEvent(e)

    def dropEvent(self, e):
        act = self._dropped_tool(e)
        if act is None:
            super().dropEvent(e)
            return
        self.window()._add_to_essentials(act, self, self._drop_before(e.position().toPoint()))
        e.setDropAction(Qt.DropAction.CopyAction)
        e.accept()

    # ── menus ──
    def _show_toolbutton_context_menu(self, btn: QToolButton, act: QAction, gpos: QPoint):
        m = QMenu(btn)
        if self._action_id(act):                 # the Start Panel button has none
            m.addAction(self.tr("Create Desktop Shortcut"), lambda: self._add_shortcut_for_action(act))
            m.addAction(self.tr("Remove from Essentials"),
                        lambda: self.window()._remove_from_essentials(act))
        self._add_divider_items(m, act)
        self._add_essentials_items(m)
        m.exec(gpos)

    def contextMenuEvent(self, ev):
        m = QMenu(self)
        self._divider_menu_item(m, ev.pos())
        act_lock = m.addAction(self.tr("Lock Toolbar Icons"))
        act_lock.setCheckable(True)
        act_lock.setChecked(self._is_locked())
        act_lock.triggered.connect(self._set_locked)
        self._add_essentials_items(m)
        m.exec(ev.globalPos())

    def _add_essentials_items(self, m: QMenu):
        mw = self.window()
        m.addSeparator()
        removed = getattr(mw, "_essentials_removed_defaults", lambda: [])()
        if removed:
            sub = m.addMenu(self.tr("Put Back"))
            for act, tb in removed:
                sub.addAction(act.iconText() or act.text(),
                              lambda a=act, t=tb: mw._put_back_on_essentials(a, t))
        if hasattr(mw, "_reset_essentials"):
            m.addAction(self.tr("Reset Essentials..."), mw._reset_essentials)
        tip = m.addAction(self.tr("Tip: drag a tool window's grip here to add the tool"))
        tip.setEnabled(False)
        labels = getattr(mw, "_act_essentials_labels", None)
        mode_acts = getattr(mw, "_toolbar_mode_actions", None)
        if labels is not None:
            m.addSeparator()
            m.addAction(labels)
        if mode_acts:
            m.addSeparator()
            for a in mode_acts:
                m.addAction(a)


class ToolbarItemGrip(QWidget):
    """
    The dotted handle at the left of a widget item on a DraggableToolBar (the
    Essentials search box, whose own mouse presses are for typing). Dragging
    it moves the item along its bar or to the other Essentials bar, as
    dragging a button does, unless Lock Toolbar Icons is on; right-click
    gives the item's menu (dividers).
    """

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setFixedWidth(8)
        self.setCursor(Qt.CursorShape.OpenHandCursor)
        self._press: QPoint | None = None

    def _toolbar_item(self):
        w = self
        while isinstance(w, QWidget):
            p = w.parent()
            if isinstance(p, DraggableToolBar):
                return p, p._find_action_for_button(w)
            w = p
        return None, None

    def paintEvent(self, e):
        from PyQt6.QtCore import QPointF
        from PyQt6.QtGui import QPainter, QPalette
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        c = self.palette().color(QPalette.ColorRole.WindowText)
        c.setAlpha(130)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(c)
        h = self.height()
        n = max(2, (h - 6) // 4)
        y0 = (h - (n - 1) * 4) / 2.0
        for i in range(n):
            for x in (2.5, 5.5):
                p.drawEllipse(QPointF(x, y0 + 4 * i), 1.0, 1.0)
        p.end()

    def mousePressEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton:
            self._press = e.globalPosition().toPoint()
            e.accept()
            return
        super().mousePressEvent(e)

    def mouseMoveEvent(self, e):
        if self._press is None or not (e.buttons() & Qt.MouseButton.LeftButton):
            return
        if (e.globalPosition().toPoint() - self._press).manhattanLength() < QApplication.startDragDistance():
            return
        self._press = None
        tb, act = self._toolbar_item()
        if tb is None or act is None or tb._is_locked():
            return
        md = QMimeData()
        md.setData(TOOLBAR_REORDER_MIME, b"1")
        drag = QDrag(self)                       # the toolbar finds the item from here
        drag.setMimeData(md)
        item = tb.widgetForAction(act)
        pm = item.grab() if item is not None else QPixmap()
        if not pm.isNull():
            drag.setPixmap(pm)
            drag.setHotSpot(QPoint(self.width() // 2, pm.height() // 2))
        drag.exec(Qt.DropAction.MoveAction)

    def mouseReleaseEvent(self, e):
        self._press = None
        super().mouseReleaseEvent(e)

    def contextMenuEvent(self, e):
        tb, act = self._toolbar_item()
        if tb is not None and act is not None:
            tb._show_toolbutton_context_menu(self, act, e.globalPos())
            e.accept()


_PRESET_UI_IDS = {
    "stat_stretch","star_stretch","crop","curves","ghs","abe","graxpert",
    "remove_stars","cosmic_clarity","cosmic","cosmicclarity","histogram_transform","levels",
    "convo","convolution","deconvolution","convo_deconvo",
    "linear_fit","wavescale_hdr","wavescale_dark_enhance","wavescale_dark_enhancer",
    "remove_green","star_align","background_neutral","white_balance","clahe",
    "morphology","pixel_math","rgb_align","signature_insert","signature_adder",
    "signature","halo_b_gon","geom_rescale","rescale","debayer","image_combine","geom_resize_canvas",
    "resize_canvas","canvas_resize","texture_clarity","aberrationai",
    "star_spikes","diffraction_spikes", "multiscale_decomp","geom_rotate_any","syqontools","rcastro",
    "satchroma","fx","unwarp","pedestal","cosmetic_correction","banding_blaster",
    "export_fits","plate_solve","create_mask","srgc","hdr_composition",
    "sfcc","sssc",
}

def _has_preset_editor_for_command(command_id: str) -> bool:
    """Return True if we have a bespoke UI for this command_id."""
    return command_id in _PRESET_UI_IDS

def _preset_opener_for_command(command_id: str):
    """
    Map a command_id → a callable(main_window, preset) that opens the LIVE tool
    dialog seeded from the preset. Distinct from _open_preset_editor_for_command
    (which opens a small preset-editing form). Returns None if none exists, in
    which case callers fall back to a plain QAction trigger.
    """
    if command_id == "crop":
        from setiastro.saspro.crop_dialog_pro import open_crop_with_preset
        return open_crop_with_preset    
    if command_id == "abe":
        from setiastro.saspro.abe_preset import open_abe_with_preset
        return open_abe_with_preset
    if command_id == "srgc":
        from setiastro.saspro.srgc_preset import open_srgc_with_preset
        return open_srgc_with_preset
    if command_id == "sfcc":
        from setiastro.saspro.spectral_calibration_preset import open_sfcc_with_preset
        return open_sfcc_with_preset
    if command_id == "sssc":
        from setiastro.saspro.spectral_calibration_preset import open_sssc_with_preset
        return open_sssc_with_preset
    if command_id == "hdr_composition":
        from setiastro.saspro.hdr_composition_preset import open_hdr_composition_with_preset
        return open_hdr_composition_with_preset
    if command_id == "stat_stretch":
        from setiastro.saspro.stat_stretch import open_stat_stretch_with_preset
        return open_stat_stretch_with_preset
    if command_id == "star_stretch":
        from setiastro.saspro.star_stretch import open_star_stretch_with_preset
        return open_star_stretch_with_preset
    if command_id == "linear_fit":
        from setiastro.saspro.linear_fit import open_linear_fit_with_preset
        return open_linear_fit_with_preset
    if command_id in ("levels", "histogram_transform"):
        from setiastro.saspro.histogram_transform_pro import open_levels_with_preset
        return open_levels_with_preset
    if command_id == "curves":
        from setiastro.saspro.curves_preset import open_curves_with_preset
        return open_curves_with_preset
    if command_id == "ghs":
        from setiastro.saspro.ghs_preset import open_ghs_with_preset
        return open_ghs_with_preset
    if command_id == "satchroma":
        from setiastro.saspro.satchroma_preset import open_satchroma_with_preset
        return open_satchroma_with_preset
    if command_id == "graxpert":
        from setiastro.saspro.graxpert_preset import open_graxpert_with_preset
        return open_graxpert_with_preset
    if command_id == "background_neutral":
        from setiastro.saspro.backgroundneutral import open_background_neutral_with_preset
        return open_background_neutral_with_preset 
    if command_id == "white_balance":
        from setiastro.saspro.whitebalance import open_white_balance_with_preset
        return open_white_balance_with_preset      
    if command_id == "remove_stars":
        from setiastro.saspro.remove_stars_preset import open_remove_stars_with_preset
        return open_remove_stars_with_preset   
    if command_id == "remove_green":
        from setiastro.saspro.remove_green import open_remove_green_with_preset
        return open_remove_green_with_preset  
    if command_id == "convo":
        from setiastro.saspro.convo_preset import open_convo_with_preset
        return open_convo_with_preset  
    if command_id == "wavescale_hdr":
        from setiastro.saspro.wavescale_hdr import open_wavescale_hdr_with_preset
        return open_wavescale_hdr_with_preset
    if command_id == "wavescale_dark_enhance":
        from setiastro.saspro.wavescalede import open_wavescalede_with_preset
        return open_wavescalede_with_preset   
    if command_id == "clahe":
        from setiastro.saspro.clahe import open_clahe_with_preset
        return open_clahe_with_preset    
    if command_id == "texture_clarity":
        from setiastro.saspro.texture_clarity import open_texture_clarity_with_preset
        return open_texture_clarity_with_preset    
    if command_id == "fx":
        from setiastro.saspro.fx_module import open_fx_with_preset
        return open_fx_with_preset      
    if command_id == "morphology":
        from setiastro.saspro.morphology import open_morphology_with_preset
        return open_morphology_with_preset  
    if command_id == "halo_b_gon":
        from setiastro.saspro.halobgon import open_halo_b_gon_with_preset
        return open_halo_b_gon_with_preset    
    if command_id == "aberrationai":
        from setiastro.saspro.aberration_ai import open_aberration_ai_with_preset
        return open_aberration_ai_with_preset  
    if command_id in ("cosmic_clarity", "cosmic", "cosmicclarity"):
        from setiastro.saspro.cosmicclarity import open_cosmic_clarity_with_preset
        return open_cosmic_clarity_with_preset   
    if command_id == "rcastro":
        from setiastro.saspro.rcastro import open_rcastro_with_preset
        return open_rcastro_with_preset 
    if command_id == "syqontools":
        from setiastro.saspro.syqon_tools import open_syqontools_with_preset
        return open_syqontools_with_preset   
    if command_id == "multiscale_decomp":
        from setiastro.saspro.multiscale_decomp import open_multiscale_decomp_with_preset
        return open_multiscale_decomp_with_preset
    if command_id == "unwarp":
        from setiastro.saspro.unwarp import open_unwarp_with_preset
        return open_unwarp_with_preset
    if command_id == "pedestal":
        from setiastro.saspro.pedestal import open_remove_pedestal_with_preset
        return open_remove_pedestal_with_preset 
    if command_id == "cosmetic_correction":
        from setiastro.saspro.cosmetic_correction import open_cosmetic_correction_with_preset
        return open_cosmetic_correction_with_preset
    if command_id == "banding_blaster":
        from setiastro.saspro.banding_blaster import open_banding_blaster_with_preset
        return open_banding_blaster_with_preset
    if command_id == "recombine_luminance":
        from setiastro.saspro.luminancerecombine_dialog import open_recombine_luminance_with_preset
        return open_recombine_luminance_with_preset
    if command_id == "export_fits":
        from setiastro.saspro.export_fits import open_export_fits_with_preset
        return open_export_fits_with_preset
    if command_id == "plate_solve":
        from setiastro.saspro.plate_solver import open_plate_solver_with_preset
        return open_plate_solver_with_preset
    if command_id == "create_mask":
        # Toolbar id is "create_mask" (toolbar_mixin.reg("create_mask", …)),
        # not "mask_creation". ShortcutManager.trigger_with_preset looks the
        # opener up by the id a shortcut carries, so the branch must match
        # that registration — otherwise double-clicking a mask shortcut
        # falls back to the bare QAction and ignores the stored preset.
        from setiastro.saspro.mask_creation import open_mask_creation_with_preset
        return open_mask_creation_with_preset
    return None

# ---- Shared preset editor helper for other modules (e.g. Function Bundles) ----
def _open_preset_editor_for_command(parent, command_id: str, initial: dict | None):
    """
    Open the same command-specific preset editor UIs used by ShortcutButton.
    Returns a dict on success (OK), or None if cancelled / no editor available.
    """
    cur = initial or {}

    # Keep each branch self-contained with local imports to avoid heavy module churn.
    if command_id == "stat_stretch":
        dlg = _StatStretchPresetDialog(parent, initial=cur)
        return dlg.result_dict() if dlg.exec() == QDialog.DialogCode.Accepted else None

    if command_id == "star_stretch":
        dlg = _StarStretchPresetDialog(parent, initial=cur)
        return dlg.result_dict() if dlg.exec() == QDialog.DialogCode.Accepted else None

    if command_id == "crop":
        from setiastro.saspro.shortcuts import _CropPresetDialog
        dlg = _CropPresetDialog(parent, initial=cur or {
            "mode": "margins",
            "margins": {"top": 0, "right": 0, "bottom": 0, "left": 0},
            "create_new_view": False
        })
        return dlg.result_dict() if dlg.exec() == QDialog.DialogCode.Accepted else None

    if command_id == "geom_rotate_any":
        dlg = _GeomRotateAnyPresetDialog(parent, initial=cur or {
            "angle_deg": 0.0,
        })
        return dlg.result_dict() if dlg.exec() == QDialog.DialogCode.Accepted else None
    if command_id == "pedestal":
        dlg = _RemovePedestalPresetDialog(parent, initial=cur)
        return dlg.result_dict() if dlg.exec() == QDialog.DialogCode.Accepted else None
    if command_id == "srgc":
        dlg = _SRGCPresetDialog(parent, initial=cur)
        return dlg.result_dict() if dlg.exec() == QDialog.DialogCode.Accepted else None
    if command_id in ("sfcc", "sssc"):
        from setiastro.saspro.spectral_calibration_preset import edit_preset
        return edit_preset(parent, command_id, cur)
    if command_id == "curves":
        dlg = _CurvesPresetDialog(parent, initial=cur or {"shape":"linear","amount":1.0,"mode":"K (Brightness)"})
        return dlg.result_dict() if dlg.exec() == QDialog.DialogCode.Accepted else None

    if command_id in ("levels", "histogram_transform"):
        dlg = _LevelsPresetDialog(parent, initial=cur or {
            "black": 0.0,
            "mid": 0.5,
            "white": 1.0,
            "channel": "K",              # "K","L","R","G","B" (K: the tool's default for colour)
            "live_preview": True,        # optional; UI-only but harmless
            "apply_mode": "inplace",     # "inplace" or "new_view"
            "new_view_title": "Levels",
        })
        return dlg.result_dict() if dlg.exec() == QDialog.DialogCode.Accepted else None

    if command_id == "satchroma":
        from setiastro.saspro.shortcuts import _SatChromaPresetDialog
        dlg = _SatChromaPresetDialog(parent, initial=cur or {
            "mode":     0,
            "strength": 1.0,
            "points":   [
                (0.0, 1.0), (1/6, 1.0), (2/6, 1.0),
                (3/6, 1.0), (4/6, 1.0), (5/6, 1.0), (1.0, 1.0),
            ],
            "use_mask": True,
        })
        return dlg.result_dict() if dlg.exec() == QDialog.DialogCode.Accepted else None

    if command_id == "fx":
        from setiastro.saspro.shortcuts import _FXPresetDialog
        dlg = _FXPresetDialog(parent, initial=cur or {"effect": "orton_glow"})
        return dlg.result_dict() if dlg.exec() == QDialog.DialogCode.Accepted else None
    if command_id == "unwarp":
        from setiastro.saspro.unwarp import _UnwarpPresetDialog
        dlg = _UnwarpPresetDialog(parent, initial=cur or {"expand": True, "order": 3, "fill_nan": False})
        return dlg.result_dict() if dlg.exec() == QDialog.DialogCode.Accepted else None
    if command_id == "export_fits":
        from setiastro.saspro.export_fits import ExportFitsPresetDialog
        dlg = ExportFitsPresetDialog(parent, initial=cur or {"out_dir": "", "overwrite": True})
        return dlg.result_dict() if dlg.exec() == QDialog.DialogCode.Accepted else None
    if command_id == "plate_solve":
        from setiastro.saspro.plate_solver import PlateSolverPresetDialog
        dlg = PlateSolverPresetDialog(parent, initial=cur or {})
        return dlg.result_dict() if dlg.exec() == QDialog.DialogCode.Accepted else None
    if command_id == "create_mask":
        # Same note as _preset_opener_for_command: must match the id the
        # action was registered under (toolbar_mixin: "create_mask"), not
        # the Python module name. Right-clicking a mask shortcut → Edit
        # Preset routes through here, so a mismatched id was giving the
        # user an empty dialog with no fields.
        dlg = _MaskCreationPresetDialog(parent, initial=cur)
        return dlg.result_dict() if dlg.exec() == QDialog.DialogCode.Accepted else None
    if command_id == "syqontools":
        dlg = _SyQonToolsPresetDialog(parent, initial=cur or {})
        return dlg.result_dict() if dlg.exec() == QDialog.DialogCode.Accepted else None

    if command_id == "ghs":
        dlg = _GHSPresetDialog(parent, initial=cur or {
            "alpha":1.0,"beta":1.0,"gamma":1.0,"pivot":0.5,"lp":0.0,"hp":0.0,"channel":"K (Brightness)"
        })
        return dlg.result_dict() if dlg.exec() == QDialog.DialogCode.Accepted else None

    if command_id == "abe":
        dlg = _ABEPresetDialog(parent, initial=cur or {
            "degree":2, "samples":120, "downsample":4, "patch":15, "rbf":True, "rbf_smooth":1.0, "make_background_doc":False
        })
        return dlg.result_dict() if dlg.exec() == QDialog.DialogCode.Accepted else None

    if command_id == "graxpert":
        from setiastro.saspro.graxpert_preset import GraXpertPresetDialog
        dlg = GraXpertPresetDialog(parent, initial=cur or {"smoothing":0.10,"gpu":True})
        return dlg.result_dict() if dlg.exec() == QDialog.DialogCode.Accepted else None

    if command_id == "remove_stars":
        from setiastro.saspro.remove_stars_preset import RemoveStarsPresetDialog
        dlg = RemoveStarsPresetDialog(parent, initial=cur or {"tool":"starnet","linear":True})
        return dlg.result_dict() if dlg.exec() == QDialog.DialogCode.Accepted else None

    if command_id in ("cosmic_clarity","cosmic","cosmicclarity"):
        from setiastro.saspro.cosmicclarity_preset import _CosmicClarityPresetDialog
        dlg = _CosmicClarityPresetDialog(parent, initial=cur or {
            "mode":"sharpen","gpu":True,"create_new_view":False,"sharpening_mode":"Both",
            "auto_psf":True,"nonstellar_psf":3.0,"stellar_amount":0.50,"nonstellar_amount":0.50,
            "denoise_luma":0.50,"denoise_color":0.50,"denoise_mode":"full","separate_channels":False,"scale":2
        })
        return dlg.result_dict() if dlg.exec() == QDialog.DialogCode.Accepted else None

    if command_id == "texture_clarity":
        dlg = _TextureClarityPresetDialog(parent, initial=cur or {
            "t_amt": 0.0, "t_rad": 1.0,
            "u_amt": 0.0, "u_rad": 2.0, "u_thr": 0.0,
            "c_amt": 0.0, "c_rad": 3.0,
            "mask_str": 1.0,
            "dh_amt": 0.0,
        })
        return dlg.result_dict() if dlg.exec() == QDialog.DialogCode.Accepted else None

    if command_id == "rcastro":
        from setiastro.saspro.rcastro import RCAstroPresetDialog
        dlg = RCAstroPresetDialog(parent, initial=cur or {
            "product": "bxt", "engine": "auto",
            "sharpen_stars": 0.0, "auto_nsr": True,
            "sharpen_nonstellar": 0.0,
        })
        return dlg.result_dict() if dlg.exec() == QDialog.DialogCode.Accepted else None

    if command_id in ("convo","convolution","deconvolution","convo_deconvo"):
        from setiastro.saspro.convo_preset import ConvoPresetDialog
        dlg = ConvoPresetDialog(parent, initial=cur or {
            "op":"convolution","radius":5.0,"kurtosis":2.0,"aspect":1.0,"rotation":0.0,"strength":1.0
        })
        return dlg.result_dict() if dlg.exec() == QDialog.DialogCode.Accepted else None

    if command_id == "linear_fit":
        from setiastro.saspro.linear_fit import _LinearFitPresetDialog
        dlg = _LinearFitPresetDialog(parent, initial=cur)
        return dlg.result_dict() if dlg.exec() == QDialog.DialogCode.Accepted else None

    if command_id == "wavescale_hdr":
        from setiastro.saspro.wavescale_hdr_preset import WaveScaleHDRPresetDialog
        dlg = WaveScaleHDRPresetDialog(parent, initial=cur or {"n_scales":5,"compression_factor":1.5,"mask_gamma":5.0,"amount":1.0})
        return dlg.result_dict() if dlg.exec() == QDialog.DialogCode.Accepted else None

    if command_id in ("wavescale_dark_enhance","wavescale_dark_enhancer"):
        from setiastro.saspro.wavescalede_preset import WaveScaleDSEPresetDialog
        dlg = WaveScaleDSEPresetDialog(parent, initial=cur or {
            "n_scales":6,"boost_factor":5.0,"mask_gamma":1.0,"iterations":2,"amount":1.0
        })
        return dlg.result_dict() if dlg.exec() == QDialog.DialogCode.Accepted else None

    if command_id == "multiscale_decomp":
        from setiastro.saspro.multiscale_decomp import _MultiScaleDecompPresetDialog
        dlg = _MultiScaleDecompPresetDialog(parent, initial=cur or {
            "layers": 4,
            "base_sigma": 1.0,
            "linked_rgb": True,
            "layers_cfg": [],
        })
        return dlg.result_dict() if dlg.exec() == QDialog.DialogCode.Accepted else None

    if command_id == "remove_green":
        dlg = _RemoveGreenPresetDialog(parent, initial=cur)
        return dlg.result_dict() if dlg.exec() == QDialog.DialogCode.Accepted else None

    if command_id == "star_align":
        from setiastro.saspro.star_alignment_preset import StarAlignmentPresetDialog
        dlg = StarAlignmentPresetDialog(parent, initial=cur or {"ref_mode":"active","overwrite":False,"downsample":2})
        return dlg.result_dict() if dlg.exec() == QDialog.DialogCode.Accepted else None

    if command_id == "background_neutral":
        dlg = _BackgroundNeutralPresetDialog(parent, initial=cur)
        return dlg.result_dict() if dlg.exec() == QDialog.DialogCode.Accepted else None

    if command_id == "white_balance":
        dlg = _WhiteBalancePresetDialog(parent, initial=cur)
        return dlg.result_dict() if dlg.exec() == QDialog.DialogCode.Accepted else None

    if command_id == "clahe":
        dlg = _CLAHEPresetDialog(parent, initial=cur)
        return dlg.result_dict() if dlg.exec() == QDialog.DialogCode.Accepted else None

    if command_id == "morphology":
        dlg = _MorphologyPresetDialog(parent, initial=cur)
        return dlg.result_dict() if dlg.exec() == QDialog.DialogCode.Accepted else None

    if command_id == "pixel_math":
        dlg = _PixelMathPresetDialog(parent, initial=cur)
        return dlg.result_dict() if dlg.exec() == QDialog.DialogCode.Accepted else None

    if command_id == "cosmetic_correction":
        dlg = _CosmeticCorrectionPresetDialog(parent, initial=cur)
        return dlg.result_dict() if dlg.exec() == QDialog.DialogCode.Accepted else None

    if command_id == "banding_blaster":
        from setiastro.saspro.banding_blaster import _BandingBlasterPresetDialog
        dlg = _BandingBlasterPresetDialog(parent, initial=cur)
        return dlg.result_dict() if dlg.exec() == QDialog.DialogCode.Accepted else None

    if command_id == "rgb_align":
        dlg = _RGBAlignPresetDialog(parent, initial=cur or {"model":"edge","new_doc":True})
        return dlg.result_dict() if dlg.exec() == QDialog.DialogCode.Accepted else None

    if command_id in ("signature_insert","signature_adder","signature"):
        dlg = _SignatureInsertPresetDialog(parent, initial=cur)
        return dlg.result_dict() if dlg.exec() == QDialog.DialogCode.Accepted else None

    if command_id == "halo_b_gon":
        dlg = _HaloBGonPresetDialog(parent, initial=cur)
        return dlg.result_dict() if dlg.exec() == QDialog.DialogCode.Accepted else None
    if command_id == "aberrationai":
        from setiastro.saspro.aberration_ai_preset import AberrationAIPresetDialog
        dlg = AberrationAIPresetDialog(parent, initial=cur or {
            "patch": 512, "overlap": 64, "border_px": 10, "auto_gpu": True,
        })
        return dlg.result_dict() if dlg.exec() == QDialog.DialogCode.Accepted else None
    if command_id in ("geom_rescale","rescale"):
        dlg = _RescalePresetDialog(parent, initial=cur or {"factor":1.0})
        return dlg.result_dict() if dlg.exec() == QDialog.DialogCode.Accepted else None
    
    if command_id in ("geom_resize_canvas", "resize_canvas", "canvas_resize"):
        from setiastro.saspro.shortcuts import _ResizeCanvasPresetDialog
        dlg = _ResizeCanvasPresetDialog(parent, initial=cur or {
            "width": 0,
            "height": 0,
            "anchor": "center",
            "fill_value": 0.0,
            "update_wcs": True,
        })
        return dlg.result_dict() if dlg.exec() == QDialog.DialogCode.Accepted else None
    
    if command_id == "debayer":
        dlg = _DebayerPresetDialog(parent, initial=cur or {"pattern":"auto"})
        return dlg.result_dict() if dlg.exec() == QDialog.DialogCode.Accepted else None

    if command_id == "image_combine":
        dlg = _ImageCombinePresetDialog(parent, initial=cur or {
            "mode":"Blend","opacity":1.0,"luma_only":False,"output":"replace","docB_title":""
        })
        return dlg.result_dict() if dlg.exec() == QDialog.DialogCode.Accepted else None

    if command_id == "hdr_composition":
        from setiastro.saspro.hdr_composition_preset import HDRCompositionPresetDialog
        dlg = HDRCompositionPresetDialog(parent, initial=cur or {
            "threshold": 0.8, "growth": 1, "smoothness": 7.0, "open_mask": False,
        })
        return dlg.result_dict() if dlg.exec() == QDialog.DialogCode.Accepted else None

    if command_id in ("star_spikes","diffraction_spikes"):
        dlg = _StarSpikesPresetDialog(parent, initial=cur)
        return dlg.result_dict() if dlg.exec() == QDialog.DialogCode.Accepted else None

    # Unknown / no bespoke UI
    return None

# ---------- live-tool "drag me to the canvas" grip ----------
class PresetDragHandle(QToolButton):
    """
    PI-style grip for a live tool dialog. Dragging it emits a MIME_CMD-only
    payload whose preset is captured from the tool's CURRENT UI via get_preset().
    Dropped on empty canvas → ShortcutCanvas creates a shortcut carrying those
    live settings; dropped on an image view → runs the tool headlessly with them.
    """
    _payload_extra: dict = {}        # more keys for the drag payload (ShortcutGrip)

    def __init__(self, command_id: str, get_preset, *, icon: QIcon | None = None,
                 tooltip: str | None = None, parent: QWidget | None = None):
        super().__init__(parent)
        self._command_id = str(command_id)
        self._get_preset = get_preset
        self._press_pos: QPoint | None = None
        if icon is not None and not icon.isNull():
            self.setIcon(icon)
            self.setIconSize(QSize(20, 20))
        else:
            self.setText("\u283f")
        self.setAutoRaise(True)
        self.setCursor(Qt.CursorShape.OpenHandCursor)
        self.setToolTip(tooltip or self.tr(
            "Drag onto empty canvas to create a shortcut with the current settings, "
            "or drop it on an image to apply them to that image."))

    def set_command(self, command_id: str, tooltip: str | None = None):
        """Make later drags carry another command, for a dialog whose mode
        belongs to another tool (Cosmic Clarity's Dark Star mode drags a
        Remove Stars shortcut)."""
        self._command_id = str(command_id)
        if tooltip:
            self.setToolTip(tooltip)

    def mousePressEvent(self, e: QMouseEvent):
        if e.button() == Qt.MouseButton.LeftButton:
            self._press_pos = e.position().toPoint()
        super().mousePressEvent(e)

    def mouseMoveEvent(self, e: QMouseEvent):
        if (self._press_pos is not None
                and (e.buttons() & Qt.MouseButton.LeftButton)
                and (e.position().toPoint() - self._press_pos).manhattanLength()
                    >= QApplication.startDragDistance()):
            self._press_pos = None
            self._start_drag()
            return
        super().mouseMoveEvent(e)

    def mouseReleaseEvent(self, e: QMouseEvent):
        self._press_pos = None
        super().mouseReleaseEvent(e)

    def _build_preset(self) -> dict:
        try:
            p = self._get_preset() or {}
            return p if isinstance(p, dict) else dict(p)
        except Exception:
            return {}

    def _start_drag(self):
        preset = self._build_preset()
        try:
            packed = _pack_cmd_payload(self._command_id, preset, **self._payload_extra)
        except Exception as ex:
            import traceback
            print(f"[GRIP] _pack_cmd_payload RAISED: {type(ex).__name__}: {ex}", flush=True)
            traceback.print_exc()
            return
        md = QMimeData()
        md.setData(MIME_CMD, packed)
        drag = QDrag(self)
        drag.setMimeData(md)
        pm = self.icon().pixmap(32, 32) if not self.icon().isNull() else QPixmap(32, 32)
        if pm.isNull():
            pm = QPixmap(32, 32)
            pm.fill(Qt.GlobalColor.darkGray)
        drag.setPixmap(pm)
        drag.setHotSpot(pm.rect().center())
        drag.exec(Qt.DropAction.CopyAction)


def _registered_action(command_id: str) -> QAction | None:
    """The main window's QAction for a command id, or None."""
    for w in QApplication.topLevelWidgets():
        reg = getattr(getattr(w, "shortcuts", None), "registry", None)
        if isinstance(reg, dict) and command_id in reg:
            return reg[command_id]
    return None


class ShortcutGrip(PresetDragHandle):
    """The grip for a tool window whose settings a drop cannot carry: it asks
    for images to pick, names to type or several steps, so it cannot run from
    a drop. This grip makes a plain shortcut instead. Onto the canvas: a
    desktop shortcut that opens the tool. Onto Essentials: the tool added
    there. Onto an image: the tool opened for that image (the QAction fallback
    in the main window's _handle_command_drop). It shows the tool's own icon
    and name, from its toolbar action.

        row.insertWidget(0, ShortcutGrip("selective_color", self))
    """
    _payload_extra = {"open_tool": True}   # on an image: open the tool, never run it

    def __init__(self, command_id: str, parent: QWidget | None = None):
        act = _registered_action(str(command_id))
        icon = act.icon() if act is not None else None
        super().__init__(command_id, dict, icon=icon, tooltip=" ", parent=parent)
        name = str(command_id)
        if act is not None:
            t = (act.text() or "").replace("&&", "\0").replace("&", "").replace("\0", "&").strip()
            name = t.rstrip(".\u2026").strip() or t or name
        self.setToolTip(self.tr(
            "Drag to the canvas to create a shortcut to {0}, or onto Essentials to add it.\n"
            "Drop it on an image to open {0} for that image.").format(name))

# ---------- the button that sits on the MDI desktop ----------
class ShortcutButton(QToolButton):
    def __init__(self,
                 manager: "ShortcutManager",
                 sid: str,                 # NEW
                 command_id: str,
                 icon: QIcon,
                 label: str,               # NEW (display text)
                 parent: QWidget):
        super().__init__(parent)
        self._mgr = manager
        self.sid = sid                    # NEW
        self.command_id = command_id
        self.setIcon(icon)
        self.setText(label)               # use label instead of action text
        self.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextUnderIcon)
        self.setIconSize(QPixmap(32, 32).size())
        self.setAutoRaise(True)
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.customContextMenuRequested.connect(self._context_menu)
        self._dragging = False
        self._press_pos = None
        self._start_geom = None
        self._did_command_drag = False
        self._moved = False
        self._update_tip()

    def _update_tip(self):
        """The chip's tooltip: its name and every way it reacts to the mouse
        (mousePressEvent, _start_shortcut_drag, mouseDoubleClickEvent,
        _context_menu). Refreshed on rename so the name stays current."""
        self.setToolTip(self.tr(
            "{0}\n"
            "• Double-click: open its tool, with its preset if it has one\n"
            "• Drag onto an image: run it on that image with its preset\n"
            "• Drag onto empty canvas: move it\n"
            "• Ctrl/Shift+click: add it to or remove it from the selection\n"
            "• Right-click: run, edit or clear the preset, rename, delete"
        ).format(self.text()))

    # --- Preset helpers (QSettings) -------------------------------------
    def _preset_key(self) -> str:
        # per-instance key
        return f"presets/shortcuts/{self.sid}"

    def _load_preset(self) -> Optional[dict]:
        s = getattr(self._mgr, "settings", QSettings())
        raw = s.value(self._preset_key(), "", type=str) or ""
        if raw:
            try:
                return json.loads(raw)
            except Exception:
                pass
        # fallback: legacy per-command preset if instance hasn’t been saved yet
        legacy = s.value(f"presets/{self.command_id}", "", type=str) or ""
        if legacy:
            try:
                return json.loads(legacy)
            except Exception:
                pass
        return None

    def _save_preset(self, preset: Optional[dict]):
        s = getattr(self._mgr, "settings", QSettings())
        if preset is None:
            s.remove(self._preset_key())
        else:
            s.setValue(self._preset_key(), json.dumps(preset))
        s.sync()

    # --- Context menu (run / preset / delete) ----------------------------
    def _context_menu(self, pos):
        m = QMenu(self)
        # Run = double-click: opens the tool with this chip's preset, if it has one
        m.addAction(self.tr("Run"), self._run_with_preset)
        m.addSeparator()
        m.addAction(self.tr("Edit Preset…"), self._edit_preset_ui)
        m.addAction(self.tr("Clear Preset"), lambda: self._save_preset(None))
        m.addAction(self.tr("Rename…"), self._rename)                    # ← NEW
        m.addSeparator()
        m.addAction(self.tr("Move to Icon Table"), self._move_to_icon_table)
        m.addAction(self.tr("Delete"), self._delete)
        m.exec(self.mapToGlobal(pos))

    def _move_to_icon_table(self):
        """Put this shortcut, with its name and preset, in the Function Icon
        Table and take it off the workspace."""
        from setiastro.saspro.icon_table import move_chip_to_icon_table
        payload = {"command_id": self.command_id,
                   "preset": self._own_preset() or self._load_preset() or {},
                   "name": self.text()}
        if move_chip_to_icon_table(self, payload):
            self._mgr.delete_by_id(self.sid, persist=True)

    def _rename(self):
        current = self.text()
        new_name, ok = QInputDialog.getText(self, self.tr("Rename Shortcut"), self.tr("Name:"), text=current)
        if not ok or not new_name.strip():
            return
        self.setText(new_name.strip())
        self._update_tip()
        self._mgr.update_label(self.sid, new_name.strip())   # ← was self.shortcut_id

    def _edit_preset_ui(self):
        cid = self.command_id
        cur = self._load_preset() or {}
        if _has_preset_editor_for_command(cid):
            result = _open_preset_editor_for_command(self, cid, cur)
            if result is None:
                return      # Cancel in the editor: nothing changes
            self._save_preset(result)
            QMessageBox.information(self, self.tr("Preset saved"), self.tr(
                "Preset stored on this shortcut. Drag the shortcut onto an image to run it there with these settings."))
            return

        # Fallback (no editor for this command): JSON editor
        raw = json.dumps(cur or {}, indent=2)
        while True:
            text, ok = QInputDialog.getMultiLineText(self, self.tr("Edit Preset (JSON)"), self.tr("Preset:"), raw)
            if not ok:
                return
            try:
                preset = json.loads(text or "{}")
                if not isinstance(preset, dict):
                    raise ValueError(self.tr("Preset must be a JSON object"))
            except Exception as e:
                # Back into the editor with the text as typed, so the fix is one edit.
                from setiastro.saspro.widgets.action_prompt import Action, ask_action
                if ask_action(self, self.tr("Invalid JSON"), str(e), [
                        Action("edit", self.tr("Fix the JSON"), "recommended",
                               self.tr("Reopens the editor with your text, to correct it.")),
                    ]) != "edit":
                    return
                raw = text
                continue
            self._save_preset(preset)
            QMessageBox.information(self, self.tr("Preset saved"), self.tr(
                "Preset stored on this shortcut. Drag the shortcut onto an image to run it there with these settings."))
            return


    def _start_command_drag(self):
        md = QMimeData()
     
        md.setData(MIME_CMD, _pack_cmd_payload(
            self.command_id, self._load_preset() or {}, name=self.text()))
        drag = QDrag(self)
        drag.setMimeData(md)
        pm = self.icon().pixmap(32, 32)
        if pm.isNull():
            pm = QPixmap(32, 32); pm.fill(Qt.GlobalColor.darkGray)
        drag.setPixmap(pm)
        drag.setHotSpot(pm.rect().center())
        drag.exec(Qt.DropAction.CopyAction)
        self._did_command_drag = True

    # --- Mouse handlers --------------------------------------------------
    def mousePressEvent(self, e: QMouseEvent):
        if e.button() == Qt.MouseButton.LeftButton:
            mods = QApplication.keyboardModifiers()

            if mods & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier):
                self._mgr.toggle_select(self.sid)
                return

            if self.sid not in self._mgr.selected:
                self._mgr.select_only(self.sid)

            self._dragging = True
            self._press_pos = e.globalPosition().toPoint()

        super().mousePressEvent(e)

    def mouseMoveEvent(self, e: QMouseEvent):
        if (self._dragging
                and self._press_pos is not None
                and (e.buttons() & Qt.MouseButton.LeftButton)
                and (e.globalPosition().toPoint() - self._press_pos).manhattanLength()
                    >= QApplication.startDragDistance()):
            self._dragging = False
            self._press_pos = None
            self._start_shortcut_drag()          # ONE real QDrag; the target decides
            return
        super().mouseMoveEvent(e)

    def mouseReleaseEvent(self, e: QMouseEvent):
        self._dragging = False
        self._press_pos = None
        super().mouseReleaseEvent(e)

    def _start_shortcut_drag(self):
        """
        Start ONE real drag from this canvas shortcut. No modifier required.

        The payload is understood by every existing MIME_CMD drop target:
          - a View                -> runs the command (ImageSubWindow.dropEvent)
          - a Function Bundle chip -> appends the step
          - the Workflow Assistant -> adds the step to a lane
        Plus MIME_SHORTCUT_MOVE (the sid), so dropping back on the empty canvas
        MOVES this icon instead of creating a duplicate.

        Multi-selection is a pure group MOVE: we omit MIME_CMD so a stray drop
        on a view/chip can't fire one command out of many - only the canvas,
        which reads MIME_SHORTCUT_MOVE, accepts it and shifts the whole group.
        """
        md = QMimeData()
        multi = len(self._mgr.selected) > 1

        if not multi:
            md.setData(MIME_CMD, _pack_cmd_payload(
                self.command_id, self._load_preset() or {}, name=self.text()))

        # Canvas reposition handshake (records which icon initiated the drag)
        md.setData(MIME_SHORTCUT_MOVE, self.sid.encode("utf-8"))

        drag = QDrag(self)
        drag.setMimeData(md)
        pm = self.icon().pixmap(32, 32)
        if pm.isNull():
            pm = QPixmap(32, 32); pm.fill(Qt.GlobalColor.darkGray)
        drag.setPixmap(pm)
        drag.setHotSpot(pm.rect().center())
        drag.exec(Qt.DropAction.CopyAction | Qt.DropAction.MoveAction,
                  Qt.DropAction.CopyAction)

    def mouseDoubleClickEvent(self, e: QMouseEvent):
        self._run_with_preset()

    def _run_with_preset(self):
        # Double-click / Run open the tool. If this shortcut carries a preset, route
        # through the preset-aware opener so the dialog is seeded (manual points,
        # correction mode, etc.); otherwise plain-trigger the QAction as before.
        preset = None
        try:
            preset = self._load_preset()
        except Exception:
            preset = None
        self._mgr.trigger_with_preset(self.command_id, preset)

    def _own_preset(self) -> Optional[dict]:
        """This chip's own saved preset, the one deleting the chip removes
        (not the legacy per-command fallback _load_preset may return), or None."""
        try:
            s = getattr(self._mgr, "settings", QSettings())
            raw = s.value(self._preset_key(), "", type=str) or ""
            p = json.loads(raw) if raw else None
        except Exception:
            return None
        return p if isinstance(p, dict) and p else None

    def _delete(self):
        # A chip with a saved preset loses it for good: ask first. Plain chips
        # (no preset) go without a prompt.
        if self._own_preset():
            from setiastro.saspro.widgets.action_prompt import Action, ask_action
            choice = ask_action(self, self.tr("Delete Shortcut"), self.tr(
                "Delete the shortcut \"{0}\"? Its saved preset is deleted with it "
                "and cannot be brought back.").format(self.text()), [
                    Action("delete", self.tr("Delete Shortcut"), "risky",
                           self.tr("Removes the shortcut and its preset.")),
                ], icon="warning", cancel_label=self.tr("Keep It"))
            if choice != "delete":
                return
        self._mgr.delete_by_id(self.sid, persist=True)       # ← was command_id


def _open_view_bundles_from_canvas(w):
    try:
        from setiastro.saspro.view_bundle import show_view_bundles
        mw = _find_main_window(w)
        show_view_bundles(mw)
    except Exception:
        pass

def _open_function_bundles_from_canvas(w):
    try:
        from setiastro.saspro.function_bundle import show_function_bundles
        mw = _find_main_window(w)
        show_function_bundles(mw)
    except Exception:
        pass

def _find_main_window(w):
    p = w.parent()
    while p is not None and not (hasattr(p, "doc_manager") or hasattr(p, "docman")):
        p = p.parent()
    return p

def shortcut_canvas_style() -> str:
    """The shortcut canvas's stylesheet. Re-applied on every theme change.

    Scoped by object name: a selector-less "background: transparent;" here
    cascaded to everything parented under the canvas -- preset dialogs,
    message boxes and menus opened from a chip -- and made their Button,
    Window and Base brushes transparent. Fusion paints a transparent button
    black (or see-through), so the Light theme showed dark text on black
    buttons (reported on 1.24.8, macOS). Only the canvas and its chips are
    meant to be see-through.

    Chip labels sit on the workspace backdrop, which is dark on every theme
    (#1e1e1e under the background image), so they keep the theme's button
    text only when that is light enough to read there.
    """
    text = QApplication.palette().buttonText().color()
    chip_color = "" if text.lightness() >= 128 else " color: #dcdcdc;"
    return ("QWidget#sas_shortcut_canvas { background: transparent; }\n"
            "QWidget#sas_shortcut_canvas > QToolButton {"
            f" background: transparent;{chip_color} }}")


# ---------- overlay canvas that sits on top of QMdiArea.viewport() ----------
class ShortcutCanvas(QWidget):
    def __init__(self, mgr: "ShortcutManager", parent: QWidget):
        super().__init__(parent)
        self._mgr = mgr
        self.setAcceptDrops(True)
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setObjectName("sas_shortcut_canvas")
        self.setStyleSheet(shortcut_canvas_style())
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, False)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground, True)
        self.setGeometry(parent.rect())
        parent.installEventFilter(self)   # keep in sync with viewport size
        
        # NEW: rubber-band selection
        self._rubber = QRubberBand(QRubberBand.Shape.Rectangle, self)
        self._rubber_origin = None
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)  # to receive Delete/Ctrl+A  
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.DefaultContextMenu)      

    def eventFilter(self, obj, ev):
        # keep sized with the viewport -- unless a canvas owns our
        # geometry, in which case we are the size of the whole workspace
        # and it decides where we sit.
        if obj is self.parent() and ev.type() == ev.Type.Resize:
            canvas = getattr(getattr(self._mgr, "mdi", None), "canvas", None)
            if canvas is None:
                self.setGeometry(self.parent().rect())
            else:
                canvas.schedule_refresh()
            try:
                self._mgr.reflow_into_view()
            except Exception:
                pass
        return super().eventFilter(obj, ev)

    # --- rubber-band selection on empty space ---
    def mousePressEvent(self, e: QMouseEvent):
        if e.button() == Qt.MouseButton.LeftButton:
            local = e.position().toPoint()
            # If click hits no child (shortcut), start rubber-band
            if self.childAt(local) is None:
                self._rubber_origin = local
                self._rubber.setGeometry(QRect(self._rubber_origin, self._rubber_origin))
                self._rubber.show()
                # if no add/toggle mods, clear selection first
                if not (QApplication.keyboardModifiers() & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier)):
                    self._mgr.clear_selection()
                self.setFocus()
                e.accept()
                return
        super().mousePressEvent(e)

    def mouseMoveEvent(self, e: QMouseEvent):
        if self._rubber.isVisible() and self._rubber_origin is not None:
            rect = QRect(self._rubber_origin, e.position().toPoint()).normalized()
            self._rubber.setGeometry(rect)
            e.accept()
            return
        super().mouseMoveEvent(e)

    def mouseReleaseEvent(self, e: QMouseEvent):
        if self._rubber.isVisible() and self._rubber_origin is not None:
            rect = QRect(self._rubber_origin, e.position().toPoint()).normalized()
            mode = "add" if (QApplication.keyboardModifiers() & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier)) else "replace"
            self._rubber.hide()
            self._rubber_origin = None
            self._mgr.select_in_rect(rect, mode=mode)
            e.accept()
            return
        super().mouseReleaseEvent(e)

    # --- keyboard: Delete / Backspace / Ctrl+A ---
    def keyPressEvent(self, e: QKeyEvent):
        if e.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            self._delete_selected_confirmed()
            e.accept(); return
        if e.key() == Qt.Key.Key_A and (e.modifiers() & Qt.KeyboardModifier.ControlModifier):
            self._mgr.select_in_rect(self.rect(), mode="replace")
            e.accept(); return
        super().keyPressEvent(e)

    def _delete_selected_confirmed(self):
        """Delete key: delete the selected chips, asking first when any of them
        has a saved preset (it is deleted with the chip)."""
        chips = [w for w in (self._mgr.widgets.get(sid) for sid in list(self._mgr.selected))
                 if w is not None and not _is_dead(w)]
        if len(chips) == 1 and hasattr(chips[0], "_delete"):
            chips[0]._delete()          # its own prompt, if it has a preset
            return
        if any(getattr(w, "_own_preset", lambda: None)() for w in chips):
            from setiastro.saspro.widgets.action_prompt import Action, ask_action
            choice = ask_action(self, self.tr("Delete Shortcuts"), self.tr(
                "Delete the {0} selected shortcuts? The presets saved on them are "
                "deleted with them and cannot be brought back.").format(len(chips)), [
                    Action("delete", self.tr("Delete Shortcuts"), "risky",
                           self.tr("Removes the selected shortcuts and their presets.")),
                ], icon="warning", cancel_label=self.tr("Keep Them"))
            if choice != "delete":
                return
        self._mgr.delete_selected()

    def dragEnterEvent(self, e):
        md = e.mimeData()
        if (md.hasFormat(MIME_ACTION) or md.hasFormat(MIME_CMD)
                or md.hasFormat(MIME_SHORTCUT_MOVE) or self._md_has_openable_urls(md)):
            self.raise_()
            e.acceptProposedAction()
        else:
            e.ignore()

    def _top_subwindow_at(self, pos: QPoint) -> QMdiSubWindow | None:
        """The front-most view under `pos`, a point in THIS overlay's coordinates.

        Those are canvas coordinates, not the viewport's: mdi_canvas places
        the overlay at minus the pan offset, while a subwindow's geometry is
        in viewport coordinates. Compared unmapped, a drop on a panned
        workspace looked a whole pan away from the cursor, found no view
        there and moved the chip behind the view instead (2.1.3 report: works
        on one view, falls through on another, depending on the pan) -- or
        ran the command on whichever view sat that far down or right."""
        vp_pos = self.mapToParent(pos)
        # Use the correct enum for PyQt6, fall back gracefully if unavailable
        try:
            order_enum = QMdiArea.WindowOrder  # PyQt6
            swlist = self._mgr.mdi.subWindowList(order_enum.StackingOrder)
        except Exception:
            # Fallback for older bindings
            swlist = self._mgr.mdi.subWindowList()

        # Iterate from front-most to back-most (StackingOrder is typically back->front)
        for sw in reversed(swlist):
            if not sw.isVisible():
                continue
            # QMdiSubWindow geometry is in the viewport's coordinate space
            if sw.geometry().contains(vp_pos):
                return sw
        return None

    def _forward_command_drop(self, e) -> bool:
        from PyQt6.QtWidgets import QApplication
        md = e.mimeData()
        if not md.hasFormat(MIME_CMD):
            return False
        sw = self._top_subwindow_at(e.position().toPoint())
        if sw is None:

            return False
        try:
            raw = bytes(md.data(MIME_CMD))
            payload = _unpack_cmd_payload(raw)  # your existing helper

        except Exception as ex:

            return False
        self._mgr.apply_command_to_subwindow(sw, payload)
        e.acceptProposedAction()
        return True


    def dragMoveEvent(self, e):
        md = e.mimeData()
        if (md.hasFormat(MIME_ACTION) or md.hasFormat(MIME_CMD)
                or md.hasFormat(MIME_SHORTCUT_MOVE) or self._md_has_openable_urls(md)):
            e.acceptProposedAction()
        else:
            e.ignore()

    def dragLeaveEvent(self, e):
        self.lower()                           # restore
        super().dragLeaveEvent(e)

    def dropEvent(self, e):
        md = e.mimeData()

        # 1) route function/preset drops to the front-most subwindow under cursor
        if self._forward_command_drop(e):
            self.lower()
            return

        # 1.5) an EXISTING canvas shortcut dropped on empty canvas → MOVE it
        #      (don't fall through to the create-shortcut path, which would
        #      duplicate it). We only reach here when 1) found no view under
        #      the cursor, i.e. this really is an empty-canvas drop.
        if md.hasFormat(MIME_SHORTCUT_MOVE):
            try:
                sid = bytes(md.data(MIME_SHORTCUT_MOVE)).decode("utf-8")
            except Exception:
                sid = ""
            if sid:
                self._mgr.move_shortcut_group_to(sid, e.position().toPoint())
                e.acceptProposedAction()
                self.lower()
                return

        # 2) command-only drops (no MIME_ACTION) → create a shortcut with preset
        #    This is used by History Explorer Alt+drag.
        if md.hasFormat(MIME_CMD) and not md.hasFormat(MIME_ACTION):
            try:
                raw = bytes(md.data(MIME_CMD))
                payload = _unpack_cmd_payload(raw)
            except Exception:
                payload = None

            if isinstance(payload, dict) and payload.get("command_id"):
                self._mgr.add_shortcut_from_payload(payload, e.position().toPoint())
                e.acceptProposedAction()
                self.lower()
                return

        # 3) desktop shortcut creation (MIME_ACTION) → create a button (no preset)
        if md.hasFormat(MIME_ACTION):
            act_id = bytes(md.data(MIME_ACTION)).decode("utf-8")
            self._mgr.add_shortcut(act_id, e.position().toPoint())
            e.acceptProposedAction()
            self.lower()
            return

        # 4) Files / folders from Explorer or Finder → open them
        if self._md_has_openable_urls(md):
            if self.open_dropped_files(md):
                e.acceptProposedAction()
            else:
                e.ignore()
            self.lower()
            return
        self.lower()
        e.ignore()

    def open_dropped_files(self, md) -> bool:
        """Open the image files in a drop (and those inside dropped folders),
        through File > Open's own routine, and offer to add dropped .py files
        to the Scripts menu (Scripts > Add Script...'s routine). Views send
        their file drops here too (subwindow.ImageSubWindow). False if nothing
        could be opened."""
        paths = self._collect_openable_files_from_urls(md)
        scripts = self._dropped_scripts(md)
        mw = self._mgr.mw
        opener = getattr(mw, "_open_image_paths", None)
        adder = getattr(getattr(mw, "scriptman", None), "add_script_files", None)
        handled = False
        # Opened after the drop returns: Explorer and Finder wait inside the
        # drop until it does, so a big file or an error box would freeze them.
        # (Opening inline here also let one unreadable file raise out of the
        # drop -- a crash box -- and skip every file after it.)
        if paths and callable(opener):
            QTimer.singleShot(0, lambda: opener(paths))
            handled = True
        if scripts and callable(adder):
            QTimer.singleShot(0, lambda: adder(scripts))
            handled = True
        return handled

    @staticmethod
    def _dropped_scripts(md) -> list[str]:
        """.py files dropped themselves (a dropped folder's .py files are not
        scripts someone meant to add)."""
        if not md.hasUrls():
            return []
        out = []
        for u in md.urls():
            if not u.isLocalFile():
                continue
            p = u.toLocalFile()
            if (p.lower().endswith(".py") and os.path.isfile(p)
                    and not is_appledouble(p)):
                out.append(p)
        return out

    def contextMenuEvent(self, e):
        menu = QMenu(self)
        sel_count = len(self._mgr.selected)
        has_sel = sel_count > 0
        has_multi = sel_count > 1
        has_three = sel_count > 2

        # Same as Ctrl+V, minus the text-box check (a right-click on the
        # canvas means "here", even while a search box keeps focus): an
        # image, copied files, or text as a table. Greyed out when the
        # clipboard holds none of those.
        mw = getattr(self._mgr, "mw", None)
        a_paste = menu.addAction(
            self.tr("Paste from Clipboard") + "\t"
            + QKeySequence(QKeySequence.StandardKey.Paste).toString(QKeySequence.SequenceFormat.NativeText))
        if mw is not None and hasattr(mw, "_paste_clipboard_to_workspace"):
            a_paste.triggered.connect(mw._paste_clipboard_to_workspace)
            a_paste.setEnabled(bool(mw._clipboard_can_paste()))
        else:
            a_paste.setEnabled(False)
        menu.addSeparator()

        a_del = menu.addAction(self.tr("Delete Selected"), self._mgr.delete_selected)
        a_del.setEnabled(has_sel)

        a_clr = menu.addAction(self.tr("Clear Selection"), self._mgr.clear_selection)
        a_clr.setEnabled(has_sel)

        if has_multi:
            menu.addSeparator()

            layout_menu = menu.addMenu(self.tr("Organize Selected"))
            layout_menu.addAction(self.tr("Make Neat Row"), lambda: self._mgr.make_neat_row(16))
            layout_menu.addAction(self.tr("Make Neat Column"), lambda: self._mgr.make_neat_column(16))

            menu.addSeparator()

            align_menu = menu.addMenu(self.tr("Align Selected"))
            align_menu.addAction(self.tr("Align Left"), self._mgr.align_selected_left)
            align_menu.addAction(self.tr("Align Right"), self._mgr.align_selected_right)
            align_menu.addAction(self.tr("Align Top"), self._mgr.align_selected_top)
            align_menu.addAction(self.tr("Align Bottom"), self._mgr.align_selected_bottom)

            # Keep these if you still want them, but they're less useful
            align_menu.addSeparator()
            align_menu.addAction(self.tr("Align Centers Vertically"), self._mgr.align_selected_vcenter)
            align_menu.addAction(self.tr("Align Centers Horizontally"), self._mgr.align_selected_hcenter)

            distribute_menu = menu.addMenu(self.tr("Distribute Selected"))
            a_dist_h = distribute_menu.addAction(
                self.tr("Distribute Horizontally"),
                self._mgr.distribute_selected_horizontally
            )
            a_dist_v = distribute_menu.addAction(
                self.tr("Distribute Vertically"),
                self._mgr.distribute_selected_vertically
            )
            a_dist_h.setEnabled(has_three)
            a_dist_v.setEnabled(has_three)

        menu.addSeparator()
        menu.addAction(self.tr("View Bundles…"), lambda: _open_view_bundles_from_canvas(self))
        menu.addAction(self.tr("Function Bundles…"), lambda: _open_function_bundles_from_canvas(self))
        # Teach how shortcuts get here (dropEvent): no menu entry makes one
        menu.addSeparator()
        tip = menu.addAction(self.tr("Tip: drag a toolbar button or a tool window's grip here to create a desktop shortcut"))
        tip.setEnabled(False)
        menu.exec(e.globalPos())


    def mouseDoubleClickEvent(self, e):
        # If user double-clicks empty canvas area, forward to MDI's handler
        if e.button() == Qt.MouseButton.LeftButton:
            local = e.position().toPoint()
            if self.childAt(local) is None:
                try:
                    # Reuse your existing connection: mdi.backgroundDoubleClicked -> open_files
                    self._mgr.mdi.backgroundDoubleClicked.emit()
                except Exception:
                    pass
                e.accept()
                return
        super().mouseDoubleClickEvent(e)

    def _is_openable_path(self, path: str) -> bool:
        return path.lower().endswith(OPENABLE_ENDINGS) and not is_appledouble(path)

    def _md_has_openable_urls(self, md) -> bool:
        if not md.hasUrls():
            return False
        for u in md.urls():
            if not u.isLocalFile():
                continue
            p = u.toLocalFile()
            if os.path.isdir(p):
                return True  # we'll scan it on drop
            if self._is_openable_path(p):
                return True
            if p.lower().endswith(".py") and not is_appledouble(p):
                return True  # a script: offered for the Scripts menu
        return False

    def _collect_openable_files_from_urls(self, md) -> list[str]:
        files: list[str] = []
        if not md.hasUrls():
            return files
        for u in md.urls():
            if not u.isLocalFile():
                continue
            p = u.toLocalFile()
            if os.path.isdir(p):
                # recurse folder for matching files
                for root, _, names in os.walk(p):
                    for name in names:
                        fp = os.path.join(root, name)
                        if self._is_openable_path(fp):
                            files.append(fp)
            else:
                if self._is_openable_path(p):
                    files.append(p)
        return files


class ShortcutManager:
    def __init__(self, mdi_area, main_window):
        # mdi_area should be your QMdiArea; we attach to its viewport
        self.mdi = mdi_area
        self.mw = main_window
        self.registry: Dict[str, QAction] = {}
        self.canvas = ShortcutCanvas(self, self.mdi.viewport())
        self.canvas.lower()  # keep below subwindows (raise() if you want pinned-on-top)
        self.canvas.show()
        self.widgets: Dict[str, ShortcutButton] = {}
        self.settings = QSettings()  # shared settings store for positions + presets
        self.selected: set[str] = set()  # ← set of shortcut_ids

        # --- persistence safety flags ---
        self._loading = False           # True while load_shortcuts() runs (suppresses saves)
        self._allow_empty_save = False  # True only for intentional clear / delete-all

    # ---- registry ----
    def register_action(self, command_id: str, action: QAction):
        action.setProperty("command_id", command_id)
        if not action.objectName():
            action.setObjectName(command_id)

        # Ensure action shortcuts work even if focus is in child widgets / MDI
        action.setShortcutContext(Qt.ShortcutContext.ApplicationShortcut)

        self.registry[command_id] = action

        # Apply saved keybind if present
        kb = self._load_keybinds().get(command_id)
        if kb:
            action.setShortcut(QKeySequence(kb))

    def find_keybind_conflicts(self) -> dict[str, list[str]]:
        # returns {"Ctrl+Alt+K": ["script:...", "stat_stretch"], ...}
        conflicts = {}
        for cid, act in self.registry.items():
            ks = act.shortcut().toString()
            if not ks:
                continue
            conflicts.setdefault(ks, []).append(cid)
        return {k:v for k,v in conflicts.items() if len(v) > 1}

    def trigger(self, command_id: str):
        act = self.registry.get(command_id)
        if act:
            act.trigger()

    def trigger_with_preset(self, command_id: str, preset: dict | None):
        """
        Like trigger(), but if a preset is present AND the command has a
        preset-aware opener, route through the opener so the tool dialog is
        seeded (settings, correction mode, manual points, etc.). Falls back
        to a plain QAction trigger when there's no preset or no opener.

        This is what makes double-clicking a desktop shortcut honor the preset
        it carries — the plain QAction (e.g. _open_abe_tool) builds a bare
        dialog and never sees the preset.
        """
        if not preset:
            return self.trigger(command_id)

        opener = _preset_opener_for_command(command_id)
        if opener is None:
            return self.trigger(command_id)

        try:
            opener(self.mw, preset)
            return
        except Exception as ex:
            self._debug(f"trigger_with_preset({command_id!r}) opener failed: {ex!r}; falling back to plain trigger")
            return self.trigger(command_id)

    def _on_widget_destroyed(self, sid: str):
        # Called from QObject.destroyed — never touch the widget, just clean maps.
        #
        # Defensive sid-identity guard: pop ONLY if the widget currently
        # tracked at `sid` is the one actually being destroyed. Qt's
        # destroyed signal fires from the widget being destroyed, so
        # self.sender() points at it (even though its C++ side is going
        # away); comparing by identity to the current dict entry means a
        # stale deferred-destroy call can never accidentally evict a
        # newer widget that happens to share the sid.
        #
        # The main clear() path disconnects these signals before scheduling
        # deletion, so this guard is normally redundant. It's here as a
        # catch-all for any future deferred-delete site that forgets.
        current = self.widgets.get(sid)
        try:
            sender = self.sender()
        except Exception:
            sender = None
        if current is None or sender is None or current is sender:
            self.widgets.pop(sid, None)
            self.selected.discard(sid)
        else:
            # Stale callback for a sid that's since been reassigned. Leave
            # the current entry alone.
            try:
                self._debug(f"_on_widget_destroyed: stale callback for sid={sid}, "
                            f"current widget is a different object; ignoring.")
            except Exception:
                pass

    def _home_offset(self) -> QPoint:
        """Room the canvas has inserted at its home corner.

        A view dragged left of the workspace's top-left corner makes the
        canvas grow there, and because chips are stored in canvas
        coordinates, every chip's number goes up by the same amount
        (mdi_canvas.CanvasController.home_shift). It is bookkeeping, not a
        placement anyone made, so it comes back out before a position is
        written anywhere.
        """
        try:
            canvas = getattr(self.mdi, "canvas", None)
            if canvas is not None:
                return canvas.home_shift()
        except Exception:
            pass
        return QPoint(0, 0)

    def _collect_live_items(self) -> list[dict]:
        """
        Collect visible shortcut widgets into a serializable list.

        For each shortcut we also try to inline its preset (if any) so that
        function bundles and other per-instance presets can be exported.
        """
        shift = self._home_offset()
        data = []
        for sid, w in list(self.widgets.items()):
            if _is_dead(w):
                self.widgets.pop(sid, None)
                self.selected.discard(sid)
                continue
            try:
                if not w.isVisible():
                    continue

                # Persist the user's intended position, not a temporarily
                # clamped one, so saving while the window is shrunk doesn't bake
                # the squashed layout in. Same for room inserted at the
                # canvas's home corner.
                p = getattr(w, "_desired_pos", None) or w.pos()
                item = {
                    "id": sid,
                    "command_id": getattr(w, "command_id", None),
                    "label": w.text(),
                    "x": max(0, int(p.x()) - shift.x()),
                    "y": max(0, int(p.y()) - shift.y()),
                }

                # Try to inline per-instance preset
                preset = None
                try:
                    if hasattr(w, "_load_preset"):
                        preset = w._load_preset()
                except Exception:
                    preset = None

                if isinstance(preset, dict) and preset:
                    item["preset"] = preset

                data.append(item)
            except RuntimeError:
                self.widgets.pop(sid, None)
                self.selected.discard(sid)

        # Debug: summarize what we collected
        try:
            summary = []
            for it in data:
                cid = it.get("command_id")
                has_preset = "preset" in it
                summary.append(f"{cid!r} preset={has_preset}")
            self._debug(f"_collect_live_items: {len(data)} item(s): " + ", ".join(summary))
        except Exception:
            pass

        return data

    def _export_function_bundles_for_shortcuts(self) -> dict | None:
        """
        Ask pro.function_bundle for function bundle defs + chip layout
        so we can embed them into the .sass export.
        """
        try:
            from setiastro.saspro.function_bundle import export_function_bundles_payload
        except Exception:
            return None
        try:
            fb = export_function_bundles_payload()
            if isinstance(fb, dict):
                return fb
        except Exception:
            pass
        return None

    def _import_function_bundles_for_shortcuts(self, payload: dict | None, replace_existing: bool):
        """
        Restore function bundle defs + chips after a .sass import.
        """
        if not isinstance(payload, dict):
            return
        try:
            from setiastro.saspro.function_bundle import import_function_bundles_payload
        except Exception:
            return
        try:
            mw = getattr(self, "mw", None)
            import_function_bundles_payload(payload, mw, replace_existing=replace_existing)
        except Exception:
            pass


    def _debug(self, msg: str):
        """Best-effort debug logging for shortcuts."""
        try:
            # Prefer main window log if available
            if hasattr(self.mw, "_log") and callable(self.mw._log):
                self.mw._log(f"[Shortcuts] {msg}")
                return
        except Exception:
            pass
        # Fallback to stdout
        try:
            print(f"[Shortcuts] {msg}")
        except Exception:
            pass


    # ---------- New: export/import ----------
    def export_to_file(self, file_path: str) -> tuple[bool, str]:
        try:
            fp = self._ensure_ext(file_path, ".sass")

            items = self._collect_live_items()
            payload = {
                "kind": SASS_KIND,
                "version": SASS_VER,
                "exported_at": int(time.time()),
                "items": items,
            }

            # NEW: include function bundles + chip layout if available
            fb_payload = self._export_function_bundles_for_shortcuts()
            if fb_payload is not None:
                payload["function_bundles"] = fb_payload

            Path(fp).write_text(json.dumps(payload, indent=2), encoding="utf-8")

            # optional debug
            try:
                self._debug(f"export_to_file → {fp}, shortcuts={len(items)}, "
                            f"fb_bundles={len((fb_payload or {}).get('bundles', []))}")
            except Exception:
                pass

            return True, fp
        except Exception as e:
            try:
                self._debug(f"export_to_file FAILED: {e}")
            except Exception:
                pass
            return False, str(e)

    def import_from_file(self, file_path: str, *, replace_existing: bool = False) -> tuple[bool, str]:
        try:
            txt = Path(file_path).read_text(encoding="utf-8")
            obj = json.loads(txt)

            fb_payload = None

            # Basic validation (accepts legacy raw arrays too)
            if isinstance(obj, dict) and obj.get("kind") == SASS_KIND:
                items = obj.get("items", [])
                fb_payload = obj.get("function_bundles")
            elif isinstance(obj, list):
                # legacy: straight array of items (no function bundle info)
                items = obj
            else:
                return False, "File is not a SAS shortcuts file."

            # optional debug
            try:
                self._debug(
                    f"import_from_file ← {file_path}, items={len(items)}, "
                    f"has_fb={isinstance(fb_payload, dict)}, replace_existing={replace_existing}"
                )
            except Exception:
                pass

            if replace_existing:
                self.clear()  # clears both UI + settings keys, keeps manager ready

            # Suppress intermediate saves while we build the shortcut set.
            # Without this guard, add_shortcut() calls save_shortcuts() after
            # every single item, and each of those saves reads w.pos(). If
            # anything triggers reflow_into_view() between items (a file-
            # dialog teardown, a transient resize), already-added widgets
            # end up at clamped positions and get persisted that way. By
            # flipping _loading we route all persistence to the single
            # save_shortcuts() call at the end, which now uses _desired_pos.
            self._loading = True
            try:
                for it in items:
                    cid = it.get("command_id")
                    if not cid:
                        continue
                    sid    = it.get("id") or uuid.uuid4().hex
                    x      = int(it.get("x", 10))
                    y      = int(it.get("y", 10))
                    label  = it.get("label") or self._default_label_for(cid)

                    # add_shortcut may hand us a fresh sid if the file's sid
                    # was already live on the canvas (merge-mode collision);
                    # use the returned sid for the preset lookup so it lands
                    # on the shortcut we actually just created.
                    # Replacing: the file's own layout, put back exactly.
                    # Merging: nudge off the chips already on the canvas.
                    actual_sid = self.add_shortcut(
                        cid, QPoint(x, y), label=label, shortcut_id=sid,
                        exact=replace_existing,
                    ) or sid

                    # Restore the inlined per-instance preset (written by
                    # _collect_live_items on export) so a .sass round-trip keeps it.
                    pr = it.get("preset")
                    if isinstance(pr, dict) and pr:
                        w = self.widgets.get(actual_sid)
                        if w and not _is_dead(w):
                            try:
                                w._save_preset(pr)
                            except Exception:
                                pass
            finally:
                self._loading = False

            # If the file was exported from a larger canvas than the current
            # one, some shortcuts were just placed off-screen. Clamp them
            # into the viewport for display, keeping _desired_pos untouched
            # so they spring back when the window is enlarged again.
            try:
                self.reflow_into_view()
            except Exception:
                pass

            # Persist shortcuts to QSettings (single write, using _desired_pos)
            self.save_shortcuts()

            # NEW: Restore function bundle definitions + chips
            self._import_function_bundles_for_shortcuts(fb_payload, replace_existing=replace_existing)

            return True, "OK"
        except Exception as e:
            try:
                self._debug(f"import_from_file FAILED: {e}")
            except Exception:
                pass
            return False, str(e)

    def _icon_for_command(self, command_id: str, act: QAction | None) -> QIcon:
        # 1) Prefer the QAction icon (works for built-in tools and scripts if set)
        if act is not None:
            try:
                ico = act.icon()
                if ico is not None and not ico.isNull():
                    return ico
            except Exception:
                pass

            # 2) Optional: if the action carries a script_icon_path property, use it
            try:
                p = act.property("script_icon_path")
                if isinstance(p, str) and p.strip() and Path(p).exists():
                    return QIcon(p.strip())
            except Exception:
                pass

        # 3) Fallback for scripts: use the generic SCRIPT icon
        if isinstance(command_id, str) and command_id.startswith("script:"):
            try:
                ic = _get_icons()
                if ic is not None and hasattr(ic, "SCRIPT"):
                    v = ic.SCRIPT
                    return v if isinstance(v, QIcon) else QIcon(str(v))
            except Exception:
                pass

        return QIcon()


    # ---------- utils ----------
    def _ensure_ext(self, path: str, ext: str) -> str:
        p = Path(path)
        if p.suffix.lower() != ext.lower():
            p = p.with_suffix(ext)
        return str(p)

    # ---- CRUD for shortcuts --------------------------------------------
    def _default_label_for(self, command_id: str) -> str:
        act = self.registry.get(command_id)
        if not act:
            return command_id
        return (act.text() or act.toolTip() or command_id).strip() or command_id

    def _find_free_position(self, w: QWidget, pos: QPoint) -> QPoint:
        """Return a point near `pos` where a widget of w's size will not
        overlap any existing shortcut. If `pos` is already free the point
        is returned unchanged; otherwise we cascade outward (diagonally
        first, then axis-aligned, then anti-diagonal) in widget-sized
        steps, keeping candidates inside the viewport when it's realized.
        Falls back to `pos` after a bounded search so we never spin."""
        size = w.size()
        others = [o.geometry() for sid, o in self.widgets.items()
                  if not _is_dead(o) and o is not w]

        def collides(r: QRect) -> bool:
            return any(r.intersects(g) for g in others)

        if not collides(QRect(pos, size)):
            return QPoint(pos)

        step = max(24, max(size.width(), size.height()) // 2 + 8)
        vp = self._viewport_rect()
        has_vp = vp.width() > 0 and vp.height() > 0

        for i in range(1, 60):
            for dx, dy in (
                ( step * i,  step * i),  # down-right (classic cascade)
                ( step * i,         0),  # right
                (        0,  step * i),  # down
                (-step * i,  step * i),  # down-left
                ( step * i, -step * i),  # up-right
                (-step * i,         0),  # left
                (        0, -step * i),  # up
                (-step * i, -step * i),  # up-left
            ):
                cand = QPoint(pos.x() + dx, pos.y() + dy)
                if has_vp:
                    if (cand.x() < 0 or cand.y() < 0 or
                        cand.x() + size.width()  > vp.width() or
                        cand.y() + size.height() > vp.height()):
                        continue
                if not collides(QRect(cand, size)):
                    return cand

        # Give up gracefully. reflow_into_view() may still clamp this later.
        return QPoint(pos)

    def add_shortcut(self,
                     command_id: str,
                     pos: QPoint,
                     *,
                     label: Optional[str] = None,
                     shortcut_id: Optional[str] = None,
                     exact: bool = False) -> Optional[str]:
        """
        Always creates a NEW instance (multiple per command_id allowed).

        Returns the sid actually used, or None if the command is unknown.
        Callers that need to look the new widget back up (to attach a
        per-instance preset, for example) must use the returned sid, not
        the one they passed in — see the collision guard below.

        `exact`: put the chip at `pos` as given, for restoring a saved
        layout (startup, project load, a replacing import). New chips are
        nudged off occupied spots instead.
        """
        act = self.registry.get(command_id)
        if not act:
            return None

        sid = shortcut_id or uuid.uuid4().hex
        # Never let a caller-supplied id silently overwrite a live entry.
        # Doing so would leave the old QToolButton on the canvas as an
        # un-tracked child: still visible, still on top of the hit-test
        # stack, still eating mouse events — but gone from self.widgets,
        # which also hides it from _find_free_position's overlap check so
        # the replacement lands exactly on top of it. This is what makes
        # merged imports "swallow" clicks for the pre-existing shortcuts.
        while sid in self.widgets:
            sid = uuid.uuid4().hex
        lbl = (label or self._default_label_for(command_id)).strip() or command_id

        ico = self._icon_for_command(command_id, act)
        w = ShortcutButton(self, sid, command_id, ico, lbl, self.canvas)
        w.adjustSize()
        # Nudge off any existing shortcut this would land on top of (import
        # merge, repeated toolbar drops on the same spot, history drag onto
        # an occupied cell). User-initiated drags go through move_selected_by
        # and are left alone — if the user drops on top of another chip,
        # that's their call.
        #
        # A restored layout is never nudged: overlap there is the user's own
        # placement. Reported 2026-11-20: chips arranged in two columns on the
        # right came back scattered on every restart. Wherever two chip
        # rectangles touched (a long label reaches into the next column), the
        # load nudged one -- and load_shortcuts() runs before the window is
        # sized, so the only "free" spots on offer were inside Qt's default
        # 640x480 viewport. A chip saved at x=1785 came back at x=561, and that
        # spot became its remembered placement.
        free_pos = QPoint(pos) if exact else self._find_free_position(w, pos)
        w.move(free_pos)
        w._desired_pos = QPoint(free_pos)   # remember intended spot for reflow/persist
        w.show()

        # when the C++ object dies, clean maps using the SID
        w.destroyed.connect(lambda _=None, sid=sid: self._on_widget_destroyed(sid))

        self.widgets[sid] = w
        self.save_shortcuts()
        return sid

    def add_shortcut_from_payload(self, payload: dict, pos: QPoint):
        """
        Create desktop shortcut(s) from a command payload dropped on the canvas.

        - Normal payload {command_id, preset} → one shortcut.
        - Bundle payload {command_id:"function_bundle", steps:[...]} (a multi-row
          drag from History Explorer) → one shortcut PER step, cascaded from the
          drop point so they don't stack. Order = step order.
        """
        if not isinstance(payload, dict):
            return

        cid = payload.get("command_id") or payload.get("cid")
        if isinstance(cid, dict):            # a chip's {'command_id': {payload}} wrapping
            payload = cid
            cid = payload.get("command_id") or payload.get("cid")

        # A named function bundle (its chip, or its Function Icon Table item):
        # put that bundle's chip here
        if cid == "function_bundle" and payload.get("bundle_name"):
            try:
                from setiastro.saspro.function_bundle import place_function_bundle_chip
                if place_function_bundle_chip(self.mw, str(payload["bundle_name"]), pos):
                    return
            except Exception:
                pass

        # A view bundle: put its chip here
        if cid == "bundle":
            u = str(payload.get("bundle_uuid") or "")
            if u:
                try:
                    from setiastro.saspro.view_bundle import place_view_bundle_chip
                    place_view_bundle_chip(self.mw, u, pos)
                except Exception:
                    pass
            return

        # Multi: explode a function_bundle into one shortcut per step
        if cid == "function_bundle":
            steps = payload.get("steps")
            if isinstance(steps, list) and steps:
                self._add_shortcuts_from_steps(steps, pos)
            return

        if not isinstance(cid, str) or not cid:
            return

        preset = payload.get("preset") or {}
        if not isinstance(preset, dict):
            try:
                preset = dict(preset)
            except Exception:
                preset = {}

        # Normal single-shortcut creation; a name the drag carries (a renamed
        # Function Icon Table item) is kept
        sid = uuid.uuid4().hex
        label = str(payload.get("name") or "").strip() or self._default_label_for(cid)
        actual_sid = self.add_shortcut(cid, pos, label=label, shortcut_id=sid) or sid

        w = self.widgets.get(actual_sid)
        if w and not _is_dead(w):
            try:
                w._save_preset(preset)
            except Exception:
                pass

        self.save_shortcuts()

    def _add_shortcuts_from_steps(self, steps: list[dict], pos: QPoint):
        """One shortcut per bundle step, cascaded diagonally from the drop point."""
        dx = dy = 28  # cascade offset per shortcut, in px
        made = 0
        for st in steps:
            if not isinstance(st, dict):
                continue
            scid = st.get("command_id") or st.get("cid")
            # skip empties and a nested bundle (shouldn't happen, but be safe)
            if not isinstance(scid, str) or not scid or scid == "function_bundle":
                continue
            # only create if the command actually exists in the registry
            if self.registry.get(scid) is None:
                continue

            spreset = st.get("preset") or {}
            if not isinstance(spreset, dict):
                try:
                    spreset = dict(spreset)
                except Exception:
                    spreset = {}

            sid = uuid.uuid4().hex
            label = self._default_label_for(scid)
            step_pos = QPoint(pos.x() + dx * made, pos.y() + dy * made)
            actual_sid = self.add_shortcut(
                scid, step_pos, label=label, shortcut_id=sid
            ) or sid

            w = self.widgets.get(actual_sid)
            if w and not _is_dead(w):
                try:
                    w._save_preset(spreset)
                except Exception:
                    pass
            made += 1

        if made:
            self.save_shortcuts()


    def update_label(self, shortcut_id: str, new_label: str):
        w = self.widgets.get(shortcut_id)
        if w and not _is_dead(w):
            w.setText(new_label.strip())  # in case caller didn't already
            try:
                w._update_tip()
            except Exception:
                pass
        self.save_shortcuts()

    def get_action(self, command_id: str):
        return self.registry.get(command_id)

    # ---- persistence (QSettings JSON blob) ----
    def save_shortcuts(self):
        # GUARD 1: never persist while a load is in progress. During load,
        # add_shortcut() fires this repeatedly while self.widgets is still being
        # rebuilt — a save here could write a half-built (or empty) set.
        if self._loading:
            return

        # Store positions as they were placed, not as a workspace that
        # has grown at its home corner currently numbers them.
        shift = self._home_offset()

        data = []
        for sid, w in list(self.widgets.items()):
            if _is_dead(w):
                self.widgets.pop(sid, None)
                self.selected.discard(sid)
                continue
            try:
                # Do NOT filter on isVisible(): a freshly created shortcut whose
                # top-level window hasn't been shown yet reports not-visible and
                # would be silently dropped, persisting an empty/partial set.
                #
                # Persist the USER'S INTENDED position (_desired_pos), not the
                # live w.pos(). After a reflow clamp (viewport shrink), w.pos()
                # is the on-screen clamped position while _desired_pos still
                # holds the real placement. Saving w.pos() here slowly bakes
                # clamped positions into QSettings, which then leak into every
                # subsequent export and show up as "garbled" positions when
                # the file is re-imported into a differently-sized canvas.
                desired = getattr(w, "_desired_pos", None) or w.pos()
                data.append({
                    "id": sid,
                    "command_id": w.command_id,
                    "label": w.text(),
                    "x": max(0, int(desired.x()) - shift.x()),
                    "y": max(0, int(desired.y()) - shift.y()),
                })
            except RuntimeError:
                self.widgets.pop(sid, None)
                self.selected.discard(sid)

        # GUARD 2 (safety net): refuse to overwrite a non-empty stored set with an
        # empty one unless this empty state is an explicit clear/delete-all. This
        # is what actually prevents a transient startup race from wiping shortcuts.
        if not data and not self._allow_empty_save:
            try:
                existing = self.settings.value(SET_KEY_V2, "", type=str) or ""
                had_existing = bool(json.loads(existing)) if existing else False
            except Exception:
                had_existing = False
            if had_existing:
                self._debug("save_shortcuts: refusing to overwrite stored shortcuts with an empty set")
                return

        # Save new format and remove legacy
        self.settings.setValue(SET_KEY_V2, json.dumps(data))
        self.settings.remove(SET_KEY_V1)
        self.settings.sync()

    def load_shortcuts(self):
        self._loading = True
        migrated_v1 = False
        try:
            # try v2 first
            raw_v2 = self.settings.value(SET_KEY_V2, "", type=str) or ""
            if raw_v2:
                try:
                    arr = json.loads(raw_v2)
                    for entry in arr:
                        sid = entry.get("id") or uuid.uuid4().hex
                        cid = entry.get("command_id")
                        x = int(entry.get("x", 10))
                        y = int(entry.get("y", 10))
                        label = entry.get("label") or self._default_label_for(cid)
                        self.add_shortcut(cid, QPoint(x, y), label=label, shortcut_id=sid,
                                          exact=True)
                    return
                except Exception as e:
                    try:
                        self.mw._log(f"Shortcuts v2: failed to load ({e})")
                    except Exception:
                        pass

            # migrate v1 (positions only)
            raw_v1 = self.settings.value(SET_KEY_V1, "", type=str) or ""
            if not raw_v1:
                return
            try:
                arr = json.loads(raw_v1)
                for entry in arr:
                    cid = entry.get("id") or entry.get("command_id")  # old key was "id" = command_id
                    x = int(entry.get("x", 10))
                    y = int(entry.get("y", 10))
                    # each old entry becomes its own instance
                    sid = uuid.uuid4().hex
                    label = self._default_label_for(cid)
                    self.add_shortcut(cid, QPoint(x, y), label=label, shortcut_id=sid,
                                      exact=True)
                migrated_v1 = True
            except Exception as e:
                try:
                    self.mw._log(f"Shortcuts v1: failed to migrate ({e})")
                except Exception:
                    pass
        finally:
            self._loading = False
            # Persist the v1→v2 migration now that saving is re-enabled.
            if migrated_v1:
                self.save_shortcuts()


    def _load_keybinds(self) -> dict:
        raw = self.settings.value(KEYBINDS_KEY, "", type=str) or ""
        if not raw:
            return {}
        try:
            obj = json.loads(raw)
            return obj if isinstance(obj, dict) else {}
        except Exception:
            return {}

    def _save_keybinds(self, d: dict):
        self.settings.setValue(KEYBINDS_KEY, json.dumps(d))
        self.settings.sync()

    def set_keybind(self, command_id: str, keyseq: str | None):
        """
        keyseq: e.g. "Ctrl+Alt+K". If None/empty => clear binding.
        Applies immediately if action is registered.
        """
        d = self._load_keybinds()
        if keyseq and keyseq.strip():
            d[command_id] = keyseq.strip()
        else:
            d.pop(command_id, None)
        self._save_keybinds(d)

        act = self.registry.get(command_id)
        if act is not None:
            if keyseq and keyseq.strip():
                act.setShortcut(QKeySequence(keyseq.strip()))
                act.setShortcutContext(Qt.ShortcutContext.ApplicationShortcut)
            else:
                act.setShortcut(QKeySequence())

    def apply_command_to_subwindow(self, subwin, payload):
        """Apply a dragged command (or bundle) to the specific subwindow."""
        from PyQt6.QtWidgets import QApplication

        # --- normalize payload to a dict ---
        if isinstance(payload, (bytes, bytearray)):
            try:
                payload = json.loads(payload.decode("utf-8"))
            except Exception:
                print("[Shortcuts] apply_command_to_subwindow: invalid bytes payload", flush=True)
                QApplication.processEvents()
                return
        if not isinstance(payload, dict):
            print(f"[Shortcuts] apply_command_to_subwindow: non-dict payload {type(payload)}", flush=True)
            QApplication.processEvents()
            return

        print(f"[Shortcuts] apply_command_to_subwindow: subwin={subwin}, payload={payload!r}", flush=True)
        QApplication.processEvents()

        # --- flatten accidental nesting:
        cid = payload.get("command_id")
        if isinstance(cid, dict):
            payload = cid
            cid = payload.get("command_id")

        if not isinstance(cid, str) and isinstance(payload.get("command_id"), dict):
            payload = payload["command_id"]
            cid = payload.get("command_id")

        if not isinstance(cid, str) or not cid:
            print("[Shortcuts] apply_command_to_subwindow: no valid command_id", flush=True)
            QApplication.processEvents()
            return

        # --- function bundle handling ---
        if cid == "function_bundle":
            steps = payload.get("steps")
            inherit_target = bool(payload.get("inherit_target", True))
            print(f"[Shortcuts] function_bundle: {len(steps or [])} step(s), inherit_target={inherit_target}", flush=True)
            QApplication.processEvents()

            # If explicit steps are present (chip DnD / history replay payload),
            # run them INLINE via the normal command path (same as FunctionBundleDialog).
            if isinstance(steps, list) and steps:
                for i, st in enumerate(steps, start=1):
                    try:
                        scid = st.get("command_id")
                    except Exception:
                        scid = None
                    print(f"[Shortcuts]   inline step {i}/{len(steps)} → {scid!r}", flush=True)
                    QApplication.processEvents()
                    # Reuse the same target subwindow for each step
                    self.apply_command_to_subwindow(subwin, st)
                return

            # No inline steps → this is a true 'function_bundle' command (e.g. from Scripts),
            # so delegate to the central executor.
            try:
                from setiastro.saspro.function_bundle import run_function_bundle_command
                print("[Shortcuts] function_bundle: using run_function_bundle_command (no inline steps)", flush=True)
                QApplication.processEvents()

                try:
                    self.mdi.setActiveSubWindow(subwin)
                except Exception:
                    pass

                # The runner takes (ctx, preset). ctx needs .app and .active_subwindow();
                # the main window has neither, so wrap it in a ScriptContext pinned to
                # this drop target. Bundle fields may sit in payload["preset"] or at
                # the payload's top level.
                from setiastro.saspro.ops.scripts import ScriptContext
                ctx = ScriptContext(self.mw)
                ctx.active_subwindow = lambda sw=subwin: sw
                preset = dict(payload.get("preset") or {})
                for k in ("bundle_name", "name", "inherit_target", "targets"):
                    if k in payload and k not in preset:
                        preset[k] = payload[k]
                run_function_bundle_command(ctx, preset=preset)
                print("[Shortcuts] function_bundle: run_function_bundle_command finished", flush=True)
                QApplication.processEvents()
                return
            except Exception as ex:
                print(f"[Shortcuts] function_bundle: FAILED in central executor: {ex!r}", flush=True)
                QApplication.processEvents()
                return

        # --- primary path (unchanged) ---
        mw = self.mw
        try:
            if hasattr(mw, "_handle_command_drop"):
                print(f"[Shortcuts] forwarding cid={cid!r} to _handle_command_drop", flush=True)
                QApplication.processEvents()
                mw._handle_command_drop(payload, target_sw=subwin)
                return
        except Exception as ex:
            print(f"[Shortcuts] _handle_command_drop raised: {ex!r}, falling through", flush=True)
            QApplication.processEvents()

        # --- secondary paths (unchanged) ---
        w = getattr(subwin, "widget", None)
        target = w() if callable(w) else w
        preset = payload.get("preset") or {}

        if hasattr(target, "apply_command"):
            print(f"[Shortcuts] target.apply_command for cid={cid!r}", flush=True)
            QApplication.processEvents()
            target.apply_command(cid, preset)
            return
        if hasattr(mw, "apply_command_to_view"):
            print(f"[Shortcuts] mw.apply_command_to_view for cid={cid!r}", flush=True)
            QApplication.processEvents()
            mw.apply_command_to_view(target, cid, preset)
            return
        if hasattr(mw, "run_command"):
            print(f"[Shortcuts] mw.run_command for cid={cid!r}", flush=True)
            QApplication.processEvents()
            mw.run_command(cid, preset, view=target)
            return

        print(f"[Shortcuts] fallback QAction trigger for cid={cid!r}", flush=True)
        QApplication.processEvents()
        self.mdi.setActiveSubWindow(subwin)
        act = self.registry.get(cid if isinstance(cid, str) else str(cid))
        if act:
            act.trigger()


    # ---------- selection ----------
    def _apply_sel_visual(self, sid: str, on: bool):
        w = self.widgets.get(sid)
        if _is_dead(w):
            # Clean up any stale references
            self.widgets.pop(sid, None)
            self.selected.discard(sid)
            return
        try:
            if on:
                w.setStyleSheet("QToolButton { border: 2px solid #4da3ff; border-radius: 6px; padding: 2px; }")
            else:
                w.setStyleSheet("")
        except RuntimeError:
            # C++ object died between get() and call
            self.widgets.pop(sid, None)
            self.selected.discard(sid)

    def select_only(self, sid: str):
        self.clear_selection()
        self.selected.add(sid)
        self._apply_sel_visual(sid, True)

    def toggle_select(self, sid: str):
        if sid in self.selected:
            self.selected.remove(sid)
            self._apply_sel_visual(sid, False)
        else:
            self.selected.add(sid)
            self._apply_sel_visual(sid, True)

    def select_in_rect(self, rect: QRect, *, mode: str = "replace"):
        if mode == "replace":
            self.clear_selection()
        for sid, w in list(self.widgets.items()):
            if _is_dead(w):
                self.widgets.pop(sid, None)
                self.selected.discard(sid)
                continue
            if rect.intersects(w.geometry()):
                if sid not in self.selected:
                    self.selected.add(sid)
                    self._apply_sel_visual(sid, True)

    def _viewport_rect(self) -> QRect:
        try:
            return self.canvas.rect()
        except Exception:
            return QRect()

    def to_canvas(self, vp_pos: QPoint) -> QPoint:
        """A point in the MDI viewport, in the coordinates chips use.

        Those are canvas coordinates: mdi_canvas places the chip overlay at
        minus the pan offset, so a viewport point handed to add_shortcut()
        unmapped put the chip a whole pan away from it -- off screen on a
        panned workspace."""
        try:
            return self.canvas.mapFromParent(QPoint(vp_pos))
        except RuntimeError:
            return QPoint(vp_pos)

    def point_for_new_chip(self) -> QPoint:
        """Where a chip made from a menu or toolbar goes: under the mouse if
        it is over the workspace, else the middle of what is on screen."""
        vp = self.mdi.viewport()
        pos = vp.mapFromGlobal(QCursor.pos())
        if not vp.rect().contains(pos):
            pos = vp.rect().center()
        return self.to_canvas(pos)

    def _clamp_point_for_widget(self, w: QWidget, x: int, y: int) -> QPoint:
        rect = self._viewport_rect()
        max_x = max(0, rect.width() - w.width())
        max_y = max(0, rect.height() - w.height())
        return QPoint(max(0, min(int(x), max_x)), max(0, min(int(y), max_y)))

    def _move_widget_clamped(self, w: QWidget, x: int, y: int):
        if _is_dead(w):
            return
        try:
            w.move(self._clamp_point_for_widget(w, x, y))
            # an explicit (align/distribute) move is a fresh user placement
            w._desired_pos = QPoint(int(x), int(y))
        except RuntimeError:
            pass

    def reflow_into_view(self):
        """Keep every shortcut reachable when the viewport shrinks.

        Each chip remembers the position the user placed it at (``_desired_pos``);
        here we display it clamped to the current canvas bounds. Growing the
        viewport again restores the original spot, because clamping is a no-op
        once the desired position fits — so shrinking never permanently loses a
        chip's placement.
        """
        if getattr(self, "_loading", False):
            return
        rect = self._viewport_rect()
        if rect.width() <= 0 or rect.height() <= 0:
            return  # viewport not realized yet; a later resize will reflow
        for sid, w in list(self.widgets.items()):
            if _is_dead(w):
                continue
            desired = getattr(w, "_desired_pos", None)
            if desired is None:
                desired = w.pos()
                w._desired_pos = QPoint(desired)
            try:
                w.move(self._clamp_point_for_widget(w, desired.x(), desired.y()))
            except RuntimeError:
                pass

    def make_neat_row(self, spacing: int = 16):
        ws = self.selected_widgets()
        if len(ws) < 2:
            return

        # Keep visual left-to-right order
        ws = sorted(ws, key=lambda w: (w.x(), w.y()))

        # Use the top-most item as the row baseline
        top = min(w.y() for w in ws)
        x = min(w.x() for w in ws)

        for w in ws:
            self._move_widget_clamped(w, x, top)
            x += w.width() + int(spacing)

        self.save_shortcuts()
        self.canvas.update()

    def make_neat_column(self, spacing: int = 16):
        ws = self.selected_widgets()
        if len(ws) < 2:
            return

        # Keep visual top-to-bottom order
        ws = sorted(ws, key=lambda w: (w.y(), w.x()))

        # Use the left-most item as the column baseline
        left = min(w.x() for w in ws)
        y = min(w.y() for w in ws)

        for w in ws:
            self._move_widget_clamped(w, left, y)
            y += w.height() + int(spacing)

        self.save_shortcuts()
        self.canvas.update()

    def align_selected_left(self):
        ws = self.selected_widgets()
        if len(ws) < 2:
            return
        target = min(w.x() for w in ws)
        for w in ws:
            self._move_widget_clamped(w, target, w.y())
        self.save_shortcuts()
        self.canvas.update()

    def align_selected_right(self):
        ws = self.selected_widgets()
        if len(ws) < 2:
            return
        target = max(w.x() + w.width() for w in ws)
        for w in ws:
            self._move_widget_clamped(w, target - w.width(), w.y())
        self.save_shortcuts()
        self.canvas.update()

    def align_selected_top(self):
        ws = self.selected_widgets()
        if len(ws) < 2:
            return
        target = min(w.y() for w in ws)
        for w in ws:
            self._move_widget_clamped(w, w.x(), target)
        self.save_shortcuts()
        self.canvas.update()

    def align_selected_bottom(self):
        ws = self.selected_widgets()
        if len(ws) < 2:
            return
        target = max(w.y() + w.height() for w in ws)
        for w in ws:
            self._move_widget_clamped(w, w.x(), target - w.height())
        self.save_shortcuts()
        self.canvas.update()

    def align_selected_hcenter(self):
        ws = self.selected_widgets()
        if len(ws) < 2:
            return
        centers = [w.x() + (w.width() // 2) for w in ws]
        target = int(round(sum(centers) / len(centers)))
        for w in ws:
            self._move_widget_clamped(w, target - (w.width() // 2), w.y())
        self.save_shortcuts()
        self.canvas.update()

    def align_selected_vcenter(self):
        ws = self.selected_widgets()
        if len(ws) < 2:
            return
        centers = [w.y() + (w.height() // 2) for w in ws]
        target = int(round(sum(centers) / len(centers)))
        for w in ws:
            self._move_widget_clamped(w, w.x(), target - (w.height() // 2))
        self.save_shortcuts()
        self.canvas.update()

    def distribute_selected_horizontally(self):
        ws = self.selected_widgets()
        if len(ws) < 3:
            return

        ws = sorted(ws, key=lambda w: w.x())
        left = ws[0].x()
        right = ws[-1].x()
        span = right - left
        if span <= 0:
            return

        step = span / (len(ws) - 1)
        for i, w in enumerate(ws):
            self._move_widget_clamped(w, int(round(left + i * step)), w.y())

        self.save_shortcuts()
        self.canvas.update()

    def distribute_selected_vertically(self):
        ws = self.selected_widgets()
        if len(ws) < 3:
            return

        ws = sorted(ws, key=lambda w: w.y())
        top = ws[0].y()
        bottom = ws[-1].y()
        span = bottom - top
        if span <= 0:
            return

        step = span / (len(ws) - 1)
        for i, w in enumerate(ws):
            self._move_widget_clamped(w, w.x(), int(round(top + i * step)))

        self.save_shortcuts()
        self.canvas.update()

    def selected_widgets(self):
        out = []
        for sid in list(self.selected):
            w = self.widgets.get(sid)
            if _is_dead(w):
                self.widgets.pop(sid, None)
                self.selected.discard(sid)
                continue
            out.append(w)
        return out

    def clear_selection(self):
        """Clear current selection highlight without deleting shortcuts."""
        # Remove highlight from all currently selected items
        for sid in list(self.selected):
            try:
                self._apply_sel_visual(sid, False)
            except Exception:
                pass
        self.selected.clear()

        # Nudge repaint (optional but helps)
        try:
            self.canvas.update()
        except Exception:
            pass


    def clear(self):
        for sid, w in list(self.widgets.items()):
            try:
                if not _is_dead(w):
                    # CRITICAL: disconnect destroyed BEFORE scheduling the
                    # delete. deleteLater() is deferred — the actual Qt
                    # destruction fires one event-loop tick later and emits
                    # 'destroyed', which runs _on_widget_destroyed(sid) and
                    # pops that sid from self.widgets.
                    #
                    # If a REPLACE import follows clear() (same transaction,
                    # before the event loop runs), the import loop re-adds
                    # widgets AT THE SAME SIDS the .sass file carries — and
                    # a .sass file that was previously exported from this
                    # install carries exactly the sids we just scheduled
                    # for deletion. So the stale destroyed signals fire
                    # with sids that now point to BRAND-NEW widgets, pop
                    # them from self.widgets, and leave them as orphan
                    # QToolButtons: still parented to the canvas, still
                    # visible, still on top of the hit-test stack — but
                    # untracked. Hence the "corrupted icons, can't click,
                    # can't select" bug on import+Replace.
                    #
                    # Disconnecting here is the surgical fix: when the
                    # deferred destruction finally runs, no slot is attached,
                    # so no dict mutation happens. Individual deletions
                    # (delete_by_id) and normal widget lifecycle are
                    # unaffected — they pop by sid BEFORE deleteLater(),
                    # so a late destroyed call is a harmless no-op.
                    try:
                        w.destroyed.disconnect()
                    except Exception:
                        pass
                    w.hide()
                    try:
                        w.setParent(None)   # ← detach from canvas immediately
                    except Exception:
                        pass
                    w.deleteLater()
            except RuntimeError:
                pass
        self.widgets.clear()
        self.selected.clear()
        self.settings.setValue(SET_KEY_V2, "[]")
        self.settings.remove(SET_KEY_V1)
        self.settings.remove("presets/shortcuts")   # whole per-instance subtree
        self.settings.sync()
        try:
            self.canvas.update()  # nudge repaint
        except Exception:
            pass


    # ---------- group move / delete ----------
    def _group_bounds(self) -> QRect:
        rect = None
        for w in self.selected_widgets():
            rect = w.geometry() if rect is None else rect.united(w.geometry())
        return rect if rect is not None else QRect()

    def move_selected_by(self, dx: int, dy: int):
        if not self.selected:
            return
        # clamp whole group to canvas bounds so relative spacing stays intact
        group = self._group_bounds()
        vp = self.canvas.rect()
        min_dx = vp.left()  - group.left()
        max_dx = vp.right() - group.right()
        min_dy = vp.top()   - group.top()
        max_dy = vp.bottom()- group.bottom()
        dx = max(min_dx, min(dx, max_dx))
        dy = max(min_dy, min(dy, max_dy))
        if dx == 0 and dy == 0:
            return
        for w in self.selected_widgets():
            g = w.geometry()
            g.translate(dx, dy)
            w.setGeometry(g)
            w._desired_pos = QPoint(g.topLeft())   # user drag = new intended spot

    def move_shortcut_group_to(self, sid: str, pos: QPoint):
        """Reposition the dragged shortcut (and, if multi-selected, its whole
        group) so the initiating icon's center lands at `pos` (canvas coords).
        Called from ShortcutCanvas.dropEvent for an empty-canvas drop."""
        w = self.widgets.get(sid)
        if _is_dead(w):
            return
        if sid not in self.selected:
            self.select_only(sid)   # a bare drag of an unselected icon moves just it
        old_center = w.geometry().center()
        self.move_selected_by(pos.x() - old_center.x(), pos.y() - old_center.y())
        self.save_shortcuts()

    def delete_by_id(self, sid: str, *, persist: bool = True):
        self.selected.discard(sid)
        w = self.widgets.pop(sid, None)
        if not _is_dead(w):
            try:
                w.hide()
            except RuntimeError:
                pass
            try:
                w.deleteLater()
            except RuntimeError:
                pass
        # drop the per-instance preset so it doesn't linger in QSettings forever
        try:
            self.settings.remove(f"presets/shortcuts/{sid}")
        except Exception:
            pass
        if persist:
            self._allow_empty_save = True
            try:
                self.save_shortcuts()
            finally:
                self._allow_empty_save = False

    def delete_selected(self):
        # bulk delete, then persist once
        for sid in list(self.selected):
            self.delete_by_id(sid, persist=False)
        self.selected.clear()
        self._allow_empty_save = True
        try:
            self.save_shortcuts()
        finally:
            self._allow_empty_save = False

    def remove(self, sid: str):
        # legacy single-remove (kept for callers)
        self.delete_by_id(sid, persist=True)

class _LevelsPresetDialog(QDialog):
    """
    Preset editor for Levels (Histogram Transform).
    Keys:
      black: float [0..1]
      mid:   float [0..1]
      white: float [0..1]
      channel: "L"|"K"|"R"|"G"|"B"
      apply_mode: "inplace"|"new_view"
      new_view_title: str
    """
    def __init__(self, parent=None, initial: dict | None = None):
        super().__init__(parent)
        self.setWindowTitle(self.tr("Levels — Preset"))
        init = dict(initial or {})

        self.sp_black = QDoubleSpinBox(self)
        self.sp_black.setRange(0.0, 1.0)
        self.sp_black.setDecimals(6)
        self.sp_black.setSingleStep(0.001)
        self.sp_black.setValue(float(init.get("black", 0.0)))

        self.sp_mid = QDoubleSpinBox(self)
        self.sp_mid.setRange(0.0, 1.0)
        self.sp_mid.setDecimals(6)
        self.sp_mid.setSingleStep(0.001)
        self.sp_mid.setValue(float(init.get("mid", 0.5)))

        self.sp_white = QDoubleSpinBox(self)
        self.sp_white.setRange(0.0, 1.0)
        self.sp_white.setDecimals(6)
        self.sp_white.setSingleStep(0.001)
        self.sp_white.setValue(float(init.get("white", 1.0)))
        self.sp_black.setToolTip(self.tr(
            "Input level (0-1) that becomes pure black. Anything darker is clipped to 0."))
        self.sp_mid.setToolTip(self.tr(
            "Midtones balance between the black and white points. Lower = brighter image, "
            "higher = darker; 0.5 leaves the midtones as they are."))
        self.sp_white.setToolTip(self.tr(
            "Input level (0-1) that becomes pure white. Anything brighter is clipped to 1."))

        self.cmb_channel = QComboBox(self)
        self.cmb_channel.setToolTip(self.tr(
            "L changes brightness and keeps the colors; K applies the same levels to R, G "
            "and B; R, G or B changes that channel only."))
        self.cmb_channel.addItem(self.tr("L (Luminance)"), "L")
        self.cmb_channel.addItem(self.tr("K (Brightness / RGB linked)"), "K")
        self.cmb_channel.addItem("R", "R")
        self.cmb_channel.addItem("G", "G")
        self.cmb_channel.addItem("B", "B")

        ch0 = str(init.get("channel", "K") or "K").upper().strip()
        idx = self.cmb_channel.findData(ch0)
        if idx < 0:
            idx = self.cmb_channel.findData("K")
        if idx >= 0:
            self.cmb_channel.setCurrentIndex(idx)

        self.cmb_apply = QComboBox(self)
        self.cmb_apply.addItem(self.tr("Apply in place (overwrite target)"), "inplace")
        self.cmb_apply.addItem(self.tr("Apply as new view"), "new_view")
        am0 = str(init.get("apply_mode", "inplace") or "inplace")
        j = self.cmb_apply.findData(am0)
        if j >= 0:
            self.cmb_apply.setCurrentIndex(j)

        self.ed_title = QLineEdit(self)
        self.ed_title.setText(str(init.get("new_view_title", "Levels") or "Levels"))
        self.ed_title.setEnabled(self.cmb_apply.currentData() == "new_view")
        self.cmb_apply.currentIndexChanged.connect(
            lambda *_: self.ed_title.setEnabled(self.cmb_apply.currentData() == "new_view")
        )

        form = QFormLayout(self)
        form.addRow(self.tr("Black point:"), self.sp_black)
        form.addRow(self.tr("Midtones:"), self.sp_mid)
        form.addRow(self.tr("White point:"), self.sp_white)
        form.addRow(self.tr("Channel:"), self.cmb_channel)
        form.addRow(self.tr("Apply mode:"), self.cmb_apply)
        form.addRow(self.tr("New view title:"), self.ed_title)

        btns = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel,
            parent=self
        )
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        form.addRow(btns)
        _label_tips(self)

    def result_dict(self) -> dict:
        black = float(self.sp_black.value())
        mid   = float(self.sp_mid.value())
        white = float(self.sp_white.value())

        if white <= black + 1e-6:
            white = min(1.0, black + 1e-6)

        return {
            "black": black,
            "mid": float(np.clip(mid, 0.0, 1.0)),
            "white": white,
            "channel": str(self.cmb_channel.currentData() or "K"),
            "apply_mode": str(self.cmb_apply.currentData() or "inplace"),
            "new_view_title": self.ed_title.text().strip() or "Levels",
        }

class _FXPresetDialog(QDialog):
    """
    Preset editor for FX (Orton Glow, Soft Focus, Bloom, Vignette, Film Grain,
    Split Tone) — shown when editing an FX shortcut/command-drop entry.

    Builds its controls dynamically from the selected effect's ParamSpec
    list — same source of truth as the live FXDialog — but without any
    preview/worker machinery, since this only needs to produce a preset dict.
    """

    def __init__(self, parent=None, initial: dict | None = None):
        super().__init__(parent)
        self.setWindowTitle(self.tr("FX Preset"))
        self.setModal(True)
        self.resize(420, 420)

        from setiastro.saspro.fx_module import EFFECTS, _migrate_fx_params
        self._effects = EFFECTS
        self._effects_by_key = {e["key"]: e for e in EFFECTS}

        cur = _migrate_fx_params(initial)   # old Film Grain "mono" -> "colour"
        initial_key = cur.get("effect", self._effects[0]["key"])
        self._current_effect = self._effects_by_key.get(initial_key, self._effects[0])
        self._seed_values = {k: v for k, v in cur.items() if k != "effect"}

        root = QVBoxLayout(self)
        root.setSpacing(6)

        effect_row = QHBoxLayout()
        effect_row.addWidget(QLabel(self.tr("Effect:")))
        self._combo_effect = QComboBox(self)
        self._combo_effect.addItems([_tr_ctx("FXModule", e["name"]) for e in self._effects])
        idx0 = next((i for i, e in enumerate(self._effects)
                    if e["key"] == self._current_effect["key"]), 0)
        self._combo_effect.setCurrentIndex(idx0)
        self._combo_effect.currentIndexChanged.connect(self._on_effect_changed)
        effect_row.addWidget(self._combo_effect, 1)
        root.addLayout(effect_row)

        self._lbl_desc = QLabel("", self)
        self._lbl_desc.setWordWrap(True)
        self._lbl_desc.setStyleSheet("font-size: 10px; color: #999;")
        root.addWidget(self._lbl_desc)

        self._params_grp = QGroupBox(self.tr("Parameters"), self)
        self._controls_lay = QVBoxLayout(self._params_grp)
        root.addWidget(self._params_grp, 1)

        btn_reset = QPushButton(self.tr("Reset to Defaults"), self)
        btn_reset.clicked.connect(self._reset_current)
        root.addWidget(btn_reset)

        btns = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok |
            QDialogButtonBox.StandardButton.Cancel,
            parent=self,
        )
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        root.addWidget(btns)

        self._param_widgets: dict = {}
        self._rebuild_controls(self._current_effect, seed=self._seed_values)

    def _clear_layout(self, layout):
        while layout.count():
            item = layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.setParent(None)
                w.deleteLater()
            elif item.layout() is not None:
                self._clear_layout(item.layout())

    def _rebuild_controls(self, eff: dict, seed: dict | None = None):
        self._lbl_desc.setText(_tr_ctx("FXModule", eff["description"]))
        self._clear_layout(self._controls_lay)
        self._param_widgets = {}
        seed = seed or {}

        for spec in eff["params"]:
            if spec.kind == "slider":
                if spec.key in seed:
                    try:
                        raw_default = int(round(float(seed[spec.key]) * spec.scale))
                        raw_default = max(spec.slider_lo, min(spec.slider_hi, raw_default))
                    except Exception:
                        raw_default = spec.slider_default
                else:
                    raw_default = spec.slider_default

                real_default = raw_default / spec.scale
                lbl = QLabel(f"{_tr_ctx('FXModule', spec.label)}: {spec.fmt(real_default)}")
                sld = QSlider(Qt.Orientation.Horizontal, self)
                sld.setRange(spec.slider_lo, spec.slider_hi)
                sld.setValue(raw_default)
                sld.setToolTip(_tr_ctx("FXModule", spec.tooltip))
                sld.valueChanged.connect(
                    lambda v, s=spec, l=lbl: l.setText(f"{_tr_ctx('FXModule', s.label)}: {s.fmt(v / s.scale)}"))
                self._controls_lay.addWidget(lbl)
                self._controls_lay.addWidget(sld)
                self._param_widgets[spec.key] = ("slider", sld, spec)
            else:
                row = QHBoxLayout()
                row.addWidget(QLabel(f"{_tr_ctx('FXModule', spec.label)}:"))
                combo = QComboBox(self)
                combo.addItems(spec.choices or [])
                default_choice = seed.get(spec.key, spec.default_choice)
                if default_choice and default_choice in (spec.choices or []):
                    combo.setCurrentText(default_choice)
                elif spec.default_choice:
                    combo.setCurrentText(spec.default_choice)
                combo.setToolTip(_tr_ctx("FXModule", spec.tooltip))
                row.addWidget(combo, 1)
                self._controls_lay.addLayout(row)
                self._param_widgets[spec.key] = ("combo", combo, spec)
        _label_tips(self)

    def _on_effect_changed(self, idx: int):
        if 0 <= idx < len(self._effects):
            self._current_effect = self._effects[idx]
            # cross-effect params rarely share keys; harmless if seed doesn't match
            self._rebuild_controls(self._current_effect, seed=self._seed_values)

    def _reset_current(self):
        self._rebuild_controls(self._current_effect, seed={})

    def result_dict(self) -> dict:
        params = {}
        for key, (kind, widget, spec) in self._param_widgets.items():
            if kind == "slider":
                params[key] = widget.value() / spec.scale
            else:
                params[key] = widget.currentText()
        return {
            "command_id": "fx",
            "effect": self._current_effect["key"],
            **params,
        }
    
class _SatChromaPresetDialog(QDialog):
    """
    Preset editor for SatChroma — shown when the user edits a SatChroma
    shortcut/command-drop entry in the preset editor.
 
    Embeds the full HueCurveCanvas so the user can see and edit the
    hue curve directly, plus mode and strength controls.
    """
 
    def __init__(self, parent=None, initial: dict | None = None):
        super().__init__(parent)
        self.setWindowTitle(self.tr("SatChroma Preset"))
        self.setModal(True)
        self.resize(560, 460)
 
        cur = initial or {}
        root = QVBoxLayout(self)
        root.setSpacing(6)
 
        # Mode
        mode_row = QHBoxLayout()
        mode_row.addWidget(QLabel(self.tr("Mode:")))
        self._combo_mode = QComboBox(self)
        self._combo_mode.addItems([self.tr("Saturation  (HSV)"), self.tr("Chroma  (CIE Lab)")])
        self._combo_mode.setCurrentIndex(int(cur.get("mode", 0)))
        self._combo_mode.setToolTip(self.tr(
            "Saturation (HSV) scales color purity; quick, but big boosts can shift "
            "hue and brightness. Chroma (CIE Lab) scales color strength while "
            "keeping each pixel's hue and lightness."))
        mode_row.addWidget(self._combo_mode, 1)
        root.addLayout(mode_row)
 
        # How the curve is edited (HueCurveCanvas mouse handlers)
        from setiastro.saspro.widgets.theme_colors import soft_text
        lbl_curve_help = QLabel(self.tr(
            "On the hue curve below: drag a point up to boost that hue's color, "
            "down to mute it, sideways to move it along the hue strip. Click empty "
            "space to add a point; double-click or right-click a point to delete "
            "it. The two red end points move together."
        ), self)
        lbl_curve_help.setWordWrap(True)
        soft_text(lbl_curve_help, "font-size: 10px;")
        root.addWidget(lbl_curve_help)

        # Curve canvas
        from setiastro.saspro.satchroma_tool import HueCurveCanvas
        self._canvas = HueCurveCanvas(self)
        self._canvas.setToolTip(self.tr(
            "Left to right is hue (0-360°, colors in the strip below); height is "
            "that hue's color multiplier: 1× = no change, 0 = gray, up to 3×. "
            "Right-click for Delete point and Reset curve."))
        pts = cur.get("points")
        if pts:
            self._canvas.set_points([(float(x), float(y)) for x, y in pts])
        root.addWidget(self._canvas, 1)
 
        # Strength
        str_row = QHBoxLayout()
        str_row.addWidget(QLabel(self.tr("Global strength:")))
        self._sld = QSlider(Qt.Orientation.Horizontal, self)
        self._sld.setRange(0, 300)
        self._spin = QDoubleSpinBox(self)
        self._spin.setRange(0.0, 3.0)
        self._spin.setSingleStep(0.05)
        self._spin.setDecimals(2)
        self._spin.setFixedWidth(64)
        val = float(cur.get("strength", 1.0))
        self._spin.setValue(val)
        self._sld.setValue(int(val * 100))
        self._sld.valueChanged.connect(lambda v: self._spin.setValue(v / 100.0))
        self._spin.valueChanged.connect(lambda v: self._sld.setValue(int(v * 100)))
        tip_str = self.tr(
            "Multiplies the whole curve: 1.00 uses it as drawn, 2.00 doubles every "
            "hue's multiplier, 0 removes all color. The result is capped at 3×.")
        self._sld.setToolTip(tip_str)
        self._spin.setToolTip(tip_str)
        str_row.addWidget(self._sld, 1)
        str_row.addWidget(self._spin)
 
        btn_reset = QPushButton(self.tr("Reset Curve"))
        btn_reset.setFixedWidth(84)
        btn_reset.setToolTip(self.tr(
            "Return every hue to 1× (no change). Mode and Global strength are kept."))
        btn_reset.clicked.connect(self._canvas.reset_points)
        str_row.addWidget(btn_reset)
        root.addLayout(str_row)
 
        # Mask
        self._chk_mask = QCheckBox(self.tr("Respect active mask"), self)
        self._chk_mask.setChecked(bool(cur.get("use_mask", True)))
        self._chk_mask.setToolTip(self.tr(
            "When the image has an active mask, change only the masked (white) "
            "areas; black areas keep their original color. No effect without a mask."))
        root.addWidget(self._chk_mask)
 
        # OK / Cancel
        btns = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok |
            QDialogButtonBox.StandardButton.Cancel,
            parent=self,
        )
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        root.addWidget(btns)
        _label_tips(self)
 
    def result_dict(self) -> dict:
        return {
            "command_id": "satchroma",
            "mode":       self._combo_mode.currentIndex(),
            "strength":   self._spin.value(),
            "points":     self._canvas.get_points(),
            "use_mask":   self._chk_mask.isChecked(),
        }


class _MaskCreationPresetDialog(QDialog):
    """
    Preset editor for command_id="create_mask".

    Mirrors mask_creation.py's _mask_params / seed_from_preset schema.
    Canvas shapes are NOT part of the preset — the headless replay
    defaults to a full-image base, which is the behavior that matches
    the common UX this tool is used for (drop a 'Color: Green' shortcut
    on an image → whole-frame green mask).
    """

    _MASK_TYPES = [
        "Binary", "Range Selection", "Diffuse Structure",
        "Lightness", "Chrominance", "Star Mask",
        "Color: Red", "Color: Orange", "Color: Yellow",
        "Color: Green", "Color: Cyan", "Color: Blue", "Color: Magenta",
    ]
    _DIFFUSE_PROFILES = [
        (QT_TRANSLATE_NOOP("Shortcuts", "Extended structure"), "extended"),
        (QT_TRANSLATE_NOOP("Shortcuts", "Brightness weighted"), "brightness_weighted"),
    ]
    _DIFFUSE_QUALITY = [
        (QT_TRANSLATE_NOOP("Shortcuts", "Low"),    700),
        (QT_TRANSLATE_NOOP("Shortcuts", "Medium"), 1400),
        (QT_TRANSLATE_NOOP("Shortcuts", "Ultra"),  0),
    ]
    _APPLY_MODES = [
        # Order sets the default (first entry). apply_mask_creation_via_preset
        # routes between these; see its docstring for the full semantics.
        #   push_only   — create a new mask document only
        #   attach_only — create a new mask document AND apply it to the
        #                 dropped-on view, same code path as shift+click+drag
        #                 of the mask doc onto a view (via
        #                 main_window._handle_mask_drop in subwindow.py).
        #                 Requires Block 2 of _handle_command_drop to pass
        #                 target_sw through to apply_mask_creation_via_preset.
        #   both        — synonym for attach_only, kept for backward-compat
        (QT_TRANSLATE_NOOP("Shortcuts", "Push as new document"),             "push_only"),
        (QT_TRANSLATE_NOOP("Shortcuts", "Push and apply to the dropped view"), "attach_only"),
        (QT_TRANSLATE_NOOP("Shortcuts", "Both (same as 'Push and apply')"),  "both"),
    ]

    def __init__(self, parent=None, initial: dict | None = None):
        super().__init__(parent)
        self.setWindowTitle(self.tr("Mask Creation — Preset"))
        init = dict(initial or {})
        self._initial = init   # result_dict keeps keys this editor doesn't show (apply_mode_compose)

        root = QVBoxLayout(self)

        # ── Core: mask type, blur, name, apply mode ────────────────────────
        form_core = QFormLayout()

        self.cmb_type = QComboBox()
        self.cmb_type.addItems(self._MASK_TYPES)
        want_type = str(init.get("mask_type", "Binary"))
        i = self.cmb_type.findText(want_type)
        self.cmb_type.setCurrentIndex(max(0, i))
        self.cmb_type.setToolTip(self.tr(
            "What the mask selects: a brightness range, diffuse structure, lightness, "
            "chrominance, stars or one color. A preset has no drawn shapes, so it works "
            "on the whole image (Binary selects all of it)."))
        form_core.addRow(self.tr("Mask type:"), self.cmb_type)

        self.sp_blur = QSpinBox()
        from setiastro.saspro.mask_creation import EDGE_BLUR_MAX
        self.sp_blur.setRange(0, EDGE_BLUR_MAX)
        self.sp_blur.setValue(int(init.get("blur_amount", 0)))
        self.sp_blur.setToolTip(self.tr(
            "Final blur of the finished mask, in pixels. 3-10 softens hard edges; "
            "30 or more gives a broad feather. 0 = none."))
        form_core.addRow(self.tr("Edge blur (px):"), self.sp_blur)

        # Invert for the types without their own (Range Selection and
        # Diffuse Structure keep "invert" / "diffuse_invert" in their groups)
        self.chk_invert_mask = QCheckBox(self.tr("Invert mask"))
        self.chk_invert_mask.setChecked(bool(init.get("invert_mask", False)))
        self.chk_invert_mask.setToolTip(self.tr(
            "Invert the mask: what it selects becomes unselected. An inverted Star Mask "
            "protects the stars from a tool that should work on everything else."))
        form_core.addRow("", self.chk_invert_mask)

        # Default name is derived from the current mask type (e.g. a Color:
        # Green preset lands as "ColorMaskGreen", a Diffuse Structure preset
        # as "DiffuseMask"). We also auto-sync when the user flips the type
        # combo, but only when the current value in the name box is one of
        # the derived names — anything else means the user typed a custom
        # name and we leave it alone.
        try:
            from setiastro.saspro.mask_creation import (
                _derive_mask_name as _mc_derive_name,
                KNOWN_MASK_NAMES as _mc_known_names,
            )
        except Exception:
            # Fallback if mask_creation is unavailable at import time.
            def _mc_derive_name(t: str) -> str:
                return "Mask"
            _mc_known_names = {"Mask"}
        self._derive_mask_name = _mc_derive_name
        self._known_mask_names = _mc_known_names

        # Pick the field's initial value: an explicit mask_name in the
        # preset wins; otherwise derive from the type the preset carries.
        _init_name = str(init.get("mask_name") or "").strip()
        if not _init_name or _init_name == "Mask":
            _init_name = self._derive_mask_name(want_type)
        self.ed_name = QLineEdit()
        self.ed_name.setText(_init_name)
        self.ed_name.setToolTip(self.tr(
            "Title of the new mask image. It follows the mask type until you type a name of your own."))
        form_core.addRow(self.tr("Mask name:"), self.ed_name)

        # Auto-sync when the mask type changes, unless the user customized.
        def _on_type_change_update_name(new_type: str):
            current = self.ed_name.text().strip()
            if current in self._known_mask_names or current == "":
                self.ed_name.blockSignals(True)
                try:
                    self.ed_name.setText(self._derive_mask_name(new_type))
                finally:
                    self.ed_name.blockSignals(False)
        self.cmb_type.currentTextChanged.connect(_on_type_change_update_name)

        self.cmb_apply = QComboBox()
        for label, key in self._APPLY_MODES:
            self.cmb_apply.addItem(_tr(label), userData=key)
        _am = str(init.get("apply_mode", "push_only"))
        j = self.cmb_apply.findData(_am)
        self.cmb_apply.setCurrentIndex(max(0, j))
        self.cmb_apply.setToolTip(self.tr(
            "What happens when the shortcut is dropped on an image. Push as new document: "
            "the mask opens as its own image. Push and apply: it also becomes the active "
            "mask of that image."))
        form_core.addRow(self.tr("On apply:"), self.cmb_apply)

        # Apply-only knobs — only meaningful when apply_mode is attach_only
        # or both. Keys are "apply_invert" / "apply_feather" (NOT plain
        # "invert" / "feather") because the Range Selection group below
        # already owns those names in the preset dict for its own mask-
        # inversion / blur controls. Confusing them was a real bug.
        self.chk_apply_invert = QCheckBox(self.tr("Invert mask when applied to view"))
        self.chk_apply_invert.setChecked(bool(init.get("apply_invert", False)))
        self.chk_apply_invert.setToolTip(self.tr(
            "The image uses the mask inverted; the new mask image itself is not. "
            "Only with Push and apply."))
        form_core.addRow("", self.chk_apply_invert)

        self.sp_apply_feather = QDoubleSpinBox()
        self.sp_apply_feather.setRange(0.0, 100.0)
        self.sp_apply_feather.setDecimals(1)
        self.sp_apply_feather.setSingleStep(0.5)
        self.sp_apply_feather.setSuffix(" px")
        self.sp_apply_feather.setValue(float(init.get("apply_feather", 0.0)))
        self.sp_apply_feather.setToolTip(self.tr(
            "Softens the mask's edge by this many pixels when it is applied to the image. "
            "Only with Push and apply. 0 = none."))
        form_core.addRow(self.tr("Feather on apply:"), self.sp_apply_feather)

        root.addLayout(form_core)

        # ── Range Selection group ──────────────────────────────────────────
        self.grp_range = QGroupBox(self.tr("Range Selection"))
        fr = QGridLayout(self.grp_range)
        self.sp_lower = QDoubleSpinBox(); self.sp_lower.setRange(0.0, 1.0)
        self.sp_lower.setDecimals(3); self.sp_lower.setSingleStep(0.01)
        self.sp_lower.setValue(float(init.get("lower", 0.0)))
        self.sp_upper = QDoubleSpinBox(); self.sp_upper.setRange(0.0, 1.0)
        self.sp_upper.setDecimals(3); self.sp_upper.setSingleStep(0.01)
        self.sp_upper.setValue(float(init.get("upper", 1.0)))
        self.sp_fuzz = QDoubleSpinBox(); self.sp_fuzz.setRange(0.0, 1.0)
        self.sp_fuzz.setDecimals(3); self.sp_fuzz.setSingleStep(0.01)
        self.sp_fuzz.setValue(float(init.get("fuzz", 0.0)))
        self.sp_smooth = QDoubleSpinBox(); self.sp_smooth.setRange(0.0, 200.0)
        self.sp_smooth.setDecimals(2); self.sp_smooth.setSingleStep(0.5)
        self.sp_smooth.setValue(float(init.get("smooth", 3.0)))
        self.chk_screen = QCheckBox(self.tr("Screening")); self.chk_screen.setChecked(bool(init.get("screen", False)))
        self.chk_light  = QCheckBox(self.tr("Lightness")); self.chk_light.setChecked(bool(init.get("lightness", False)))
        self.chk_invert = QCheckBox(self.tr("Invert"));    self.chk_invert.setChecked(bool(init.get("invert", False)))
        self.chk_link   = QCheckBox(self.tr("Link limits")); self.chk_link.setChecked(bool(init.get("link", False)))
        self.sp_lower.setToolTip(self.tr("Lowest lightness (0-1) that is fully selected."))
        self.sp_upper.setToolTip(self.tr("Highest lightness (0-1) that is fully selected."))
        self.sp_fuzz.setToolTip(self.tr(
            "Width of the soft ramp below Lower and above Upper (Transition in Mask "
            "Creation). 0 = hard cut-off."))
        self.sp_smooth.setToolTip(self.tr("Gaussian smoothing of the range mask, sigma in pixels."))
        self.chk_screen.setToolTip(self.tr(
            "Multiply the mask by the lightness, so brighter pixels get stronger mask "
            "values even inside the range."))
        self.chk_light.setToolTip(self.tr(
            "Select on CIE lightness (L*) instead of luminance. Saturated color, "
            "such as red Ha nebulosity, then counts as bright as it looks."))
        self.chk_invert.setToolTip(self.tr("Select the pixels outside the range instead of inside it."))
        self.chk_link.setToolTip(self.tr(
            "When this preset opens in Mask Creation, Upper follows Lower so both move "
            "together. It does not change the values here."))
        fr.addWidget(QLabel(self.tr("Lower:")), 0, 0); fr.addWidget(self.sp_lower, 0, 1)
        fr.addWidget(QLabel(self.tr("Upper:")), 1, 0); fr.addWidget(self.sp_upper, 1, 1)
        fr.addWidget(QLabel(self.tr("Fuzz:")),  2, 0); fr.addWidget(self.sp_fuzz,  2, 1)
        fr.addWidget(QLabel(self.tr("Blur σ (px):")), 3, 0); fr.addWidget(self.sp_smooth, 3, 1)
        fr.addWidget(self.chk_screen, 0, 2); fr.addWidget(self.chk_light, 1, 2)
        fr.addWidget(self.chk_invert, 2, 2); fr.addWidget(self.chk_link,  3, 2)
        root.addWidget(self.grp_range)

        # ── Diffuse Structure group ────────────────────────────────────────
        self.grp_diffuse = QGroupBox(self.tr("Diffuse Structure"))
        fd = QFormLayout(self.grp_diffuse)
        self.cmb_profile = QComboBox()
        for label, key in self._DIFFUSE_PROFILES:
            self.cmb_profile.addItem(_tr(label), userData=key)
        _dp = str(init.get("diffuse_profile", "extended"))
        pi = self.cmb_profile.findData(_dp)
        self.cmb_profile.setCurrentIndex(max(0, pi))
        self.cmb_profile.setToolTip(self.tr(
            "Extended structure protects the whole detected object. Brightness "
            "weighted protects bright cores, arms, and clumps more strongly so "
            "nearby halo and inter-arm regions can darken."))
        fd.addRow(self.tr("Profile:"), self.cmb_profile)

        self.sp_sens = QDoubleSpinBox(); self.sp_sens.setRange(0.5, 20.0)
        self.sp_sens.setDecimals(2); self.sp_sens.setSingleStep(0.05)
        self.sp_sens.setValue(float(init.get("diffuse_sensitivity", 1.0)))
        self.sp_sens.setToolTip(self.tr(
            "Higher values retain fainter connected nebulosity; lower values are more "
            "selective. Default 1.00."))
        fd.addRow(self.tr("Sensitivity:"), self.sp_sens)

        self.sp_feather = QDoubleSpinBox(); self.sp_feather.setRange(0.0, 10.0)
        self.sp_feather.setDecimals(3); self.sp_feather.setSingleStep(0.1)
        self.sp_feather.setSuffix(" %")
        self.sp_feather.setValue(float(init.get("diffuse_feather_frac", 0.0075)) * 100.0)
        self.sp_feather.setToolTip(self.tr(
            "Soft-edge sigma as a percentage of the image's shorter side. Higher = softer "
            "transition from protected to unprotected."))
        fd.addRow(self.tr("Feather (% of short side):"), self.sp_feather)

        self.sp_minarea = QDoubleSpinBox(); self.sp_minarea.setRange(0.0, 5.0)
        self.sp_minarea.setDecimals(3); self.sp_minarea.setSingleStep(0.05)
        self.sp_minarea.setSuffix(" %")
        self.sp_minarea.setValue(float(init.get("diffuse_min_area_frac", 0.001)) * 100.0)
        self.sp_minarea.setToolTip(self.tr(
            "Reject disconnected objects smaller than this percentage of the image. "
            "Each object is kept or dropped as a whole."))
        fd.addRow(self.tr("Minimum object area:"), self.sp_minarea)

        self.sp_envelope = QDoubleSpinBox(); self.sp_envelope.setRange(0.0, 25.0)
        self.sp_envelope.setDecimals(3); self.sp_envelope.setSingleStep(0.1)
        self.sp_envelope.setSuffix(" %")
        self.sp_envelope.setValue(float(init.get("diffuse_envelope_frac", 0.0)) * 100.0)
        self.sp_envelope.setToolTip(self.tr(
            "Reach into nearby faint or dark structure and fill inward gaps up "
            "to this fraction of the image. High values may bridge nearby structures."))
        fd.addRow(self.tr("Envelope fill:"), self.sp_envelope)

        self.chk_reject_stars = QCheckBox(self.tr("Suppress compact stars"))
        self.chk_reject_stars.setChecked(bool(init.get("diffuse_reject_stars", False)))
        self.chk_reject_stars.setToolTip(self.tr(
            "Optionally suppress PSF-scale peaks during detection. Leave this "
            "off for starless images or when stars should remain protected."))
        fd.addRow("", self.chk_reject_stars)

        self.cmb_quality = QComboBox()
        for label, key in self._DIFFUSE_QUALITY:
            self.cmb_quality.addItem(_tr(label), userData=key)
        _q = int(init.get("diffuse_quality", 1400))
        qi = self.cmb_quality.findData(_q)
        self.cmb_quality.setCurrentIndex(max(0, qi))
        self.cmb_quality.setToolTip(self.tr(
            "Low is fastest, Medium balances detail and speed, and Ultra "
            "keeps the final structure outline at the document's native "
            "pixel resolution."))
        fd.addRow(self.tr("Quality:"), self.cmb_quality)

        self.chk_diff_invert = QCheckBox(self.tr("Invert (protect background)"))
        self.chk_diff_invert.setChecked(bool(init.get("diffuse_invert", False)))
        fd.addRow("", self.chk_diff_invert)

        root.addWidget(self.grp_diffuse)

        # ── Star Mask group ────────────────────────────────────────────────
        self.grp_star = QGroupBox(self.tr("Star Mask"))
        fs = QFormLayout(self.grp_star)
        self.sp_star_thresh = QDoubleSpinBox()
        self.sp_star_thresh.setRange(0.5, 50.0); self.sp_star_thresh.setDecimals(1)
        self.sp_star_thresh.setSingleStep(0.5)
        self.sp_star_thresh.setValue(float(init.get("star_threshold", 3.0)))
        self.sp_star_thresh.setToolTip(self.tr(
            "Star detection threshold in background-noise sigmas. Lower = more and "
            "fainter stars (may over-detect); higher = only bright stars. Default 3.0."))
        fs.addRow(self.tr("Detection threshold (σ):"), self.sp_star_thresh)

        self.chk_big_stars = QCheckBox(self.tr("Include large stars"))
        self.chk_big_stars.setChecked(bool(init.get("star_include_large", True)))
        self.chk_big_stars.setToolTip(self.tr(
            "Also mask detections larger than 10 px that look like stars: bright, round, "
            "standing clear of their surroundings. Galaxy cores and nebula knots are left out."))
        fs.addRow("", self.chk_big_stars)

        self.chk_gaia = QCheckBox(self.tr("Augment with Gaia Local DB (requires plate-solved WCS)"))
        self.chk_gaia.setChecked(bool(init.get("gaia_augment", False)))
        self.chk_gaia.setToolTip(self.tr(
            "Add Gaia Local DB catalog stars the detection missed, such as saturated cores, "
            "sized to match. Needs a plate-solved image and an installed astrometric band."))
        fs.addRow("", self.chk_gaia)

        self.sp_gaia_g = QDoubleSpinBox()
        self.sp_gaia_g.setRange(6.0, 20.0); self.sp_gaia_g.setDecimals(1)
        self.sp_gaia_g.setSingleStep(0.5)
        self.sp_gaia_g.setValue(float(init.get("gaia_max_g", 17.0)))
        self.sp_gaia_g.setToolTip(self.tr(
            "Skip Gaia stars fainter than this G magnitude. 17 is a good default; "
            "raise for very deep or narrowband data."))
        fs.addRow(self.tr("Max Gaia G mag:"), self.sp_gaia_g)

        root.addWidget(self.grp_star)

        # ── Color mask group ───────────────────────────────────────────────
        # Presets without these keys replay as the hard (in/out) mask.
        self.grp_color = QGroupBox(self.tr("Color Mask"))
        fc = QHBoxLayout(self.grp_color)
        self.chk_color_soft = QCheckBox(self.tr("Soft (proportional)"))
        self.chk_color_soft.setChecked(bool(init.get("color_soft", False)))
        self.cmb_color_soft_by = QComboBox()
        self.cmb_color_soft_by.addItem(self.tr("Chromaticity"), userData="chroma")
        self.cmb_color_soft_by.addItem(self.tr("Lightness"), userData="lightness")
        _by = str(init.get("color_soft_by", "chroma"))
        self.cmb_color_soft_by.setCurrentIndex(
            1 if _by.lower().startswith("light") else 0)
        self.chk_color_soft.setToolTip(self.tr(
            "Weight the mask by how strongly each pixel shows the color instead of a hard "
            "in/out selection. The hue range edges fade over 10° and gray pixels drop out."))
        self.cmb_color_soft_by.setToolTip(self.tr(
            "Chromaticity: the more vivid a pixel's color, the higher its mask value. "
            "Lightness: the brighter the pixel, the higher its mask value; pixels with "
            "almost no color are left out."))
        lbl_by = QLabel(self.tr("by"))
        for _w in (self.cmb_color_soft_by, lbl_by):
            _w.setEnabled(self.chk_color_soft.isChecked())
            self.chk_color_soft.toggled.connect(_w.setEnabled)
        fc.addWidget(self.chk_color_soft)
        fc.addWidget(lbl_by)
        fc.addWidget(self.cmb_color_soft_by, 1)
        root.addWidget(self.grp_color)

        # ── Visibility: hide the groups that don't apply to the chosen type
        self.cmb_type.currentTextChanged.connect(self._sync_visibility)
        self._sync_visibility(self.cmb_type.currentText())

        # ── OK / Cancel ────────────────────────────────────────────────────
        btns = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok |
            QDialogButtonBox.StandardButton.Cancel,
            parent=self,
        )
        btns.accepted.connect(self.accept); btns.rejected.connect(self.reject)
        root.addWidget(btns)
        _label_tips(self)

    def _sync_visibility(self, mask_type: str):
        self.grp_range.setVisible(mask_type == "Range Selection")
        self.grp_diffuse.setVisible(mask_type == "Diffuse Structure")
        self.grp_star.setVisible(mask_type == "Star Mask")
        self.grp_color.setVisible(mask_type.startswith("Color:"))
        self.chk_invert_mask.setVisible(
            mask_type not in ("Range Selection", "Diffuse Structure"))

    def result_dict(self) -> dict:
        out = dict(self._initial)
        out.update({
            "mask_type":  self.cmb_type.currentText(),
            "blur_amount": int(self.sp_blur.value()),
            "invert_mask": bool(self.chk_invert_mask.isChecked()),
            "mask_name":   self.ed_name.text().strip() or "Mask",
            "apply_mode":    str(self.cmb_apply.currentData() or "push_only"),
            # Apply-side knobs — distinct keys so they can't be shadowed
            # by Range Selection's "invert" / Diffuse Structure's feather.
            "apply_invert":  bool(self.chk_apply_invert.isChecked()),
            "apply_feather": float(self.sp_apply_feather.value()),

            # Range Selection
            "lower":     float(self.sp_lower.value()),
            "upper":     float(self.sp_upper.value()),
            "fuzz":      float(self.sp_fuzz.value()),
            "smooth":    float(self.sp_smooth.value()),
            "screen":    bool(self.chk_screen.isChecked()),
            "lightness": bool(self.chk_light.isChecked()),
            "invert":    bool(self.chk_invert.isChecked()),
            "link":      bool(self.chk_link.isChecked()),

            # Diffuse Structure (preset stores fractions, UI shows percent)
            "diffuse_profile":       str(self.cmb_profile.currentData() or "extended"),
            "diffuse_sensitivity":   float(self.sp_sens.value()),
            "diffuse_feather_frac":  float(self.sp_feather.value()) / 100.0,
            "diffuse_min_area_frac": float(self.sp_minarea.value()) / 100.0,
            "diffuse_envelope_frac": float(self.sp_envelope.value()) / 100.0,
            "diffuse_reject_stars":  bool(self.chk_reject_stars.isChecked()),
            "diffuse_quality":       int(self.cmb_quality.currentData() or 0),
            "diffuse_invert":        bool(self.chk_diff_invert.isChecked()),

            # Color masks
            "color_soft":    bool(self.chk_color_soft.isChecked()),
            "color_soft_by": str(self.cmb_color_soft_by.currentData() or "chroma"),

            # Star Mask
            "star_threshold": float(self.sp_star_thresh.value()),
            "star_include_large": bool(self.chk_big_stars.isChecked()),
            "gaia_augment":   bool(self.chk_gaia.isChecked()),
            "gaia_max_g":     float(self.sp_gaia_g.value()),
        })
        return out


class _StatStretchPresetDialog(QDialog):
    """
    Preset editor for headless replay: command_id="stat_stretch"

    Keys supported:
      target_median: float
      linked: bool
      normalize: bool
      apply_curves: bool
      curves_boost: float            # 0..1
      blackpoint_sigma: float        # 0.5..10 (the tool's slider/100), default 5.0
      no_black_clip: bool
      hdr_compress: bool
      hdr_amount: float              # 0..1
      hdr_knee: float                # 0..1
      luma_only: bool
      luma_mode: str                 # e.g. "rec709"
      luma_blend: float              #0..1 (0=normal linked, 1=pure luma-only)
      match_mode: str                # "off" | "background" | "statistics" (absent = off)
      match_reference: str           # the reference view's name, or an image file
    """
    def __init__(self, parent=None, initial: dict | None = None):
        super().__init__(parent)
        self.setWindowTitle(self.tr("Statistical Stretch — Preset"))
        init = dict(initial or {})
        self._initial = init   # result_dict carries values of options left off

        # --- Target median ---
        self.spin_target = QDoubleSpinBox()
        self.spin_target.setRange(0.0, 1.0)
        self.spin_target.setDecimals(3)
        self.spin_target.setSingleStep(0.01)
        self.spin_target.setValue(float(init.get("target_median", 0.25)))
        self.spin_target.setToolTip(self.tr(
            "Background brightness after the stretch, from 0 (black) to 1 (white). "
            "Higher = brighter image. Default 0.25; try 0.10-0.20 for a darker sky."))

        # --- Linked / Normalize ---
        self.chk_linked = QCheckBox(self.tr("Linked RGB channels"))
        self.chk_linked.setChecked(bool(init.get("linked", False)))
        self.chk_linked.setToolTip(self.tr(
            "On: one black point and median for R, G and B, so color balance is kept. "
            "Off: each channel is stretched on its own, which removes a color cast but can shift balance."))

        self.chk_normalize = QCheckBox(self.tr("Normalize to [0..1]"))
        self.chk_normalize.setChecked(bool(init.get("normalize", False)))
        self.chk_normalize.setToolTip(self.tr(
            "After the stretch, rescales the image so its brightest pixel is exactly 1.0 (full white)."))

        # --- Curves ---
        self.chk_curves = QCheckBox(self.tr("Apply Curves"))
        self.chk_curves.setChecked(bool(init.get("apply_curves", False)))
        self.chk_curves.setToolTip(self.tr(
            "Adds a gentle S-curve after the stretch for extra contrast. "
            "Black, the target median and white stay where they are."))

        self.spin_curves = QDoubleSpinBox()
        self.spin_curves.setRange(0.0, 1.0)
        self.spin_curves.setDecimals(2)
        self.spin_curves.setSingleStep(0.05)
        self.spin_curves.setValue(float(init.get("curves_boost", 0.2)))
        self.spin_curves.setEnabled(self.chk_curves.isChecked())
        self.chk_curves.toggled.connect(self.spin_curves.setEnabled)
        self.spin_curves.setToolTip(self.tr(
            "Strength of the S-curve (0–1). Higher = more contrast. Start around 0.20."))

        # --- Blackpoint sigma ---
        # Same as the tool's slider (stat_stretch.py sld_bp 50..1000, /100):
        # 0.50..10.00 at 0.01 resolution, default 5.00; the arrows step 0.10
        # (the slider's page step). A 0..1 box capped every preset at 1.0 on OK.
        self.spin_bp = QDoubleSpinBox()
        self.spin_bp.setRange(0.5, 10.0)
        self.spin_bp.setDecimals(2)
        self.spin_bp.setSingleStep(0.1)
        self.spin_bp.setValue(float(init.get("blackpoint_sigma", 5.0)))
        self.spin_bp.setToolTip(self.tr(
            "How far below the background's middle the image is cut to black, in noise sigmas. Lower "
            "cuts more (darker background, more contrast) but can lose faint dust; higher keeps "
            "faint background but can leave the image gray."))

        self.chk_no_black_clip = QCheckBox(self.tr("No black clip"))
        self.chk_no_black_clip.setChecked(bool(init.get("no_black_clip", False)))
        self.chk_no_black_clip.setToolTip(self.tr(
            "Disables black-point clipping: the image minimum is used as the black point, "
            "which keeps faint background but can look flatter or hazier."))

        # --- HDR compress ---
        self.chk_hdr = QCheckBox(self.tr("HDR compression"))
        self.chk_hdr.setChecked(bool(init.get("hdr_compress", False)))
        self.chk_hdr.setToolTip(self.tr(
            "Compresses bright highlights after the stretch. Use lightly: high values can "
            "flatten the image and create star ringing."))

        self.spin_hdr_amt = QDoubleSpinBox()
        self.spin_hdr_amt.setRange(0.0, 1.0)
        self.spin_hdr_amt.setDecimals(2)
        self.spin_hdr_amt.setSingleStep(0.05)
        self.spin_hdr_amt.setValue(float(init.get("hdr_amount", 0.15)))
        self.spin_hdr_amt.setToolTip(self.tr(
            "Compression strength (0–1). Start low (0.10–0.15). Too much can flatten the "
            "image and ring stars."))

        self.spin_hdr_knee = QDoubleSpinBox()
        self.spin_hdr_knee.setRange(0.0, 1.0)
        self.spin_hdr_knee.setDecimals(2)
        self.spin_hdr_knee.setSingleStep(0.05)
        # no knee in the preset: target + 0.10, as the tool's knee follows its target
        self.spin_hdr_knee.setValue(float(init.get(
            "hdr_knee", min(0.95, max(0.10, float(init.get("target_median", 0.25)) + 0.10)))))
        self.spin_hdr_knee.setToolTip(self.tr(
            "Brightness where compression begins (0–1); pixels below it are not touched. "
            "Typical: target median + 0.10 to + 0.20."))

        def _set_hdr_enabled(on: bool):
            on = bool(on)
            self.spin_hdr_amt.setEnabled(on)
            self.spin_hdr_knee.setEnabled(on)

        _set_hdr_enabled(self.chk_hdr.isChecked())
        self.chk_hdr.toggled.connect(_set_hdr_enabled)

        # --- Luma only ---
        self.chk_luma_only = QCheckBox(self.tr("Luma-only mode"))
        self.chk_luma_only.setChecked(bool(init.get("luma_only", False)))
        self.chk_luma_only.setToolTip(self.tr(
            "Color images: stretches only the brightness and puts it back on the original colors, "
            "which keeps (and can boost) saturation. Linked channels is not used while this is on."))

        self.cmb_luma = QComboBox()
        # the tool's own list (its Luma mode combo): standard weights and sensor profiles
        from setiastro.saspro.luminancerecombine import LUMA_PROFILES
        self.cmb_luma.addItems(list(LUMA_PROFILES.keys()))
        init_mode = str(init.get("luma_mode", "rec709") or "rec709")
        idx = self.cmb_luma.findText(init_mode)
        if idx >= 0:
            self.cmb_luma.setCurrentIndex(idx)
        self.cmb_luma.setToolTip(self.tr(
            "How brightness is computed from R, G and B. rec709 suits most broadband images."))

        self.spin_luma_blend = QDoubleSpinBox()
        self.spin_luma_blend.setRange(0.0, 1.0)
        self.spin_luma_blend.setDecimals(2)
        self.spin_luma_blend.setSingleStep(0.05)
        self.spin_luma_blend.setValue(float(init.get("luma_blend", 0.6)))
        self.spin_luma_blend.setToolTip(self.tr(
            "Blend between a normal linked RGB stretch (0.00) and a luminance-only stretch "
            "(1.00). Use this to tame the saturation punch of luma-only."))

        def _set_luma_enabled(on: bool):
            on = bool(on)
            self.cmb_luma.setEnabled(on)
            self.spin_luma_blend.setEnabled(on)

        _set_luma_enabled(self.chk_luma_only.isChecked())
        self.chk_luma_only.toggled.connect(_set_luma_enabled)

        # --- What to do: the tool's three cards ---
        self.cmb_match = QComboBox()
        self.cmb_match.addItem(self.tr("Stretch"), "off")
        self.cmb_match.addItem(self.tr("Stretch + Match Background"), "background")
        self.cmb_match.addItem(self.tr("Match to Reference Image"), "statistics")
        self.cmb_match.setCurrentIndex(max(0, self.cmb_match.findData(
            str(init.get("match_mode") or "off").strip().lower())))
        self.cmb_match.setToolTip(self.tr(
            "Stretch: the settings here. Stretch + Match Background: the settings here, then the sky is moved "
            "onto the reference's sky. Match to Reference Image: the whole stretch comes from the reference; of "
            "the settings here only Linked is used, for color images (on: the image keeps its own colors)."))
        self.edit_match_ref = QLineEdit(str(init.get("match_reference") or ""))
        self.edit_match_ref.setPlaceholderText(self.tr("name of the view, e.g. Ha"))
        self.edit_match_ref.setToolTip(self.tr(
            "The name of the already stretched view to match (as in its title bar), or the path of an "
            "image file. If that view is not open when the shortcut runs, nothing is stretched and a "
            "message says so."))

        def _sync_match(*_):
            """As in the tool: Match to Reference Image uses none of the settings but Linked."""
            mode = self.cmb_match.currentData()
            free = mode != "statistics"
            self.edit_match_ref.setEnabled(mode != "off")
            for w in (self.spin_target, self.chk_normalize, self.chk_curves, self.spin_bp,
                      self.chk_no_black_clip, self.chk_hdr, self.chk_luma_only):
                w.setEnabled(free)
            self.spin_curves.setEnabled(free and self.chk_curves.isChecked())
            _set_hdr_enabled(free and self.chk_hdr.isChecked())
            _set_luma_enabled(free and self.chk_luma_only.isChecked())

        _sync_match()
        self.cmb_match.currentIndexChanged.connect(_sync_match)

        # --- Layout ---
        form = QFormLayout()

        form.addRow(self.tr("What to do:"), self.cmb_match)
        form.addRow(self.tr("Reference view:"), self.edit_match_ref)
        form.addRow(self.tr("Target median:"), self.spin_target)
        form.addRow("", self.chk_linked)
        form.addRow("", self.chk_normalize)

        form.addRow("", QLabel(self.tr("— Tone shaping —")))
        form.addRow("", self.chk_curves)
        form.addRow(self.tr("Curves boost (0–1):"), self.spin_curves)

        form.addRow("", QLabel(self.tr("— Blackpoint / HDR —")))
        form.addRow(self.tr("Blackpoint σ (0.5–10):"), self.spin_bp)
        form.addRow("", self.chk_no_black_clip)

        form.addRow("", self.chk_hdr)
        form.addRow(self.tr("HDR amount (0–1):"), self.spin_hdr_amt)
        form.addRow(self.tr("HDR knee (0–1):"), self.spin_hdr_knee)

        form.addRow("", QLabel(self.tr("— Luma mode —")))
        form.addRow("", self.chk_luma_only)
        form.addRow(self.tr("Luma mode:"), self.cmb_luma)
        form.addRow(self.tr("Luma blend (0–1):"), self.spin_luma_blend)
        btns = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel,
            parent=self
        )
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        form.addRow(btns)

        self.setLayout(form)
        _label_tips(self)

    def result_dict(self) -> dict:
        hdr_on = bool(self.chk_hdr.isChecked())
        curves_on = bool(self.chk_curves.isChecked())
        luma_on = bool(self.chk_luma_only.isChecked())

        out = dict(self._initial)   # keeps any key this editor doesn't show
        out.update({
            "target_median": float(self.spin_target.value()),
            "linked": bool(self.chk_linked.isChecked()),
            "normalize": bool(self.chk_normalize.isChecked()),
            "apply_curves": curves_on,
            "blackpoint_sigma": float(self.spin_bp.value()),
            "no_black_clip": bool(self.chk_no_black_clip.isChecked()),
            "hdr_compress": hdr_on,
            "luma_only": luma_on,
        })
        match = self.cmb_match.currentData()
        out.pop("match_mode", None)
        out.pop("match_reference", None)
        if match != "off":
            out.update(match_mode=match, match_reference=self.edit_match_ref.text().strip())

        # An option's values are saved even while it is off (they were saved as
        # 0, so reopening showed a 0.10 knee, a 0 boost...). A key the preset
        # never had stays out while its option is off: the tool then uses its
        # own default. The output is the same either way.
        def _put(key, on, value):
            if on or key in self._initial:
                out[key] = value
        _put("curves_boost", curves_on, float(self.spin_curves.value()))
        _put("hdr_amount", hdr_on, float(self.spin_hdr_amt.value()))
        _put("hdr_knee", hdr_on, float(self.spin_hdr_knee.value()))
        _put("luma_mode", luma_on, str(self.cmb_luma.currentText()))
        _put("luma_blend", luma_on, float(self.spin_luma_blend.value()))
        return out

class _StarStretchPresetDialog(QDialog):
    def __init__(self, parent=None, initial: dict | None = None):
        super().__init__(parent)
        self.setWindowTitle(self.tr("Star Stretch — Preset"))
        init = dict(initial or {})

        self.spin_amount = QDoubleSpinBox()
        self.spin_amount.setRange(0.0, 8.0); self.spin_amount.setDecimals(2)
        self.spin_amount.setSingleStep(0.05)
        self.spin_amount.setValue(float(init.get("stretch_factor", 5.00)))

        self.spin_sat = QDoubleSpinBox()
        self.spin_sat.setRange(0.0, 2.0); self.spin_sat.setDecimals(2)
        self.spin_sat.setSingleStep(0.05)
        self.spin_sat.setValue(float(init.get("color_boost", 1.00)))

        self.chk_scnr = QCheckBox(self.tr("Remove Green via SCNR"))
        self.chk_scnr.setChecked(bool(init.get("scnr_green", False)))
        self.spin_amount.setToolTip(self.tr(
            "How hard faint signal is lifted (0–8). 0 = no change; higher = brighter shadows and "
            "midtones, while bright star cores compress instead of clipping. Default 5."))
        self.spin_sat.setToolTip(self.tr(
            "Color saturation after the stretch (0–2). 1.00 = unchanged; higher = more saturated, "
            "lower = less. Color images only."))
        self.chk_scnr.setToolTip(self.tr(
            "Removes a green cast after the stretch: green is limited to the average of red and blue. "
            "Color images only."))

        form = QFormLayout(self)
        form.addRow(self.tr("Stretch amount (0–8):"), self.spin_amount)
        form.addRow(self.tr("Color boost (0–2):"), self.spin_sat)
        form.addRow("", self.chk_scnr)

        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, parent=self)
        btns.accepted.connect(self.accept); btns.rejected.connect(self.reject)
        form.addRow(btns)
        _label_tips(self)

    def result_dict(self) -> dict:
        return {
            "stretch_factor": float(self.spin_amount.value()),   # 0..8
            "color_boost":    float(self.spin_sat.value()),      # 0..2
            "scnr_green":     bool(self.chk_scnr.isChecked()),
        }

class _CosmeticCorrectionPresetDialog(QDialog):
    """
    Preset editor for headless replay: command_id="cosmetic_correction"

    Keys supported:
      hot_sigma:     float 0.5..10.0  (default 3.0)
      cold_sigma:    float 0.5..10.0  (default 3.0)
      correct_hot:   bool             (default True)
      correct_cold:  bool             (default True)
      bayer_pattern: str              ("" = auto-detect, "__none__" = force off,
                                       or "RGGB"/"BGGR"/"GRBG"/"GBRG")
    """
    def __init__(self, parent=None, initial: dict | None = None):
        super().__init__(parent)
        self.setWindowTitle(self.tr("Cosmetic Correction — Preset"))
        init = dict(initial or {})
        self._initial = init   # result_dict keeps protect_sigma / star_ratio, which this editor doesn't show

        self.spin_hot = QDoubleSpinBox()
        self.spin_hot.setRange(0.5, 10.0)
        self.spin_hot.setDecimals(2)
        self.spin_hot.setSingleStep(0.1)
        self.spin_hot.setValue(float(init.get("hot_sigma", 3.0)))

        self.spin_cold = QDoubleSpinBox()
        self.spin_cold.setRange(0.5, 10.0)
        self.spin_cold.setDecimals(2)
        self.spin_cold.setSingleStep(0.1)
        self.spin_cold.setValue(float(init.get("cold_sigma", 3.0)))

        self.chk_hot = QCheckBox(self.tr("Correct hot pixels"))
        self.chk_hot.setChecked(bool(init.get("correct_hot", True)))
        self.spin_hot.setEnabled(self.chk_hot.isChecked())
        self.chk_hot.toggled.connect(self.spin_hot.setEnabled)

        self.chk_cold = QCheckBox(self.tr("Correct cold pixels"))
        self.chk_cold.setChecked(bool(init.get("correct_cold", True)))
        self.spin_cold.setEnabled(self.chk_cold.isChecked())
        self.chk_cold.toggled.connect(self.spin_cold.setEnabled)

        self.cmb_bayer = QComboBox()
        self.cmb_bayer.addItem(self.tr("Auto-detect"), userData="")
        self.cmb_bayer.addItem(self.tr("None (mono / debayered)"), userData="__none__")
        for pat in ("RGGB", "BGGR", "GRBG", "GBRG"):
            self.cmb_bayer.addItem(pat, userData=pat)
        bp = str(init.get("bayer_pattern", "") or "")
        if bp == "__none__":
            idx = 1
        elif bp.upper() in ("RGGB", "BGGR", "GRBG", "GBRG"):
            idx = self.cmb_bayer.findData(bp.upper())
            if idx < 0: idx = 0
        else:
            idx = 0
        self.cmb_bayer.setCurrentIndex(idx)
        self.spin_hot.setToolTip(self.tr(
            "Sigma threshold for hot-pixel detection. Lower = more aggressive. Pixels flagged "
            "as hot are replaced by the median of their unflagged neighbors. Default 3.0."))
        self.spin_cold.setToolTip(self.tr(
            "Sigma threshold for cold-pixel detection. Lower = more aggressive. Default 3.0."))
        self.cmb_bayer.setToolTip(self.tr(
            "How neighbors are compared. Auto-detect reads BAYERPAT from the FITS header of "
            "a 2-D mosaic; None is for mono or debayered RGB; a pattern forces same-color neighbors."))

        form = QFormLayout(self)
        form.addRow(self.tr("Hot pixels σ (0.5–10):"), self.spin_hot)
        form.addRow(self.tr("Cold pixels σ (0.5–10):"), self.spin_cold)
        form.addRow("", self.chk_hot)
        form.addRow("", self.chk_cold)
        form.addRow(self.tr("Bayer pattern:"), self.cmb_bayer)

        btns = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel,
            parent=self,
        )
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        form.addRow(btns)
        _label_tips(self)

    def result_dict(self) -> dict:
        out = dict(self._initial)
        out.update({
            "hot_sigma": float(self.spin_hot.value()),
            "cold_sigma": float(self.spin_cold.value()),
            "correct_hot": bool(self.chk_hot.isChecked()),
            "correct_cold": bool(self.chk_cold.isChecked()),
            "bayer_pattern": str(self.cmb_bayer.currentData() or ""),
        })
        return out

class _TextureClarityPresetDialog(QDialog):
    """Preset editor for Texture & Clarity. Matches parameter set of
    texture_clarity_headless() / TextureClarityDialog sliders."""

    def __init__(self, parent, initial: dict | None = None):
        super().__init__(parent)
        self.setWindowTitle(self.tr("Texture & Clarity — Preset"))
        self.setModal(True)
        cur = dict(initial or {})

        v = QVBoxLayout(self)
        v.setSpacing(6)

        def _spin(minv, maxv, step, decimals, val):
            sp = QDoubleSpinBox(self)
            sp.setRange(float(minv), float(maxv))
            sp.setSingleStep(float(step))
            sp.setDecimals(int(decimals))
            sp.setValue(float(val))
            sp.setFixedWidth(90)
            return sp

        def _row(parent_layout, label_text, spin):
            row = QHBoxLayout()
            lbl = QLabel(label_text, self)
            lbl.setMinimumWidth(150)
            row.addWidget(lbl)
            row.addWidget(spin)
            row.addStretch(1)
            parent_layout.addLayout(row)

        # Texture
        tex_grp = QGroupBox(self.tr("Texture"), self)
        tg = QVBoxLayout(tex_grp)
        self.t_amt = _spin(-1.0, 1.0, 0.05, 2, cur.get("t_amt", 0.0))
        self.t_rad = _spin( 0.1, 10.0, 0.1, 1, cur.get("t_rad", 1.0))
        self.t_amt.setToolTip(self.tr(
            "Positive enhances fine texture, negative smooths it; 0 = off. 0.3-0.6 is "
            "the usual range; above 0.7 noise starts to show."))
        self.t_rad.setToolTip(self.tr(
            "Size of the detail Texture works on, in pixels: small = finest grain and "
            "filaments, large = coarser texture."))
        _row(tg, self.tr("Amount (−1.00 to 1.00):"), self.t_amt)
        _row(tg, self.tr("Radius (0.1 – 10.0 px):"),  self.t_rad)
        v.addWidget(tex_grp)

        # Unsharp Mask
        usm_grp = QGroupBox(self.tr("Unsharp Mask"), self)
        ug = QVBoxLayout(usm_grp)
        self.u_amt = _spin(0.0, 2.0,  0.05, 2, cur.get("u_amt", 0.0))
        self.u_rad = _spin(0.1, 10.0, 0.1,  1, cur.get("u_rad", 2.0))
        self.u_thr = _spin(0.0, 0.1,  0.001, 3, cur.get("u_thr", 0.0))
        self.u_amt.setToolTip(self.tr(
            "Strength of the sharpening; 0 = off. 0.5-1.0 is safe; above 1.5 rings "
            "around stars and bright edges."))
        self.u_rad.setToolTip(self.tr(
            "Blur radius (Gaussian sigma) in pixels. 2-4 px suits dust and nebula "
            "filaments; small values sharpen noise too."))
        self.u_thr.setToolTip(self.tr(
            "Differences smaller than this are not sharpened, which protects background "
            "noise. Set it just above the noise, typically 0.003-0.010."))
        _row(ug, self.tr("Amount (0.00 – 2.00):"),     self.u_amt)
        _row(ug, self.tr("Radius (0.1 – 10.0 px):"),   self.u_rad)
        _row(ug, self.tr("Threshold (0.000 – 0.100):"), self.u_thr)
        v.addWidget(usm_grp)

        # Clarity
        clar_grp = QGroupBox(self.tr("Clarity"), self)
        cg = QVBoxLayout(clar_grp)
        self.c_amt = _spin(-1.0, 1.0, 0.05, 2, cur.get("c_amt", 0.0))
        self.c_rad = _spin( 0.1, 10.0, 0.1, 1, cur.get("c_rad", 3.0))
        self.c_amt.setToolTip(self.tr(
            "Positive adds mid-scale local contrast, negative softens it; 0 = off. "
            "0.3-0.5 is the usual range."))
        self.c_rad.setToolTip(self.tr(
            "Size of the features Clarity works on: larger = broader regions. 2-4 is a "
            "usual starting point."))
        _row(cg, self.tr("Amount (−1.00 to 1.00):"), self.c_amt)
        _row(cg, self.tr("Radius (0.1 – 10.0 px):"),  self.c_rad)
        v.addWidget(clar_grp)

        # Clarity midtone mask
        mask_grp = QGroupBox(self.tr("Clarity Mask"), self)
        mg = QVBoxLayout(mask_grp)
        self.mask_str = _spin(0.0, 1.0, 0.05, 2, cur.get("mask_str", 1.0))
        self.mask_str.setToolTip(self.tr(
            "1 = Clarity works on the midtones only; 0 = everywhere, including shadow "
            "dust lanes and highlights."))
        _row(mg, self.tr("Midtone strength (1=midtones, 0=everywhere):"), self.mask_str)
        v.addWidget(mask_grp)

        # Dehaze (whole image)
        dh_grp = QGroupBox(self.tr("Dehaze"), self)
        dg = QVBoxLayout(dh_grp)
        self.dh_amt = _spin(0.0, 1.0, 0.05, 2, cur.get("dh_amt", 0.0))
        self.dh_amt.setToolTip(self.tr(
            "Lifts the haze veil from the whole image: darkens the sky background and "
            "deepens color. 1.00 removes all the measured haze; nothing is clipped."))
        _row(dg, self.tr("Amount (0.00 – 1.00):"), self.dh_amt)
        v.addWidget(dh_grp)

        # OK / Cancel
        btns = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel,
            parent=self,
        )
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        v.addWidget(btns)
        _label_tips(self)

    def result_dict(self) -> dict:
        return {
            "t_amt":    self.t_amt.value(),
            "t_rad":    self.t_rad.value(),
            "u_amt":    self.u_amt.value(),
            "u_rad":    self.u_rad.value(),
            "u_thr":    self.u_thr.value(),
            "c_amt":    self.c_amt.value(),
            "c_rad":    self.c_rad.value(),
            "mask_str": self.mask_str.value(),
            "dh_amt":   self.dh_amt.value(),
        }

class _SyQonToolsPresetDialog(QDialog):
    """
    Preset editor for command_id="syqontools"

    Families:
      studio     — SyQon Studio neural CLI (all models: Prism / Parallax /
                   Axiom / Deep Gradient) — the consolidated path
      starless   — (legacy) model kind + temp stretch
      denoise    — (legacy) Prism Mini/Deep + all Prism settings
      sharpening — (legacy) Parallax: correction, star reduction, sharpen strength
    """
    def __init__(self, parent=None, initial: dict | None = None):
        super().__init__(parent)
        self.setWindowTitle(self.tr("SyQon Tools — Preset"))
        init = dict(initial or {})
 
        lay = QVBoxLayout(self)
        form = QFormLayout()
 
        # ── Family ──
        self.cmb_family = QComboBox(self)
        self.cmb_family.addItem(self.tr("Studio (all models)"),   "studio")
        self.cmb_family.addItem(self.tr("Starless (legacy)"),     "starless")
        self.cmb_family.addItem(self.tr("Denoise (legacy)"),      "denoise")
        self.cmb_family.addItem(self.tr("Sharpening (legacy)"),   "sharpening")
 
        fam0 = str(init.get("family", "studio") or "studio").strip().lower()
        idx  = self.cmb_family.findData(fam0)
        if idx < 0: idx = 0
        self.cmb_family.setCurrentIndex(idx)
        self.cmb_family.setToolTip(self.tr(
            "Studio runs every SyQon model through the SyQon Studio app, which must be "
            "installed. The legacy entries run SyQon model files you install into SASpro yourself."))
        form.addRow(self.tr("Tool family:"), self.cmb_family)
 
        lay.addLayout(form)

        # ── Studio group (SyQon Studio neural CLI) ──
        # Single source of truth for the model list; fall back to a static copy
        # if the module can't be imported at editor-open time.
        try:
            from setiastro.saspro.syqon_studio import STUDIO_MODELS as _SM, studio_family_for as _sff
            self._studio_fam = {m[0]: m[3] for m in _SM}
            _studio_choices = [(m[0], _tr_ctx("SyQonStudio", m[1])) for m in _SM]
        except Exception:
            _studio_choices = [
                ("prism-essential", "Prism Essential — Denoise"),
                ("prism-advanced",  "Prism Deep Advanced — Denoise"),
                ("prism-ultra",     "Prism Deep Ultra — Denoise"),
                ("prism-max",       "Prism Deep Max — Denoise"),
                ("prism-legacy-v1", "Prism Legacy V1 — Denoise"),
                ("prism-legacy-v2", "Prism Legacy V2 — Denoise"),
                ("parallax",        "Parallax — Correct / Reduce / Deblur"),
                ("axiom",           "Axiom V3 — Starless"),
                ("deep-gradient",   "Deep Gradient — Gradient removal"),
            ]
            self._studio_fam = {
                "prism-essential": "prism", "prism-advanced": "prism", "prism-ultra": "prism",
                "prism-max": "prism", "prism-legacy-v1": "prism", "prism-legacy-v2": "prism",
                "parallax": "parallax", "axiom": "axiom", "deep-gradient": "deep-gradient",
            }

        self.grp_studio = QGroupBox(self.tr("SyQon Studio Preset"), self)
        fst = QFormLayout(self.grp_studio)

        self.cmb_studio_model = QComboBox(self)
        for _mid, _label in _studio_choices:
            self.cmb_studio_model.addItem(_label, userData=_mid)
        _sm0 = str(init.get("studio_model", "prism-essential") or "prism-essential").strip()
        _smi = self.cmb_studio_model.findData(_sm0)
        self.cmb_studio_model.setCurrentIndex(max(0, _smi))
        self.cmb_studio_model.setToolTip(self.tr(
            "Which SyQon model runs: Prism denoises, Parallax corrects stars, reduces them "
            "and deblurs, Axiom removes stars, Deep Gradient removes gradients."))
        fst.addRow(self.tr("Model:"), self.cmb_studio_model)

        self.cmb_studio_domain = QComboBox(self)
        self.cmb_studio_domain.addItem(self.tr("Auto (read metadata)"), userData="auto")
        self.cmb_studio_domain.addItem(self.tr("Linear"), userData="linear")
        self.cmb_studio_domain.addItem(self.tr("Non-linear"), userData="nonlinear")
        _sd = self.cmb_studio_domain.findData(str(init.get("studio_domain", "auto") or "auto").lower())
        self.cmb_studio_domain.setCurrentIndex(max(0, _sd))
        self.cmb_studio_domain.setToolTip(self.tr(
            "Whether the image is linear (not yet stretched) or non-linear (stretched). Auto "
            "reads it from the image's metadata. Set it by hand if SyQon reports a domain error."))
        fst.addRow(self.tr("Input domain:"), self.cmb_studio_domain)

        self.spin_studio_tile = QSpinBox(self)
        self.spin_studio_tile.setRange(256, 2048); self.spin_studio_tile.setSingleStep(64)
        self.spin_studio_tile.setValue(int(init.get("studio_tile", 512)))
        self.spin_studio_tile.setToolTip(self.tr(
            "Prism and Parallax process the image in square tiles of this size, in pixels. "
            "Larger tiles need more GPU memory. Typical 512."))
        fst.addRow(self.tr("Tile size:"), self.spin_studio_tile)

        self.spin_studio_overlap = QSpinBox(self)
        self.spin_studio_overlap.setRange(0, 512)
        self.spin_studio_overlap.setValue(int(init.get("studio_overlap", 64)))
        self.spin_studio_overlap.setToolTip(self.tr(
            "Pixels each tile shares with its neighbors, to hide seams (Prism and Parallax "
            "only). Higher = smoother seams, slower. Typical 64."))
        fst.addRow(self.tr("Overlap:"), self.spin_studio_overlap)

        self.spin_studio_app = QDoubleSpinBox(self)
        self.spin_studio_app.setRange(0.0, 1.0); self.spin_studio_app.setDecimals(2)
        self.spin_studio_app.setSingleStep(0.05)
        self.spin_studio_app.setValue(float(init.get("studio_application", 1.0)))
        self.spin_studio_app.setToolTip(self.tr(
            "How much of the denoised result to keep: 1.00 = all of it, 0.50 = half original, "
            "half denoised. Lower keeps more of the original grain."))
        self.lbl_studio_app = QLabel(self.tr("Application (blend):"), self)
        fst.addRow(self.lbl_studio_app, self.spin_studio_app)

        # Parallax sub-controls
        self.cmb_studio_px_family = QComboBox(self)
        self.cmb_studio_px_family.addItem(self.tr("Aesthetics"), userData="aesthetics")
        self.cmb_studio_px_family.addItem(self.tr("Classic"), userData="classic")
        _pf = self.cmb_studio_px_family.findData(str(init.get("studio_px_family", "aesthetics") or "aesthetics").lower())
        self.cmb_studio_px_family.setCurrentIndex(max(0, _pf))
        self.cmb_studio_px_family.setToolTip(self.tr(
            "Which Parallax model set to use: Classic (natural look) or Aesthetics (more "
            "defined). Parallax Nano has a single set and ignores this."))
        self.row_studio_px_family_lbl = QLabel(self.tr("Parallax family:"), self)
        fst.addRow(self.row_studio_px_family_lbl, self.cmb_studio_px_family)

        self.chk_studio_px_correct = QCheckBox(self.tr("Stellar correction / defect repair"), self)
        self.chk_studio_px_correct.setChecked(bool(init.get("studio_px_correct", True)))
        self.chk_studio_px_correct.setToolTip(self.tr(
            "Repairs star shapes distorted by the optics (aberrations) and other image "
            "defects. Runs before star reduction and deblur."))
        fst.addRow("", self.chk_studio_px_correct)

        _red = QWidget(self); _redl = QHBoxLayout(_red); _redl.setContentsMargins(0, 0, 0, 0)
        self.chk_studio_px_reduce = QCheckBox(self.tr("Star reduction"), self)
        self.chk_studio_px_reduce.setChecked(bool(init.get("studio_px_reduce", True)))
        self.spin_studio_px_reduce = QSpinBox(self); self.spin_studio_px_reduce.setRange(0, 10)
        self.spin_studio_px_reduce.setValue(int(init.get("studio_px_reduce_level", 5)))
        self.spin_studio_px_reduce.setFixedWidth(56)
        for _w in (self.chk_studio_px_reduce, self.spin_studio_px_reduce):
            _w.setToolTip(self.tr("Shrinks stars. Level 0-10: higher = smaller stars. Typical 5."))
        _redl.addWidget(self.chk_studio_px_reduce); _redl.addWidget(QLabel(self.tr("level:"), self))
        _redl.addWidget(self.spin_studio_px_reduce); _redl.addStretch(1)
        fst.addRow("", _red)

        _deb = QWidget(self); _debl = QHBoxLayout(_deb); _debl.setContentsMargins(0, 0, 0, 0)
        self.chk_studio_px_deblur = QCheckBox(self.tr("Deblur (deconvolution)"), self)
        self.chk_studio_px_deblur.setChecked(bool(init.get("studio_px_deblur", True)))
        self.spin_studio_px_deblur = QDoubleSpinBox(self); self.spin_studio_px_deblur.setRange(0.0, 1.0)
        self.spin_studio_px_deblur.setDecimals(2); self.spin_studio_px_deblur.setSingleStep(0.05)
        self.spin_studio_px_deblur.setValue(float(init.get("studio_px_deblur_strength", 0.5)))
        self.spin_studio_px_deblur.setFixedWidth(64)
        for _w in (self.chk_studio_px_deblur, self.spin_studio_px_deblur):
            _w.setToolTip(self.tr(
                "Sharpens detail by reversing blur (deconvolution). Strength 0-1: higher = sharper, "
                "with more risk of artifacts. Typical 0.5."))
        _debl.addWidget(self.chk_studio_px_deblur); _debl.addWidget(QLabel(self.tr("strength:"), self))
        _debl.addWidget(self.spin_studio_px_deblur); _debl.addStretch(1)
        fst.addRow("", _deb)

        # Axiom sub-controls
        self.cmb_studio_ax_stretch = QComboBox(self)
        self.cmb_studio_ax_stretch.addItem(self.tr("Auto"), userData="auto")
        self.cmb_studio_ax_stretch.addItem(self.tr("Identity (already stretched)"), userData="identity")
        self.cmb_studio_ax_stretch.addItem(self.tr("Custom"), userData="custom")
        _ax = self.cmb_studio_ax_stretch.findData(str(init.get("studio_ax_stretch", "auto") or "auto").lower())
        self.cmb_studio_ax_stretch.setCurrentIndex(max(0, _ax))
        self.cmb_studio_ax_stretch.setToolTip(self.tr(
            "How Axiom stretches the image for star removal. Auto: Axiom picks a stretch (for "
            "linear images). Identity: the image is already stretched. Custom: use the points below."))
        self.row_studio_ax_stretch_lbl = QLabel(self.tr("Axiom stretch:"), self)
        fst.addRow(self.row_studio_ax_stretch_lbl, self.cmb_studio_ax_stretch)

        _axc = QWidget(self); _axcl = QHBoxLayout(_axc); _axcl.setContentsMargins(0, 0, 0, 0)
        self.spin_studio_ax_black = QDoubleSpinBox(self); self.spin_studio_ax_black.setRange(0.0, 1.0)
        self.spin_studio_ax_black.setDecimals(4); self.spin_studio_ax_black.setSingleStep(0.001)
        self.spin_studio_ax_black.setValue(float(init.get("studio_ax_black", 0.0)))
        self.spin_studio_ax_mid = QDoubleSpinBox(self); self.spin_studio_ax_mid.setRange(0.0, 1.0)
        self.spin_studio_ax_mid.setDecimals(4); self.spin_studio_ax_mid.setSingleStep(0.001)
        self.spin_studio_ax_mid.setValue(float(init.get("studio_ax_mid", 0.25)))
        self.spin_studio_ax_white = QDoubleSpinBox(self); self.spin_studio_ax_white.setRange(0.0, 1.0)
        self.spin_studio_ax_white.setDecimals(4); self.spin_studio_ax_white.setSingleStep(0.001)
        self.spin_studio_ax_white.setValue(float(init.get("studio_ax_white", 1.0)))
        for _sp in (self.spin_studio_ax_black, self.spin_studio_ax_mid, self.spin_studio_ax_white):
            _sp.setToolTip(self.tr(
                "Black point, midtone and white point of the Custom stretch, on a 0-1 scale. "
                "Used only when Axiom stretch is Custom."))
        for _cap, _sp in ((self.tr("black"), self.spin_studio_ax_black), (self.tr("mid"), self.spin_studio_ax_mid), (self.tr("white"), self.spin_studio_ax_white)):
            _axcl.addWidget(QLabel(_cap, self)); _axcl.addWidget(_sp)
        _axcl.addStretch(1)
        self.row_studio_ax_custom = _axc
        self.row_studio_ax_custom_lbl = QLabel(self.tr("Custom points:"), self)
        fst.addRow(self.row_studio_ax_custom_lbl, _axc)

        self.chk_studio_ax_stars = QCheckBox(self.tr("Also create a Stars-Only document"), self)
        self.chk_studio_ax_stars.setChecked(bool(init.get("studio_ax_make_stars", True)))
        self.chk_studio_ax_stars.setToolTip(self.tr(
            "Also opens the removed stars as a new image, so you can add them back after "
            "processing the starless image."))
        fst.addRow("", self.chk_studio_ax_stars)

        # Deep Gradient sub-control
        self.chk_studio_dg_gradient = QCheckBox(self.tr("Also create the extracted-gradient document"), self)
        self.chk_studio_dg_gradient.setChecked(bool(init.get("studio_dg_make_gradient", False)))
        self.chk_studio_dg_gradient.setToolTip(self.tr(
            "Also opens the removed gradient as a new image, so you can check what was taken out."))
        fst.addRow("", self.chk_studio_dg_gradient)

        lay.addWidget(self.grp_studio)

        # keep a list of every studio widget so we can toggle the whole group
        self._studio_widgets = [
            self.cmb_studio_model, self.cmb_studio_domain, self.spin_studio_tile,
            self.spin_studio_overlap, self.spin_studio_app, self.lbl_studio_app,
            self.cmb_studio_px_family, self.row_studio_px_family_lbl,
            self.chk_studio_px_correct, self.chk_studio_px_reduce, self.spin_studio_px_reduce,
            self.chk_studio_px_deblur, self.spin_studio_px_deblur,
            self.cmb_studio_ax_stretch, self.row_studio_ax_stretch_lbl,
            self.row_studio_ax_custom, self.row_studio_ax_custom_lbl,
            self.chk_studio_ax_stars, self.chk_studio_dg_gradient,
        ]
        self.cmb_studio_model.currentIndexChanged.connect(self._studio_sync)
        self.cmb_studio_ax_stretch.currentIndexChanged.connect(self._studio_sync)
        self.chk_studio_px_reduce.toggled.connect(lambda on: self.spin_studio_px_reduce.setEnabled(on))
        self.chk_studio_px_deblur.toggled.connect(lambda on: self.spin_studio_px_deblur.setEnabled(on))

        # ── Starless group ──
        self.grp_starless = QGroupBox(self.tr("Starless Preset"), self)
        fs = QFormLayout(self.grp_starless)
 
        self.cmb_starless_model = QComboBox(self)
        self.cmb_starless_model.addItem("Nadir",     "nadir")
        self.cmb_starless_model.addItem("AxiomV2",   "axiomv2")
        self.cmb_starless_model.addItem("AxiomV2.1", "axiomv2.1")
        self.cmb_starless_model.addItem("AxiomV2.2", "axiomv2.2")
        sm0 = str(init.get("starless_model_kind", "nadir") or "nadir").strip().lower()
        idx = self.cmb_starless_model.findData(sm0)
        self.cmb_starless_model.setCurrentIndex(max(0, idx))
        fs.addRow(self.tr("Model:"), self.cmb_starless_model)
 
        self.chk_starless_mtf = QCheckBox(self.tr("Apply temporary stretch (recommended for linear data)"), self)
        self.chk_starless_mtf.setChecked(bool(init.get("starless_use_mtf", True)))
        self.chk_starless_mtf.setToolTip(self.tr(
            "Stretches a linear image before the model sees it and undoes the stretch on the "
            "result, so the image stays linear. Turn off only if the image is already stretched."))
        fs.addRow("", self.chk_starless_mtf)
 
        self.spin_starless_mtf = QDoubleSpinBox(self)
        self.spin_starless_mtf.setRange(0.01, 0.50); self.spin_starless_mtf.setDecimals(3)
        self.spin_starless_mtf.setSingleStep(0.01)
        self.spin_starless_mtf.setValue(float(init.get("starless_mtf_target_median", 0.25)))
        self.spin_starless_mtf.setToolTip(self.tr(
            "Background brightness the temporary stretch aims for, on a 0-1 scale. "
            "Higher = brighter image fed to the model. Typical 0.25."))
        self.spin_starless_mtf.setEnabled(self.chk_starless_mtf.isChecked())
        self.chk_starless_mtf.toggled.connect(self.spin_starless_mtf.setEnabled)
        fs.addRow(self.tr("Stretch target median:"), self.spin_starless_mtf)
 
        lay.addWidget(self.grp_starless)
 
        # ── Prism group ──
        self.grp_prism = QGroupBox(self.tr("Prism Preset"), self)
        fp = QFormLayout(self.grp_prism)
 
        self.cmb_prism_model = QComboBox(self)
        self.cmb_prism_model.addItem(self.tr("Prism Mini (free)"), "prism_mini")
        self.cmb_prism_model.addItem(self.tr("Prism Deep (paid)"), "prism_deep")
        pm0 = str(init.get("prism_model_kind", "prism_mini") or "prism_mini").strip().lower()
        idx = self.cmb_prism_model.findData(pm0)
        self.cmb_prism_model.setCurrentIndex(max(0, idx))
        self.cmb_prism_model.setToolTip(self.tr(
            "Which Prism denoise model to run. Mini is free; Deep is bought from SyQon. "
            "Install it in SyQon Tools first."))
        fp.addRow(self.tr("Model:"), self.cmb_prism_model)
 
        tip_tile = self.tr(
            "The image is processed in square tiles of this size, in pixels. Larger tiles "
            "need more GPU memory; lower it if a run fails for lack of memory. Typical 512.")
        tip_overlap = self.tr(
            "Pixels each tile shares with its neighbors, blended to hide seams. "
            "Higher = smoother seams, slower. Typical 64.")
        tip_pad = self.tr(
            "Mirrors this many pixels around the image border before tiling so edge tiles "
            "have context; they are cropped off afterward. 0 = no padding. Typical: same as Overlap.")
        tip_mtf = self.tr(
            "Stretches a linear image before the model sees it and undoes the stretch on the "
            "result, so the image stays linear. Turn off only if the image is already stretched.")

        self.spin_prism_tile = QSpinBox(self)
        self.spin_prism_tile.setRange(128, 2048)
        self.spin_prism_tile.setValue(int(init.get("prism_tile_size", 512)))
        self.spin_prism_tile.setToolTip(tip_tile)
        fp.addRow(self.tr("Tile size:"), self.spin_prism_tile)
 
        self.spin_prism_overlap = QSpinBox(self)
        self.spin_prism_overlap.setRange(16, 512)
        self.spin_prism_overlap.setValue(int(init.get("prism_overlap", 64)))
        self.spin_prism_overlap.setToolTip(tip_overlap)
        fp.addRow(self.tr("Overlap:"), self.spin_prism_overlap)
 
        self.spin_prism_pad = QSpinBox(self)
        self.spin_prism_pad.setRange(0, 2048)
        self.spin_prism_pad.setValue(int(init.get("prism_pad", 64)))
        self.spin_prism_pad.setToolTip(tip_pad)
        fp.addRow(self.tr("Edge pad:"), self.spin_prism_pad)
 
        self.spin_prism_strength = QDoubleSpinBox(self)
        self.spin_prism_strength.setRange(0.0, 1.0); self.spin_prism_strength.setDecimals(2)
        self.spin_prism_strength.setSingleStep(0.01)
        self.spin_prism_strength.setValue(float(init.get("prism_strength", 0.85)))
        self.spin_prism_strength.setToolTip(self.tr(
            "Blend of the denoised result with the original: 1.00 = fully denoised, "
            "0 = unchanged. Lower keeps more of the original grain. Typical 0.85."))
        fp.addRow(self.tr("Strength:"), self.spin_prism_strength)
 
        self.chk_prism_mtf = QCheckBox(self.tr("Apply temporary stretch for model"), self)
        self.chk_prism_mtf.setChecked(bool(init.get("prism_use_mtf", True)))
        self.chk_prism_mtf.setToolTip(tip_mtf)
        fp.addRow("", self.chk_prism_mtf)
 
        self.spin_prism_mtf = QDoubleSpinBox(self)
        self.spin_prism_mtf.setRange(0.01, 0.50); self.spin_prism_mtf.setDecimals(3)
        self.spin_prism_mtf.setSingleStep(0.01)
        self.spin_prism_mtf.setValue(float(init.get("prism_mtf_target_median", 0.10)))
        self.spin_prism_mtf.setEnabled(self.chk_prism_mtf.isChecked())
        self.chk_prism_mtf.toggled.connect(self.spin_prism_mtf.setEnabled)
        self.spin_prism_mtf.setToolTip(self.tr(
            "Background brightness the temporary stretch aims for, on a 0-1 scale. "
            "Higher = brighter image fed to the model. Typical 0.10."))
        fp.addRow(self.tr("MTF target median:"), self.spin_prism_mtf)
 
        self.chk_prism_amp = QCheckBox(self.tr("Use AMP (mixed precision)"), self)
        self.chk_prism_amp.setChecked(bool(init.get("prism_use_amp", False)))
        self.chk_prism_amp.setToolTip(self.tr(
            "Runs the model at 16-bit precision on NVIDIA and Apple Silicon GPUs: faster "
            "and uses less GPU memory. Has no effect on other devices."))
        fp.addRow("", self.chk_prism_amp)
 
        lay.addWidget(self.grp_prism)
 
        # ── Parallax group ──
        self.grp_parallax = QGroupBox(self.tr("Parallax Preset"), self)
        fpar = QFormLayout(self.grp_parallax)

        self.cmb_par_mode = QComboBox(self)
        self.cmb_par_mode.addItem(self.tr("Natural"), userData="classic")
        self.cmb_par_mode.addItem(self.tr("Defined"), userData="aesthetics")
        _pm = str(init.get("parallax_mode", "classic") or "classic").strip().lower()
        _pmi = self.cmb_par_mode.findData(_pm)
        self.cmb_par_mode.setCurrentIndex(max(0, _pmi))
        self.cmb_par_mode.setToolTip(self.tr(
            "Which Parallax model set to run. Natural and Defined are separate sets with "
            "different looks; each needs its own model files."))
        fpar.addRow(self.tr("Mode:"), self.cmb_par_mode)

        self.chk_par_correct = QCheckBox(self.tr("Aberration correction"), self)
        self.chk_par_correct.setChecked(bool(init.get("parallax_correct", True)))
        self.chk_par_correct.setToolTip(self.tr(
            "Runs the Correction model first, which fixes star shapes distorted by the "
            "optics (aberrations). Needs the Correction model for the selected mode."))
        fpar.addRow("", self.chk_par_correct)
 
        # Star reduction + correction on same row
        star_row = QWidget(self)
        star_lay = QHBoxLayout(star_row)
        star_lay.setContentsMargins(0, 0, 0, 0); star_lay.setSpacing(12)
        star_lbl = QLabel(self.tr("Star reduction (0=off, 1–10):"), self)
        self.spin_par_star = QSpinBox(self)
        self.spin_par_star.setRange(0, 10)
        self.spin_par_star.setValue(int(init.get("parallax_star_level", 3)))
        self.spin_par_star.setFixedWidth(52)
        self.spin_par_star.setToolTip(self.tr(
            "How much to shrink stars. 0 = off; 1–6 set the model's strength; 7–10 run the "
            "model at 5 and then erode the star cores (10 = stars nearly removed). Typical 3."))
        star_lay.addWidget(star_lbl)
        star_lay.addWidget(self.spin_par_star)
        star_lay.addStretch(1)
        fpar.addRow(star_row)
 
        self.spin_par_sharpen = QDoubleSpinBox(self)
        self.spin_par_sharpen.setRange(0.0, 1.0); self.spin_par_sharpen.setDecimals(2)
        self.spin_par_sharpen.setSingleStep(0.05)
        self.spin_par_sharpen.setValue(float(init.get("parallax_sharpen_alpha", 0.7)))
        self.spin_par_sharpen.setToolTip(self.tr(
            "How strongly the Sharpen model is applied: 0 = off, 1.00 = the model's full "
            "result. Typical 0.70."))
        fpar.addRow(self.tr("Sharpen strength:"), self.spin_par_sharpen)
 
        self.spin_par_tile = QSpinBox(self)
        self.spin_par_tile.setRange(128, 2048)
        self.spin_par_tile.setValue(int(init.get("parallax_tile_size", 512)))
        self.spin_par_tile.setToolTip(tip_tile)
        fpar.addRow(self.tr("Tile size:"), self.spin_par_tile)
 
        self.spin_par_overlap = QSpinBox(self)
        self.spin_par_overlap.setRange(8, 512)
        self.spin_par_overlap.setValue(int(init.get("parallax_overlap", 64)))
        self.spin_par_overlap.setToolTip(tip_overlap)
        fpar.addRow(self.tr("Overlap:"), self.spin_par_overlap)
 
        self.spin_par_pad = QSpinBox(self)
        self.spin_par_pad.setRange(0, 2048)
        self.spin_par_pad.setValue(int(init.get("parallax_pad", 96)))
        self.spin_par_pad.setToolTip(tip_pad)
        fpar.addRow(self.tr("Edge pad:"), self.spin_par_pad)

        self.cmb_par_batch = QComboBox(self)
        for _l in ("Auto", "1", "2", "4", "8"):
            self.cmb_par_batch.addItem(_l, userData=_l)
        _b = str(init.get("parallax_batch_size", "Auto") or "Auto")
        _bi = self.cmb_par_batch.findData(_b)
        self.cmb_par_batch.setCurrentIndex(max(0, _bi))
        self.cmb_par_batch.setToolTip(self.tr(
            "How many tiles the GPU processes at once. Auto picks from the tile size and GPU "
            "memory. Higher can be faster on a GPU with plenty of memory but may run out of "
            "it. CPU always uses 1; DirectML at most 2."))
        fpar.addRow(self.tr("Batch size:"), self.cmb_par_batch)
 
        self.chk_par_mtf = QCheckBox(self.tr("Apply temporary stretch (recommended for linear data)"), self)
        self.chk_par_mtf.setChecked(bool(init.get("parallax_use_mtf", True)))
        self.chk_par_mtf.setToolTip(tip_mtf)
        fpar.addRow("", self.chk_par_mtf)
 
        self.spin_par_mtf = QDoubleSpinBox(self)
        self.spin_par_mtf.setRange(0.01, 0.50); self.spin_par_mtf.setDecimals(3)
        self.spin_par_mtf.setSingleStep(0.01)
        self.spin_par_mtf.setValue(float(init.get("parallax_mtf_target", 0.15)))
        self.spin_par_mtf.setEnabled(self.chk_par_mtf.isChecked())
        self.spin_par_mtf.setToolTip(self.tr(
            "Background brightness the temporary stretch aims for, on a 0-1 scale. "
            "Higher = brighter image fed to the model. Typical 0.15."))
        fpar.addRow(self.tr("MTF target median:"), self.spin_par_mtf)

        self.chk_par_mtf_linked = QCheckBox(self.tr("Linked stretch (preserves star colors)"), self)
        self.chk_par_mtf_linked.setChecked(bool(init.get("parallax_mtf_linked", False)))
        self.chk_par_mtf_linked.setEnabled(self.chk_par_mtf.isChecked())
        self.chk_par_mtf_linked.setToolTip(self.tr(
            "Unlinked stretch applies independent per-channel blackpoint which can shift star colors.\n"
            "Linked stretch uses one combined stretch for all channels, preserving star colors."
        ))
        fpar.addRow("", self.chk_par_mtf_linked)
        self.chk_par_mtf.toggled.connect(self.spin_par_mtf.setEnabled)
        self.chk_par_mtf.toggled.connect(self.chk_par_mtf_linked.setEnabled)
 
        lay.addWidget(self.grp_parallax)
 
        btns = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel,
            parent=self
        )
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        lay.addWidget(btns)
 
        self.cmb_family.currentIndexChanged.connect(self._sync_visibility)
        self._sync_visibility()
        _label_tips(self)
 
    def _sync_visibility(self):
        fam = str(self.cmb_family.currentData() or "studio")
        self.grp_studio.setVisible(fam == "studio")
        self.grp_starless.setVisible(fam == "starless")
        self.grp_prism.setVisible(fam == "denoise")
        self.grp_parallax.setVisible(fam == "sharpening")
        if fam == "studio":
            self._studio_sync()

    def _studio_sync(self):
        """Enable only the sub-controls relevant to the selected Studio model."""
        mid = str(self.cmb_studio_model.currentData() or "prism-essential")
        fam = self._studio_fam.get(mid, "prism")

        is_prism = (fam == "prism")
        is_parallax = (fam == "parallax")
        is_axiom = (fam == "axiom")
        is_gradient = (fam == "deep-gradient")

        # Application: Prism only. Tile/overlap: Prism + Parallax.
        self.lbl_studio_app.setVisible(is_prism)
        self.spin_studio_app.setVisible(is_prism)
        self.spin_studio_tile.setEnabled(is_prism or is_parallax)
        self.spin_studio_overlap.setEnabled(is_prism or is_parallax)

        for w in (self.cmb_studio_px_family, self.row_studio_px_family_lbl,
                  self.chk_studio_px_correct, self.chk_studio_px_reduce,
                  self.spin_studio_px_reduce, self.chk_studio_px_deblur,
                  self.spin_studio_px_deblur):
            w.setVisible(is_parallax)
        # keep the reduction/deblur amount enable-state honest even when shown
        self.spin_studio_px_reduce.setEnabled(is_parallax and self.chk_studio_px_reduce.isChecked())
        self.spin_studio_px_deblur.setEnabled(is_parallax and self.chk_studio_px_deblur.isChecked())

        for w in (self.cmb_studio_ax_stretch, self.row_studio_ax_stretch_lbl,
                  self.row_studio_ax_custom, self.row_studio_ax_custom_lbl,
                  self.chk_studio_ax_stars):
            w.setVisible(is_axiom)
        self.row_studio_ax_custom.setEnabled(
            is_axiom and self.cmb_studio_ax_stretch.currentData() == "custom"
        )

        self.chk_studio_dg_gradient.setVisible(is_gradient)
 
    def result_dict(self) -> dict:
        return {
            "family":   str(self.cmb_family.currentData() or "studio"),
            "auto_run": True,

            # Studio (SyQon neural CLI)
            "studio_model":             str(self.cmb_studio_model.currentData() or "prism-essential"),
            "studio_domain":            str(self.cmb_studio_domain.currentData() or "auto"),
            "studio_tile":              int(self.spin_studio_tile.value()),
            "studio_overlap":           int(self.spin_studio_overlap.value()),
            "studio_application":       float(self.spin_studio_app.value()),
            "studio_px_family":         str(self.cmb_studio_px_family.currentData() or "aesthetics"),
            "studio_px_correct":        bool(self.chk_studio_px_correct.isChecked()),
            "studio_px_reduce":         bool(self.chk_studio_px_reduce.isChecked()),
            "studio_px_reduce_level":   int(self.spin_studio_px_reduce.value()),
            "studio_px_deblur":         bool(self.chk_studio_px_deblur.isChecked()),
            "studio_px_deblur_strength": float(self.spin_studio_px_deblur.value()),
            "studio_ax_stretch":        str(self.cmb_studio_ax_stretch.currentData() or "auto"),
            "studio_ax_black":          float(self.spin_studio_ax_black.value()),
            "studio_ax_mid":            float(self.spin_studio_ax_mid.value()),
            "studio_ax_white":          float(self.spin_studio_ax_white.value()),
            "studio_ax_make_stars":     bool(self.chk_studio_ax_stars.isChecked()),
            "studio_dg_make_gradient":  bool(self.chk_studio_dg_gradient.isChecked()),

            # Starless
            "starless_model_kind":        str(self.cmb_starless_model.currentData() or "nadir"),
            "starless_use_mtf":           bool(self.chk_starless_mtf.isChecked()),
            "starless_mtf_target_median": float(self.spin_starless_mtf.value()),
 
            # Prism
            "prism_model_kind":        str(self.cmb_prism_model.currentData() or "prism_mini"),
            "prism_tile_size":         int(self.spin_prism_tile.value()),
            "prism_overlap":           int(self.spin_prism_overlap.value()),
            "prism_pad":               int(self.spin_prism_pad.value()),
            "prism_strength":          float(self.spin_prism_strength.value()),
            "prism_use_mtf":           bool(self.chk_prism_mtf.isChecked()),
            "prism_mtf_target_median": float(self.spin_prism_mtf.value()),
            "prism_use_amp":           bool(self.chk_prism_amp.isChecked()),
 
            # Parallax
            "parallax_mode":          str(self.cmb_par_mode.currentData() or "classic"),
            "parallax_correct":       bool(self.chk_par_correct.isChecked()),
            "parallax_star_level":    int(self.spin_par_star.value()),
            "parallax_sharpen_alpha": float(self.spin_par_sharpen.value()),
            "parallax_tile_size":     int(self.spin_par_tile.value()),
            "parallax_overlap":       int(self.spin_par_overlap.value()),
            "parallax_pad":           int(self.spin_par_pad.value()),
            "parallax_use_mtf":       bool(self.chk_par_mtf.isChecked()),
            "parallax_mtf_target":    float(self.spin_par_mtf.value()),
            "parallax_mtf_linked":    bool(self.chk_par_mtf_linked.isChecked()),
            "parallax_batch_size":    str(self.cmb_par_batch.currentData() or "Auto"),
        }

class _SRGCPresetDialog(QDialog):
    """
    Small preset form for Survey Reference Gradient Correction.

    Every control mirrors a key of srgc_params_from_preset() and carries the
    same bounds, so a preset edited here can never ask for something the
    live dialog would refuse.

    The survey list is imported LAZILY. shortcuts.py is pulled in early and
    by a lot of modules; survey_gradient drags in abe, astropy.wcs and the
    reproject stack, and making every SASpro start pay for that so a
    right-click menu can be populated would be a poor trade. If the import
    fails the combo stays editable with whatever name the preset carried, so
    an existing shortcut is never silently rewritten to a different survey.
    """

    def __init__(self, parent=None, initial: dict | None = None):
        super().__init__(parent)
        self.setWindowTitle(self.tr("Survey Gradient — Preset"))
        init = dict(initial or {})

        self.combo_survey = QComboBox()
        self.combo_survey.setEditable(True)
        _default = ""
        try:
            from setiastro.saspro.survey_gradient import (
                SURVEYS as _SURVEYS, DEFAULT_SURVEY as _DEF, _AVAILABILITY)
            _default = _DEF
            for _n, _i in _SURVEYS.items():
                self.combo_survey.addItem(_n, userData=_n)
                tag = _i.get("availability", "verified")
                if tag != "verified":
                    # Same warning the live dialog shows, so a preset is not
                    # built on a survey that cannot currently fetch.
                    self.combo_survey.setItemData(
                        self.combo_survey.count() - 1,
                        _tr_ctx("SurveyGradient", _AVAILABILITY.get(tag, "")),
                        Qt.ItemDataRole.ToolTipRole)
        except Exception:
            pass
        _want = str(init.get("survey", _default) or _default)
        _i = self.combo_survey.findText(_want)
        if _i >= 0:
            self.combo_survey.setCurrentIndex(_i)
        elif _want:
            self.combo_survey.setEditText(_want)
        self.combo_survey.setToolTip(self.tr(
            "The published all-sky survey downloaded as the reference for this field. "
            "Its background tells SRGC which part of your background is gradient."))

        self.spin_work = QSpinBox()
        self.spin_work.setRange(256, 4096); self.spin_work.setSingleStep(256)
        self.spin_work.setValue(int(init.get("work_long_side", 1024)))
        self.spin_work.setToolTip(
            self.tr("Long side of the grid the reference is fetched on and both\n"
            "backgrounds are modelled at. A gradient is low-frequency by\n"
            "definition, so larger is slower without being better."))

        self.spin_degree = QSpinBox()
        self.spin_degree.setRange(0, 4)
        self.spin_degree.setValue(int(init.get("degree", 1)))
        self.spin_degree.setToolTip(
            self.tr("Polynomial degree for BOTH background models. Keep it low: a\n"
            "high-degree model on the target absorbs real structure before\n"
            "the reference gets a chance to explain it."))

        self.cb_rbf = QCheckBox(self.tr("RBF refinement on both backgrounds"))
        self.cb_rbf.setChecked(bool(init.get("rbf", True)))
        self.cb_rbf.setToolTip(self.tr(
            "Adds a second, flexible stage to both background models for irregular "
            "gradients the polynomial cannot follow."))

        self.spin_samples = QSpinBox()
        self.spin_samples.setRange(20, 4000); self.spin_samples.setSingleStep(20)
        self.spin_samples.setValue(int(init.get("samples", 200)))
        self.spin_samples.setToolTip(self.tr(
            "Number of background sample points, placed away from stars. The same points "
            "serve both your image and the survey, and count only where both are dim."))

        self.spin_patch = QSpinBox()
        self.spin_patch.setRange(5, 151); self.spin_patch.setSingleStep(2)
        self.spin_patch.setValue(int(init.get("patch", 15)))
        self.spin_patch.setToolTip(self.tr(
            "Patch size in work-grid pixels for each sample point. Larger is more robust "
            "against stars but blurs the line between sky and faint extended signal."))

        self.spin_exclude = QSpinBox()
        self.spin_exclude.setRange(0, 95); self.spin_exclude.setSingleStep(5)
        self.spin_exclude.setSuffix(" %")
        self.spin_exclude.setValue(int(init.get("exclude", 50)))
        self.spin_exclude.setToolTip(
            self.tr("Fraction of the SURVEY's brightest pixels that are off-limits\n"
            "to sampling. The survey decides, not your frame — your gradient\n"
            "must not disqualify a location or the fit starves on the bright\n"
            "side."))

        self.spin_protect = QDoubleSpinBox()
        self.spin_protect.setRange(0.5, 20.0); self.spin_protect.setSingleStep(0.5)
        self.spin_protect.setDecimals(1)
        self.spin_protect.setValue(float(init.get("protect_k", 3.0)))
        self.spin_protect.setToolTip(
            self.tr("Signal protection on the reference, in MAD-sigma units.\n"
            "LOWER protects more."))

        self.spin_strength = QSpinBox()
        # Matches the live dialog: >100% is deliberate over-correction.
        self.spin_strength.setRange(0, 150); self.spin_strength.setSuffix(" %")
        self.spin_strength.setValue(int(init.get("strength", 100)))
        self.spin_strength.setToolTip(self.tr(
            "Percent of the modeled gradient to subtract. 100% is the fit; less leaves some "
            "in; more over-corrects and tips the sky the other way."))

        form = QFormLayout(self)
        form.addRow(self.tr("Reference survey:"), self.combo_survey)
        form.addRow(self.tr("Work resolution:"),  self.spin_work)
        form.addRow(self.tr("Background degree:"), self.spin_degree)
        form.addRow(self.tr("Sample points:"),    self.spin_samples)
        form.addRow(self.tr("Patch size (px):"),  self.spin_patch)
        form.addRow(self.tr("Exclude brightest:"), self.spin_exclude)
        form.addRow(self.tr("Protect k (MAD):"),  self.spin_protect)
        form.addRow("", self.cb_rbf)
        form.addRow(self.tr("Strength:"),         self.spin_strength)

        _note = QLabel(
            self.tr("Needs a plate solution and a network connection. A preset always "
            "uses a SURVEY: the dual-scope option in the live tool points at "
            "one array in one session, which a replay could not resolve."))
        _note.setWordWrap(True)
        _note.setStyleSheet("font-size: 10px; color: palette(placeholderText);")
        form.addRow(_note)

        btns = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel, parent=self)
        btns.accepted.connect(self.accept); btns.rejected.connect(self.reject)
        form.addRow(btns)
        _label_tips(self)

    def result_dict(self) -> dict:
        return {
            "survey":         self.combo_survey.currentText().strip(),
            "work_long_side": int(self.spin_work.value()),
            "degree":         int(self.spin_degree.value()),
            "rbf":            bool(self.cb_rbf.isChecked()),
            "samples":        int(self.spin_samples.value()),
            "patch":          int(self.spin_patch.value()),
            "exclude":        int(self.spin_exclude.value()),
            "protect_k":      float(self.spin_protect.value()),
            "strength":       int(self.spin_strength.value()),
        }

class _RemovePedestalPresetDialog(QDialog):
    def __init__(self, parent=None, initial: dict | None = None):
        super().__init__(parent)
        self.setWindowTitle(self.tr("Remove Pedestal — Preset"))
        init = dict(initial or {})

        self.combo_mode = QComboBox()
        self.combo_mode.addItem(self.tr("Image minimum"),        userData="min")
        self.combo_mode.addItem(self.tr("Low percentile"),       userData="percentile")
        self.combo_mode.addItem(self.tr("First non-zero value"), userData="first_nonzero")
        self.combo_mode.addItem(self.tr("Fixed value"),          userData="fixed")
        i = self.combo_mode.findData(str(init.get("mode", "min")).lower())
        self.combo_mode.setCurrentIndex(i if i >= 0 else 0)

        self.spin_pct = QDoubleSpinBox()
        self.spin_pct.setRange(0.0, 50.0); self.spin_pct.setDecimals(3)
        self.spin_pct.setSingleStep(0.05); self.spin_pct.setSuffix(" %")
        self.spin_pct.setValue(float(init.get("percentile", init.get("pct", 0.1))))

        # Fixed value, 16-bit ADU (the Stacking Suite's Pedestal units)
        self.spin_fixed = QDoubleSpinBox()
        self.spin_fixed.setRange(0.0, 65535.0); self.spin_fixed.setDecimals(2)
        self.spin_fixed.setSingleStep(1.0)
        self.spin_fixed.setValue(float(init.get("value", 0.0) or 0.0))
        self.spin_fixed.setToolTip(self.tr(
            "Amount to subtract from every channel (Fixed value only), in 16-bit ADU: "
            "the same units as the Stacking Suite's Pedestal."))

        self.cb_per_channel = QCheckBox(self.tr("Per-channel (RGB)"))
        self.cb_per_channel.setChecked(bool(init.get("per_channel", True)))
        self.combo_mode.setToolTip(self.tr(
            "Which floor value is subtracted. Image minimum: the darkest value. Low percentile: "
            "skips a few very low cold pixels. First non-zero value: for data on a hard zero floor."))
        self.spin_pct.setToolTip(self.tr(
            "Percentile of pixel values to subtract (Low percentile only). 0.1 % is a good "
            "start: it steps past a few cold or hot outliers without eating real signal."))
        self.cb_per_channel.setToolTip(self.tr(
            "On: a separate pedestal for R, G and B (also removes a background color cast). "
            "Off: one pedestal across all channels."))

        form = QFormLayout(self)
        form.addRow(self.tr("Subtract:"), self.combo_mode)
        form.addRow(self.tr("Percentile:"), self.spin_pct)
        form.addRow(self.tr("Value (ADU):"), self.spin_fixed)
        form.addRow("", self.cb_per_channel)

        def _sync(*_):
            self.spin_pct.setEnabled(self.combo_mode.currentData() == "percentile")
            _fixed = self.combo_mode.currentData() == "fixed"
            self.spin_fixed.setEnabled(_fixed)
            self.cb_per_channel.setEnabled(not _fixed)
        self.combo_mode.currentIndexChanged.connect(_sync); _sync()

        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, parent=self)
        btns.accepted.connect(self.accept); btns.rejected.connect(self.reject)
        form.addRow(btns)
        _label_tips(self)

    def result_dict(self) -> dict:
        return {
            "mode": self.combo_mode.currentData() or "min",
            "percentile": float(self.spin_pct.value()),
            "per_channel": bool(self.cb_per_channel.isChecked()),
            "value": float(self.spin_fixed.value()),
        }

class _RemoveGreenPresetDialog(QDialog):
    def __init__(self, parent=None, initial: dict | None = None):
        super().__init__(parent)
        self.setWindowTitle(self.tr("Remove Green — Preset"))
        init = dict(initial or {})

        # Local labels so there’s no external dependency.
        MODE_LABELS = {
            "avg": self.tr("Average of other two channels"),
            "max": self.tr("Max of other two channels"),
            "min": self.tr("Min of other two channels"),
        }
        MODE_INDEX = {"avg": 0, "max": 1, "min": 2}

        # Amount
        self.spin_amount = QDoubleSpinBox()
        self.spin_amount.setRange(0.0, 1.0)
        self.spin_amount.setDecimals(2)
        self.spin_amount.setSingleStep(0.05)
        self.spin_amount.setValue(float(init.get("amount", 1.00)))  # default full SCNR

        # Target channel
        CHANNEL_INDEX = {"G": 0, "R": 1, "B": 2, "M": 3, "C": 4, "Y": 5}
        self.combo_channel = QComboBox()
        self.combo_channel.addItem(self.tr("Green"),   userData="G")
        self.combo_channel.addItem(self.tr("Red"),     userData="R")
        self.combo_channel.addItem(self.tr("Blue"),    userData="B")
        self.combo_channel.addItem(self.tr("Magenta"), userData="M")
        self.combo_channel.addItem(self.tr("Cyan"),    userData="C")
        self.combo_channel.addItem(self.tr("Yellow"),  userData="Y")
        init_ch = str(init.get("channel", init.get("target_channel", "G"))).upper()
        self.combo_channel.setCurrentIndex(CHANNEL_INDEX.get(init_ch, 0))

        # Mode
        self.combo_mode = QComboBox()
        self.combo_mode.addItem(MODE_LABELS["avg"], userData="avg")
        self.combo_mode.addItem(MODE_LABELS["max"], userData="max")
        self.combo_mode.addItem(MODE_LABELS["min"], userData="min")
        init_mode = str(init.get("mode", init.get("neutral_mode", "avg"))).lower()
        self.combo_mode.setCurrentIndex(MODE_INDEX.get(init_mode, 0))

        # Preserve lightness
        self.cb_preserve = QCheckBox(self.tr("Preserve lightness"))
        self.cb_preserve.setChecked(bool(init.get("preserve_lightness", init.get("preserve", True))))
        self.combo_channel.setToolTip(self.tr(
            "The color cast to remove. Green is the usual SCNR use; magenta, cyan and yellow "
            "casts can be removed the same way."))
        self.spin_amount.setToolTip(self.tr(
            "How much of the excess over the neutral level is removed: 1.00 = all of it "
            "(full SCNR), 0 = nothing."))
        self.combo_mode.setToolTip(self.tr(
            "The level the target channel is pulled down to, from the other two channels. "
            "Max removes the least, Min the most, Average is in between."))
        self.cb_preserve.setToolTip(self.tr(
            "Rescales all three channels afterward so each pixel keeps its brightness; "
            "only the color changes."))

        # Layout
        form = QFormLayout(self)
        form.addRow(self.tr("Target channel:"), self.combo_channel)
        form.addRow(self.tr("Amount (0–1):"), self.spin_amount)
        form.addRow(self.tr("Neutral mode:"), self.combo_mode)
        form.addRow("", self.cb_preserve)

        btns = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel,
            parent=self
        )
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        form.addRow(btns)
        _label_tips(self)

    def result_dict(self) -> dict:
        return {
            "amount": float(self.spin_amount.value()),                 # 0..1
            "mode": self.combo_mode.currentData() or "avg",            # "avg" | "max" | "min"
            "preserve_lightness": bool(self.cb_preserve.isChecked()),  # True/False
            "channel": self.combo_channel.currentData() or "G",        # "R" | "G" | "B"
        }


class _BackgroundNeutralPresetDialog(QDialog):
    """
    Preset UI for Background Neutralization:
      • Mode: Auto (default) or Rectangle
      • Rect (normalized): x, y, w, h in [0..1]
    """
    def __init__(self, parent=None, initial: dict | None = None):
        super().__init__(parent)
        self.setWindowTitle(self.tr("Background Neutralization — Preset"))
        init = dict(initial or {})

        # Mode radios
        self.radio_auto = QRadioButton(self.tr("Auto (50×50 finder)"))
        self.radio_rect = QRadioButton(self.tr("Rectangle (normalized coords)"))
        mode = (init.get("mode") or "auto").lower()
        if mode == "rect":
            self.radio_rect.setChecked(True)
        else:
            self.radio_auto.setChecked(True)

        # Rect spinboxes (normalized 0..1)
        rn = init.get("rect_norm") or [0.40, 0.60, 0.08, 0.06]
        self.spin_x = QDoubleSpinBox(); self._cfg_norm_box(self.spin_x, rn[0])
        self.spin_y = QDoubleSpinBox(); self._cfg_norm_box(self.spin_y, rn[1])
        self.spin_w = QDoubleSpinBox(); self._cfg_norm_box(self.spin_w, rn[2])
        self.spin_h = QDoubleSpinBox(); self._cfg_norm_box(self.spin_h, rn[3])
        self.radio_auto.setToolTip(self.tr(
            "Finds the darkest 50×50 px patch of background, at least 100 px from the edges, "
            "and neutralizes the image to it."))
        self.radio_rect.setToolTip(self.tr(
            "Uses the rectangle below as the background sample. Pick an area of empty sky "
            "with no stars or nebula."))
        self.spin_x.setToolTip(self.tr(
            "Left edge of the sample rectangle as a fraction of the image width (0 = left edge, 1 = right edge)."))
        self.spin_y.setToolTip(self.tr(
            "Top edge of the sample rectangle as a fraction of the image height (0 = top edge, 1 = bottom edge)."))
        self.spin_w.setToolTip(self.tr("Width of the sample rectangle as a fraction of the image width."))
        self.spin_h.setToolTip(self.tr("Height of the sample rectangle as a fraction of the image height."))

        form = QFormLayout(self)
        form.addRow(self.radio_auto)
        form.addRow(self.radio_rect)
        form.addRow("x (0..1):", self.spin_x)
        form.addRow("y (0..1):", self.spin_y)
        form.addRow("w (0..1):", self.spin_w)
        form.addRow("h (0..1):", self.spin_h)

        # Enable/disable rect fields based on mode
        self.radio_auto.toggled.connect(self._update_enabled)
        self.radio_rect.toggled.connect(self._update_enabled)
        self._update_enabled()

        btns = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel,
            parent=self
        )
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        form.addRow(btns)
        _label_tips(self)

    def _cfg_norm_box(self, box: QDoubleSpinBox, val: float):
        box.setRange(0.0, 1.0)
        box.setDecimals(3)
        box.setSingleStep(0.01)
        try:
            box.setValue(float(val))
        except Exception:
            box.setValue(0.0)

    def _update_enabled(self):
        on = self.radio_rect.isChecked()
        for w in (self.spin_x, self.spin_y, self.spin_w, self.spin_h):
            w.setEnabled(on)

    def result_dict(self) -> dict:
        if self.radio_auto.isChecked():
            return {"mode": "auto"}
        # sanitize/cap in [0,1]
        x = max(0.0, min(1.0, float(self.spin_x.value())))
        y = max(0.0, min(1.0, float(self.spin_y.value())))
        w = max(0.0, min(1.0, float(self.spin_w.value())))
        h = max(0.0, min(1.0, float(self.spin_h.value())))
        # ensure at least a 1e-6 nonzero footprint so integer rounding later doesn't zero-out
        if w == 0.0: w = 1e-6
        if h == 0.0: h = 1e-6
        return {"mode": "rect", "rect_norm": [x, y, w, h]}
    
class _WhiteBalancePresetDialog(QDialog):
    def __init__(self, parent=None, initial: dict | None = None):
        super().__init__(parent)
        self.setWindowTitle(self.tr("White Balance — Preset"))
        init = dict(initial or {})
        v = QVBoxLayout(self)
        # Mode
        row = QHBoxLayout()
        row.addWidget(QLabel(self.tr("Mode:")))
        self.mode = QComboBox()
        self.mode.addItems(["Star-Based", "Manual", "Auto"])
        m = (init.get("mode") or "star").lower()
        if m == "manual": self.mode.setCurrentText("Manual")
        elif m == "auto": self.mode.setCurrentText("Auto")
        else: self.mode.setCurrentText("Star-Based")
        self.mode.setToolTip(self.tr(
            "Star-Based balances to the colors of detected stars. Manual uses the channel "
            "gains you set. Auto scales each channel so its average matches the overall average."))
        row.addWidget(self.mode); row.addStretch()
        v.addLayout(row)
        # Star options
        self.grp_star = QGroupBox(self.tr("Star-Based"))
        sv = QGridLayout(self.grp_star)
        self.spin_thr = QDoubleSpinBox(); self.spin_thr.setRange(0.5, 200.0); self.spin_thr.setDecimals(1)
        self.spin_thr.setSingleStep(0.5); self.spin_thr.setValue(float(init.get("threshold", 50.0)))
        self.spin_thr.setToolTip(self.tr(
            "Star detection threshold in noise sigmas, used when Auto σ is off. "
            "Higher = only brighter stars. Default 50."))
        # The White Balance dialog's settings, with its defaults. Headless White
        # Balance always detects stars afresh, so there is no "reuse cached
        # detections" here: it never did anything.
        self.chk_auto_sigma = QCheckBox(self.tr("Auto σ (waterfall)"))
        self.chk_auto_sigma.setToolTip(self.tr(
            "Picks the detection threshold itself: tries σ = 200, 100, 50, 25, 12, 8, 5, 3 "
            "and stops at the first that finds at least 1200 stars. Uncheck to use the threshold above."))
        self.chk_auto_sigma.setChecked(bool(init.get("auto_sigma", True)))
        self.chk_color_matrix = QCheckBox(
            self.tr("Advanced Color Matrix WB  "
            "(cross-channel matrix aligned to blackbody locus)")
        )

        self.chk_color_matrix.setToolTip(
            self.tr("Applies a 3×3 color matrix solved from the detected stellar population.\n"
            "NOT recommended for narrowband or duoband data.")
        )

        self.chk_color_matrix.setChecked(bool(init.get("use_color_matrix", False)))
        self.chk_color_matrix.setStyleSheet("color: #f0a000;")
        self.lbl_strength = QLabel(self.tr("Rotation strength:"))
        self.spin_strength = QSpinBox(); self.spin_strength.setRange(0, 100); self.spin_strength.setSuffix("%")
        self.spin_strength.setValue(int(round(float(init.get("matrix_strength", 0.70)) * 100.0)))
        self.spin_strength.setToolTip(self.tr(
            "How hard the color matrix turns the star colors toward the blackbody locus: "
            "0% = none, 70% = default, 100% = full. Keep at or below 70% on narrowband or sparse data."))
        self.lbl_thr = QLabel(self.tr("Detection threshold (σ):"))
        sv.addWidget(self.lbl_thr, 0, 0); sv.addWidget(self.spin_thr, 0, 1)
        sv.addWidget(self.chk_auto_sigma, 1, 0, 1, 2)
        sv.addWidget(self.chk_color_matrix, 2, 0, 1, 2)
        sv.addWidget(self.lbl_strength, 3, 0); sv.addWidget(self.spin_strength, 3, 1)

        def _sync_star_controls(*_):
            manual = not self.chk_auto_sigma.isChecked()
            self.lbl_thr.setEnabled(manual); self.spin_thr.setEnabled(manual)
            cm = self.chk_color_matrix.isChecked()
            self.lbl_strength.setEnabled(cm); self.spin_strength.setEnabled(cm)
        self.chk_auto_sigma.toggled.connect(_sync_star_controls)
        self.chk_color_matrix.toggled.connect(_sync_star_controls)
        _sync_star_controls()
        v.addWidget(self.grp_star)
        # Manual options
        self.grp_manual = QGroupBox(self.tr("Manual"))
        gv = QGridLayout(self.grp_manual)
        self.r = QDoubleSpinBox(); self._cfg_gain(self.r, float(init.get("r_gain", 1.0)))
        self.g = QDoubleSpinBox(); self._cfg_gain(self.g, float(init.get("g_gain", 1.0)))
        self.b = QDoubleSpinBox(); self._cfg_gain(self.b, float(init.get("b_gain", 1.0)))
        for _w in (self.r, self.g, self.b):
            _w.setToolTip(self.tr(
                "Multiplies this channel: above 1 makes it stronger, below 1 weaker; 1.000 = unchanged."))
        gv.addWidget(QLabel(self.tr("Red gain:")), 0, 0); gv.addWidget(self.r, 0, 1)
        gv.addWidget(QLabel(self.tr("Green gain:")), 1, 0); gv.addWidget(self.g, 1, 1)
        gv.addWidget(QLabel(self.tr("Blue gain:")), 2, 0); gv.addWidget(self.b, 2, 1)
        v.addWidget(self.grp_manual)
        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, parent=self)
        btns.accepted.connect(self.accept); btns.rejected.connect(self.reject)
        v.addWidget(btns)
        self.mode.currentTextChanged.connect(self._refresh)
        self._refresh()
        _label_tips(self)

    def _cfg_gain(self, box: QDoubleSpinBox, val: float):
        box.setRange(0.5, 1.5); box.setDecimals(3); box.setSingleStep(0.01); box.setValue(val)

    def _refresh(self):
        t = self.mode.currentText()
        self.grp_star.setVisible(t == "Star-Based")
        self.grp_manual.setVisible(t == "Manual")

    def result_dict(self) -> dict:
        t = self.mode.currentText()
        if t == "Manual":
            return {"mode": "manual", "r_gain": float(self.r.value()), "g_gain": float(self.g.value()), "b_gain": float(self.b.value())}
        if t == "Auto":
            return {"mode": "auto"}
        return {
            "mode": "star",
            "threshold": float(self.spin_thr.value()),
            "auto_sigma": bool(self.chk_auto_sigma.isChecked()),
            "use_color_matrix": bool(self.chk_color_matrix.isChecked()),
            "matrix_strength": float(self.spin_strength.value()) / 100.0,
        }


class _WaveScaleHDRPresetDialog(QDialog):
    """
    Preset UI for WaveScale HDR:
      • n_scales (2..10)
      • compression_factor (0.10..5.00)
      • mask_gamma (0.10..10.00)
      • decay_rate (0.10..1.00)
      • optional dim_gamma (enable to store; omit to use auto)
    """
    def __init__(self, parent=None, initial: dict | None = None):
        super().__init__(parent)
        self.setWindowTitle(self.tr("WaveScale HDR — Preset"))
        init = dict(initial or {})

        form = QFormLayout(self)

        self.sp_scales = QSpinBox()
        self.sp_scales.setRange(2, 10)
        self.sp_scales.setValue(int(init.get("n_scales", 5)))

        self.dp_comp = QDoubleSpinBox()
        self.dp_comp.setRange(0.10, 5.00)
        self.dp_comp.setDecimals(2)
        self.dp_comp.setSingleStep(0.05)
        self.dp_comp.setValue(float(init.get("compression_factor", 1.50)))

        self.dp_gamma = QDoubleSpinBox()
        self.dp_gamma.setRange(0.10, 10.00)
        self.dp_gamma.setDecimals(2)
        self.dp_gamma.setSingleStep(0.05)
        # matches slider default of 500 → 5.00
        self.dp_gamma.setValue(float(init.get("mask_gamma", 5.00)))

        self.dp_decay = QDoubleSpinBox()
        self.dp_decay.setRange(0.10, 1.00)
        self.dp_decay.setDecimals(2)
        self.dp_decay.setSingleStep(0.05)
        self.dp_decay.setValue(float(init.get("decay_rate", 0.50)))

        # Optional dim gamma
        row_dim = QHBoxLayout()
        self.chk_dim = QCheckBox(self.tr("Use custom dim γ"))
        self.dp_dim = QDoubleSpinBox()
        self.dp_dim.setRange(0.10, 6.00)
        self.dp_dim.setDecimals(2)
        self.dp_dim.setSingleStep(0.05)
        self.dp_dim.setValue(float(init.get("dim_gamma", 2.00)))
        if "dim_gamma" in init:
            self.chk_dim.setChecked(True)
        self.dp_dim.setEnabled(self.chk_dim.isChecked())
        self.chk_dim.toggled.connect(self.dp_dim.setEnabled)
        row_dim.addWidget(self.chk_dim)
        row_dim.addWidget(self.dp_dim, 1)

        form.addRow(self.tr("Number of scales:"), self.sp_scales)
        form.addRow(self.tr("Coarse compression:"), self.dp_comp)
        form.addRow(self.tr("Mask gamma:"), self.dp_gamma)
        form.addRow(self.tr("Decay rate:"), self.dp_decay)
        form.addRow(self.tr("Dimming:"), row_dim)

        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok |
                                QDialogButtonBox.StandardButton.Cancel, parent=self)
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        form.addRow(btns)

    def result_dict(self) -> dict:
        out = {
            "n_scales": int(self.sp_scales.value()),
            "compression_factor": float(self.dp_comp.value()),
            "mask_gamma": float(self.dp_gamma.value()),
            "decay_rate": float(self.dp_decay.value()),
        }
        if self.chk_dim.isChecked():
            out["dim_gamma"] = float(self.dp_dim.value())  # you said you'll add this param
        return out

class _WaveScaleDarkEnhancerPresetDialog(QDialog):
    """
    Preset UI for WaveScale Dark Enhancer:
      • n_scales (2–10)
      • boost_factor (0.10–10.00)
      • mask_gamma (0.10–10.00)
      • iterations (1–10)
    """
    def __init__(self, parent=None, initial: dict | None = None):
        super().__init__(parent)
        self.setWindowTitle(self.tr("WaveScale Dark Enhancer — Preset"))
        init = dict(initial or {})

        form = QFormLayout(self)

        self.sp_scales = QSpinBox(); self.sp_scales.setRange(2, 10); self.sp_scales.setValue(int(init.get("n_scales", 6)))
        self.dp_boost  = QDoubleSpinBox(); self.dp_boost.setRange(0.10, 10.00); self.dp_boost.setDecimals(2); self.dp_boost.setSingleStep(0.05)
        self.dp_boost.setValue(float(init.get("boost_factor", 5.00)))
        self.dp_gamma  = QDoubleSpinBox(); self.dp_gamma.setRange(0.10, 10.00); self.dp_gamma.setDecimals(2); self.dp_gamma.setSingleStep(0.05)
        self.dp_gamma.setValue(float(init.get("mask_gamma", 1.00)))
        self.sp_iters  = QSpinBox(); self.sp_iters.setRange(1, 10); self.sp_iters.setValue(int(init.get("iterations", 2)))

        form.addRow(self.tr("Number of scales:"), self.sp_scales)
        form.addRow(self.tr("Boost factor:"), self.dp_boost)
        form.addRow(self.tr("Mask gamma:"), self.dp_gamma)
        form.addRow(self.tr("Iterations:"), self.sp_iters)

        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok |
                                QDialogButtonBox.StandardButton.Cancel,
                                parent=self)
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        form.addRow(btns)

    def result_dict(self) -> dict:
        return {
            "n_scales": int(self.sp_scales.value()),
            "boost_factor": float(self.dp_boost.value()),
            "mask_gamma": float(self.dp_gamma.value()),
            "iterations": int(self.sp_iters.value()),
        }

class _CLAHEPresetDialog(QDialog):
    """
    Preset UI for CLAHE:
      • clip_limit (0.10–20.00)
      • tile_px (8–1024 px)  → converted to OpenCV tileGridSize based on image size
      • blend (0.00–1.00)
      • precision — 16- or 8-bit CLAHE plane

    Ranges mirror the CLAHE tool's own controls on purpose. A narrower range
    here would silently clamp a preset dropped from the tool's grip, so the
    shortcut would stop matching the settings it was created from.
    """
    def __init__(self, parent=None, initial: dict | None = None):
        super().__init__(parent)
        self.setWindowTitle(self.tr("CLAHE — Preset"))
        init = dict(initial or {})

        # Keep the default in step with the tool, so flipping the module
        # constant changes both places at once.
        try:
            from setiastro.saspro.clahe import DEFAULT_PRECISION as _DEF_PREC
        except Exception:
            _DEF_PREC = 16

        form = QFormLayout(self)

        self.dp_clip = QDoubleSpinBox()
        self.dp_clip.setRange(0.10, 20.00)
        self.dp_clip.setDecimals(2)
        self.dp_clip.setSingleStep(0.10)
        self.dp_clip.setValue(max(0.10, min(20.00, float(init.get("clip_limit", 2.00)))))
        self.dp_clip.setToolTip(self.tr(
            "How far contrast may be raised in each tile. Higher = stronger effect and more "
            "noise. Default 2.0; use 0.1-1.0 on noisy data."))

        self.sp_tile_px = QSpinBox()
        self.sp_tile_px.setRange(8, 1024)
        self.sp_tile_px.setSingleStep(8)
        self.sp_tile_px.setToolTip(self.tr(
            "CLAHE tile size in pixels (larger = coarser, smaller = finer)."))

        # Support both old and new in the UI:
        if "tile_px" in init:
            self.sp_tile_px.setValue(max(8, min(1024, int(init.get("tile_px", 128)))))
        elif "tile" not in init:
            # No tile information at all (new/empty preset) -> the tool's own
            # default. Previously this fell into the legacy branch below and
            # came back as 256 px, which is not what the CLAHE tool opens with.
            self.sp_tile_px.setValue(128)
        else:
            # legacy tile count → rough px guess; keeps old presets "reasonable"
            legacy_tile = int(init.get("tile", 8))
            legacy_tile = max(2, min(legacy_tile, 128))
            # Heuristic: convert tile count to a "typical" px size assuming ~2048 min dim
            px_guess = int(round(2048 / float(legacy_tile)))
            px_guess = max(8, min(px_guess, 1024))
            # snap to step 8
            px_guess = int(round(px_guess / 8)) * 8
            self.sp_tile_px.setValue(px_guess)

        self.dp_blend = QDoubleSpinBox()
        self.dp_blend.setRange(0.00, 1.00)
        self.dp_blend.setDecimals(2)
        self.dp_blend.setSingleStep(0.05)
        # Accept fractional (0..1) or percent (0..100) presets.
        _b = float(init.get("blend", 1.0))
        if _b > 1.0:
            _b = _b / 100.0
        self.dp_blend.setValue(max(0.0, min(1.0, _b)))
        self.dp_blend.setToolTip(self.tr(
            "Mix of the CLAHE result with the original: 1.00 = full effect, 0 = no change. "
            "0.50-0.80 tones down an effect that looks right but too strong."))

        self.cb_16bit = QCheckBox(self.tr("16-bit CLAHE plane"))
        try:
            _prec = int(init.get("precision", _DEF_PREC))
        except Exception:
            _prec = _DEF_PREC
        self.cb_16bit.setChecked(_prec >= 16)
        self.cb_16bit.setToolTip(
            self.tr("Run CLAHE on a 16-bit plane instead of 8-bit.\n"
            "Avoids posterisation on 32-bit float data. Uncheck to reproduce\n"
            "results from SASpro builds before the CLAHE rework.")
        )

        form.addRow(self.tr("Clip limit:"), self.dp_clip)
        form.addRow(self.tr("Tile size (px):"), self.sp_tile_px)
        form.addRow(self.tr("Blend amount:"), self.dp_blend)
        form.addRow(self.tr("Precision:"), self.cb_16bit)

        btns = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok |
            QDialogButtonBox.StandardButton.Cancel,
            parent=self
        )
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        form.addRow(btns)
        _label_tips(self)

    def result_dict(self) -> dict:
        return {
            "clip_limit": float(self.dp_clip.value()),
            "tile_px": int(self.sp_tile_px.value()),
            "blend": float(self.dp_blend.value()),
            "precision": 16 if self.cb_16bit.isChecked() else 8,
        }

class _MorphologyPresetDialog(QDialog):
    def __init__(self, parent=None, initial: dict | None = None):
        super().__init__(parent)
        self.setWindowTitle(self.tr("Morphology — Preset"))
        init = dict(initial or {})

        form = QFormLayout(self)

        self.op = QComboBox()
        self.op.addItems([self.tr("Erosion"), self.tr("Dilation"), self.tr("Opening"), self.tr("Closing")])
        op = (init.get("operation","erosion") or "erosion").lower()
        idx = {"erosion":0,"dilation":1,"opening":2,"closing":3}.get(op,0)
        self.op.setCurrentIndex(idx)

        self.k = QSpinBox(); self.k.setRange(1,31); self.k.setSingleStep(2)
        kv = int(init.get("kernel", 3)); self.k.setValue(kv if kv%2==1 else kv+1)

        self.it = QSpinBox(); self.it.setRange(1,10); self.it.setValue(int(init.get("iterations",1)))
        self.op.setToolTip(self.tr(
            "Erosion shrinks bright features such as stars; Dilation grows them. Opening "
            "removes bright specks smaller than the kernel; Closing fills dark gaps smaller than it."))
        self.k.setToolTip(self.tr(
            "Size of the round neighborhood each pixel is compared with, in pixels (odd). "
            "Larger = acts on bigger features. Start at 3."))
        self.it.setToolTip(self.tr("How many times the operation is repeated. More = stronger effect."))

        form.addRow(self.tr("Operation:"), self.op)
        form.addRow(self.tr("Kernel size (odd):"), self.k)
        form.addRow(self.tr("Iterations:"), self.it)

        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, parent=self)
        btns.accepted.connect(self.accept); btns.rejected.connect(self.reject)
        form.addRow(btns)
        _label_tips(self)

    def result_dict(self) -> dict:
        op = ["erosion","dilation","opening","closing"][self.op.currentIndex()]
        k  = int(self.k.value());  k = k if k%2==1 else k+1
        it = int(self.it.value())
        return {"operation": op, "kernel": k, "iterations": it}

class _PixelMathPresetDialog(QDialog):
    def __init__(self, parent=None, initial: dict | None = None):
        super().__init__(parent)
        self.setWindowTitle(self.tr("Pixel Math — Preset"))
        init = dict(initial or {})
        v = QVBoxLayout(self)
        self.rb_single = QRadioButton(self.tr("Single")); self.rb_single.setChecked(init.get("mode","single")=="single")
        self.rb_rgb    = QRadioButton(self.tr("Per-channel")); self.rb_rgb.setChecked(init.get("mode","single")=="rgb")
        self.rb_single.setToolTip(self.tr("One expression for the whole image."))
        self.rb_rgb.setToolTip(self.tr("A separate expression for the red, green and blue channels, on the tabs below."))
        row = QHBoxLayout(); row.addWidget(self.rb_single); row.addWidget(self.rb_rgb); row.addStretch(1)
        v.addLayout(row)
        self.ed_single = QPlainTextEdit(); self.ed_single.setPlaceholderText(self.tr("e.g. (img + otherView) / 2")); self.ed_single.setPlainText(init.get("expr",""))
        self.ed_single.setToolTip(self.tr(
            "A Pixel Math expression, written as in the Pixel Math tool. img is the image the "
            "shortcut is dropped on; other open images are used by name."))
        v.addWidget(self.ed_single)
        self.tabs = QTabWidget(); 
        self.ed_r, self.ed_g, self.ed_b = QPlainTextEdit(), QPlainTextEdit(), QPlainTextEdit()
        for ed, name, key in ((self.ed_r,self.tr("Red"),"expr_r"),(self.ed_g,self.tr("Green"),"expr_g"),(self.ed_b,self.tr("Blue"),"expr_b")):
            w = QWidget(); lay = QVBoxLayout(w); ed.setPlainText(init.get(key,"")); lay.addWidget(ed); self.tabs.addTab(w, name)
        v.addWidget(self.tabs)
        self.rb_single.toggled.connect(lambda on: (self.ed_single.setVisible(on), self.tabs.setVisible(not on)))
        self.rb_single.toggled.emit(self.rb_single.isChecked())
        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, parent=self)
        btns.accepted.connect(self.accept); btns.rejected.connect(self.reject)
        v.addWidget(btns)
    def result_dict(self) -> dict:
        if self.rb_single.isChecked():
            return {"mode":"single","expr":self.ed_single.toPlainText().strip()}
        return {"mode":"rgb","expr_r":self.ed_r.toPlainText().strip(),
                "expr_g":self.ed_g.toPlainText().strip(),"expr_b":self.ed_b.toPlainText().strip()}

class _SignatureInsertPresetDialog(QDialog):
    """
    Preset editor for Signature / Insert.
    Keeps the PNG path + placement so users can drag a shortcut and re-apply.
    """
    POS_KEYS = [
        (QT_TRANSLATE_NOOP("Shortcuts", "Top-Left"), "top_left"),
        (QT_TRANSLATE_NOOP("Shortcuts", "Top-Center"), "top_center"),
        (QT_TRANSLATE_NOOP("Shortcuts", "Top-Right"), "top_right"),
        (QT_TRANSLATE_NOOP("Shortcuts", "Middle-Left"), "middle_left"),
        (QT_TRANSLATE_NOOP("Shortcuts", "Center"), "center"),
        (QT_TRANSLATE_NOOP("Shortcuts", "Middle-Right"), "middle_right"),
        (QT_TRANSLATE_NOOP("Shortcuts", "Bottom-Left"), "bottom_left"),
        (QT_TRANSLATE_NOOP("Shortcuts", "Bottom-Center"), "bottom_center"),
        (QT_TRANSLATE_NOOP("Shortcuts", "Bottom-Right"), "bottom_right"),
    ]

    def __init__(self, parent, initial: dict | None = None):
        super().__init__(parent)
        self.setWindowTitle(self.tr("Signature / Insert – Preset"))
        self.setMinimumWidth(520)

        init = dict(initial or {})
        v = QVBoxLayout(self)

        tip = QLabel(self.tr("Tip: For transparent signatures, use a PNG and “Load from File”. "
                     "Views are RGB, so alpha is not preserved."))
        tip.setWordWrap(True)
        tip.setStyleSheet("color:#e0b000;")
        v.addWidget(tip)

        grid = QGridLayout()

        # File path
        grid.addWidget(QLabel(self.tr("Signature file (PNG/JPG/TIF):")), 0, 0)
        self.ed_path = QLineEdit(init.get("file_path", ""))
        b_browse = QPushButton(self.tr("Browse…"))
        def _pick():
            fp, _ = QFileDialog.getOpenFileName(self, self.tr("Select signature image"),
                                                "", "Images (*.png *.jpg *.jpeg *.tif *.tiff)")
            if fp: self.ed_path.setText(fp)
        b_browse.clicked.connect(_pick)
        self.ed_path.setToolTip(self.tr(
            "The signature or logo image placed on the picture. A PNG with transparency "
            "leaves no box around it. Click Browse… to pick the file."))
        grid.addWidget(self.ed_path, 0, 1)
        grid.addWidget(b_browse, 0, 2)

        # Position
        grid.addWidget(QLabel(self.tr("Position:")), 1, 0)
        self.cb_pos = QComboBox()
        for text, key in self.POS_KEYS:
            self.cb_pos.addItem(_tr(text), userData=key)
        want = init.get("position", "bottom_right")
        idx = max(0, next((i for i,(_,k) in enumerate(self.POS_KEYS) if k == want), 0))
        self.cb_pos.setCurrentIndex(idx)
        self.cb_pos.setToolTip(self.tr("Which corner, edge or the center of the image the insert is placed at."))
        grid.addWidget(self.cb_pos, 1, 1)

        # Margins
        grid.addWidget(QLabel(self.tr("Margin X (px):")), 2, 0)
        self.sp_mx = QSpinBox(); self.sp_mx.setRange(0, 5000); self.sp_mx.setValue(int(init.get("margin_x", 20)))
        self.sp_mx.setToolTip(self.tr(
            "Gap in pixels between the insert and the left or right edge. Not used when the "
            "position is centered left to right."))
        grid.addWidget(self.sp_mx, 2, 1)

        grid.addWidget(QLabel(self.tr("Margin Y (px):")), 3, 0)
        self.sp_my = QSpinBox(); self.sp_my.setRange(0, 5000); self.sp_my.setValue(int(init.get("margin_y", 20)))
        self.sp_my.setToolTip(self.tr(
            "Gap in pixels between the insert and the top or bottom edge. Not used for the "
            "middle row of positions."))
        grid.addWidget(self.sp_my, 3, 1)

        # Scale / Opacity / Rotation
        grid.addWidget(QLabel(self.tr("Scale (%)")), 4, 0)
        self.sp_scale = QSpinBox(); self.sp_scale.setRange(10, 800); self.sp_scale.setValue(int(init.get("scale", 100)))
        self.sp_scale.setToolTip(self.tr("Size of the insert relative to its file: 100 = actual pixels, 50 = half size."))
        grid.addWidget(self.sp_scale, 4, 1)

        grid.addWidget(QLabel(self.tr("Opacity (%)")), 5, 0)
        self.sp_op = QSpinBox(); self.sp_op.setRange(0, 100); self.sp_op.setValue(int(init.get("opacity", 100)))
        self.sp_op.setToolTip(self.tr("100 = fully opaque; lower lets the picture show through the insert."))
        grid.addWidget(self.sp_op, 5, 1)

        grid.addWidget(QLabel(self.tr("Rotation (°)")), 6, 0)
        self.sp_rot = QSpinBox(); self.sp_rot.setRange(-180, 180); self.sp_rot.setValue(int(init.get("rotation", 0)))
        self.sp_rot.setToolTip(self.tr("Turns the insert around its center; positive = clockwise."))
        grid.addWidget(self.sp_rot, 6, 1)

        # Auto affix
        self.cb_affix = QCheckBox(self.tr("Auto-affix after placement"))
        self.cb_affix.setChecked(bool(init.get("auto_affix", True)))
        grid.addWidget(self.cb_affix, 7, 0, 1, 2)

        v.addLayout(grid)

        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        btns.accepted.connect(self.accept); btns.rejected.connect(self.reject)
        v.addWidget(btns)
        _label_tips(self)

    def result_dict(self) -> dict:
        return {
            "file_path": self.ed_path.text().strip(),
            "position":  self.cb_pos.currentData(),
            "margin_x":  int(self.sp_mx.value()),
            "margin_y":  int(self.sp_my.value()),
            "scale":     int(self.sp_scale.value()),
            "opacity":   int(self.sp_op.value()),
            "rotation":  int(self.sp_rot.value()),
            "auto_affix": bool(self.cb_affix.isChecked()),
        }

class _HaloBGonPresetDialog(QDialog):
    def __init__(self, parent=None, initial: dict | None = None):
        super().__init__(parent)
        self.setWindowTitle(self.tr("Halo-B-Gon Preset"))
        v = QVBoxLayout(self)
        g = QGridLayout(); v.addLayout(g)

        g.addWidget(QLabel(self.tr("Reduction:")), 0, 0)
        self.sl = QSlider(Qt.Orientation.Horizontal); self.sl.setRange(0,3); self.sl.setValue(int((initial or {}).get("reduction",0)))
        self.lab = QLabel([self.tr("Extra Low"),self.tr("Low"),self.tr("Medium"),self.tr("High")][self.sl.value()])
        self.sl.valueChanged.connect(lambda v: self.lab.setText([self.tr("Extra Low"),self.tr("Low"),self.tr("Medium"),self.tr("High")][int(v)]))
        g.addWidget(self.sl, 0, 1); g.addWidget(self.lab, 0, 2)
        self.sl.setToolTip(self.tr(
            "How strongly star halos are reduced: Extra Low, Low, Medium or High. "
            "Start low and raise it if halos remain."))

        self.cb = QCheckBox(self.tr("Linear data")); self.cb.setChecked(bool((initial or {}).get("linear",False)))
        self.cb.setToolTip(self.tr(
            "Tick for unstretched (linear) images: the reduction then works on a brightened "
            "copy so faint halos are found. Leave off for stretched images."))
        g.addWidget(self.cb, 1, 1)

        row = QHBoxLayout(); v.addLayout(row)
        ok = QPushButton(self.tr("OK")); ok.clicked.connect(self.accept)
        ca = QPushButton(self.tr("Cancel")); ca.clicked.connect(self.reject)
        row.addStretch(1); row.addWidget(ok); row.addWidget(ca)
        _label_tips(self)

    def result_dict(self) -> dict:
        return {"reduction": int(self.sl.value()), "linear": bool(self.cb.isChecked())}

class _RescalePresetDialog(QDialog):
    """
    Preset dialog for Geometry → Rescale.
    Stores: {"factor": float} where factor ∈ [0.10, 10.00].
    """
    def __init__(self, parent=None, initial=None):
        super().__init__(parent)
        self.setWindowTitle(self.tr("Rescale Preset"))
        self._initial = initial or {}

        from PyQt6.QtWidgets import QFormLayout, QDoubleSpinBox, QDialogButtonBox

        lay = QVBoxLayout(self)
        form = QFormLayout()

        self.spn_factor = QDoubleSpinBox(self)
        self.spn_factor.setDecimals(2)
        self.spn_factor.setRange(0.10, 10.00)
        self.spn_factor.setSingleStep(0.05)
        self.spn_factor.setValue(float(self._initial.get("factor", 1.0)))
        self.spn_factor.setToolTip(self.tr(
            "Multiplies the image width and height: 0.50 halves the size, 2.00 doubles it."))
        form.addRow(self.tr("Scaling factor:"), self.spn_factor)

        lay.addLayout(form)

        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, parent=self)
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        lay.addWidget(btns)
        _label_tips(self)

        self.resize(320, 120)

    def result_dict(self):
        # Keep keys this editor doesn't show (Rescale also stores "method").
        out = dict(self._initial)
        out["factor"] = float(self.spn_factor.value())
        return out

class _ResizeCanvasPresetDialog(QDialog):
    """
    Preset dialog for Geometry → Resize Canvas.
    Stores what geometry_mixin._apply_geom_resize_canvas_preset_to_doc reads:
    {"width": int, "height": int, "anchor": str, "fill_value": float,
     "update_wcs": bool}. Width and height are absolute pixels; older presets
    that used "new_w"/"new_h" load into the same boxes.
    """
    _ANCHORS = ("top-left", "top", "top-right", "left", "center", "right",
                "bottom-left", "bottom", "bottom-right")

    def __init__(self, parent=None, initial=None):
        super().__init__(parent)
        self.setWindowTitle(self.tr("Resize Canvas Preset"))
        self._initial = dict(initial or {})
        init = self._initial

        lay = QVBoxLayout(self)
        form = QFormLayout()

        # 0 = "Not set" (a new shortcut has no size yet); OK needs both > 0
        # because the runner rejects a non-positive canvas.
        self.spn_w = QSpinBox(self)
        self.spn_h = QSpinBox(self)
        for _sp, _key, _old in ((self.spn_w, "width", "new_w"), (self.spn_h, "height", "new_h")):
            _sp.setRange(0, 200000)
            _sp.setSuffix(" px")
            _sp.setSpecialValueText(self.tr("Not set"))
            try:
                _sp.setValue(max(0, int(init.get(_key, init.get(_old, 0)) or 0)))
            except (TypeError, ValueError):
                _sp.setValue(0)
        self.spn_w.setToolTip(self.tr(
            "Width of the new canvas in pixels. Larger adds a border of the fill value; "
            "smaller cuts the image. Pixels are not resampled."))
        self.spn_h.setToolTip(self.tr(
            "Height of the new canvas in pixels. Larger adds a border of the fill value; "
            "smaller cuts the image. Pixels are not resampled."))

        self.cmb_anchor = QComboBox(self)
        _names = {
            "top-left": self.tr("Top Left"), "top": self.tr("Top"),
            "top-right": self.tr("Top Right"), "left": self.tr("Left"),
            "center": self.tr("Center"), "right": self.tr("Right"),
            "bottom-left": self.tr("Bottom Left"), "bottom": self.tr("Bottom"),
            "bottom-right": self.tr("Bottom Right"),
        }
        for _key in self._ANCHORS:
            self.cmb_anchor.addItem(_names[_key], userData=_key)
        _idx = self.cmb_anchor.findData(str(init.get("anchor", "center")))
        self.cmb_anchor.setCurrentIndex(_idx if _idx >= 0 else self.cmb_anchor.findData("center"))
        self.cmb_anchor.setToolTip(self.tr(
            "Which side or corner of the image stays in place. Canvas is added, or "
            "cut, on the opposite side."))

        self.spn_fill = QDoubleSpinBox(self)
        self.spn_fill.setRange(0.0, 1.0)
        self.spn_fill.setDecimals(6)
        self.spn_fill.setSingleStep(0.01)
        self.spn_fill.setValue(float(init.get("fill_value", 0.0)))
        self.spn_fill.setToolTip(self.tr(
            "Brightness of the added border, from 0 (black) to 1 (white)."))

        self.chk_wcs = QCheckBox(self.tr("Update WCS if present"), self)
        self.chk_wcs.setChecked(bool(init.get("update_wcs", True)))
        self.chk_wcs.setToolTip(self.tr(
            "If the image is plate-solved, shift its solution (WCS) so sky coordinates "
            "stay correct on the new canvas. Leave on."))

        form.addRow(self.tr("New width:"), self.spn_w)
        form.addRow(self.tr("New height:"), self.spn_h)
        form.addRow(self.tr("Keep image pinned to:"), self.cmb_anchor)
        form.addRow(self.tr("Fill value:"), self.spn_fill)
        form.addRow("", self.chk_wcs)
        lay.addLayout(form)

        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, parent=self)
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        lay.addWidget(btns)
        self._btn_ok = btns.button(QDialogButtonBox.StandardButton.Ok)
        self.spn_w.valueChanged.connect(self._sync_ok)
        self.spn_h.valueChanged.connect(self._sync_ok)
        self._sync_ok()
        _label_tips(self)

    def _sync_ok(self):
        if self._btn_ok is not None:
            self._btn_ok.setEnabled(self.spn_w.value() > 0 and self.spn_h.value() > 0)

    def result_dict(self) -> dict:
        # Keep any key this editor doesn't show; new_w/new_h are the old
        # spellings of width/height, which are written below.
        out = {k: v for k, v in self._initial.items() if k not in ("new_w", "new_h")}
        out.update({
            "width": int(self.spn_w.value()),
            "height": int(self.spn_h.value()),
            "anchor": str(self.cmb_anchor.currentData() or "center"),
            "fill_value": float(self.spn_fill.value()),
            "update_wcs": bool(self.chk_wcs.isChecked()),
        })
        return out

class _ImageCombinePresetDialog(QDialog):
    def __init__(self, parent, initial: dict):
        super().__init__(parent); self.setWindowTitle(self.tr("Image Combine Preset"))
        mode = QComboBox(); mode.addItems(["Average","Add","Subtract","Blend","Multiply","Divide","Screen",
                                           "Star Screen","Overlay","Difference"])
        mode.setCurrentText(initial.get("mode", "Blend"))
        from setiastro.saspro.widgets.star_brightness import (
            StarBrightnessSlider, star_brightness_label)
        try:
            star_b = float(initial.get("star_brightness", 0.5))
        except (TypeError, ValueError):
            star_b = 0.5
        star = StarBrightnessSlider(value=star_b)
        alpha = QSlider(Qt.Orientation.Horizontal); alpha.setRange(0,100); alpha.setValue(int(100*float(initial.get("opacity",1.0))))
        luma = QCheckBox(self.tr("Luminance only")); luma.setChecked(bool(initial.get("luma_only", False)))
        out_rep = QRadioButton(self.tr("Replace A")); out_new = QRadioButton(self.tr("Create new")); (out_new if initial.get("output")=="new" else out_rep).setChecked(True)
        from PyQt6.QtWidgets import QLineEdit
        other = QLineEdit(initial.get("docB_title","")); other.setPlaceholderText(self.tr("Optional: exact title of B"))
        mode.setToolTip(self.tr(
            "How image B is combined with image A, the image the shortcut is dropped on."))
        alpha.setToolTip(self.tr(
            "How much of the combined result replaces image A: right = all of it, left = A "
            "unchanged. Average ignores this."))
        luma.setToolTip(self.tr(
            "Combine only the brightness of A and B and keep A's colors. Image A must be RGB."))
        out_rep.setToolTip(self.tr("Write the result into image A. Undo restores it."))
        out_new.setToolTip(self.tr("Open the result as a new image and leave A as it is."))
        other.setToolTip(self.tr(
            "Exact window title of image B. Empty: when only two images are open, the other "
            "one is used."))

        form = QFormLayout()
        form.addRow(self.tr("Mode:"), mode)
        form.addRow(self.tr("Opacity:"), alpha)
        form.addRow(star_brightness_label() + ":", star)
        star_lab = form.labelForField(star)
        def _sync_star(*_):
            on = mode.currentText() == "Star Screen"
            star.setVisible(on)
            if star_lab is not None:
                star_lab.setVisible(on)
        mode.currentIndexChanged.connect(_sync_star)
        _sync_star()
        form.addRow("", luma)
        form.addRow(self.tr("Output:"), None)
        h = QHBoxLayout(); h.addWidget(out_rep); h.addWidget(out_new); h.addStretch(1)
        form.addRow("", QLabel(""))
        root = QVBoxLayout(self); root.addLayout(form); root.addLayout(h)
        form.addRow(self.tr("Other source (title):"), other)
        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, parent=self)
        btns.accepted.connect(self.accept); btns.rejected.connect(self.reject)
        root.addWidget(btns)
        self._mode, self._alpha, self._luma, self._rep, self._other = mode, alpha, luma, out_rep, other
        self._star = star
        _label_tips(self)

    def result_dict(self):
        return {
            "mode": self._mode.currentText(),
            "opacity": self._alpha.value()/100.0,
            "star_brightness": float(self._star.value()),
            "luma_only": self._luma.isChecked(),
            "output": "replace" if self._rep.isChecked() else "new",
            "docB_title": self._other.text().strip(),
        }

class _StarSpikesPresetDialog(QDialog):
    def __init__(self, parent=None, initial: dict | None = None):
        super().__init__(parent)
        self.setWindowTitle(self.tr("Diffraction Spikes Preset"))
        v = QVBoxLayout(self)
        g = QGridLayout(); v.addLayout(g)
        ini = dict(initial or {})

        row = 0
        def dspin(mini, maxi, step, key, default):
            sp = QDoubleSpinBox(); sp.setRange(mini, maxi); sp.setSingleStep(step); sp.setValue(float(ini.get(key, default)))
            return sp

        def ispin(mini, maxi, step, key, default):
            sp = QSpinBox(); sp.setRange(mini, maxi); sp.setSingleStep(step); sp.setValue(int(ini.get(key, default)))
            return sp

        self.flux_min  = dspin(0.0, 999999.0, 10.0, "flux_min", 30.0);   g.addWidget(QLabel(self.tr("Flux Min:")), row,0); g.addWidget(self.flux_min, row,1); row+=1
        self.flux_max  = dspin(1.0, 999999.0, 50.0, "flux_max", 300.0);  g.addWidget(QLabel(self.tr("Flux Max:")), row,0); g.addWidget(self.flux_max, row,1); row+=1
        self.bmin      = dspin(0.1, 999.0,   0.5,  "bscale_min", 10.0);  g.addWidget(QLabel(self.tr("Boost Min:")), row,0); g.addWidget(self.bmin, row,1); row+=1
        self.bmax      = dspin(0.1, 999.0,   0.5,  "bscale_max", 30.0);  g.addWidget(QLabel(self.tr("Boost Max:")), row,0); g.addWidget(self.bmax, row,1); row+=1
        self.smin      = dspin(0.1, 999.0,   0.1,  "shrink_min", 1.0);   g.addWidget(QLabel(self.tr("Shrink Min:")), row,0); g.addWidget(self.smin, row,1); row+=1
        self.smax      = dspin(0.1, 999.0,   0.1,  "shrink_max", 5.0);   g.addWidget(QLabel(self.tr("Shrink Max:")), row,0); g.addWidget(self.smax, row,1); row+=1
        self.dth       = dspin(0.0, 100.0,   0.1,  "detect_thresh", 5.0);g.addWidget(QLabel(self.tr("Detect Threshold:")), row,0); g.addWidget(self.dth, row,1); row+=1
        self.radius    = dspin(1.0, 512.0,   1.0,  "radius", 128.0);     g.addWidget(QLabel(self.tr("Pupil Radius:")), row,0); g.addWidget(self.radius, row,1); row+=1
        self.obstr     = dspin(0.0, 0.99,    0.01, "obstruction", 0.2);  g.addWidget(QLabel(self.tr("Obstruction:")), row,0); g.addWidget(self.obstr, row,1); row+=1
        self.vanes     = ispin(2,   8,       1,    "num_vanes", 4);      g.addWidget(QLabel(self.tr("Num Vanes:")), row,0); g.addWidget(self.vanes, row,1); row+=1
        self.vwidth    = dspin(0.0, 50.0,    0.5,  "vane_width", 4.0);   g.addWidget(QLabel(self.tr("Vane Width:")), row,0); g.addWidget(self.vwidth, row,1); row+=1
        self.rotdeg    = dspin(0.0, 360.0,   1.0,  "rotation", 0.0);     g.addWidget(QLabel(self.tr("Rotation (°):")), row,0); g.addWidget(self.rotdeg, row,1); row+=1
        self.boost     = dspin(0.1, 10.0,    0.1,  "color_boost", 1.5);  g.addWidget(QLabel(self.tr("Spike Boost:")), row,0); g.addWidget(self.boost, row,1); row+=1
        self.blur      = dspin(0.1, 10.0,    0.1,  "blur_sigma", 2.0);   g.addWidget(QLabel(self.tr("PSF Blur Sigma:")), row,0); g.addWidget(self.blur, row,1); row+=1

        self.jwst = QCheckBox(self.tr("JWST Pupil")); self.jwst.setChecked(bool(ini.get("jwst", False)))
        g.addWidget(self.jwst, row, 0, 1, 2); row += 1

        for _w, _tip in (
            (self.flux_min, self.tr(
                "Stars fainter than this integrated flux get no spike. Raise it to spike only "
                "the brightest stars. Default 30.")),
            (self.flux_max, self.tr(
                "Flux at which a star gets the biggest, brightest spike; brighter stars are "
                "treated the same. Default 300.")),
            (self.bmin, self.tr(
                "Spike intensity multiplier for a star at Flux Min; it rises evenly to Boost "
                "Max at Flux Max. Default 10.")),
            (self.bmax, self.tr("Spike intensity multiplier for stars at Flux Max and brighter. Default 30.")),
            (self.smin, self.tr(
                "Shrink factor of the spike pattern for stars at Flux Max. Smaller = bigger "
                "spikes. Default 1.")),
            (self.smax, self.tr(
                "Shrink factor of the spike pattern for stars at Flux Min. Larger = smaller "
                "spikes on faint stars. Default 5.")),
            (self.dth, self.tr("σ threshold for SEP detection (higher = fewer stars). Default 5.")),
            (self.radius, self.tr(
                "Size of the simulated aperture, in pixels of the 1024×1024 pupil image. "
                "Larger = sharper, longer spikes. Default 128.")),
            (self.obstr, self.tr(
                "Central obstruction as a fraction of the aperture radius: 0 = refractor, "
                "0.3 = typical SCT. Changes the rings, not the spikes.")),
            (self.vanes, self.tr(
                "Number of spider vanes, 2 to 8. Each vane makes two spikes: 2 vanes = 4 spikes, "
                "3 vanes = 6.")),
            (self.vwidth, self.tr(
                "Thickness of each vane in pupil-image pixels. Thicker = brighter, more "
                "concentrated spikes. Default 4.")),
            (self.rotdeg, self.tr("Turns the vane pattern so the spikes point another way, in degrees.")),
            (self.boost, self.tr(
                "Overall spike brightness: 1.0 is subtle, 1.5 the default, 3.0 and up is dramatic.")),
            (self.blur, self.tr(
                "Blur of the simulated star pattern, in pixels. Lower = crisp spikes; "
                "higher = softer glow. Default 2.0.")),
            (self.jwst, self.tr(
                "Use an image of the JWST pupil instead of the round aperture with vanes: six "
                "main spikes plus small secondary rays. Only Rotation still applies.")),
        ):
            _w.setToolTip(_tip)

        rowbox = QHBoxLayout(); v.addLayout(rowbox)
        ok = QPushButton(self.tr("OK")); ca = QPushButton(self.tr("Cancel"))
        ok.clicked.connect(self.accept); ca.clicked.connect(self.reject)
        rowbox.addStretch(1); rowbox.addWidget(ok); rowbox.addWidget(ca)
        _label_tips(self)

    def result_dict(self) -> dict:
        return {
            "flux_min": float(self.flux_min.value()),
            "flux_max": float(self.flux_max.value()),
            "bscale_min": float(self.bmin.value()),
            "bscale_max": float(self.bmax.value()),
            "shrink_min": float(self.smin.value()),
            "shrink_max": float(self.smax.value()),
            "detect_thresh": float(self.dth.value()),
            "radius": float(self.radius.value()),
            "obstruction": float(self.obstr.value()),
            "num_vanes": int(self.vanes.value()),
            "vane_width": float(self.vwidth.value()),
            "rotation": float(self.rotdeg.value()),
            "color_boost": float(self.boost.value()),
            "blur_sigma": float(self.blur.value()),
            "jwst": bool(self.jwst.isChecked()),
        }
    
class _DebayerPresetDialog(QDialog):
    def __init__(self, parent=None, initial: dict | None = None):
        super().__init__(parent)
        self.setWindowTitle(self.tr("Debayer — Preset"))
        init = dict(initial or {})
        self._initial = init   # result_dict keeps "method", which this editor doesn't show
        self.combo = QComboBox(self)
        self.combo.addItems(["auto", "RGGB", "BGGR", "GRBG", "GBRG"])
        want = str(init.get("pattern", "auto")).upper()
        idx = max(0, self.combo.findText(want, Qt.MatchFlag.MatchFixedString))
        self.combo.setCurrentIndex(idx)
        self.combo.setToolTip(self.tr(
            "The color filter layout of the sensor. auto reads it from the image header, or "
            "picks the pattern that fits the image best. Choose one only if auto gets it wrong."))

        lay = QVBoxLayout(self)
        row = QHBoxLayout(); row.addWidget(QLabel(self.tr("Bayer pattern:"))); row.addWidget(self.combo, 1)
        lay.addLayout(row)
        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, parent=self)
        btns.accepted.connect(self.accept); btns.rejected.connect(self.reject)
        lay.addWidget(btns)
        _label_tips(self)

    def result_dict(self) -> dict:
        out = dict(self._initial)
        out["pattern"] = self.combo.currentText().upper()
        return out

#src/setiastro/saspro/shortcuts.py

from setiastro.saspro.curves_preset import (
    list_custom_presets, _norm_mode,
    _unwrap_preset_dict, _coerce_modes_dict, _is_linear_points_norm,
    _shape_points_norm, _MODE_KEY_TO_LABEL, _LABEL_TO_MODE_KEY,
)

class _CurvesPresetDialog(QDialog):
    def __init__(self, parent=None, initial: dict | None = None):
        super().__init__(parent)
        self.setWindowTitle(self.tr("Curves — Preset"))
        init = dict(initial or {})
        init = _unwrap_preset_dict(init)          # peel {"preset": {...}} etc.
        self._original = dict(init)
        self._is_multi = (init.get("kind") == "curves_multi"
                        or isinstance(init.get("modes"), dict))
        if self._is_multi:
            self._modes = _coerce_modes_dict(init.get("modes", {}))
            ak = str(init.get("active") or "K")
            if ak not in self._modes and self._modes:
                ak = next(iter(self._modes))
            self._active_key = ak
            pts = self._modes.get(ak) or [(0.0, 0.0), (1.0, 1.0)]
            init = {                              # drive the widgets from the real data
                "mode":  _MODE_KEY_TO_LABEL.get(ak, "K (Brightness)"),
                "shape": "linear" if _is_linear_points_norm(pts) else "custom",
                "amount": 1.0,
                "points_norm": pts,
            }
        else:
            self._modes, self._active_key = None, None

        # --- Mode ---------------------------------------------------------
        self.mode = QComboBox()
        self.mode.addItems(["K (Brightness)", "R", "G", "B", "L*", "a*", "b*", "Chroma", "Saturation"])
        want = (init.get("mode") or "K (Brightness)").strip()
        self.mode.setCurrentIndex(max(0, self.mode.findText(want)))

        # --- Shape --------------------------------------------------------
        self.shape = QComboBox()
        self.shape.addItem(self.tr("Linear"), "linear")
        self.shape.addItem(self.tr("S-curve (mild)"), "s_mild")
        self.shape.addItem(self.tr("S-curve (medium)"), "s_med")
        self.shape.addItem(self.tr("S-curve (strong)"), "s_strong")
        self.shape.addItem(self.tr("Lift shadows"), "lift_shadows")
        self.shape.addItem(self.tr("Crush shadows"), "crush_shadows")
        self.shape.addItem(self.tr("Fade blacks"), "fade_blacks")
        self.shape.addItem(self.tr("Highlight roll-off"), "rolloff_highlights")
        self.shape.addItem(self.tr("Flatten contrast"), "flatten")
        self.shape.addItem(self.tr("Custom points"), "custom")
        self.shape.setCurrentIndex(max(0, self.shape.findData((init.get("shape") or "linear").lower())))

        # --- Amount (ignored if custom) -----------------------------------
        self.amount = QDoubleSpinBox()
        self.amount.setRange(0.0, 1.0); self.amount.setDecimals(2)
        self.amount.setSingleStep(0.05)
        self.amount.setValue(float(init.get("amount", 1.0)))

        # --- Custom points (normalized "x,y; x,y; ...") -------------------
        self.points = QLineEdit()
        self.points.setPlaceholderText(self.tr("points_norm: x,y; x,y; ...  (0..1)  e.g. 0,0; 0.25,0.15; 0.75,0.85; 1,1"))
        if isinstance(init.get("points_norm"), (list, tuple)) and init["points_norm"]:
            s = "; ".join(f"{float(x):.6g},{float(y):.6g}" for x, y in init["points_norm"])
            self.points.setText(s)

        self.mode.setToolTip(self.tr(
            "Which channel the curve changes: K (Brightness) all of R, G and B together; R, G "
            "or B one channel; L*, a*, b* in Lab color; Chroma or Saturation for color strength."))
        self.shape.setToolTip(self.tr(
            "A ready-made curve shape, or Custom points to type your own curve below."))
        self.amount.setToolTip(self.tr(
            "Strength of the chosen shape: 0 = no change, 1 = full. Not used with Custom points."))
        self.points.setToolTip(self.tr(
            "Curve points as x,y pairs from 0 to 1, separated by semicolons. The 0,0 and 1,1 "
            "end points are added if missing."))

        # ===================== Custom Presets picker ======================
        self.preset_picker = QComboBox()
        self.preset_picker.setToolTip(self.tr(
            "Curves presets you saved in the Curves tool. Pick one, then click Load custom → fields."))
        self.btn_load = QPushButton(self.tr("Load custom → fields"))
        self.btn_load.setToolTip(self.tr(
            "Copy the selected saved preset's channel and points into the fields above."))

        # populate & enable/disable based on availability
        self._rebuild_customs()
        self.btn_load.clicked.connect(self._load_selected_preset_into_fields)

        # wrap the load-row in a QWidget so we can hide/show the whole row
        load_row = QHBoxLayout()
        load_row.setContentsMargins(0, 0, 0, 0)
        load_row.addWidget(self.btn_load)
        self._row_custom_controls = QWidget(self)
        self._row_custom_controls.setLayout(load_row)

        # layout (use explicit labels so they can be hidden with the row)
        form = QFormLayout(self)
        form.addRow(QLabel(self.tr("Mode:"), self), self.mode)
        form.addRow(QLabel(self.tr("Shape:"), self), self.shape)
        form.addRow(QLabel(self.tr("Amount (0–1):"), self), self.amount)
        form.addRow(QLabel(self.tr("Custom points:"), self), self.points)

        self._lbl_custom_picker = QLabel(self.tr("Custom presets:"), self)
        form.addRow(self._lbl_custom_picker, self.preset_picker)
        form.addRow(QLabel("", self), self._row_custom_controls)

        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, parent=self)
        btns.accepted.connect(self.accept); btns.rejected.connect(self.reject)
        form.addRow(btns)

        # enable/disable + show/hide depending on shape
        def _update_enabled():
            shape = self.shape.currentData()
            custom = (shape == "custom")
            self.points.setEnabled(custom)
            # Amount scales the ready-made shapes; Custom points and Linear ignore it
            self.amount.setEnabled(shape not in ("custom", "linear"))

            # show/hide the custom presets UI as requested
            self._set_custom_picker_visible(custom)

        self.shape.currentIndexChanged.connect(_update_enabled)
        _update_enabled()
        _label_tips(self)
    # ---------------------------------------------------------------------

    def _set_custom_picker_visible(self, visible: bool):
        """Show/hide the custom presets picker + load row."""
        for w in (self._lbl_custom_picker, self.preset_picker, self._row_custom_controls):
            w.setVisible(bool(visible))

    def _rebuild_customs(self):
        """Refresh the list from QSettings and (de)activate picker/load."""
        self.preset_picker.clear()
        customs = list_custom_presets()
        if not customs:
            self.preset_picker.addItem(self.tr("(No custom presets saved)"), userData=None)
            self.preset_picker.setEnabled(False)
            self.btn_load.setEnabled(False)
            return
        self.preset_picker.setEnabled(True)
        self.btn_load.setEnabled(True)
        for p in sorted(customs, key=lambda d: d.get("name", "").lower()):
            self.preset_picker.addItem(p.get("name", self.tr("(unnamed)")), userData=p)

    def _load_selected_preset_into_fields(self):
        p = self.preset_picker.currentData()
        if not isinstance(p, dict):
            return
        # mode
        want = _norm_mode(p.get("mode"))
        idx = self.mode.findText(want)
        if idx >= 0:
            self.mode.setCurrentIndex(idx)
        # switch to custom
        j = self.shape.findData("custom")
        if j >= 0:
            self.shape.setCurrentIndex(j)
        # points → text
        pts = p.get("points_norm") or []
        if isinstance(pts, (list, tuple)) and pts:
            s = "; ".join(f"{float(x):.6g},{float(y):.6g}" for x, y in pts)
            self.points.setText(s)

    # -------------------- parsing & result -------------------------------
    def _parse_points_text(self) -> list[tuple[float, float]]:
        txt = (self.points.text() or "").strip()
        if not txt:
            return []
        s = txt.replace("\n", ";").replace("\r", ";")
        parts = [p.strip() for p in s.split(";") if p.strip()]
        out: list[tuple[float, float]] = []
        for part in parts:
            p = part.replace(",", " ").split()
            if len(p) != 2:
                continue
            try:
                x = float(p[0]); y = float(p[1])
            except ValueError:
                continue
            out.append((max(0.0, min(1.0, x)), max(0.0, min(1.0, y))))

        if out:
            if all(abs(x - 0.0) > 1e-6 for x, _ in out): out.insert(0, (0.0, 0.0))
            if all(abs(x - 1.0) > 1e-6 for x, _ in out): out.append((1.0, 1.0))
            out = sorted(out, key=lambda t: t[0])
            cleaned, lastx = [], -1.0
            for x, y in out:
                if x <= lastx: x = min(1.0, lastx + 1e-4)
                cleaned.append((x, y)); lastx = x
            out = cleaned
        return out

    def result_dict(self) -> dict:
        mode_label = _norm_mode(self.mode.currentText())
        shape = self.shape.currentData() or "linear"
        amt   = float(self.amount.value())

        if self._is_multi:
            pts = (self._parse_points_text() or [(0.0, 0.0), (1.0, 1.0)]) \
                if shape == "custom" else _shape_points_norm(shape, amt)
            modes = dict(self._modes or {})
            modes[_LABEL_TO_MODE_KEY.get(mode_label, "K")] = \
                [(float(x), float(y)) for (x, y) in pts]
            out = dict(self._original)        # keep kind/version/other channels
            out.update({
                "kind": "curves_multi", "version": 2,
                "active": _LABEL_TO_MODE_KEY.get(mode_label, "K"),
                "modes": {k: [list(p) for p in v] for k, v in modes.items()},
            })
            for k in ("mode", "shape", "amount", "points_norm"):
                out.pop(k, None)
            return out

        d = {"mode": mode_label, "shape": shape, "amount": amt}
        if shape == "custom":
            pts = self._parse_points_text()
            if pts: d["points_norm"] = pts
            else:   d["shape"] = "linear"; d.pop("points_norm", None)
        return d

class _GHSPresetDialog(QDialog):
    def __init__(self, parent=None, initial: dict | None = None):
        super().__init__(parent)
        self.setWindowTitle(self.tr("Hyperbolic Stretch — Preset"))
        init = dict(initial or {})
        self._initial = init   # result_dict keeps the keys this editor doesn't show

        def _mk_spin(minv, maxv, step, val, dec=2):
            s = QDoubleSpinBox(); s.setRange(minv, maxv); s.setDecimals(dec); s.setSingleStep(step); s.setValue(val); return s

        # Function selector: item data is the tool's MODE_* name, which is what
        # a preset stores. Old names ("Hyperbolic Stretch") resolve the way the
        # headless path resolves them, so OK never turns a GHS preset into UHS.
        from setiastro.saspro.ghs_dialog_pro import GhsDialogPro as _G
        from setiastro.saspro.ghs_preset import _resolve_mode
        self._G = _G
        self.function = QComboBox()
        for _mode in (_G.MODE_UHS, _G.MODE_GHS, _G.MODE_ARCSINH,
                      _G.MODE_LOG, _G.MODE_EXP, _G.MODE_PIP):
            self.function.addItem(_mode, _mode)
        want_fn = _resolve_mode(str(init.get("function", "") or "").strip(), _G)
        i = self.function.findData(want_fn)
        self.function.setCurrentIndex(max(0, i))

        # Channel selector
        self.mode = QComboBox()
        self.mode.addItems(["K (Brightness)", "R", "G", "B"])
        want_ch = (init.get("channel") or "K (Brightness)").strip()
        i = self.mode.findText(want_ch); self.mode.setCurrentIndex(max(0, i))

        # GHS-only params
        self.alpha = _mk_spin(0.02, 10.0, 0.02, float(init.get("alpha", 1.00)))
        self.beta  = _mk_spin(0.02, 10.0, 0.02, float(init.get("beta",  1.00)))

        # Generalised Hyperbolic (Cranfield/Payne) params, ranges as in the tool:
        # D as ln(D+1) 0..10, b -5..15, protection points LP/HP and black point BP
        self.ghs_D  = _mk_spin(0.0, 10.0, 0.05, float(init.get("ghs_D",  0.0)))
        self.ghs_b  = _mk_spin(-5.0, 15.0, 0.1, float(init.get("ghs_b",  0.0)))
        self.ghs_LP = _mk_spin(0.0, 1.0, 0.01, float(init.get("ghs_LP", 0.0)), dec=4)
        self.ghs_HP = _mk_spin(0.0, 1.0, 0.01, float(init.get("ghs_HP", 1.0)), dec=4)
        self.ghs_BP = _mk_spin(0.0, 1.0, 0.01, float(init.get("ghs_BP", 0.0)), dec=4)

        # Strength-based params (arcsinh/log/exp/pip)
        self.strength = _mk_spin(0.01, 100.0, 0.5, float(init.get("strength", 5.00)))

        # Shared params
        self.gamma = _mk_spin(0.01,  5.0, 0.01, float(init.get("gamma", 1.00)))
        self.pivot = _mk_spin(0.00,  1.0, 0.01, float(init.get("pivot", 0.50)))
        self.lp    = _mk_spin(0.00,  1.0, 0.01, float(init.get("lp",    0.00)))
        self.hp    = _mk_spin(0.00,  1.0, 0.01, float(init.get("hp",    0.00)))

        self.function.setToolTip(self.tr(
            "The stretch curve. Universal Hyperbolic uses α and β; Generalised Hyperbolic "
            "(Cranfield/Payne) uses D, b and its own protection points; ArcSinh, Logarithmic, "
            "Exponential and Power of Inverted Pixels use Strength. All but Power of Inverted "
            "Pixels pass through the pivot."))
        self.ghs_D.setToolTip(self.tr(
            "Stretch amount, shown as ln(D+1). 0 = no change; higher = stronger stretch."))
        self.ghs_b.setToolTip(self.tr(
            "How tightly the stretch concentrates around SP. Higher = more contrast right at SP; "
            "0 = exponential, −1 = logarithmic, lower spreads it wider."))
        self.ghs_LP.setToolTip(self.tr(
            "Shadow protection point (0–1, at most SP). Below it the curve turns into a straight line, "
            "so noise in the darkest tones is not boosted. 0 = off."))
        self.ghs_HP.setToolTip(self.tr(
            "Highlight protection point (0–1, at least SP). Above it the curve turns into a straight line, "
            "so star cores are not blown out. 1 = off."))
        self.ghs_BP.setToolTip(self.tr(
            "Black point (0–1). Input at or below this level turns black before the stretch. 0 = off."))
        self.mode.setToolTip(self.tr(
            "Apply to K (brightness: R, G and B together) or to a single R, G or B channel."))
        self.alpha.setToolTip(self.tr("Slope of the curve at the pivot. Higher = stronger stretch there."))
        self.beta.setToolTip(self.tr("Balances the stretch between shadows and highlights around the pivot."))
        self.strength.setToolTip(self.tr(
            "Intensity of the lift or compression. Higher = stronger. Power of Inverted Pixels takes 0-2."))
        self.gamma.setToolTip(self.tr(
            "A final gamma after the stretch: above 1 brightens, below 1 darkens; 1.00 = no change."))
        self.pivot.setToolTip(self.tr(
            "Symmetry point (0-1): the brightness the curve is anchored on; tones below and "
            "above it move around it. Not used by Power of Inverted Pixels."))
        self.lp.setToolTip(self.tr(
            "Shadow protection (0-1): blends the result back toward no change below the pivot. "
            "Higher = shadows change less."))
        self.hp.setToolTip(self.tr(
            "Highlight protection (0-1): blends the result back toward no change above the pivot. "
            "Higher = highlights change less."))

        form = QFormLayout(self)
        form.addRow(self.tr("Function:"), self.function)
        form.addRow(self.tr("Channel:"), self.mode)

        self._lbl_alpha    = QLabel("α (0.02–10):")
        self._lbl_beta     = QLabel("β (0.02–10):")
        self._lbl_strength = QLabel(self.tr("Strength:"))
        form.addRow(self._lbl_alpha,    self.alpha)
        form.addRow(self._lbl_beta,     self.beta)
        self._ghs_rows = (self.ghs_D, self.ghs_b, self.ghs_LP, self.ghs_HP, self.ghs_BP)
        form.addRow("D (0–10):",      self.ghs_D)
        form.addRow("b (−5–15):",     self.ghs_b)
        form.addRow(self.tr("LP point (0–SP):"), self.ghs_LP)
        form.addRow(self.tr("HP point (SP–1):"), self.ghs_HP)
        form.addRow("BP (0–1):",      self.ghs_BP)
        form.addRow(self._lbl_strength, self.strength)
        form.addRow("γ (0.01–5):",  self.gamma)
        form.addRow(self.tr("Pivot (0–1):"), self.pivot)
        form.addRow("LP (0–1):",    self.lp)
        form.addRow("HP (0–1):",    self.hp)

        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, parent=self)
        btns.accepted.connect(self.accept); btns.rejected.connect(self.reject)
        form.addRow(btns)

        self._form = form
        self.function.currentIndexChanged.connect(self._on_function_changed)
        self._on_function_changed()
        _label_tips(self)

    def _on_function_changed(self, *_):
        G = self._G
        mode = self.function.currentData()
        is_uhs = mode == G.MODE_UHS
        is_cranfield = mode == G.MODE_GHS
        is_pip = mode == G.MODE_PIP
        is_strength = not (is_uhs or is_cranfield)

        self._lbl_alpha.setVisible(is_uhs)
        self.alpha.setVisible(is_uhs)
        self._lbl_beta.setVisible(is_uhs)
        self.beta.setVisible(is_uhs)
        self._lbl_strength.setVisible(is_strength)
        self.strength.setVisible(is_strength)
        # Cranfield/Payne has its own LP/HP protection points; the blend-weight
        # LP/HP of the other curves do nothing there (hidden, as in the tool)
        for w in self._ghs_rows:
            w.setVisible(is_cranfield)
            self._form.labelForField(w).setVisible(is_cranfield)
        for w in (self.lp, self.hp):
            w.setVisible(not is_cranfield)
            self._form.labelForField(w).setVisible(not is_cranfield)

        # PIP strength range is 0..2, others are 0.01..100
        if is_pip:
            self.strength.setRange(0.0, 2.0)
            self.strength.setSingleStep(0.05)
            if self.strength.value() > 2.0:
                self.strength.setValue(1.0)
        else:
            self.strength.setRange(0.01, 100.0)
            self.strength.setSingleStep(0.5)

        # Pivot is meaningless for PIP
        self.pivot.setEnabled(not is_pip)

        self.adjustSize()

    def result_dict(self) -> dict:
        G = self._G
        fn = self.function.currentData() or G.MODE_UHS
        # Start from the preset as it came in (keeps keys this editor doesn't
        # show), minus every curve's own keys; the chosen curve's go back in.
        d = {k: v for k, v in self._initial.items()
             if k not in ("alpha", "beta", "strength",
                          "ghs_D", "ghs_b", "ghs_LP", "ghs_HP", "ghs_BP")}
        d.update({
            "function": fn,
            "channel":  self.mode.currentText(),
            "gamma":    float(self.gamma.value()),
            "pivot":    float(self.pivot.value()),
            "lp":       float(self.lp.value()),
            "hp":       float(self.hp.value()),
        })
        if fn == G.MODE_UHS:
            d["alpha"] = float(self.alpha.value())
            d["beta"]  = float(self.beta.value())
        elif fn == G.MODE_GHS:
            d["ghs_D"]  = float(self.ghs_D.value())
            d["ghs_b"]  = float(self.ghs_b.value())
            d["ghs_LP"] = float(self.ghs_LP.value())
            d["ghs_HP"] = float(self.ghs_HP.value())
            d["ghs_BP"] = float(self.ghs_BP.value())
        else:
            d["strength"] = float(self.strength.value())
        return d

class _ABEPresetDialog(QDialog):
    def __init__(self, parent=None, initial: dict | None = None):
        super().__init__(parent)
        self.setWindowTitle(self.tr("ABE — Preset"))
        p = dict(initial or {})
        self._initial = p   # result_dict keeps the keys this editor doesn't show

        form = QFormLayout(self)

        # ---- core background model ----
        self.degree  = QSpinBox(); self.degree.setRange(0, 6);  self.degree.setValue(int(p.get("degree", 2)))
        self.degree.setToolTip(self.tr(
            "Order of the smooth background surface. Higher fits more structure but can absorb "
            "real signal. 0 = skip the polynomial (RBF only). Typical 2."))
        self.samples = QSpinBox(); self.samples.setRange(20, 100000); self.samples.setSingleStep(20); self.samples.setValue(int(p.get("samples", 120)))
        self.samples.setToolTip(self.tr("How many background sample points are placed automatically."))
        self.down    = QSpinBox(); self.down.setRange(1, 64); self.down.setValue(int(p.get("downsample", 4)))
        self.down.setToolTip(self.tr(
            "Downsample factor for background fitting. Minimum 4 recommended: factor 1 (full "
            "resolution) can use extreme memory with RBF on."))
        self.patch   = QSpinBox(); self.patch.setRange(5, 151); self.patch.setSingleStep(2); self.patch.setValue(int(p.get("patch", 15)))
        self.patch.setToolTip(self.tr(
            "The window whose median is taken at each sample point. Larger is more robust to "
            "noise and faint stars."))
        self.rbf     = QCheckBox(self.tr("Enable RBF")); self.rbf.setChecked(bool(p.get("rbf", True)))
        self.rbf.setToolTip(self.tr(
            "Adds a second stage that models irregular gradients the polynomial cannot follow."))
        self.smooth  = QDoubleSpinBox(); self.smooth.setRange(0.0, 10.0); self.smooth.setDecimals(3); self.smooth.setSingleStep(0.01); self.smooth.setValue(float(p.get("rbf_smooth", 1.0)))
        self.smooth.setToolTip(self.tr("How loosely the RBF stage fits: higher = gentler, smoother background model."))
        self.seed    = QSpinBox(); self.seed.setRange(-1, 99999); self.seed.setValue(int(p.get("seed", 42)))
        self.seed.setSpecialValueText(self.tr("Random (no seed)"))
        self.seed.setToolTip(self.tr("-1 = non-deterministic (different each run).\nAny other value = fully reproducible results."))
        self.mk_bg   = QCheckBox(self.tr("Also create background document")); self.mk_bg.setChecked(bool(p.get("make_background_doc", False)))
        self.mk_bg.setToolTip(self.tr("Also opens the extracted background model as its own image."))

        form.addRow(self.tr("Polynomial degree:"), self.degree)
        form.addRow(self.tr("# samples:"),         self.samples)
        form.addRow(self.tr("Downsample:"),        self.down)
        form.addRow(self.tr("Patch size (px):"),   self.patch)
        form.addRow(self.rbf)
        form.addRow(self.tr("RBF smooth:"),        self.smooth)
        form.addRow(self.tr("Random seed:"),       self.seed)
        form.addRow(self.mk_bg)

        # ---- correction mode ----
        _mode = str(p.get("correction_mode", "subtract")).lower()
        self.cmb_correction = QComboBox()
        self.cmb_correction.addItems(["Subtract", "Divide"])
        self.cmb_correction.setCurrentText("Divide" if _mode == "divide" else "Subtract")
        self.cmb_correction.setToolTip(
            self.tr("Subtract: standard additive background removal.\n"
            "Divide: for vignetting / multiplicative gradients.")
        )
        form.addRow(self.tr("Correction mode:"), self.cmb_correction)

        # ---- multiscale multiplicative-gradient refinement ----
        _ms = p.get("multiscale", None) or {}
        self.ms_enable = QCheckBox(self.tr("Enable multiscale refinement"))
        self.ms_enable.setChecked(bool(_ms.get("enabled", False)))
        self.ms_enable.setToolTip(
            self.tr("Second pass that removes sharp multiplicative defects (dust motes,\n"
            "reflections, filter-edge shadows) that poly/RBF can't model.\n"
            "NOTE: headless (dropped-on-image) runs have no exclusion polygon,\n"
            "so this flattens the whole frame with no galaxy protection.")
        )
        form.addRow(self.ms_enable)

        self.ms_darkstar = QCheckBox(self.tr("Remove stars first (DarkStar)"))
        self.ms_darkstar.setChecked(bool(_ms.get("darkstar", True)))
        self.ms_darkstar.setToolTip(
            self.tr("Estimate the gradient on a starless copy so stars don't pollute it.\n"
            "Stars are kept in the final output. Strongly recommended.")
        )
        form.addRow(self.ms_darkstar)

        self.ms_band_lo = QSpinBox(); self.ms_band_lo.setRange(0, 11); self.ms_band_lo.setValue(int(_ms.get("band_lo", 6)))
        self.ms_band_hi = QSpinBox(); self.ms_band_hi.setRange(0, 11); self.ms_band_hi.setValue(int(_ms.get("band_hi", 8)))
        self.ms_band_lo.setMaximumWidth(56); self.ms_band_hi.setMaximumWidth(56)
        self.ms_band_lo.setToolTip(self.tr("First detail layer treated as gradient (lower = finer)."))
        self.ms_band_hi.setToolTip(self.tr("Last detail layer (inclusive); higher = coarser."))
        _band_row = QHBoxLayout(); _band_row.setContentsMargins(0, 0, 0, 0)
        _band_row.addWidget(self.ms_band_lo)
        _band_row.addWidget(QLabel(self.tr("to")))
        _band_row.addWidget(self.ms_band_hi)
        _band_row.addStretch(1)
        _band_wrap = QWidget(); _band_wrap.setLayout(_band_row)
        form.addRow(self.tr("Scale band:"), _band_wrap)

        self.ms_residual = QCheckBox(self.tr("Include coarsest residual"))
        self.ms_residual.setChecked(bool(_ms.get("include_residual", False)))
        self.ms_residual.setToolTip(
            self.tr("Usually OFF — the smooth background is already handled by poly/RBF;\n"
            "including it here risks double-correcting.")
        )
        form.addRow(self.ms_residual)

        self.ms_strength = QSpinBox(); self.ms_strength.setRange(0, 100); self.ms_strength.setSuffix(" %")
        self.ms_strength.setValue(int(round(float(_ms.get("strength", 1.0)) * 100)))
        self.ms_strength.setToolTip(self.tr("Blend strength of the correction (100% = full)."))
        form.addRow(self.tr("Strength:"), self.ms_strength)

        self.ms_protect = QDoubleSpinBox(); self.ms_protect.setRange(1.0, 5.0); self.ms_protect.setSingleStep(0.5); self.ms_protect.setDecimals(1)
        self.ms_protect.setValue(float(_ms.get("protect_k", 3.0)))
        self.ms_protect.setToolTip(
            self.tr("Signal-protection threshold (median + k·MAD).\n"
            "k=1-2 protects aggressively, k=3 balanced, k=4-5 protects only bright cores.")
        )
        form.addRow(self.tr("Protect k (MAD):"), self.ms_protect)

        self.ms_smooth = QSpinBox(); self.ms_smooth.setRange(0, 10); self.ms_smooth.setSuffix(" px")
        self.ms_smooth.setValue(int(_ms.get("smooth_px", 2)))
        self.ms_smooth.setToolTip(
            self.tr("Blur the gradient MAP before dividing, to strip per-pixel noise the\n"
            "band picked up (worst at low band numbers). 0 = off; 2-3 px typical.")
        )
        form.addRow(self.tr("Smooth gradient map:"), self.ms_smooth)

        # keep the multiscale sub-controls disabled until the feature is on
        def _sync_ms(on: bool):
            for w in (self.ms_darkstar, self.ms_band_lo, self.ms_band_hi,
                      self.ms_residual, self.ms_strength, self.ms_protect, self.ms_smooth):
                w.setEnabled(bool(on))
        self.ms_enable.toggled.connect(_sync_ms)
        _sync_ms(self.ms_enable.isChecked())

        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, parent=self)
        btns.accepted.connect(self.accept); btns.rejected.connect(self.reject)
        form.addRow(btns)
        _label_tips(self)

    def values(self) -> dict:
        """Emit the preset in the exact schema apply_abe_via_preset() reads.
        Only includes the multiscale block when enabled, keeping legacy presets
        byte-clean when the feature is off."""
        out = {
            "degree":              int(self.degree.value()),
            "samples":             int(self.samples.value()),
            "downsample":          int(self.down.value()),
            "patch":               int(self.patch.value()),
            "rbf":                 bool(self.rbf.isChecked()),
            "rbf_smooth":          float(self.smooth.value()),
            "seed":                int(self.seed.value()),
            "make_background_doc": bool(self.mk_bg.isChecked()),
            "correction_mode":     "divide" if self.cmb_correction.currentText() == "Divide" else "subtract",
        }
        if self.ms_enable.isChecked():
            out["multiscale"] = {
                "enabled":          True,
                "darkstar":         bool(self.ms_darkstar.isChecked()),
                "band_lo":          int(self.ms_band_lo.value()),
                "band_hi":          int(self.ms_band_hi.value()),
                "include_residual": bool(self.ms_residual.isChecked()),
                "strength":         float(self.ms_strength.value()) / 100.0,
                "protect_k":        float(self.ms_protect.value()),
                "smooth_px":        float(self.ms_smooth.value()),
            }
        return out

    def result_dict(self) -> dict:
        """Everything the editor shows (values()), on top of the preset as
        loaded, so keys it doesn't show survive OK: manual_points, and the
        multiscale keys the ABE window stores but this editor has no control
        for (protect_grow, feather_pct, sigblur_px, disable_protect, channels).
        Unticking multiscale removes the block, as the ABE window does."""
        vals = self.values()
        out = dict(self._initial)
        out.update(vals)
        if "multiscale" in vals:
            ms = self._initial.get("multiscale")
            ms = dict(ms) if isinstance(ms, dict) else {}
            ms.update(vals["multiscale"])
            out["multiscale"] = ms
        else:
            out.pop("multiscale", None)
        return out
    
class _CropPresetDialog(QDialog):
    def __init__(self, parent=None, initial: dict | None = None):
        super().__init__(parent)
        self.setWindowTitle(self.tr("Crop Preset"))
        init = dict(initial or {})
        self._initial = init   # result_dict keeps the keys this editor doesn't show
        mode = str(init.get("mode", "margins")).lower()
        margins = dict(init.get("margins", {}))

        lay = QVBoxLayout(self)
        form = QFormLayout()

        # --- Mode + help button row --------------------------------------
        self.cmb_mode = QComboBox()
        self.cmb_mode.addItems(["margins", "rect_norm", "quad_norm"])
        self.cmb_mode.setCurrentText(mode)
        # Per-item tooltips
        self.cmb_mode.setItemData(0, self.tr("Crop by pixel margins from each edge."), Qt.ItemDataRole.ToolTipRole)
        self.cmb_mode.setItemData(1, self.tr("Axis-aligned rectangle in 0..1 normalized coords (optional rotation)."), Qt.ItemDataRole.ToolTipRole)
        self.cmb_mode.setItemData(2, self.tr("Four corners (TL,TR,BR,BL) in 0..1 normalized coords for perspective/keystone."), Qt.ItemDataRole.ToolTipRole)

        # Tiny "?" button
        self.btn_mode_help = QToolButton()
        self.btn_mode_help.setText("?")
        self.btn_mode_help.setToolTip(self.tr("What do these modes mean?"))
        self.btn_mode_help.setFixedWidth(24)
        self.btn_mode_help.clicked.connect(self._show_mode_help)

        # Put combo + help button on one row for the form
        mode_row = QWidget(self)
        mode_row_lay = QHBoxLayout(mode_row)
        mode_row_lay.setContentsMargins(0, 0, 0, 0)
        mode_row_lay.addWidget(self.cmb_mode, 1)
        mode_row_lay.addWidget(self.btn_mode_help, 0)
        form.addRow(self.tr("Mode:"), mode_row)
        # -----------------------------------------------------------------

        # Margins UI
        self.top = QSpinBox(); self.right = QSpinBox(); self.bottom = QSpinBox(); self.left = QSpinBox()
        for sb in (self.top, self.right, self.bottom, self.left):
            sb.setRange(0, 1_000_000)
        self.top.setValue(int(margins.get("top", 0)))
        self.right.setValue(int(margins.get("right", 0)))
        self.bottom.setValue(int(margins.get("bottom", 0)))
        self.left.setValue(int(margins.get("left", 0)))

        self.cb_new = QCheckBox(self.tr("Create new view"))
        self.cb_new.setChecked(bool(init.get("create_new_view", False)))
        self.cb_new.setToolTip(self.tr(
            "On: the cropped image opens as a new view and the original is kept. Off: the "
            "image the shortcut is dropped on is cropped (Undo restores it)."))
        self.le_title = QLineEdit(init.get("title", "Crop"))
        self.le_title.setToolTip(self.tr("Title of the new view when Create new view is on."))

        form.addRow(self.tr("Top (px):"), self.top)
        form.addRow(self.tr("Right (px):"), self.right)
        form.addRow(self.tr("Bottom (px):"), self.bottom)
        form.addRow(self.tr("Left (px):"), self.left)
        form.addRow("", self.cb_new)
        form.addRow(self.tr("New view title:"), self.le_title)
        lay.addLayout(form)

        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, parent=self)
        btns.accepted.connect(self.accept); btns.rejected.connect(self.reject)
        lay.addWidget(btns)
        _label_tips(self)

    def _show_mode_help(self):
        current = self.cmb_mode.currentText()
        txt = (
            self.tr("<b>Crop modes</b><br><br>"
            "<b>margins</b> — Crop by pixel offsets from each image edge.<br>"
            "• <i>top/right/bottom/left</i> are in pixels.<br><br>"
            "<b>rect_norm</b> — Axis-aligned rectangle (optionally rotated) expressed in normalized 0..1 units.<br>"
            "• Schema: { mode:'rect_norm', rect:{ x, y, w, h, angle_deg } }<br>"
            "• x,y: top-left; w,h: size; angle_deg: CCW rotation around center (optional).<br><br>"
            "<b>quad_norm</b> — Arbitrary 4-corner crop in normalized 0..1 units (perspective/keystone).<br>"
            "• Schema: { mode:'quad_norm', quad:[[xTL,yTL],[xTR,yTR],[xBR,yBR],[xBL,yBL]] }<br>"
            "• Order: TL, TR, BR, BL. (0,0)=top-left, (1,1)=bottom-right.")
        )
        # Small extra hint for the selected item
        if current == "rect_norm":
            txt += self.tr("<br><br><i>Tip:</i> Use rect_norm for regular boxes; add a small angle when needed.")
        elif current == "quad_norm":
            txt += self.tr("<br><br><i>Tip:</i> Use quad_norm when the box edges aren’t parallel (keystone or tilt).")

        QMessageBox.information(self, self.tr("Crop modes help"), txt)

    def result_dict(self) -> dict:
        # Start from the preset as loaded: this editor only has margin boxes,
        # so a rect_norm / quad_norm preset (the Crop grip stores quad_norm)
        # must keep its "rect" / "quad", or it fails when applied.
        out = dict(self._initial)
        out.update({
            "mode": self.cmb_mode.currentText(),
            "margins": {
                "top": int(self.top.value()),
                "right": int(self.right.value()),
                "bottom": int(self.bottom.value()),
                "left": int(self.left.value()),
            },
            "create_new_view": bool(self.cb_new.isChecked()),
            "title": self.le_title.text().strip() or "Crop",
        })
        return out

class _RGBAlignPresetDialog(QDialog):
    def __init__(self, parent=None, initial: dict | None = None):
        super().__init__(parent)
        self.setWindowTitle(self.tr("RGB Align — Preset"))
        init = dict(initial or {})
        v = QVBoxLayout(self)

        # ── model row ───────────────────────────────────────
        row = QHBoxLayout()
        row.addWidget(QLabel(self.tr("Alignment model:")))
        self.cb_model = QComboBox()
        # include EDGE first
        self.cb_model.addItems(["edge", "homography", "affine", "poly3", "poly4"])
        want = init.get("model", "edge").lower()
        idx = max(0, self.cb_model.findText(want, Qt.MatchFlag.MatchFixedString))
        self.cb_model.setCurrentIndex(idx)
        # per-model tooltips, as in the RGB Align dialog
        for _i, _tip in enumerate((
            self.tr("EDGE: detect stars in the outer ring of the frame, try a homography for "
                    "corner color fringing, then affine, then fall back to astroalign."),
            self.tr("Standard homography from stars across the whole frame (good general-purpose choice)."),
            self.tr("Affine (shift + scale + rotate + shear). Good when channels are mostly parallel."),
            self.tr("Polynomial (order 3). Use when you have mild field distortion."),
            self.tr("Polynomial (order 4). Use for stronger distortion, but needs more/better matches."),
        )):
            self.cb_model.setItemData(_i, _tip, Qt.ItemDataRole.ToolTipRole)
        self.cb_model.setToolTip(self.tr(
            "How the red and blue channels are warped to line up with green. Hover a choice "
            "for what it does."))
        row.addWidget(self.cb_model, 1)
        v.addLayout(row)

        # ── SEP sigma ───────────────────────────────────────
        sep_row = QHBoxLayout()
        sep_row.addWidget(QLabel(self.tr("SEP sigma:")))
        self.sb_sigma = QSpinBox()
        self.sb_sigma.setRange(1, 10)
        self.sb_sigma.setValue(int(init.get("sep_sigma", 3)))
        self.sb_sigma.setToolTip(self.tr(
            "EDGE only, and only when a frame has too few clean stars: they are then searched "
            "for at σ = 100, 50, 20, 10, 5, 3 in turn. This is the lowest σ it may go to; "
            "below 3 adds one last step."))
        sep_row.addWidget(self.sb_sigma)
        v.addLayout(sep_row)

        # ── create new ──────────────────────────────────────
        self.chk_new = QCheckBox(self.tr("Create new document"))
        self.chk_new.setChecked(bool(init.get("new_doc", True)))
        self.chk_new.setToolTip(self.tr(
            "On: the aligned result opens as a new image. Off: the image the shortcut is "
            "dropped on is changed (Undo restores it)."))
        v.addWidget(self.chk_new)

        # ── buttons ─────────────────────────────────────────
        btns = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok |
            QDialogButtonBox.StandardButton.Cancel,
            parent=self
        )
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        v.addWidget(btns)
        _label_tips(self)

    def result_dict(self) -> dict:
        return {
            "model": self.cb_model.currentText().lower(),   # "edge" / "homography" / ...
            "sep_sigma": int(self.sb_sigma.value()),        # <-- new
            "new_doc": bool(self.chk_new.isChecked()),
        }

class _GeomRotateAnyPresetDialog(QDialog):
    def __init__(self, parent=None, initial: dict | None = None):
        super().__init__(parent)
        self.setWindowTitle(self.tr("Arbitrary Rotation — Preset"))
        init = dict(initial or {})

        self.spin_angle = QDoubleSpinBox()
        self.spin_angle.setRange(-360.0, 360.0)
        self.spin_angle.setDecimals(2)
        self.spin_angle.setSingleStep(0.25)
        self.spin_angle.setValue(float(init.get("angle_deg", init.get("angle", 0.0))))
        self.spin_angle.setToolTip(self.tr(
            "Rotation around the image center; positive = counterclockwise. The canvas grows "
            "so no corner is cut off."))

        form = QFormLayout(self)
        form.addRow(self.tr("Angle (degrees):"), self.spin_angle)

        btns = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel,
            parent=self
        )
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        form.addRow(btns)
        _label_tips(self)

    def result_dict(self) -> dict:
        return {
            "angle_deg": float(self.spin_angle.value()),
        }