#saspro/function_bundle.py
from __future__ import annotations
import json
from typing import Iterable, List, Any, Dict
import sys
from PyQt6.QtCore import (Qt, QSettings, QByteArray, QMimeData, QSize, QPoint, QEventLoop, QT_TRANSLATE_NOOP,
                          QItemSelectionModel)
from PyQt6.QtWidgets import (
    QDialog, QWidget, QHBoxLayout, QVBoxLayout, QListWidget, QListWidgetItem, QProgressBar,
    QPushButton, QSplitter, QMessageBox, QLabel, QAbstractItemView, QDialogButtonBox,
    QApplication, QMenu, QInputDialog, QPlainTextEdit, QListView, QMdiSubWindow
)
from PyQt6.QtGui import QDrag, QCloseEvent, QCursor, QShortcut, QKeySequence
from PyQt6.QtCore import  QThread
import time
from setiastro.saspro.dnd_mime import MIME_CMD
from setiastro.saspro.ops.commands import normalize_cid
from setiastro.saspro.help_support import make_help_button
from setiastro.saspro.shortcut_registry import add_shortcut
from setiastro.saspro.widgets.guide_hint import point_at
from setiastro.saspro.widgets.action_prompt import Action, ask_action

def _pin_on_top_mac(win: QDialog):
    if sys.platform == "darwin":
        # Float above normal windows, behave like a palette/tool window
        win.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, True)
        win.setWindowFlag(Qt.WindowType.Tool, True)
        # Keep showing even when app deactivates (mac-only attribute)
        try:
            win.setAttribute(Qt.WidgetAttribute.WA_MacAlwaysShowToolWindow, True)
        except Exception:
            pass

# ---------- pack/unpack helpers (lazy to avoid circular imports) ----------
def _unpack_cmd_safely(raw: bytes):
    try:
        from setiastro.saspro.shortcuts import _unpack_cmd_payload as _unpack
    except Exception:
        _unpack = None
    if _unpack is not None:
        try:
            return _unpack(raw)
        except Exception:
            pass
    try:
        return json.loads(raw.decode("utf-8"))
    except Exception:
        return None

def _pack_cmd_safely(payload: dict) -> bytes:
    try:
        from setiastro.saspro.shortcuts import _pack_cmd_payload as _pack
    except Exception:
        _pack = None
    if _pack is not None:
        try:
            data = _pack(payload)
            return bytes(data) if not isinstance(data, (bytes, bytearray)) else data
        except Exception:
            pass
    return json.dumps(payload, ensure_ascii=False).encode("utf-8")

# ---------- helpers ----------
def _find_main_window(w: QWidget):
    p = w.parent()
    while p is not None and not (hasattr(p, "doc_manager") or hasattr(p, "docman")):
        p = p.parent()
    return p

def _resolve_doc_and_subwindow(mw, doc_ptr: int):
    if hasattr(mw, "_find_doc_by_id"):
        d, sw = mw._find_doc_by_id(doc_ptr)
        if d is not None:
            return d, sw
    try:
        for sw in mw.mdi.subWindowList():
            vw = sw.widget()
            d = getattr(vw, "document", None)
            if d is not None and id(d) == int(doc_ptr):
                return d, sw
    except Exception:
        pass
    return None, None

def _script_display_name(mw, cid) -> str | None:
    """The script's name for a "script:<script_id>" step, else None.

    Pinned scripts are stored by id (survives renames and moves), which is
    meaningless in the steps list. The name comes from the live script
    registry; a script that is no longer installed keeps showing its id.
    """
    if not (isinstance(cid, str) and cid.lower().startswith("script:")):
        return None
    sid = cid.split(":", 1)[1]
    sm = getattr(mw, "scriptman", None) if mw is not None else None
    for entry in (getattr(sm, "registry", None) or ()):
        if getattr(entry, "script_id", None) == sid:
            name = str(getattr(entry, "name", "") or "").strip()
            return name or None
    return None

def _find_shortcut_canvas(mw: QWidget | None) -> QWidget | None:
    if not mw:
        return None
    canv = getattr(getattr(mw, "shortcuts", None), "canvas", None)
    if canv:
        return canv
    try:
        from setiastro.saspro.shortcuts import ShortcutCanvas
        return mw.findChild(ShortcutCanvas)
    except Exception:
        return None

# =============================  FunctionBundleChip  =============================
class FunctionBundleChip(QWidget):
    """
    Mini, movable chip for a function-bundle. Parent is the ShortcutCanvas.
    - Left-drag: move inside canvas (smooth, clamped)
    - Ctrl+Drag: start external drag with {"command_id":"function_bundle", "steps":[...]}
    - Drop MIME_CMD: append steps (or expand a dropped function_bundle)
    - Double-click: reopen the dialog (event is accepted)
    """
    def __init__(self, panel: "FunctionBundleDialog", name: str, bundle_key: str, parent_canvas: QWidget):
        super().__init__(parent_canvas)

        self._panel = panel
        self._bundle_key = bundle_key
        self._bundle_index: int | None = None
        self._dragging = False
        self._grab_offset = None

        self.setAcceptDrops(True)
        self.setWindowFlag(Qt.WindowType.FramelessWindowHint, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, False)
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)  # paint background
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        self.setObjectName("FunctionBundleChip")
        self.setMinimumSize(200, 56)
        self.setMaximumSize(280, 56)
        self.setCursor(Qt.CursorShape.OpenHandCursor)

        self.setStyleSheet("""
            QWidget#FunctionBundleChip {
                background: #311a4a;
                border: 1.5px solid #bb22cc;
                border-radius: 10px;
            }
            QWidget#FunctionBundleChip:hover {
                background: #3e2260;
                border: 1.5px solid #dd55ee;
            }
            QLabel#chipIcon {
                color: #dd55ff;
                font-size: 18px;
                padding: 0 6px 0 10px;
            }
            QLabel#chipTitle {
                color: #f0e0ff;
                font-weight: 700;
                font-size: 12px;
            }
            QLabel#chipSub {
                color: #b090c8;
                font-size: 10px;
            }
            QLabel#chipBadge {
                background: #882299;
                color: #ffffff;
                font-size: 9px;
                font-weight: 700;
                border-radius: 7px;
                padding: 1px 5px;
                min-width: 14px;
            }
        """)

        outer = QHBoxLayout(self)
        outer.setContentsMargins(0, 0, 8, 0)
        outer.setSpacing(0)

        # Left accent strip — magenta to match the icon
        from PyQt6.QtWidgets import QFrame as _QFrame
        accent = _QFrame(self)
        accent.setFixedWidth(4)
        accent.setStyleSheet("background: #cc22dd; border-radius: 2px;")
        outer.addWidget(accent)

        # Icon — gear/function glyph
        icon_lbl = QLabel("⚙", self)
        icon_lbl.setObjectName("chipIcon")
        icon_lbl.setAlignment(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignCenter)
        outer.addWidget(icon_lbl)

        # Text column
        text_col = QVBoxLayout()
        text_col.setContentsMargins(0, 6, 0, 6)
        text_col.setSpacing(1)

        self._title = QLabel(name, self)
        self._title.setObjectName("chipTitle")
        self._title.setAlignment(Qt.AlignmentFlag.AlignVCenter)

        self._sub = QLabel(self.tr("Drop shortcuts here • Alt+drag to apply"), self)
        self._sub.setObjectName("chipSub")
        self._sub.setAlignment(Qt.AlignmentFlag.AlignVCenter)

        text_col.addWidget(self._title)
        text_col.addWidget(self._sub)
        outer.addLayout(text_col, 1)

        # Step-count badge
        self._badge = QLabel("0", self)
        self._badge.setObjectName("chipBadge")
        self._badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._badge.setFixedSize(22, 16)
        outer.addWidget(self._badge)

        self.setToolTip(self.tr(
            "Alt+drag this chip onto an image to run the bundle on it, or onto a View Bundle chip "
            "to run it on every image there. Drop shortcuts here to add steps.\n"
            "Drag to move it, double-click to open Function Bundles, right-click or Delete to remove the chip."))

        self._sync_count()

    def _sync_count(self):
        if self._bundle_index is not None:
            try:
                n = self._panel.step_count_for_index(self._bundle_index)
            except Exception:
                n = self._panel.step_count()
        else:
            n = self._panel.step_count()

        self._badge.setText(str(n))
        colour = "#882299" if n > 0 else "#443355"
        self._badge.setStyleSheet(
            f"background:{colour}; color:#fff; font-size:9px; font-weight:700;"
            " border-radius:7px; padding:1px 5px; min-width:14px;"
        )

    def mousePressEvent(self, ev):
        if ev.button() == Qt.MouseButton.LeftButton:
            self.setFocus(Qt.FocusReason.MouseFocusReason)  # <── so Delete works
            self._grab_offset = ev.position()  # QPointF in widget coords
            self._dragging = True
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            ev.accept()
            return
        super().mousePressEvent(ev)

    def mouseMoveEvent(self, ev):
        if not (ev.buttons() & Qt.MouseButton.LeftButton) or not self._dragging:
            super().mouseMoveEvent(ev); return

        # Alt → start external drag once (matches app gesture)
        if ev.modifiers() & Qt.KeyboardModifier.AltModifier:
            self._dragging = False
            self.setCursor(Qt.CursorShape.OpenHandCursor)
            self._start_external_drag()
            ev.accept(); return

        parent = self.parentWidget()
        if not parent:
            return

        global_top_left = ev.globalPosition() - (self._grab_offset or ev.position())
        tl = parent.mapFromGlobal(global_top_left.toPoint())
        max_x = max(0, parent.width()  - self.width())
        max_y = max(0, parent.height() - self.height())
        x = min(max(0, tl.x()), max_x)
        y = min(max(0, tl.y()), max_y)
        self.move(x, y)
        ev.accept()

    def mouseReleaseEvent(self, ev):
        if ev.button() == Qt.MouseButton.LeftButton:
            self._dragging = False
            self.setCursor(Qt.CursorShape.OpenHandCursor)
            # Save layout whenever the user finishes a drag
            try:
                self._panel._save_chip_layout()
            except Exception:
                pass
            ev.accept()
            return
        super().mouseReleaseEvent(ev)

    def mouseDoubleClickEvent(self, ev):
        try:
            idx = self._bundle_index                    # come back to this chip's bundle
            if idx is not None and 0 <= idx < self._panel.list.count():
                self._panel.list.setCurrentRow(idx)
        except Exception:
            pass
        try:
            self._panel.showNormal()
            self._panel.raise_()
            self._panel.activateWindow()
        except Exception:
            pass
        ev.accept()

    def contextMenuEvent(self, ev):
        from PyQt6.QtWidgets import QMenu  # already imported at top, but safe

        m = QMenu(self)
        act_table = m.addAction(self.tr("Move to Icon Table"))
        act_del = m.addAction(self.tr("Delete Chip"))
        act = m.exec(ev.globalPos())
        if act is act_table:
            self._move_to_icon_table()
        elif act is act_del:
            try:
                self._panel._remove_chip_widget(self)
            except Exception:
                pass
        else:
            ev.ignore()

    def bundle_name(self) -> str:
        """The name of the bundle this chip stands for."""
        idx = self._bundle_index
        try:
            if idx is not None and 0 <= idx < len(self._panel._bundles):
                return str(self._panel._bundles[idx].get("name") or "").strip()
        except Exception:
            pass
        return self._title.text().strip()

    def _move_to_icon_table(self):
        """Put this bundle in the Function Icon Table and take the chip off the
        workspace. The bundle itself is kept; Copy to Canvas brings the chip back."""
        name = self.bundle_name()
        if not name:
            return
        from setiastro.saspro.icon_table import move_chip_to_icon_table
        if move_chip_to_icon_table(self, {"command_id": "function_bundle",
                                          "bundle_name": name, "name": name}):
            try:
                self._panel._remove_chip_widget(self)
            except Exception:
                pass

    def keyPressEvent(self, ev):
        key = ev.key()
        if key in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            try:
                self._panel._remove_chip_widget(self)
            except Exception:
                pass
            ev.accept()
            return
        super().keyPressEvent(ev)


    def dragEnterEvent(self, e):
        if e.mimeData().hasFormat(MIME_CMD):
            e.acceptProposedAction()
        else:
            e.ignore()

    def dropEvent(self, e):
        # into this chip's own bundle (it used to go to the bundle the window showed)
        if drop_on_function_bundle(self._panel, self._bundle_index, e.mimeData()):
            self._sync_count()
            e.acceptProposedAction()
            return
        e.ignore()

    def _start_external_drag(self):
        from PyQt6.QtWidgets import QApplication

        print(f"[FBChip] _start_external_drag: bundle_key={self._bundle_key}, "
              f"index={self._bundle_index}, name={self._title.text()!r}", flush=True)
        QApplication.processEvents()

        # Use the bundle that this chip represents, not the panel selection
        if self._bundle_index is not None:
            steps = self._panel.steps_for_index(self._bundle_index)
        else:
            steps = self._panel.current_steps()

        payload = {
            "command_id": "function_bundle",
            "steps": steps,
            "inherit_target": True,
            # which bundle it is, for the Function Icon Table and the workspace
            "bundle_name": self.bundle_name(),
        }
        print(f"[FBChip]   payload steps={len(payload['steps'])}", flush=True)
        QApplication.processEvents()

        md = QMimeData()
        md.setData(MIME_CMD, QByteArray(_pack_cmd_safely(payload)))
        drag = QDrag(self)
        drag.setMimeData(md)
        drag.setHotSpot(QPoint(self.width() // 2, self.height() // 2))

        print("[FBChip]   starting drag.exec(...)", flush=True)
        QApplication.processEvents()
        drag.exec(Qt.DropAction.CopyAction)
        print("[FBChip]   drag.exec finished", flush=True)
        QApplication.processEvents()

    def set_bundle_index(self, idx: int):
        """Called by the panel so this chip knows which bundle it represents."""
        try:
            self._bundle_index = int(idx)
        except Exception:
            self._bundle_index = None
        self._sync_count()

# helper to create/place the chip on the ShortcutCanvas
def _spawn_function_chip_on_canvas(mw: QWidget, panel: "FunctionBundleDialog",
                                   name: str, bundle_key: str) -> FunctionBundleChip | None:
    canvas = _find_shortcut_canvas(mw)
    if not canvas:
        return None

    chip = FunctionBundleChip(panel, name, bundle_key, parent_canvas=canvas)
    chip.resize(210, 56)

    # Count existing function bundle chips to stagger placement
    existing_count = sum(
        1 for c in canvas.children()
        if isinstance(c, FunctionBundleChip) and c.isVisible()
    )

    # Upper-right area — leaves upper-left free for view bundle chips
    margin = 16
    x = max(0, canvas.width() - chip.width() - margin) - (existing_count * 24)
    y = margin + (existing_count * 8)
    x = max(0, min(x, canvas.width()  - chip.width()))
    y = max(0, min(y, canvas.height() - chip.height()))

    chip.move(x, y)
    chip.show()
    chip.raise_()
    return chip


def _unwrap_payload(p):
    """A chip's drag packs its payload as {'command_id': {payload}, 'preset': {}};
    return the inner payload for that shape, else p itself."""
    if isinstance(p, dict):
        inner = p.get("command_id")
        if isinstance(inner, dict) and inner.get("command_id"):
            return dict(inner)
    return p


# A function bundle's drops, shared by its chip on the workspace and its item in
# the Function Icon Table: both stand for the same bundle and take the same drops.
def function_bundle_accepts(md) -> bool:
    if not md.hasFormat(MIME_CMD):
        return False
    payload = _unwrap_payload(_unpack_cmd_safely(bytes(md.data(MIME_CMD))))
    # a view bundle is not a step
    return isinstance(payload, dict) and bool(payload.get("command_id")) \
        and payload.get("command_id") != "bundle"


def drop_on_function_bundle(panel, idx, md) -> bool:
    """Add the dropped tool, shortcut or bundle to bundle ``idx``'s steps;
    True when something was added."""
    if not function_bundle_accepts(md):
        return False
    payload = _unwrap_payload(_unpack_cmd_safely(bytes(md.data(MIME_CMD))))
    if payload.get("command_id") == "function_bundle":
        steps = payload.get("steps") or []
    else:
        steps = [payload]
    steps = [st for st in steps if isinstance(st, dict) and st.get("command_id")]
    if not steps:
        return False
    panel._append_steps_to_bundle(idx, steps)
    try:
        ch = panel._chips.get(idx)
        if ch is not None:
            ch._sync_count()
    except Exception:
        pass
    return True


def function_bundle_panel(mw):
    """The Function Bundles window, made (hidden) if it doesn't exist yet."""
    return show_function_bundles(mw, auto_spawn_only=True)


def function_bundle_index(panel, name: str) -> int:
    """Index of the bundle called ``name``, or -1."""
    name = (name or "").strip()
    for i, b in enumerate(getattr(panel, "_bundles", []) or []):
        if str(b.get("name") or "").strip() == name:
            return i
    return -1


def place_function_bundle_chip(mw, name: str, pos: QPoint | None = None) -> bool:
    """Show the chip of the bundle called ``name`` on the workspace (made if
    needed), at ``pos`` in workspace coordinates when given."""
    panel = function_bundle_panel(mw)
    i = function_bundle_index(panel, name)
    if i < 0:
        return False
    chip = panel.ensure_chip(i, mw)
    if chip is None:
        return False
    if pos is not None:
        _move_chip_to(chip, pos)
        try:
            panel._save_chip_layout()
        except Exception:
            pass
    return True


def _move_chip_to(chip: QWidget, pos: QPoint):
    """Centre a chip on pos, kept inside its canvas."""
    canvas = chip.parentWidget()
    x = pos.x() - chip.width() // 2
    y = pos.y() - chip.height() // 2
    if canvas is not None:
        x = max(0, min(x, canvas.width() - chip.width()))
        y = max(0, min(y, canvas.height() - chip.height()))
    chip.move(x, y)


def _activate_target_sw(mw, sw):
    try:
        if hasattr(mw, "mdi") and mw.mdi.activeSubWindow() is not sw:
            mw.mdi.setActiveSubWindow(sw)
        w = getattr(sw, "widget", lambda: None)()
        if w:
            w.setFocus(Qt.FocusReason.ActiveWindowFocusReason)
        QApplication.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 50)
    except Exception:
        pass


# ---------- one step of a bundle: what it edited, what it opened ----------
def _doc_edit_count(doc) -> int:
    """
    Best-effort edit-generation counter. Different SASpro doc classes have
    used different names over time; try each and fall back to len(history).
    """
    if doc is None:
        return -1
    for attr in ("edit_count", "_edit_count", "revision", "_revision", "version"):
        try:
            v = getattr(doc, attr, None)
            if callable(v):
                v = v()
            if isinstance(v, int):
                return v
        except Exception:
            pass
    # Fallback: length of history / undo stack if present
    for attr in ("history", "_history", "undo_stack", "_undo_stack"):
        try:
            h = getattr(doc, attr, None)
            if h is not None:
                return len(h)
        except Exception:
            pass
    return -1


def arm_step_watch(mw, sw) -> dict:
    """Armed before one bundle step on view `sw`: listens for that view's
    document changing and for documents the step opens (documentAdded, so
    a step that puts its result in a new view, like Crop or Cosmic Clarity
    set to open a new view, counts as done). detach_step_watch() undoes it."""
    try:
        view = sw.widget() if sw is not None else None
        doc = getattr(view, "document", None)
    except Exception:
        doc = None
    handle = {"doc": doc, "fired": False, "added": [],
              "start": _doc_edit_count(doc) if doc is not None else -1,
              "connected": False, "sig": None, "listener": None,
              "add_sig": None, "add_listener": None}

    dm = getattr(mw, "docman", None) or getattr(mw, "doc_manager", None)
    add_sig = getattr(dm, "documentAdded", None)
    if add_sig is not None:
        def _on_added(new_doc, *_a):
            handle["added"].append(new_doc)
        try:
            add_sig.connect(_on_added)
            handle["add_sig"], handle["add_listener"] = add_sig, _on_added
        except Exception:
            pass

    if doc is None:
        return handle

    def _on_changed(*_a, **_kw):
        handle["fired"] = True

    sig = getattr(doc, "changed", None)
    if sig is not None:
        try:
            sig.connect(_on_changed)
            handle["sig"] = sig
            handle["listener"] = _on_changed
            handle["connected"] = True
        except Exception:
            pass
    return handle


def detach_step_watch(handle: dict | None):
    if not handle:
        return
    if handle.get("connected"):
        try:
            handle["sig"].disconnect(handle["listener"])
        except Exception:
            pass
        handle["connected"] = False
    if handle.get("add_sig") is not None:
        try:
            handle["add_sig"].disconnect(handle["add_listener"])
        except Exception:
            pass
        handle["add_sig"] = None


def view_after_step(mw, sw, handle: dict | None):
    """The view a bundle's next steps run on, after one step on `sw`. A step
    that left `sw`'s image alone and opened exactly one new image (Crop or
    Cosmic Clarity set to open the result in a new view) hands its result
    on, so later steps work on it. Otherwise `sw`: a step that edits in
    place, or opens several images (Extract Channels), keeps the bundle
    where it is. A View Bundle file has no window (its stand-in isn't a
    QMdiSubWindow), and the file is what gets saved, so it never follows."""
    if not handle or not isinstance(sw, QMdiSubWindow):
        return sw
    added = list(dict.fromkeys(handle.get("added") or ()))
    if len(added) != 1 or handle.get("fired"):
        return sw
    start = int(handle.get("start", -1))
    if start >= 0 and _doc_edit_count(handle.get("doc")) > start:
        return sw
    try:
        new_sw = mw._find_subwindow_for_doc(added[0])
    except Exception:
        new_sw = None
    if new_sw is None or new_sw is sw:
        return sw
    try:
        print(f"[FunctionBundle] the step opened its result in a new view "
              f"('{new_sw.windowTitle()}'): later steps run on it", flush=True)
    except Exception:
        pass
    return new_sw


def run_bundle_step(mw, st: dict, sw):
    """One step of a bundle dropped on a view (the main window's
    function_bundle branch): run it on `sw` and return the view the next
    step runs on (view_after_step). Every drop step has applied by the time
    _handle_command_drop returns, so nothing more is waited for."""
    handle = arm_step_watch(mw, sw)
    try:
        mw._handle_command_drop(st, target_sw=sw)
    finally:
        detach_step_watch(handle)
    return view_after_step(mw, sw, handle)

# =============================  FunctionBundleDialog  =============================
class FunctionBundleDialog(QDialog):
    SETTINGS_KEY = "functionbundles/v1"
    CHIP_KEY     = "functionbundles/chips_v1"   # <── new

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        _pin_on_top_mac(self)
        self.setWindowTitle(self.tr("Function Bundles"))
        self.setWindowFlag(Qt.WindowType.Window, True)
        import platform
        if platform.system() == "Darwin":
            self.setWindowFlag(Qt.WindowType.Tool, True)  
        self.setWindowModality(Qt.WindowModality.NonModal)
        self.setModal(False)
        self.resize(920, 560)
        self.setAcceptDrops(True)

        self._settings = QSettings()
        self._bundles: List[dict] = self._load_all()
        if not self._bundles:
            self._bundles = [{"name": "Function Bundle 1", "steps": []}]

        # left: bundles
        self.list = QListWidget()
        self.list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)

        self.btn_new = QPushButton(self.tr("New"))
        self.btn_dup = QPushButton(self.tr("Duplicate"))
        self.btn_del = QPushButton(self.tr("Delete"))
        self.btn_bundle_up   = QPushButton(self.tr("▲ Move Up"))
        self.btn_bundle_down = QPushButton(self.tr("▼ Move Down"))

        # right: steps
        self.steps = QListWidget()
        self.steps.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.steps.setDragDropMode(QAbstractItemView.DragDropMode.InternalMove)
        self.steps.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)

        # ✅ make long step text readable
        self.steps.setWordWrap(True)  # wrap long lines
        self.steps.setTextElideMode(Qt.TextElideMode.ElideRight)  # if still too long, show …
        self.steps.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.steps.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.steps.setResizeMode(QListView.ResizeMode.Adjust)  # recompute item layout on width change
        self.steps.setUniformItemSizes(False)

        self.add_hint = QLabel(self.tr("Drag shortcuts from the canvas, or a tool window's grip, "
                                       "onto the list above. Each drop adds one step."))
        self.add_hint.setWordWrap(True)
        self.add_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.add_hint.setStyleSheet("color:#aaa; padding:6px; border:1px dashed #666; border-radius:6px;")

        self.btn_edit_preset = QPushButton(self.tr("Edit Preset…"))
        self.btn_edit_preset.setEnabled(False)  # enabled when exactly one step is selected

        self.btn_remove = QPushButton(self.tr("Remove Selected"))
        self.btn_clear  = QPushButton(self.tr("Clear Steps"))
        self.btn_up     = QPushButton(self.tr("▲ Move Up"))
        self.btn_down   = QPushButton(self.tr("▼ Move Down"))

        self.btn_drag_bundle = QPushButton(self.tr("Drag Bundle"))
        self.btn_run_active  = QPushButton(self.tr("Apply to Active View"))
        self.btn_apply_to_vbundle = QPushButton(self.tr("Apply to View Bundle…"))
        self.btn_chip   = QPushButton(self.tr("Compress to Chip"))

        self.list.setToolTip(self.tr(
            "Your saved Function Bundles. Click one to see its steps. "
            "Double-click or press F2 to rename it; right-click for Rename."))
        self.btn_new.setToolTip(self.tr("Add an empty bundle. Then drag shortcuts onto its Steps list."))
        self.btn_dup.setToolTip(self.tr("Copy the selected bundle and its steps into a new bundle."))
        self.btn_del.setToolTip(self.tr(
            "Delete the selected bundle and its chip on the canvas. There is no undo."))
        self.btn_bundle_up.setToolTip(self.tr("Move the selected bundle up the list."))
        self.btn_bundle_down.setToolTip(self.tr("Move the selected bundle down the list."))
        self.steps.setToolTip(self.tr(
            "Steps run top to bottom, each waiting for the one before to finish. "
            "Drag a row to reorder; double-click a step or press Enter to edit its settings; "
            "Delete removes it; right-click for more."))
        self.btn_edit_preset.setToolTip(self.tr(
            "Change the settings the selected step runs with (select exactly one step). "
            "Shortcut: Enter, or double-click the step."))
        self.btn_remove.setToolTip(self.tr("Remove the selected steps. Shortcut: Delete."))
        self.btn_clear.setToolTip(self.tr("Remove every step from this bundle. The bundle itself stays."))
        self.btn_up.setToolTip(self.tr("Move the selected steps earlier. You can also drag rows."))
        self.btn_down.setToolTip(self.tr("Move the selected steps later. You can also drag rows."))
        self.btn_run_active.setToolTip(self.tr(
            "Run every step, in order, on the active image. Click the image window first "
            "to make it active."))
        self.btn_apply_to_vbundle.setToolTip(self.tr(
            "Pick a View Bundle and run every step on each of its open images in turn, then "
            "on each of its files (you choose first: save copies to a folder, or overwrite)."))
        self.btn_chip.setToolTip(self.tr(
            "Put this bundle on the canvas as a small chip. Alt+drag the chip onto an image "
            "to run the bundle there; double-click it to come back here."))

        # layout
        left = QVBoxLayout()
        left.addWidget(QLabel(self.tr("Function Bundles")))
        left.addWidget(self.list, 1)
        row = QHBoxLayout()
        row.addWidget(self.btn_new); row.addWidget(self.btn_dup); row.addWidget(self.btn_del)
        row.addStretch(1)
        left.addLayout(row)
        mrow = QHBoxLayout()
        mrow.addWidget(self.btn_bundle_up); mrow.addWidget(self.btn_bundle_down)
        mrow.addStretch(1)
        left.addLayout(mrow)
        # Grip + help: their own row at the bottom of the left column
        from setiastro.saspro.shortcuts import ShortcutGrip
        grip_row = QHBoxLayout()
        grip_row.setContentsMargins(0, 0, 0, 0)
        grip_row.addWidget(ShortcutGrip("function_bundles", self))
        grip_row.addStretch(1)
        grip_row.addWidget(make_help_button("function_bundles", self))
        left.addLayout(grip_row)

        right = QVBoxLayout()
        right.addWidget(QLabel(self.tr("Steps")))
        right.addWidget(self.steps, 1)
        right.addWidget(self.add_hint)

        # controls row under the Steps list
        rrow = QHBoxLayout()
        rrow.addWidget(self.btn_up)
        rrow.addWidget(self.btn_down)

        # center Edit Preset between Move Down and Remove Selected
        rrow.addStretch(1)
        rrow.addWidget(self.btn_edit_preset)
        rrow.addStretch(1)

        # then Remove/Clear on the right
        rrow.addWidget(self.btn_remove)
        rrow.addWidget(self.btn_clear)

        right.addLayout(rrow)

        self.run_status = QLabel(self.tr("Ready."))
        self.run_status.setStyleSheet("color:#aaa; padding:2px 0;")
        self.run_status.setWordWrap(True)  # Fix for window stretching on long text
        self.run_progress = QProgressBar()
        self.run_progress.setMinimum(0)
        self.run_progress.setMaximum(100)
        self.run_progress.setValue(0)
        self.run_progress.setTextVisible(True)

        prow = QHBoxLayout()
        prow.addWidget(self.run_status, 1)
        prow.addWidget(self.run_progress, 2)
        right.addLayout(prow)

        # right.addWidget(self.btn_drag_bundle)
        right.addWidget(self.btn_run_active)
        right.addWidget(self.btn_apply_to_vbundle)
        right.addWidget(self.btn_chip)

        split = QSplitter()
        wl = QWidget(); wl.setLayout(left)
        wr = QWidget(); wr.setLayout(right)
        split.addWidget(wl); split.addWidget(wr)
        split.setStretchFactor(0, 0)
        split.setStretchFactor(1, 1)

        root = QHBoxLayout(self)
        root.addWidget(split)


        # wire
        self.list.currentRowChanged.connect(lambda _i: self._refresh_steps_list())
        self.list.customContextMenuRequested.connect(self._bundles_context_menu)
        self.btn_new.clicked.connect(self._new_bundle)
        self.btn_dup.clicked.connect(self._dup_bundle)
        self.btn_del.clicked.connect(self._del_bundle)
        self.btn_bundle_up.clicked.connect(lambda: self._move_bundle(-1))
        self.btn_bundle_down.clicked.connect(lambda: self._move_bundle(+1))
        # rename shortcuts
        add_shortcut(self.list, "F2", self._rename_bundle,
                     label=QT_TRANSLATE_NOOP("CheatSheet", "Rename the selected bundle"),
                     context=QT_TRANSLATE_NOOP("CheatSheet", "Function Bundles"))
        self.list.itemDoubleClicked.connect(lambda _it: self._rename_bundle())

        # step context menu
        self.steps.customContextMenuRequested.connect(self._steps_context_menu)

        self.steps.itemSelectionChanged.connect(self._sync_edit_button_enabled)
        self.btn_edit_preset.clicked.connect(self._edit_selected_step_preset)
        self.steps.itemDoubleClicked.connect(lambda _it: self._edit_selected_step_preset())
        add_shortcut(self.steps, "Return", self._edit_selected_step_preset,
                     label=QT_TRANSLATE_NOOP("CheatSheet", "Edit the selected step's preset"),
                     context=QT_TRANSLATE_NOOP("CheatSheet", "Function Bundles"))
        add_shortcut(self.steps, "Enter", self._edit_selected_step_preset,
                     label=QT_TRANSLATE_NOOP("CheatSheet", "Edit the selected step's preset"),
                     context=QT_TRANSLATE_NOOP("CheatSheet", "Function Bundles"))

        self.btn_remove.clicked.connect(self._remove_selected_steps)
        self.btn_clear.clicked.connect(self._clear_steps)
        self.btn_up.clicked.connect(lambda: self._move_steps(-1))
        self.btn_down.clicked.connect(lambda: self._move_steps(+1))
        self.steps.model().rowsMoved.connect(self._on_steps_rows_moved)

        self.btn_drag_bundle.clicked.connect(self._drag_bundle)
        self.btn_run_active.clicked.connect(self._apply_to_active_view)
        self.btn_apply_to_vbundle.clicked.connect(self._apply_to_view_bundle)
        self.btn_chip.clicked.connect(self._compress_to_chip)

        # populate
        self._refresh_bundle_list()
        if self.list.count():
            self.list.setCurrentRow(0)

        add_shortcut(self.steps, "Delete", self._remove_selected_steps,
                     label=QT_TRANSLATE_NOOP("CheatSheet", "Remove the selected steps"),
                     context=QT_TRANSLATE_NOOP("CheatSheet", "Function Bundles"))
        add_shortcut(self.steps, "Backspace", self._remove_selected_steps,
                     label=QT_TRANSLATE_NOOP("CheatSheet", "Remove the selected steps"),
                     context=QT_TRANSLATE_NOOP("CheatSheet", "Function Bundles"))
        add_shortcut(self.steps, "Ctrl+A", self.steps.selectAll,
                     label=QT_TRANSLATE_NOOP("CheatSheet", "Select all steps"),
                     context=QT_TRANSLATE_NOOP("CheatSheet", "Function Bundles"))

        # chips per bundle index
        self._chips: dict[int, FunctionBundleChip] = {}

        # Restore any chips that were saved in QSettings
        try:
            self._restore_chips_from_settings()
        except Exception:
            pass

    def _save_chip_layout(self):
        """
        Persist current chips and their positions to QSettings so they
        reappear on the canvas next time SASpro is opened.
        """
        try:
            data = []
            for idx, chip in list(self._chips.items()):
                if chip is None or chip.parent() is None:
                    continue
                pos = chip.pos()
                data.append({
                    "index": int(idx),
                    "x": int(pos.x()),
                    "y": int(pos.y()),
                })
            self._settings.setValue(self.CHIP_KEY, json.dumps(data, ensure_ascii=False))
            self._settings.sync()
        except Exception:
            pass

    def _restore_chips_from_settings(self):
        """
        Recreate chips on the ShortcutCanvas from saved layout.
        Called on dialog init.
        """
        mw = _find_main_window(self)
        if not mw:
            return

        raw = self._settings.value(self.CHIP_KEY, "[]", type=str)
        try:
            data = json.loads(raw)
        except Exception:
            data = []

        if not isinstance(data, list):
            return

        for entry in data:
            try:
                idx = int(entry.get("index", -1))
            except Exception:
                continue
            if idx < 0 or idx >= len(self._bundles):
                continue

            name = self._bundles[idx].get("name", "Function Bundle")
            chip = _spawn_function_chip_on_canvas(mw, self, name, bundle_key=f"fn-{idx}")
            if chip is None:
                continue

            # Restore position if provided
            x = entry.get("x")
            y = entry.get("y")
            if isinstance(x, int) and isinstance(y, int):
                chip.move(x, y)

            self._chips[idx] = chip
            try:
                chip.set_bundle_index(idx)
            except Exception:
                pass

    def reload_from_settings_after_import(self):
        """
        Reload bundles + chips from QSettings after an external import
        (e.g., shortcuts .sass import).
        """
        try:
            self._bundles = self._load_all()
        except Exception:
            self._bundles = []
        self._refresh_bundle_list()
        if self.list.count():
            self.list.setCurrentRow(0)

        # Remove existing chips from canvas
        for ch in list(self._chips.values()):
            try:
                ch.setParent(None)
                ch.deleteLater()
            except Exception:
                pass
        self._chips.clear()

        # And recreate them from CHIP_KEY
        try:
            self._restore_chips_from_settings()
        except Exception:
            pass


    def _remove_chip_widget(self, chip: FunctionBundleChip):
        """
        Remove a chip from the canvas and from our registry, without
        deleting the underlying function bundle.
        """
        # Drop from the index → chip dict
        for idx, ch in list(self._chips.items()):
            if ch is chip:
                self._chips.pop(idx, None)
                break

        try:
            chip.setParent(None)
            chip.deleteLater()
        except Exception:
            pass

        self._save_chip_layout()


    def _progress_reset(self):
        try:
            self.run_status.setText(self.tr("Ready."))
            self.run_progress.setRange(0, 100)
            self.run_progress.setValue(0)
            QApplication.processEvents()
        except Exception:
            pass

    def _progress_set_step(self, step_no: int, total: int, label: str, done: int | None = None):
        """Determinate update for normal steps.

        step_no is the 1-based number of the step shown in the label; done is
        how many steps have finished (the bar), defaulting to step_no - 1.
        """
        try:
            total = max(1, total)
            step_no = min(max(1, step_no), total)
            done = step_no - 1 if done is None else min(max(0, done), total)
            pct = int(100 * done / total)
            self.run_status.setText(self.tr("Running step {0}/{1}: {2}").format(step_no, total, label))
            self.run_progress.setRange(0, 100)
            self.run_progress.setValue(pct)
            QApplication.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 50)
        except Exception:
            pass

    def _progress_busy(self, label: str):
        """Indeterminate mode for long-running sub-steps (e.g., Cosmic Clarity)."""
        try:
            self.run_status.setText(label)
            self.run_progress.setRange(0, 0)  # indeterminate
            QApplication.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 50)
        except Exception:
            pass

    def _step_label(self, st: dict) -> str:
        cid = (st or {}).get("command_id", "<cmd>")
        cid = _script_display_name(_find_main_window(self), cid) or cid
        # If preset has a friendly name/label, include it
        preset = (st or {}).get("preset")
        if isinstance(preset, dict):
            name = preset.get("name") or preset.get("label")
            if isinstance(name, str) and name.strip():
                return f"{cid} — {name.strip()}"
        return str(cid)


    def _sync_edit_button_enabled(self):
        self.btn_edit_preset.setEnabled(len(self.steps.selectedItems()) == 1)

    def _edit_selected_step_preset(self):
        items = self.steps.selectedItems()
        if len(items) != 1:
            return
        it = items[0]
        step = it.data(Qt.ItemDataRole.UserRole) or {}
        new_preset, ok = self._edit_preset_dialog(step.get("preset", None), step)
        if ok:
            step["preset"] = new_preset
            it.setData(Qt.ItemDataRole.UserRole, step)
            it.setText(f"{step.get('command_id','<cmd>')}{self._preset_label(new_preset)}")
            self._commit_steps_from_ui()


    # ---------- small UI pump ----------
    def _pump_events(self, ms: int = 0):
        """Keep UI responsive between long steps."""
        try:
            QApplication.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, ms)
        except Exception:
            pass

    # ---------- doc-change waiter ----------
    # Steps that intentionally don't mutate the image — skip the change wait.
    _NOOP_CIDS = frozenset({
        "checkpoint_save",
        "save_project",
        "save_active",
        "save_active_as",
        "export_fits",
        "export_fits_bundle",
        "plate_solve",          # writes header/WCS, may or may not emit `changed`
        "psf_viewer",
        "image_peeker",
    })

    def _doc_edit_count(self, doc) -> int:
        return _doc_edit_count(doc)

    def arm_doc_change_watcher(self, sw, mw=None):
        return arm_step_watch(mw if mw is not None else self.parent(), sw)

    def _wait_for_doc_change(self, mw, sw, cid: str, handle: dict | None = None,
                             *, timeout_ms: int = 120_000,
                             poll_ms: int = 25):
        """
        Wait until the target subwindow's document reports a change (either
        via its `changed` signal or via a bumped edit counter). `handle`
        must be the object returned by arm_doc_change_watcher(), created
        BEFORE the step ran — otherwise a synchronous tool can emit changed
        before we connect and we'd hit the timeout.

        Also honors the CC-running flag: as long as CC is active, keeps
        waiting regardless of the doc-change timeout.
        """
        # No-op cids: nothing to wait for.
        if cid in self._NOOP_CIDS:
            self._pump_events(0)
            return "noop"

        # If caller forgot to arm, do the old behavior (best-effort).
        if handle is None:
            handle = self.arm_doc_change_watcher(sw, mw)

        doc = handle.get("doc")
        if doc is None:
            self._pump_events(0)
            return "no_doc"

        # The step put its result in a new view (Crop or Cosmic Clarity set
        # to open a new view): the target never changes, so that is done too.
        if handle.get("added") and not handle.get("fired"):
            self._detach_doc_change_watcher(handle)
            self._wait_for_cosmicclarity(mw)
            self._pump_events(0)
            return "new_view_sync"

        # If the signal already fired synchronously between arm and now,
        # we're done immediately.
        if handle.get("fired"):
            self._detach_doc_change_watcher(handle)
            self._wait_for_cosmicclarity(mw)
            self._pump_events(0)
            return "signal_sync"

        # If the edit counter has already ticked (synchronous tools that
        # don't emit `changed` but do increment history), also done.
        start_count = int(handle.get("start", -1))
        cur = self._doc_edit_count(doc)
        if start_count >= 0 and cur > start_count:
            self._detach_doc_change_watcher(handle)
            self._wait_for_cosmicclarity(mw)
            self._pump_events(0)
            return "count_sync"

        reason = "timeout"
        try:
            t0 = time.monotonic()
            while True:
                if handle.get("fired"):
                    reason = "signal"
                    break
                cur = self._doc_edit_count(doc)
                if start_count >= 0 and cur > start_count:
                    reason = "count"
                    break
                if handle.get("added"):
                    reason = "new_view"
                    break

                # Keep spinning while CC is running regardless of timeout
                if self._is_cc_running(mw):
                    QApplication.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, poll_ms)
                    QThread.msleep(poll_ms)
                    continue

                if (time.monotonic() - t0) * 1000.0 >= timeout_ms:
                    reason = "timeout"
                    break

                QApplication.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, poll_ms)
                QThread.msleep(poll_ms)
        finally:
            self._detach_doc_change_watcher(handle)

        self._wait_for_cosmicclarity(mw)
        self._pump_events(0)
        return reason

    def _detach_doc_change_watcher(self, handle: dict):
        detach_step_watch(handle)

    # ---------- CC wait helpers ----------
    def _is_cc_running(self, mw) -> bool:
        # The main window's flag only: the preset runner sets it, and clears it
        # in a finally, in this process. Not the QSettings copy
        # (cc/headless_in_progress): that is on disk, so a SASpro that closed or
        # crashed during a Cosmic Clarity step left it True for good, and every
        # bundle after that sat on its first step for two hours.
        try:
            return bool(getattr(mw, "_cosmicclarity_headless_running", False))
        except Exception:
            return False

    def _wait_for_cosmicclarity(self, mw, timeout_ms: int = 2 * 60 * 60 * 1000, poll_ms: int = 50):
        """If CC is running, wait here (processing events) until it finishes."""
        if not self._is_cc_running(mw):
            return
        try:
            QApplication.setOverrideCursor(Qt.CursorShape.BusyCursor)
        except Exception:
            pass
        t0 = time.monotonic()
        while self._is_cc_running(mw) and (time.monotonic() - t0) * 1000 < timeout_ms:
            QApplication.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 100)
            QThread.msleep(poll_ms)
        try:
            QApplication.restoreOverrideCursor()
        except Exception:
            pass

    # ---------- persistence ----------
    def _load_all(self) -> List[dict]:
        raw = self._settings.value(self.SETTINGS_KEY, "[]", type=str)
        try:
            data = json.loads(raw)
            if isinstance(data, list):
                out = []
                for b in data:
                    if not isinstance(b, dict): continue
                    nm = (b.get("name") or "Function Bundle").strip()
                    steps = b.get("steps") or []
                    if isinstance(steps, list):
                        out.append({"name": nm, "steps": steps})
                return out
        except Exception:
            pass
        return []

    def _save_all(self):
        try:
            self._settings.setValue(self.SETTINGS_KEY, json.dumps(self._bundles, ensure_ascii=False))
            self._settings.sync()  # <- add this line
        except Exception:
            pass

    # ---------- bundle helpers ----------
    def _current_index(self) -> int:
        i = self.list.currentRow()
        return -1 if i < 0 or i >= len(self._bundles) else i

    def _current_bundle(self) -> dict | None:
        i = self._current_index()
        return None if i < 0 else self._bundles[i]

    def current_steps(self) -> list:
        b = self._current_bundle()
        return [] if not b else list(b.get("steps", []))

    def step_count(self) -> int:
        return len(self.current_steps())

    # ---------- list refresh ----------
    def _refresh_bundle_list(self):
        self.list.clear()
        for b in self._bundles:
            self.list.addItem(QListWidgetItem(b.get("name", "Function Bundle")))

    def _refresh_steps_list(self):
        self.steps.clear()
        for st in self.current_steps():
            self._add_step_item(st)

    def _preset_label(self, preset) -> str:
        """Human-friendly label for the preset shown in the list."""
        if preset is None:
            return ""
        if isinstance(preset, str):
            return f" — {preset}"
        if isinstance(preset, dict):
            # Prefer a human name if present
            name = preset.get("name") or preset.get("label")
            if isinstance(name, str) and name.strip():
                return f" — {name.strip()}"
            # Otherwise a tiny summary like {k1,k2}
            keys = list(preset.keys())
            return f" — {{{', '.join(keys[:3])}{'…' if len(keys)>3 else ''}}}"
        # fallback
        return f" — {str(preset)}"

    def _add_step_item(self, step: dict, at: int | None = None):
        cid = step.get("command_id", "<cmd>")
        preset = step.get("preset", None)
        name = _script_display_name(_find_main_window(self), cid)
        desc = f"{name or cid}{self._preset_label(preset)}"

        it = QListWidgetItem(desc)
        # hover shows the full line; for a script, also the id it is stored by
        it.setToolTip(f"{desc}\n{cid}" if name else desc)
        it.setData(Qt.ItemDataRole.UserRole, step)

        if at is None:
            self.steps.addItem(it)
        else:
            self.steps.insertItem(at, it)


    def _collect_steps_from_ui(self) -> list:
        out = []
        for i in range(self.steps.count()):
            s = self.steps.item(i).data(Qt.ItemDataRole.UserRole)
            if isinstance(s, dict): out.append(s)
        return out

    def _commit_steps_from_ui(self, refresh: bool = True):
        """Save the Steps list's order and contents into the bundle. refresh=False keeps the
        list (and its selection) as it is: a reorder changes no labels."""
        i = self._current_index()
        if i < 0: return
        self._bundles[i]["steps"] = self._collect_steps_from_ui()
        self._save_all()
        if i in self._chips:
            self._chips[i]._sync_count()
        # refresh visible labels (e.g. after preset edits)
        if refresh:
            self._refresh_steps_list()

    def _on_steps_rows_moved(self, *_args):
        """A row dragged to a new place in the Steps list: save the new order (the list
        moves the item itself; without this the bundle kept, and ran, the old order)."""
        self._commit_steps_from_ui(refresh=False)

    # ---------- editing actions ----------
    def _new_bundle(self):
        self._bundles.append({"name": f"Function Bundle {len(self._bundles)+1}", "steps": []})
        self._save_all(); self._refresh_bundle_list()
        self.list.setCurrentRow(self.list.count() - 1)

    def _dup_bundle(self):
        i = self._current_index()
        if i < 0: return
        b = self._bundles[i]
        cp = {"name": f"{b.get('name','Function Bundle')} (copy)", "steps": list(b.get("steps", []))}
        self._bundles.insert(i + 1, cp)
        self._remap_chips(lambda k: k + 1 if k > i else k)     # the bundles below moved down one
        self._save_all(); self._refresh_bundle_list()
        self.list.setCurrentRow(i + 1)

    def _move_bundle(self, delta: int):
        """Swap the selected bundle with the one above (delta -1) or below (+1). It stays
        selected, so the button can be clicked again; both bundles' chips follow them."""
        i = self._current_index()
        j = i + delta
        if i < 0 or not (0 <= j < len(self._bundles)):
            return
        self._bundles[i], self._bundles[j] = self._bundles[j], self._bundles[i]
        self._remap_chips(lambda k: j if k == i else (i if k == j else k))
        self._save_all()
        for r in (i, j):
            self.list.item(r).setText(self._bundles[r].get("name", "Function Bundle"))
        self.list.setCurrentRow(j)
        self.list.scrollToItem(self.list.item(j))

    def _remap_chips(self, new_index_of):
        """Chips know their bundle by its row in the list. After rows moved, re-key them:
        new_index_of(old row) -> new row. Saves the chip layout (it is stored by row too)."""
        chips = {}
        for old, ch in self._chips.items():
            new = int(new_index_of(old))
            chips[new] = ch
            try:
                ch._bundle_key = f"fn-{new}"
                ch.set_bundle_index(new)
            except Exception:
                pass
        self._chips = chips
        try:
            self._save_chip_layout()
        except Exception:
            pass

    def _append_steps_to_bundle(self, idx, steps: Iterable[dict]):
        """Steps dropped on a chip go to that chip's bundle, whichever bundle the window shows."""
        if idx is None or idx == self._current_index() or not (0 <= idx < len(self._bundles)):
            self._append_steps(steps)
            return
        add = [st for st in steps if isinstance(st, dict) and st.get("command_id")]
        if not add:
            return
        b = self._bundles[idx]
        b["steps"] = list(b.get("steps") or []) + add
        self._save_all()

    def _del_bundle(self):
        i = self._current_index()
        if i < 0: return
        b = self._bundles[i]
        n_steps = len(b.get("steps") or [])
        if n_steps:
            # There is no undo: the steps and their presets are gone for good.
            choice = ask_action(self, self.tr("Delete Function Bundle"), self.tr(
                "Delete “{0}” and its {1} step(s), with their presets? It can't be "
                "brought back.").format(b.get("name") or "Function Bundle", n_steps), [
                Action("delete", self.tr("Delete Bundle"), "risky",
                       self.tr("Removes the bundle and its chip. This can't be undone.")),
            ], cancel_label=self.tr("Keep It"))
            if choice != "delete":
                return
        # close any chip for that index
        ch = self._chips.pop(i, None)
        if ch:
            try:
                ch.setParent(None)
                ch.deleteLater()
            except Exception:
                pass

        del self._bundles[i]
        self._remap_chips(lambda k: k - 1 if k > i else k)     # the bundles below moved up one
        self._save_all()
        self._refresh_bundle_list()
        if self.list.count():
            self.list.setCurrentRow(min(i, self.list.count() - 1))

        # Also update chip layout persistence
        try:
            self._save_chip_layout()
        except Exception:
            pass

    def _remove_selected_steps(self):
        rows = sorted({ix.row() for ix in self.steps.selectedIndexes()}, reverse=True)
        for r in rows:
            self.steps.takeItem(r)
        self._commit_steps_from_ui()

    def _clear_steps(self):
        self.steps.clear()
        self._commit_steps_from_ui()

    def _move_steps(self, delta: int):
        """Move the selected steps one row up (delta -1) or down (+1). They stay selected, so
        the button can be clicked again; a step already at the end stays there, and the
        selected steps behind it don't jump over it."""
        items = self.steps.selectedItems()
        if not items:
            return
        rows = sorted(self.steps.row(it) for it in items)
        moved = []
        if delta < 0:
            free = 0                                    # first row a step may move into
            for idx in rows:
                new_idx = max(free, idx - 1)
                it = self.steps.takeItem(idx)
                self.steps.insertItem(new_idx, it)
                moved.append(it)
                free = new_idx + 1
        else:
            free = self.steps.count() - 1               # last row a step may move into
            for idx in reversed(rows):
                new_idx = min(free, idx + 1)
                it = self.steps.takeItem(idx)
                self.steps.insertItem(new_idx, it)
                moved.append(it)
                free = new_idx - 1
        for it in moved:
            it.setSelected(True)
        lead = min(moved, key=self.steps.row) if delta < 0 else max(moved, key=self.steps.row)
        self.steps.setCurrentItem(lead, QItemSelectionModel.SelectionFlag.NoUpdate)
        self.steps.scrollToItem(lead)
        self._commit_steps_from_ui(refresh=False)

    def _append_steps(self, steps: Iterable[dict]):
        for st in steps:
            if isinstance(st, dict) and st.get("command_id"):
                self._add_step_item(st)
        self._commit_steps_from_ui()

    # ---------- rename bundle ----------
    def _rename_bundle(self):
        i = self._current_index()
        if i < 0:
            return
        cur = self._bundles[i]
        new_name, ok = QInputDialog.getText(self, self.tr("Rename Function Bundle"),
                                            self.tr("New name:"), text=cur.get("name","Function Bundle"))
        if not ok:
            return
        old_name = str(cur.get("name") or "").strip()
        cur["name"] = (new_name or "Function Bundle").strip()
        self._save_all()
        self._refresh_bundle_list()
        self.list.setCurrentRow(i)
        # update chip title if present
        ch = self._chips.get(i)
        if ch:
            ch._title.setText(cur["name"])
        # Function Icon Table items find their bundle by name
        try:
            table = getattr(_find_main_window(self), "_icon_table", None)
            if table is not None and old_name and old_name != cur["name"]:
                table.rename_function_bundle(old_name, cur["name"])
        except Exception:
            pass

    def _bundles_context_menu(self, pos):
        if self.list.count() == 0:
            return
        m = QMenu(self)
        act_ren = m.addAction(self.tr("Rename…"))
        act = m.exec(self.list.mapToGlobal(pos))
        if act is act_ren:
            self._rename_bundle()

    # ---------- step context menu & preset editor ----------
    def _steps_context_menu(self, pos):
        item = self.steps.itemAt(pos)
        if not item:
            return
        m = QMenu(self)
        a_edit  = m.addAction(self.tr("Edit Preset…"))
        a_clear = m.addAction(self.tr("Clear Preset"))
        m.addSeparator()
        a_dup   = m.addAction(self.tr("Duplicate Step"))
        a_rem   = m.addAction(self.tr("Remove Step"))
        act = m.exec(self.steps.mapToGlobal(pos))
        if not act:
            return
        row = self.steps.row(item)
        step = item.data(Qt.ItemDataRole.UserRole) or {}
        if act is a_edit:
            new_preset, ok = self._edit_preset_dialog(step.get("preset", None), step)
            if ok:
                step["preset"] = new_preset
                item.setData(Qt.ItemDataRole.UserRole, step)
                item.setText(f"{step.get('command_id','<cmd>')}{self._preset_label(new_preset)}")
                self._commit_steps_from_ui()
        elif act is a_clear:
            if "preset" in step:
                step.pop("preset", None)
                item.setData(Qt.ItemDataRole.UserRole, step)
                item.setText(f"{step.get('command_id','<cmd>')}")
                self._commit_steps_from_ui()
        elif act is a_dup:
            self._add_step_item(json.loads(json.dumps(step)), at=row+1)
            self._commit_steps_from_ui()
        elif act is a_rem:
            self.steps.takeItem(row)
            self._commit_steps_from_ui()

    def _edit_preset_dialog(self, current, step: dict | None = None) -> tuple[object, bool]:
        """
        Prefer the same rich UI editors used by desktop shortcuts.
        - If a bespoke editor exists and user cancels => do NOT open JSON.
        - If no bespoke editor exists => fall back to JSON editor.
        Returns (value, ok).
        """
        # Try to open a command-specific UI if we know the command_id for the selected step
        cmd = None
        if isinstance(step, dict):
            cmd = step.get("command_id")

        try:
            from setiastro.saspro.shortcuts import _open_preset_editor_for_command, _has_preset_editor_for_command
        except Exception:
            _open_preset_editor_for_command = None
            _has_preset_editor_for_command = lambda _c: False  # type: ignore

        # If we have a bespoke UI for this command, use it; cancel means "do nothing"
        if cmd and _has_preset_editor_for_command(cmd) and _open_preset_editor_for_command:
            result = _open_preset_editor_for_command(self, cmd, current if isinstance(current, dict) else {})
            if result is None:
                return current, False   # user cancelled rich UI → don't open JSON
            return result, True         # accepted via rich UI

        # ---- Fallback: JSON editor (only when no bespoke editor exists) ----
        try:
            seed = json.dumps(current, ensure_ascii=False, indent=2)
        except Exception:
            seed = json.dumps(current if current is not None else {}, ensure_ascii=False, indent=2)
        while True:
            dlg = QDialog(self)
            dlg.setWindowTitle(self.tr("Edit Preset"))
            v = QVBoxLayout(dlg)
            v.addWidget(QLabel(self.tr("Edit the preset as JSON (e.g. {\"name\":\"My Preset\", \"strength\": 0.8})")))
            edit = QPlainTextEdit()
            edit.setLineWrapMode(QPlainTextEdit.LineWrapMode.WidgetWidth)
            edit.setPlainText(seed)
            v.addWidget(edit, 1)
            buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
            v.addWidget(buttons)
            buttons.accepted.connect(dlg.accept); buttons.rejected.connect(dlg.reject)
            accepted = dlg.exec() == QDialog.DialogCode.Accepted
            txt = edit.toPlainText().strip()
            dlg.deleteLater()
            if not accepted:
                return current, False
            if not txt:
                return None, True
            try:
                val = json.loads(txt)
            except Exception as e:
                # Back into the editor with the text as typed, so the fix is one edit.
                if ask_action(self, self.tr("Invalid JSON"),
                              self.tr("Could not parse JSON:\n{0}").format(e), [
                        Action("edit", self.tr("Fix the JSON"), "recommended",
                               self.tr("Reopens the editor with your text, to correct it.")),
                    ]) != "edit":
                    return current, False
                seed = txt
                continue
            return val, True



    # ---------- DnD into the PANEL (add steps) ----------
    def dragEnterEvent(self, e):
        if e.mimeData().hasFormat(MIME_CMD):
            e.acceptProposedAction()
        else:
            e.ignore()

    def dropEvent(self, e):
        md = e.mimeData()
        if md.hasFormat(MIME_CMD):
            payload = _unwrap_payload(_unpack_cmd_safely(bytes(md.data(MIME_CMD))))
            if not isinstance(payload, dict) or not payload.get("command_id") \
                    or payload.get("command_id") == "bundle":   # a view bundle is not a step
                e.ignore(); return
            if payload.get("command_id") == "function_bundle":
                steps = payload.get("steps") or []
                self._append_steps(steps)
            else:
                self._append_steps([payload])
            e.acceptProposedAction(); return
        e.ignore()

    # ---------- run / export ----------
    def _drag_bundle(self):
        payload = {"command_id": "function_bundle", "steps": self.current_steps()}
        md = QMimeData()
        md.setData(MIME_CMD, QByteArray(_pack_cmd_safely(payload)))
        drag = QDrag(self)
        drag.setMimeData(md)
        drag.setHotSpot(self.rect().center())
        drag.exec(Qt.DropAction.CopyAction)

    def _apply_to_active_view(self):
        mw = _find_main_window(self)
        if not mw or not hasattr(mw, "_handle_command_drop"):
            QMessageBox.information(self, self.tr("Apply"), self.tr("Main window not available."))
            return
        if not self.current_steps():
            point_at(self.steps, self.tr(
                "This bundle has no steps yet. Drag shortcuts from the canvas, or a tool "
                "window's grip, and drop them on this list."))
            return
        sw = mw.mdi.activeSubWindow() if hasattr(mw, "mdi") else None
        if not sw:
            act_open = getattr(mw, "act_open", None)
            if act_open is None:
                from setiastro.saspro.widgets.action_prompt import offer_open_image
                offer_open_image(self, self.tr("Apply"))
                return
            if ask_action(self, self.tr("Apply"), self.tr(
                    "There is no active image to run this bundle on."), [
                    Action("open", self.tr("Open Image…"), "recommended",
                           self.tr("Opens an image (File > Open), then runs the bundle on it.")),
                ], icon="info") != "open":
                return
            act_open.trigger()
            sw = mw.mdi.activeSubWindow() if hasattr(mw, "mdi") else None
            if not sw:
                return
        self._apply_steps_to_target_sw(mw, sw, self.current_steps())

    def _apply_to_view_bundle(self):
        mw = _find_main_window(self)
        if not mw:
            QMessageBox.information(self, self.tr("Apply"), self.tr("Main window not available."))
            return

        if not self.current_steps():
            point_at(self.steps, self.tr(
                "This bundle has no steps yet. Drag shortcuts from the canvas, or a tool "
                "window's grip, and drop them on this list."))
            return

        settings = QSettings()
        settings.sync()  # see latest saved bundles

        # ✅ View Bundles live here now
        raw_v3 = settings.value("viewbundles/v3", "", type=str)
        raw_v2 = settings.value("viewbundles/v2", "", type=str)
        raw_v1 = settings.value("viewbundles/v1", "", type=str)
        raw = raw_v3 or raw_v2 or raw_v1 or "[]"

        try:
            vb_raw = json.loads(raw)
        except Exception:
            vb_raw = []

        # normalize -> [(name, [int_ptr,...])]
        choices = []
        for b in vb_raw:
            if not isinstance(b, dict):
                continue

            name = (b.get("name") or "Bundle").strip()

            ptrs: list[int] = []
            for x in (b.get("doc_ptrs") or []):
                try:
                    ptrs.append(int(x))
                except Exception:
                    pass

            files = [str(p) for p in (b.get("file_paths") or []) if isinstance(p, str)]
            uids = b.get("doc_uids") if isinstance(b.get("doc_uids"), dict) else {}
            choices.append((name, ptrs, uids, files))

        if not choices:
            # No View Bundle yet: open View Bundles, where one is made.
            try:
                from setiastro.saspro.view_bundle import show_view_bundles
                vb = show_view_bundles(mw)
                point_at(vb.btn_add_from_open, self.tr(
                    "You have no View Bundles yet. Add open images to this one with "
                    "Add from Open…, or drag an image's ⧉ tab onto this window. "
                    "Then click Apply to View Bundle… again."))
            except Exception:
                QMessageBox.information(self, self.tr("Apply"), self.tr(
                    "You have no View Bundles yet. Make one in View Bundles, "
                    "then click Apply to View Bundle… again."))
            return

        # dialog
        dlg = QDialog(self)
        dlg.setWindowTitle(self.tr("Apply to View Bundle…"))
        v = QVBoxLayout(dlg)
        v.addWidget(QLabel(self.tr("Select a View Bundle:")))
        lb = QListWidget()
        v.addWidget(lb, 1)

        for name, ptrs, uids, files in choices:
            if files:
                label = self.tr("{0}  ({1} views, {2} files)").format(name, len(ptrs), len(files))
            else:
                label = self.tr("{0}  ({1} views)").format(name, len(ptrs))
            it = QListWidgetItem(label)
            it.setData(Qt.ItemDataRole.UserRole, (ptrs, uids, files))
            lb.addItem(it)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        v.addWidget(buttons)
        buttons.accepted.connect(dlg.accept)
        buttons.rejected.connect(dlg.reject)

        if dlg.exec() != QDialog.DialogCode.Accepted:
            return

        cur = lb.currentItem()
        if not cur:
            return

        ptrs, uids, files = cur.data(Qt.ItemDataRole.UserRole) or ([], {}, [])
        steps = self.current_steps()
        if not steps:
            return

        # Files run the View Bundle way (headless, saved to disk), and that
        # asks first: save copies to a folder, or overwrite the originals.
        # Asked before anything runs, so the answer never waits mid-batch.
        # An ADBE step asks first whether to stop on each image for exclusion
        # areas, as an ADBE drop on a View Bundle does (abe_exclusion_prompt).
        from setiastro.saspro.abe_exclusion_prompt import has_abe_stop
        bundle_payload = {"command_id": "function_bundle", "steps": steps}
        vb = None
        out_dir = None
        area_stops = None
        if files or has_abe_stop(bundle_payload):
            try:
                from setiastro.saspro.view_bundle import show_view_bundles
                vb = show_view_bundles(mw, auto_spawn_only=True)
            except Exception as e:
                print(f"[FunctionBundleDialog] View Bundles unavailable for files: {e}")
                vb = None
        if vb is not None:
            go, area_stops = vb.ask_area_stops(bundle_payload, len(ptrs) + len(files),
                                               parent=self)
            if not go:
                return
        if files:
            if vb is not None:
                what = (self._current_bundle() or {}).get("name") or self.tr("Function Bundle")
                go, out_dir = vb.ask_file_output(files, what, parent=self)
                if not go:
                    return

        try:
            QApplication.setOverrideCursor(Qt.CursorShape.BusyCursor)
        except Exception:
            pass

        # View Bundle members resolve the View Bundle way: by the pointer a tab
        # drop records (the base document's id(), which this module's own
        # resolver -- matching view.document only -- does not look for), and
        # only while the document they were added with is still behind it.
        from setiastro.saspro.view_bundle import resolve_bundle_member
        applied = 0
        # ADBE stop answers: images skipped untouched, open images stopped or
        # skipped after earlier steps ran, and whether Stop ended the run.
        halts = {"skipped": 0, "partial": 0, "stopped": False}

        def _count_halt(choice, step_no):
            if choice == "stop":
                halts["stopped"] = True
            if step_no > 1 and choice in ("skip", "stop"):
                return "partial"
            return "skipped" if choice == "skip" else None

        for vi, p in enumerate(ptrs, 1):
            if halts["stopped"]:
                break
            _doc, sw = resolve_bundle_member(mw, uids, p)
            if sw is None:
                self._pump_events(0)
                continue
            _activate_target_sw(mw, sw)

            def _view_stop(step_no, st, _sw=sw, _vi=vi):
                if area_stops is None or not area_stops.stops_at(st):
                    return "run", st
                view = _sw.widget() if _sw is not None else None
                img = getattr(getattr(view, "document", None), "image", None)
                return area_stops.ask(st, step_no, img, _sw.windowTitle() or "view", _vi)

            halt = self._apply_steps_to_target_sw(mw, sw, steps, before_step=_view_stop)
            if halt is None:
                applied += 1
            else:
                kind = _count_halt(halt[0], halt[1])
                if kind:
                    halts[kind] += 1
            self._wait_for_cosmicclarity(mw)
            self._pump_events(0)

        # ---- the bundle's files: loaded, run and saved without opening a view ----
        file_ok = 0
        file_errors: list[str] = []
        if files and not halts["stopped"]:
            import os
            if vb is None:
                file_errors.append(self.tr("View Bundles could not be reached, so no file was run."))
            else:
                try:
                    file_steps = json.loads(json.dumps(steps))
                except Exception:
                    file_steps = list(steps)
                payload = {"command_id": "function_bundle", "steps": file_steps}
                used: set = set()
                for n, path in enumerate(files, 1):
                    if halts["stopped"]:
                        break
                    self._progress_busy(self.tr("File {0}/{1}: {2}").format(
                        n, len(files), os.path.basename(path)))

                    def _file_stop(doc, step_no, st, _name=os.path.basename(path),
                                   _i=len(ptrs) + n):
                        if not area_stops.stops_at(st):
                            return st
                        choice, run_st = area_stops.ask(st, step_no, doc.image, _name, _i)
                        if choice == "stop":
                            halts["stopped"] = True
                        return run_st if choice == "run" else None

                    try:
                        if vb._apply_payload_to_single_file(
                                payload, path, overwrite=out_dir is None, out_dir=out_dir,
                                save_to=(vb._copy_target(path, out_dir, used) if out_dir else None),
                                before_step=_file_stop if area_stops is not None else None):
                            file_ok += 1
                        elif not halts["stopped"]:
                            halts["skipped"] += 1    # a file is left untouched
                    except Exception as e:
                        file_errors.append(f"{os.path.basename(path)}: {e}")
                    self._pump_events(0)
            self._progress_reset()

        try:
            QApplication.restoreOverrideCursor()
        except Exception:
            pass

        stop_notes = (vb.area_stop_notes(halts["skipped"], halts["partial"])
                      if vb is not None else [])
        if files or stop_notes or halts["stopped"]:
            if files:
                msg = [self.tr("Applied to {0} open view(s) and {1} of {2} file(s).").format(
                    applied, file_ok, len(files))]
            else:
                msg = [self.tr("Applied to {0} open view(s).").format(applied)]
            if halts["stopped"]:
                msg.append(self.tr("Stopped at the ADBE step; the remaining images were "
                                   "left untouched."))
            msg.extend(stop_notes)
            if out_dir and file_ok:
                msg.append(self.tr("Copies saved in:\n{0}").format(out_dir))
            if file_errors:
                msg.append(self.tr("File errors:\n  {0}").format("\n  ".join(file_errors)))
            (QMessageBox.warning if file_errors else QMessageBox.information)(
                self, self.tr("Apply"), "\n\n".join(msg))
            return

        if applied == 0:
            row = lb.currentRow()
            vb_name = choices[row][0] if 0 <= row < len(choices) else None
            if ask_action(self, self.tr("Apply"), self.tr(
                    "None of the images in that View Bundle are open, and it holds no files. "
                    "An image closed or reopened since it was added no longer counts."), [
                    Action("vb", self.tr("Open View Bundles"), "recommended",
                           self.tr("Opens that bundle, to add its images again with Add "
                                   "from Open….")),
                ], icon="info") != "vb":
                return
            try:
                from setiastro.saspro.view_bundle import show_view_bundles
                vb = show_view_bundles(mw, focus_name=vb_name)
                point_at(vb.btn_add_from_open, self.tr(
                    "Add the open images to this bundle with Add from Open…, or drag an "
                    "image's ⧉ tab onto this window. Then click Apply to View Bundle… again."))
            except Exception as e:
                print(f"[FunctionBundleDialog] could not open View Bundles: {e}")


    def _apply_steps_to_target_sw(self, mw, sw, steps: list[dict], before_step=None):
        """Run `steps` on one view. before_step(step_no, step), when given,
        returns ("run", step to run) or ("skip" / "stop", None) and is asked
        before each step (ADBE's stop for exclusion areas). Returns None when
        every step ran, else (choice, step_no) for the step it ended at."""
        halt = None

        # local logger
        def _fb(msg: str):
            m = f"[FunctionBundleDialog] {msg}"
            try:
                # main window logger if present
                if hasattr(mw, "_log"):
                    mw._log(m)
            except Exception:
                pass
            try:
                print(m, flush=True)
            except Exception:
                pass

        _fb(f"ENTER _apply_steps_to_target_sw: sw={repr(sw)}, steps={len(steps)}")

        errors = []
        total = len(steps)

        # busy cursor while running this set
        try:
            QApplication.setOverrideCursor(Qt.CursorShape.BusyCursor)
        except Exception:
            pass

        # start fresh
        self._progress_reset()

        for i, st in enumerate(steps, start=1):
            _activate_target_sw(mw, sw)

            label = self._step_label(st)
            self._progress_set_step(i, total, label)

            if not isinstance(st, dict) or not st.get("command_id"):
                _fb(f"  skip step[{i}]: invalid payload={repr(st)}")
                continue

            cid = st.get("command_id")
            if callable(before_step):
                choice, run_st = before_step(i, st)
                if choice != "run":
                    _fb(f"  HALT at step[{i}/{total}] cid={cid}: {choice} (ADBE stop)")
                    halt = (choice, i)
                    break
                st = run_st
                # Drawn areas hold every vertex of the drag: log their count.
                _pre = st.get("preset") if isinstance(st.get("preset"), dict) else {}
                if _pre.get("exclusion_polygons"):
                    _shown = dict(st, preset=dict(
                        _pre, exclusion_polygons=f"<{len(_pre['exclusion_polygons'])} area(s)>"))
                else:
                    _shown = st
            else:
                _shown = st
            if str(cid).lower().startswith("cosmic"):
                _fb(f"  >>> BEGIN CC step[{i}/{total}] cid={cid} payload={repr(_shown)}")
            else:
                _fb(f"  BEGIN step[{i}/{total}] cid={cid} payload={repr(_shown)}")

            _watch = None
            try:
                # Arm BEFORE the step runs — many tools apply synchronously
                # inside _handle_command_drop and emit `changed` before we'd
                # otherwise have a listener attached.
                _watch = self.arm_doc_change_watcher(sw, mw)

                mw._handle_command_drop(st, target_sw=sw)

                # Wait for this step's edit to land before moving on: a change
                # to the target, or a new view holding the result. Every drop
                # step applies before _handle_command_drop returns (checked
                # 2026-12-14), so this is a safety net. Known no-op cids skip it.
                _reason = self._wait_for_doc_change(mw, sw, str(cid), _watch)

                if str(cid).lower().startswith("cosmic"):
                    _fb(f"  <<< END   CC step[{i}/{total}] cid={cid} OK (waiter={_reason})")
                else:
                    _fb(f"  END   step[{i}/{total}] cid={cid} OK (waiter={_reason})")

                # Crop or Cosmic Clarity set to open a new view: the later
                # steps work on that result, not on the original.
                sw = view_after_step(mw, sw, _watch)

            except Exception as e:
                errors.append(str(e))
                if str(cid).lower().startswith("cosmic"):
                    _fb(f"  <<< END   CC step[{i}/{total}] cid={cid} ERROR: {e!r}")
                else:
                    _fb(f"  END   step[{i}/{total}] cid={cid} ERROR: {e!r}")
            finally:
                detach_step_watch(_watch)

            self._progress_set_step(i, total, label, done=i)
            self._pump_events(0)

        try:
            QApplication.restoreOverrideCursor()
        except Exception:
            pass

        if halt is not None:
            self._progress_reset()
        else:
            self.run_status.setText(self.tr("Done."))
            self.run_progress.setRange(0, 100)
            self.run_progress.setValue(100)

        if errors:
            _fb(f"EXIT with errors: {errors}")
            QMessageBox.warning(
                self,
                self.tr("Apply"),
                self.tr("Some steps failed:\n\n{0}").format("\n".join(errors)),
            )
        else:
            _fb("EXIT OK (no errors)")
        return halt


    def _compress_to_chip(self):
        i = self._current_index()
        if i < 0: return

        mw = _find_main_window(self)
        if not mw:
            QMessageBox.information(self, self.tr("Compress"), self.tr("Main window not available.")); return

        if self.ensure_chip(i, mw) is None:
            QMessageBox.information(self, self.tr("Compress"), self.tr("Shortcut canvas not available."))

    def ensure_chip(self, i: int, mw=None):
        """Show bundle i's chip on the workspace, made if it isn't there;
        returns the chip, or None when there is no workspace."""
        if not (0 <= i < len(self._bundles)):
            return None
        name = self._bundles[i].get("name", "Function Bundle")
        mw = mw or _find_main_window(self)
        if not mw:
            return None

        chip = self._chips.get(i)
        if chip is None or chip.parent() is None:
            chip = _spawn_function_chip_on_canvas(mw, self, name, bundle_key=f"fn-{i}")
            if chip is None:
                return None
            self._chips[i] = chip

        # Ensure chip knows which bundle it represents
        try:
            chip.set_bundle_index(i)
        except Exception:
            pass

        chip._title.setText(name)
        chip._sync_count()
        chip.show()
        chip.raise_()

        # keep the panel visible (matches View Bundle behavior)
        try:
            self._save_chip_layout()   # <── persist chip presence/pos
        except Exception:
            pass
        return chip

    def steps_for_index(self, idx: int) -> list[dict]:
        if 0 <= idx < len(self._bundles):
            return list(self._bundles[idx].get("steps") or [])
        return []

    def step_count_for_index(self, idx: int) -> int:
        if 0 <= idx < len(self._bundles):
            return len(self._bundles[idx].get("steps") or [])
        return 0


    def closeEvent(self, e: QCloseEvent):
        super().closeEvent(e)

# ---------- script / command entry point ----------


class FunctionBundleManager:
    """
    Simple QSettings-backed store for Function Bundles.

    This MUST use the same "functionbundles/v1" key that the dialog uses,
    so scripts and UI always see the same bundles.
    """
    SETTINGS_KEY = "functionbundles/v1"

    def __init__(self, app=None):
        # app is unused for now but kept for future (e.g. per-profile settings).
        self._settings = QSettings()

    # ---- low-level ----
    def _load_all(self) -> list[dict]:
        raw = self._settings.value(self.SETTINGS_KEY, "[]", type=str)
        try:
            bundles = json.loads(raw)
        except Exception:
            bundles = []

        if not isinstance(bundles, list):
            return []
        return [b for b in bundles if isinstance(b, dict)]

    # ---- public API ----
    def list_bundles(self) -> list[dict]:
        return self._load_all()

    def add_bundle(self, name: str, steps: list[dict]) -> str:
        """Append a new bundle, de-duplicating the display name. Returns the
        final name actually stored."""
        bundles = self._load_all()

        base = (name or "Function Bundle").strip() or "Function Bundle"
        existing = {(b.get("name") or "").strip().lower() for b in bundles}
        final = base
        i = 2
        while final.strip().lower() in existing:
            final = f"{base} ({i})"
            i += 1

        clean = []
        for st in steps or []:
            if isinstance(st, dict) and st.get("command_id"):
                entry = {"command_id": st["command_id"]}
                p = st.get("preset")
                entry["preset"] = dict(p) if isinstance(p, dict) else {}
                clean.append(entry)

        bundles.append({"name": final, "steps": clean})
        try:
            self._settings.setValue(self.SETTINGS_KEY, json.dumps(bundles, ensure_ascii=False))
            self._settings.sync()
        except Exception:
            pass
        return final

    def get_bundle(self, name: str) -> dict | None:
        if not name:
            return None
        want = name.strip().lower()
        for b in self._load_all():
            n = (b.get("name") or "").strip().lower()
            if n == want:
                return b
        return None


# Optional: cache a single instance per process
_bundle_mgr: FunctionBundleManager | None = None

def get_bundle_manager(app=None) -> FunctionBundleManager:
    """
    Return a process-wide FunctionBundleManager.

    Keeping a single instance avoids re-parsing JSON constantly,
    but still reads from QSettings each time you call list/get.
    """
    global _bundle_mgr
    if _bundle_mgr is None:
        _bundle_mgr = FunctionBundleManager(app)
    return _bundle_mgr

def add_function_bundle(name: str, steps: list[dict], parent=None) -> str:
    """Persist a new Function Bundle and refresh an open dialog so it won't
    clobber the new bundle on its next save. Returns the stored name."""
    mgr = get_bundle_manager()
    final = mgr.add_bundle(name, steps)

    global _dialog_singleton
    try:
        if _dialog_singleton is not None:
            _dialog_singleton.reload_from_settings_after_import()
    except Exception:
        pass
    return final

# ---------- script / command entry point ----------
def _normalize_steps_for_hcd(steps: list[Any]) -> list[Dict[str, Any]]:
    """
    Take whatever is stored in the bundle and normalize it into the
    drop-payload shape that MainWindow._handle_command_drop expects:

        {
            "command_id": "<cid>",
            "preset": { ...optional... },
            "on_base": bool,
            ... (other keys passed through as-is)
        }

    This keeps old bundles (with 'id' or 'cid' fields) working.
    """
    out: list[Dict[str, Any]] = []

    for st in steps or []:
        if not isinstance(st, dict):
            continue

        cid = (
            st.get("command_id")
            or st.get("cid")
            or st.get("id")
        )
        if not cid:
            continue

        payload: Dict[str, Any] = {
            "command_id": cid,
        }

        # Preserve preset if present
        if "preset" in st:
            payload["preset"] = st["preset"]

        # Preserve on_base if present
        if "on_base" in st:
            payload["on_base"] = bool(st.get("on_base"))

        # Keep label / description for logging / UI if you want
        if "label" in st:
            payload["label"] = st["label"]

        # Pass through any extra keys you want HCD to see
        for k, v in st.items():
            if k in payload:
                continue
            if k in ("command_id", "cid", "id"):
                continue
            payload[k] = v

        out.append(payload)

    return out



def run_function_bundle_command(ctx, preset: dict | None = None):
    """
    Entry point for CommandSpec(id="function_bundle").

    IMPORTANT:
    This is meant to behave EXACTLY like dropping a Function Bundle
    on a view in the UI. That means we DO NOT iterate steps via
    ctx.run_command; instead we synthesize a single payload with
    command_id='function_bundle' and let MainWindow._handle_command_drop
    do all the work.
    """
    preset = dict(preset or {})

    app = getattr(ctx, "app", None) or getattr(ctx, "main_window", lambda: None)()
    if app is None:
        raise RuntimeError("Function Bundle command requires a GUI main window / ctx.app")

    # --- resolve steps: saved bundle OR inline ---
    bundle_name = preset.get("bundle_name") or preset.get("name")
    steps: list[dict[str, Any]] = list(preset.get("steps") or [])
    inherit = bool(preset.get("inherit_target", True))

    # optional: targets='all_open' or [doc_ptrs], same as HCD branch supports
    targets = preset.get("targets", None)

    if bundle_name and not steps:
        # Use the same bundle store as the Function Bundles dialog
        mgr = get_bundle_manager(app)
        data = mgr.get_bundle(bundle_name)
        if not data:
            raise RuntimeError(f"Function Bundle '{bundle_name}' not found.")
        steps = list(data.get("steps") or [])

    steps = _normalize_steps_for_hcd(steps)

    if not steps:
        try:
            ctx.log("Function Bundle: no steps to run.")
        except Exception:
            pass
        return

    # --- build the same payload the UI uses for a bundle drop ---
    payload: Dict[str, Any] = {
        "command_id": "function_bundle",
        "steps": steps,
        "inherit_target": inherit,
    }
    if targets is not None:
        payload["targets"] = targets

    # If targets were specified, we mimic dropping on the background:
    #   _handle_command_drop(payload, target_sw=None)
    # so the HCD branch fans out to all_open / explicit ptr list.
    if targets is not None:
        target_sw = None
    else:
        # "Normal" script usage: run on the active view, exactly like
        # dragging the bundle chip onto that view.
        try:
            target_sw = ctx.active_subwindow()
        except Exception:
            target_sw = None

    if target_sw is None and targets is None:
        # No active view and no explicit targets – nothing to do.
        raise RuntimeError("Function Bundle: no active view and no explicit targets.")

    # --- delegate to main-window drop handler (single point of truth) ---
    print(
        f"[FunctionBundle] Script call → _handle_command_drop() "
        f"inherit_target={inherit}, targets={targets!r}, steps={len(steps)}",
        flush=True,
    )
    QApplication.processEvents()
    app._handle_command_drop(payload, target_sw=target_sw)
    QApplication.processEvents()


# ---------- singleton open helper ----------
_dialog_singleton: FunctionBundleDialog | None = None
def show_function_bundles(parent: QWidget | None,
                          focus_name: str | None = None,
                          *,
                          auto_spawn_only: bool = False):
    """
    Open (or focus) the Function Bundles dialog.

    If auto_spawn_only=True, ensure the dialog + chips exist,
    but do NOT show the dialog (for startup chip restore).
    """
    global _dialog_singleton
    if _dialog_singleton is None:
        _dialog_singleton = FunctionBundleDialog(parent)
        def _clear():
            global _dialog_singleton
            _dialog_singleton = None
        _dialog_singleton.destroyed.connect(_clear)

    if focus_name:
        i = function_bundle_index(_dialog_singleton, focus_name)
        if i >= 0:
            _dialog_singleton.list.setCurrentRow(i)

    if not auto_spawn_only:
        _dialog_singleton.show()
        _dialog_singleton.raise_()
        _dialog_singleton.activateWindow()
    return _dialog_singleton

def restore_function_bundle_chips(parent: QWidget | None):
    """
    Called at app startup: create the FunctionBundleDialog singleton,
    restore any saved chips onto the ShortcutCanvas, but keep the
    dialog itself hidden.
    """
    try:
        show_function_bundles(parent, auto_spawn_only=True)
    except Exception:
        pass

def export_function_bundles_payload() -> dict:
    """
    Export function bundle definitions + chip layout so they can be embedded
    into a shortcuts .sass file. This works even if the dialog isn't open.
    """
    s = QSettings()
    raw_bundles = s.value(FunctionBundleDialog.SETTINGS_KEY, "[]", type=str)
    raw_chips   = s.value(FunctionBundleDialog.CHIP_KEY, "[]", type=str)

    try:
        bundles = json.loads(raw_bundles)
    except Exception:
        bundles = []
    try:
        chips = json.loads(raw_chips)
    except Exception:
        chips = []

    if not isinstance(bundles, list):
        bundles = []
    if not isinstance(chips, list):
        chips = []

    # `bundles` contains full guts: name + steps (+ presets)
    # `chips` contains chip positions keyed by bundle index
    return {
        "bundles": bundles,
        "chips": chips,
    }

def import_function_bundles_payload(payload: dict, parent: QWidget | None, replace_existing: bool = False):
    """
    Apply imported bundle+chip payload from a .sass file.

    - If replace_existing=True, overwrite existing bundles/chips.
    - If False, append to existing bundles and offset chip indices accordingly.
    """
    if not isinstance(payload, dict):
        return

    new_bundles = payload.get("bundles") or []
    new_chips   = payload.get("chips") or []

    if not isinstance(new_bundles, list):
        new_bundles = []
    if not isinstance(new_chips, list):
        new_chips = []

    s = QSettings()

    if replace_existing:
        bundles = new_bundles
        chips   = new_chips
    else:
        raw_b = s.value(FunctionBundleDialog.SETTINGS_KEY, "[]", type=str)
        raw_c = s.value(FunctionBundleDialog.CHIP_KEY, "[]", type=str)
        try:
            old_bundles = json.loads(raw_b)
        except Exception:
            old_bundles = []
        try:
            old_chips = json.loads(raw_c)
        except Exception:
            old_chips = []

        if not isinstance(old_bundles, list):
            old_bundles = []
        if not isinstance(old_chips, list):
            old_chips = []

        offset = len(old_bundles)
        bundles = old_bundles + new_bundles

        chips = list(old_chips)
        for entry in new_chips:
            if not isinstance(entry, dict):
                continue
            try:
                idx = int(entry.get("index", -1))
            except Exception:
                continue
            if idx < 0:
                continue
            chips.append({
                "index": offset + idx,
                "x": entry.get("x"),
                "y": entry.get("y"),
            })

    try:
        s.setValue(FunctionBundleDialog.SETTINGS_KEY, json.dumps(bundles, ensure_ascii=False))
        s.setValue(FunctionBundleDialog.CHIP_KEY,     json.dumps(chips,    ensure_ascii=False))
        s.sync()
    except Exception:
        pass

    # Refresh any live dialog or, if none, spawn chips from settings
    from typing import cast
    global _dialog_singleton
    if _dialog_singleton is not None:
        try:
            cast(FunctionBundleDialog, _dialog_singleton).reload_from_settings_after_import()
        except Exception:
            pass
    else:
        try:
            restore_function_bundle_chips(parent)
        except Exception:
            pass
