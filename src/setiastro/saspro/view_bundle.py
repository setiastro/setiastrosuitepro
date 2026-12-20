#saspro/view_bundle.py
from __future__ import annotations
import json
import uuid
import os
from typing import Iterable, Optional
import sys
from PyQt6.QtCore import Qt, QSettings, QByteArray, QMimeData, QSize, QPoint, QEventLoop, QT_TRANSLATE_NOOP
from PyQt6.QtCore import QCoreApplication
from PyQt6.QtWidgets import (
    QDialog, QWidget, QHBoxLayout, QVBoxLayout, QListWidget, QListWidgetItem,QApplication,
    QPushButton, QSplitter, QLabel, QAbstractItemView, QDialogButtonBox,
    QCheckBox, QFrame, QSizePolicy, QMenu, QInputDialog, QFileDialog,
    QProgressBar
)
import traceback
from PyQt6.QtWidgets import QMessageBox as _QMB
from PyQt6.QtGui import QDrag, QCloseEvent, QCursor, QShortcut, QKeySequence
from setiastro.saspro.legacy.image_manager import load_image, save_image
from setiastro.saspro.dnd_mime import MIME_ASTROMETRY, MIME_CMD, MIME_VIEWSTATE
from setiastro.saspro.file_utils import is_appledouble
from setiastro.saspro.shortcut_registry import add_shortcut
from setiastro.saspro.doc_manager import ImageDocument
from setiastro.saspro.help_support import make_help_button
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

# ---------- helpers ----------
def _find_main_window(w: QWidget):
    p = w.parent()
    # the main window has either .doc_manager or .docman
    while p is not None and not (hasattr(p, "doc_manager") or hasattr(p, "docman")):
        p = p.parent()
    return p


def _resolve_doc_and_subwindow(mw, doc_ptr):
    # Try DocManager's canonical resolver first — handles proxies, ROI docs, uid, file_path
    dm = getattr(mw, "docman", None) or getattr(mw, "doc_manager", None)
    if dm is not None and hasattr(dm, "resolve_doc_from_drag"):
        doc = dm.resolve_doc_from_drag(doc_ptr=doc_ptr)
        if doc is not None:
            # Now find the subwindow for it
            try:
                for sw in mw.mdi.subWindowList():
                    vw = sw.widget()
                    d = getattr(vw, "document", None)
                    base = getattr(vw, "base_document", None) or d
                    underlying = getattr(d, "_doc", None) or getattr(d, "_document", None) or getattr(d, "_base", None)
                    if d is doc or base is doc or underlying is doc:
                        return doc, sw
            except Exception:
                pass
            return doc, None

    # Fallback: scan MDI directly
    try:
        for sw in mw.mdi.subWindowList():
            vw = sw.widget()
            d = getattr(vw, "document", None)
            if d is None:
                continue
            underlying = getattr(d, "_doc", None) or getattr(d, "_document", None) or getattr(d, "_base", None)
            if id(d) == int(doc_ptr) or (underlying is not None and id(underlying) == int(doc_ptr)):
                return d, sw
    except Exception:
        pass
    return None, None


# A bundle remembers its views by id() of the document, and Python gives a
# closed document's id() to the next object of its size: open another image
# after closing a bundled view and the bundle used to adopt it, so the next
# shortcut dropped on the bundle ran on an image nobody put there. Each bundle
# therefore also records, per pointer, the UID of the document it was added
# with ("doc_uids": {str(ptr): uid}), and a pointer only counts while that
# same document is behind it. UIDs are uuid4 per document, so a member from a
# previous session never matches either.

def _member_uid(doc, sw=None) -> str | None:
    """The UID a bundle member stands for: the view's base document when there
    is a view (its .document may be a _DocProxy, whose uid follows the active
    preview tab), else the document itself."""
    target = None
    if sw is not None:
        try:
            target = getattr(sw.widget(), "base_document", None)
        except Exception:
            target = None
    if target is None:
        target = doc
    try:
        u = getattr(target, "uid", None)
    except Exception:
        u = None
    return u if isinstance(u, str) and u else None


def resolve_bundle_member(mw, doc_uids, doc_ptr):
    """(doc, subwindow) for one view of a View Bundle, or (None, None) once the
    document it was added with is gone. `doc_uids` is the bundle's "doc_uids"
    map (or the bundle dict itself). A member recorded without a UID (a bundle
    saved by an older version) resolves by pointer alone, as before."""
    if isinstance(doc_uids, dict) and isinstance(doc_uids.get("doc_uids"), dict):
        doc_uids = doc_uids["doc_uids"]
    try:
        ptr = int(doc_ptr)
    except Exception:
        return None, None
    doc, sw = _resolve_doc_and_subwindow(mw, ptr)
    want = doc_uids.get(str(ptr)) if isinstance(doc_uids, dict) else None
    if want and doc is not None and _member_uid(doc, sw) != want:
        return None, None
    return doc, sw


def _unpack_cmd_safely(raw: bytes):
    """
    Lazy-import the real unpacker to avoid circular imports.
    Fallback to JSON if needed.
    """
    try:
        from setiastro.saspro.shortcuts import _unpack_cmd_payload as _unpack
    except Exception:
        _unpack = None

    if _unpack is not None:
        try:
            return _unpack(raw)
        except Exception:
            pass
    # Fallback: assume JSON
    try:
        return json.loads(raw.decode("utf-8"))
    except Exception:
        return None


def _pack_cmd_safely(payload: dict) -> bytes:
    """
    Lazy-import the real packer if available, otherwise JSON-encode.
    """
    try:
        from setiastro.saspro.shortcuts import _pack_cmd_payload as _PACK
    except Exception:
        _PACK = None

    if _PACK:
        data = _PACK(payload)
        return bytes(data) if not isinstance(data, (bytes, bytearray)) else data
    return json.dumps(payload).encode("utf-8")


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

def _unwrap_cmd_payload(p: dict) -> dict:
    """
    Some packers wrap as {'command_id': {actual_cmd_dict}, 'preset': {...}}.
    If we see that shape, return the inner dict.
    """
    if isinstance(p, dict):
        cmd = p.get("command_id")
        if isinstance(cmd, dict) and cmd.get("command_id"):
            return dict(cmd)  # copy to avoid aliasing
    return p

# ----------------------------- Bundle Chip -----------------------------
class BundleChip(QWidget):
    """
    A movable chip displayed on the ShortcutCanvas.

    Behaviors:
      - Left-drag: move inside the canvas
      - Ctrl+drag: start external DnD with MIME_CMD payload (command_id="bundle")
      - Drop a view (MIME_VIEWSTATE): add that view to this bundle
      - Drop a shortcut (MIME_CMD): apply that shortcut to all views in the bundle
      - Drop a Ctrl+dragged view tab (MIME_ASTROMETRY): copy its astrometric
        solution to all open views in the bundle
      - Double-click: re-open the View Bundle dialog (event is accepted so it won't propagate)

    Each chip is bound to ONE bundle via a persistent UUID.
    """
    def __init__(self, panel: "ViewBundleDialog", bundle_uuid: str, name: str,
                 steps: list | None = None, parent: QWidget | None = None):
        super().__init__(parent)
        self._panel = panel
        self._bundle_uuid = bundle_uuid
        self._name = name
        self._steps = steps or []

        self.setAcceptDrops(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setObjectName("BundleChip")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setMinimumSize(200, 56)
        self.setMaximumSize(280, 56)
        self.setCursor(Qt.CursorShape.OpenHandCursor)

        self.setStyleSheet("""
            QWidget#BundleChip {
                background: #523a1e;
                border: 1.5px solid #cc7020;
                border-radius: 10px;
            }
            QWidget#BundleChip:hover {
                background: #6a4a28;
                border: 1.5px solid #ee9040;
            }
            QLabel#chipIcon {
                color: #ffaa55;
                font-size: 18px;
                padding: 0 6px 0 10px;
            }
            QLabel#chipTitle {
                color: #fff0e0;
                font-weight: 700;
                font-size: 12px;
            }
            QLabel#chipSub {
                color: #c0a080;
                font-size: 10px;
            }
            QLabel#chipBadge {
                background: #aa5500;
                color: #ffffff;
                font-size: 9px;
                font-weight: 700;
                border-radius: 7px;
                padding: 1px 5px;
                min-width: 14px;
            }
        """)

        # Accent bar on the left edge (painted in paintEvent)
        self._accent_color = "#dd7722"

        outer = QHBoxLayout(self)
        outer.setContentsMargins(0, 0, 8, 0)
        outer.setSpacing(0)

        # Left accent strip (4px wide, painted; we fake it with a tiny QFrame)
        accent = QFrame(self)
        accent.setFixedWidth(4)
        accent.setStyleSheet("background: #dd7722; border-radius: 2px;")
        self._accent_color = "#dd7722"
        outer.addWidget(accent)

        # Icon
        icon_lbl = QLabel("⬡", self)   # bundle glyph
        icon_lbl.setObjectName("chipIcon")
        icon_lbl.setAlignment(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignCenter)
        outer.addWidget(icon_lbl)

        # Text column
        text_col = QVBoxLayout()
        text_col.setContentsMargins(0, 6, 0, 6)
        text_col.setSpacing(1)

        self._title = QLabel(self._name, self)
        self._title.setObjectName("chipTitle")
        self._title.setAlignment(Qt.AlignmentFlag.AlignVCenter)

        self._sub = QLabel(self.tr("Drop views or shortcuts here"), self)
        self._sub.setObjectName("chipSub")
        self._sub.setAlignment(Qt.AlignmentFlag.AlignVCenter)

        text_col.addWidget(self._title)
        text_col.addWidget(self._sub)
        outer.addLayout(text_col, 1)

        # Badge (view count)
        self._badge = QLabel("0", self)
        self._badge.setObjectName("chipBadge")
        self._badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._badge.setFixedSize(22, 16)
        outer.addWidget(self._badge)

        self.setToolTip(self.tr(
            "Drop a shortcut or Function Bundle here to run it on every image in this bundle. "
            "Drop an image's ⧉ tab here to add that image (Ctrl+drag the tab to copy its "
            "plate solution to the bundle's open images).\n"
            "Drag to move the chip, double-click to open View Bundles, right-click or Delete to remove the chip."))

        self._press_pos: QPoint | None = None
        self._moving = False
        self._grab_offset = None
        self._dragging = False

        self._update_badge()

    # --- data binding ---
    @property
    def bundle_uuid(self) -> str:
        return self._bundle_uuid

    def _update_badge(self):
        """Refresh the view-count badge from the live bundle data."""
        try:
            b = self._panel._get_bundle(self._bundle_uuid)
            if b:
                n_views = len(b.get("doc_ptrs",   []))
                n_files = len(b.get("file_paths", []))
                total   = n_views + n_files
                self._badge.setText(str(total))
                self._badge.setVisible(True)
                # Colour the badge: green when loaded, amber when files only, grey when empty
                if n_views > 0:
                    colour = "#aa4400"
                elif n_files > 0:
                    colour = "#886600"
                else:
                    colour = "#554433"
                self._badge.setStyleSheet(
                    f"background:{colour}; color:#fff; font-size:9px; font-weight:700;"
                    " border-radius:7px; padding:1px 5px; min-width:14px;"
                )
        except Exception:
            pass

    def sync_from_panel(self):
        b = self._panel._get_bundle(self._bundle_uuid)
        if b:
            self._name = b.get("name", "Bundle")
            self._title.setText(self._name)
        self._update_badge()

    # --- movement inside canvas / external DnD ---
    def mousePressEvent(self, ev):
        if ev.button() == Qt.MouseButton.LeftButton:
            self.setFocus(Qt.FocusReason.MouseFocusReason)  # ← focus for Delete key
            # store where in the chip the user grabbed (widget-local)
            self._grab_offset = ev.position()     # QPointF
            self._dragging = True
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            ev.accept()   # stop propagation to canvas
            return
        super().mousePressEvent(ev)

    def mouseMoveEvent(self, ev):
        if not (ev.buttons() & Qt.MouseButton.LeftButton) or not getattr(self, "_dragging", False):
            super().mouseMoveEvent(ev)
            return

        # Ctrl held → start external DnD once, not repeatedly
        if ev.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self._dragging = False
            self.setCursor(Qt.CursorShape.OpenHandCursor)
            self._start_external_drag()
            ev.accept()
            return

        # Anchor the chip to the cursor using GLOBAL coordinates
        parent = self.parentWidget()
        if not parent:
            return

        # where the cursor is globally, minus where we grabbed inside the chip
        global_top_left = ev.globalPosition() - getattr(self, "_grab_offset", ev.position())
        # convert that to the parent’s coordinate system
        top_left = parent.mapFromGlobal(global_top_left.toPoint())

        # clamp inside parent’s rect
        max_x = max(0, parent.width()  - self.width())
        max_y = max(0, parent.height() - self.height())
        x = min(max(0, top_left.x()), max_x)
        y = min(max(0, top_left.y()), max_y)

        self.move(x, y)
        ev.accept()   # don’t let the canvas also handle this drag

    def mouseReleaseEvent(self, ev):
        if ev.button() == Qt.MouseButton.LeftButton:
            self._dragging = False
            self.setCursor(Qt.CursorShape.OpenHandCursor)
            # persist chip positions when a drag finishes
            try:
                self._panel._save_chip_layout()
            except Exception:
                pass
            ev.accept()
            return
        super().mouseReleaseEvent(ev)


    def mouseDoubleClickEvent(self, ev):
        # reopen the panel and STOP propagation so canvas double-click doesn't fire
        try:
            self._panel.showNormal()
            self._panel.raise_()
            self._panel.activateWindow()
        except Exception:
            pass
        ev.accept()

    def contextMenuEvent(self, ev):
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

    def _move_to_icon_table(self):
        """Put this bundle in the Function Icon Table and take the chip off the
        workspace. The bundle itself is kept; Copy to Canvas brings the chip back."""
        name = self._name
        try:
            b = self._panel._get_bundle(self._bundle_uuid)
            if b:
                name = b.get("name") or name
        except Exception:
            pass
        from setiastro.saspro.icon_table import move_chip_to_icon_table
        if move_chip_to_icon_table(self, {"command_id": "bundle", "steps": [],
                                          "bundle_uuid": self._bundle_uuid, "name": name}):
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


    def _start_external_drag(self):
        # unchanged from your current version
        payload = {"command_id": "bundle", "steps": self._steps, "bundle_uuid": self._bundle_uuid,
                   "name": self._name}
        md = QMimeData()
        md.setData(MIME_CMD, QByteArray(_pack_cmd_safely(payload)))
        drag = QDrag(self)
        drag.setMimeData(md)
        drag.setHotSpot(QPoint(self.width() // 2, self.height() // 2))
        drag.exec(Qt.DropAction.CopyAction)

    # --- accept drops onto the chip ---
    def dragEnterEvent(self, e):
        md = e.mimeData()
        if (md.hasFormat(MIME_VIEWSTATE) or md.hasFormat(MIME_CMD)
                or md.hasFormat(MIME_ASTROMETRY) or self._has_bundle_files(md)):
            e.acceptProposedAction()
        else:
            e.ignore()

    def _has_bundle_files(self, md) -> bool:
        return _md_has_bundle_files(self._panel, md)

    def dropEvent(self, e):
        if drop_on_view_bundle(self._panel, self._bundle_uuid, e.mimeData(), self):
            e.acceptProposedAction()
        else:
            e.ignore()
        try:
            self._update_badge()
        except Exception:
            pass


# A view bundle's drops, shared by its chip on the workspace and its item in the
# Function Icon Table: both stand for the same bundle and take the same drops.
def view_bundle_accepts(panel, md) -> bool:
    return bool(md.hasFormat(MIME_VIEWSTATE) or md.hasFormat(MIME_CMD)
                or md.hasFormat(MIME_ASTROMETRY) or _md_has_bundle_files(panel, md))


def _md_has_bundle_files(panel, md) -> bool:
    """Files or folders dragged from Explorer/Finder that a drop adds:
    a folder, or a file with one of the bundle's image extensions."""
    if not md.hasUrls():
        return False
    try:
        exts = tuple(x.lower() for x in panel._file_exts())
    except Exception:
        return False
    for url in md.urls():
        p = url.toLocalFile()
        if p and (os.path.isdir(p) or p.lower().endswith(exts)):
            return True
    return False


def drop_on_view_bundle(panel, bundle_uuid, md, parent) -> bool:
    """Handle a drop on the bundle ``bundle_uuid``; True when it was used.
    parent: the widget a warning is shown over."""
    # Copy an astrometric solution to every open view in this bundle
    if md.hasFormat(MIME_ASTROMETRY):
        try:
            payload = json.loads(bytes(md.data(MIME_ASTROMETRY)).decode("utf-8"))
        except Exception:
            return True
        panel._apply_astrometry_to_bundle(payload, target_uuid=bundle_uuid)
        return True

    # Add a view to this bundle
    if md.hasFormat(MIME_VIEWSTATE):
        try:
            st = json.loads(bytes(md.data(MIME_VIEWSTATE)).decode("utf-8"))
            doc_ptr = int(st.get("doc_ptr", 0))
            if doc_ptr:
                panel._add_doc_ptrs_to_uuid(bundle_uuid, [doc_ptr])
                # if the panel is showing THIS bundle, refresh its list
                panel._refresh_docs_list_if_current_uuid(bundle_uuid)
        except Exception:
            pass
        return True

    if md.hasUrls():
        paths = []
        exts = tuple(x.lower() for x in panel._file_exts())
        for url in md.urls():
            p = url.toLocalFile()
            if not p:
                continue
            if os.path.isdir(p):
                for r, d, files in os.walk(p):
                    for f in files:
                        if f.lower().endswith(exts) and not is_appledouble(f):
                            paths.append(os.path.join(r, f))
            elif p.lower().endswith(exts):
                paths.append(p)
        if paths:
            panel._add_files_to_uuid(bundle_uuid, paths)
            return True

    # Apply a shortcut to all views in this bundle
    if md.hasFormat(MIME_CMD):
        try:
            payload = _unpack_cmd_safely(bytes(md.data(MIME_CMD)))
            if payload is None:
                raise ValueError("Unsupported shortcut payload format")
            panel._apply_payload_to_bundle(payload, target_uuid=bundle_uuid)
            return True
        except Exception as ex:
            _QMB.warning(parent, QCoreApplication.translate("BundleChip", "Apply to Bundle"),
                         QCoreApplication.translate(
                             "BundleChip", "Could not parse/execute shortcut:\n{0}").format(ex))
    return False


def spawn_bundle_chip_on_canvas(mw: QWidget, panel: "ViewBundleDialog",
                                bundle_uuid: str, name: str) -> BundleChip | None:
    canvas = _find_shortcut_canvas(mw)
    if not canvas:
        return None

    chip = BundleChip(panel, bundle_uuid, name, parent=canvas)
    chip.resize(190, 46)

    # Place near top-center, offset slightly so multiple chips don't stack
    existing_count = sum(1 for c in canvas.children()
                         if isinstance(c, BundleChip) and c.isVisible())
    x = max(0, (canvas.width() - chip.width()) // 2) + (existing_count * 24)
    y = 16 + (existing_count * 8)
    x = min(x, max(0, canvas.width()  - chip.width()))
    y = min(y, max(0, canvas.height() - chip.height()))
    chip.move(x, y)
    chip.show()
    chip.raise_()
    return chip


# ----------------------------- Select-Views Dialog -----------------------------
class SelectViewsDialog(QDialog):
    """Simple checkbox picker of all open views."""
    def __init__(self, parent: QWidget, choices: list[tuple[str, int]]):
        super().__init__(parent)
        self.setWindowTitle(self.tr("Add Views to Bundle"))
        self.setWindowFlag(Qt.WindowType.Window, True)
        import platform
        if platform.system() == "Darwin":
            self.setWindowFlag(Qt.WindowType.Tool, True)  
        self.setWindowModality(Qt.WindowModality.NonModal)
        self.setModal(False)
        #self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        self._boxes: list[QCheckBox] = []

        v = QVBoxLayout(self)
        v.addWidget(QLabel(self.tr("Choose views to add:")))
        v.setSpacing(6)

        # NEW: "Select all" checkbox
        self._select_all = QCheckBox(self.tr("Select all open views"))
        self._select_all.toggled.connect(self._on_select_all_toggled)
        v.addWidget(self._select_all)

        box = QVBoxLayout()
        cont = QWidget(); cont.setLayout(box)
        cont.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.MinimumExpanding)

        for title, ptr in choices:
            cb = QCheckBox(f"{title}")
            cb.setProperty("doc_ptr", int(ptr))
            box.addWidget(cb)
            self._boxes.append(cb)

        box.addStretch(1)
        frame = QFrame(); frame.setLayout(box)
        v.addWidget(frame, 1)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        v.addWidget(buttons)

    # NEW: handler for the "Select all" checkbox
    def _on_select_all_toggled(self, checked: bool):
        for cb in self._boxes:
            cb.setChecked(checked)

    def selected_ptrs(self) -> list[int]:
        """Return list of doc_ptrs for checked boxes."""
        return [int(cb.property("doc_ptr")) for cb in self._boxes if cb.isChecked()]



class _HeadlessView:
    def __init__(self, doc, mw):
        self.document = doc
        self._mw = mw

    def apply_command(self, command_id: str, preset: dict | None = None):
        # Best-effort fallback if someone calls this directly.
        preset = preset or {}
        apply_to_view = getattr(self._mw, "apply_command_to_view", None)
        if callable(apply_to_view):
            return apply_to_view(self, command_id, preset)
        # If nothing else exists, just no-op (don’t raise a user-facing error).
        return None

class _FakeSubWindow:
    """Headless stand-in that gives _handle_command_drop a .widget() with .document."""
    def __init__(self, view):
        self._view = view
    def widget(self):
        return self._view
    def windowTitle(self):
        # Try to mirror what a real subwindow title would show
        try:
            doc = getattr(self._view, "document", None)
            if doc:
                name = getattr(doc, "display_name", None)
                if callable(name):
                    return name()
                # common fallback attribute(s)
                return getattr(doc, "name", None) or getattr(doc, "filename", None) or "view"
        except Exception:
            pass
        return "view"


def _apply_one_shortcut_to_doc(mw, doc, payload: dict):
    if not isinstance(payload, dict):
        raise RuntimeError("Invalid shortcut payload")

    cid = payload.get("command_id")
    if isinstance(cid, dict):
        payload = cid
        cid = payload.get("command_id")
    if not isinstance(cid, str) or not cid:
        raise RuntimeError("Invalid command id")
    if cid == "bundle":
        return  # ignore nested bundles

    view = _HeadlessView(doc, mw)

    # 1) Primary: same as canvas → ShortcutManager path
    handle = getattr(mw, "_handle_command_drop", None)
    if callable(handle):
        # Pass a fake subwindow whose widget() returns our headless view
        fake_sw = _FakeSubWindow(view)
        # Tell the main window nobody is watching: failures must come back
        # as exceptions so this run can count them and skip the save,
        # instead of becoming one modal box per item in the bundle.
        _mark = getattr(mw, "_headless_command_run", None)
        if callable(_mark):
            with _mark():
                handle(payload, target_sw=fake_sw)
        else:
            handle(payload, target_sw=fake_sw)
        return

    # 2) Secondary: explicit apply-to-view hook
    apply_to_view = getattr(mw, "apply_command_to_view", None)
    if callable(apply_to_view):
        apply_to_view(view, cid, payload.get("preset") or {})
        return

    # 3) Last-resort: let the shim try a no-op-safe apply_command
    view.apply_command(cid, payload.get("preset") or {})



class _BundleProgress(QDialog):
    """Live progress for a bundle run, with a working Cancel.

    Modeless on purpose. The run itself is synchronous on the GUI thread --
    it has to be, because it calls straight into _handle_command_drop, which
    touches widgets and can open dialogs of its own, none of which is safe
    off the main thread. So responsiveness comes from pumping the event loop
    between items rather than from a worker, and this window is what that
    pumping has to show for itself.

    Cancel takes effect at the next item boundary: a fetch or a blind solve
    already in flight is not interruptible, so the honest thing is to say
    "finishing this one" rather than pretend the button stopped it.
    """

    def __init__(self, parent, title: str, total: int):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setWindowFlag(Qt.WindowType.Window, True)
        self.setWindowModality(Qt.WindowModality.NonModal)
        self.setModal(False)
        self.cancelled = False
        self._total = max(1, int(total))
        self._done = 0

        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 12, 14, 12)
        lay.setSpacing(8)

        self._lbl_item = QLabel(self.tr("Starting…"))
        self._lbl_item.setWordWrap(True)
        lay.addWidget(self._lbl_item)

        self._bar = QProgressBar()
        self._bar.setRange(0, self._total)
        self._bar.setValue(0)
        self._bar.setFormat("%v / %m")
        lay.addWidget(self._bar)

        self._lbl_sub = QLabel("")
        self._lbl_sub.setStyleSheet("color:#888; font-size:11px;")
        self._lbl_sub.setWordWrap(True)
        lay.addWidget(self._lbl_sub)

        self._lbl_tally = QLabel("")
        self._lbl_tally.setStyleSheet("color:#888; font-size:11px;")
        lay.addWidget(self._lbl_tally)

        row = QHBoxLayout()
        row.addStretch(1)
        self._btn_cancel = QPushButton(self.tr("Cancel"))
        self._btn_cancel.clicked.connect(self._on_cancel)
        row.addWidget(self._btn_cancel)
        lay.addLayout(row)

        self.resize(460, 170)

    # -- driving it ------------------------------------------------------
    def begin_item(self, label: str):
        self._lbl_item.setText(label)
        self._lbl_sub.setText("")
        self.pump()

    def sub(self, text: str):
        """Phase within one item: loading, applying, saving."""
        self._lbl_sub.setText(str(text))
        self.pump()

    def end_item(self, ok_count: int, fail_count: int):
        self._done += 1
        self._bar.setValue(min(self._done, self._total))
        bits = []
        if ok_count:
            bits.append(self.tr("{0} done").format(ok_count))
        if fail_count:
            bits.append(self.tr("{0} failed").format(fail_count))
        self._lbl_tally.setText("  ·  ".join(bits))
        self.pump()

    def pump(self):
        # 0 ms: repaint and deliver the Cancel click without inviting the
        # user to start something else mid-run.
        QApplication.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 0)

    def _on_cancel(self):
        self.cancelled = True
        self._btn_cancel.setEnabled(False)
        self._lbl_sub.setText(
            self.tr("Cancelling — finishing the current item first…"))
        self.pump()

    def closeEvent(self, e):
        # Closing the window means the same thing as pressing Cancel.
        self.cancelled = True
        super().closeEvent(e)

    def finish(self):
        try:
            self.close()
            self.deleteLater()
        except Exception:
            pass


# ----------------------------- ViewBundleDialog -----------------------------
class ViewBundleDialog(QDialog):
    """
    Pure 'bundle of views' manager.
      • Create many bundles (each with a persistent UUID)
      • Drag a view (from ⧉ tab) → add to bundle
      • Add from list of open views
      • Drop a shortcut (MIME_CMD) onto the bundle/panel/chip → apply to all views in THAT bundle
      • Ctrl+drag a view tab (MIME_ASTROMETRY) onto the panel/chip → copy its WCS to the bundle's open views
      • Compress → spawns a small Chip on the ShortcutCanvas that keeps accepting DnD
      • Multiple chips at once (one per bundle)
    """
    SETTINGS_KEY = "viewbundles/v3"  # bumped for uuid
    CHIP_KEY     = "viewbundles/chips_v1"  # ← new: chip layout    

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._main_window = parent
        _pin_on_top_mac(self)
        self.setWindowTitle(self.tr("View Bundles"))
        self.setWindowFlag(Qt.WindowType.Window, True)
        import platform
        if platform.system() == "Darwin":
            self.setWindowFlag(Qt.WindowType.Tool, True)  
        self.setWindowModality(Qt.WindowModality.NonModal)
        self.setModal(False)
        self.resize(900, 540)
        self.setAcceptDrops(True)

        self._settings = QSettings()
        self._bundles = self._load_all()  # [{"uuid":str, "name":str, "doc_ptrs":[int,...]}]
        if not self._bundles:
            self._bundles = [{"uuid": self._new_uuid(), "name": "Bundle 1", "doc_ptrs": []}]

        # UI
        self.list = QListWidget()
        self.list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        # rename UX
        self.list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.list.customContextMenuRequested.connect(self._bundles_context_menu)
        self.list.itemDoubleClicked.connect(lambda _it: self._rename_bundle())
        add_shortcut(self.list, "F2", self._rename_bundle,
                     label=QT_TRANSLATE_NOOP("CheatSheet", "Rename the selected bundle"),
                     context=QT_TRANSLATE_NOOP("CheatSheet", "View Bundles"))


        self.docs = QListWidget()
        self.docs.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        # Context menu + double-click niceties on the bundle's treebox/list
        self.docs.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.docs.customContextMenuRequested.connect(self._docs_context_menu)
        self.docs.itemDoubleClicked.connect(self._docs_item_activated)
        self.btn_new = QPushButton(self.tr("New Bundle"))
        self.btn_dup = QPushButton(self.tr("Duplicate"))
        self.btn_del = QPushButton(self.tr("Delete"))
        self.btn_clear = QPushButton(self.tr("Clear Views"))
        self.btn_remove_sel = QPushButton(self.tr("Remove Selected"))
        self.btn_add_from_open = QPushButton(self.tr("Add from Open…"))
        self.btn_add_files = QPushButton(self.tr("Add Files…"))
        self.btn_add_dir   = QPushButton(self.tr("Add Directory (Recursive)…"))        
        self.btn_compress = QPushButton(self.tr("Compress to Chip"))
        self.drop_hint = QLabel(self.tr("Drag an image's ⧉ tab or image files here to add them • "
                                        "Drop a shortcut or Function Bundle here to run it on "
                                        "everything in the selected bundle"))
        self.drop_hint.setWordWrap(True)
        self.drop_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.drop_hint.setStyleSheet("color:#aaa; padding:6px; border:1px dashed #666; border-radius:6px;")

        self.list.setToolTip(self.tr(
            "Your View Bundles. Click one to see what it holds. Double-click or press F2 to "
            "rename it; right-click to rename, duplicate or delete."))
        self.docs.setToolTip(self.tr(
            "Open images (views) and files in the selected bundle. Double-click a view to "
            "bring its window forward, or a file to open it; right-click for the same."))
        self.btn_new.setToolTip(self.tr("Add an empty bundle, then add images or files to it."))
        self.btn_dup.setToolTip(self.tr(
            "Copy the selected bundle's open images into a new bundle. Its files are not copied."))
        self.btn_del.setToolTip(self.tr(
            "Delete the selected bundle and its chip. The images and files themselves are not touched."))
        self.btn_clear.setToolTip(self.tr(
            "Empty the selected bundle. Nothing is closed and no file is deleted."))
        self.btn_remove_sel.setToolTip(self.tr(
            "Take the selected rows out of the bundle. Nothing is closed and no file is deleted."))
        self.btn_add_from_open.setToolTip(self.tr(
            "Tick open images to add to this bundle. You can also drag an image's ⧉ tab "
            "onto this window."))
        self.btn_add_files.setToolTip(self.tr(
            "Add image files from disk without opening them. A shortcut run on the bundle "
            "processes each file and saves the result over the original."))
        self.btn_add_dir.setToolTip(self.tr(
            "Add every supported image in a folder and its subfolders. As with Add Files, "
            "results are saved over the originals."))
        self.btn_compress.setToolTip(self.tr(
            "Put this bundle on the canvas as a small chip. Drop shortcuts or image tabs on "
            "the chip; double-click it to come back here."))
        self.drop_hint.setToolTip(self.tr(
            "Ctrl+drag an image's ⧉ tab here to copy its plate solution (WCS) to every open "
            "image in the bundle."))

        left = QVBoxLayout()
        left.addWidget(QLabel(self.tr("Bundles")))
        left.addWidget(self.list, 1)
        row = QHBoxLayout()
        row.addWidget(self.btn_new); row.addWidget(self.btn_dup); row.addWidget(self.btn_del)
        row.addStretch(1)
        left.addLayout(row)
        # Grip + help: their own row at the bottom of the left column
        from setiastro.saspro.shortcuts import ShortcutGrip
        grip_row = QHBoxLayout()
        grip_row.setContentsMargins(0, 0, 0, 0)
        grip_row.addWidget(ShortcutGrip("view_bundles", self))
        grip_row.addStretch(1)
        grip_row.addWidget(make_help_button("view_bundles", self))
        left.addLayout(grip_row)

        right = QVBoxLayout()
        right.addWidget(QLabel(self.tr("Views in Selected Bundle")))
        right.addWidget(self.docs, 1)

        rrow = QHBoxLayout()
        rrow.addWidget(self.btn_add_from_open)
        rrow.addStretch(1)
        rrow.addWidget(self.btn_remove_sel)
        rrow.addWidget(self.btn_clear)
        right.addLayout(rrow)
        rrow2 = QHBoxLayout()
        rrow2.addWidget(self.btn_add_files)
        rrow2.addWidget(self.btn_add_dir)
        right.addLayout(rrow2)        
        right.addWidget(self.drop_hint)
        right.addWidget(self.btn_compress)

        split = QSplitter()
        wl = QWidget(); wl.setLayout(left)
        wr = QWidget(); wr.setLayout(right)
        split.addWidget(wl); split.addWidget(wr)
        split.setStretchFactor(0, 0)
        split.setStretchFactor(1, 1)

        root = QHBoxLayout(self)
        root.addWidget(split)

        # wiring
        self.btn_new.clicked.connect(self._new_bundle)
        self.btn_dup.clicked.connect(self._dup_bundle)
        self.btn_del.clicked.connect(self._del_bundle)
        self.btn_clear.clicked.connect(self._clear_bundle)
        self.btn_remove_sel.clicked.connect(self._remove_selected)
        self.btn_add_from_open.clicked.connect(self._add_from_open_picker)
        self.btn_compress.clicked.connect(self._compress_to_chip)
        self.list.currentRowChanged.connect(lambda _i: self._refresh_docs_list())
        self.btn_add_files.clicked.connect(self._add_files_into_bundle)
        self.btn_add_dir.clicked.connect(self._add_directory_into_bundle)
        # populate
        self._refresh_bundle_list()
        if self.list.count():
            self.list.setCurrentRow(0)

        # chips by uuid
        self._chips: dict[str, BundleChip] = {}  # uuid -> chip widget

        try:
            self._restore_chips_from_settings()
        except Exception:
            pass
        
    def _find_mw(self):
        mw = _find_main_window(self)
        if mw is None:
            mw = getattr(self, "_main_window", None)
        return mw
    
    def _save_chip_layout(self):
        """
        Persist current bundle chips and their positions so they reappear
        on the ShortcutCanvas next time SASpro is opened.
        """
        try:
            data = []
            for uuid, chip in list(self._chips.items()):
                if chip is None or chip.parent() is None:
                    continue
                pos = chip.pos()
                data.append({
                    "uuid": str(uuid),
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
        mw = self._find_mw()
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
                u = str(entry.get("uuid", "")).strip()
            except Exception:
                continue
            if not u:
                continue

            # must still exist as a bundle
            b = self._get_bundle(u)
            if not b:
                continue

            name = b.get("name", "Bundle")
            chip = spawn_bundle_chip_on_canvas(mw, self, u, name)
            if chip is None:
                continue

            x = entry.get("x")
            y = entry.get("y")
            if isinstance(x, int) and isinstance(y, int):
                chip.move(x, y)

            self._chips[u] = chip

    def _remove_chip_widget(self, chip: BundleChip):
        """
        Remove a chip from the canvas and our uuid→chip registry,
        without deleting the underlying bundle.
        """
        # drop from the mapping
        for u, ch in list(self._chips.items()):
            if ch is chip:
                self._chips.pop(u, None)
                break

        try:
            chip.setParent(None)
            chip.deleteLater()
        except Exception:
            pass

        self._save_chip_layout()


    # ---------- persistence ----------
    @staticmethod
    def _new_uuid() -> str:
        return str(uuid.uuid4())

    def _ensure_uuid(self, b: dict):
        if "uuid" not in b or not b["uuid"]:
            b["uuid"] = self._new_uuid()

    def _load_all(self):
        raw = self._settings.value(self.SETTINGS_KEY, "[]", type=str)
        try:
            data = json.loads(raw)
            if isinstance(data, list):
                out = []
                for b in data:
                    if not isinstance(b, dict): 
                        continue
                    nm = (b.get("name") or "Bundle").strip()
                    ptrs = [int(x) for x in (b.get("doc_ptrs") or []) if isinstance(x, (int, str))]
                    fps  = [str(p) for p in (b.get("file_paths") or []) if isinstance(p, (str,))]
                    u = b.get("uuid") or self._new_uuid()
                    raw_uids = b.get("doc_uids") if isinstance(b.get("doc_uids"), dict) else {}
                    uids = {str(p): str(raw_uids[str(p)]) for p in ptrs if raw_uids.get(str(p))}
                    out.append({"uuid": u, "name": nm, "doc_ptrs": ptrs, "file_paths": fps,
                                "doc_uids": uids})
                return out
        except Exception:
            pass
        return []

    def _save_all(self):
        try:
            # ensure keys exist
            for b in self._bundles:
                b.setdefault("doc_ptrs", [])
                b.setdefault("file_paths", [])
            self._settings.setValue(self.SETTINGS_KEY, json.dumps(self._bundles, ensure_ascii=False))
        except Exception:
            pass

    def _file_exts(self):
        return (".fits", ".fit", ".fts", ".fits.gz", ".fit.gz", ".fz", ".xisf", ".tif", ".tiff", ".png", ".jpg", ".jpeg")

    def _add_files_into_bundle(self):
        u = self._current_uuid()
        if not u:
            return
        last_dir = QSettings().value("last_opened_folder", "", type=str)
        files, _ = QFileDialog.getOpenFileNames(
            self, self.tr("Select Files for Bundle"), last_dir,
            "Images (*.fits *.fit *.fts *.fits.gz *.fit.gz *.fz *.xisf *.tif *.tiff *.png *.jpg *.jpeg)"
        )
        if not files:
            return
        QSettings().setValue("last_opened_folder", os.path.dirname(files[0]))
        # Dedup in bundle
        self._add_files_to_uuid(u, files)

    def _add_directory_into_bundle(self):
        u = self._current_uuid()
        if not u:
            return
        last_dir = QSettings().value("last_opened_folder", "", type=str)
        directory = QFileDialog.getExistingDirectory(self, self.tr("Select Directory for Bundle"), last_dir)
        if not directory:
            return
        QSettings().setValue("last_opened_folder", directory)
        exts = tuple(x.lower() for x in self._file_exts())
        found = []
        for root, dirs, files in os.walk(directory):
            for f in files:
                if f.lower().endswith(exts) and not is_appledouble(f):
                    found.append(os.path.join(root, f))
        if not found:
            choice = ask_action(self, self.tr("Add Directory"), self.tr(
                "No supported image files were found in that folder or its subfolders. "
                "Supported types: FITS, XISF, TIFF, PNG and JPEG."), [
                Action("again", self.tr("Choose Another Folder…"), "recommended",
                       self.tr("Opens the folder picker again.")),
            ], icon="info")
            if choice == "again":
                self._add_directory_into_bundle()
            return
        self._add_files_to_uuid(u, found)


    # ---------- bundle lookups / edits ----------
    def _current_index(self) -> int:
        i = self.list.currentRow()
        if i < 0 or i >= len(self._bundles): return -1
        return i

    def _current_bundle(self) -> Optional[dict]:
        i = self._current_index()
        return None if i < 0 else self._bundles[i]

    def _current_uuid(self) -> Optional[str]:
        b = self._current_bundle()
        return None if not b else b.get("uuid")

    def _get_bundle(self, bundle_uuid: str) -> Optional[dict]:
        for b in self._bundles:
            if b.get("uuid") == bundle_uuid:
                # normalize keys
                b.setdefault("doc_ptrs", [])
                b.setdefault("file_paths", [])
                return b
        return None

    def _rename_current_in_list(self, new_name: str):
        i = self._current_index()
        if i < 0: return
        old_name = str(self._bundles[i].get("name") or "").strip()
        self._bundles[i]["name"] = (new_name or "Bundle").strip()
        self._save_all()
        self._refresh_bundle_list()
        self.list.setCurrentRow(i)
        # sync chip title if exists
        u = self._bundles[i]["uuid"]
        if u in self._chips:
            self._chips[u].sync_from_panel()
        # and its Function Icon Table items that still carry the old name
        try:
            table = getattr(self._find_mw(), "_icon_table", None)
            if table is not None:
                table.rename_view_bundle(u, old_name, self._bundles[i]["name"])
        except Exception:
            pass

    def current_bundle_doc_ptrs(self) -> list[int]:
        b = self._current_bundle()
        return [] if not b else list(b.get("doc_ptrs", []))

    def _set_bundle_ptrs_by_uuid(self, bundle_uuid: str, ptrs: Iterable[int]):
        b = self._get_bundle(bundle_uuid)
        if not b:
            return
        uniq = []
        seen = set()
        for p in ptrs:
            p = int(p)
            if p not in seen:
                seen.add(p); uniq.append(p)
        b["doc_ptrs"] = uniq
        uids = b.get("doc_uids") if isinstance(b.get("doc_uids"), dict) else {}
        b["doc_uids"] = {str(p): uids[str(p)] for p in uniq if uids.get(str(p))}
        self._save_all()
        # update chip title/count if needed
        if bundle_uuid in self._chips:
            self._chips[bundle_uuid].sync_from_panel()
        # refresh docs if this bundle is selected
        self._refresh_docs_list_if_current_uuid(bundle_uuid)

    def _add_doc_ptrs_to_uuid(self, bundle_uuid: str, ptrs: Iterable[int]):
        b = self._get_bundle(bundle_uuid)
        if not b:
            return
        ptrs = [int(p) for p in ptrs]
        # Every caller hands over pointers of views that are open right now (a
        # drop or the Add-from-Open picker), so this is the moment to record
        # which document each one is. Re-adding a pointer re-records it.
        uids = b.get("doc_uids") if isinstance(b.get("doc_uids"), dict) else {}
        mw = self._find_mw()
        for p in ptrs:
            u = None
            if mw is not None:
                try:
                    u = _member_uid(*_resolve_doc_and_subwindow(mw, p))
                except Exception:
                    u = None
            if u:
                uids[str(p)] = u
            else:
                uids.pop(str(p), None)
        b["doc_uids"] = uids
        cur = list(b.get("doc_ptrs", []))
        self._set_bundle_ptrs_by_uuid(bundle_uuid, cur + ptrs)

    def _set_current_bundle_ptrs(self, ptrs: Iterable[int]):
        u = self._current_uuid()
        if not u: return
        self._set_bundle_ptrs_by_uuid(u, ptrs)

    def _set_bundle_files_by_uuid(self, bundle_uuid: str, paths: Iterable[str]):
        b = self._get_bundle(bundle_uuid)
        if not b:
            return
        uniq = []
        seen = set()
        for p in paths:
            p = str(p)
            if p not in seen:
                seen.add(p); uniq.append(p)
        b["file_paths"] = uniq
        self._save_all()
        if bundle_uuid in self._chips:
            self._chips[bundle_uuid].sync_from_panel()
        self._refresh_docs_list_if_current_uuid(bundle_uuid)

    def _add_files_to_uuid(self, bundle_uuid: str, paths: Iterable[str]):
        b = self._get_bundle(bundle_uuid)
        if not b:
            return
        cur = list(b.get("file_paths", []))
        merged = cur + [str(p) for p in paths]
        self._set_bundle_files_by_uuid(bundle_uuid, merged)

    def current_bundle_file_paths(self) -> list[str]:
        b = self._current_bundle()
        if not b: return []
        return list(b.get("file_paths", []))

    # ---------- UI refresh ----------
    def _refresh_bundle_list(self):
        self.list.clear()
        for b in self._bundles:
            it = QListWidgetItem(b.get("name", "Bundle"))
            self.list.addItem(it)
        # keep selection reasonable
        if self.list.count() and self.list.currentRow() < 0:
            self.list.setCurrentRow(0)

    # ---------- rename helpers ----------
    def _rename_bundle(self):
        i = self._current_index()
        if i < 0:
            return
        cur = self._bundles[i]
        new_name, ok = QInputDialog.getText(self, self.tr("Rename Bundle"),
                                            self.tr("New name:"), text=cur.get("name","Bundle"))
        if not ok:
            return
        self._rename_current_in_list(new_name)

    def _bundles_context_menu(self, pos):
        if self.list.count() == 0:
            return
        # focus the item under cursor (so rename/dup/delete applies to it)
        it = self.list.itemAt(pos)
        if it:
            self.list.setCurrentItem(it)

        m = QMenu(self)
        act_ren = m.addAction(self.tr("Rename…"))
        act_dup = m.addAction(self.tr("Duplicate"))
        act_del = m.addAction(self.tr("Delete"))
        chosen = m.exec(self.list.mapToGlobal(pos))
        if chosen is act_ren:
            self._rename_bundle()
        elif chosen is act_dup:
            self._dup_bundle()
        elif chosen is act_del:
            self._del_bundle()

    def _refresh_docs_list_if_current_uuid(self, bundle_uuid: str):
        if bundle_uuid and bundle_uuid == self._current_uuid():
            self._refresh_docs_list()

    def _refresh_docs_list(self):
        self.docs.clear()
        mw = _find_main_window(self)

        # --- views ---
        cur = self._current_bundle()
        for p in self.current_bundle_doc_ptrs():
            title = self.tr("(unresolved) [{0}]").format(p)
            if mw is not None:
                d, sw = resolve_bundle_member(mw, cur, p)
                if d is not None:
                    title = sw.windowTitle() if sw else (getattr(d, "display_name", lambda: "Untitled")())
            it = QListWidgetItem(self.tr("[view] {0}").format(title))
            it.setData(Qt.ItemDataRole.UserRole, int(p))
            it.setData(Qt.ItemDataRole.UserRole + 1, "view")
            self.docs.addItem(it)
        # --- files ---
        for path in self.current_bundle_file_paths():
            it = QListWidgetItem(self.tr("[file] {0}").format(path))
            it.setData(Qt.ItemDataRole.UserRole, path)
            it.setData(Qt.ItemDataRole.UserRole + 1, "file")
            self.docs.addItem(it)

    # ---------- list niceties: context menu + double-click ----------
    def _docs_item_kind_and_value(self, it):
        """Return ('view'|'file', value) from a QListWidgetItem."""
        if not it:
            return None, None
        kind = it.data(Qt.ItemDataRole.UserRole + 1)
        val  = it.data(Qt.ItemDataRole.UserRole)
        return kind, val

    def _docs_item_activated(self, it):
        """Double-click action: open file, or focus view."""
        kind, val = self._docs_item_kind_and_value(it)
        if kind == "file":
            self._open_file_in_new_view(str(val))
        elif kind == "view":
            self._focus_view_ptr(int(val))

    def _docs_context_menu(self, pos):
        if self.docs.count() == 0:
            return
        # Focus the item under the cursor so actions apply sensibly
        it = self.docs.itemAt(pos)
        if it:
            it.setSelected(True)

        # Gather selection breakdown
        sel = [self.docs.item(i) for i in range(self.docs.count()) if self.docs.item(i).isSelected()]
        file_items = [s for s in sel if self._docs_item_kind_and_value(s)[0] == "file"]
        view_items = [s for s in sel if self._docs_item_kind_and_value(s)[0] == "view"]
        if not file_items and not view_items:
            return

        m = QMenu(self)
        act_open_files = act_focus_views = None
        if file_items:
            lab = self.tr("Open in New View") if len(file_items) == 1 else self.tr("Open {0} Files in New Views").format(len(file_items))
            act_open_files = m.addAction(lab)
        if view_items:
            labv = self.tr("Focus View") if len(view_items) == 1 else self.tr("Focus {0} Views").format(len(view_items))
            act_focus_views = m.addAction(labv)

        chosen = m.exec(self.docs.mapToGlobal(pos))
        if chosen is act_open_files:
            for itf in file_items:
                _, path = self._docs_item_kind_and_value(itf)
                self._open_file_in_new_view(str(path))
        elif chosen is act_focus_views:
            for itv in view_items:
                _, ptr = self._docs_item_kind_and_value(itv)
                self._focus_view_ptr(int(ptr))

    def _focus_view_ptr(self, doc_ptr: int):
        mw = self._find_mw()
        if mw is None:
            return
        doc, sw = resolve_bundle_member(mw, self._current_bundle(), doc_ptr)
        if sw is None:
            return
        try:
            if hasattr(mw, "mdi") and mw.mdi.activeSubWindow() is not sw:
                mw.mdi.setActiveSubWindow(sw)
            w = getattr(sw, "widget", lambda: None)()
            if w:
                w.setFocus(Qt.FocusReason.ActiveWindowFocusReason)
            QApplication.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 50)
        except Exception:
            pass

    def _open_file_in_new_view(self, path: str):
        """Open a bundle-listed file into a brand-new view (no save/overwrite)."""
        mw = self._find_mw()
        if mw is None:
            _QMB.information(self, self.tr("Open"), self.tr("Main window not available."))
            return
        try:
            sw = None
            opened_doc = None
            # Prefer docman API if present
            if hasattr(mw, "docman") and hasattr(mw.docman, "open_path"):
                opened_doc = mw.docman.open_path(path)
                QApplication.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 120)
                if opened_doc is not None and hasattr(mw, "_find_doc_by_id"):
                    _doc, sw = mw._find_doc_by_id(id(opened_doc))
            # Fallback to legacy open hook
            if sw is None:
                if hasattr(mw, "_open_image"):
                    mw._open_image(path)
                else:
                    raise RuntimeError("No file-open method found on main window")
                QApplication.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 120)
                # best-effort: find by title tail match
                bn = os.path.basename(path)
                for cand in getattr(mw.mdi, "subWindowList", lambda: [])():
                    if bn in cand.windowTitle():
                        sw = cand
                        break
            # Focus the new subwindow
            if sw is not None:
                if hasattr(mw, "mdi") and mw.mdi.activeSubWindow() is not sw:
                    mw.mdi.setActiveSubWindow(sw)
                w = getattr(sw, "widget", lambda: None)()
                if w:
                    w.setFocus(Qt.FocusReason.ActiveWindowFocusReason)
                QApplication.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 50)
        except Exception as e:
            _QMB.warning(self, self.tr("Open"), self.tr("Could not open:\n{0}\n\n{1}").format(path, e))

    # ---------- left controls ----------
    def _new_bundle(self):
        b = {"uuid": self._new_uuid(), "name": f"Bundle {len(self._bundles)+1}", "doc_ptrs": []}
        self._bundles.append(b)
        self._save_all(); self._refresh_bundle_list()
        self.list.setCurrentRow(self.list.count() - 1)

    def _dup_bundle(self):
        i = self._current_index()
        if i < 0: return
        b = self._bundles[i]
        cp = {
            "uuid": self._new_uuid(),
            "name": f"{b.get('name','Bundle')} (copy)",
            "doc_ptrs": list(b.get("doc_ptrs", [])),
            "doc_uids": dict(b.get("doc_uids") or {}),
            "file_paths": list(b.get("file_paths") or []),
        }
        self._bundles.insert(i + 1, cp)
        self._save_all(); self._refresh_bundle_list()
        self.list.setCurrentRow(i + 1)

    def _del_bundle(self):
        i = self._current_index()
        if i < 0: return
        b = self._bundles[i]
        n_views = len(b.get("doc_ptrs") or [])
        n_files = len(b.get("file_paths") or [])
        if n_views or n_files:
            # There is no undo: the bundle's list is gone for good.
            choice = ask_action(self, self.tr("Delete Bundle"), self.tr(
                "Delete the bundle “{0}” ({1} view(s), {2} file(s)) and its chip? The images "
                "and files themselves are not touched, but the bundle can't be brought back."
                ).format(b.get("name") or "Bundle", n_views, n_files), [
                Action("delete", self.tr("Delete Bundle"), "risky",
                       self.tr("Removes the bundle and its chip. This can't be undone.")),
            ], cancel_label=self.tr("Keep It"))
            if choice != "delete":
                return
        u = self._bundles[i].get("uuid")
        # remove chip for this bundle, if any
        ch = self._chips.pop(u, None)
        if ch:
            try:
                ch.setParent(None)
                ch.deleteLater()
            except Exception:
                pass
        del self._bundles[i]
        self._save_all()
        self._refresh_bundle_list()
        if self.list.count():
            self.list.setCurrentRow(min(i, self.list.count() - 1))

        # update chip layout persistence
        try:
            self._save_chip_layout()
        except Exception:
            pass


    # ---------- right controls ----------
    def _clear_bundle(self):
        self._set_current_bundle_ptrs([])
        u = self._current_uuid()
        if u: self._set_bundle_files_by_uuid(u, [])

    def _remove_selected(self):
        view_ptrs, file_paths = [], []
        for i in range(self.docs.count()):
            it = self.docs.item(i)
            if not it.isSelected():
                continue
            kind = it.data(Qt.ItemDataRole.UserRole + 1)
            if kind == "view":
                view_ptrs.append(int(it.data(Qt.ItemDataRole.UserRole)))
            elif kind == "file":
                file_paths.append(str(it.data(Qt.ItemDataRole.UserRole)))

        if view_ptrs:
            remain = [p for p in self.current_bundle_doc_ptrs() if p not in set(view_ptrs)]
            self._set_current_bundle_ptrs(remain)
        if file_paths:
            remain = [p for p in self.current_bundle_file_paths() if p not in set(file_paths)]
            u = self._current_uuid()
            if u: self._set_bundle_files_by_uuid(u, remain)

    def _add_from_open_picker(self):
        mw = self._find_mw()
        if mw is None:
            _QMB.information(self, self.tr("Add from Open"), self.tr("Main window not available."))
            return
        choices: list[tuple[str, int]] = []
        for sw in mw.mdi.subWindowList():
            vw = sw.widget()
            d = getattr(vw, "document", None)
            if d is not None:
                choices.append((sw.windowTitle(), int(id(d))))
        if not choices:
            act_open = getattr(mw, "act_open", None)
            if act_open is None:
                _QMB.information(self, self.tr("Add from Open"), self.tr(
                    "Open an image first (File > Open, or drag a file onto SASpro), "
                    "then click Add from Open… again."))
                return
            choice = ask_action(self, self.tr("Add from Open"), self.tr(
                "No images are open, so there is nothing to add."), [
                Action("open", self.tr("Open Image…"), "recommended",
                       self.tr("Opens image files (File > Open), then lets you pick "
                               "which to add.")),
            ], icon="info")
            if choice != "open":
                return
            act_open.trigger()
            if any(getattr(sw.widget(), "document", None) is not None
                   for sw in mw.mdi.subWindowList()):
                self._add_from_open_picker()
            return
        dlg = SelectViewsDialog(self, choices)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            u = self._current_uuid()
            if not u: return
            self._add_doc_ptrs_to_uuid(u, dlg.selected_ptrs())

    def _add_from_open_to(self, bundle_uuid: str) -> bool:
        """Add from Open… into this bundle (selecting it first, as the picker
        adds to the selected one). True when something new was added."""
        row = next((i for i, b in enumerate(self._bundles)
                    if b.get("uuid") == bundle_uuid), -1)
        if row < 0:
            return False
        self.list.setCurrentRow(row)
        before = list((self._get_bundle(bundle_uuid) or {}).get("doc_ptrs", []))
        self._add_from_open_picker()
        after = list((self._get_bundle(bundle_uuid) or {}).get("doc_ptrs", []))
        return after != before

    def _compress_to_chip(self):
        b = self._current_bundle()
        if not b: return

        mw = self._find_mw()
        if not mw:
            _QMB.information(self, self.tr("Compress"), self.tr("Main window not available."))
            return

        if self.ensure_chip(b["uuid"], mw) is None:
            _QMB.information(self, self.tr("Compress"), self.tr("Shortcut canvas not available."))

    def ensure_chip(self, u: str, mw=None):
        """Show bundle u's chip on the workspace, made if it isn't there;
        returns the chip, or None when there is no such bundle or workspace."""
        b = self._get_bundle(u)
        if not b:
            return None
        name = b.get("name", "Bundle")
        mw = mw or self._find_mw()
        if not mw:
            return None

        # If a chip for this bundle already exists, just show/raise it
        chip = self._chips.get(u)
        if chip is None or chip.parent() is None:
            chip = spawn_bundle_chip_on_canvas(mw, self, u, name)
            if chip is None:
                return None
            self._chips[u] = chip
        else:
            chip.sync_from_panel()
            chip.show()
            chip.raise_()

        # persist chip presence/position
        try:
            self._save_chip_layout()
        except Exception:
            pass
        return chip

    def select_uuid(self, u: str) -> bool:
        """Show bundle u in the window; False when there is no such bundle."""
        for i, b in enumerate(self._bundles):
            if b.get("uuid") == u:
                self.list.setCurrentRow(i)
                return True
        return False


    # ---------- DnD into the PANEL (applies to CURRENT bundle only) ----------
    def dragEnterEvent(self, e):
        md = e.mimeData()
        if (md.hasFormat(MIME_VIEWSTATE) or md.hasFormat(MIME_CMD)
                or md.hasFormat(MIME_ASTROMETRY) or md.hasUrls()):
            e.acceptProposedAction()
        else:
            e.ignore()

    def dropEvent(self, e):
        md = e.mimeData()
        u = self._current_uuid()
        if not u:
            e.ignore(); return

        if md.hasFormat(MIME_ASTROMETRY):
            e.acceptProposedAction()
            try:
                payload = json.loads(bytes(md.data(MIME_ASTROMETRY)).decode("utf-8"))
            except Exception:
                return
            self._apply_astrometry_to_bundle(payload, target_uuid=u)
            return

        if md.hasFormat(MIME_VIEWSTATE):
            try:
                st = json.loads(bytes(md.data(MIME_VIEWSTATE)).decode("utf-8"))
                doc_ptr = int(st.get("doc_ptr", 0))
                if doc_ptr:
                    self._add_doc_ptrs_to_uuid(u, [doc_ptr])   # records the doc's UID too
            except Exception:
                pass
            e.acceptProposedAction()
            return

        if md.hasUrls():
            paths = []
            for url in md.urls():
                p = url.toLocalFile()
                if not p: 
                    continue
                if os.path.isdir(p):
                    for r, d, files in os.walk(p):
                        for f in files:
                            if (f.lower().endswith(tuple(x.lower() for x in self._file_exts()))
                                    and not is_appledouble(f)):
                                paths.append(os.path.join(r, f))
                else:
                    if p.lower().endswith(tuple(x.lower() for x in self._file_exts())):
                        paths.append(p)
            if paths:
                self._add_files_to_uuid(u, paths)
                e.acceptProposedAction()
                return

        if md.hasFormat(MIME_CMD):
            try:
                payload = _unpack_cmd_safely(bytes(md.data(MIME_CMD)))
                if payload is None:
                    raise ValueError("Unsupported shortcut payload format")
                self._apply_payload_to_bundle(payload, target_uuid=u)
                e.acceptProposedAction()
                return
            except Exception as ex:
                _QMB.warning(self, self.tr("Apply to Bundle"), self.tr("Could not parse/execute shortcut:\n{0}").format(ex))
        e.ignore()

    # ---------- copying an astrometric solution to all views in a bundle ----------
    def _apply_astrometry_to_bundle(self, payload: dict, target_uuid: Optional[str] = None):
        """Ctrl+drag of a view's tab onto a bundle: copy that view's WCS/SIP
        solution to every open view in the bundle, as dropping it on each view
        would (MainWindow._on_astrometry_drop). Files in the bundle are left
        alone -- copying to them would rewrite them on disk."""
        title = self.tr("Copy Astrometry")
        mw = self._find_mw()
        if mw is None or not all(hasattr(mw, a) for a in (
                "_resolve_doc_from_payload", "_extract_wcs_dict",
                "_apply_wcs_dict_to_doc", "_target_doc_from_subwindow")):
            _QMB.information(self, title, self.tr("Main window not available."))
            return

        src_doc = mw._resolve_doc_from_payload(payload or {}, prefer_base=True)
        if src_doc is None:
            _QMB.information(self, title, self.tr("Source view not found."))
            return
        try:
            wcs = mw._extract_wcs_dict(src_doc) or {}
        except Exception:
            wcs = {}
        if not wcs:
            # Offer to solve it now, then carry on with the copy.
            from setiastro.saspro.plate_solution_check import offer_plate_solve
            if not offer_plate_solve(self, src_doc, tool=title, text=self.tr(
                    "The image you dragged has no plate solution (WCS), so there is "
                    "nothing to copy yet.")):
                return
            try:
                wcs = mw._extract_wcs_dict(src_doc) or {}
            except Exception:
                wcs = {}
            if not wcs:
                return

        b = self._get_bundle(target_uuid) if target_uuid else self._current_bundle()
        bname = (b or {}).get("name") or "bundle"
        n_files = len((b or {}).get("file_paths", []))

        def _name(doc, sw=None):
            try:
                n = doc.display_name()
            except Exception:
                n = None
            return n or (sw.windowTitle() if sw is not None else "") or "view"

        copied, failed, seen = [], [], {id(src_doc)}
        for ptr in list((b or {}).get("doc_ptrs", [])):
            _doc, sw = resolve_bundle_member(mw, b, ptr)
            if sw is None:
                continue                      # view closed since it was added
            tgt = mw._target_doc_from_subwindow(sw)
            if tgt is None or id(tgt) in seen:
                continue                      # the source itself, or a repeat
            seen.add(id(tgt))
            try:
                ok = bool(mw._apply_wcs_dict_to_doc(tgt, dict(wcs)))
            except Exception:
                ok = False
            (copied if ok else failed).append(_name(tgt, sw))

        # Each apply announced its target as the current document (that is
        # how a single drop refreshes the header viewer). Point the tools that
        # follow the active view back at the view the user is actually on.
        try:
            asw = mw.mdi.activeSubWindow()
            aw = asw.widget() if asw is not None else None
            mw.currentDocumentChanged.emit(getattr(aw, "document", None))
        except Exception:
            pass

        msg = []
        if copied:
            msg.append(self.tr("Copied the solution from '{0}' to {1} "
                       "view(s) in '{2}'.").format(_name(src_doc), len(copied), bname))
        else:
            msg.append(self.tr("'{0}' has no other open views to copy the solution to.").format(bname))
        if failed:
            msg.append(self.tr("Could not apply it to:\n  {0}").format("\n  ".join(failed)))
        if n_files:
            msg.append(self.tr("{0} file(s) in the bundle were left unchanged; open them "
                       "as views to copy the solution to them.").format(n_files))
        (_QMB.warning if failed else _QMB.information)(self, title, "\n\n".join(msg))

    def ask_file_output(self, file_paths: list, what: str, parent: QWidget | None = None):
        """Before running ``what`` on a bundle's files: save copies or overwrite?

        Files are processed on disk and saved back over the originals, with
        no undo, so ask first; the safe choice writes copies to a folder.
        Returns ``(go, out_dir)``: ``go`` False means cancelled, ``out_dir``
        None means overwrite the originals. Function Bundles asks this too.
        """
        parent = parent or self
        choice = ask_action(parent, self.tr("Apply to Files"), self.tr(
            "This bundle holds {0} file(s). “{1}” runs on each file and saves the "
            "result. Saved over the originals, the old pixels can't be brought back."
            ).format(len(file_paths), what), [
            Action("copies", self.tr("Save Copies to a Folder…"), "recommended",
                   self.tr("Pick a folder; each result is saved there under its own "
                           "name and the originals stay as they are.")),
            Action("overwrite", self.tr("Overwrite the Originals"), "risky",
                   self.tr("Saves each result over its file. This can't be undone.")),
        ])
        if choice is None:
            return False, None
        if choice == "copies":
            start = os.path.dirname(file_paths[0])
            out_dir = QFileDialog.getExistingDirectory(
                parent, self.tr("Folder for the Processed Copies"), start)
            if not out_dir:
                return False, None
            return True, out_dir
        return True, None

    @staticmethod
    def _is_headless_abe(payload: dict) -> bool:
        """An ADBE preset run headless (not a grip that opens the ADBE window).
        A Function Bundle is not one; has_abe_stop() looks inside its steps."""
        from setiastro.saspro.abe_exclusion_prompt import is_headless_abe
        return is_headless_abe(payload)

    def ask_area_stops(self, payload: dict, total: int, parent: QWidget | None = None):
        """Before ADBE, or a Function Bundle with an ADBE step, runs over a
        bundle: stop at ADBE on each image to draw exclusion areas (GiPa Fay's
        request)? A dropped preset otherwise samples the whole frame, galaxy
        and nebula included. Returns ``(go, stops)``: ``go`` False means
        cancelled, ``stops`` is a BundleAreaStops or None (no stops). Function
        Bundles' Apply to View Bundle… asks this too."""
        from setiastro.saspro.abe_exclusion_prompt import BundleAreaStops, has_abe_stop
        if not total or not has_abe_stop(payload):
            return True, None
        parent = parent or self
        text = self.tr(
            "ADBE can stop before each image so you can draw exclusion areas "
            "around a galaxy or nebula, where it then won't sample. Areas drawn "
            "on one image are offered again on the next image of the same size.")
        if (payload or {}).get("command_id") in ("function_bundle", "bundle_functions"):
            text = self.tr("This Function Bundle has an ADBE step.") + " " + text
        choice = ask_action(parent, self.tr("ADBE on a Bundle"), text, [
            Action("stop", self.tr("Draw Areas on Each Image"), "recommended",
                   self.tr("Shows each image before ADBE runs on it.")),
            Action("run", self.tr("Run Without Stopping"), "neutral",
                   self.tr("Runs on every image with no exclusion areas.")),
        ], icon="info")
        if choice is None:
            return False, None
        if choice == "stop":
            return True, BundleAreaStops(parent, total, payload)
        return True, None

    def area_stop_notes(self, skipped: int, partial: int) -> list:
        """Summary lines for images skipped at ADBE's stop, and for open images
        a Function Bundle had already run steps on when it was skipped or
        stopped there."""
        notes = []
        if skipped:
            notes.append(self.tr("Skipped {0} image(s); they were left unchanged.").format(skipped))
        if partial:
            notes.append(self.tr(
                "{0} open image(s) keep the Function Bundle steps that ran before its "
                "ADBE stop; Edit > Undo takes them back.").format(partial))
        return notes

    # ---------- applying shortcuts to all views in a bundle ----------
    def _apply_payload_to_bundle(self, payload: dict, target_uuid: Optional[str] = None):
        mw = self._find_mw()
        if mw is None or not hasattr(mw, "_handle_command_drop"):
            _QMB.information(self, self.tr("Apply"), self.tr("Main window not available."))
            return

        payload = _unwrap_cmd_payload(payload)
        cmd_val = (payload or {}).get("command_id")
        cmd = cmd_val if isinstance(cmd_val, str) else None
        if not cmd:
            _QMB.information(self, self.tr("Apply"), self.tr("Invalid shortcut payload."))
            return
        if cmd == "bundle":
            return  # ignore nested bundles

        # --- gather targets ---
        if target_uuid:
            b = self._get_bundle(target_uuid)
            ptrs = [] if not b else list(b.get("doc_ptrs", []))
            file_paths = [] if not b else list(b.get("file_paths", []))
        else:
            b = self._current_bundle()
            ptrs = self.current_bundle_doc_ptrs()
            file_paths = self.current_bundle_file_paths()

        _total_targets = len(ptrs) + len(file_paths)

        # ADBE (alone or as a Function Bundle step) can stop on each image for
        # exclusion areas; abe_exclusion_prompt.py has the stop.
        go, area_stops = self.ask_area_stops(payload, _total_targets)
        if not go:
            return

        out_dir = None
        if file_paths:
            go, out_dir = self.ask_file_output(file_paths, cmd)
            if not go:
                return

        # --- counters / errors ---
        view_applied = 0
        file_ok = 0
        skipped = 0     # left unchanged at ADBE's stop
        partial = 0     # open images a Function Bundle stopped or skipped part-way
        view_errors: list[str] = []
        file_errors: list[str] = []

        # Nothing used to be shown until the summary, so a bundle of a dozen
        # files -- each of which can plate-solve and fetch a survey -- looked
        # like a hung app for minutes and then announced it was finished.
        prog = _BundleProgress(
            self, self.tr("Applying “{0}” to {1} target(s)").format(
                cmd, _total_targets), _total_targets)
        prog.show()
        prog.pump()

        # ---------- Apply to OPEN VIEWS ----------
        if cmd == "function_bundle":
            try:
                steps = json.loads(json.dumps((payload or {}).get("steps") or []))
            except Exception:
                steps = list((payload or {}).get("steps") or [])
            norm_steps = [s for s in steps if isinstance(s, dict) and s.get("command_id")]

            if norm_steps:
                for _vi, ptr in enumerate(ptrs, 1):
                    if prog.cancelled:
                        break
                    _doc, sw = resolve_bundle_member(mw, b, ptr)
                    if sw is None:
                        prog.end_item(view_applied, len(view_errors))
                        continue
                    prog.begin_item(self.tr("View: {0}").format(
                        sw.windowTitle() or "view"))
                    _halt = None    # "skip" / "stop" answered at an ADBE step
                    try:
                        if hasattr(mw, "mdi") and mw.mdi.activeSubWindow() is not sw:
                            mw.mdi.setActiveSubWindow(sw)
                        w = getattr(sw, "widget", lambda: None)()
                        if w:
                            w.setFocus(Qt.FocusReason.ActiveWindowFocusReason)
                        QApplication.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 50)

                        for _i, st in enumerate(norm_steps, 1):
                            run_st = st
                            if area_stops is not None and area_stops.stops_at(st):
                                # Stop at the ADBE step: the image shown is
                                # the one ADBE gets, after the steps before it.
                                _img = getattr(getattr(w, "document", None), "image", None) if w else None
                                prog.sub(self.tr("waiting for exclusion areas…"))
                                _ch, run_st = area_stops.ask(
                                    st, _i, _img, sw.windowTitle() or "view", _vi)
                                if _ch != "run":
                                    _halt = _ch
                                    if _i > 1:
                                        partial += 1
                                    elif _ch == "skip":
                                        skipped += 1
                                    break
                            prog.sub(self.tr("step {0}/{1}: {2}").format(
                                _i, len(norm_steps), st.get("command_id")))
                            mw._handle_command_drop(run_st, target_sw=sw)
                            QApplication.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 0)
                        if _halt is None:
                            view_applied += 1
                    except Exception as e:
                        view_errors.append(str(e))
                    prog.end_item(view_applied, len(view_errors))
                    if _halt == "stop":
                        prog.cancelled = True
                        break
            # else: no steps → we’ll still try files below
        else:
            for _vi, ptr in enumerate(ptrs, 1):
                if prog.cancelled:
                    break
                _doc, sw = resolve_bundle_member(mw, b, ptr)
                if sw is None:
                    prog.end_item(view_applied, len(view_errors))
                    continue
                prog.begin_item(self.tr("View: {0}").format(
                    sw.windowTitle() or "view"))
                try:
                    if hasattr(mw, "mdi") and mw.mdi.activeSubWindow() is not sw:
                        mw.mdi.setActiveSubWindow(sw)
                    w = getattr(sw, "widget", lambda: None)()
                    if w:
                        w.setFocus(Qt.FocusReason.ActiveWindowFocusReason)
                    QApplication.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 50)

                    run_payload = payload
                    # The image ADBE's drop branch runs on (view.document).
                    _img = getattr(getattr(w, "document", None), "image", None) if w else None
                    if area_stops is not None and _img is not None:
                        prog.sub(self.tr("waiting for exclusion areas…"))
                        _ch, run_payload = area_stops.ask(
                            payload, 1, _img, sw.windowTitle() or "view", _vi)
                        if _ch == "stop":
                            prog.cancelled = True
                            break
                        if _ch == "skip":
                            skipped += 1
                            prog.end_item(view_applied, len(view_errors))
                            continue
                        prog.sub(self.tr("applying {0}…").format(cmd))

                    mw._handle_command_drop(run_payload, target_sw=sw)
                    QApplication.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 0)
                    view_applied += 1
                except Exception as e:
                    view_errors.append(str(e))
                prog.end_item(view_applied, len(view_errors))

        # start total with views
        total_applied = view_applied

        # ---------- Apply to FILE PATHS ----------
        if file_paths:
            used_targets: set[str] = set()
            for _n, p in enumerate(file_paths, 1):
                if prog.cancelled:
                    break
                prog.begin_item(self.tr("File {0}/{1}: {2}").format(
                    _n, len(file_paths), os.path.basename(p)))
                def _ask_areas(doc, step_no, st, _name=os.path.basename(p), _i=len(ptrs) + _n):
                    if not area_stops.stops_at(st):
                        return st
                    prog.sub(self.tr("waiting for exclusion areas…"))
                    _ch, run_st = area_stops.ask(st, step_no, doc.image, _name, _i)
                    if _ch == "stop":
                        prog.cancelled = True
                    return run_st if _ch == "run" else None
                _before_step = _ask_areas if area_stops is not None else None
                try:
                    if self._apply_payload_to_single_file(
                            payload, p, overwrite=out_dir is None, out_dir=out_dir,
                            status_cb=prog.sub,
                            save_to=(self._copy_target(p, out_dir, used_targets)
                                     if out_dir else None),
                            before_step=_before_step):
                        file_ok += 1
                    elif prog.cancelled:
                        break
                    else:
                        skipped += 1
                except Exception as e:
                    tb = traceback.format_exc(limit=6)
                    file_errors.append(f"{os.path.basename(p)}: {e.__class__.__name__}: {e}\n{tb}")
                prog.end_item(view_applied + file_ok,
                              len(view_errors) + len(file_errors))

            total_applied += file_ok

        # ---------- Final summary ----------
        _was_cancelled = prog.cancelled
        prog.finish()
        # Images skipped (or stopped part-way) at ADBE's stop.
        _skip_note = "\n\n".join(self.area_stop_notes(skipped, partial))
        _skip_tail = ("\n\n" + _skip_note) if _skip_note else ""

        if _was_cancelled:
            _QMB.information(
                self, self.tr("Apply"),
                self.tr("Cancelled.\n\nApplied to {0} target(s) before "
                "stopping; the rest were left untouched.").format(total_applied) + _skip_tail)
            return

        if total_applied == 0 and not (view_errors or file_errors or skipped or partial):
            u = target_uuid or self._current_uuid()
            choice = ask_action(self, self.tr("Apply"), self.tr(
                "Nothing was run: none of this bundle's images are open and it holds no files. "
                "An image closed or reopened since it was added no longer counts."), [
                Action("add", self.tr("Add from Open…"), "recommended",
                       self.tr("Picks open images to add to this bundle, then runs “{0}” "
                               "on them.").format(cmd)),
            ], icon="info")
            if choice == "add" and u and self._add_from_open_to(u):
                self._apply_payload_to_bundle(payload, target_uuid=u)
            return

        # If there were any errors, show a detailed mixed summary
        if view_errors or file_errors:
            msg = []
            if view_applied:
                msg.append(self.tr("Applied to {0} open view(s).").format(view_applied))
            if file_ok:
                msg.append(self.tr("Applied to {0} file(s).").format(file_ok))
            if _skip_note:
                msg.append(_skip_note)
            if view_errors:
                msg.append(self.tr("View errors:\n  {0}").format("\n  ".join(view_errors)))
            if file_errors:
                msg.append(self.tr("File errors:\n  {0}").format("\n  ".join(file_errors)))
            if out_dir and file_ok:
                msg.append(self.tr("Copies saved in:\n{0}").format(out_dir))
            _QMB.warning(self, self.tr("Apply"), "\n\n".join(msg))
            return

        if out_dir and file_ok:
            _QMB.information(self, self.tr("Apply"), self.tr(
                "Finished. Applied to {0} target(s).\n\nCopies saved in:\n{1}").format(
                    total_applied, out_dir) + _skip_tail)
            return
        _QMB.information(self, self.tr("Apply"), self.tr("Finished. Applied to {0} target(s).").format(total_applied)
                         + _skip_tail)
            



    def closeEvent(self, e: QCloseEvent):
        # keep chips alive; nothing to do
        super().closeEvent(e)

    def _path_format_from_ext(self, path: str) -> str:
        ext = os.path.splitext(path)[1].lower().lstrip(".")
        if ext in ("jpeg",): ext = "jpg"
        return ext or "fits"

    def _resolve_file_target(self, src_path: str, overwrite: bool, out_dir: str | None) -> str:
        return (src_path if overwrite or not out_dir
                else os.path.join(out_dir, os.path.basename(src_path)))

    @staticmethod
    def _copy_target(src_path: str, out_dir: str, used: set) -> str:
        """Where a processed copy goes: out_dir/<name>, numbered (_1, _2, ...)
        when that would hit the source itself, an existing file, or another
        file of this run (a recursive folder add can hold two of one name)."""
        stem, ext = os.path.splitext(os.path.basename(src_path))
        src_key = os.path.normcase(os.path.abspath(src_path))
        cand = os.path.join(out_dir, stem + ext)
        n = 0
        while True:
            key = os.path.normcase(os.path.abspath(cand))
            if key != src_key and key not in used and not os.path.exists(cand):
                used.add(key)
                return cand
            n += 1
            cand = os.path.join(out_dir, f"{stem}_{n}{ext}")

    def _apply_payload_to_single_file(self, payload: dict, path: str,
                                    overwrite: bool = True, out_dir: Optional[str] = None,
                                    status_cb=None, save_to: Optional[str] = None,
                                    before_step=None) -> bool:
        """
        Headless batch that avoids DocManager completely:
        - load with legacy I/O
        - wrap in a transient ImageDocument (not added to DocManager)
        - apply shortcuts via the same dispatcher using a FakeSubWindow
        - save with legacy I/O

        before_step(doc, step_no, step), when given, runs before each step (a
        plain shortcut is step 1) and returns the step to apply, or None to
        leave the file untouched (nothing is saved and this returns False):
        ADBE's stop on each image uses it.
        """
        mw = self._find_mw()
        if mw is None:
            raise RuntimeError("Main window not available")

        def _say(msg: str):
            if callable(status_cb):
                try:
                    status_cb(msg)
                except Exception:
                    pass

        # 1) load from disk (no signals, no UI)
        _say(self.tr("loading…"))
        img, header, bit_depth, is_mono = load_image(path)
        if img is None:
            raise RuntimeError(f"Could not load: {path}")

        meta = {
            "file_path": path,
            "original_header": header,
            "bit_depth": bit_depth,
            "is_mono": is_mono,
            "original_format": self._path_format_from_ext(path),
        }
        # transient doc (NOT registered anywhere)
        doc = ImageDocument(img, meta)

        # 2) apply
        pl = _unwrap_cmd_payload(payload) or {}
        cid = pl.get("command_id")
        if not isinstance(cid, str):
            raise RuntimeError("Invalid shortcut payload")

        if cid == "function_bundle":
            steps = [s for s in (pl.get("steps") or []) if isinstance(s, dict) and s.get("command_id")]
            if not steps:
                raise RuntimeError("Function Bundle has no usable steps")
        elif cid == "bundle":  # ignore nested bundles
            steps = []
        else:
            steps = [pl]
        for _i, st in enumerate(steps, 1):
            if callable(before_step):
                st = before_step(doc, _i, st)
                if st is None:
                    return False
            if cid == "function_bundle":
                _say(self.tr("step {0}/{1}: {2}").format(_i, len(steps), st.get('command_id')))
            else:
                _say(self.tr("applying {0}…").format(cid))
            _apply_one_shortcut_to_doc(mw, doc, st)

        # 3) save back (still no UI)
        _say(self.tr("saving…"))
        target_path = save_to or self._resolve_file_target(path, overwrite, out_dir)
        ext = os.path.splitext(target_path)[1].lower().lstrip(".")
        # use legacy writer directly; mirror DocManager’s parameter mapping
        save_image(
            img_array=doc.image,
            filename=target_path,
            original_format=ext,
            bit_depth=doc.metadata.get("bit_depth", "32-bit floating point"),
            original_header=doc.metadata.get("original_header"),
            is_mono=doc.metadata.get("is_mono", getattr(doc.image, "ndim", 2) == 2),
            image_meta=doc.metadata.get("image_meta"),
            file_meta=doc.metadata.get("file_meta"),
        )

        return True


    def _apply_payload_to_single_file_via_ui(self, payload: dict, path: str,
                                            overwrite: bool = True, out_dir: Optional[str] = None) -> bool:
        """
        Your previous UI-based routine, but using docman.open_path(path) (no file picker).
        """
        mw = self._find_mw()
        if mw is None:
            raise RuntimeError("Main window not available")

        before = set(getattr(mw.mdi, "subWindowList", lambda: [])())
        opened_sw = None
        opened_doc = None
        try:
            if hasattr(mw, "docman") and hasattr(mw.docman, "open_path"):
                opened_doc = mw.docman.open_path(path)      # no dialogs, emits documentAdded
            elif hasattr(mw, "_open_image"):
                mw._open_image(path)
            else:
                raise RuntimeError("No file-open method found on main window")

            QApplication.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 150)

            if opened_doc is not None and hasattr(mw, "_find_doc_by_id"):
                _doc, sw = mw._find_doc_by_id(id(opened_doc))
                opened_sw = sw

            if opened_sw is None:
                bn = os.path.basename(path)
                for sw in getattr(mw.mdi, "subWindowList", lambda: [])():
                    if bn in sw.windowTitle():
                        opened_sw = sw
                        break
        except Exception as e:
            raise RuntimeError(f"Open failed: {e}")

        if opened_sw is None:
            raise RuntimeError("Could not resolve newly opened view")

        try:
            if hasattr(mw, "mdi") and mw.mdi.activeSubWindow() is not opened_sw:
                mw.mdi.setActiveSubWindow(opened_sw)
            w = getattr(opened_sw, "widget", lambda: None)()
            if w:
                w.setFocus(Qt.FocusReason.ActiveWindowFocusReason)
            QApplication.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 50)
        except Exception:
            pass

        def _apply_one(st):
            mw._handle_command_drop(st, target_sw=opened_sw)

        pl = _unwrap_cmd_payload(payload) or {}
        if pl.get("command_id") == "function_bundle":
            steps = pl.get("steps") or []
            steps = [s for s in steps if isinstance(s, dict) and s.get("command_id")]
            if not steps:
                raise RuntimeError("Function Bundle has no usable steps")
            for st in steps:
                _apply_one(st)
                QApplication.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 0)
        elif pl.get("command_id") == "bundle":
            pass
        else:
            _apply_one(pl)
            QApplication.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 0)

        # save back
        target_path = self._resolve_file_target(path, overwrite, out_dir)
        saved = False
        try:
            vw = getattr(opened_sw, "widget", lambda: None)()
            doc = getattr(vw, "document", None) if vw else None
            if doc and hasattr(doc, "save_to_path"):
                doc.save_to_path(target_path); saved = True
            elif doc and hasattr(doc, "save"):
                try:
                    doc.save(target_path); saved = True
                except Exception:
                    if hasattr(doc, "set_filename"):
                        doc.set_filename(target_path); doc.save(); saved = True
            if not saved and hasattr(mw, "_save_active_document_as"):
                mw._save_active_document_as(target_path); saved = True
            if not saved and hasattr(mw, "_save_document_as") and doc:
                mw._save_document_as(doc, target_path); saved = True
            if not saved and hasattr(mw, "_save_document") and doc:
                mw._save_document(doc); saved = True
            if not saved:
                raise RuntimeError("No save method available")
        finally:
            try:
                opened_sw.close()
                QApplication.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 0)
            except Exception:
                pass

        return True



# ----------------------------- singleton open helpers -----------------------------
_dialog_singleton: ViewBundleDialog | None = None

def show_view_bundles(parent: QWidget | None,
                      focus_name: str | None = None,
                      *,
                      auto_spawn_only: bool = False):
    """
    Open (or focus) the View Bundles dialog. Optionally set focus to a bundle name.

    If auto_spawn_only=True, ensure the dialog + chips exist,
    but do NOT show the dialog (for startup chip restore).
    """
    global _dialog_singleton
    if _dialog_singleton is None:
        _dialog_singleton = ViewBundleDialog(parent)
        # ensure singleton cleared on destroy
        def _clear():
            global _dialog_singleton
            _dialog_singleton = None
        _dialog_singleton.destroyed.connect(_clear)

    if focus_name:
        # try to select the bundle by name
        for i in range(_dialog_singleton.list.count()):
            if _dialog_singleton.list.item(i).text().strip() == focus_name.strip():
                _dialog_singleton.list.setCurrentRow(i)
                break

    if not auto_spawn_only:
        _dialog_singleton.show()
        _dialog_singleton.raise_()
        _dialog_singleton.activateWindow()
    return _dialog_singleton

def view_bundle_panel(mw):
    """The View Bundles window, made (hidden) if it doesn't exist yet."""
    return show_view_bundles(mw, auto_spawn_only=True)


def place_view_bundle_chip(mw, bundle_uuid: str, pos: QPoint | None = None) -> bool:
    """Show the chip of bundle ``bundle_uuid`` on the workspace (made if
    needed), centred on ``pos`` in workspace coordinates when given."""
    panel = view_bundle_panel(mw)
    chip = panel.ensure_chip(bundle_uuid, mw)
    if chip is None:
        return False
    if pos is not None:
        canvas = chip.parentWidget()
        x = pos.x() - chip.width() // 2
        y = pos.y() - chip.height() // 2
        if canvas is not None:
            x = max(0, min(x, canvas.width() - chip.width()))
            y = max(0, min(y, canvas.height() - chip.height()))
        chip.move(x, y)
        try:
            panel._save_chip_layout()
        except Exception:
            pass
    return True


def restore_view_bundle_chips(parent: QWidget | None):
    """
    Called at app startup: create the ViewBundleDialog singleton,
    restore any saved chips onto the ShortcutCanvas, but keep the
    dialog itself hidden.
    """
    try:
        show_view_bundles(parent, auto_spawn_only=True)
    except Exception:
        # fail silently; nothing critical here
        pass
