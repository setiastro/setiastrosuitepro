# saspro/view_drop.py
#
# Copyright (c) Franklin Marek / SetiAstro (www.setiastro.com). GPLv3.
"""Drop a view's ⧉ tab onto a tool's image field to choose that image there,
the way PixInsight's view selectors take a dragged view.

A plain drag of the ⧉ tab carries MIME_VIEWSTATE (subwindow.py,
_start_viewstate_drag). It names the source view (source_view_id) and its
document (doc_uid, doc_ptr, file_path). Tools call one of two installers:

    install_combo_view_drop(combo, repopulate=self._populate_views)
        A combo box whose items carry documents as userData. The drop
        selects the item for the dropped view, exactly as if the user had
        picked it (currentIndexChanged, activated and textActivated fire).

    install_view_drop(widget, on_drop)
        Anything else: a "Load from view" slot, a label, a list. on_drop
        gets a DroppedView and does what the tool's own picker does with
        the image the user chose.

Only plain drags are taken. Shift (mask), Ctrl (astrometry) and Alt (link)
drags carry other formats and pass through, and so do file drops: the
parent window's own handlers still see them.
"""
from __future__ import annotations

import json
from typing import Callable, Optional

from PyQt6.QtCore import QCoreApplication, QEvent, QObject, QRectF, Qt, QTimer
from PyQt6.QtGui import QColor, QPainter, QPen
from PyQt6.QtWidgets import QAbstractScrollArea, QApplication, QComboBox, QWidget

from setiastro.saspro.dnd_mime import MIME_VIEWSTATE
from setiastro.saspro.headless_utils import unwrap_docproxy

__all__ = [
    "DroppedView",
    "has_view_drag",
    "resolve_dropped_view",
    "install_view_drop",
    "install_combo_view_drop",
    "select_combo_item_for",
    "view_drop_hint",
]


def _tr(text: str) -> str:
    return QCoreApplication.translate("ViewDrop", text)


def view_drop_hint() -> str:
    """The sentence the installers append to a field's tooltip."""
    return _tr("You can also drag an image's ⧉ tab here.")


class DroppedView:
    """The view dropped on a field.

    doc    the document as the view shows it now: the Preview's document on a
           Preview tab, else the image's own document
    proxy  the view's .document (a _DocProxy): what most tools store in their
           combo boxes; `doc` when the view itself could not be found
    base   the full image's document, even when the drag came from a Preview
    view   the image view widget (None when only the document was found)
    title  the view's window title
    state  the raw drag payload
    """
    __slots__ = ("doc", "proxy", "base", "view", "title", "state")

    def __init__(self, doc, proxy, base, view, title, state):
        self.doc = doc
        self.proxy = proxy
        self.base = base
        self.view = view
        self.title = title
        self.state = state

    @property
    def image(self):
        return getattr(self.doc, "image", None)

    def display_name(self) -> str:
        for d in (self.doc, self.base):
            try:
                nm = d.display_name()
                if nm:
                    return str(nm)
            except Exception:
                pass
        return self.title or ""

    def __repr__(self):
        return f"<DroppedView {self.display_name()!r}>"


# ---------------------------------------------------------------- resolving

def has_view_drag(md) -> bool:
    try:
        return md is not None and md.hasFormat(MIME_VIEWSTATE)
    except Exception:
        return False


def _payload(md) -> Optional[dict]:
    try:
        st = json.loads(bytes(md.data(MIME_VIEWSTATE)).decode("utf-8"))
    except Exception:
        return None
    return st if isinstance(st, dict) else None


def _main_window(anchor) -> Optional[QWidget]:
    """The SASpro main window: an ancestor of `anchor` with an MDI area and
    a document manager, else the first top-level window that has them."""
    w = anchor
    while w is not None:
        if getattr(w, "mdi", None) is not None and (
                getattr(w, "docman", None) is not None
                or getattr(w, "doc_manager", None) is not None):
            return w
        try:
            w = w.parent()
        except Exception:
            break
    try:
        for tlw in QApplication.topLevelWidgets():
            if getattr(tlw, "mdi", None) is not None and (
                    getattr(tlw, "docman", None) is not None
                    or getattr(tlw, "doc_manager", None) is not None):
                return tlw
    except Exception:
        pass
    return None


def _current_doc(x):
    """A _DocProxy's current target (Preview or base); anything else as is."""
    tgt = getattr(x, "_target", None)
    if callable(tgt) and getattr(tgt, "__self__", None) is x:
        try:
            d = tgt()
            if d is not None:
                return d
        except Exception:
            pass
    return x


def _doc_from_state(dm, st: dict):
    if dm is None:
        return None
    for key in ("doc_uid", "base_doc_uid"):
        uid = st.get(key)
        if uid and hasattr(dm, "get_document_by_uid"):
            try:
                d = dm.get_document_by_uid(uid)
            except Exception:
                d = None
            if d is not None:
                return d
    try:
        docs = list(dm.all_documents())
    except Exception:
        docs = []
    ptr = st.get("doc_ptr")
    if isinstance(ptr, int):
        for d in docs:
            if id(d) == ptr:
                return d
    fp = (st.get("file_path") or "").strip()
    if fp:
        for d in docs:
            try:
                if (getattr(d, "metadata", {}) or {}).get("file_path") == fp:
                    return d
            except Exception:
                pass
    return None


def resolve_dropped_view(md, anchor: Optional[QWidget] = None) -> Optional[DroppedView]:
    """The view a MIME_VIEWSTATE drag came from, or None (not a view drag,
    the view was closed, or it holds no image)."""
    if not has_view_drag(md):
        return None
    st = _payload(md)
    if st is None:
        return None
    mw = _main_window(anchor)
    view, title = None, ""
    vid = st.get("source_view_id")
    mdi = getattr(mw, "mdi", None) if mw is not None else None
    if vid is not None and mdi is not None:
        try:
            for sw in mdi.subWindowList():
                w = sw.widget()
                if w is not None and id(w) == vid:
                    view, title = w, sw.windowTitle()
                    break
        except Exception:
            view = None
    if view is not None:
        proxy = getattr(view, "document", None)
        doc = _current_doc(proxy)
    else:
        dm = None
        if mw is not None:
            dm = getattr(mw, "docman", None) or getattr(mw, "doc_manager", None)
        doc = _doc_from_state(dm, st)
        proxy = doc
        title = str(st.get("source_view_title") or st.get("source_sw_title_raw") or "")
    if doc is None or getattr(doc, "image", None) is None:
        return None
    base = unwrap_docproxy(doc)
    if not title:
        try:
            title = str(doc.display_name())
        except Exception:
            title = ""
    return DroppedView(doc, proxy, base, view, title, st)


# ---------------------------------------------------------------- highlight

class _DropHighlight(QWidget):
    """A frame drawn over the field while a view hovers on it."""

    def __init__(self, host: QWidget):
        super().__init__(host)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground, True)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.hide()

    def show_over(self):
        host = self.parentWidget()
        if host is None:
            return
        self.setGeometry(host.rect())
        self.show()
        self.raise_()

    def paintEvent(self, _ev):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        col = QColor(self.palette().highlight().color())
        fill = QColor(col)
        fill.setAlpha(70)
        pen = QPen(col)
        pen.setWidthF(2.0)
        p.setPen(pen)
        p.setBrush(fill)
        r = QRectF(self.rect()).adjusted(1.0, 1.0, -1.0, -1.0)
        p.drawRoundedRect(r, 4.0, 4.0)
        p.end()


# ---------------------------------------------------------------- installers

class _ViewDropFilter(QObject):
    def __init__(self, host: QWidget, targets: list,
                 on_drop: Callable[[DroppedView], object],
                 accept: Optional[Callable[[DroppedView], bool]]):
        super().__init__(host)          # dies with the field
        self._host = host
        self._targets = targets
        self._on_drop = on_drop
        self._accept = accept
        self._hl = _DropHighlight(host)

    def _wanted(self, md) -> bool:
        if not has_view_drag(md) or not self._host.isEnabled():
            return False
        if self._accept is None:
            return True
        dv = resolve_dropped_view(md, self._host)
        if dv is None:
            return False
        try:
            return bool(self._accept(dv))
        except Exception:
            return False

    def eventFilter(self, obj, ev):
        t = ev.type()
        if t in (QEvent.Type.DragEnter, QEvent.Type.DragMove):
            if self._wanted(ev.mimeData()):
                ev.acceptProposedAction()
                if t == QEvent.Type.DragEnter:
                    self._hl.show_over()
                return True
            if t == QEvent.Type.DragEnter:
                self._hl.hide()
            return False
        if t == QEvent.Type.DragLeave:
            self._hl.hide()
            return False
        if t == QEvent.Type.Drop:
            self._hl.hide()
            md = ev.mimeData()
            if not self._wanted(md):
                return False
            dv = resolve_dropped_view(md, self._host)
            ev.acceptProposedAction()
            if dv is not None:
                # after the drag returns: the handler may open a dialog
                QTimer.singleShot(0, lambda dv=dv: self._deliver(dv))
            return True
        return False

    def _deliver(self, dv: DroppedView):
        try:
            self._on_drop(dv)
        except Exception as ex:
            print(f"[ViewDrop] drop handler failed: {ex!r}")


def _add_hint(widget: QWidget):
    hint = view_drop_hint()
    tip = widget.toolTip() or ""
    if hint in tip:
        return
    widget.setToolTip(f"{tip}\n\n{hint}" if tip.strip() else hint)


def install_view_drop(widget: QWidget, on_drop: Callable[[DroppedView], object], *,
                      accept: Optional[Callable[[DroppedView], bool]] = None,
                      hint: bool = True) -> QObject:
    """Let `widget` take a view dragged by its ⧉ tab. on_drop(DroppedView) runs
    on the next event-loop turn. accept(DroppedView) -> bool can refuse a view
    while it hovers (the cursor shows no-drop). Calling this twice on the same
    widget replaces the earlier handler."""
    old = getattr(widget, "_saspro_view_drop_filter", None)
    if old is not None:
        try:
            for t in old._targets:
                t.removeEventFilter(old)
            old._hl.deleteLater()
            old.deleteLater()
        except Exception:
            pass
    # where the drag events arrive: a list's viewport, an editable combo's
    # line edit as well as the combo itself
    if isinstance(widget, QAbstractScrollArea):
        targets = [widget.viewport()]
    else:
        targets = [widget]
        le = widget.lineEdit() if isinstance(widget, QComboBox) else None
        if le is not None:
            targets.append(le)
    widget.setAcceptDrops(True)
    filt = _ViewDropFilter(widget, targets, on_drop, accept)
    for t in targets:
        t.setAcceptDrops(True)
        t.installEventFilter(filt)
    try:
        widget._saspro_view_drop_filter = filt
    except Exception:
        pass
    if hint:
        _add_hint(widget)
    return filt


def _match_rank(data, dv: DroppedView) -> int:
    """0 = no match. Higher = closer: the same view, the same document as
    shown, the same document uid, the same full image."""
    if data is None:
        return 0
    if data is dv.proxy or data is dv.doc:
        return 4
    vr = getattr(data, "_view_ref", None)
    if dv.view is not None and callable(vr):
        try:
            if vr() is dv.view:
                return 4
        except Exception:
            pass
    cur = _current_doc(data)
    if cur is dv.doc:
        return 3
    uid = getattr(dv.doc, "uid", None)
    if uid and getattr(cur, "uid", None) == uid:
        return 2
    try:
        if dv.base is not None and unwrap_docproxy(data) is dv.base:
            return 1
    except Exception:
        pass
    return 0


def select_combo_item_for(combo: QComboBox, dv: DroppedView, *,
                          role: int = Qt.ItemDataRole.UserRole) -> int:
    """Select the item whose data is the dropped view's document, as a user
    pick would (currentIndexChanged, activated and textActivated fire).
    Returns the index, or -1 when no item matches."""
    best, best_rank = -1, 0
    for i in range(combo.count()):
        r = _match_rank(combo.itemData(i, role), dv)
        if r > best_rank:
            best, best_rank = i, r
            if r == 4:
                break
    if best < 0:
        return -1
    combo.setCurrentIndex(best)
    try:
        combo.activated.emit(best)
        combo.textActivated.emit(combo.itemText(best))
    except Exception:
        pass
    return best


def install_combo_view_drop(combo: QComboBox, *,
                            repopulate: Optional[Callable[[], object]] = None,
                            role: int = Qt.ItemDataRole.UserRole,
                            on_selected: Optional[Callable[[int, DroppedView], object]] = None,
                            hint: bool = True) -> QObject:
    """Let a combo box of documents take a dropped view: the matching item is
    selected. When none matches, repopulate() (the tool's own refresh) runs
    and the match is tried again; still none, and a note says the list does
    not offer that image."""
    def _drop(dv: DroppedView):
        idx = select_combo_item_for(combo, dv, role=role)
        if idx < 0 and repopulate is not None:
            try:
                repopulate()
            except Exception as ex:
                print(f"[ViewDrop] refresh before match failed: {ex!r}")
            idx = select_combo_item_for(combo, dv, role=role)
        if idx < 0:
            try:
                from setiastro.saspro.widgets.guide_hint import point_at
                point_at(combo, _tr("{0} is not one of the choices here.").format(
                    dv.display_name()))
            except Exception:
                pass
            return
        if on_selected is not None:
            on_selected(idx, dv)

    return install_view_drop(combo, _drop, hint=hint)
