#saspro/gui/dock_float_sizer.py
"""Floating panels get a sensible size, not the size they had docked.

Qt floats a docked panel at its docked size: pulling the System Log off the
bottom edge gave a window as wide as the screen, a side panel one as tall,
and a panel snapped to an edge by accident and pulled straight off again
came back huge. DockFloatSizer watches every panel the main window adds
(DockMixin.addDockWidget):

* Dragged off an edge: the moment it comes loose, a panel bigger than
  OVERSIZE of the screen either way shrinks to its last floating size (or a
  default, see shrink_target) and the drag carries on with the cursor on the
  same spot of its title bar. Dropping it on an edge still docks it: Qt's
  drop preview follows the cursor, not the window.
* Floated another way (double-click on its title bar, its float button): the
  same size, centred where it was.
* Resizing a floating panel remembers that size for next time, across
  sessions (ui/dock_float_size/<objectName>).

Layout restores are left alone (main window sets _restoring_layout): a
floating panel saved at a size the user chose comes back at that size.

How the drag is kept: Qt moves a dragged panel to (cursor - press point),
with the press point taken while it was docked, so a smaller panel would
trail far behind the cursor. The event filter lets Qt handle each mouse move
itself (unplug, drop preview, its move) and then moves the panel to the
cursor with the shrunk offset, in the same handler, so only the final
position is ever drawn.
"""
from __future__ import annotations

from PyQt6.QtCore import QObject, QEvent, QPoint, QRect, QSize, Qt, QTimer, QSettings, QMargins
from PyQt6.QtGui import QGuiApplication
from PyQt6.QtWidgets import QDockWidget

OVERSIZE = 0.6      # floating bigger than this share of the screen either way: shrink
MAX_SHARE_W = 0.5   # default floating size: at most this share of the screen ...
MAX_SHARE_H = 0.55
MIN_SHARE = 0.3     # ... and at least this share (and the panel's own minimum)
REMEMBER_MAX = 0.9  # a remembered size this close to the whole screen is a docked size, not a choice
REMEMBER_MIN = QSize(160, 80)   # nor is one this small (Qt's size for a never-shown panel)
SIZE_KEY = "ui/dock_float_size/"
_SETTLED = "_sas_float_settled"   # dock property: floating at a size the user owns
_WATCHED = "_sas_float_watched"

_TITLE_MARGIN = 40  # keep the cursor at least this far inside the title bar ends


def shrink_target(cur: QSize, hint: QSize, min_hint: QSize, avail: QSize,
                  remembered: QSize | None = None) -> QSize | None:
    """The floating size for a panel that came loose at ``cur``, on a screen
    with ``avail`` free; None when ``cur`` is fine as it is.

    The last floating size wins when there is one. Otherwise only the
    oversized direction changes: to the panel's own preferred size, kept
    between MIN_SHARE and MAX_SHARE_* of the screen and never below its
    minimum."""
    aw, ah = max(1, avail.width()), max(1, avail.height())
    over_w = cur.width() > OVERSIZE * aw
    over_h = cur.height() > OVERSIZE * ah
    if not (over_w or over_h):
        return None
    mw, mh = max(0, min_hint.width()), max(0, min_hint.height())
    if remembered is not None and remembered.width() > 0 and remembered.height() > 0:
        w = min(remembered.width(), int(0.95 * aw))
        h = min(remembered.height(), int(0.95 * ah))
        return QSize(max(w, mw), max(h, mh))

    def clamp(v, screen, share_hi, m):
        lo = max(m, int(MIN_SHARE * screen))
        hi = max(int(share_hi * screen), lo)
        return min(max(int(v), lo), hi)

    w = clamp(hint.width(), aw, MAX_SHARE_W, mw) if over_w else cur.width()
    h = clamp(hint.height(), ah, MAX_SHARE_H, mh) if over_h else cur.height()
    return QSize(w, h)


def usable_size(size, min_hint: QSize, avail: QSize) -> bool:
    """Whether ``size`` is worth remembering as a panel's floating size: not
    below the panel's minimum or REMEMBER_MIN, not REMEMBER_MAX of the screen
    or more. A layout restore floats hidden panels at Qt's placeholder size,
    and a panel floated before this module existed came off at its docked
    size; neither is a size anyone chose."""
    if not isinstance(size, QSize):
        return False
    w, h = size.width(), size.height()
    if w < max(min_hint.width(), REMEMBER_MIN.width()) or h < max(min_hint.height(), REMEMBER_MIN.height()):
        return False
    return w < REMEMBER_MAX * max(1, avail.width()) and h < REMEMBER_MAX * max(1, avail.height())


def drag_offset(press: QPoint, old_w: int, new_w: int, new_h: int) -> QPoint:
    """Where the cursor sits on a panel shrunk from ``old_w`` to ``new_w``
    wide mid-drag: the same spot when that still fits, else the same share
    of the width; always inside the title bar's ends."""
    x = press.x()
    if x > new_w - _TITLE_MARGIN:
        x = round(press.x() * new_w / max(1, old_w))
        x = max(min(_TITLE_MARGIN, new_w // 2), min(x, new_w - _TITLE_MARGIN))
    y = max(0, min(press.y(), new_h - 10))
    return QPoint(x, y)


class DockFloatSizer(QObject):
    """One per main window; see the module docstring."""

    def __init__(self, main):
        super().__init__(main)
        self._main = main
        self._armed = None        # docked panel the left button went down on
        self._press = None        # that press, in the panel's coordinates
        self._moving = None       # panel whose mouse move Qt is handling right now
        self._drag = None         # {"dock", "off"}: a shrunk panel being dragged
        self._busy = False        # our own resize / move

    # -- setup -----------------------------------------------------------------
    def watch(self, dock) -> None:
        if not isinstance(dock, QDockWidget) or dock.property(_WATCHED):
            return
        dock.setProperty(_WATCHED, True)
        dock.installEventFilter(self)
        dock.topLevelChanged.connect(lambda floating, d=dock: self._on_top_level(d, floating))
        if dock.isFloating():
            dock.setProperty(_SETTLED, True)

    # -- events ----------------------------------------------------------------
    def eventFilter(self, obj, ev):
        if not isinstance(obj, QDockWidget):
            return False
        try:
            t = ev.type()
            if t == QEvent.Type.MouseButtonPress:
                if ev.button() == Qt.MouseButton.LeftButton and not obj.isFloating():
                    self._armed = obj
                    self._press = ev.position().toPoint()
                return False
            if t == QEvent.Type.MouseMove:
                return self._on_mouse_move(obj, ev)
            if t == QEvent.Type.MouseButtonRelease:
                if self._armed is obj or self._dragging(obj):
                    self._armed = None
                    QTimer.singleShot(0, lambda d=obj: self._drag_finished(d))
                return False
            if t == QEvent.Type.Resize and ev.spontaneous():
                # from the window system = the user dragging the edge of the
                # floating window; resizes made in code (restores, re-docking,
                # our own shrink) are not choices to remember
                self._remember_if_settled(obj)
        except Exception:
            return False
        return False

    def _dragging(self, dock) -> bool:
        return self._drag is not None and self._drag["dock"] is dock

    def _on_mouse_move(self, dock, ev) -> bool:
        if not (ev.buttons() & Qt.MouseButton.LeftButton):
            if self._dragging(dock):
                self._drag_finished(dock)
            if self._armed is dock:
                self._armed = None
            return False
        if self._armed is not dock and not self._dragging(dock):
            return False
        # Qt's own handling first: it may unplug the panel (topLevelChanged
        # fires inside, see _on_top_level), shows the drop preview and moves it.
        self._moving = dock
        try:
            dock.event(ev)
        except RuntimeError:
            return False      # not a Python-made panel: leave it all to Qt
        finally:
            self._moving = None
        if self._dragging(dock):
            self._place(dock, ev.globalPosition().toPoint())
        return True

    def _on_top_level(self, dock, floating: bool) -> None:
        try:
            if not floating:
                dock.setProperty(_SETTLED, False)
                if self._dragging(dock):
                    self._drag = None
                return
            if getattr(self._main, "_restoring_layout", False):
                self._settle(dock)
                return
            if self._moving is dock:
                # Torn off by a drag. Qt moves it under the cursor right after
                # this returns; _place then puts it where the cursor belongs.
                target = self._target(dock, dock.frameGeometry().center())
                if target is None:
                    self._settle(dock)
                    return
                press = self._press if self._press is not None else QPoint(_TITLE_MARGIN, 8)
                off = drag_offset(press, dock.width(), target.width(), target.height())
                self._resize(dock, target)
                self._drag = {"dock": dock, "off": off}
                return
            # Double-click on the title bar, the float button, or code: let Qt
            # finish placing it first.
            QTimer.singleShot(0, lambda d=dock: self._shrink_in_place(d))
        except Exception:
            pass

    # -- placing ---------------------------------------------------------------
    def _place(self, dock, cursor: QPoint) -> None:
        """Panel's frame to the cursor minus the drag offset (Qt's own drag
        arithmetic, with our offset)."""
        m = self._margins(dock)
        tl = cursor - self._drag["off"] - QPoint(m.left(), m.top())
        if dock.pos() != tl:
            self._busy = True
            try:
                dock.move(tl)
            finally:
                self._busy = False

    def _drag_finished(self, dock) -> None:
        if self._dragging(dock):
            self._drag = None
        try:
            if dock.isFloating() and not dock.property(_SETTLED):
                self._settle(dock)
        except RuntimeError:
            pass

    def _shrink_in_place(self, dock) -> None:
        try:
            if not dock.isFloating() or dock.property(_SETTLED):
                return
            fg = dock.frameGeometry()
            target = self._target(dock, fg.center())
            if target is not None:
                self._resize(dock, target)
                nf = dock.frameGeometry()
                avail = self._avail(fg.center(), dock)
                x = fg.center().x() - nf.width() // 2
                y = fg.top()
                x = max(avail.left(), min(x, avail.right() + 1 - nf.width()))
                y = max(avail.top(), min(y, avail.bottom() + 1 - nf.height()))
                self._busy = True
                try:
                    dock.move(x, y)
                finally:
                    self._busy = False
            self._settle(dock)
        except RuntimeError:
            pass

    def _resize(self, dock, size: QSize) -> None:
        self._busy = True
        try:
            dock.resize(size)
        finally:
            self._busy = False

    # -- sizes -----------------------------------------------------------------
    def _target(self, dock, point: QPoint) -> QSize | None:
        return shrink_target(dock.size(), dock.sizeHint(), dock.minimumSizeHint(),
                             self._avail(point, dock).size(), self._remembered(dock))

    @staticmethod
    def _avail(point: QPoint, dock) -> QRect:
        scr = QGuiApplication.screenAt(point)
        if scr is None:
            try:
                scr = dock.screen()
            except Exception:
                scr = None
        if scr is None:
            scr = QGuiApplication.primaryScreen()
        return scr.availableGeometry() if scr is not None else QRect(0, 0, 1920, 1080)

    @staticmethod
    def _margins(dock) -> QMargins:
        try:
            wh = dock.windowHandle()
            return wh.frameMargins() if wh is not None else QMargins()
        except Exception:
            return QMargins()

    def _settings(self):
        s = getattr(self._main, "settings", None)
        return s if isinstance(s, QSettings) else QSettings()

    def _usable(self, dock, size) -> bool:
        avail = self._avail(dock.frameGeometry().center(), dock)
        return usable_size(size, dock.minimumSizeHint(), avail.size())

    def _remembered(self, dock) -> QSize | None:
        name = dock.objectName()
        if not name:
            return None
        try:
            s = self._settings()
            v = s.value(SIZE_KEY + name, None)
            if v is None:
                return None
            if self._usable(dock, v):
                return v
            s.remove(SIZE_KEY + name)    # a docked or placeholder size: forget it
        except Exception:
            pass
        return None

    def _settle(self, dock) -> None:
        # No size is stored here: a restore floats hidden panels at Qt's
        # placeholder size, so only sizes the user resizes to are remembered.
        dock.setProperty(_SETTLED, True)

    def _remember_if_settled(self, dock) -> None:
        if self._busy or self._dragging(dock):
            return
        if dock.isFloating() and dock.property(_SETTLED) and dock.isVisible():
            self._store(dock)

    def _store(self, dock) -> None:
        name = dock.objectName()
        sz = dock.size()
        if name and self._usable(dock, sz):
            try:
                self._settings().setValue(SIZE_KEY + name, sz)
            except Exception:
                pass
