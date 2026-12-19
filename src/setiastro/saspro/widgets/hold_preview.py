"""Hold-Space Before/After comparison for tool previews.

Add it to a tool that previews an edit of the open image; Space then shows
the original at the same zoom, pan and display stretch, wherever the focus
is in the tool's window. Only fields that take typed text keep Space, and
buttons, check boxes, lists and combo boxes reached with Tab.

* The renderer draws one QImage/QPixmap: use CachedComparison. Pass every
  result through image(result) before scaling it, or, with item=, call
  show(result) instead of item.setPixmap(result). Call invalidate() when the
  tool switches to another document or source image.
* The renderer draws the pair itself: use HoldPreview with a
  show_before(bool) callback, check .held in the normal redraw path so zoom
  changes during the hold keep the original, and call release() before
  replacing the source image.

While Space is held, a translated "Original" badge marks the preview.
Wrap the preview's tooltip in compare_hint() so users can discover it, and
pass windows that the tool detaches from itself to watch_controls().
"""

from PyQt6 import sip
from PyQt6.QtCore import QCoreApplication, QEvent, QObject, QPoint, Qt
from PyQt6.QtGui import QDoubleValidator, QImage, QIntValidator, QPixmap
from PyQt6.QtWidgets import (QAbstractButton, QAbstractItemView, QAbstractScrollArea,
                             QAbstractSpinBox, QApplication, QComboBox, QLabel, QLineEdit,
                             QPlainTextEdit, QScrollArea, QTextEdit)

_KEY_EVENTS = (QEvent.Type.ShortcutOverride, QEvent.Type.KeyPress, QEvent.Type.KeyRelease)
_END_EVENTS = (QEvent.Type.WindowDeactivate, QEvent.Type.Hide, QEvent.Type.Close)
# Every event type eventFilter acts on; the app-wide filter skips the rest.
_FILTERED = frozenset(_KEY_EVENTS + _END_EVENTS + (
    QEvent.Type.Show, QEvent.Type.Move, QEvent.Type.MouseButtonPress))
# Readable over any image and in both themes, like the Layers split labels.
_BADGE_STYLE = ("background-color: rgba(0, 0, 0, 160); color: white; font-weight: bold;"
                " padding: 3px 8px; border-radius: 4px;")
_BADGE_POS = QPoint(8, 8)


def compare_hint(tooltip=""):
    """Return tooltip with the translated "Hold Space to compare." hint added."""
    hint = QCoreApplication.translate("HoldPreview", "Hold Space to compare.")
    return f"{tooltip} {hint}" if tooltip else hint


def _takes_text(widget):
    """True for a focused field where Space types a character.

    Numeric fields (spin boxes and line edits with a numeric validator)
    reject a space, so Space compares there too.
    """
    if isinstance(widget, (QTextEdit, QPlainTextEdit)):
        return not widget.isReadOnly()
    if isinstance(widget, QComboBox):
        return widget.isEditable()
    if isinstance(widget, QLineEdit):
        owner = widget.parentWidget()
        if widget.isReadOnly() or isinstance(owner, QAbstractSpinBox):
            return False
        if isinstance(owner, QComboBox):
            return owner.isEditable()
        return not isinstance(widget.validator(), (QIntValidator, QDoubleValidator))
    return False


def _reached_by_tab(widget):
    """True for a control the user moved to with Tab, where Space operates it.

    Qt sets WA_KeyboardFocusChange on the window after Tab or Shift+Tab and
    clears it when the focus moves by mouse, so a control the user clicked
    still compares. Sliders and spin boxes have no Space action and compare.
    """
    return (isinstance(widget, (QAbstractButton, QAbstractItemView, QComboBox))
            and widget.window().testAttribute(Qt.WidgetAttribute.WA_KeyboardFocusChange))


class HoldPreview(QObject):
    """Call show_before(bool) while Space is held in a tool's window.

    tool         the window that owns the preview. Space compares while the
                 focus is anywhere in it, except in a field that takes typed
                 text. Deactivating, hiding or closing it releases the hold.
    preview      the scroll area or graphics view that shows the result.
    show_before  redraws the preview: True for the cached original, False
                 for the current result, at the same zoom, pan and stretch.
    can_compare  returns True once a processed result and its matching
                 original are available.
    surfaces     extra child widgets that receive clicks (e.g. a QLabel).

    Space never reaches the tool's other controls, so it does not click a
    focused button or toggle a check box. On the preview itself, Space goes
    on to the preview while can_compare() is False (Space+drag panning).
    The renderer owns the displayed pair and calls release() before
    replacing its source.
    """

    def __init__(self, tool, preview, show_before, can_compare, *, surfaces=()):
        super().__init__(tool)
        self._tool = tool
        self._preview = preview
        viewport = preview.viewport() if hasattr(preview, "viewport") else None
        self._surfaces = tuple(w for w in (preview, viewport, *surfaces) if w is not None)
        self._scopes = [tool]
        self._show_before = show_before
        self._can_compare = can_compare
        self._space_down = False
        self._app_filter = False
        self._badge = None
        self.held = False
        preview.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        for surface in self._surfaces:
            surface.installEventFilter(self)
        tool.installEventFilter(self)
        if tool.isVisible():
            self._watch_keys(True)

    def watch_controls(self, window):
        """Let Space compare while the focus is in a window the tool detached."""
        # Forget windows that were detached earlier and have been deleted since.
        self._scopes = [scope for scope in self._scopes if not sip.isdeleted(scope)]
        if window not in self._scopes:
            self._scopes.append(window)
            window.installEventFilter(self)

    def release(self):
        if self.held:
            self.held = False
            self._mark(False)
            self._show_before(False)

    def _hold(self):
        self.held = True
        self._mark(True)
        self._show_before(True)

    def _badge_host(self):
        # The visible area of the preview: its viewport, or the viewport of a
        # scroll area the preview sits in (WaveScale wraps its view in one).
        host = self._preview
        if isinstance(host, QAbstractScrollArea):
            host = host.viewport()
        parent = self._preview.parentWidget()
        while parent is not None and parent is not self._tool:
            inner = parent.widget() if isinstance(parent, QScrollArea) else None
            if inner is not None and (inner is self._preview or inner.isAncestorOf(self._preview)):
                host = parent.viewport()
            parent = parent.parentWidget()
        return host

    def _mark(self, on):
        """Show or hide the "Original" badge in the preview's top-left corner."""
        badge = self._badge
        if badge is not None and sip.isdeleted(badge):
            badge = self._badge = None
        if not on:
            if badge is not None:
                badge.hide()
            return
        if badge is None:
            badge = self._badge = QLabel(
                QCoreApplication.translate("HoldPreview", "Original"), self._badge_host())
            badge.setObjectName("holdPreviewBadge")
            badge.setStyleSheet(_BADGE_STYLE)
            badge.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
            badge.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            badge.adjustSize()
            # A QGraphicsView pans with QWidget.scroll(), which moves the
            # viewport's children too; the Move event puts it back.
            badge.installEventFilter(self)
        badge.move(_BADGE_POS)
        badge.raise_()
        badge.show()

    def _end(self):
        self._space_down = False
        self.release()

    def _watch_keys(self, on):
        # Key events go to the focused control, not to the tool, so Space is
        # filtered for the whole application while the tool is shown.
        app = QApplication.instance()
        if app is not None and on != self._app_filter:
            self._app_filter = on
            if on:
                app.installEventFilter(self)
            else:
                app.removeEventFilter(self)

    def _in_scope(self, widget):
        return widget is not None and any(
            not sip.isdeleted(scope) and (scope is widget or scope.isAncestorOf(widget))
            for scope in self._scopes)

    def eventFilter(self, obj, event):
        kind = event.type()
        if kind not in _FILTERED:
            return False  # most events in the app: paint, timers, mouse moves
        if kind == QEvent.Type.Move and obj is self._badge and obj.pos() != _BADGE_POS:
            obj.move(_BADGE_POS)
            return False
        if kind in _KEY_EVENTS:
            return event.key() == Qt.Key.Key_Space and self._space(kind, event)
        if kind in _END_EVENTS and (obj in self._scopes or obj in self._surfaces):
            self._end()
        if obj is self._tool and kind in (QEvent.Type.Show, QEvent.Type.Hide):
            self._watch_keys(kind == QEvent.Type.Show)
        elif kind == QEvent.Type.MouseButtonPress and obj in self._surfaces:
            # Preview renderers can consume the click (panning, drawing,
            # sampling), so give the preview focus before forwarding it.
            self._preview.setFocus(Qt.FocusReason.MouseFocusReason)
        return False

    def _space(self, kind, event):
        if kind == QEvent.Type.KeyRelease:
            if not self._space_down:
                return False
            if not event.isAutoRepeat():
                self._end()
        elif not self._space_down:
            if (event.modifiers() != Qt.KeyboardModifier.NoModifier
                    or not self._preview.isVisible()):
                return False
            # Not "or": an empty combo box or list widget is falsy (len 0).
            focus = QApplication.focusWidget()
            if focus is None:
                focus = QApplication.activeWindow()
            if not self._in_scope(focus) or _takes_text(focus) or _reached_by_tab(focus):
                return False
            compare = bool(self._can_compare())
            if not compare and focus in self._surfaces:
                return False
            # A repeat without our press still must not open a combo box.
            if kind == QEvent.Type.KeyPress and not event.isAutoRepeat():
                self._space_down = True
                if compare and not self.held:
                    self._hold()
        event.accept()
        return True


class CachedComparison(HoldPreview):
    """Hold Space for renderers that draw one result QImage or QPixmap.

    The renderer passes the image it is about to draw through image(result)
    and draws whatever comes back. While Space is held that is the original,
    rendered once by before_image() and scaled to the result's size, so zoom
    and pan stay the same. Results arriving during the hold are remembered and
    appear on release. source_key() returns a tuple naming the original (for
    example the source array and the display-stretch setting); arrays and
    other objects are compared by identity, plain values by equality, and the
    cached original is rebuilt when the key changes. redraw() draws the
    remembered result again; with item (a QGraphicsPixmapItem) it defaults
    to show(), which renderers then call instead of item.setPixmap().
    """

    def __init__(self, tool, preview, before_image, redraw=None, *, item=None,
                 source_key=None, can_compare=None, surfaces=()):
        self._before_image = before_image
        self._item = item
        self._redraw = redraw or (lambda: self.show(self.result))
        self._source_key = source_key or (lambda: None)
        self._extra_check = can_compare
        self._original = self._scaled = self._key = None
        self.result = None
        super().__init__(tool, preview, self._changed, self._can_compare_result,
                         surfaces=surfaces)

    def _can_compare_result(self):
        if self.result is None or self.result.isNull():
            return False
        return self._extra_check() if self._extra_check is not None else True

    def _changed(self, _before):
        self._redraw()

    def show(self, result):
        """Draw result on the QGraphicsPixmapItem given as item."""
        self._item.setPixmap(self.image(result) if result is not None else QPixmap())

    def invalidate(self):
        """Drop the cached original, e.g. after the source image changed."""
        self.release()
        self._original = self._scaled = self._key = self.result = None

    def image(self, result):
        self.result = result
        if not self.held or result is None or result.isNull():
            return result
        key = self._source_key()
        if self._original is None or not _same_key(key, self._key):
            self._original, self._scaled, self._key = self._before_image(), None, key
        original = self._original
        if original is None or original.isNull():
            return result
        if isinstance(result, QPixmap) and isinstance(original, QImage):
            original = self._original = QPixmap.fromImage(original)
        elif isinstance(result, QImage) and isinstance(original, QPixmap):
            original = self._original = original.toImage()
        if original.size() == result.size():
            return original
        if (self._scaled is None or self._scaled.size() != result.size()
                or type(self._scaled) is not type(result)):
            self._scaled = original.scaled(
                result.size(), Qt.AspectRatioMode.IgnoreAspectRatio,
                Qt.TransformationMode.SmoothTransformation)
        return self._scaled


def _same_key(a, b):
    if a is b:
        return True
    if not isinstance(a, tuple) or not isinstance(b, tuple) or len(a) != len(b):
        return False
    return all(x is y or (isinstance(x, (bool, int, float, str, type(None)))
                          and type(x) is type(y) and x == y)
               for x, y in zip(a, b))
