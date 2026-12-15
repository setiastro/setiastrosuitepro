"""Focus-scoped hold-Space Before/After comparison for tool previews.

Add it to a tool that previews an edit of the open image; Space then shows
the original at the same zoom, pan and display stretch.

* The renderer draws one QImage/QPixmap: use CachedComparison. Pass every
  result through image(result) before scaling it, or, with item=, call
  show(result) instead of item.setPixmap(result). Call invalidate() when the
  tool switches to another document or source image.
* The renderer draws the pair itself: use HoldPreview with a
  show_before(bool) callback, check .held in the normal redraw path so zoom
  changes during the hold keep the original, and call release() before
  replacing the source image.

Wrap the preview's tooltip in compare_hint() so users can discover it.
"""

from PyQt6.QtCore import QCoreApplication, QEvent, QObject, Qt
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import QApplication


def compare_hint(tooltip=""):
    """Return tooltip with the translated "Hold Space to compare." hint added."""
    hint = QCoreApplication.translate("HoldPreview", "Hold Space to compare.")
    return f"{tooltip} {hint}" if tooltip else hint


class HoldPreview(QObject):
    """Call show_before(bool) while Space is held in an image preview.

    tool         the window that owns the preview; deactivating, hiding or
                 closing it releases the hold.
    preview      the scroll area or graphics view that takes keyboard focus.
    show_before  redraws the preview: True for the cached original, False
                 for the current result, at the same zoom, pan and stretch.
    can_compare  returns True once a processed result and its matching
                 original are available.
    surfaces     extra child widgets that receive clicks (e.g. a QLabel).

    The renderer owns the displayed pair and calls release() before replacing
    its source. Other controls in the tool keep their normal key handling.
    """

    def __init__(self, tool, preview, show_before, can_compare, *, surfaces=()):
        super().__init__(tool)
        self._tool = tool
        self._preview = preview
        viewport = preview.viewport() if hasattr(preview, "viewport") else None
        self._surfaces = tuple(w for w in (preview, viewport, *surfaces) if w is not None)
        self._show_before = show_before
        self._can_compare = can_compare
        self.held = False
        preview.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        for surface in self._surfaces:
            surface.installEventFilter(self)
        tool.installEventFilter(self)

    def release(self):
        if self.held:
            self.held = False
            self._show_before(False)

    def eventFilter(self, obj, event):
        kind = event.type()
        if kind in (QEvent.Type.FocusOut, QEvent.Type.WindowDeactivate,
                    QEvent.Type.Hide, QEvent.Type.Close):
            self.release()
        if obj is self._tool:
            return False
        if kind == QEvent.Type.MouseButtonPress:
            # Preview renderers can consume the click (panning, drawing,
            # sampling), so give the preview focus before forwarding it.
            self._preview.setFocus(Qt.FocusReason.MouseFocusReason)
            return False
        if kind not in (QEvent.Type.ShortcutOverride, QEvent.Type.KeyPress,
                        QEvent.Type.KeyRelease) or event.key() != Qt.Key.Key_Space:
            return False
        if kind == QEvent.Type.KeyRelease:
            if not self.held:
                return False
            if not event.isAutoRepeat():
                self.release()
        else:
            if (event.modifiers() != Qt.KeyboardModifier.NoModifier
                    or QApplication.focusWidget() not in self._surfaces
                    or not self._tool.isActiveWindow()
                    or not self._preview.isVisible()
                    or not self._can_compare()):
                return False
            if kind == QEvent.Type.KeyPress and not event.isAutoRepeat() and not self.held:
                self.held = True
                self._show_before(True)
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
