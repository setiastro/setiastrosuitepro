"""Shared preview zoom controls and window-local keyboard shortcuts."""
import itertools
import math
import weakref

from PyQt6 import sip
from PyQt6.QtCore import QEvent, QKeyCombination, QTimer, Qt
from PyQt6.QtGui import QAction, QIcon, QKeySequence
from PyQt6.QtWidgets import (
    QAbstractScrollArea, QApplication, QBoxLayout, QGraphicsView, QHBoxLayout, QLabel,
    QScrollArea, QSplitter, QStackedWidget, QToolButton, QVBoxLayout, QWidget,
)

from .preview_gestures import MiddleButtonPan, handle_preview_gesture


class PreviewZoomBar(QWidget):
    """Adapt existing preview renderers without changing their image pipeline.

    Callbacks operate on the tool's own preview. Scale is measured in logical
    viewport pixels per source image pixel, as in the main image view.
    """

    _instances = weakref.WeakSet()
    _sequence = itertools.count()

    def __init__(self, host, viewport, *, zoom_in, zoom_out, actual, fit,
                 scale, reduced=None, pinch_zoom=None, wheel_buttons=False,
                 native_middle=False, auto_refit=True,
                 wheel_scroll_modifiers=Qt.KeyboardModifier.NoModifier):
        super().__init__(host)
        self._instances.add(self)
        self._order = next(self._sequence)
        self._host = host
        self._control_scopes = weakref.WeakSet([host])
        self._viewport = viewport
        self._viewports = [viewport]
        self._wheel_buttons = wheel_buttons
        self._wheel_scroll_modifiers = wheel_scroll_modifiers
        self._native_middle = native_middle
        self._middle_pans = {}
        if not native_middle:
            self._middle_pans[viewport] = MiddleButtonPan(viewport, owner=self)
        self._fit = fit
        self._scale = scale
        self._reduced = reduced
        self._pinch_zoom = pinch_zoom
        self._pinch_pending = 1.0
        self._fit_mode = True
        self._fit_pending = False
        self._auto_refit = auto_refit
        self._initial_fit_pending = True
        self.actions_by_name = {}
        self.buttons_by_name = {}
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        for name, text, tip, icon, keys, callback in (
            ('out', '−', self.tr('Zoom Out'), 'zoom-out',
             ('Ctrl+-',), zoom_out),
            ('in', '+', self.tr('Zoom In'), 'zoom-in',
             ('Ctrl++', 'Ctrl+=', 'Ctrl+Shift+=', 'Ctrl+Shift++'), zoom_in),
            ('actual', '100%', self.tr('Actual Size'), 'zoom-original',
             ('Ctrl+1',), actual),
            ('fit', self.tr('Fit'), self.tr('Fit to Preview'), 'zoom-fit-best',
             ('Ctrl+0',), fit),
        ):
            # The host registers shortcuts, but the bar owns their lifetime.
            action = QAction(QIcon.fromTheme(icon), text, self)
            action.setShortcuts([QKeySequence(key) for key in keys])
            action.setShortcutContext(
                Qt.ShortcutContext.WidgetWithChildrenShortcut
            )
            action.setAutoRepeat(name in ('in', 'out'))
            shortcut = action.shortcuts()[0].toString(
                QKeySequence.SequenceFormat.NativeText
            )
            action.setToolTip(f'{tip} ({shortcut})')
            host.addAction(action)
            def run(_checked=False, cb=callback, fitting=(name == 'fit')):
                self._run(cb, fitting)

            button = QToolButton(self)
            button.setText(text)
            button.setIcon(action.icon())
            button.setToolTip(action.toolTip())
            button.setToolButtonStyle(
                Qt.ToolButtonStyle.ToolButtonTextBesideIcon
            )
            button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            button.setAutoRepeat(name in ('in', 'out'))
            button.clicked.connect(run)
            action.triggered.connect(run)
            row.addWidget(button)
            self.actions_by_name[name] = action
            self.buttons_by_name[name] = button
        self.label = QLabel(self)
        row.addWidget(self.label)
        row.addStretch(1)
        self._ready = True
        QApplication.instance().installEventFilter(self)
        self._timer = QTimer(self)
        self._timer.setInterval(150)
        self._timer.timeout.connect(self.refresh)
        if self.isVisible():
            self._timer.start()
        self.refresh()
        QTimer.singleShot(0, self._refit)
        view = viewport.parentWidget()
        if isinstance(view, QGraphicsView):
            scene = view.scene() if callable(view.scene) else view.scene
            if scene is not None:
                scene.sceneRectChanged.connect(self._queue_refit)


    def showEvent(self, event):
        super().showEvent(event)
        self._timer.start()
        self.refresh()

    def hideEvent(self, event):
        self._timer.stop()
        super().hideEvent(event)

    @classmethod
    def insert(cls, host, viewport, *, position, **callbacks):
        """Insert a zoom bar at the recorded position in a box layout."""
        layout, index = position
        bar = cls(host, viewport, **callbacks)
        layout.insertWidget(index, bar)
        return bar

    @classmethod
    def under(cls, host, viewport, *, area=None, **callbacks):
        """Insert a zoom bar directly under the preview, aligned with it.

        area is the widget that shows the image; by default the scroll area
        or view that owns viewport, or the outer scroll area wrapping it.
        Every tool puts the bar here, so it is always in the same place.
        """
        bar = cls(host, viewport, **callbacks)
        bar.place_under(area if area is not None else preview_area(viewport, host))
        return bar

    def place_under(self, area):
        """Put this bar right under area, in area's own layout slot.

        In a vertical layout the bar goes right after area. Anywhere else
        area is moved into a new column (area, then the bar) that takes its
        place, with its size policy. Raises ValueError if area is not in a
        layout or splitter yet.
        """
        parent = area.parentWidget()
        layout, index = _layout_slot(parent.layout() if parent else None, area)
        if (isinstance(layout, QBoxLayout)
                and layout.direction() == QBoxLayout.Direction.TopToBottom):
            layout.insertWidget(index + 1, self)
            return
        # Anywhere else (a row, grid, splitter or stack) the preview and the
        # bar share a column that takes the preview's place.
        hidden = area.isHidden()  # a stack hides the page it removes
        # No parent yet: a splitter would append a new child as its last pane.
        column = QWidget()
        box = QVBoxLayout(column)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(layout.spacing() if layout is not None and layout.spacing() >= 0 else 6)
        if isinstance(parent, QSplitter):
            parent.replaceWidget(parent.indexOf(area), column)
        elif isinstance(parent, QStackedWidget):
            at = parent.indexOf(area)
            current = parent.currentWidget() is area
            parent.removeWidget(area)
            parent.insertWidget(at, column)
            if current:
                parent.setCurrentWidget(column)
        elif layout is not None:
            layout.replaceWidget(area, column)
        else:
            raise ValueError("place_under: the preview area is not in a layout")
        column.setSizePolicy(area.sizePolicy())
        box.addWidget(area, 1)
        box.addWidget(self)
        area.setHidden(hidden)
        column.show()

    def watch_viewport(self, viewport):
        """Keep fit mode in sync with an additional linked preview."""
        self._viewports.append(viewport)
        if not self._native_middle:
            self._middle_pans[viewport] = MiddleButtonPan(viewport, owner=self)

    def watch_controls(self, widget):
        """Route shortcuts from an explicitly linked detached editor window."""
        self._control_scopes.add(widget)
        for action in self.actions_by_name.values():
            widget.addAction(action)

    def _activate(self):
        self._host.window()._active_preview_zoom_bar = weakref.ref(self)

    def _run(self, callback, fitting):
        if not self.isEnabled():
            return
        self._activate()
        self._fit_mode = fitting
        callback()
        self.refresh()

    def refresh(self):
        if sip.isdeleted(self) or sip.isdeleted(self._host):
            return
        for name, button in self.buttons_by_name.items():
            self.actions_by_name[name].setEnabled(button.isEnabled())
        if not self.isVisible():
            return
        scale = self._scale()
        text = f'{scale * 100:.1f}%'
        if self._reduced is not None and self._reduced():
            text += ' · ' + self.tr('Reduced preview')
        self.label.setText(text)

    def _queue_refit(self, *_):
        if ((self._auto_refit or self._initial_fit_pending)
                and self._fit_mode and not self._fit_pending):
            self._fit_pending = True
            QTimer.singleShot(0, self._refit)

    def _refit(self):
        self._fit_pending = False
        if (not sip.isdeleted(self) and not sip.isdeleted(self._host)
                and self._fit_mode and self._has_visible_viewport()):
            self._initial_fit_pending = False
            self._fit()
            self.refresh()

    def _has_visible_viewport(self):
        return any(not sip.isdeleted(viewport) and viewport.isVisible()
                   for viewport in self._viewports)

    def _handles_keys(self, obj):
        # Embedded tools and multiple independent previews share a window.
        # Prefer the closest host, then the preview last used in that window.
        if not isinstance(obj, QWidget):
            return False
        candidates = []
        for bar in list(self._instances):
            if (sip.isdeleted(bar) or not getattr(bar, "_ready", False)
                    or sip.isdeleted(bar._host)):
                continue
            if not bar._has_visible_viewport():
                continue
            for scope in list(bar._control_scopes):
                if sip.isdeleted(scope) or scope.window() is not obj.window():
                    continue
                depth, parent = 0, obj
                while parent is not None and parent is not scope:
                    depth += 1
                    parent = parent.parentWidget()
                if parent is scope:
                    candidates.append((depth, bar._order, bar))
        if not candidates:
            return False
        nearest = min(item[0] for item in candidates)
        candidates = [item for item in candidates if item[0] == nearest]
        focused = [bar for _, _, bar in candidates
                   if any(obj is viewport or viewport.isAncestorOf(obj)
                          or obj is viewport.parentWidget()
                          for viewport in bar._viewports
                          if not sip.isdeleted(viewport))]
        if len(focused) == 1:
            return focused[0] is self
        active = getattr(obj.window(), '_active_preview_zoom_bar', None)
        active = active() if active is not None else None
        chosen = next((bar for _, _, bar in candidates if bar is active), None)
        return (chosen or min(candidates, key=lambda item: item[1])[2]) is self

    def eventFilter(self, obj, event):
        if (not getattr(self, "_ready", False)
                or sip.isdeleted(self._host)):
            return False
        if event.type() == QEvent.Type.EnabledChange:
            for name, button in self.buttons_by_name.items():
                if obj is button:
                    self.actions_by_name[name].setEnabled(button.isEnabled())
                    break
        # Qt Tool windows inherit their parent's WindowShortcuts. Reserve
        # preview keys before shortcut resolution to avoid ambiguous matches
        # with the main image window. Route only events inside this tool.
        key_events = (QEvent.Type.ShortcutOverride, QEvent.Type.KeyPress)
        if (event.type() in key_events
                and self._has_visible_viewport() and self._handles_keys(obj)):
            # Numeric-pad keys are the same zoom commands. Native backends
            # differ in whether shortcut matching removes KeypadModifier.
            combination = event.keyCombination().toCombined()
            combination &= ~Qt.KeyboardModifier.KeypadModifier.value
            sequence = QKeySequence(QKeyCombination.fromCombined(combination))
            self.refresh()
            for action in self.actions_by_name.values():
                if any(sequence.matches(key)
                       == QKeySequence.SequenceMatch.ExactMatch
                       for key in action.shortcuts()):
                    event.accept()
                    if event.type() == QEvent.Type.KeyPress:
                        if (action.isEnabled()
                                and (not event.isAutoRepeat()
                                     or action.autoRepeat())):
                            action.trigger()
                    return True
        kind = event.type()
        mouse_events = (QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonRelease,
                        QEvent.Type.MouseButtonDblClick, QEvent.Type.MouseMove)
        if kind == QEvent.Type.WindowDeactivate and obj is self._host.window():
            for pan in self._middle_pans.values():
                if not sip.isdeleted(pan):
                    pan.finish()
        if kind in (QEvent.Type.Hide, QEvent.Type.UngrabMouse):
            pan = self._middle_pans.get(obj)
            if pan is not None:
                pan.finish()
        if isinstance(obj, QWidget) and kind in (
                *mouse_events, QEvent.Type.Wheel, QEvent.Type.NativeGesture, QEvent.Type.FocusIn):
            for viewport in self._viewports:
                if sip.isdeleted(viewport):
                    continue
                if not (obj is viewport or viewport.isAncestorOf(obj)
                        or isinstance(obj, QAbstractScrollArea) and obj.viewport() is viewport):
                    continue
                if kind in (QEvent.Type.Wheel, QEvent.Type.NativeGesture):
                    if handle_preview_gesture(self, obj, event):
                        return True
                if kind in (QEvent.Type.MouseButtonPress, QEvent.Type.FocusIn):
                    self._activate()
                pan = self._middle_pans.get(viewport)
                if kind in mouse_events and pan is not None and pan.handle(event):
                    return True
                break
        if obj in self._viewports and event.type() in (QEvent.Type.Resize, QEvent.Type.Show):
            self._queue_refit()
        return False


def preview_area(viewport, host=None):
    """The widget that shows a preview: viewport's scroll area or view, or
    an outer scroll area the view sits in.

    The outermost such scroll area under host wins, so a tool that scrolls
    its controls and preview together must pass area= to under() instead.
    """
    area = viewport.parentWidget()
    if not isinstance(area, QAbstractScrollArea) or area.viewport() is not viewport:
        area = viewport
    parent = area.parentWidget()
    while parent is not None and parent is not host:
        inner = parent.widget() if isinstance(parent, QScrollArea) else None
        if inner is not None and (inner is area or inner.isAncestorOf(area)):
            area = parent
        parent = parent.parentWidget()
    return area


def _layout_slot(layout, widget):
    """Return (layout, index) of the layout that directly holds widget."""
    if layout is None:
        return None, -1
    index = layout.indexOf(widget)
    if index >= 0:
        return layout, index
    for i in range(layout.count()):
        child = layout.itemAt(i).layout()
        if child is not None:
            found = _layout_slot(child, widget)
            if found[0] is not None:
                return found
    return None, -1


def zoom_step(current, factor, minimum, maximum):
    """Clamp a step without reversing when Fit lies outside manual limits."""
    if factor <= 0 or not math.isfinite(factor):
        return current
    lower = minimum if current >= minimum else min(minimum, current * factor)
    return max(lower, min(max(maximum, current), current * factor))


def preview_ratio(preview, source):
    """Return preview pixels per source pixel for an array or base pixmap."""
    if preview is None or source is None:
        return 1.0
    width = (preview.shape[1] if hasattr(preview, 'shape')
             else preview.width())
    if width <= 0 or source.shape[1] <= 0:
        return 1.0
    return width / source.shape[1]
