"""Separate touchpad scrolling from native pinch zoom in image previews."""
import math
import sys

from PyQt6 import sip
from PyQt6.QtCore import QEvent, QObject, QPoint, QSettings, Qt
from PyQt6.QtGui import QGuiApplication, QInputDevice, QWheelEvent
from PyQt6.QtWidgets import QAbstractScrollArea, QApplication, QGraphicsView

# Settings > Preferences: what touchpad / Magic Mouse scrolling does.
# "zoom" (default, as before 2.3.0) or "pan" (pinch or Cmd/Ctrl + scroll zooms).
TOUCHPAD_SCROLL_KEY = "view/touchpad_scroll"

# Depth of _deliver_wheel_steps: wheel events seen meanwhile are its own ticks.
_delivering = 0
# [receiver address, angle units carried toward the next zoom step]
_step_rest = [None, 0]

def platform_is_wayland():
    return  QGuiApplication.platformName().startswith('wayland')

def platform_is_xcb():
    return QGuiApplication.platformName().startswith('xcb')

def _device_is_touchpad(device):
    """Whether a wheel event's device can be trusted to mean a touchpad.

    Wayland: Qt can't see which device a wheel event came from. It tags every
    wheel event with the seat's primary pointing device, and when the
    compositor offers touchpad gestures (KWin, Mutter) the only device it
    registers is a placeholder "touchpad", so a mouse wheel reports
    DeviceType.TouchPad. Scroll phases and pixel deltas, which Wayland sends
    only for finger and continuous scrolling, still mark a real touchpad.

    X11: Qt also types any relative-motion device with "Rel Vert Wheel"
    valuators as a touchpad. That covers mice on the evdev driver, and
    Xwayland's relative pointer, which carries every scroll when Qt runs on
    X11 under a Wayland desktop. Those report a single touch point; a real
    touchpad's touch or gesture class reports several.
    """
    if device is None or device.type() != QInputDevice.DeviceType.TouchPad:
        return False
    if platform_is_wayland():
        return False
    if platform_is_xcb():
        return device.maximumPoints() > 1
    return True


def wheel_pixel_delta(event):
    """The wheel event's pixel delta, or a null QPoint where Qt's is not real.

    X11: Qt fills pixelDelta for any scroll device whose XInput scroll
    increment is over 15, and the libinput X driver uses 120 for mouse wheels
    as well as touchpads. Every wheel tick then carries a pixel delta that is
    just the wheel step, so it can't mark a touchpad or set a zoom speed.
    angleDelta is the reliable value there.
    """
    return QPoint() if platform_is_xcb() else event.pixelDelta()


def is_image_zoom_wheel(event):
    """Match bare vertical wheel and the existing Primary-wheel gesture."""
    modifiers = event.modifiers()
    return bool(event.angleDelta().y()) and (
        modifiers == Qt.KeyboardModifier.NoModifier
        or bool(modifiers & Qt.KeyboardModifier.ControlModifier)
    )


def _scroll_area(widget):
    while widget is not None:
        if isinstance(widget, QAbstractScrollArea):
            return widget
        widget = widget.parentWidget()
    return None


def _pan_target(widget):
    while widget is not None:
        pan = getattr(widget, 'pan_by', None)
        if callable(pan):
            return pan
        if isinstance(widget, QAbstractScrollArea):
            def scroll(delta):
                horizontal = widget.horizontalScrollBar()
                vertical = widget.verticalScrollBar()
                horizontal.setValue(horizontal.value() - delta.x())
                vertical.setValue(vertical.value() - delta.y())
            return scroll
        widget = widget.parentWidget()
    return None


class MiddleButtonPan(QObject):
    """Route middle drags to the preview's pan operation."""

    def __init__(self, viewport, *, owner=None):
        super().__init__(viewport if owner is None else owner)
        self._viewport = viewport
        self._position = None
        self._pan = None
        self._previous_cursor = None
        if owner is None:
            viewport.installEventFilter(self)

    def finish(self):
        if self._position is not None:
            self._position = self._pan = None
            if sip.isdeleted(self._viewport):
                self._previous_cursor = None
                return
            if self._previous_cursor is None:
                self._viewport.unsetCursor()
            else:
                self._viewport.setCursor(self._previous_cursor)
            self._previous_cursor = None

    def eventFilter(self, obj, event):
        kind = event.type()
        viewport = self._viewport
        if kind in (QEvent.Type.Hide, QEvent.Type.WindowDeactivate,
                    QEvent.Type.UngrabMouse):
            self.finish()
        if obj is not viewport or sip.isdeleted(viewport):
            return False
        return self.handle(event)

    def handle(self, event):
        kind = event.type()
        viewport = self._viewport
        middle = Qt.MouseButton.MiddleButton
        if kind in (QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonDblClick):
            if event.button() != middle or event.buttons() != middle:
                return False
            pan = _pan_target(viewport)
            if pan is None:
                return False
            if self._position is None and viewport.testAttribute(Qt.WidgetAttribute.WA_SetCursor):
                self._previous_cursor = viewport.cursor()
            self._pan = pan
            self._position = event.globalPosition().toPoint()
            viewport.setCursor(Qt.CursorShape.ClosedHandCursor)
        elif kind == QEvent.Type.MouseButtonRelease and event.button() == middle:
            if self._position is None:
                return False
            self.finish()
        elif kind == QEvent.Type.MouseMove and self._position is not None:
            if not event.buttons() & middle:
                self.finish()
                return False
            position = event.globalPosition().toPoint()
            self._pan(position - self._position)
            self._position = position
        else:
            return False
        event.accept()
        return True


def touchpad_scroll_pans():
    """Whether the user chose Pan for touchpad / Magic Mouse scrolling."""
    try:
        value = QSettings().value(TOUCHPAD_SCROLL_KEY, "zoom", type=str)
    except Exception:
        return False
    return str(value or "").strip().lower() == "pan"


def _scroll_pans(event):
    """Pan mode, without Cmd/Ctrl held (Cmd/Ctrl + scroll always zooms)."""
    return (touchpad_scroll_pans()
            and not event.modifiers() & Qt.KeyboardModifier.ControlModifier)


def is_touchpad_scroll(event):
    """Whether a wheel event is touchpad (or Magic Mouse) scrolling."""
    if _delivering:
        return False
    device = event.pointingDevice()
    phased = event.phase() != Qt.ScrollPhase.NoScrollPhase
    pixels = not wheel_pixel_delta(event).isNull()
    if pixels and (sys.platform == 'darwin' or platform_is_wayland()):
        # Cocoa also supplies pixel deltas for discrete wheels. Use scroll
        # phases to distinguish a continuous gesture from those wheel ticks.
        # A Magic Mouse scrolls with phases too (Qt: "trackpad or magic mouse").
        return phased or event.angleDelta().isNull()
    return phased or pixels or _device_is_touchpad(device)


def _zoom_steps(receiver, event):
    """Whole 120-unit wheel notches this scroll completes for receiver.

    A touchpad sends a stream of small deltas; zooming one full step per
    event would slam a preview to its zoom limit in one swipe.
    """
    key = sip.unwrapinstance(receiver)
    dy = event.angleDelta().y()
    if _step_rest[0] != key or event.phase() == Qt.ScrollPhase.ScrollBegin:
        _step_rest[0], _step_rest[1] = key, 0
    rest = _step_rest[1]
    if rest and dy and (rest > 0) != (dy > 0):
        rest = 0  # direction reversed: start a fresh notch
    rest += dy
    steps = int(rest / 120)
    _step_rest[1] = rest - steps * 120
    return max(-3, min(3, steps))


def _deliver_wheel_steps(receiver, event, steps):
    """Send receiver `steps` ordinary wheel notches, as a mouse wheel would."""
    global _delivering
    notch = QPoint(0, 120 if steps > 0 else -120)
    for _ in range(abs(steps)):
        if sip.isdeleted(receiver):
            return
        tick = QWheelEvent(event.position(), event.globalPosition(), QPoint(), notch,
                           event.buttons(), event.modifiers(),
                           Qt.ScrollPhase.NoScrollPhase, event.inverted())
        _delivering += 1
        try:
            QApplication.sendEvent(receiver, tick)
        finally:
            _delivering -= 1


def pan_touchpad(widget, event, *, receiver=None, smooth_zoom=False):
    """Route touchpad / Magic Mouse scrolling; True when it was handled here.

    Zoom (the default; Settings > Preferences) and Cmd/Ctrl + scroll in Pan
    mode: the scroll is summed into 120-unit notches and each whole notch
    reaches `receiver` as an ordinary wheel tick, so every preview zooms as
    it does for a mouse wheel. `smooth_zoom` callers (the image window) size
    their zoom from each event themselves and get the event back (False).
    macOS momentum after the fingers lift never zooms.
    Pan: two-finger scrolling moves the image.

    receiver: the widget the event was delivered to, when that isn't
    `widget` (or `widget`'s viewport for a scroll area).
    """
    if not is_touchpad_scroll(event):
        return False
    if not _scroll_pans(event):
        if event.phase() == Qt.ScrollPhase.ScrollMomentum:
            event.accept()
            return True
        if smooth_zoom:
            return False
        if receiver is None:
            receiver = widget.viewport() if isinstance(widget, QAbstractScrollArea) else widget
        steps = _zoom_steps(receiver, event)
        if steps:
            _deliver_wheel_steps(receiver, event, steps)
        event.accept()
        return True
    pan = _pan_target(widget)
    if pan is not None:
        delta = event.pixelDelta()
        if delta.isNull():
            area = _scroll_area(widget)
            angle = event.angleDelta()
            if area is None:
                delta = angle / 8
            else:
                delta = QPoint(
                    round(angle.x() / 120 * area.horizontalScrollBar().singleStep() * 3),
                    round(angle.y() / 120 * area.verticalScrollBar().singleStep() * 3),
                )
        if not delta.isNull():
            pan(delta)
    event.accept()
    return True


def view_native_gesture(event, zoom_by, *, sensitivity=1.0):
    """Native pinch support for image views without shared toolbar controls."""
    if event.type() != QEvent.Type.NativeGesture:
        return False
    kind = event.gestureType()
    if kind == Qt.NativeGestureType.ZoomNativeGesture:
        value = event.value()
        if math.isfinite(value) and value > -1 and value != 0:
            zoom_by(max(.1, min(10.0, 1.0 + value * sensitivity)))
    elif kind not in (Qt.NativeGestureType.BeginNativeGesture,
                      Qt.NativeGestureType.EndNativeGesture):
        return False
    event.accept()
    return True


def _zoom_at_pointer(obj, event, zoom):
    view = _scroll_area(obj)
    if not isinstance(view, QGraphicsView):
        zoom()
        return
    anchor = view.viewport().mapFromGlobal(obj.mapToGlobal(event.position().toPoint()))
    before = view.mapToScene(anchor)
    zoom()
    shift = view.mapFromScene(before) - anchor
    horizontal = view.horizontalScrollBar()
    vertical = view.verticalScrollBar()
    horizontal.setValue(horizontal.value() + shift.x())
    vertical.setValue(vertical.value() + shift.y())


def handle_preview_gesture(bar, obj, event):
    """Route wheel and touchpad input for a shared preview."""
    if event.type() == QEvent.Type.Wheel:
        if pan_touchpad(obj, event):
            bar._activate()
            # Zoom mode already left Fit through the wheel ticks it sent.
            if (callable(getattr(obj, 'pan_by', None)) and not event.pixelDelta().isNull()
                    and _scroll_pans(event)):
                bar._fit_mode = False
            return True

        delta = event.angleDelta().y()
        if not delta and event.angleDelta().isNull() and event.pixelDelta().isNull():
            event.accept()
            return True
        if event.modifiers() & bar._wheel_scroll_modifiers:
            return False
        if delta and not bar._wheel_buttons:
            # Let the renderer keep its wheel steps, anchors and modifiers.
            area = _scroll_area(obj)
            wheel_zooms = getattr(area, 'wheel_zooms', None)
            if wheel_zooms is None or wheel_zooms(event):
                bar._fit_mode = False
                bar._activate()
            return False
        if not bar._wheel_buttons or not is_image_zoom_wheel(event):
            return False
        bar.refresh()
        action = bar.actions_by_name['in' if delta > 0 else 'out']
        if action.isEnabled():
            _zoom_at_pointer(obj, event, action.trigger)
        event.accept()
        return True
    if event.type() != QEvent.Type.NativeGesture:
        return False
    kind = event.gestureType()
    if kind in (Qt.NativeGestureType.BeginNativeGesture,
                Qt.NativeGestureType.EndNativeGesture):
        bar._pinch_pending = 1.0
    elif kind == Qt.NativeGestureType.ZoomNativeGesture:
        value = event.value()
        if not math.isfinite(value) or value == 0 or value <= -1:
            event.accept()
            return True
        factor = max(.1, min(10.0, 1.0 + value))
        bar.refresh()
        action = bar.actions_by_name['in' if factor > 1 else 'out']
        if not action.isEnabled():
            event.accept()
            return True
        if bar._pinch_zoom is None and len(bar._viewports) == 1:
            target = obj.parentWidget() if isinstance(obj.parentWidget(), QGraphicsView) else obj
            if callable(getattr(target, 'zoom_by', None)):
                bar._pinch_zoom = target.zoom_by
        if bar._pinch_zoom is not None:
            _zoom_at_pointer(obj, event,
                             lambda: bar._run(lambda: bar._pinch_zoom(factor), False))
        else:
            # Keep existing rendering/resolution transitions and zoom limits.
            # Renderers without a continuous adapter use their normal buttons.
            pending = bar._pinch_pending * factor
            zooming_in = factor > 1
            name = 'in' if zooming_in else 'out'
            for _ in range(16):
                if (zooming_in and pending < 1.2) or (not zooming_in and pending > 1 / 1.2):
                    break
                previous = bar._scale()
                bar.actions_by_name[name].trigger()
                ratio = bar._scale() / previous if previous > 0 else 1
                if ratio == 1:
                    pending = 1.0
                    break
                pending /= ratio
                if (zooming_in and pending < 1 / 1.2) or (not zooming_in and pending > 1.2):
                    pending = 1.0
                    break
            bar._pinch_pending = pending
        bar.refresh()
    else:
        return False
    event.accept()
    return True
