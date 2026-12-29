#saspro/widgets/wheel_guard.py
# SetiAstro Suite Pro  ·  Franklin Marek  ·  www.setiastro.com
"""
The mouse wheel changes a spin box, drop-down or slider only after you
click it, app-wide.

Qt lets the wheel edit whatever control is under the pointer, focused or
not, so scrolling a tool's settings column or Preferences changed values on
the way past. install() puts one event filter on the application:

  * A control is "armed" when you click it (also when it already had
    focus) or it takes focus from Tab or a shortcut. Focus Qt hands out by
    itself (a dialog opening on its first control, code calling setFocus)
    does not arm it. Focus leaving for a popup (a drop-down's own list, a
    context menu) or the window losing and regaining activation keeps
    whatever state the control had; any other focus loss disarms it.
  * The wheel over an unarmed control is passed on to what is behind it,
    so the panel or list scrolls instead.
  * Spin boxes and drop-downs get StrongFocus instead of Qt's WheelFocus,
    so one wheel tick can't focus them and the next one edit them.

Left alone: scroll bars, image views and every other widget; a control with
the property ``sasWheelFree`` set True; and everything when Preferences >
"Mouse wheel changes values" is "Whenever the pointer is over it"
(QSettings ``ui/wheel_edits_values`` = "hover").
"""
from __future__ import annotations

from PyQt6.QtCore import QEvent, QObject, QSettings, Qt
from PyQt6.QtWidgets import (
    QAbstractSlider, QAbstractSpinBox, QApplication, QComboBox, QLineEdit,
    QScrollBar, QWidget,
)

WHEEL_MODE_KEY = "ui/wheel_edits_values"   # "click" (default) | "hover"
FREE_PROPERTY = "sasWheelFree"             # True on a control: wheel always edits it
_ARMED = "_sasWheelArmed"

_E = QEvent.Type
_R = Qt.FocusReason
_TYPES = frozenset((_E.Wheel, _E.MouseButtonPress, _E.FocusIn, _E.FocusOut, _E.Polish))
_ARMING = frozenset((_R.MouseFocusReason, _R.TabFocusReason,
                     _R.BacktabFocusReason, _R.ShortcutFocusReason))
# Focus that leaves and comes back on its own: keep the control's state.
_KEEP = frozenset((_R.PopupFocusReason, _R.ActiveWindowFocusReason,
                   _R.MenuBarFocusReason))

_filter = None
_hover = False


def _read_mode() -> bool:
    try:
        value = QSettings().value(WHEEL_MODE_KEY, "click", type=str)
    except Exception:
        return False
    return str(value or "").strip().lower() == "hover"


def refresh() -> None:
    """Re-read the Preferences choice (call after saving it)."""
    global _hover
    _hover = _read_mode()


def _guarded(w) -> bool:
    return (isinstance(w, (QAbstractSpinBox, QComboBox, QAbstractSlider))
            and not isinstance(w, QScrollBar))


def _control_for(obj):
    """The guarded control obj is, or the one whose text field it is (the
    line edit inside a spin box or an editable drop-down)."""
    if not isinstance(obj, QWidget):
        return None
    if _guarded(obj):
        return obj
    parent = obj.parentWidget()
    if (parent is not None and _guarded(parent)
            and (isinstance(obj, QLineEdit) or parent.focusProxy() is obj)):
        return parent
    return None


class _WheelGuard(QObject):
    def eventFilter(self, obj, ev):
        try:
            t = ev.type()
            if t not in _TYPES:
                return False
            if t == _E.Wheel:
                if (_hover or not _guarded(obj) or obj.property(FREE_PROPERTY)
                        or (obj.hasFocus() and obj.property(_ARMED))):
                    return False
                # Not ours to edit: ignored, the wheel goes on to the parent
                # (the scroll area's viewport), so the panel scrolls.
                ev.ignore()
                return True
            if t == _E.MouseButtonPress:
                # A click on a control that already has focus (a dialog
                # opens on its first one) sends no FocusIn, so arm here.
                ctrl = _control_for(obj)
                if ctrl is not None:
                    ctrl.setProperty(_ARMED, True)
                return False
            if t == _E.Polish:
                if (not _hover and _guarded(obj)
                        and obj.focusPolicy() == Qt.FocusPolicy.WheelFocus):
                    obj.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
                return False
            reason = ev.reason()
            if reason in _KEEP:
                return False
            if t == _E.FocusOut and QApplication.activePopupWidget() is not None:
                # A drop-down's list takes focus twice as it opens (Popup,
                # then Other): neither is the user leaving the control.
                return False
            ctrl = _control_for(obj)
            if ctrl is not None:
                ctrl.setProperty(_ARMED, t == _E.FocusIn and reason in _ARMING)
        except Exception:
            pass
        return False


def install() -> None:
    """Install the filter once (idempotent)."""
    global _filter
    app = QApplication.instance()
    if app is None or _filter is not None:
        return
    refresh()
    _filter = _WheelGuard(app)
    app.installEventFilter(_filter)
