#saspro/widgets/guide_hint.py
# SetiAstro Suite Pro  ·  Franklin Marek  ·  www.setiastro.com
"""
Take the user to the control they need next.

When a tool can't go on until the user does something ("draw a target
region", "pick a reference image"), a message box only says so; the user
still has to find the control and work out how to use it. point_at() goes
there instead: it brings the control's window forward, switches to its tab,
opens a hidden panel, scrolls it into view, focuses it, flashes an outline
round it and shows a short instruction in a bubble beside it.

    from setiastro.saspro.widgets.guide_hint import point_at

    if self._target is None:
        point_at(self.btn_pick_target,
                 self.tr("Click here, then drag a box round the object on the image."))
        return

The text says what to do and where, in the tool's own words. The bubble
closes after `msec`, on any click or key press, or when its control goes
away. One bubble at a time: a new point_at() closes the old one.
"""
from __future__ import annotations

from PyQt6.QtCore import QEvent, QObject, QPoint, QRect, Qt, QTimer
from PyQt6.QtGui import QColor, QPainter, QPen
from PyQt6.QtWidgets import (
    QApplication, QDockWidget, QFrame, QLabel, QMdiSubWindow, QScrollArea,
    QStackedWidget, QTabWidget, QVBoxLayout, QWidget,
)

from setiastro.saspro.widgets.theme_colors import CARD_RADIUS, theme_colors

_bubble: "_HintBubble | None" = None


def _alive(w) -> bool:
    try:
        from PyQt6 import sip
        return w is not None and not sip.isdeleted(w)
    except Exception:
        return w is not None


def reveal(widget: QWidget) -> None:
    """Make `widget` visible on screen: its window forward (an MDI subwindow
    made active), its tab current, its dock shown, scrolled into view."""
    if not _alive(widget):
        return
    child, p = widget, widget.parentWidget()
    while p is not None:
        try:
            if isinstance(p, QStackedWidget):
                tabs = p.parentWidget()
                if isinstance(tabs, QTabWidget):
                    tabs.setCurrentWidget(child)
                else:
                    p.setCurrentWidget(child)
            elif isinstance(p, QDockWidget) and not p.isVisible():
                p.show()
                p.raise_()
            elif isinstance(p, QMdiSubWindow):
                area = p.mdiArea()
                if p.isMinimized():
                    p.showNormal()
                if area is not None:
                    area.setActiveSubWindow(p)
        except Exception:
            pass
        child, p = p, p.parentWidget()

    win = widget.window()
    try:
        if win.isMinimized():
            win.showNormal()
        win.raise_()
        win.activateWindow()
    except Exception:
        pass

    p = widget.parentWidget()
    while p is not None:
        if isinstance(p, QScrollArea):
            try:
                p.ensureWidgetVisible(widget, 24, 24)
            except Exception:
                pass
        p = p.parentWidget()


class _Flash(QWidget):
    """An outline that pulses round a widget a few times, then goes."""

    _STEPS = 18            # ~1.6 s at 90 ms

    def __init__(self, target: QWidget):
        host = target.window()
        super().__init__(host)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground, True)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        m = 5
        top_left = target.mapTo(host, QPoint(0, 0))
        self.setGeometry(QRect(top_left, target.size()).adjusted(-m, -m, m, m))
        self._color = QColor(theme_colors().accent)
        self._step = 0
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(90)
        self.raise_()
        self.show()

    def _tick(self):
        self._step += 1
        if self._step >= self._STEPS:
            self._timer.stop()
            self.deleteLater()
            return
        self.update()

    def paintEvent(self, _ev):
        on = (self._step // 3) % 2 == 0          # three pulses
        if not on:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        c = QColor(self._color)
        c.setAlpha(230)
        p.setPen(QPen(c, 3))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRoundedRect(self.rect().adjusted(2, 2, -2, -2), CARD_RADIUS, CARD_RADIUS)
        p.end()


class _HintBubble(QFrame):
    """A small framed note next to a widget. It never takes focus."""

    def __init__(self, target: QWidget, text: str, msec: int):
        super().__init__(None, Qt.WindowType.ToolTip | Qt.WindowType.FramelessWindowHint)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        self._target = target
        c = theme_colors()
        self.setObjectName("GuideHintBubble")
        self.setStyleSheet(
            "#GuideHintBubble { background: %s; border: 2px solid %s; border-radius: %dpx; }"
            "#GuideHintBubble QLabel { color: %s; background: transparent; }"
            % (c.raised.name(), c.accent.name(), CARD_RADIUS, c.text.name()))
        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 8, 10, 8)
        lab = QLabel(text, self)
        lab.setTextFormat(Qt.TextFormat.PlainText)
        lab.setWordWrap(True)
        # a wrapped label sizes itself narrow; give it the text's own width
        # up to 380 px so a short hint stays on one or two lines
        widest = max((lab.fontMetrics().horizontalAdvance(s) for s in text.splitlines()), default=0)
        lab.setMinimumWidth(min(380, widest + 4))
        lab.setMaximumWidth(380)
        lay.addWidget(lab)
        self.adjustSize()
        self._place()

        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self.close)
        self._timer.start(max(1500, int(msec)))
        try:
            target.destroyed.connect(self.close)
        except Exception:
            pass
        QApplication.instance().installEventFilter(self)

    def _place(self):
        t = self._target
        below = t.mapToGlobal(QPoint(0, t.height() + 8))
        above = t.mapToGlobal(QPoint(0, -8 - self.height()))
        screen = t.screen() or QApplication.primaryScreen()
        area = screen.availableGeometry() if screen is not None else QRect(0, 0, 4000, 4000)
        pos = below if below.y() + self.height() <= area.bottom() else above
        x = min(max(pos.x(), area.left() + 4), area.right() - self.width() - 4)
        y = min(max(pos.y(), area.top() + 4), area.bottom() - self.height() - 4)
        self.move(x, y)

    def eventFilter(self, obj: QObject, ev: QEvent) -> bool:
        et = ev.type()
        if et in (QEvent.Type.MouseButtonPress, QEvent.Type.KeyPress, QEvent.Type.Wheel):
            QTimer.singleShot(0, self.close)
        elif et == QEvent.Type.Hide:
            if not _alive(self._target) or obj is self._target.window():
                QTimer.singleShot(0, self.close)
        return False

    def closeEvent(self, ev):
        global _bubble
        try:
            QApplication.instance().removeEventFilter(self)
        except Exception:
            pass
        if _bubble is self:
            _bubble = None
        super().closeEvent(ev)


def _close_bubble():
    global _bubble
    b, _bubble = _bubble, None
    if _alive(b):
        try:
            b.close()
        except Exception:
            pass


def point_at(widget: QWidget, text: str = "", *, msec: int = 7000) -> None:
    """Show the user `widget`: reveal() it, focus it, flash it, and (with
    `text`) put an instruction beside it. Safe to call from any slot."""
    _close_bubble()
    if not _alive(widget):
        return
    reveal(widget)
    try:
        if widget.focusPolicy() != Qt.FocusPolicy.NoFocus:
            widget.setFocus(Qt.FocusReason.OtherFocusReason)
    except Exception:
        pass

    def _show():
        global _bubble
        if not _alive(widget) or not widget.isVisible():
            return
        try:
            _Flash(widget)
        except Exception:
            pass
        if text:
            try:
                _bubble = _HintBubble(widget, text, msec)
                _bubble.show()
            except Exception:
                _bubble = None

    # after the window activation and tab switch have been laid out
    QTimer.singleShot(80, _show)
