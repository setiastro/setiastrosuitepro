# src/setiastro/saspro/widgets/theme_colors.py
# SetiAstro Suite Pro  ·  Franklin Marek  ·  www.setiastro.com
"""
The colours of SASpro's own panels (the start panel, Welcome and Setup, the
setup reminder, the tip bar, the First Steps card), all from the theme's
palette, so they look like the rest of SASpro in Gray, Dark, Light and Custom
and change with it.

A panel is the theme's window colour with a thin border; tiles, buttons and
rows on it are a shade off that; the one thing to press first is the theme's
selection colour. Read the colours when building the style sheet or painting,
never once at import, and build the sheet again on a palette change:

    def changeEvent(self, ev):
        if ev.type() in PALETTE_EVENTS:
            restyle(self, self._style())
        super().changeEvent(ev)
"""
from __future__ import annotations

from types import SimpleNamespace

from PyQt6.QtCore import QEvent, QObject
from PyQt6.QtGui import QColor, QPalette
from PyQt6.QtWidgets import QApplication

CARD_RADIUS = 6           # a panel or card
CONTROL_RADIUS = 4        # a tile, button or row on one

PALETTE_EVENTS = (QEvent.Type.PaletteChange, QEvent.Type.ApplicationPaletteChange)

# A view whose image has an active mask: its title bar (or, maximized, the
# title in its toolbar) is this burgundy in every theme, so a forgotten mask
# is seen before a tool seems to do nothing. Not from the palette on purpose.
MASK_ACTIVE = "#881630"


def mix(a: QColor, b: QColor, t: float) -> QColor:
    """`a` moved `t` of the way to `b`."""
    return QColor(round(a.red() + (b.red() - a.red()) * t),
                  round(a.green() + (b.green() - a.green()) * t),
                  round(a.blue() + (b.blue() - a.blue()) * t))


def theme_colors() -> SimpleNamespace:
    pal = QApplication.palette()
    role = QPalette.ColorRole
    window = pal.color(role.Window)
    text = pal.color(role.WindowText)
    accent = pal.color(role.Highlight)
    on_accent = pal.color(role.HighlightedText)
    return SimpleNamespace(
        window=window,                       # the panel itself
        text=text,
        soft=mix(text, window, 0.3),         # what explains the text above it
        muted=pal.color(QPalette.ColorGroup.Disabled, role.WindowText),
        border=mix(window, text, 0.25),      # the panel's edge
        line=mix(window, text, 0.16),        # a tile's edge, a rule
        raised=mix(window, text, 0.06),      # a tile or button on the panel
        hover=mix(window, text, 0.12),
        accent=accent,                       # the one to press first; focus
        accent_hover=mix(accent, on_accent, 0.12),
        on_accent=on_accent,
        on_accent_soft=mix(on_accent, accent, 0.25),
        selected=mix(window, accent, 0.28),  # the page or choice that is current
        link=pal.color(role.Link),
        dark=window.lightness() < 128,
    )


def restyle(widget, sheet: str) -> bool:
    """Set `sheet` if it differs: setting one can itself send a PaletteChange,
    so an unconditional set from changeEvent would never stop."""
    if widget.styleSheet() == sheet:
        return False
    widget.setStyleSheet(sheet)
    return True


class _ThemedSheet(QObject):
    """Builds a widget's style sheet again when the theme changes.

    It watches the widget's WINDOW, not the widget: on a theme switch Qt sends
    ApplicationPaletteChange to windows only, and a child with a style sheet of
    its own gets no palette event at all (the sheet pins its palette), so a
    filter on the widget never fires. The window is looked up again when the
    widget is reparented or shown, since it is often built before it is put
    in its final window."""

    def __init__(self, widget, build):
        super().__init__(widget)
        self._widget = widget
        self._build = build
        self._win = None
        widget.installEventFilter(self)
        self._follow_window()

    def _follow_window(self):
        win = self._widget.window()
        if win is self._win:
            return
        if self._win is not None and self._win is not self._widget:
            try:
                self._win.removeEventFilter(self)
            except RuntimeError:            # that window is gone already
                pass
        self._win = win
        if win is not self._widget:
            win.installEventFilter(self)

    def eventFilter(self, obj, ev):
        t = ev.type()
        if obj is self._widget and t in (QEvent.Type.ParentChange, QEvent.Type.Show):
            self._follow_window()
            restyle(self._widget, self._build())    # a switch made while it was elsewhere
        elif t in PALETTE_EVENTS:
            restyle(self._widget, self._build())
        return False


def keep_themed(widget, build):
    """Give `widget` the style sheet `build()` returns now, and build it again
    whenever the theme changes. For a sheet that takes colours from
    theme_colors(). Returns the widget."""
    restyle(widget, build())
    widget._themed_sheet = _ThemedSheet(widget, build)
    return widget


def soft_text(widget, extra: str = ""):
    """A hint or note under a control, in theme_colors().soft, readable in
    every theme and across a theme switch. `extra` is more CSS for the same
    widget, such as "font-size: 10px;".

    Not palette(mid) (nor palette(light) / palette(dark)): no SASpro theme
    sets those roles, so they come from the OS palette. On a Mac or PC in dark
    mode, Mid sits next to the Dark and Gray themes' background, and on a light
    OS it is a pale grey that is faint on the Light theme."""
    css = (" " + extra.strip()) if extra and extra.strip() else ""
    return keep_themed(widget, lambda: "color: %s;%s" % (theme_colors().soft.name(), css))
