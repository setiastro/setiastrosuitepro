# pro/gui/mixins/theme_mixin.py
"""
Theme management mixin for AstroSuiteProMainWindow.

This mixin contains all theme-related functionality: palette definitions,
theme application, and system theme detection.
"""
from __future__ import annotations
import sys
from typing import TYPE_CHECKING

from PyQt6.QtCore import Qt, QEvent, QPoint, QPointF, QTimer, QRect, QRectF
from PyQt6.QtGui import QBrush, QColor, QFont, QPalette, QPainter, QPen, QPixmap, QIcon, QTextOption
from PyQt6.QtWidgets import QApplication, QMdiSubWindow, QMenu, QProxyStyle, QStyle, QStyleOptionTitleBar

from setiastro.saspro.widgets.theme_colors import MASK_ACTIVE, mix

if TYPE_CHECKING:
    pass


def _shows_masked_view(widget) -> bool:
    """The MDI window holds a view whose image has an active mask: the flag
    that also puts the mask glyph in its title (ImageSubWindow._rebuild_title),
    so the colour and the glyph always agree."""
    try:
        inner = widget.widget() if widget is not None else None
    except (AttributeError, RuntimeError, TypeError):
        return False
    return getattr(inner, "_mask_dot_enabled", False) is True


# Title bar buttons in the order macOS shows them, from the leading edge.
_MAC_TITLE_BUTTONS = (
    QStyle.SubControl.SC_TitleBarCloseButton,
    QStyle.SubControl.SC_TitleBarMinButton,
    QStyle.SubControl.SC_TitleBarNormalButton,
    QStyle.SubControl.SC_TitleBarMaxButton,
    QStyle.SubControl.SC_TitleBarShadeButton,
    QStyle.SubControl.SC_TitleBarUnshadeButton,
    QStyle.SubControl.SC_TitleBarContextHelpButton,
)


class _SinglePassTitleStyle(QProxyStyle):
    """Keep Fusion decorations, but draw MDI title text without its emboss pass,
    a masked view's title bar in burgundy, and a toolbar's overflow arrow in
    the text color. On macOS the MDI title bar buttons sit on the left, in
    the native order (close, minimize, zoom), like every other window there."""

    # Class attribute so tests can exercise either layout on any platform.
    title_buttons_leading = sys.platform == "darwin"

    def __init__(self):
        super().__init__("Fusion")

    def subControlRect(self, control, option, subControl, widget=None):
        rect = super().subControlRect(control, option, subControl, widget)
        if (not self.title_buttons_leading
                or control != QStyle.ComplexControl.CC_TitleBar
                or not isinstance(option, QStyleOptionTitleBar)):
            return rect
        if subControl not in _MAC_TITLE_BUTTONS:
            # Label and window icon: mirror Fusion's layout, so the label
            # clears the buttons and the icon moves to the trailing edge.
            return QStyle.visualRect(Qt.LayoutDirection.RightToLeft, option.rect, rect)
        if not rect.isValid():
            return rect                          # this button is not shown
        # Mirror the slots Fusion uses for the buttons shown, then fill them
        # from the leading edge in macOS order.
        shown = []
        for button in _MAC_TITLE_BUTTONS:
            r = rect if button == subControl else super().subControlRect(control, option, button, widget)
            if r.isValid():
                shown.append((button, QStyle.visualRect(Qt.LayoutDirection.RightToLeft, option.rect, r)))
        slots = sorted((r for _, r in shown), key=QRect.x,
                       reverse=option.direction == Qt.LayoutDirection.RightToLeft)
        return slots[[b for b, _ in shown].index(subControl)]

    def polish(self, arg):
        result = super().polish(arg)
        if (self.title_buttons_leading and isinstance(arg, QMenu)
                and isinstance(arg.parent(), QMdiSubWindow)):
            arg.installEventFilter(self)         # the subwindow's system menu
        return result

    def eventFilter(self, obj, event):
        # The window icon is on the right, but QMdiSubWindow opens its menu
        # under the left end of the title bar: move it under the icon. A menu
        # opened by right-clicking the title appears at the cursor and stays.
        if event.type() == QEvent.Type.Show and isinstance(obj, QMenu):
            sw = obj.parent()
            if isinstance(sw, QMdiSubWindow) and obj is sw.systemMenu():
                contents = sw.contentsRect()
                # Qt may flip the menu above the window near the screen bottom; keep its y.
                if obj.x() == sw.mapToGlobal(contents.topLeft()).x():
                    x = sw.mapToGlobal(contents.topRight()).x() + 1 - obj.width()
                    screen = obj.screen()
                    if screen is not None:
                        x = max(x, screen.availableGeometry().left())
                    obj.move(x, obj.y())
        return super().eventFilter(obj, event)

    def _draw_overflow_arrow(self, option, painter):
        """The arrow at the end of a toolbar that has more buttons than fit.
        Fusion's is a dark image, invisible on the Gray and Dark themes."""
        r = QRectF(option.rect)
        down = r.width() > r.height()            # a toolbar on the left or right edge
        hot = option.state & (QStyle.StateFlag.State_MouseOver
                              | QStyle.StateFlag.State_Sunken
                              | QStyle.StateFlag.State_On)
        painter.save()
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            if hot:
                fill = QColor(option.palette.color(QPalette.ColorRole.Highlight))
                fill.setAlpha(110)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(fill)
                painter.drawRoundedRect(r.adjusted(0.5, 1, -0.5, -1), 3, 3)
            pen = QPen(option.palette.color(QPalette.ColorRole.WindowText), 1.6)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.translate(r.center())
            if down:
                painter.rotate(90)
            elif option.direction == Qt.LayoutDirection.RightToLeft:
                painter.rotate(180)
            for x in (-3.4, 0.6):
                painter.drawPolyline([QPointF(x, -3.6), QPointF(x + 2.9, 0), QPointF(x, 3.6)])
        finally:
            painter.restore()

    def drawComplexControl(self, control, option, painter, widget=None):
        if (control == QStyle.ComplexControl.CC_ToolButton and widget is not None
                and widget.objectName() == "qt_toolbar_ext_button"):
            self._draw_overflow_arrow(option, painter)
            return
        if control != QStyle.ComplexControl.CC_TitleBar or not isinstance(option, QStyleOptionTitleBar):
            super().drawComplexControl(control, option, painter, widget)
            return

        # Fusion draws the title even when SC_TitleBarLabel is excluded.
        # Clear only the copied text so it still draws the frame and buttons.
        decoration = QStyleOptionTitleBar(option)
        decoration.text = ""
        active = bool(option.titleBarState & QStyle.StateFlag.State_Active.value)
        if _shows_masked_view(widget):
            # Fusion fills an active title bar from Highlight, an inactive one from Window.
            pal = QPalette(decoration.palette)
            if active:
                pal.setColor(QPalette.ColorRole.Highlight, QColor(MASK_ACTIVE))
            else:
                pal.setColor(QPalette.ColorRole.Window,
                             mix(pal.color(QPalette.ColorRole.Window), QColor(MASK_ACTIVE), 0.55))
            decoration.palette = pal
        super().drawComplexControl(control, decoration, painter, widget)

        if not option.subControls & QStyle.SubControl.SC_TitleBarLabel:
            return

        text_rect = self.subControlRect(control, option, QStyle.SubControl.SC_TitleBarLabel, widget)
        title = painter.fontMetrics().elidedText(option.text, Qt.TextElideMode.ElideRight, max(0, text_rect.width() - 14))
        painter.save()
        try:
            painter.setPen(QColor(Qt.GlobalColor.white) if active else option.palette.color(QPalette.ColorRole.Text))
            painter.drawText(QRectF(text_rect), title, QTextOption(Qt.AlignmentFlag.AlignCenter))
        finally:
            painter.restore()

def _force_mdi_subwindow_flags(sw):
    f = sw.windowFlags()

    # Clear only the *window type* bits (NOT random low bits)
    f &= ~Qt.WindowType.WindowType_Mask

    # Force true MDI child type
    f |= Qt.WindowType.SubWindow

    # Add desired buttons/hints
    f |= (Qt.WindowType.CustomizeWindowHint |
          Qt.WindowType.WindowTitleHint |
          Qt.WindowType.WindowSystemMenuHint |
          Qt.WindowType.WindowMinimizeButtonHint |
          Qt.WindowType.WindowMaximizeButtonHint |
          Qt.WindowType.WindowCloseButtonHint)

    sw.setWindowFlags(f)

class ThemeMixin:
    """
    Mixin for theme management.
    
    Provides methods for creating palettes, applying themes, and
    responding to system theme changes.
    """

    def _apply_workspace_theme(self):
        """Retint the QMdiArea background + viewport to current theme colors."""
        pal = QApplication.palette()
        # Use Base for light, Window for dark (looks better with your palettes)
        role = QPalette.ColorRole.Base if self._theme_mode() == "light" else QPalette.ColorRole.Window
        col = pal.color(role)

        # 1) Tell QMdiArea to use a flat color background
        try:
            self.mdi.setBackground(QBrush(col))
        except Exception:
            pass

        # 2) Also set the viewport palette (some styles ignore setBackground)
        try:
            vp = self.mdi.viewport()
            vp.setAutoFillBackground(True)
            p = vp.palette()
            p.setColor(QPalette.ColorRole.Window, col)
            vp.setPalette(p)
            vp.update()
        except Exception:
            pass

        # 3) Ensure the overlay canvas stays transparent and refreshes; chip
        #    label color follows the new palette (shortcut_canvas_style)
        try:
            if hasattr(self, "shortcuts") and self.shortcuts and getattr(self.shortcuts, "canvas", None):
                from setiastro.saspro.shortcuts import shortcut_canvas_style
                c = self.shortcuts.canvas
                c.setStyleSheet(shortcut_canvas_style())
                c.update()
        except Exception:
            pass

    def apply_theme_from_settings(self):
        """Apply the theme based on current settings."""
        mode = self._theme_mode()
        app = QApplication.instance()
        # Before the style and palette: Fusion fills the roles a palette leaves
        # out from the color scheme, and "system" is read back just below.
        self._sync_title_bars(mode)
        color_scheme = app.styleHints().colorScheme()

        # Resolve "system" to dark/light
        if mode == "system":
            if color_scheme == Qt.ColorScheme.Dark:
                print("System is in Dark Mode")
                mode = "dark"
            else:
                print("System is in Light Mode")
                mode = "light"

        # Base style
        if mode in ("dark", "gray", "light", "custom"):
            app.setStyle(_SinglePassTitleStyle())
        else:
            app.setStyle(None)

        # Palettes
        if mode == "dark":
            app.setPalette(self._dark_palette())
            app.setStyleSheet(
                "QToolTip { color: #ffffff; background-color: #2a2a2a; border: 1px solid #5a5a5a; }"
            )
        elif mode == "gray":
            app.setPalette(self._gray_palette())
            app.setStyleSheet(
                "QToolTip { color: #f0f0f0; background-color: #3a3a3a; border: 1px solid #5a5a5a; }"
            )            
        elif mode == "light":
            app.setPalette(self._light_palette())
            app.setStyleSheet(
                "QToolTip { color: #141414; background-color: #ffffee; border: 1px solid #c8c8c8; }"
            )
        elif mode == "custom":
            app.setPalette(self._custom_palette())
            # Tooltips roughly matching the custom dark-ish style
            app.setStyleSheet(
                "QToolTip { color: #f0f0f0; background-color: #303030; border: 1px solid #5a5a5a; }"
            )
        else:  # system/native fallback
            app.setPalette(QApplication.style().standardPalette())
            app.setStyleSheet("")

        # Optional: apply custom font
        if mode == "custom":
            font_str = self.settings.value("ui/custom/font", "", type=str) or ""
            if font_str:
                try:
                    f = QFont()
                    if f.fromString(font_str):
                        if getattr(self, "_font_before_custom", None) is None:
                            self._font_before_custom = QFont(app.font())
                        app.setFont(f)
                except Exception:
                    pass
        elif getattr(self, "_font_before_custom", None) is not None:
            app.setFont(self._font_before_custom)      # leaving the custom theme

        # Nudge widgets to pick up role changes
        self._repolish_top_levels()
        self._apply_workspace_theme()
        self._style_mdi_titlebars()

        try:
            self._retint_zoom_icons()
        except Exception:
            pass        
        self._menu_view_panels = None

        try:
            vp = self.mdi.viewport()
            vp.setAutoFillBackground(True)
            vp.setPalette(QApplication.palette())
            vp.update()
        except Exception:
            pass

    def _sync_title_bars(self, mode: str):
        """Title bars (and the native menus on macOS) follow SASpro's theme.
        Left alone they follow the operating system, so Windows in light mode
        puts a white title bar on the Gray and Dark themes."""
        hints = QApplication.styleHints()
        if not hasattr(hints, "setColorScheme"):
            return                               # Qt before 6.8
        try:
            if mode in ("dark", "gray"):
                hints.setColorScheme(Qt.ColorScheme.Dark)
            elif mode == "light":
                hints.setColorScheme(Qt.ColorScheme.Light)
            elif mode == "custom":
                window = self._custom_palette().color(QPalette.ColorRole.Window)
                hints.setColorScheme(Qt.ColorScheme.Dark if window.lightness() < 128
                                     else Qt.ColorScheme.Light)
            else:
                hints.unsetColorScheme()         # "system"
        except Exception as e:
            print(f"[theme] title bars: {e}")

    def _repolish_top_levels(self):
        """Force all top-level widgets to repolish their styles."""
        app = QApplication.instance()
        for w in app.topLevelWidgets():
            w.setUpdatesEnabled(False)
            w.style().unpolish(w)
            w.style().polish(w)
            w.setUpdatesEnabled(True)

    def _style_mdi_titlebars(self):
        mode = self._theme_mode()

        if mode == "dark":
            base = "#1b1b1b"
            active = "#242424"
            fg = "#dcdcdc"
        elif mode in ("gray", "custom"):
            base = "#3a3a3a"
            active = "#454545"
            fg = "#f0f0f0"
        else:
            base = "#eaeaea"
            active = "#ffffff"
            fg = "#141414"

        # style *our* titlebar only
        self.mdi.setStyleSheet(f"""
            QWidget#sas_mdi_titlebar {{
                background: {base};
            }}
            QWidget#sas_mdi_titlebar[active="true"] {{
                background: {active};
            }}
            QLabel#sas_mdi_title_label {{
                color: {fg};
                background: transparent;
            }}
            QWidget#sas_mdi_titlebar QToolButton {{
                color: {fg};
                background: transparent;
            }}
            QWidget#sas_mdi_titlebar QToolButton:hover {{
                background: rgba(255,255,255,0.10);
            }}
        """)


    def _tint_icon(self, icon: QIcon, color: QColor) -> QIcon:
        """
        Take an existing icon (often fromTheme) and force a single-color glyph.
        Sets Normal and Active to the same tinted pixmaps to prevent hover flipping.
        """
        if icon.isNull():
            return icon

        out = QIcon()
        sizes = [16, 20, 24, 32, 48, 64]

        for sz in sizes:
            pm = icon.pixmap(sz, sz, QIcon.Mode.Normal, QIcon.State.Off)
            if pm.isNull():
                continue

            tinted = QPixmap(pm.size())
            tinted.fill(Qt.GlobalColor.transparent)

            p = QPainter(tinted)
            p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

            # Use the original alpha as a mask, fill with our color
            p.drawPixmap(0, 0, pm)
            p.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceIn)
            p.fillRect(tinted.rect(), color)
            p.end()

            # Normal + Active -> same pixmap (prevents hover flip)
            out.addPixmap(tinted, QIcon.Mode.Normal, QIcon.State.Off)
            out.addPixmap(tinted, QIcon.Mode.Active, QIcon.State.Off)

            # Disabled: slightly dimmer (optional)
            dis = QColor(color)
            dis.setAlphaF(0.45)
            dispm = QPixmap(tinted.size())
            dispm.fill(Qt.GlobalColor.transparent)
            p2 = QPainter(dispm)
            p2.drawPixmap(0, 0, tinted)
            p2.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceIn)
            p2.fillRect(dispm.rect(), dis)
            p2.end()
            out.addPixmap(dispm, QIcon.Mode.Disabled, QIcon.State.Off)

        return out

    def _retint_zoom_icons(self):
        """
        Retint only the zoom actions (the ones built from QIcon.fromTheme).
        Call after app palette is applied.
        """
        pal = QApplication.palette()
        glyph = pal.color(QPalette.ColorRole.ButtonText)  # or Text; ButtonText tends to match toolbars well

        for name in ("act_zoom_out", "act_zoom_in", "act_zoom_1_1", "act_zoom_fit"):
            act = getattr(self, name, None)
            if act is None:
                continue

            # stash original once so repeated theme flips don't re-tint a tinted icon
            if not hasattr(act, "_base_icon"):
                act._base_icon = act.icon()

            act.setIcon(self._tint_icon(act._base_icon, glyph))

    def _dark_palette(self) -> QPalette:
        """Create a dark theme palette."""
        p = QPalette()

        # Bases
        bg = QColor(18, 18, 18)      # editor / view backgrounds (Base)
        panel = QColor(27, 27, 27)   # window / panels (Window, Button)
        altbase = QColor(33, 33, 33)
        text = QColor(220, 220, 220)
        dis = QColor(140, 140, 140)
        hi = QColor(30, 144, 255)    # highlight (dodger blue)

        p.setColor(QPalette.ColorRole.Window, panel)
        p.setColor(QPalette.ColorRole.WindowText, QColor(255, 255, 255))
        p.setColor(QPalette.ColorRole.Base, bg)
        p.setColor(QPalette.ColorRole.AlternateBase, altbase)
        p.setColor(QPalette.ColorRole.ToolTipBase, panel)
        p.setColor(QPalette.ColorRole.ToolTipText, text)
        p.setColor(QPalette.ColorRole.Text, text)
        p.setColor(QPalette.ColorRole.Button, panel)
        p.setColor(QPalette.ColorRole.ButtonText, text)
        p.setColor(QPalette.ColorRole.BrightText, QColor(255, 0, 0))
        p.setColor(QPalette.ColorRole.Highlight, hi)
        p.setColor(QPalette.ColorRole.HighlightedText, QColor(255, 255, 255))
        p.setColor(QPalette.ColorRole.Link, QColor(90, 160, 255))
        p.setColor(QPalette.ColorRole.LinkVisited, QColor(160, 140, 255))
        
        # Qt6: explicit placeholder color helps avoid faint-on-faint
        try:
            p.setColor(QPalette.ColorRole.PlaceholderText, QColor(160, 160, 160))
        except Exception:
            pass

        # Disabled
        p.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text, dis)
        p.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.ButtonText, dis)
        p.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.WindowText, dis)
        p.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Base, QColor(24, 24, 24))
        p.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Highlight, QColor(60, 60, 60))
        p.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.HighlightedText, QColor(210, 210, 210))

        return p

    def _custom_palette(self) -> QPalette:
        """
        Build a QPalette from user-defined colors in QSettings.
        Falls back to a gray-ish baseline if any key is missing.
        """
        s = self.settings

        def col(key: str, default: QColor) -> QColor:
            val = s.value(key, default.name(), type=str) or default.name()
            return QColor(val)

        window = col("ui/custom/window", QColor(54, 54, 54))
        base = col("ui/custom/base", QColor(40, 40, 40))
        altbase = col("ui/custom/altbase", QColor(64, 64, 64))
        text = col("ui/custom/text", QColor(230, 230, 230))
        button = col("ui/custom/button", window)
        hi = col("ui/custom/highlight", QColor(95, 145, 230))
        link = col("ui/custom/link", QColor(120, 170, 255))
        linkv = col("ui/custom/link_visited", QColor(180, 150, 255))

        p = QPalette()

        # Core roles
        p.setColor(QPalette.ColorRole.Window, window)
        p.setColor(QPalette.ColorRole.WindowText, text)
        p.setColor(QPalette.ColorRole.Base, base)
        p.setColor(QPalette.ColorRole.AlternateBase, altbase)
        p.setColor(QPalette.ColorRole.ToolTipBase, window)
        p.setColor(QPalette.ColorRole.ToolTipText, text)
        p.setColor(QPalette.ColorRole.Text, text)
        p.setColor(QPalette.ColorRole.Button, button)
        p.setColor(QPalette.ColorRole.ButtonText, text)
        p.setColor(QPalette.ColorRole.BrightText, QColor(255, 0, 0))
        p.setColor(QPalette.ColorRole.Highlight, hi)
        p.setColor(QPalette.ColorRole.HighlightedText, QColor(255, 255, 255))
        p.setColor(QPalette.ColorRole.Link, link)
        p.setColor(QPalette.ColorRole.LinkVisited, linkv)

        # Placeholder / disabled
        try:
            p.setColor(QPalette.ColorRole.PlaceholderText, QColor(170, 170, 170))
        except Exception:
            pass

        dis = QColor(150, 150, 150)
        p.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text, dis)
        p.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.ButtonText, dis)
        p.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.WindowText, dis)
        p.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Base, base.darker(115))
        p.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Highlight, hi.darker(140))
        p.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.HighlightedText, QColor(210, 210, 210))

        return p

    def _gray_palette(self) -> QPalette:
        """Create a mid-gray theme palette."""
        p = QPalette()

        # Mid-gray neutrals
        window = QColor(54, 54, 54)    # panels/docks
        base = QColor(64, 64, 64)      # editors / text fields
        altbase = QColor(72, 72, 72)   # alternating rows
        text = QColor(230, 230, 230)
        btn = window
        dis = QColor(150, 150, 150)
        link = QColor(120, 170, 255)
        linkv = QColor(180, 150, 255)
        hi = QColor(95, 145, 230)
        hitxt = QColor(20, 20, 20)

        # Core roles
        p.setColor(QPalette.ColorRole.Window, window)
        p.setColor(QPalette.ColorRole.WindowText, text)
        p.setColor(QPalette.ColorRole.Base, base)
        p.setColor(QPalette.ColorRole.AlternateBase, altbase)
        p.setColor(QPalette.ColorRole.ToolTipBase, QColor(60, 60, 60))
        p.setColor(QPalette.ColorRole.ToolTipText, text)
        p.setColor(QPalette.ColorRole.Text, text)
        p.setColor(QPalette.ColorRole.Button, btn)
        p.setColor(QPalette.ColorRole.ButtonText, text)
        p.setColor(QPalette.ColorRole.BrightText, QColor(255, 0, 0))
        p.setColor(QPalette.ColorRole.Highlight, hi)
        p.setColor(QPalette.ColorRole.HighlightedText, hitxt)
        p.setColor(QPalette.ColorRole.Link, link)
        p.setColor(QPalette.ColorRole.LinkVisited, linkv)

        # Placeholder
        try:
            p.setColor(QPalette.ColorRole.PlaceholderText, QColor(170, 170, 170))
        except Exception:
            pass

        # Disabled group
        p.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text, dis)
        p.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.ButtonText, dis)
        p.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.WindowText, dis)
        p.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Base, QColor(58, 58, 58))
        p.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Highlight, QColor(80, 80, 80))
        p.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.HighlightedText, QColor(20, 20, 20))

        return p

    def _light_palette(self) -> QPalette:
        """Create a light theme palette."""
        p = QPalette()

        # Light neutrals
        window = QColor(246, 246, 246)   # panels/docks
        base = QColor(255, 255, 255)     # text fields, editors
        altbase = QColor(242, 242, 242)  # alternating rows
        text = QColor(20, 20, 20)        # primary text
        btn = QColor(246, 246, 246)      # buttons same as window
        dis = QColor(140, 140, 140)      # disabled text
        link = QColor(25, 100, 210)      # link blue
        linkv = QColor(120, 70, 200)     # visited
        hi = QColor(43, 120, 228)        # selection blue (Windows-like)
        hitxt = QColor(255, 255, 255)    # text over selection

        # Core roles
        p.setColor(QPalette.ColorRole.Window, window)
        p.setColor(QPalette.ColorRole.WindowText, text)
        p.setColor(QPalette.ColorRole.Base, base)
        p.setColor(QPalette.ColorRole.AlternateBase, altbase)
        p.setColor(QPalette.ColorRole.ToolTipBase, QColor(255, 255, 238))  # soft yellow tooltip
        p.setColor(QPalette.ColorRole.ToolTipText, text)
        p.setColor(QPalette.ColorRole.Text, text)
        p.setColor(QPalette.ColorRole.Button, btn)
        p.setColor(QPalette.ColorRole.ButtonText, text)
        p.setColor(QPalette.ColorRole.BrightText, QColor(180, 0, 0))
        p.setColor(QPalette.ColorRole.Highlight, hi)
        p.setColor(QPalette.ColorRole.HighlightedText, hitxt)
        p.setColor(QPalette.ColorRole.Link, link)
        p.setColor(QPalette.ColorRole.LinkVisited, linkv)

        # Helps line edits/placeholders avoid too-faint gray
        try:
            p.setColor(QPalette.ColorRole.PlaceholderText, QColor(110, 110, 110))
        except Exception:
            pass

        # Disabled group (keep contrasts sane)
        p.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text, dis)
        p.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.ButtonText, dis)
        p.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.WindowText, dis)
        p.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Highlight, QColor(200, 200, 200))
        p.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.HighlightedText, QColor(120, 120, 120))
        p.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Base, QColor(248, 248, 248))

        return p

    def _apply_theme_safely(self):
        """Apply theme with re-entrancy guard."""
        if self._theme_guard:
            return
        self._theme_guard = True
        try:
            self.apply_theme_from_settings()
        finally:
            QTimer.singleShot(0, lambda: setattr(self, "_theme_guard", False))

    def _theme_mode(self) -> str:
        """Get the current theme mode from settings."""
        return (self.settings.value("ui/theme", "system", type=str) or "system").lower()