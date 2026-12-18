# ============================================================================
# setiastro/saspro/first_run_dialog.py
#
# When the welcome is due, and the tip of the day (TipConsole). The welcome itself is the
# setup window, setup_center.py.
#
# Wiring (gui_entry.py _kick_updates_after_splash):
#
#   from setiastro.saspro.first_run_dialog import maybe_show_first_run_dialog
#   QTimer.singleShot(200, lambda: maybe_show_first_run_dialog(win))
#
# ============================================================================

from PyQt6.QtCore import Qt, QSettings, QCoreApplication, QEvent, QRect, QTimer, QT_TRANSLATE_NOOP
from PyQt6.QtWidgets import QFrame, QHBoxLayout, QLabel, QToolButton, QVBoxLayout


def _tr(text: str) -> str:
    return QCoreApplication.translate("FirstRunDialog", text)


# ── Settings keys ────────────────────────────────────────────────────────────
_SETTINGS_KEY = "ui/first_run_dialog_shown_v1"      # seen on 1.x
WELCOME_KEY = "ui/welcome_shown_v2"                 # seen on 2.0 or later

SASPRO_TIPS = [
    QT_TRANSLATE_NOOP("FirstRunDialog", "💡 Send all panels to the Secondary Dock Window via the Views menu — perfect for dual monitor setups."),
    QT_TRANSLATE_NOOP("FirstRunDialog", "💡 Command Search finds literally anything in SASpro — open it first, then just start typing."),
    QT_TRANSLATE_NOOP("FirstRunDialog", "💡 Right-click the menu bar to show and hide panels instantly."),
    QT_TRANSLATE_NOOP("FirstRunDialog", "💡 Use the dotted handle at the start of any toolbar to drag it anywhere or dock it vertically."),
    QT_TRANSLATE_NOOP("FirstRunDialog", "💡 Did you know you can create data Tables in SASpro? Check the File menu."),
    QT_TRANSLATE_NOOP("FirstRunDialog", "💡 Alt+drag the View icon onto another image window to link their views together."),
    QT_TRANSLATE_NOOP("FirstRunDialog", "💡 Press 'A' to toggle the display stretch on and off."),
    QT_TRANSLATE_NOOP("FirstRunDialog", "💡 Shift+A makes the current display stretch permanent — bakes it into the image."),
    QT_TRANSLATE_NOOP("FirstRunDialog", "💡 You can export your icon shortcuts to save a custom toolset — like a narrowband set or planet processing set."),
    QT_TRANSLATE_NOOP("FirstRunDialog", "💡 Alt+drag any function icon off the toolbar and drop it onto an image to run it instantly."),
    QT_TRANSLATE_NOOP("FirstRunDialog", "💡 Hold Spacebar and click on an image to see pixel values and WCS coordinates at that point."),
    QT_TRANSLATE_NOOP("FirstRunDialog", "💡 Ctrl+Shift+I quickly inverts your active mask."),
    QT_TRANSLATE_NOOP("FirstRunDialog", "💡 You can paste images directly into SASpro with Ctrl+V."),
    QT_TRANSLATE_NOOP("FirstRunDialog", "💡 Create an ROI to preview how a tool will affect just a small region before committing."),
    QT_TRANSLATE_NOOP("FirstRunDialog", "💡 Don't forget about History Explorer — every edit is tracked and reversible."),
    QT_TRANSLATE_NOOP("FirstRunDialog", "💡 The Blink Comparator lets you rapidly compare multiple images to spot differences."),
    QT_TRANSLATE_NOOP("FirstRunDialog", "💡 Image Compare wipes between any two open images with a draggable divider — great for judging processing changes."),
    QT_TRANSLATE_NOOP("FirstRunDialog", "💡 Right-click on tree widgets, images, and panels — there are often extra options lurking there."),
    QT_TRANSLATE_NOOP("FirstRunDialog", "💡 SASpro remembers your panel positions and sizes — float them anywhere and they'll be there next time."),
    QT_TRANSLATE_NOOP("FirstRunDialog", "💡 Right-click on most tree widgets in the Stacking Suite for extra options and session assignment."),
    QT_TRANSLATE_NOOP("FirstRunDialog", "💡 The wrench icon in the Stacking Suite opens all stacking settings including rejection algorithm tuning."),
    QT_TRANSLATE_NOOP("FirstRunDialog", "💡 You can drag the Stacking Suite log window to a second monitor and watch a run live."),
    QT_TRANSLATE_NOOP("FirstRunDialog", "💡 ABE (Automatic Background Extraction) supports manual sample point placement for tricky images."),
    QT_TRANSLATE_NOOP("FirstRunDialog", "💡 The Execution Monitor shows a live breakdown of every stacking phase with elapsed times."),
    QT_TRANSLATE_NOOP("FirstRunDialog", "💡 Plate solving is under Analysis — SASpro tries ASTAP first with astrometry.net as fallback."),
    QT_TRANSLATE_NOOP("FirstRunDialog", "💡 What's In My Image (WIMI) shows every catalogued object in your field of view."),
    QT_TRANSLATE_NOOP("FirstRunDialog", "💡 What's In My Sky tells you what's observable from your location right now."),
    QT_TRANSLATE_NOOP("FirstRunDialog", "💡 The Pixel Math tool supports full expressions — add, subtract, and combine images with formulas."),
    QT_TRANSLATE_NOOP("FirstRunDialog", "💡 When you save a project, all your edits are preserved including the full undo/redo stacks!"),
    QT_TRANSLATE_NOOP("FirstRunDialog", "💡 You can undo and redo edits all the way back to the original using the History stack."),
    QT_TRANSLATE_NOOP("FirstRunDialog", "💡 Masks can be created from stars, luminance, ranges, colors, or drawn manually."),
    QT_TRANSLATE_NOOP("FirstRunDialog", "💡 Drag the View icon off to a blank area of the canvas to duplicate your image into a new window."),
    QT_TRANSLATE_NOOP("FirstRunDialog", "💡 The Levels tool supports per-channel adjustments with live histogram feedback."),
    QT_TRANSLATE_NOOP("FirstRunDialog", "💡 Some say Frank is actually an AI from the future sent back to help astrophotographers. We can neither confirm nor deny this. 🛸"),
    QT_TRANSLATE_NOOP("FirstRunDialog", "💡 SASpro supports FITS, TIFF, XISF, JPG, PNG, Camera RAW, and even PDF as input formats."),
    QT_TRANSLATE_NOOP("FirstRunDialog", "💡 You can assign custom keyboard shortcuts to almost any function in SASpro."),
    QT_TRANSLATE_NOOP("FirstRunDialog", "💡 The Pipeline tab in the Stacking Suite lets you run a full stack with minimal setup."),
    QT_TRANSLATE_NOOP("FirstRunDialog", "💡 The mouse wheel zooms in and out on your image."),
    QT_TRANSLATE_NOOP("FirstRunDialog", "💡 Did you know SASpro can do planetary stacking?"),
    QT_TRANSLATE_NOOP("FirstRunDialog", "💡 Use View Bundles to Batch process hundreds or thousands of images in one go!"),
    QT_TRANSLATE_NOOP("FirstRunDialog", "💡 Automate your entire processing workflow with Function Bundles and View Bundles — save and replay your full process in one click."),
    QT_TRANSLATE_NOOP("FirstRunDialog", "💡 Did you know SASpro can project any galaxy to be viewed top-down? Check it out under the Functions menu."),
    QT_TRANSLATE_NOOP("FirstRunDialog", "💡 Easily convert a mono image to a 3-channel color image under the Edit menu."),
    QT_TRANSLATE_NOOP("FirstRunDialog", "💡 Curious about keyboard shortcuts? There's a full cheat sheet under the Help menu."),
    QT_TRANSLATE_NOOP("FirstRunDialog", "💡 Bored? Check under the Help menu. You're welcome. 🙂"),
    QT_TRANSLATE_NOOP("FirstRunDialog", "💡 Batch convert files from one format to another with Tools → Header Mods & Misc → Batch Converter."),
    QT_TRANSLATE_NOOP("FirstRunDialog", "💡 Use Image Peeker to analyze your image and check if your sensor is too close to your reducer."),
    QT_TRANSLATE_NOOP("FirstRunDialog", "💡 The Dither Analysis tool visualizes your guiding drift and dither patterns after a stacking run."),
    QT_TRANSLATE_NOOP("FirstRunDialog", "💡 You can annotate your images with compass overlays, scale bars, and object labels directly from WIMI."),
    QT_TRANSLATE_NOOP("FirstRunDialog", "💡 The Stacking Suite supports comet stacking — it can track the comet and the stars separately and blend them."),
    QT_TRANSLATE_NOOP("FirstRunDialog", "💡 ABE supports exclusion polygons — draw around galaxies or nebulae so they don't affect the background model."),
    QT_TRANSLATE_NOOP("FirstRunDialog", "💡 You can right-click the toolbar to reset it if icons go missing or get rearranged."),
    QT_TRANSLATE_NOOP("FirstRunDialog", "💡 The Blink Comparator grades every frame against the rest of its target, filter and exposure. Sort by Grade, or press Pre-flag quality to mark the obvious rejects for review."),
    QT_TRANSLATE_NOOP("FirstRunDialog", "💡 Star Alignment in the Stacking Suite has a Trial Detect button — use it to tune your star detection threshold before committing to a full run."),
    QT_TRANSLATE_NOOP("FirstRunDialog", "💡 SASpro supports session-based flat and light grouping in the Stacking Suite — right-click frames to assign them to sessions."),
    QT_TRANSLATE_NOOP("FirstRunDialog", "💡 You can override the master dark or flat for individual light groups in the Stacking Suite via right-click."),
    QT_TRANSLATE_NOOP("FirstRunDialog", "💡 The Resource Monitor shows live CPU, RAM, and GPU usage — find it under the Views menu."),    
    QT_TRANSLATE_NOOP("FirstRunDialog", "💡 You can batch crop all your open views at the same time from the crop tool."),
    QT_TRANSLATE_NOOP("FirstRunDialog", "💡 The Header Viewer shows all FITS keywords for any open image."),
    QT_TRANSLATE_NOOP("FirstRunDialog", "💡 You can open multiple images at once — or drag and drop multiple files directly onto SASpro."),
    QT_TRANSLATE_NOOP("FirstRunDialog", "💡 The Icon Cheat Sheet under the Help menu shows every toolbar icon with its function at a glance."),
    QT_TRANSLATE_NOOP("FirstRunDialog", "💡 Press F1 (Help → Documentation) to browse and search every SASpro help page."),
    QT_TRANSLATE_NOOP("FirstRunDialog", "💡 DarkStar separates stars from nebulosity — find it under Remove Stars."),
    QT_TRANSLATE_NOOP("FirstRunDialog", "💡 You can link zoom and pan between windows using the View Sync controls."),
    QT_TRANSLATE_NOOP("FirstRunDialog", "💡 The Pipeline tab gives a live summary of your loaded calibration files before you commit to a full stack."),
]

def _is_v2(main_window) -> bool:
    import os
    from setiastro.saspro import workspace_layout as wl
    return (os.environ.get(wl.FORCE_ENV) == "1"
            or wl.version_major(getattr(main_window, "_version", "")) >= wl.NEW_LAYOUT_MAJOR)


def welcome_due(main_window) -> bool:
    """The welcome hasn't been seen yet. Everyone sees it once on 2.0, however
    long they have used 1.x."""
    s = QSettings()
    if s.value(WELCOME_KEY, False, type=bool):
        return False
    return _is_v2(main_window) or not s.value(_SETTINGS_KEY, False, type=bool)


def mark_welcome_shown(main_window) -> None:
    s = QSettings()
    s.setValue(_SETTINGS_KEY, True)
    if _is_v2(main_window):
        s.setValue(WELCOME_KEY, True)
    s.sync()


def maybe_show_first_run_dialog(main_window) -> None:
    """Call this after the splash is gone. The welcome if it is due, otherwise
    a reminder in the corner if something is still to be set up."""
    from PyQt6.QtCore import QTimer
    try:
        from setiastro.saspro import setup_center
        if welcome_due(main_window):
            setup_center.open_setup_center(main_window)
        else:
            QTimer.singleShot(1500, lambda: setup_center.show_reminder(main_window))
    except Exception as e:
        print(f"[setup] the welcome failed to open: {e!r}")
    try:
        # Install/Repair asked for a CPU PyTorch to be replaced: install the
        # GPU build now that this start has set the old one aside.
        from setiastro.saspro.setup_manager import continue_torch_swap
        QTimer.singleShot(1500, lambda: continue_torch_swap(main_window))
    except Exception as e:
        print(f"[setup] the PyTorch swap did not continue: {e!r}")


def maybe_show_tip_of_day(main_window) -> None:
    """Show the tip console over the image area, once per session."""
    from PyQt6.QtCore import QSettings
    s = QSettings()
    if s.value("tips/disabled", False, type=bool):
        return
    # Not while the welcome is up
    if welcome_due(main_window):
        return
    from PyQt6.QtCore import QTimer
    QTimer.singleShot(1500, lambda: _show_tip_console(main_window))


def _pick_tip(s) -> str:
    """A tip not seen recently; it joins the recently seen list."""
    import random
    seen = list(s.value("tips/recently_seen", [], type=list) or [])
    available = [t for t in SASPRO_TIPS if t not in seen]
    if not available:
        seen = []
        available = SASPRO_TIPS[:]
    tip = random.choice(available)
    seen.append(tip)
    s.setValue("tips/recently_seen", seen[-10:])
    s.sync()
    return tip


def _show_tip_console(main_window) -> None:
    from PyQt6.QtCore import QSettings, QTimer

    s = QSettings()
    if s.value("tips/disabled", False, type=bool):
        return

    # Check if update dialog is showing
    if getattr(main_window, "_update_dialog_shown", False):
        QTimer.singleShot(2000, lambda: _show_tip_console(main_window))
        return

    # One thing at a time: no tip while the First Steps tour is on screen.
    try:
        from setiastro.saspro.first_steps_tour import tour_is_showing
        if tour_is_showing(main_window):
            return
    except Exception:
        pass

    try:
        old = getattr(main_window, "_tip_console", None)
        if old is not None:
            old.close_tip()
    except RuntimeError:
        pass
    try:
        main_window._tip_console = TipConsole(main_window, _pick_tip(s))
        main_window._tip_console.show_tip()
    except Exception as e:
        print(f"[tips] could not show the tip of the day: {e!r}")


# ---------------------------------------------------------------------------
# The tip console
# ---------------------------------------------------------------------------

TIP_SHOW_MS = 20000       # then it hides, unless the mouse is over it

# The Process Console's look (process_console._POPUP_CSS), with the tip in a
# reading font rather than the console's monospace.
_TIP_CSS = """
QFrame#TipConsolePopup { background: #1e1e1e; border: 1px solid #3c3c3c; }
QLabel#tcTitle { color: #d4d4d4; font-weight: 600; padding-left: 2px; }
QLabel#tcText { color: #e2e2e2; font-size: 12px; padding: 2px 6px 0px 4px; }
QToolButton { color: #bdbdbd; background: transparent; border: none; padding: 1px 6px; }
QToolButton:hover { color: #ffffff; background: #333333; }
"""


class TipConsole(QFrame):
    """The tip of the day, in a small console over the lower right of the
    image area, in the Process Console's look. Like that console it is a
    child overlay of the main window: it never takes focus, and it stays
    inside the image area, so it never covers a panel. It hides after
    TIP_SHOW_MS (waiting while the mouse is over it), when the Process
    Console opens there, or when it is closed."""

    W = 460

    def __init__(self, main, tip: str):
        super().__init__(main)
        self.setObjectName("TipConsolePopup")
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.hide()
        self._main = main
        self._closed = False

        lay = QVBoxLayout(self)
        lay.setContentsMargins(6, 3, 4, 8)
        lay.setSpacing(3)
        head = QHBoxLayout()
        head.setSpacing(2)
        title = QLabel("💡 " + _tr("Tip of the Day"), self)
        title.setObjectName("tcTitle")
        head.addWidget(title)
        head.addStretch(1)
        self._btn_next = self._button(head, _tr("Next tip"), _tr("Show another tip."), self.next_tip)
        self._btn_off = self._button(head, _tr("Don't show tips"), _tr(
            "Stop showing a tip when SASpro starts. Help > Enable / Disable Tip of the Day turns them back on."),
            self.dont_show)
        self._btn_close = self._button(head, "✕", _tr(
            "Hide this tip. Another one shows the next time SASpro starts."), self.close_tip)
        lay.addLayout(head)

        self.text = QLabel(self)
        self.text.setObjectName("tcText")
        self.text.setWordWrap(True)
        self.text.setTextFormat(Qt.TextFormat.PlainText)
        self.text.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.text.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        lay.addWidget(self.text)
        self.setStyleSheet(_TIP_CSS)

        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._time_up)
        self._watch = QTimer(self)                  # gives way to the Process Console
        self._watch.setInterval(400)
        self._watch.timeout.connect(self._watch_console)

        main.installEventFilter(self)
        self._area = None
        try:
            mdi = getattr(main, "mdi", None)
            self._area = mdi.viewport() if mdi is not None else None
            if self._area is not None:
                self._area.installEventFilter(self)  # resized when panels open or close
        except Exception:
            self._area = None
        self.set_tip(tip)

    def _button(self, row, text, tip, slot):
        b = QToolButton(self)
        b.setText(text)
        b.setToolTip(tip)
        b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        b.setCursor(Qt.CursorShape.PointingHandCursor)
        b.clicked.connect(lambda *_: slot())
        row.addWidget(b)
        return b

    # -- content -----------------------------------------------------------------
    def set_tip(self, tip: str):
        text = _tr(tip).strip()
        if text.startswith("💡"):
            text = text[len("💡"):].strip()      # the bulb is in the title
        self.text.setText(text)
        self.text.setToolTip("")
        if self.isVisible():
            self.place()
        self._timer.start(TIP_SHOW_MS)

    def show_tip(self):
        self.place()
        self.show()
        self.raise_()
        self._timer.start(TIP_SHOW_MS)
        self._watch.start()

    def next_tip(self):
        from PyQt6.QtCore import QSettings
        self.set_tip(_pick_tip(QSettings()))

    def dont_show(self):
        from PyQt6.QtCore import QSettings
        s = QSettings()
        s.setValue("tips/disabled", True)
        s.sync()
        self.close_tip()

    # -- placement ---------------------------------------------------------------
    def place(self):
        """The lower right of the image area, where the Process Console opens,
        in the main window's coordinates; as tall as the tip needs."""
        main = self._main
        area = self._area if self._area is not None and self._area.isVisible() else main.centralWidget()
        if area is None or not area.isVisible():
            area = main
        r = area.rect()
        tl = area.mapTo(main, r.topLeft())
        A = QRect(tl, r.size())
        m = 14
        lay = self.layout()
        need = lay.minimumSize().width() if lay is not None else 0    # the title row, in a long language
        w = max(300, min(max(self.W, need), A.width() - 2 * m))
        h = lay.totalHeightForWidth(w) if lay is not None and lay.hasHeightForWidth() else -1
        if h <= 0:
            h = self.sizeHint().height()
        h = max(60, min(h, max(60, A.height() - 2 * m)))
        self.setGeometry(QRect(A.right() - w - m, A.bottom() - h - m, w, h))
        self.raise_()

    def eventFilter(self, obj, ev):
        try:
            if (not self._closed and self.isVisible() and (obj is self._main or obj is self._area)
                    and ev.type() in (QEvent.Type.Resize, QEvent.Type.Move)):
                self.place()
        except Exception:
            pass
        return False

    # -- hiding ------------------------------------------------------------------
    def _time_up(self):
        if self.underMouse():
            self._timer.start(1500)                # reading it: wait
            return
        self.close_tip()

    def _watch_console(self):
        try:
            from setiastro.saspro import process_console
            pop = getattr(process_console._follower, "_popup", None)
            if pop is not None and pop.isVisible():
                self.close_tip()                   # a tool is running: its console takes the spot
        except Exception:
            pass

    def close_tip(self):
        if self._closed:
            return
        self._closed = True
        try:
            self._timer.stop()
            self._watch.stop()
            self._main.removeEventFilter(self)
            if self._area is not None:
                self._area.removeEventFilter(self)
        except RuntimeError:
            pass
        try:
            if getattr(self._main, "_tip_console", None) is self:
                self._main._tip_console = None
        except RuntimeError:
            pass
        self.hide()
        self.deleteLater()
