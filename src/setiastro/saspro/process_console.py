#saspro/process_console.py
# SetiAstro Suite Pro  ·  Franklin Marek  ·  www.setiastro.com
"""
A PixInsight-style process console: while a tool runs something the user
asked for, a small floating console at the lower right of the main window
shows what it is doing, and hides again when it's done. (When the System Log
panel is already open, the lines just go there; the docked area is never
opened for this.) Tools add their calculation details with detail().

Most SASpro tools do their Apply on the GUI thread (the window freezes while
they work) and print nothing, so the console follows the user's ACTIONS, not
threads or prints:

- **Action buttons.** An application event filter sees a left click on a
  tool window's action button (Apply, Apply to Document, Execute, Run,
  Calibrate, Measure, Generate, Combine, Build, Solve ... matched against the
  button's label through tr() in the button's own contexts, so it works in
  every language). On the release, before the tool's click handler runs, the
  console opens and is painted, with "▶ <tool>: <button> on <image>". A slot
  connected to the button's clicked signal runs after the tool's own
  handlers; once they and any worker threads they started are done,
  "✓ <tool> finished in 4.3 s" (or "· <tool>: nothing was applied" when no
  image changed) is written and the console hides JOB_HIDE_AFTER_MS later.
- **Preview buttons** are "soft": the console opens only for a threaded
  preview still running after SHOW_AFTER_MS; a long one on the GUI thread
  just gets its lines written.
- **Shortcut drops / bundle steps**: the main window's _handle_command_drop
  wraps each one in action_begin / action_end, named after the command.
- **Worker threads** (install_thread_hook wraps QThread.start) count only
  when they start during an action (or just after its handler returned), as
  part of it, so a threaded Apply keeps the console open until its thread
  ends. Threads started at any other time (previews, statistics on open,
  services) never open the console. Background threads (thumbnails, warm-up,
  probes) are skipped by class/function name even during an action, and
  preview/display refreshes too when they start after the handler returned.
- The Stacking Suite raises its own Stacking Log and is left out.
- **Multi-step tools** (KEEP_OPEN_WINDOWS: SRGC, SFCC, SSSC, ABE) fetch,
  model and apply in steps and write a lot: once a step opens the console it
  stays open, lines accumulating, until the tool window closes (then it hides
  JOB_HIDE_AFTER_MS later). A preview there opens it like any step, and SRGC's
  Fetch / Model / diagnostics buttons are steps (TASK_SOURCES) that end in
  "✓ finished", not "nothing was applied". Closing the console keeps it closed
  until the tool closes.

The console never takes focus and follows the main window. It shows the
run's ▶/✓ lines, detail() lines and anything printed during the run; every
line also goes to the System Log, which stays the record. After a run that
printed an error it stays open (red border) until closed; while the mouse
is over it, it waits. Closing it keeps it closed until the runs pause (a
bundle's next step doesn't reopen it). The System Log's "Open while
processing" box (QSettings OPEN_KEY) turns the console off.
"""
from __future__ import annotations

import functools
import sys
import threading
import time
import weakref
from contextlib import contextmanager

from PyQt6.QtCore import QCoreApplication, QEvent, QEventLoop, QObject, QRect, QSettings, QThread, QTimer, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QTextCharFormat, QTextCursor
from PyQt6.QtWidgets import (QApplication, QDialogButtonBox, QDockWidget, QFrame, QHBoxLayout, QLabel,
                             QPlainTextEdit, QPushButton, QToolButton, QVBoxLayout)

_LAST_ERROR = ""   # the console's last swallowed error, for debugging


def _safe(fn):
    """The console must never break a tool: a slot, timer or hook of it that
    fails is swallowed (the message is kept in _LAST_ERROR). Slots wrapped
    like this are connected to signals whose arguments they accept."""
    @functools.wraps(fn)
    def wrapper(*a, **k):
        try:
            return fn(*a, **k)
        except Exception as e:
            global _LAST_ERROR
            try:
                _LAST_ERROR = f"{fn.__qualname__}: {e!r}"
            except Exception:
                pass
            return None
    return wrapper


OPEN_KEY = "system_log/open_while_processing"

SHOW_AFTER_MS = 2000       # soft actions (previews): open only when a threaded one lasts this long
                           # (previews get clicked over and over while tuning)
JOB_HIDE_AFTER_MS = 2500   # after the last action ends
SETTLE_MS = 150            # after a click handler returns: a worker it queued still belongs to it
STARTUP_GRACE_MS = 5000

# Button labels (English sources; also matched through tr() in the button's
# contexts) that start a process the user wants to watch.
ACTION_SOURCES = (
    "Apply", "Apply to Document", "Apply to Image", "Apply as New Document", "Apply as New",
    "Apply to Current View", "Apply to Active View", "Apply to Active Document", "Apply to group",
    "Apply Neutralization", "Apply HF Enhancements", "Apply - Split HF && LF", "Apply (in place)",
    "Apply && Close", "Execute", "Run", "Run SEP Extraction", "Run Hunter", "Run Fit",
    "Run Alignment", "Calibrate", "Measure", "Process", "Process Single Image", "Generate",
    "Generate Spikes", "Render", "Calculate", "Calculate SNR", "Compute Zero Points", "Combine",
    "Combine → New", "Combine → Update", "Merge → New Document", "Merge → Push to View", "Extract",
    "Create Palettes", "Create Outputs", "Create Annotated Image", "Build", "Build Mosaic",
    "Build Selected", "Solve", "Plate Solve This Image", "Start Registration", "Register selected",
    "Align", "Analyze", "Analyze Star", "Analyse Selected Object", "Detect Satellite Trails",
    "Fit Model", "Split Layers to Documents", "Push", "Push Final to New View", "Push LF", "Push HF",
    "Start", "Apply to View Bundle", "Create Collage", "Deconvolve", "Remove Stars", "Denoise",
    "Sharpen", "Stack", "Stack Now", "Integrate", "Register", "3. Apply",
)
SOFT_SOURCES = ("Preview", "Show Preview", "Update Preview", "Refresh Preview", "Preview Combine")
# Windows with a log of their own: activity() stays out of work they start.
OWN_LOG_WINDOWS = frozenset({"StackingSuiteDialog"})
# Tool windows that commit with a plain OK (accept role of a QDialogButtonBox).
# Not every OK: in a settings dialog it applies nothing.
OK_IS_ACTION_WINDOWS = frozenset({"LinearFitDialog"})
# Windows whose buttons never count: own log, or not a tool.
NO_CONSOLE_WINDOWS = frozenset({"StackingSuiteDialog", "QMessageBox", "ActionPrompt",
                                "QFileDialog", "QInputDialog", "QColorDialog", "QFontDialog"})
# Tools whose work comes in steps (fetch, model, apply) and writes a lot along
# the way: once a step opens the console, it stays open until the tool window
# closes instead of hiding after each step. A preview there is a step too.
KEEP_OPEN_WINDOWS = frozenset({"SurveyGradientDialog", "SFCCDialog", "SSSCDialog", "ABEDialog"})
# Buttons that run a step without changing the image (SRGC's fetch and model):
# they get "✓ finished", never "nothing was applied".
TASK_SOURCES = ("1. Fetch Reference", "2. Model && Correct", "Run diagnostics")

# A thread whose class name contains one of these is never part of an action...
_SKIP_CLASS_WORDS = ("probe", "availability", "watch", "monitor", "updatecheck", "thumb")
# ...nor one started from a function (or a few callers up) named like these.
_SKIP_FUNC_WORDS = ("thumb", "hover", "_bg", "background", "precompute", "prefetch", "warm")
# Started by the click handler itself, a thread is the work, whatever it's
# called (Convolution's Push runs on a _PreviewWorker). Started afterwards,
# in the settle window, a preview / display refresh is a side effect.
_SETTLE_SKIP_WORDS = ("preview", "display")

_follower: "ProcessConsoleFollower | None" = None


def open_while_processing() -> bool:
    try:
        return QSettings().value(OPEN_KEY, True, type=bool)
    except Exception:
        return True


def _clean(text: str) -> str:
    t = (text or "").replace("&&", "\0").replace("&", "").replace("\0", "&").strip()
    for tail in ("…", "...", "▶"):
        if t.endswith(tail):
            t = t[: -len(tail)].rstrip()
    return t


_label_cache: dict = {}


def button_kind(btn) -> str | None:
    """"action", "task", "soft" or None for a QPushButton, from its label."""
    try:
        text = _clean(btn.text())
        win = btn.window()
    except Exception:
        return None
    if not text or win is None:
        return None
    if _follower is not None and win is _follower.main:
        return None
    if type(win).__name__ in NO_CONSOLE_WINDOWS or isinstance(win, QDockWidget):
        return None
    if type(win).__name__ in OK_IS_ACTION_WINDOWS:
        box = btn.parentWidget()
        try:
            if isinstance(box, QDialogButtonBox) and \
                    box.buttonRole(btn) == QDialogButtonBox.ButtonRole.AcceptRole:
                return "action"
        except Exception:
            pass
    ctxs = []
    w = btn.parentWidget()
    while w is not None:
        ctxs.append(type(w).__name__)
        if w is win:
            break
        w = w.parentWidget()
    key = tuple(ctxs)
    labels = _label_cache.get(key)
    if labels is None:
        labels = {}
        for kind, sources in (("soft", SOFT_SOURCES), ("action", ACTION_SOURCES), ("task", TASK_SOURCES)):
            for src in sources:
                labels[_clean(src)] = kind
                for c in ctxs:
                    try:
                        labels.setdefault(_clean(QCoreApplication.translate(c, src)), kind)
                    except Exception:
                        pass
        _label_cache[key] = labels
    return labels.get(text)


# ---------------------------------------------------------------------------
# Hooks: QThread.start, edits, button clicks
# ---------------------------------------------------------------------------

def install_thread_hook() -> None:
    """Wrap QThread.start once (idempotent). Python calls to start() on any
    QThread or subclass, super().start() included, go through the wrapper."""
    if getattr(QThread.start, "_saspro_job_hook", False):
        return
    orig = QThread.start

    def start(self, *args, **kwargs):
        try:
            _on_thread_start(self)
        except Exception:
            pass
        return orig(self, *args, **kwargs)

    start._saspro_job_hook = True
    start.__doc__ = orig.__doc__
    QThread.start = start


def _install_edit_hook() -> None:
    """Count image edits (each document class's own apply_edit) so an action
    can tell "finished" from "nothing was applied"."""
    try:
        from setiastro.saspro import doc_manager as dm
    except Exception:
        return
    for name in ("ImageDocument", "_RoiViewDocument", "LiveViewDocument"):
        cls = getattr(dm, name, None)
        if cls is None or "apply_edit" not in cls.__dict__:
            continue
        fn = cls.__dict__["apply_edit"]
        if getattr(fn, "_saspro_edit_hook", False):
            continue

        def make(orig):
            def apply_edit(self, *a, **k):
                f = _follower
                if f is not None:
                    f.edits += 1
                return orig(self, *a, **k)
            apply_edit._saspro_edit_hook = True
            apply_edit.__doc__ = orig.__doc__
            return apply_edit
        cls.apply_edit = make(fn)


def _caller_funcs(depth: int = 3, n: int = 10):
    funcs, f = [], sys._getframe(depth)
    for _ in range(n):
        if f is None:
            break
        funcs.append(f.f_code.co_name.lower())
        f = f.f_back
    return funcs


def _on_thread_start(thread: QThread) -> None:
    fol = _follower
    if fol is None or threading.current_thread() is not threading.main_thread():
        return
    a = fol.current_action()
    if a is None:
        return
    in_handler = a is fol.action
    cls = type(thread).__name__.lower()
    funcs = _caller_funcs()
    cls_words = _SKIP_CLASS_WORDS if in_handler else _SKIP_CLASS_WORDS + _SETTLE_SKIP_WORDS
    func_words = _SKIP_FUNC_WORDS if in_handler else _SKIP_FUNC_WORDS + _SETTLE_SKIP_WORDS
    if any(w in cls for w in cls_words):
        return
    if any(any(w in fn for w in func_words) for fn in funcs):
        return
    fol.job_started(thread, a)


class _ButtonHook(QObject):
    """App-wide: a left click on a tool window's action button begins an
    action on the release (before the tool's own handler runs); a slot
    connected at the press runs after the tool's clicked handlers and ends it."""

    def __init__(self, fol):
        super().__init__(fol)
        self._fol = fol
        self._pending = None      # (button ref, kind): pressed, not released yet
        self._awaiting: dict = {} # id(button) -> {"released": bool}: action begun, click due

    def _disconnect(self, btn):
        for sig, slot in ((btn.clicked, self._clicked), (btn.released, self._released)):
            try:
                sig.disconnect(slot)
            except Exception:
                pass

    def _drop_pending(self):
        p, self._pending = self._pending, None
        btn = p[0]() if p is not None else None
        if btn is not None and id(btn) not in self._awaiting:
            self._disconnect(btn)

    def eventFilter(self, obj, ev):
        try:
            t = ev.type()
            if t == QEvent.Type.MouseButtonPress and isinstance(obj, QPushButton):
                if ev.button() == Qt.MouseButton.LeftButton:
                    self._drop_pending()
                    kind = button_kind(obj)
                    if kind is not None and obj.isEnabled() and id(obj) not in self._awaiting:
                        obj.clicked.connect(self._clicked)
                        obj.released.connect(self._released)
                        self._pending = (weakref.ref(obj), kind)
            elif t == QEvent.Type.MouseButtonRelease and self._pending is not None:
                btn, kind = self._pending[0](), self._pending[1]
                if obj is btn and ev.button() == Qt.MouseButton.LeftButton:
                    will_click = btn.isDown() and btn.rect().contains(ev.position().toPoint())
                    if will_click:
                        self._pending = None          # stays connected until it fires
                        aw = {"released": False, "ref": weakref.ref(btn)}
                        self._awaiting[id(btn)] = aw
                        win = btn.window()
                        name = (win.windowTitle() or type(win).__name__).strip()
                        self._fol.action_begin(name, _clean(btn.text()),
                                               kind=kind, button=btn)
                        # Painting the console ran the event loop: if anything
                        # took focus, QAbstractButton dropped its pressed state
                        # and would swallow the user's click. Put it back.
                        if not btn.isDown():
                            btn.setDown(True)
                        # ...and if the click still doesn't happen, don't leave
                        # the action open.
                        QTimer.singleShot(0, lambda k=id(btn), aw=aw: self._verify(k, aw))
                    else:
                        self._drop_pending()
            elif t == QEvent.Type.Hide and self._fol._pins:
                if obj.isWidgetType() and obj.isWindow():
                    self._fol.window_hidden(obj)
        except Exception:
            pass
        return False

    @_safe
    def _released(self, *_a):
        btn = self.sender()
        aw = self._awaiting.get(id(btn)) if btn is not None else None
        if aw is not None:
            aw["released"] = True     # emitted just before clicked: the click is on

    @_safe
    def _verify(self, key, aw):
        if self._awaiting.get(key) is aw and not aw["released"]:
            del self._awaiting[key]   # the click was lost
            btn = aw["ref"]()
            if btn is not None:
                self._disconnect(btn)
            self._fol.action_end()

    @_safe
    def _clicked(self, *_a):
        btn = self.sender()
        if btn is not None:
            self._disconnect(btn)
            self._awaiting.pop(id(btn), None)
        self._fol.action_end()

# ---------------------------------------------------------------------------
# Long processes started from anywhere
# ---------------------------------------------------------------------------

def _in_own_log_window(parent) -> bool:
    w = parent
    try:
        while w is not None:
            if type(w).__name__ in OWN_LOG_WINDOWS:
                return True
            w = w.parentWidget() if hasattr(w, "parentWidget") else None
    except Exception:
        return False
    return False


@contextmanager
def activity(name: str, label: str = "", *, parent=None, image: str | None = None):
    """Open the console around a long process, whatever started it: a menu,
    an action prompt ("Plate Solve and Retry"), another tool.

        with activity("Plate Solver", parent=self):
            ...

    Inside a button action it joins that action (no second ▶ line); on its
    own it writes ▶ / "✓ <name> finished in N s". The ▶ line names the active
    image ("on M31"); `image` overrides that, and "" leaves it out (a project
    save is about every image, not the active one). A no-op off the GUI
    thread, without the GUI, and when `parent` sits in a window with its own
    log (Stacking Suite). Never raises."""
    fol = _follower
    began = False
    try:
        if fol is not None and threading.current_thread() is threading.main_thread() \
                and not _in_own_log_window(parent):
            win = None
            try:
                win = parent.window() if parent is not None and hasattr(parent, "window") else None
            except Exception:
                win = None
            fol.action_begin(name, label, kind="task", window=win, image=image)
            began = True
    except Exception:
        began = False
    try:
        yield
    finally:
        if began:
            try:
                fol.action_end()
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Calculation details: the "equations" a tool writes under its ▶ line
# ---------------------------------------------------------------------------

def detail(*lines) -> None:
    """Write what a tool computed under its "▶ <tool>" line, PixInsight style:
    the formula with the user's numbers, per-channel results, counts, fit
    quality. English (logs aren't translated); a few lines per Apply, never
    per pixel or per tile, never from a preview. Each argument may hold
    several lines. Safe from any thread; a no-op without the GUI (headless
    runs, worker processes); never raises.

        from setiastro.saspro.process_console import detail
        detail("x' = (x - c0) / (1 - c0)",
               f"R: c0 = {c0[0]:.5f}   G: c0 = {c0[1]:.5f}   B: c0 = {c0[2]:.5f}")
    """
    fol = _follower
    if fol is None:
        return
    try:
        out = []
        for ln in lines:
            out.extend(str(ln).splitlines() or [""])
        text = "\n".join(out)
        if threading.current_thread() is threading.main_thread():
            fol.write_detail(text)
        else:
            fol._detail_sig.emit(text)
    except Exception:
        pass


# ---------------------------------------------------------------------------
# The floating console
# ---------------------------------------------------------------------------

_POPUP_CSS = """
QFrame#ProcessConsolePopup { background: #1e1e1e; border: 1px solid %(border)s; }
QLabel#pcTitle { color: #d4d4d4; font-weight: 600; padding-left: 2px; }
QToolButton { color: #bdbdbd; background: transparent; border: none; padding: 1px 6px; }
QToolButton:hover { color: #ffffff; background: #333333; }
QPlainTextEdit { background: #1e1e1e; color: #cccccc; border: none;
    font-family: 'Cascadia Mono', 'Consolas', 'Menlo', 'DejaVu Sans Mono', monospace; font-size: 11px; }
"""
# Internal tracing kept out of the console (it stays in the System Log):
# the drop handler's "[HCD] DROP cid=..., target_sw=<PyQt6...>" sniffer.
_CONSOLE_SKIP_PREFIXES = ("[HCD]",)
_LINE_COLORS = {"start": "#9cdcfe", "ok": "#89d185", "none": "#8a8a8a",
                "error": "#ff6666", "warn": "#ffcc44", "text": "#cccccc"}


class _ConsolePopup(QFrame):
    """A small terminal floating over the lower right of the main window's
    image area, shown while a tool runs when the System Log panel is hidden.

    A child overlay of the main window, not a window of its own: showing a
    top-level window can activate it, which takes focus from the tool's
    button in the middle of the click (QAbstractButton then drops the
    click). A child never activates anything, on any platform."""

    MAX_LINES = 400
    W, H = 560, 190

    def __init__(self, fol, main):
        super().__init__(main)
        self.setObjectName("ProcessConsolePopup")
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.hide()
        self._fol = fol
        self._main = main
        self._error = False
        self._last_paint = 0.0
        self._partial = ""          # printed text without its newline yet

        lay = QVBoxLayout(self)
        lay.setContentsMargins(6, 3, 4, 6)
        lay.setSpacing(2)
        head = QHBoxLayout()
        head.setSpacing(2)
        title = QLabel(self.tr("Process Console"), self)
        title.setObjectName("pcTitle")
        head.addWidget(title)
        head.addStretch(1)
        self._btn_log = QToolButton(self)
        self._btn_log.setText(self.tr("System Log"))
        self._btn_log.setToolTip(self.tr("Open the System Log panel, with everything written so far."))
        self._btn_log.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._btn_log.clicked.connect(lambda *_: fol.open_system_log())
        head.addWidget(self._btn_log)
        self._btn_close = QToolButton(self)
        self._btn_close.setText("✕")
        self._btn_close.setToolTip(self.tr("Close the console until this process is done. "
                                           "Turn it off with Open while processing in the System Log."))
        self._btn_close.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._btn_close.clicked.connect(lambda *_: fol.dismiss_popup())
        head.addWidget(self._btn_close)
        lay.addLayout(head)

        self.view = QPlainTextEdit(self)
        self.view.setReadOnly(True)
        self.view.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.view.setMaximumBlockCount(self.MAX_LINES)
        self.view.setLineWrapMode(QPlainTextEdit.LineWrapMode.WidgetWidth)
        self.view.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        lay.addWidget(self.view, 1)
        self._restyle()
        self.resize(self.W, self.H)
        main.installEventFilter(self)
        self._area = None
        try:
            mdi = getattr(main, "mdi", None)
            self._area = mdi.viewport() if mdi is not None else None
            if self._area is not None:
                self._area.installEventFilter(self)   # resized when docks open/close
        except Exception:
            self._area = None

    def _restyle(self):
        self.setStyleSheet(_POPUP_CSS % {"border": "#c62828" if self._error else "#3c3c3c"})

    @_safe
    def set_error(self, on: bool):
        if bool(on) != self._error:
            self._error = bool(on)
            self._restyle()

    # -- placement ---------------------------------------------------------------
    @_safe
    def place(self, avoid_global=None):
        """Inside the image area, in the main window's coordinates: lower
        right, unless the tool window (avoid_global, its global frame rect)
        covers that. A child overlay can't draw over a tool window, so it
        takes the spot the tool covers least: the four corners, then strips
        beside the tool window (shrunk to as little as 320 x 110 to fit).
        Ties go to the lower right."""
        main = self._main
        if avoid_global is not None:
            self._avoid_global = avoid_global
        avoid_global = getattr(self, "_avoid_global", None)
        area = self._area if self._area is not None and self._area.isVisible() else main.centralWidget()
        if area is None or not area.isVisible():
            area = main
        r = area.rect()
        tl = area.mapTo(main, r.topLeft())
        A = QRect(tl, r.size())                       # the image area, main-window coords
        m = 14
        w = max(320, min(self.W, A.width() - 2 * m))
        h = max(110, min(self.H, A.height() - 2 * m))
        cands = [QRect(A.right() - w - m, A.bottom() - h - m, w, h),     # lower right
                 QRect(A.left() + m, A.bottom() - h - m, w, h),          # lower left
                 QRect(A.right() - w - m, A.top() + m, w, h),            # upper right
                 QRect(A.left() + m, A.top() + m, w, h)]                 # upper left
        av = None
        if avoid_global is not None:
            av = QRect(main.mapFromGlobal(avoid_global.topLeft()), avoid_global.size())
            # strips beside the tool window, inside the area
            below_h = A.bottom() - m - (av.bottom() + m)
            above_h = (av.top() - m) - (A.top() + m)
            if below_h >= 110:
                hh = min(h, below_h)
                cands.append(QRect(A.right() - w - m, A.bottom() - hh - m, w, hh))
                cands.append(QRect(A.left() + m, A.bottom() - hh - m, w, hh))
            if above_h >= 110:
                hh = min(h, above_h)
                cands.append(QRect(A.right() - w - m, A.top() + m, w, hh))
            right_w = A.right() - m - (av.right() + m)
            left_w = (av.left() - m) - (A.left() + m)
            if right_w >= 320:
                ww = min(w, right_w)
                cands.append(QRect(A.right() - ww - m, A.bottom() - h - m, ww, h))
            if left_w >= 320:
                ww = min(w, left_w)
                cands.append(QRect(A.left() + m, A.bottom() - h - m, ww, h))

        def covered(rc):
            if av is None:
                return 0
            i = rc.intersected(av)
            return 0 if i.isEmpty() else i.width() * i.height()
        best = min(range(len(cands)), key=lambda k: (covered(cands[k]), k))
        self.setGeometry(cands[best])
        self.raise_()

    def eventFilter(self, obj, ev):
        try:
            if self.isVisible() and (obj is self._main or obj is self._area) \
                    and ev.type() in (QEvent.Type.Resize, QEvent.Type.Move):
                self.place()
        except Exception:
            pass
        return False

    # -- text --------------------------------------------------------------------
    @_safe
    def clear_run(self):
        self.view.clear()
        self._partial = ""
        self.set_error(False)

    @_safe
    def add_line(self, line: str, kind: str = "text"):
        doc = self.view.document()
        cur = QTextCursor(doc)
        cur.movePosition(QTextCursor.MoveOperation.End)
        if not doc.isEmpty():
            cur.insertBlock()
        fmt = QTextCharFormat()
        fmt.setForeground(QColor(_LINE_COLORS.get(kind, _LINE_COLORS["text"])))
        if kind == "start":
            fmt.setFontWeight(QFont.Weight.DemiBold)
        cur.insertText(line, fmt)
        sb = self.view.verticalScrollBar()
        sb.setValue(sb.maximum())
        self._live_paint()

    @_safe
    def replace_last(self, line: str, kind: str = "text"):
        """A progress line rewritten in place (text printed after a \\r)."""
        doc = self.view.document()
        if doc.isEmpty():
            self.add_line(line, kind)
            return
        cur = QTextCursor(doc)
        cur.movePosition(QTextCursor.MoveOperation.End)
        cur.movePosition(QTextCursor.MoveOperation.StartOfBlock, QTextCursor.MoveMode.KeepAnchor)
        fmt = QTextCharFormat()
        fmt.setForeground(QColor(_LINE_COLORS.get(kind, _LINE_COLORS["text"])))
        cur.insertText(line, fmt)
        self._live_paint()

    @_safe
    def _live_paint(self):
        """Lines written by a tool working on the GUI thread would wait for
        the end of its handler: repaint now and then, so they appear live."""
        if not self.isVisible() or threading.current_thread() is not threading.main_thread():
            return
        now = time.monotonic()
        if now - self._last_paint >= 0.1:
            self._last_paint = now
            try:
                self.view.viewport().repaint()
            except Exception:
                pass


# ---------------------------------------------------------------------------
# The follower
# ---------------------------------------------------------------------------

class ProcessConsoleFollower(QObject):
    """Follows user actions (see the module docstring); shows the floating
    console while one runs, unless the System Log panel is already open."""

    _finished_sig = pyqtSignal(object)   # id(thread): 64-bit, too big for int
    _detail_sig = pyqtSignal(str)        # detail() from a worker thread

    def __init__(self, main, dock):
        super().__init__(dock)
        global _follower
        self.main = main
        self._dock = dock
        self._armed = False
        self._dismissed = False      # the user closed the console during this run
        self._errors_at_start = 0
        self.edits = 0               # image edits counted by the apply_edit hook
        self.action = None           # the action whose handler is running (dict), or None
        self._open: list = []        # actions not finished yet (handler or threads running)
        self._jobs: dict = {}        # id(thread) -> (action, t0, ref)
        self._pins: list = []        # weakrefs: open KEEP_OPEN_WINDOWS tools that ran a step
        self._popup = None

        self._finished_sig.connect(self.job_finished)
        self._detail_sig.connect(self.write_detail)
        self._hide_timer = QTimer(self)
        self._hide_timer.setSingleShot(True)
        self._hide_timer.timeout.connect(self._run_over)
        self._tick = QTimer(self)
        self._tick.setInterval(250)
        self._tick.timeout.connect(self._check)
        QTimer.singleShot(STARTUP_GRACE_MS, self._arm)
        dock.visibilityChanged.connect(self._on_dock_visibility)
        _follower = self
        install_thread_hook()
        _install_edit_hook()
        try:
            dm = getattr(main, "docman", None) or getattr(main, "doc_manager", None)
            if dm is not None and hasattr(dm, "documentAdded"):
                dm.documentAdded.connect(self._on_doc_added)
        except Exception:
            pass
        self._button_hook = _ButtonHook(self)
        app = QApplication.instance()
        if app is not None:
            app.installEventFilter(self._button_hook)

    @_safe
    def _arm(self):
        self._armed = True

    @_safe
    def _on_doc_added(self, *_a):
        self.edits += 1          # "Apply as New Document" and friends

    def popup(self) -> _ConsolePopup:
        if self._popup is None:
            self._popup = _ConsolePopup(self, self.main)
        return self._popup

    def _run_active(self) -> bool:
        return bool(self._open) or (self._popup is not None and self._popup.isVisible())

    # -- writing -----------------------------------------------------------------
    @_safe
    def _write(self, line: str, kind: str = "text"):
        """Into the System Log (the record) and, during a run, the console.
        Not print(): its stream may be a cp1252 console that can't encode ▶ / ✓.
        Written as a tool message, so it stays when "Program output" is off."""
        try:
            post = getattr(self._dock, "append_status", None) or self._dock.append_text
            post(line)
        except Exception:
            pass
        if self._run_active():
            try:
                if kind == "text":
                    kind = self._level(line)
                self.popup().add_line(line, kind)
            except Exception:
                pass

    @_safe
    def write_detail(self, text: str):
        for ln in str(text).split("\n"):
            self._write("   " + ln)

    def _level(self, text: str) -> str:
        try:
            lv = self._dock._classify(text)
        except Exception:
            lv = "info"
        return lv if lv in ("error", "warn") else "text"

    @_safe
    def on_log_text(self, text: str):
        """Everything printed (stdout/stderr, any thread; the System Log has
        it already): mirrored into the console during a run."""
        if not text or not self._run_active():
            return
        try:
            p = self.popup()
            buf = p._partial + text
            parts = buf.split("\n")
            p._partial = parts.pop()
            for seg in parts:
                if "\r" in seg:
                    seg = seg.split("\r")[-1]
                if seg.strip() and not seg.lstrip().startswith(_CONSOLE_SKIP_PREFIXES):
                    p.add_line(seg.rstrip(), self._level(seg))
            if "\r" in p._partial:
                tail = p._partial.split("\r")[-1]
                p._partial = ""
                if tail.strip():
                    p.replace_last(tail.rstrip(), self._level(tail))
        except Exception:
            pass

    def _image_name(self) -> str:
        try:
            sw = self.main.mdi.activeSubWindow()
            doc = getattr(sw.widget(), "document", None) if sw is not None else None
            name = doc.display_name() if doc is not None else ""
            return str(name or "")
        except Exception:
            return ""

    # -- actions ---------------------------------------------------------------
    def current_action(self):
        """The action a thread starting now belongs to: the one whose handler
        is running, else one whose handler returned within SETTLE_MS."""
        if self.action is not None:
            return self.action
        now = time.monotonic()
        for a in reversed(self._open):
            if a["t_end"] is not None and (now - a["t_end"]) * 1000.0 <= SETTLE_MS:
                return a
        return None

    @_safe
    def action_begin(self, name: str, label: str = "", *, kind: str = "action", button=None,
                     window=None, image: str | None = None):
        """kind: "action" (a button), "soft" (a preview button), "drop" or
        "task" (activity() or a step button: always gets its ✓ line). window:
        the tool window the console should stay clear of (default: the
        button's)."""
        win = None
        try:
            win = window if window is not None else (button.window() if button is not None else None)
            self._tool_win = weakref.ref(win) if win is not None and win is not self.main else None
        except Exception:
            self._tool_win = None
        if win is not None and self._pin(win) and kind == "soft":
            kind = "task"                       # a step of a multi-step tool, not a tuning preview
        a = self.action
        if a is not None:                       # nested: a dialog's button inside a handler ...
            a["depth"] += 1
            return
        if not self._open:                      # a new run
            # (a close by the user lasts until the runs pause: _run_over)
            self._hide_timer.stop()
            p = self._popup
            if p is not None:
                if not p.isVisible():
                    p.clear_run()
                p.set_error(False)
            self._errors_at_start = getattr(self._dock, "error_count", 0)
        a = {"name": name or "Process", "label": label, "kind": kind, "t0": time.monotonic(),
             "t_end": None, "edits0": self.edits, "jobs": set(), "had_jobs": False, "depth": 1,
             "written": False, "button": weakref.ref(button) if button is not None else None,
             "image": image}
        self.action = a
        self._open.append(a)
        self._hide_timer.stop()
        if not self._tick.isActive():
            self._tick.start()
        if kind != "soft":
            self._show(paint=True)
            self._write_start(a)

    @_safe
    def _write_start(self, a):
        if a["written"]:
            return
        a["written"] = True
        what = f"{a['name']}: {a['label']}" if a["label"] and a["label"] != a["name"] else a["name"]
        image = a.get("image")
        if image is None:
            image = self._image_name()
        self._write(f"▶ {what}" + (f" on {image}" if image else ""), "start")
        p = self._popup
        if p is not None and p.isVisible():
            p._live_paint()

    @_safe
    def action_end(self):
        a = self.action
        if a is None:
            return
        a["depth"] -= 1
        if a["depth"] > 0:
            return
        self.action = None
        a["t_end"] = time.monotonic()
        QTimer.singleShot(SETTLE_MS, lambda a=a: self._settle(a))

    @_safe
    def _settle(self, a):
        if a in self._open and not a["jobs"]:
            self._finish(a)

    @_safe
    def _finish(self, a):
        if a not in self._open:
            return
        dt = time.monotonic() - a["t0"]
        changed = self.edits != a["edits0"]
        if a["kind"] == "soft":
            if a["written"] or dt * 1000.0 >= SHOW_AFTER_MS:
                self._write_start(a)
                self._write(f"✓ {a['name']} finished in {dt:.1f} s", "ok")
        elif changed or a["had_jobs"] or a["kind"] == "task":
            self._write(f"✓ {a['name']} finished in {dt:.1f} s", "ok")
        elif a["kind"] == "action":
            self._write(f"· {a['name']}: nothing was applied", "none")
        self._open.remove(a)
        if not self._open:
            if not self._jobs:
                self._tick.stop()
            quick = a["kind"] == "drop" and not (changed or a["had_jobs"])
            self._hide_timer.start(0 if quick else JOB_HIDE_AFTER_MS)

    # -- multi-step tools (KEEP_OPEN_WINDOWS) -----------------------------------
    def _pin(self, win) -> bool:
        """Keep the console open while `win` stays open, if it is a
        KEEP_OPEN_WINDOWS tool. True when it is."""
        try:
            if type(win).__name__ not in KEEP_OPEN_WINDOWS:
                return False
        except Exception:
            return False
        if not any(r() is win for r in self._pins):
            self._pins.append(weakref.ref(win))
            try:   # deleted without a Hide event first
                win.destroyed.connect(lambda *_a: QTimer.singleShot(0, self._pins_changed))
            except Exception:
                pass
        return True

    def _pinned_open(self) -> bool:
        """A pinned tool window is still open (pruning closed / deleted ones)."""
        live = []
        for r in self._pins:
            w = r()
            try:
                if w is not None and w.isVisible():
                    live.append(r)
            except RuntimeError:            # the C++ window is gone
                pass
        self._pins = live
        return bool(live)

    @_safe
    def window_hidden(self, win):
        """A top-level window was hidden (closed, usually): if it was a pinned
        tool, check once the hide is through."""
        if any(r() is win for r in self._pins):
            QTimer.singleShot(0, self._pins_changed)

    @_safe
    def _pins_changed(self):
        if not self._pinned_open() and not self._open and not self._jobs:
            self._hide_timer.start(JOB_HIDE_AFTER_MS)

    # -- worker threads of an action -------------------------------------------
    @_safe
    def job_started(self, thread: QThread, a):
        key = id(thread)
        self._jobs[key] = (a, time.monotonic(), weakref.ref(thread))
        a["jobs"].add(key)
        a["had_jobs"] = True
        if not getattr(thread, "_saspro_job_connected", False):
            try:
                # finished is emitted on the worker thread: hop to ours via a signal.
                # Many tool threads redefine finished with arguments (WIMI's atlas
                # thread: a list; Blemish Blaster: an array); PyQt passes those to
                # the slot, so *_a takes them and k stays the key.
                thread.finished.connect(lambda *_a, k=key: self._finished_sig.emit(k))
                thread._saspro_job_connected = True
            except Exception:
                pass
        if not self._tick.isActive():
            self._tick.start()

    @_safe
    def job_finished(self, key):
        try:
            entry = self._jobs.pop(key, None)
        except TypeError:                   # not a key (an unhashable signal argument)
            return
        if entry is None:
            return
        a = entry[0]
        a["jobs"].discard(key)
        if not a["jobs"] and a["t_end"] is not None and \
                (time.monotonic() - a["t_end"]) * 1000.0 >= SETTLE_MS:
            self._finish(a)

    @_safe
    def _check(self):
        now = time.monotonic()
        for k, (_a, t0, ref) in list(self._jobs.items()):
            th = ref()
            try:
                gone = th is None or not th.isRunning()
            except RuntimeError:
                gone = True
            if gone and now - t0 > 2.0:
                self.job_finished(k)        # thread gone without a finished signal
        a = self.action
        if a is not None and a["button"] is not None and a["button"]() is None:
            # the button was deleted inside its own handler: its clicked slot
            # will never run
            a["depth"] = 1
            self.action_end()
        for a in list(self._open):
            if a["kind"] == "soft" and not a["written"] and a["jobs"] and \
                    (now - a["t0"]) * 1000.0 >= SHOW_AFTER_MS:
                self._show(paint=False)     # a long threaded preview
                self._write_start(a)
        if not self._open and not self._jobs:
            self._tick.stop()

    # -- show / hide -----------------------------------------------------------
    @_safe
    def _show(self, *, paint: bool):
        if not self._armed or self._dismissed or not open_while_processing():
            return
        main = self.main
        try:
            if main is None or not main.isVisible() or main.isMinimized():
                return
            if self._dock.isVisible():
                return              # the user has the System Log open: the lines go there
        except Exception:
            return
        p = self.popup()
        if not p.isVisible():
            avoid = None
            try:
                tw = self._tool_win() if getattr(self, "_tool_win", None) is not None else None
                if tw is not None and tw.isVisible() and tw.isWindow():
                    avoid = tw.frameGeometry()
            except Exception:
                avoid = None
            p._avoid_global = None
            p.place(avoid)
            p.show()
        p.raise_()
        if paint:
            # Most tools apply on the GUI thread, which then freezes until
            # they're done: lay out and paint the console now, before the
            # handler runs.
            try:
                for _ in range(2):
                    QApplication.processEvents(QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents)
            except Exception:
                pass

    @_safe
    def _run_over(self):
        if self._open or self._jobs:
            return
        p = self._popup
        if p is not None and p.isVisible():
            if getattr(self._dock, "error_count", 0) > self._errors_at_start:
                p.set_error(True)   # an error: stays until the user closes it
                return
            if self._pinned_open():
                return              # a multi-step tool is open: stays until it closes
            if p.underMouse():
                self._hide_timer.start(1500)
                return
            p.hide()
        elif self._pinned_open():
            return                  # closed by the user: stays closed until the tool closes
        self._dismissed = False

    @_safe
    def dismiss_popup(self):
        if self._popup is not None:
            self._popup.hide()
        if self._open or self._pinned_open():
            self._dismissed = True

    @_safe
    def open_system_log(self):
        try:
            self._dock.setVisible(True)
            self._dock.raise_()
        except Exception:
            pass

    @_safe
    def _on_dock_visibility(self, visible: bool):
        # The System Log took over: the console has nothing to add.
        if visible and self._popup is not None and self._popup.isVisible():
            self._popup.hide()
