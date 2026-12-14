#saspro/system_log_dock.py
"""
System Log Dock — echoes stdout/stderr with ANSI color rendering,
log-level filtering, search, and copy/clear controls.

It is also the one log panel: the old Console / Status panel is merged in.
The messages tools post for the user (main_window._log, the process
console's action lines) land here as "tool" lines, drawn bold so they stand
out from printed output; unticking "Program output" shows only those, the
view the Console / Status panel used to give. ConsoleCompat is the hook that
keeps every old ``mw.console`` / ``mw._log`` caller working.
"""
from __future__ import annotations

import re
from collections import deque
from datetime import datetime

from PyQt6.QtCore import Qt, QTimer, QCoreApplication, QSettings, QObject, pyqtSignal, pyqtSlot
from PyQt6.QtGui import (
    QColor, QFont, QTextCharFormat, QTextCursor, QGuiApplication
)
from PyQt6.QtWidgets import (
    QDockWidget, QWidget, QVBoxLayout, QHBoxLayout,
    QTextEdit, QPushButton, QLineEdit, QCheckBox, QLabel
)


def _tr(text: str) -> str:
    return QCoreApplication.translate("SystemLogDock", text)

# ---------------------------------------------------------------------------
# ANSI → QColor map (standard 8 + bright 8)
# ---------------------------------------------------------------------------
_ANSI_COLORS = {
    30: "#555555", 31: "#cc3333", 32: "#33cc33", 33: "#ccaa00",
    34: "#3399cc", 35: "#cc33cc", 36: "#33cccc", 37: "#cccccc",
    90: "#888888", 91: "#ff5555", 92: "#55ff55", 93: "#ffff55",
    94: "#5599ff", 95: "#ff55ff", 96: "#55ffff", 97: "#ffffff",
}

_ANSI_RE = re.compile(r'\033\[([0-9;]*)m')

# Simple heuristics to auto-tag log level from plain text
_LEVEL_RE = re.compile(
    r'\b(error|exception|traceback|failed|critical)\b', re.IGNORECASE
)
_WARN_RE  = re.compile(r'\b(warning|warn)\b', re.IGNORECASE)


def _parse_ansi(text: str) -> list[tuple[str, QTextCharFormat]]:
    """
    Split `text` into (chunk, format) pairs, respecting ANSI SGR codes.
    Returns a list ready to insert into a QTextEdit.
    """
    result: list[tuple[str, QTextCharFormat]] = []
    fmt = QTextCharFormat()
    pos = 0

    for m in _ANSI_RE.finditer(text):
        # plain chunk before this escape
        chunk = text[pos:m.start()]
        if chunk:
            result.append((chunk, QTextCharFormat(fmt)))
        pos = m.end()

        codes = [int(c) for c in m.group(1).split(";") if c.isdigit()] or [0]
        i = 0
        while i < len(codes):
            c = codes[i]
            if c == 0:
                fmt = QTextCharFormat()
            elif c == 1:
                fmt.setFontWeight(QFont.Weight.Bold)
            elif c == 3:
                fmt.setFontItalic(True)
            elif c == 4:
                fmt.setFontUnderline(True)
            elif 30 <= c <= 37 or 90 <= c <= 97:
                fmt.setForeground(QColor(_ANSI_COLORS.get(c, "#cccccc")))
            elif c == 38 and i + 4 < len(codes) and codes[i+1] == 2:
                # 24-bit RGB:  38;2;R;G;B
                r, g, b = codes[i+2], codes[i+3], codes[i+4]
                fmt.setForeground(QColor(r, g, b))
                i += 4
            elif c == 39:
                fmt.clearForeground()
            i += 1

    # trailing plain text
    tail = text[pos:]
    if tail:
        result.append((tail, QTextCharFormat(fmt)))

    return result

_DEFAULT_FMT = QTextCharFormat()

# Where a line came from: printed to stdout/stderr, or posted by a tool for
# the user (what the Console / Status panel showed).
SRC_OUTPUT = "output"
SRC_TOOL = "tool"
_TOOL_COLOR = QColor("#ffffff")

SHOW_OUTPUT_KEY = "system_log/show_program_output"


def _item_text(item) -> str:
    """A QListWidgetItem's text, or the value itself as a string."""
    t = getattr(item, "text", None)
    if callable(t):
        try:
            return str(t())
        except Exception:
            pass
    return str(item)


class SystemLogDock(QDockWidget):
    """
    The log panel: printed output (stdout/stderr, through
    DockMixin._append_log_text) and the messages tools post (append_status,
    reached through ConsoleCompat by main_window._log), in one time-ordered
    list.
    """

    MAX_BLOCKS = 5_000

    def __init__(self, parent=None):
        super().__init__(_tr("System Log"), parent)
        self.setObjectName("SystemLogDock")
        self.setAllowedAreas(
            Qt.DockWidgetArea.BottomDockWidgetArea
            | Qt.DockWidgetArea.TopDockWidgetArea
            | Qt.DockWidgetArea.LeftDockWidgetArea
            | Qt.DockWidgetArea.RightDockWidgetArea
        )

        # ── root widget ──────────────────────────────────────────────────
        root = QWidget(self)
        lay  = QVBoxLayout(root)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.setSpacing(4)

        # ── toolbar row ──────────────────────────────────────────────────
        tb = QHBoxLayout()
        tb.setSpacing(6)

        # search
        self._search = QLineEdit(root)
        self._search.setPlaceholderText(self.tr("Search…"))
        self._search.setClearButtonEnabled(True)
        self._search.setMaximumWidth(220)
        self._search.textChanged.connect(self._on_search)
        tb.addWidget(self._search)

        # level filters
        tb.addWidget(QLabel(self.tr("Show:"), root))
        self._chk_info  = QCheckBox(self.tr("Info"),  root)
        self._chk_warn  = QCheckBox(self.tr("Warn"),  root)
        self._chk_error = QCheckBox(self.tr("Error"), root)
        for chk in (self._chk_info, self._chk_warn, self._chk_error):
            chk.setChecked(True)
            chk.toggled.connect(self._rebuild_visible)
            tb.addWidget(chk)

        # Printed output vs the messages tools post. Unticked, the panel
        # shows only the latter, as the Console / Status panel did.
        self._chk_output = QCheckBox(self.tr("Program output"), root)
        self._chk_output.setToolTip(self.tr(
            "Everything SASpro prints while it works: progress, values it "
            "measured, warnings. Untick it to see only the messages tools post "
            "when they run, as the Console / Status panel showed them."))
        try:
            show_output = QSettings().value(SHOW_OUTPUT_KEY, True, type=bool)
        except Exception:
            show_output = True
        self._chk_output.setChecked(bool(show_output))
        self._chk_output.toggled.connect(self._on_output_toggled)
        tb.addWidget(self._chk_output)

        tb.addStretch(1)

        # PixInsight-style process console: see process_console.py. Guarded:
        # the System Log must build even if the console module can't load.
        try:
            from setiastro.saspro.process_console import OPEN_KEY, open_while_processing
        except Exception:
            OPEN_KEY = "system_log/open_while_processing"

            def open_while_processing():
                try:
                    return QSettings().value(OPEN_KEY, True, type=bool)
                except Exception:
                    return True
        self._chk_follow = QCheckBox(self.tr("Open while processing"), root)
        self._chk_follow.setToolTip(self.tr(
            "While a tool runs, show a small console at the lower right of the window "
            "with what it is doing and the values it calculated, and hide it when the "
            "tool finishes. While this panel is open, the lines appear here instead. "
            "After an error the console stays open until you close it."))
        self._chk_follow.setChecked(open_while_processing())
        self._chk_follow.toggled.connect(lambda on: QSettings().setValue(OPEN_KEY, bool(on)))
        tb.addWidget(self._chk_follow)

        # buttons
        self._btn_copy  = QPushButton(self.tr("Copy All"), root)
        self._btn_clear = QPushButton(self.tr("Clear"),    root)
        self._btn_copy.clicked.connect(self._copy_all)
        self._btn_clear.clicked.connect(self._clear)
        tb.addWidget(self._btn_copy)
        tb.addWidget(self._btn_clear)

        lay.addLayout(tb)

        # ── log view ─────────────────────────────────────────────────────
        self.log_text = QTextEdit(root)
        self.log_text.setReadOnly(True)
        self.log_text.setLineWrapMode(QTextEdit.LineWrapMode.NoWrap)
        self.log_text.setStyleSheet(
            "QTextEdit {"
            "  background-color: #1e1e1e;"
            "  color: #cccccc;"
            "  font-family: 'Cascadia Mono', 'Consolas', 'Courier New', monospace;"
            "  font-size: 11px;"
            "  padding: 4px;"
            "}"
        )
        # The view drops its oldest lines like _entries does; it grew without
        # limit until a filter change rebuilt it.
        self.log_text.document().setMaximumBlockCount(self.MAX_BLOCKS + 1)
        lay.addWidget(self.log_text, 1)

        self.setWidget(root)

        # ── internal state ────────────────────────────────────────────────
        # Each entry: {"raw": str, "level": "info"|"warn"|"error", "ts": str,
        #              "src": SRC_OUTPUT | SRC_TOOL}
        self._entries: deque[dict] = deque(maxlen=self.MAX_BLOCKS)
        # error lines ever appended (never trimmed or cleared): the process
        # console keeps the panel open after a run that printed one
        self.error_count = 0

        # debounce search/filter rebuilds
        self._rebuild_timer = QTimer(self)
        self._rebuild_timer.setSingleShot(True)
        self._rebuild_timer.setInterval(120)
        self._rebuild_timer.timeout.connect(self._do_rebuild)
        

    # ── public API ────────────────────────────────────────────────────────

    def append_text(self, text: str, source: str = SRC_OUTPUT):
        """
        Main entry point.  Call this instead of log_text.insertPlainText().
        Handles ANSI codes, \r carriage-return overwrites, timestamps, and trimming.
        ``source`` is SRC_OUTPUT for printed text, SRC_TOOL for a message a
        tool posted for the user (see append_status).
        """
        if not text or not text.strip():
            return

        ts = datetime.now().strftime("%H:%M:%S")

        # handle carriage-return (progress line overwrite)
        if "\r" in text:
            parts = text.split("\r")
            # only the last part after final \r matters for display
            text = parts[-1]

        level = self._classify(text)
        if level == "error":
            self.error_count += 1

        entry = {"raw": text, "level": level, "ts": ts, "src": source}
        self._entries.append(entry)   # the deque drops the oldest past MAX_BLOCKS

        # only append to view if the filters and the search let it through
        if self._entry_visible(entry, self._search.text().strip().lower()):
            self._append_to_view(text, level, ts, source)

    @pyqtSlot(str)
    def append_status(self, text: str):
        """A message a tool posts for the user: what the Console / Status
        panel used to list. main_window._log() reaches this through
        ConsoleCompat."""
        self.append_text(str(text), SRC_TOOL)

    # ── internals ─────────────────────────────────────────────────────────

    def _entry_visible(self, entry: dict, needle: str = "") -> bool:
        if entry.get("src", SRC_OUTPUT) == SRC_OUTPUT and not self._chk_output.isChecked():
            return False
        if not self._level_visible(entry["level"]):
            return False
        if needle and needle not in _ANSI_RE.sub("", entry["raw"]).lower():
            return False
        return True

    def _on_output_toggled(self, on: bool):
        try:
            QSettings().setValue(SHOW_OUTPUT_KEY, bool(on))
        except Exception:
            pass
        self._rebuild_visible()

    def _classify(self, text: str) -> str:
        plain = _ANSI_RE.sub("", text)
        if _LEVEL_RE.search(plain):
            return "error"
        if _WARN_RE.search(plain):
            return "warn"
        return "info"

    def _level_visible(self, level: str) -> bool:
        if level == "error":
            return self._chk_error.isChecked()
        if level == "warn":
            return self._chk_warn.isChecked()
        return self._chk_info.isChecked()

    def _color_for_level(self, level: str) -> QColor | None:
        if level == "error":
            return QColor("#ff6666")
        if level == "warn":
            return QColor("#ffcc44")
        return None  # use ANSI / default
    
    def _append_to_view(self, raw: str, level: str, ts: str, source: str = SRC_OUTPUT):
        cursor = self.log_text.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)

        ts_fmt = QTextCharFormat()
        ts_fmt.setForeground(QColor("#666666"))
        cursor.insertText(f"[{ts}] ", ts_fmt)

        chunks = _parse_ansi(raw)
        level_color = self._color_for_level(level)
        tool = source == SRC_TOOL

        for chunk_text, chunk_fmt in chunks:
            if chunk_fmt.foreground() == _DEFAULT_FMT.foreground():
                if level_color:
                    chunk_fmt.setForeground(level_color)
                elif tool:
                    chunk_fmt.setForeground(_TOOL_COLOR)
            if tool:
                # tool messages stand out from the printed output around them
                chunk_fmt.setFontWeight(QFont.Weight.Bold)
            cursor.insertText(chunk_text, chunk_fmt)

        plain_fmt = QTextCharFormat()
        cursor.insertText("\n", plain_fmt)

        self.log_text.setTextCursor(cursor)

        sb = self.log_text.verticalScrollBar()
        if sb.value() >= sb.maximum() - 4:
            sb.setValue(sb.maximum())

    def _on_search(self, _text: str):
        self._rebuild_timer.start()

    def _rebuild_visible(self):
        self._rebuild_timer.start()

    def _do_rebuild(self):
        needle = self._search.text().strip().lower()
        self.log_text.clear()

        for entry in self._entries:
            if not self._entry_visible(entry, needle):
                continue
            self._append_to_view(entry["raw"], entry["level"], entry["ts"],
                                 entry.get("src", SRC_OUTPUT))

    def _copy_all(self):
        lines = []
        for e in self._entries:
            plain = _ANSI_RE.sub("", e["raw"])
            lines.append(f"[{e['ts']}] {plain}")
        QGuiApplication.clipboard().setText("\n".join(lines))

    def _clear(self):
        self._entries.clear()
        self.log_text.clear()


class ConsoleCompat(QObject):
    """The hook for the old Console / Status panel, merged into the System Log.

    Stands in for that panel's list as ``main_window.console``, so
    main_window._log() (which calls ``self.console.addItem(msg)``), scripts'
    ctx.log(), and anything else still writing to the console post into the
    System Log as tool messages, with no change at the call sites.

    Safe from any thread: a call from a worker thread is queued to the GUI
    thread (the QListWidget it replaces was not safe there).
    """

    _posted = pyqtSignal(str)

    def __init__(self, dock: SystemLogDock):
        super().__init__(dock)
        self._dock = dock
        self._posted.connect(dock.append_status)

    def addItem(self, item):
        self._posted.emit(_item_text(item))

    def addItems(self, items):
        for it in items or ():
            self.addItem(it)

    def insertItem(self, _row, item):
        self.addItem(item)

    def scrollToBottom(self):
        pass  # the System Log follows new lines while it is scrolled to the end

    def clear(self):
        self._dock._clear()