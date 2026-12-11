# saspro/console_lines.py
"""
The process-console lines of the migrated tools, without Qt.

Every `_describe_*` here only formats numbers a tool already computed and hands
the text to `detail`, which writes it to the process console when the GUI has
one and does nothing otherwise (headless runs, the command line, scripts).
The tool dialogs re-import these names, so the old import paths keep working.
Nothing in this module imports PyQt.

A tool's commit adds its own `_describe_*` helpers below (moved out of its dialog module).
"""
from __future__ import annotations

import sys


def detail(*lines) -> None:
    """process_console.detail when the GUI has loaded the console; otherwise a no-op."""
    pc = sys.modules.get("setiastro.saspro.process_console")
    if pc is None:
        return
    pc.detail(*lines)
