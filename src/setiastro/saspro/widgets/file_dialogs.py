# src/setiastro/saspro/widgets/file_dialogs.py
# Copyright (c) Franklin Marek / SetiAstro (www.setiastro.com). GPLv3.
"""File-dialog workarounds for macOS large selections.

The macOS open panel can hand back only part of a large selection. A user
selected all 250 FITS frames in a folder (Planetary Stacker, SASpro 2.1.3,
macOS 27, M1 Max). The panel returned 200, then 202 on a second try, and
sometimes all of them. SASpro never read a frame before the count came up
short. Raising the open-file limit (fd_limit.py, 2.1.3) did not help.

Qt (6.11, qcocoafiledialoghelper.mm) reads NSOpenPanel.URLs live on every
selectedFiles() call and keeps the panel alive until the QFileDialog is
deleted. Nothing on Qt's side rejects a matching regular file. So:

1. settled_selected_files(): if the panel is still filling its URL list when
   it closes, a later read returns more. It re-reads, spinning the event loop,
   until the count stops changing, and logs both counts.
2. offer_whole_folder(): if the list is still short of the folder, ask
   whether to load the whole folder. SASpro can't see what was highlighted,
   so this can't tell a deliberate subset from a lost one; it asks.
3. use_qt_dialog_on_macos(): Qt's own dialog, which lists the folder itself.
   Used only when SASPRO_QT_FILE_DIALOG=1, for comparison.

All three do nothing on Windows and Linux.
"""
from __future__ import annotations

import logging
import os
import sys
import time

from PyQt6.QtCore import QCoreApplication, QDir, QEventLoop, QTimer, QUrl
from PyQt6.QtWidgets import QFileDialog, QMessageBox

_log = logging.getLogger(__name__)


def _tr(text: str) -> str:
    return QCoreApplication.translate("FileDialogs", text)


def _is_mac() -> bool:
    return sys.platform == "darwin"


def _note(msg: str) -> None:
    # print -> the System Log dock (what users copy for us); logging -> saspro.log
    print(msg)
    try:
        _log.info(msg)
    except Exception:
        pass


# ---------------------------------------------------------------- Qt's dialog

def _sidebar_urls() -> list:
    """Home, the usual user folders and every mounted volume (Qt's dialog does
    not show Finder's sidebar)."""
    urls = [QUrl("file:")]                          # "Computer"
    home = QDir.homePath()
    urls.append(QUrl.fromLocalFile(home))
    for sub in ("Desktop", "Documents", "Downloads", "Pictures"):
        p = os.path.join(home, sub)
        if os.path.isdir(p):
            urls.append(QUrl.fromLocalFile(p))
    try:
        for name in sorted(os.listdir("/Volumes")):
            p = os.path.join("/Volumes", name)
            if os.path.isdir(p) and not os.path.islink(p):   # boot volume is a symlink to /
                urls.append(QUrl.fromLocalFile(p))
    except OSError:
        pass
    return urls


def use_qt_dialog_on_macos(dlg: QFileDialog) -> bool:
    """With SASPRO_QT_FILE_DIALOG=1 on macOS, make ``dlg`` Qt's own dialog
    instead of the native panel. Call before exec(). Returns True if it did."""
    if not _is_mac() or os.environ.get("SASPRO_QT_FILE_DIALOG", "") != "1":
        return False
    dlg.setOption(QFileDialog.Option.DontUseNativeDialog, True)
    try:
        dlg.setSidebarUrls(_sidebar_urls())
    except Exception:
        pass
    _note("[file dialog] macOS: using Qt's own file dialog (SASPRO_QT_FILE_DIALOG=1)")
    return True


# ------------------------------------------------------------ settle re-read

def settled_selected_files(dlg: QFileDialog, *, quiet_ms: int = 500,
                           max_ms: int = 3000, step_ms: int = 50) -> list:
    """dlg.selectedFiles() after exec(). On macOS, re-read until the count has
    not changed for ``quiet_ms`` (at most ``max_ms``), running the event loop
    in between so the panel can finish. Elsewhere: a single read."""
    files = list(dlg.selectedFiles())
    if not _is_mac():
        return files
    first = len(files)
    t0 = time.monotonic()
    last_change = t0
    timeline = [(0, first)]
    loop = QEventLoop()
    timer = QTimer()
    timer.setInterval(int(step_ms))

    def _tick():
        nonlocal files, last_change
        now = time.monotonic()
        cur = list(dlg.selectedFiles())
        if len(cur) != len(files):
            files = cur
            last_change = now
            timeline.append((int((now - t0) * 1000), len(cur)))
        if (now - last_change) * 1000 >= quiet_ms or (now - t0) * 1000 >= max_ms:
            loop.quit()

    timer.timeout.connect(_tick)
    timer.start()
    loop.exec()
    timer.stop()
    waited = int((time.monotonic() - t0) * 1000)
    if len(files) != first:
        steps = ", ".join(f"{n} at {ms} ms" for ms, n in timeline)
        _note(f"[file dialog] macOS: the list grew after the panel closed: {steps}")
    else:
        _note(f"[file dialog] macOS: {first} file(s), unchanged after {waited} ms")
    return files


# --------------------------------------------------------------- folder check

def _ext(path: str) -> str:
    low = os.path.basename(path).lower()
    for dbl in (".fits.gz", ".fit.gz", ".fts.gz"):
        if low.endswith(dbl):
            return dbl
    return os.path.splitext(low)[1]


def offer_whole_folder(parent, files: list, *, title: str = "") -> list:
    """macOS only. If every file in ``files`` is in one folder and that folder
    holds more files of the same type(s), ask whether to load them all.
    Returns the list to use (sorted by name if the user takes the folder)."""
    if not _is_mac() or len(files) < 2:
        return files
    folders = {os.path.dirname(os.path.abspath(f)) for f in files}
    if len(folders) != 1:
        return files
    folder = folders.pop()
    exts = {_ext(f) for f in files}
    try:
        with os.scandir(folder) as it:
            in_folder = [e.path for e in it
                         if not e.name.startswith(".") and _ext(e.name) in exts
                         and e.is_file()]
    except OSError:
        return files
    chosen = {os.path.normcase(os.path.abspath(f)) for f in files}
    missing = [p for p in in_folder if os.path.normcase(os.path.abspath(p)) not in chosen]
    if not missing:
        return files
    n, m = len(files), len(in_folder)
    kinds = "/".join(sorted(e.lstrip(".").upper() for e in exts))
    _note(f"[file dialog] macOS: got {n} of the {m} {kinds} files in {folder}")
    box = QMessageBox(parent)
    box.setIcon(QMessageBox.Icon.Question)
    box.setWindowTitle(title or _tr("Open Files"))
    box.setText(_tr(
        "The file dialog returned {0} of the {1} {2} files in “{3}”.").format(
        n, m, kinds, os.path.basename(folder) or folder))
    box.setInformativeText(_tr(
        "macOS can drop files from a large selection. If you selected all of "
        "them, load the whole folder."))
    btn_all = box.addButton(_tr("Load all {0}").format(m),
                            QMessageBox.ButtonRole.AcceptRole)
    box.addButton(_tr("Keep {0}").format(n), QMessageBox.ButtonRole.RejectRole)
    box.setDefaultButton(btn_all)
    box.exec()
    if box.clickedButton() is btn_all:
        _note(f"[file dialog] macOS: user loaded all {m}")
        return sorted(in_folder, key=lambda p: os.path.basename(p).lower())
    _note(f"[file dialog] macOS: user kept {n}")
    return files
