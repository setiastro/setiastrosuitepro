# src/setiastro/saspro/widgets/file_dialogs.py
# Copyright (c) Franklin Marek / SetiAstro (www.setiastro.com). GPLv3.
"""File-dialog workarounds for macOS large selections.

On macOS, Qt's native file dialog loses files from a large selection. A user
selected all 250 FITS frames in a folder (Planetary Stacker, SASpro 2.1.3,
macOS 27, M1 Max) and got 200, then 202. Raising the open-file limit
(fd_limit.py, 2.1.3) did not help.

Tested 2026-12-02 on a Mac mini M2, macOS 15.7.3, Qt 6.10.1, 250 frames:
- Qt's native panel came up short in 29 of 43 trials. The panel already
  showed the lower count ("208 items") before Open was clicked. The gaps were
  blocks in the middle of the folder, never the first ~56 files. Neither file
  size, the fd limit nor the name filter mattered, and neither did waiting.
- The count never grew after the panel closed (0 of 29), so re-reading
  selectedFiles() later recovers nothing.
- The same macOS panel without Qt (AppleScript "choose file") lost nothing
  in 5 of 5 trials, and Qt's own dialog lost nothing in 8 of 8. So it is
  something Qt adds to NSOpenPanel, most likely its panel:shouldEnableURL:
  delegate (untested).

So on macOS every file dialog in SASpro is Qt's own: open, save and folder
pickers alike, so the app never mixes the two looks. That needs Qt 6.10 or
later; older Qt (the Intel Mac build's 6.6.1) keeps the native panel,
because Qt's own dialog can crash there (see _QT_OWN_DIALOGS_FROM).
use_qt_file_dialogs_on_macos() sets Qt::AA_DontUseNativeDialogs once at
start-up. That flag also covers Qt's colour, font and message dialogs.
finish_macos_file_dialog_setup() then adds Desktop, Documents, Downloads,
Pictures and every mounted drive to the sidebar of Qt's dialog, which doesn't
show Finder's.
SASPRO_NATIVE_FILE_DIALOG=1 keeps the native panel on any Qt, and
SASPRO_QT_FILE_DIALOG=1 uses Qt's own dialogs on any Qt. Both are for
testing; the native setting wins if both are set.

offer_whole_folder() is a safety net for when the native panel is in use.
If the list is short of the folder, it asks whether to load the whole folder.
SASpro can't see what was highlighted, so it asks rather than assuming.

Windows and Linux keep their native dialogs: nothing here runs there.
"""
from __future__ import annotations

import logging
import os
import sys

from PyQt6.QtCore import QCoreApplication, QDir, QSettings, Qt, QUrl, qVersion
from PyQt6.QtWidgets import QMessageBox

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


# ------------------------------------------------------------ app-wide switch

_state = "native dialogs (not macOS)"


def _sidebar_wanted() -> list:
    """Home, the usual user folders and every mounted volume, as local paths."""
    home = QDir.homePath()
    paths = [home]
    for sub in ("Desktop", "Documents", "Downloads", "Pictures"):
        p = os.path.join(home, sub)
        if os.path.isdir(p):
            paths.append(p)
    try:
        for name in sorted(os.listdir("/Volumes")):
            p = os.path.join("/Volumes", name)
            if os.path.isdir(p) and not os.path.islink(p):   # boot volume is a symlink to /
                paths.append(p)
    except OSError:
        pass
    return paths


def _local_key(u: QUrl) -> str:
    return QDir.cleanPath(u.toLocalFile()).rstrip("/") if u.isLocalFile() else u.toString()


def _merge_sidebar_shortcuts() -> int:
    """Add the wanted folders to the sidebar Qt's own dialog restores.

    Qt keeps it in QSettings(UserScope, "QtProject"), group FileDialog, key
    "shortcuts" (shared by Qt apps for this user), and writes the whole group
    back when a dialog is destroyed. Qt ignores the list unless the group also
    has a sidebarWidth (qfiledialog.cpp restoreWidgetState(), 6.10 and 6.11:
    without one it tries the splitter state and gives up before setUrls), and
    it keeps folders that no longer exist. So the caller writes a sidebarWidth
    first on a fresh machine, and this drops top-level /Volumes/<name> entries
    whose drive isn't mounted (they come back when it is). Otherwise it only
    adds, keeping the user's own entries and their order. Returns how many
    folders were added."""
    s = QSettings(QSettings.Scope.UserScope, "QtProject")
    s.beginGroup("FileDialog")
    raw = s.value("shortcuts")
    if raw is None:
        raw = []
    elif isinstance(raw, str):
        raw = [raw]
    cur = [QUrl(str(u)) for u in raw if str(u)]
    if not cur:
        cur = [QUrl("file:"), QUrl.fromLocalFile(QDir.homePath())]   # Qt's defaults
    kept = []
    for u in cur:
        k = _local_key(u)
        parts = k.split("/")
        if len(parts) == 3 and parts[1] == "Volumes" and not os.path.isdir(k):
            continue                                  # unplugged drive
        kept.append(u)
    changed = len(kept) != len(cur) or not raw
    have = {_local_key(u) for u in kept}
    added = 0
    for p in _sidebar_wanted():
        u = QUrl.fromLocalFile(p)
        if _local_key(u) not in have:
            kept.append(u)
            have.add(_local_key(u))
            added += 1
    if added or changed:
        s.setValue("shortcuts", [u.toString(QUrl.ComponentFormattingOption.FullyEncoded) for u in kept])
    s.endGroup()
    s.sync()
    return added


# Qt's own dialog is used only from this Qt version on. On Qt 6.6.1 (the
# Intel Mac build) it killed SASpro at every launch on a Mac Pro, macOS 15.8
# (2.2.3, 2026-12-10): NSRangeException "index 0 beyond bounds for empty
# array", thrown by Qt's macOS accessibility code when a list view's current
# row changes while an accessibility client (VoiceOver, a window manager,
# Stream Deck, automation tools) is attached. Qt's own dialog does that while
# it is built: its file-type combo box and its sidebar both refill.
# Reproduced 2026-12-10 on a Mac mini M2 (macOS 15.7.3) with a bare PyQt6
# script and System Events as the client: QFileDialog() aborted on Qt 6.6.1
# x86_64 under Rosetta and was fine on Qt 6.10.1 arm64; so was a QComboBox
# clear() + addItems() loop (same report on the PyQt list, 2024-02,
# QTBUG-120469). The native panel builds no Qt list views, so older Qt keeps
# it. Combo boxes elsewhere can still hit this on 6.6.1; the cure there is a
# newer Qt in the Intel build.
_QT_OWN_DIALOGS_FROM = (6, 10)


def _qt_version() -> tuple:
    try:
        return tuple(int(p) for p in qVersion().split(".")[:2])
    except Exception:
        return (0, 0)


def use_qt_file_dialogs_on_macos() -> None:
    """Call once at start-up, before any dialog exists (before QApplication is
    fine). On macOS with Qt 6.10 or later, every file dialog becomes Qt's
    own, unless SASPRO_NATIVE_FILE_DIALOG=1. SASPRO_QT_FILE_DIALOG=1 forces
    Qt's own on older Qt too, to test a candidate Qt for the Intel build.
    The version checked is the Qt the app runs with (qVersion()), not
    PyQt's QT_VERSION_STR, which is the Qt it was compiled against. Does
    nothing on Windows and Linux."""
    global _state
    if not _is_mac():
        return
    if os.environ.get("SASPRO_NATIVE_FILE_DIALOG", "") == "1":
        _state = "macOS native panel (SASPRO_NATIVE_FILE_DIALOG=1)"
        return
    forced = os.environ.get("SASPRO_QT_FILE_DIALOG", "") == "1"
    if _qt_version() < _QT_OWN_DIALOGS_FROM and not forced:
        _state = (f"macOS native panel (Qt {qVersion()}; Qt's own dialogs need "
                  f"{_QT_OWN_DIALOGS_FROM[0]}.{_QT_OWN_DIALOGS_FROM[1]} or later)")
        return
    QCoreApplication.setAttribute(Qt.ApplicationAttribute.AA_DontUseNativeDialogs, True)
    _state = (f"Qt's own dialogs on macOS (SASPRO_QT_FILE_DIALOG=1, Qt {qVersion()})"
              if forced else "Qt's own dialogs on macOS")


def finish_macos_file_dialog_setup() -> None:
    """Call once the QApplication exists: fills in the sidebar of Qt's dialog.
    Does nothing unless use_qt_file_dialogs_on_macos() switched dialogs over."""
    global _state
    if not _is_mac() or native_file_dialogs_in_use():
        return
    try:
        s = QSettings(QSettings.Scope.UserScope, "QtProject")
        s.beginGroup("FileDialog")
        seeded = s.value("sidebarWidth") is None
        s.endGroup()
        if seeded:
            # A fresh Mac. Qt only restores the shortcuts list below when
            # the group also has a sidebarWidth (see _merge_sidebar_shortcuts),
            # so write one. Earlier builds built and deleted a QFileDialog here
            # to make Qt save its whole group; on Qt 6.6.1 that crashed in
            # the constructor, the key was never saved, and every launch
            # crashed again. Qt saves the rest when a real dialog closes.
            s = QSettings(QSettings.Scope.UserScope, "QtProject")
            s.setValue("FileDialog/sidebarWidth", 160)
            s.sync()
        added = _merge_sidebar_shortcuts()
        _state += f" ({added} folder(s) added to the sidebar{', settings seeded' if seeded else ''})"
    except Exception as e:
        _state += f" (sidebar not updated: {e})"


def describe() -> str:
    """One line for the start-up log."""
    return _state


def native_file_dialogs_in_use() -> bool:
    return not QCoreApplication.testAttribute(Qt.ApplicationAttribute.AA_DontUseNativeDialogs)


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
