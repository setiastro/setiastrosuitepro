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
Pictures, /Volumes and every mounted drive to the sidebar of Qt's dialog,
which doesn't show Finder's. A drive or NAS share mounted while SASpro runs
is added to an open dialog's sidebar when the dialog gets focus, and one that
is ejected is dropped (user report, 2.2.3, M5 Max: NAS shares mounted after
launch were missing until a restart). Qt can't browse a network server or
mount a share, so a share must still be mounted in Finder first.
Qt's dialog can't show Finder's Network section either, so a user who
browses to NAS shares that aren't mounted can tick "Use the macOS Finder
file panel" in Preferences (NATIVE_FILE_DIALOG_KEY, read at start-up, so it
takes effect after a restart). That brings the native panel back, with its
large-selection problem.
SASPRO_NATIVE_FILE_DIALOG=1 keeps the native panel on any Qt, and
SASPRO_QT_FILE_DIALOG=1 uses Qt's own dialogs on any Qt. Both are for
testing and win over the Preferences setting; the native one wins if both
are set.

offer_whole_folder() is a safety net for when the native panel is in use.
If the list is short of the folder, it asks whether to load the whole folder.
SASpro can't see what was highlighted, so it asks rather than assuming.

Windows and Linux keep their native dialogs: nothing here runs there.
"""
from __future__ import annotations

import logging
import os
import sys

import unicodedata

from PyQt6.QtCore import QCoreApplication, QDir, QItemSelectionModel, QSettings, Qt, QUrl, qVersion
from PyQt6.QtWidgets import QApplication, QFileDialog, QListView, QMessageBox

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


# Where macOS mounts drives and network shares. A name, not a literal, so the
# sidebar code can be tested off a Mac.
_VOLUMES = "/Volumes"

# The drives that were mounted when the sidebar was last brought up to date,
# as the ids _volumes_now() gives. Only a drive missing from here is added to
# an open dialog's sidebar, so a drive the user removed from the sidebar comes
# back only once it has been ejected and mounted again. The id changes when a
# drive is mounted again, so that counts even when SASpro didn't look while
# the drive was away (a share that dropped and reconnected while the user was
# in Finder).
_seen_volumes: set = set()


def _norm(path: str) -> str:
    # macOS file names can come back decomposed (os.listdir) or composed (Qt
    # normalises to NFC), so compare in one form.
    return unicodedata.normalize("NFC", QDir.cleanPath(path).rstrip("/"))


def _local_key(u: QUrl) -> str:
    return _norm(u.toLocalFile()) if u.isLocalFile() else u.toString()


def _volumes_now():
    """(every entry in /Volumes, the mounted drives, an id for each mounted
    drive) as paths and {path: id}, or None when /Volumes can't be read.
    Read from the /Volumes listing alone: nothing here stats a mount point,
    because a stat on a network share that has dropped can hang for a long
    time. The boot volume's entry is a symlink to / and is not a drive to
    add; dot entries (Time Machine) are skipped.

    The id is the name and the inode of the drive's entry in /Volumes, which
    readdir gives without a stat. It is the inode of the mount-point folder,
    not of the mounted drive's root (a stat would give 2 for every APFS
    drive), and macOS makes a new mount-point folder at every mount, so the id
    changes when a drive is ejected and mounted again (macOS 15.7, disk
    images, 2026-12-12)."""
    try:
        with os.scandir(_VOLUMES) as it:
            entries = [(e.name, e.is_dir(follow_symlinks=False), e.inode()) for e in it]
    except OSError:
        return None
    present = {_norm(_VOLUMES + "/" + n) for n, _, _ in entries}
    drives = sorted((_VOLUMES + "/" + n, ino) for n, is_dir, ino in entries
                    if is_dir and not n.startswith("."))
    mounted = [p for p, _ in drives]
    ids = {p: (_norm(p), ino) for p, ino in drives}
    return present, mounted, ids


def _user_folders() -> list:
    """Home and the usual user folders, as local paths."""
    home = QDir.homePath()
    paths = [home]
    for sub in ("Desktop", "Documents", "Downloads", "Pictures"):
        p = os.path.join(home, sub)
        if os.path.isdir(p):
            paths.append(p)
    return paths


def _merge_urls(cur: list, wanted: list, present) -> tuple:
    """The sidebar list ``cur`` (QUrls) with every path in ``wanted`` that it
    lacks appended, and every top-level /Volumes/<name> entry that isn't in
    ``present`` (drive not mounted) dropped. ``present`` None (/Volumes
    unreadable) drops nothing. Keeps the user's own entries and their order.
    Returns (urls, number added, number dropped)."""
    kept = [u for u in cur
            if present is None
            or _local_key(u).rsplit("/", 1)[0] != _VOLUMES
            or _local_key(u) in present]
    dropped = len(cur) - len(kept)
    have = {_local_key(u) for u in kept}
    added = 0
    for p in wanted:
        u = QUrl.fromLocalFile(p)
        if _local_key(u) not in have:
            kept.append(u)
            have.add(_local_key(u))
            added += 1
    return kept, added, dropped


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
    global _seen_volumes
    vols = _volumes_now()
    present, mounted, ids = vols if vols is not None else (None, [], {})
    wanted = _user_folders() + ([_VOLUMES] + mounted if vols is not None else [])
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
    kept, added, dropped = _merge_urls(cur, wanted, present)
    if added or dropped or not raw:
        s.setValue("shortcuts", [u.toString(QUrl.ComponentFormattingOption.FullyEncoded) for u in kept])
    s.endGroup()
    s.sync()
    _seen_volumes = set(ids.values())
    return added


# QUrlModel::UrlRole in Qt's qsidebar_p.h (Qt::UserRole + 1), the URL each
# sidebar row holds. Used only to re-highlight the current folder.
_SIDEBAR_URL_ROLE = Qt.ItemDataRole.UserRole + 1


def _sync_dialog_sidebar(dlg) -> None:
    """Bring an open Qt dialog's sidebar up to date with what is mounted now:
    drives mounted since the last look are added, and /Volumes/<name>
    entries whose drive is gone are dropped. Does nothing when nothing
    changed, which is nearly always."""
    global _seen_volumes
    vols = _volumes_now()
    if vols is None:
        return
    present, mounted, ids = vols
    new_mounts = [p for p in mounted if ids[p] not in _seen_volumes]
    _seen_volumes = set(ids.values())
    cur = list(dlg.sidebarUrls())
    urls, added, dropped = _merge_urls(cur, new_mounts, present)
    if not added and not dropped:
        return
    # setSidebarUrls() clears the list and refills it. Qt's sidebar treats a
    # change of current row as a click and moves the dialog there, and the
    # row the user last clicked stays current. Refilling with a current row
    # did not move the dialog on Qt 6.11 (offscreen, 2026-12-12), but block
    # the selection signals anyway so no Qt version can, then re-highlight
    # the folder the dialog is in.
    side = dlg.findChild(QListView, "sidebar")
    sel = side.selectionModel() if side is not None else None
    was_blocked = sel.blockSignals(True) if sel is not None else False
    try:
        dlg.setSidebarUrls(urls)
        if sel is not None:
            sel.clear()
            here = _norm(dlg.directory().absolutePath())
            model = side.model()
            for row in range(model.rowCount()):
                idx = model.index(row, 0)
                u = idx.data(_SIDEBAR_URL_ROLE)
                if isinstance(u, QUrl) and u.isLocalFile() and _local_key(u) == here:
                    sel.select(idx, QItemSelectionModel.SelectionFlag.Select)
                    break
    finally:
        if sel is not None:
            sel.blockSignals(was_blocked)
    _log.info("[file dialog] sidebar: %d drive(s) added, %d dropped", added, dropped)


def _on_focus_changed(old, now) -> None:
    """QApplication.focusChanged: when focus comes into a Qt file dialog
    from outside it (the dialog opening, or SASpro becoming the active app
    again after the user mounted a share in Finder), refresh its sidebar."""
    try:
        if now is None:
            return
        dlg = now.window()
        if not isinstance(dlg, QFileDialog):
            return
        try:
            if old is not None and old.window() is dlg:
                return                                # moving within the dialog
        except RuntimeError:
            pass                                      # old widget already deleted
        _sync_dialog_sidebar(dlg)
    except Exception as e:                            # never break focus handling
        _log.debug("[file dialog] sidebar refresh failed: %s", e)


_focus_hooked = False


def _hook_focus_changes() -> None:
    global _focus_hooked
    app = QApplication.instance()
    if _focus_hooked or not isinstance(app, QApplication):
        return
    app.focusChanged.connect(_on_focus_changed)
    _focus_hooked = True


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


# Preferences checkbox, macOS only: True puts the macOS (Finder) panel back
# for every file dialog. Read once at start-up.
NATIVE_FILE_DIALOG_KEY = "ui/macos_native_file_dialog"


def native_file_dialog_preferred(settings=None) -> bool:
    """The Preferences choice: True when the user asked for the macOS panel.
    ``settings`` None reads QSettings(), so the application and organisation
    names must be set first. False off macOS."""
    if not _is_mac():
        return False
    try:
        s = settings if settings is not None else QSettings()
        return bool(s.value(NATIVE_FILE_DIALOG_KEY, False, type=bool))
    except Exception:
        return False


def qt_own_dialogs_supported() -> bool:
    """True when this Qt is new enough for Qt's own dialogs on macOS. On
    older Qt the native panel is used whatever Preferences say."""
    return _qt_version() >= _QT_OWN_DIALOGS_FROM


def use_qt_file_dialogs_on_macos(settings=None) -> None:
    """Call once at start-up, before any dialog exists, once the application
    and organisation names are set (the Preferences choice is read from
    QSettings; pass ``settings`` to read another store). On macOS with Qt
    6.10 or later, every file dialog becomes Qt's own, unless the user
    ticked "Use the macOS Finder file panel" in Preferences or set
    SASPRO_NATIVE_FILE_DIALOG=1. SASPRO_QT_FILE_DIALOG=1 forces Qt's own on
    older Qt too, and over the Preferences choice, to test a candidate Qt
    for the Intel build. The version checked is the Qt the app runs with
    (qVersion()), not PyQt's QT_VERSION_STR, which is the Qt it was compiled
    against. Does nothing on Windows and Linux."""
    global _state
    if not _is_mac():
        return
    if os.environ.get("SASPRO_NATIVE_FILE_DIALOG", "") == "1":
        _state = "macOS native panel (SASPRO_NATIVE_FILE_DIALOG=1)"
        return
    forced = os.environ.get("SASPRO_QT_FILE_DIALOG", "") == "1"
    if not forced and native_file_dialog_preferred(settings):
        _state = "macOS native panel (chosen in Preferences)"
        return
    if _qt_version() < _QT_OWN_DIALOGS_FROM and not forced:
        _state = (f"macOS native panel (Qt {qVersion()}; Qt's own dialogs need "
                  f"{_QT_OWN_DIALOGS_FROM[0]}.{_QT_OWN_DIALOGS_FROM[1]} or later)")
        return
    QCoreApplication.setAttribute(Qt.ApplicationAttribute.AA_DontUseNativeDialogs, True)
    _state = (f"Qt's own dialogs on macOS (SASPRO_QT_FILE_DIALOG=1, Qt {qVersion()})"
              if forced else "Qt's own dialogs on macOS")


def finish_macos_file_dialog_setup() -> None:
    """Call once the QApplication exists: fills in the sidebar of Qt's dialog
    and keeps it up to date as drives are mounted and ejected. Does nothing
    unless use_qt_file_dialogs_on_macos() switched dialogs over."""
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
    try:
        _hook_focus_changes()
    except Exception as e:
        _state += f" (no live drive updates: {e})"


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
