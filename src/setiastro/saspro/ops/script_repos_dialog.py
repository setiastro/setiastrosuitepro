# src/setiastro/saspro/ops/script_repos_dialog.py
# SetiAstro Suite Pro  ·  Franklin Marek  ·  www.setiastro.com
"""
The windows for script repositories (the work itself is in script_repos.py):

    ScriptRepositoriesDialog   Scripts > Script Repositories...: add a creator's
                               repository, install, update and remove its scripts
    ScriptUpdatesDialog        the list shown when installed scripts have updates
    PublishScriptsDialog       Scripts > Publish Scripts...: a creator's zip and .sri

Downloads and unpacking run on a daemon thread; everything a script itself does
(importing it, rebuilding the menu) happens on the GUI thread, in
ScriptManager.refresh(), as it does for every other script.
"""
from __future__ import annotations

import html
import json
import threading
import traceback
from pathlib import Path

from PyQt6.QtCore import QCoreApplication, QFile, QObject, QSettings, Qt, QUrl, pyqtSignal
from PyQt6.QtGui import QDesktopServices, QFont
from PyQt6.QtWidgets import (
    QAbstractItemView, QApplication, QCheckBox, QDialog, QFileDialog, QFormLayout, QGroupBox,
    QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMessageBox, QPlainTextEdit,
    QPushButton, QScrollArea, QSplitter, QTextBrowser, QTreeWidget,
    QTreeWidgetItem, QVBoxLayout, QWidget,
)

from setiastro.saspro.help_support import make_help_button
from setiastro.saspro.ops import script_repos as repos
from setiastro.saspro.widgets.action_prompt import Action, ask_action, style_action_button
from setiastro.saspro.widgets.guide_hint import point_at
from setiastro.saspro.widgets.theme_colors import soft_text

_ROLE = Qt.ItemDataRole.UserRole


def _tr(text: str) -> str:
    return QCoreApplication.translate("ScriptRepos", text)


def _size_text(n: int) -> str:
    if n >= 1024 ** 3:
        return _tr("{0} GB").format("%.1f" % (n / 1024 ** 3))
    if n >= 1024 ** 2:
        return _tr("{0} MB").format("%.1f" % (n / 1024 ** 2))
    return _tr("{0} KB").format(max(1, round(n / 1024)))


# ------------------------------------------------------------------ background work
class _Relay(QObject):
    done = pyqtSignal(object, object)               # result, error (a message, or None)
    note = pyqtSignal(str)


def run_job(fn, on_done, on_note=None) -> _Relay:
    """fn(note) on a daemon thread, then on_done(result, error) on the GUI
    thread. Keep the relay referenced; disconnect it to drop the answer."""
    relay = _Relay()
    relay.done.connect(on_done, Qt.ConnectionType.QueuedConnection)
    if on_note:
        relay.note.connect(on_note, Qt.ConnectionType.QueuedConnection)

    def _run():
        result, error = None, None
        try:
            result = fn(relay.note.emit)
        except repos.RepoError as e:
            error = str(e)
        except Exception as e:
            print(f"[Scripts] {traceback.format_exc()}")
            error = f"{type(e).__name__}: {e}"
        try:
            relay.done.emit(result, error)
        except RuntimeError:
            pass                                    # SASpro closed meanwhile

    threading.Thread(target=_run, name="saspro-script-repos", daemon=True).start()
    return relay


def install_all(packages, note, replace_source=False) -> list:
    """[(package, error message or None), ...]; one failure doesn't stop the rest."""
    out = []
    for p in packages:
        note(_tr("Downloading {0} {1}…").format(p.name, p.version))
        try:
            repos.install(p, replace_source=replace_source)
            print(f"[Scripts] Installed {p.name} {p.version} ({p.id}) from {p.repo_url}")
            out.append((p, None))
        except Exception as e:
            print(f"[Scripts] {p.name} {p.version} not installed: {e}")
            out.append((p, str(e)))
    return out


def after_install(manager, parent, results: list) -> str:
    """Load what was installed, tell about what went wrong, and offer to clear
    away the old loose copies. Returns one line for the status text."""
    done = [p for p, err in results if err is None]
    failed = [(p, err) for p, err in results if err]
    if done:
        manager.refresh()
    if failed:
        QMessageBox.warning(parent, _tr("Script Repositories"), "\n\n".join(
            err if p.name in err else f"{p.name}: {err}" for p, err in failed))
    loaded = {e.package for e in manager.registry}
    where = []
    for p in done:
        if p.id not in loaded:
            missing = p.missing_modules()
            text = _tr("{0} is installed, but SASpro could not load it. The error is in the log.").format(p.name)
            if missing:
                text += "\n\n" + _tr("It needs {0}, which this SASpro does not include.").format(", ".join(missing))
            QMessageBox.warning(parent, _tr("Script Repositories"), text)
            continue
        where += [f"{e.group} > {e.name}" if e.group else e.name
                  for e in manager.registry if e.package == p.id]
        for old in manager.loose_copies_of(p.id):
            choice = ask_action(parent, _tr("Older Copy Found"), _tr(
                "Your Scripts folder has its own copy of this script, {0}. With both, "
                "{1} is in the Scripts menu twice, and only the installed one gets updates."
            ).format(old.path.name, old.name), [
                Action("trash", _tr("Move the Old Copy to the Trash"), "recommended",
                       _tr("You can still get it back from there.")),
            ], icon="question", cancel_label=_tr("Keep Both"))
            if choice == "trash":
                ok = QFile.moveToTrash(str(old.path))
                if not (ok[0] if isinstance(ok, tuple) else ok):
                    QMessageBox.warning(parent, _tr("Older Copy Found"),
                                        _tr("{0} could not be moved to the trash.").format(old.path))
                manager.refresh()
    if not where:
        return ""
    return _tr("In the Scripts menu now: {0}").format(", ".join(where))


def confirm_install(parent, p: "repos.Package") -> bool | None:
    """Ask before a first install. None = no; else whether it takes over from
    the repository the package was installed from before."""
    rec = repos.installed().get(p.id)
    moved = bool(rec) and not repos.same_url(str(rec.get("repo") or ""), p.repo_url)
    missing = p.missing_modules()
    if rec and not moved and not missing:
        return False                                # an update: the click was the answer
    if p.author:
        text = _tr("Install {0} {1} by {2}?").format(p.name, p.version, p.author)
    else:
        text = _tr("Install {0} {1}?").format(p.name, p.version)
    text += "\n" + (p.repo_url if repos.is_local(p.repo_url) else repos.web_page(p.repo_url))
    text += "\n\n" + _tr(
        "A script is a Python program: it can do anything SASpro can do on this "
        "computer. Install scripts only from people you trust.")
    if moved:
        text += "\n\n" + _tr(
            "It is installed already, from a different repository: {0}. Installing replaces that "
            "one, and updates then come from this repository.").format(rec.get("repo"))
    if missing:
        text += "\n\n" + _tr(
            "It needs {0}, which this SASpro does not include, so it may not run.").format(", ".join(missing))
    risky = moved or missing
    choice = ask_action(parent, _tr("Install Script"), text, [
        Action("go", _tr("Install Anyway") if risky else _tr("Install"),
               "risky" if risky else "recommended",
               _tr("Downloads {0} and adds it to the Scripts menu.").format(_size_text(p.size))),
    ], icon="question", cancel_label=_tr("Cancel"))
    return moved if choice == "go" else None


# ------------------------------------------------------------------ repositories
class ScriptRepositoriesDialog(QDialog):
    def __init__(self, manager, parent=None):
        super().__init__(parent)
        self.manager = manager
        self.setWindowTitle(self.tr("Script Repositories"))
        self.resize(820, 600)
        self._repos: dict = {}                      # url -> Repo or RepoError
        self._relay = None
        self._busy = False

        lay = QVBoxLayout(self)
        intro = QLabel(self.tr(
            "Install scripts straight from the people who write them. SASpro looks for new "
            "versions when it starts, and you decide when to update."))
        intro.setWordWrap(True)
        lay.addWidget(intro)

        row = QHBoxLayout()
        self.ed_address = QLineEdit()
        self.ed_address.setPlaceholderText(self.tr("Repository address, such as github.com/creator/scripts"))
        self.ed_address.setClearButtonEnabled(True)
        self.ed_address.returnPressed.connect(self._add_repo)
        self.btn_add = QPushButton(self.tr("Add Repository"))
        self.btn_add.setToolTip(self.tr("Shows what the repository offers. Nothing is installed until you choose it."))
        self.btn_add.setAutoDefault(False)
        self.btn_add.clicked.connect(self._add_repo)
        row.addWidget(self.ed_address, 1)
        row.addWidget(self.btn_add)
        lay.addLayout(row)

        split = QSplitter(Qt.Orientation.Vertical)
        self.tree = QTreeWidget()
        self.tree.setHeaderLabels([self.tr("Script"), self.tr("Version"), self.tr("Status")])
        self.tree.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.tree.setUniformRowHeights(True)
        head = self.tree.header()
        head.setStretchLastSection(True)
        head.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        head.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.tree.setColumnWidth(2, 230)
        head.setSectionResizeMode(2, QHeaderView.ResizeMode.Interactive)
        self.tree.currentItemChanged.connect(lambda *_: self._show_current())
        self.tree.itemDoubleClicked.connect(self._on_double_click)
        split.addWidget(self.tree)
        self.details = QTextBrowser()
        self.details.setOpenExternalLinks(True)
        low = QWidget()
        col = QVBoxLayout(low)
        col.setContentsMargins(0, 0, 0, 0)
        col.addWidget(self.details, 1)
        col.addWidget(self._make_address_row())
        split.addWidget(low)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 2)
        split.setChildrenCollapsible(False)
        lay.addWidget(split, 1)

        row = QHBoxLayout()
        self.btn_install = QPushButton(self.tr("Install"))
        style_action_button(self.btn_install, "recommended")
        self.btn_install.setMinimumWidth(110)       # its label switches between Install and Update
        self.btn_install.clicked.connect(self._install_current)
        self.btn_remove = QPushButton(self.tr("Remove"))
        self.btn_remove.clicked.connect(self._remove_current)
        self.btn_update_all = QPushButton(self.tr("Update All"))
        self.btn_update_all.clicked.connect(self._update_all)
        self.btn_refresh = QPushButton(self.tr("Check for Updates"))
        self.btn_refresh.clicked.connect(self.reload)
        for b in (self.btn_install, self.btn_remove, self.btn_update_all):
            b.setAutoDefault(False)
            row.addWidget(b)
        row.addStretch(1)
        self.btn_refresh.setAutoDefault(False)
        row.addWidget(self.btn_refresh)
        lay.addLayout(row)

        self.lbl_status = QLabel("")
        self.lbl_status.setWordWrap(True)
        self.lbl_status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        soft_text(self.lbl_status)
        lay.addWidget(self.lbl_status)

        row = QHBoxLayout()
        b = QPushButton(self.tr("Publish Scripts..."))
        b.setAutoDefault(False)
        b.setToolTip(self.tr("For creators: make the zip and the .sri file for your own repository"))
        b.clicked.connect(lambda: self.manager.open_publisher())
        row.addWidget(b)
        row.addStretch(1)
        close = QPushButton(self.tr("Close"))
        close.setAutoDefault(False)
        close.clicked.connect(self.close)
        row.addWidget(close)
        row.addWidget(make_help_button("script_repositories", self))
        lay.addLayout(row)

        self.reload()

    # ---- the selected repository's address ----
    def _make_address_row(self) -> QWidget:
        self.box_url = QWidget()
        row = QHBoxLayout(self.box_url)
        row.setContentsMargins(0, 0, 0, 0)
        self.ed_url = QLineEdit()
        self.ed_url.returnPressed.connect(self._save_address)
        self.btn_copy = QPushButton(self.tr("Copy"))
        self.btn_copy.setToolTip(self.tr("Copies the address, to give it to someone else."))
        self.btn_copy.clicked.connect(self._copy_address)
        self.btn_edit = QPushButton(self.tr("Edit"))
        self.btn_edit.setToolTip(self.tr("For a repository that has moved to another address."))
        self.btn_edit.clicked.connect(lambda: self._edit_address(True))
        self.btn_save = QPushButton(self.tr("Save"))
        self.btn_save.clicked.connect(self._save_address)
        self.btn_cancel = QPushButton(self.tr("Cancel"))
        self.btn_cancel.clicked.connect(lambda: self._edit_address(False))
        row.addWidget(QLabel(self.tr("Repository address:")))
        row.addWidget(self.ed_url, 1)
        for b in (self.btn_copy, self.btn_edit, self.btn_save, self.btn_cancel):
            b.setAutoDefault(False)
            row.addWidget(b)
        self._edit_address(False)
        return self.box_url

    def _edit_address(self, on: bool):
        self.ed_url.setReadOnly(not on)
        for b, show in ((self.btn_copy, not on), (self.btn_edit, not on), (self.btn_save, on), (self.btn_cancel, on)):
            b.setVisible(show)
        if on:
            self.ed_url.setFocus()
            self.ed_url.selectAll()
        else:
            _repo, _pkg, url, _pid = self._current()
            self.box_url.setVisible(bool(url))
            self.ed_url.setText(repos.share_address(url) if url else "")
            self.ed_url.setCursorPosition(0)

    def _copy_address(self):
        QApplication.clipboard().setText(self.ed_url.text())
        self.lbl_status.setText(self.tr("Copied {0}").format(self.ed_url.text()))

    def _save_address(self):
        if self._busy or self.ed_url.isReadOnly():
            return
        _repo, _pkg, old, _pid = self._current()
        try:
            url = repos.index_url(self.ed_url.text())
        except repos.RepoError as e:
            point_at(self.ed_url, str(e))
            return
        if url == old:
            self._edit_address(False)
            return

        def done(repo, error):
            names = []
            if not error:
                try:
                    names = repos.move_repo(old, repo)
                except repos.RepoError as e:
                    error = str(e)
            if error:                               # still editing, with what was typed
                self.lbl_status.setText("")
                QMessageBox.warning(self, self.windowTitle(), self.tr(
                    "The address was not changed.\n\n{0}").format(error))
                return
            self._repos.pop(old, None)
            self._repos[repo.url] = repo
            it = self.tree.currentItem()
            key = self._key(it)
            if key and key[1] == old:               # stay on the same row
                it.setData(0, _ROLE, (key[0], repo.url) + tuple(key[2:]))
            self._fill()
            self.lbl_status.setText(
                self.tr("The address was changed. Updates for these scripts now come from it: {0}.").format(
                    ", ".join(names)) if names else self.tr("The address was changed."))
        self._start(self.tr("Reading the repositories…"), lambda note: repos.read_repo(url), done)

    def keyPressEvent(self, e):
        if e.key() == Qt.Key.Key_Escape and not self.ed_url.isReadOnly():
            self._edit_address(False)               # Esc leaves the address, not the window
            return
        super().keyPressEvent(e)

    # ---- the list ----
    def _urls(self) -> list[str]:
        """The user's repositories, and any an installed script came from."""
        urls = [r["url"] for r in repos.saved_repos()]
        for rec in repos.installed().values():
            u = str(rec.get("repo") or "")
            if u and not any(repos.same_url(u, x) for x in urls):
                urls.append(u)
        return urls

    def _start(self, text: str, fn, done):
        self._busy = True
        self._sync_buttons()
        self.lbl_status.setText(text)

        def _done(result, error):
            self._busy = False
            self._relay = None
            done(result, error)
            self._sync_buttons()
        self._relay = run_job(fn, _done, self.lbl_status.setText)

    def reload(self, *_, status: str = "", select: tuple | None = None):
        if self._busy:
            return
        urls = self._urls()
        if not urls:
            self._repos = {}
            self._fill(select)
            self.lbl_status.setText(status)
            return

        def done(result, error):
            self._repos = result or {}
            for r in self._repos.values():
                if isinstance(r, repos.Repo) and any(repos.same_url(r.url, s["url"]) for s in repos.saved_repos()):
                    repos.remember_repo(r)          # its name may have changed
            self._fill(select)
            n = len(self._updates())
            self.lbl_status.setText(error or status or (
                "" if not repos.installed() else
                self.tr("Updates available: {0}").format(n) if n else
                self.tr("Your installed scripts are up to date.")))
        self._start(self.tr("Reading the repositories…"), lambda note: repos.read_repos(urls), done)

    def _updates(self) -> list:
        return repos.updates_in(self._repos, repos.installed())

    def _fill(self, select: tuple | None = None):
        inst = repos.installed()
        saved = {r["url"]: r for r in repos.saved_repos()}
        keep = select or self._key(self.tree.currentItem())
        self.tree.clear()
        bold = QFont(self.tree.font())
        bold.setBold(True)
        want = first_new = None
        for url in self._urls():
            repo = self._repos.get(url)
            ok = isinstance(repo, repos.Repo)
            mine = {pid: rec for pid, rec in inst.items() if repos.same_url(str(rec.get("repo") or ""), url)}
            name = repo.name if ok else (saved.get(url, {}).get("name")
                                         or next((str(r.get("repo_name") or "") for r in mine.values()), "")
                                         or repos.web_page(url))
            top = QTreeWidgetItem([name, "", "" if ok or repo is None else self.tr("Could not be read")])
            top.setData(0, _ROLE, ("repo", url))
            top.setFont(0, bold)
            top.setToolTip(0, url)
            self.tree.addTopLevelItem(top)
            listed = set()
            for p in (repo.packages if ok else ()):
                listed.add(p.id)
                it = QTreeWidgetItem([p.name, p.version, self._status_of(p, inst)])
                it.setData(0, _ROLE, ("package", url, p.id))
                top.addChild(it)
                if self._can_update(p, inst):
                    it.setFont(2, bold)
                    first_new = first_new or it
                if keep == ("package", url, p.id):
                    want = it
            for pid, rec in mine.items():           # installed, but no longer listed
                if pid not in listed:
                    it = QTreeWidgetItem([str(rec.get("name") or pid), "", self.tr("Installed: {0}").format(
                        rec.get("version"))])
                    it.setData(0, _ROLE, ("package", url, pid))
                    top.addChild(it)
                    if keep == ("package", url, pid):
                        want = it
            top.setExpanded(True)
            if keep == ("repo", url):
                want = top.child(0) if select and top.childCount() else top
        cur = want or first_new or (self.tree.topLevelItem(0) if self.tree.topLevelItemCount() else None)
        if cur is not None:
            self.tree.setCurrentItem(cur)
            self.tree.scrollToItem(cur)
        self._show_current()

    @staticmethod
    def _key(item):
        return item.data(0, _ROLE) if item is not None else None

    def _can_update(self, p, inst) -> bool:
        return any(u.id == p.id for u in repos.updates_in({p.repo_url: self._repos.get(p.repo_url)}, inst))

    def _status_of(self, p, inst) -> str:
        rec = inst.get(p.id)
        if rec and not repos.same_url(str(rec.get("repo") or ""), p.repo_url):
            return self.tr("Installed from another repository")
        if rec and self._can_update(p, inst):
            return self.tr("Update available (you have {0})").format(rec.get("version"))
        if rec:
            return self.tr("Installed: {0}").format(rec.get("version"))
        return p.blocker() or self.tr("Not installed")

    def _current(self):
        """(repo or error, package or None, url, package id or "")"""
        key = self._key(self.tree.currentItem())
        if not key:
            return None, None, "", ""
        url, pid = key[1], key[2] if len(key) > 2 else ""
        repo = self._repos.get(url)
        pkg = next((p for p in repo.packages if p.id == pid), None) if isinstance(repo, repos.Repo) else None
        return repo, pkg, url, pid

    def _show_current(self):
        # everything a creator wrote is escaped: it is shown, never rendered
        def esc(s):
            return html.escape(str(s)).replace("\n", "<br>")
        repo, pkg, url, pid = self._current()
        out = []
        if not url:
            out.append("<p>%s</p>" % esc(self.tr(
                "No repositories yet. Paste the address a script's creator gave you above and click "
                "Add Repository.")))
        elif pkg is not None:
            out.append("<h3>%s %s</h3>" % (esc(pkg.name), esc(pkg.version)))
            line = [x for x in (pkg.author and self.tr("By {0}").format(pkg.author), pkg.date,
                                _size_text(pkg.size)) if x]
            out.append("<p>%s</p>" % esc(" · ".join(line)))
            if pkg.description:
                out.append("<p>%s</p>" % esc(pkg.description))
            if pkg.notes:
                out.append("<p><b>%s</b><br>%s</p>" % (
                    esc(self.tr("What changed in {0}").format(pkg.version)), esc(pkg.notes)))
            if why := pkg.blocker():
                out.append("<p><b>%s</b></p>" % esc(why))
            if missing := pkg.missing_modules():
                out.append("<p><b>%s</b></p>" % esc(self.tr(
                    "Needs {0}, which this SASpro does not include.").format(", ".join(missing))))
            if repos.RUNTIME_MODULES & {m.split(".")[0] for m in pkg.requires}:
                out.append("<p>%s</p>" % esc(self.tr(
                    "Uses PyTorch, which comes with hardware acceleration (Preferences > Acceleration).")))
            if pkg.homepage:
                out.append('<p><a href="%s">%s</a></p>' % (html.escape(pkg.homepage, True), esc(pkg.homepage)))
        elif pid:
            rec = repos.installed().get(pid) or {}
            out.append("<h3>%s %s</h3>" % (esc(rec.get("name") or pid), esc(rec.get("version") or "")))
            out.append("<p>%s</p>" % esc(
                self.tr("The repository no longer lists this script. It keeps working, without updates.")
                if isinstance(repo, repos.Repo) else str(repo or "")))
        else:
            ok = isinstance(repo, repos.Repo)
            if ok:
                out.append("<h3>%s</h3>" % esc(repo.name))
                if repo.author:
                    out.append("<p>%s</p>" % esc(self.tr("By {0}").format(repo.author)))
                if repo.description:
                    out.append("<p>%s</p>" % esc(repo.description))
                for x in repo.problems:
                    out.append("<p>%s</p>" % esc(self.tr("Left out, because its entry has a mistake: {0}").format(x)))
            elif repo is not None:
                out.append("<p><b>%s</b></p>" % esc(repo))
            page = url if repos.is_local(url) else (repo.homepage if ok and repo.homepage else repos.web_page(url))
            out.append("<p>%s</p>" % (esc(page) if repos.is_local(url) else
                                      '<a href="%s">%s</a>' % (html.escape(page, True), esc(page))))
        self.details.setHtml("".join(out))
        self._edit_address(False)
        self._sync_buttons()

    def _sync_buttons(self):
        repo, pkg, url, pid = self._current()
        inst = repos.installed()
        rec = inst.get(pid) if pid else None
        here = bool(rec) and repos.same_url(str(rec.get("repo") or ""), url)
        update = pkg is not None and here and self._can_update(pkg, inst)
        free = not self._busy
        self.btn_install.setText(self.tr("Update") if update else self.tr("Install"))
        self.btn_install.setEnabled(free and pkg is not None and (update or not here) and not pkg.blocker())
        self.btn_remove.setText(self.tr("Remove") if pid else self.tr("Remove Repository"))
        self.btn_remove.setEnabled(free and bool(url) and (here or not pid))
        n = len(self._updates()) if self._repos else 0
        self.btn_update_all.setText(self.tr("Update All ({0})").format(n) if n else self.tr("Update All"))
        self.btn_update_all.setEnabled(free and n > 0)
        self.btn_refresh.setEnabled(free and bool(self._repos))
        self.btn_add.setEnabled(free)
        self.btn_edit.setEnabled(free)
        self.btn_save.setEnabled(free)

    # ---- actions ----
    def _add_repo(self):
        if self._busy:
            return
        text = self.ed_address.text().strip()
        if not text:
            point_at(self.ed_address, self.tr("Paste the address of a script repository here."))
            return
        try:
            url = repos.index_url(text)
        except repos.RepoError as e:
            point_at(self.ed_address, str(e))
            return

        def done(repo, error):
            if error:
                self.lbl_status.setText("")
                QMessageBox.warning(self, self.tr("Add Repository"), self.tr(
                    "The repository was not added.\n\n{0}").format(error))
                return
            repos.remember_repo(repo)
            self.ed_address.clear()
            self.reload(status=self.tr("Added {0}. Choose a script and click Install.").format(repo.name),
                        select=("repo", repo.url))
        self._start(self.tr("Reading the repositories…"), lambda note: repos.read_repo(url), done)

    def _on_double_click(self, *_):
        if self.btn_install.isEnabled():
            self._install_current()

    def _install_current(self):
        _repo, pkg, _url, _pid = self._current()
        if pkg is None or self._busy:
            return
        take_over = confirm_install(self, pkg)
        if take_over is None:
            return
        self._install([pkg], take_over)

    def _update_all(self):
        if not self._busy and (ups := self._updates()):
            self._install(ups, False)

    def _install(self, pkgs, take_over: bool):
        def done(results, error):
            status = error or after_install(self.manager, self, results or [])
            self._fill()
            self.lbl_status.setText(status)
        self._start(self.tr("Downloading…"), lambda note: install_all(pkgs, note, take_over), done)

    def _remove_current(self):
        _repo, _pkg, url, pid = self._current()
        if not url or self._busy:
            return
        if pid:
            if not self._remove_script(pid):
                return
        else:
            mine = [i for i, r in repos.installed().items() if repos.same_url(str(r.get("repo") or ""), url)]
            if mine:
                names = ", ".join(str(repos.installed()[i].get("name") or i) for i in mine)
                if ask_action(self, self.tr("Remove Repository"), self.tr(
                        "These installed scripts came from this repository, and are removed with it: {0}.").format(names), [
                        Action("go", self.tr("Remove Repository and Scripts"), "risky",
                               self.tr("You can add the repository again later.")),
                ], icon="question", cancel_label=self.tr("Keep")) != "go":
                    return
                try:
                    for i in mine:
                        repos.remove(i)
                except repos.RepoError as e:
                    QMessageBox.warning(self, self.tr("Remove Repository"), str(e))
                self.manager.refresh()
            repos.forget_repo(url)
            self._repos.pop(url, None)
        self._fill()
        self.lbl_status.setText("")

    def _remove_script(self, pid: str) -> bool:
        rec = repos.installed().get(pid) or {}
        own = repos.own_files(pid)
        text = self.tr("Remove {0} from SASpro?").format(rec.get("name") or pid)
        if own:
            size = 0
            for f in own:
                try:
                    size += f.stat().st_size
                except OSError:
                    pass
            if len(own) == 1:
                text += "\n\n" + self.tr("The script saved a file of its own ({0}), such as its settings.").format(
                    _size_text(size))
            else:
                text += "\n\n" + self.tr("The script saved {0} files of its own ({1}), such as settings or models.").format(
                    len(own), _size_text(size))
            actions = [
                Action("keep", self.tr("Remove, Keep Its Files"), "recommended",
                       self.tr("They are there again if you install the script again.")),
                Action("all", self.tr("Remove Everything"), "risky", self.tr("This can't be undone.")),
            ]
        else:
            actions = [Action("keep", self.tr("Remove Script"), "recommended",
                              self.tr("You can install it again from its repository."))]
        choice = ask_action(self, self.tr("Remove Script"), text, actions, icon="question",
                            cancel_label=self.tr("Cancel"))
        if choice is None:
            return False
        try:
            repos.remove(pid, everything=choice == "all")
            print(f"[Scripts] Removed {rec.get('name')} ({pid})")
        except repos.RepoError as e:
            QMessageBox.warning(self, self.tr("Remove Script"), str(e))
        self.manager.refresh()
        return True

    def done(self, r):
        # Esc and Close end here, the title bar's X in closeEvent
        self._drop_job()
        super().done(r)

    def closeEvent(self, ev):
        self._drop_job()
        super().closeEvent(ev)

    def _drop_job(self):
        """Closed while something runs: let it finish without this window. An
        install that was under way still gets into the menu."""
        relay, self._relay = self._relay, None
        if relay is None:
            return
        try:
            relay.done.disconnect()
            relay.note.disconnect()
        except (TypeError, RuntimeError):
            pass
        manager = self.manager
        keep = getattr(manager, "_script_jobs", None)
        if keep is None:
            keep = manager._script_jobs = []
        keep.append(relay)

        def _late(result, error):
            keep.remove(relay)
            if isinstance(result, list) and any(err is None for _p, err in result):
                manager.refresh()
        relay.done.connect(_late, Qt.ConnectionType.QueuedConnection)


# ------------------------------------------------------------------ updates found
_SKIPPED = "updates/scripts_skipped"


def skipped_versions(settings) -> dict[str, str]:
    """{package id: the version not to offer at startup}."""
    try:
        d = json.loads(settings.value(_SKIPPED, "", type=str) or "{}")
    except ValueError:
        return {}
    return d if isinstance(d, dict) else {}


class ScriptUpdatesDialog(QDialog):
    """New versions of installed scripts, with what changed. The user picks.
    Closing it, like Later, leaves the startup check to ask again."""

    def __init__(self, manager, updates: list, parent=None):
        super().__init__(parent)
        self.manager = manager
        self._relay = None
        self.setWindowTitle(self.tr("Script Updates"))
        self.resize(560, 380)
        lay = QVBoxLayout(self)
        lay.addWidget(QLabel(self.tr("New versions of scripts you installed:")))

        inner = QWidget()
        col = QVBoxLayout(inner)
        inst = repos.installed()
        self._rows = []
        for p in updates:
            cb = QCheckBox(self.tr("{0}: {1} to {2}").format(
                p.name, (inst.get(p.id) or {}).get("version", "?"), p.version))
            cb.setChecked(True)
            cb.toggled.connect(self._sync)
            col.addWidget(cb)
            if p.notes:
                note = QLabel(p.notes)
                note.setTextFormat(Qt.TextFormat.PlainText)
                note.setWordWrap(True)
                note.setIndent(22)
                soft_text(note)
                col.addWidget(note)
            self._rows.append((cb, p))
        col.addStretch(1)
        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setWidget(inner)
        lay.addWidget(area, 1)

        self.lbl_status = QLabel(self.tr(
            "Later asks again the next time SASpro starts. Scripts > Script Repositories shows these any time."))
        self.lbl_status.setWordWrap(True)
        soft_text(self.lbl_status)
        lay.addWidget(self.lbl_status)
        row = QHBoxLayout()
        self.btn_skip = QPushButton()
        self.btn_skip.setToolTip(self.tr(
            "Stops offering the ticked versions at startup. You are still told about newer ones."))
        self.btn_skip.clicked.connect(self._skip)
        row.addWidget(self.btn_skip)
        row.addStretch(1)
        self.btn_later = QPushButton(self.tr("Later"))
        self.btn_later.clicked.connect(self.reject)
        self.btn_go = QPushButton()
        style_action_button(self.btn_go, "recommended")
        self.btn_go.setDefault(True)
        self.btn_go.clicked.connect(self._go)
        row.addWidget(self.btn_later)
        row.addWidget(self.btn_go)
        lay.addLayout(row)
        self._sync()

    def _picked(self) -> list:
        return [p for cb, p in self._rows if cb.isChecked()]

    def _sync(self, *_):
        n = len(self._picked())
        self.btn_go.setText(self.tr("Update All") if n == len(self._rows)
                            else self.tr("Update {0} of {1}").format(n, len(self._rows)))
        self.btn_go.setEnabled(n > 0)
        self.btn_skip.setText(self.tr("Skip These Versions") if n > 1 else self.tr("Skip This Version"))
        self.btn_skip.setEnabled(n > 0)

    def _skip(self):
        s = QSettings()
        skipped = skipped_versions(s)
        skipped.update((p.id, p.version) for p in self._picked())
        s.setValue(_SKIPPED, json.dumps(skipped))
        self.reject()

    def _go(self):
        pkgs = self._picked()
        for w in (self.btn_go, self.btn_later, self.btn_skip, *(cb for cb, _p in self._rows)):
            w.setEnabled(False)

        def done(results, error):
            self._relay = None
            if error:
                QMessageBox.warning(self, self.windowTitle(), error)
            else:
                after_install(self.manager, self, results)
            self.accept()
        self._relay = run_job(lambda note: install_all(pkgs, note), done, self.lbl_status.setText)

    def reject(self):
        if self._relay is None:                     # not in the middle of an install
            super().reject()


# ------------------------------------------------------------------ for creators
class PublishScriptsDialog(QDialog):
    def __init__(self, manager, parent=None):
        super().__init__(parent)
        self.manager = manager
        self.setWindowTitle(self.tr("Publish Scripts"))
        self.resize(720, 760)
        self._s = QSettings()
        self._files: dict = {}
        self._report = repos.SourceReport()
        self._id_edited = False

        outer = QVBoxLayout(self)
        body = QWidget()
        lay = QVBoxLayout(body)
        intro = QLabel(self.tr(
            "Makes the two files that let people install your script and get your updates: a zip, and "
            "saspro.sri, which lists it. Put both in your GitHub repository, or on any https web site, "
            "and give people the address."))
        intro.setWordWrap(True)
        lay.addWidget(intro)

        # 1. the files
        box = QGroupBox(self.tr("1. Your script"))
        v = QVBoxLayout(box)
        row = QHBoxLayout()
        self.btn_files = QPushButton(self.tr("Choose Files..."))
        self.btn_files.clicked.connect(self._pick_files)
        self.btn_folder = QPushButton(self.tr("Choose Folder..."))
        self.btn_folder.setToolTip(self.tr("Everything in the folder goes in the zip, subfolders included."))
        self.btn_folder.clicked.connect(self._pick_folder)
        self.btn_again = QPushButton(self.tr("Read Again"))
        self.btn_again.setToolTip(self.tr("Reads the files again after you change them."))
        self.btn_again.clicked.connect(self._reread)
        for b in (self.btn_files, self.btn_folder, self.btn_again):
            row.addWidget(b)
        row.addStretch(1)
        v.addLayout(row)
        self.list = QTreeWidget()
        self.list.setHeaderLabels([self.tr("File in the zip"), self.tr("In the Scripts menu")])
        self.list.setRootIsDecorated(False)
        self.list.setMinimumHeight(110)
        self.list.header().setStretchLastSection(False)
        self.list.header().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.list.header().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        v.addWidget(self.list, 1)
        self.lbl_files = QLabel("")
        self.lbl_files.setWordWrap(True)
        self.lbl_files.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        v.addWidget(self.lbl_files)
        lay.addWidget(box, 1)

        # 2. the package
        box = QGroupBox(self.tr("2. About this version"))
        f = QFormLayout(box)
        self.ed_name = QLineEdit()
        self.ed_name.textEdited.connect(self._suggest_id)
        f.addRow(self.tr("Name:"), self.ed_name)
        self.ed_version = QLineEdit()
        self.ed_version.setPlaceholderText("1.0")
        self.lbl_published = QLabel("")
        soft_text(self.lbl_published)
        row = QHBoxLayout()
        row.addWidget(self.ed_version, 1)
        row.addWidget(self.lbl_published, 2)
        f.addRow(self.tr("Version:"), row)
        self.ed_notes = QPlainTextEdit()
        self.ed_notes.setMaximumHeight(64)
        self.ed_notes.setTabChangesFocus(True)
        self.ed_notes.setPlaceholderText(self.tr("People see this when the update is offered."))
        f.addRow(self.tr("What changed:"), self.ed_notes)
        self.ed_desc = QPlainTextEdit()
        self.ed_desc.setMaximumHeight(64)
        self.ed_desc.setTabChangesFocus(True)
        self.ed_desc.setPlaceholderText(self.tr("What the script does, in a sentence or two."))
        f.addRow(self.tr("Description:"), self.ed_desc)
        self.ed_id = QLineEdit()
        self.ed_id.setPlaceholderText("yourname.scriptname")
        self.ed_id.setToolTip(self.tr("How SASpro knows an update belongs to this script. Never change it later."))
        self.ed_id.textEdited.connect(self._id_was_edited)
        f.addRow(self.tr("Package id:"), self.ed_id)
        self.ed_requires = QLineEdit()
        self.ed_requires.setToolTip(self.tr(
            "The Python modules the script imports, filled in from your files. SASpro tells people "
            "before they install if theirs lacks one."))
        f.addRow(self.tr("Python modules:"), self.ed_requires)
        self.ed_min = QLineEdit(repos.saspro_version())
        self.ed_min.setToolTip(self.tr("People with an older SASpro are not offered this version."))
        f.addRow(self.tr("Oldest SASpro version:"), self.ed_min)
        row = QHBoxLayout()
        self.cb_platform = {}
        for key, label in (("windows", "Windows"), ("macos", "macOS"), ("linux", "Linux")):
            cb = QCheckBox(label)
            cb.setChecked(True)
            self.cb_platform[key] = cb
            row.addWidget(cb)
        row.addStretch(1)
        f.addRow(self.tr("Works on:"), row)
        lay.addWidget(box)

        # 3. the repository
        box = QGroupBox(self.tr("3. Your repository"))
        f = QFormLayout(box)
        row = QHBoxLayout()
        self.ed_folder = QLineEdit(self._s.value("script_publish/folder", "", type=str) or "")
        self.ed_folder.setPlaceholderText(self.tr("The folder you upload from, such as your copy of the GitHub repository"))
        self.ed_folder.editingFinished.connect(self._read_published)
        b = QPushButton(self.tr("Browse..."))
        b.clicked.connect(self._pick_target)
        row.addWidget(self.ed_folder, 1)
        row.addWidget(b)
        f.addRow(self.tr("Folder:"), row)
        self.ed_repo = QLineEdit()
        self.ed_repo.setPlaceholderText(self.tr("Such as Neven's Scripts"))
        f.addRow(self.tr("Repository name:"), self.ed_repo)
        self.ed_author = QLineEdit(self._s.value("script_publish/author", "", type=str) or "")
        self.ed_author.textEdited.connect(self._suggest_id)
        f.addRow(self.tr("Your name:"), self.ed_author)
        self.ed_home = QLineEdit()
        self.ed_home.setPlaceholderText(self.tr("https:// (optional)"))
        f.addRow(self.tr("Web page:"), self.ed_home)
        lay.addWidget(box)

        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setFrameShape(QScrollArea.Shape.NoFrame)
        area.setWidget(body)
        outer.addWidget(area, 1)

        row = QHBoxLayout()
        self.btn_create = QPushButton(self.tr("Create Files"))
        style_action_button(self.btn_create, "recommended")
        self.btn_create.clicked.connect(self._create)
        row.addWidget(self.btn_create)
        row.addStretch(1)
        close = QPushButton(self.tr("Close"))
        close.clicked.connect(self.close)
        row.addWidget(close)
        row.addWidget(make_help_button("script_publishing", self))
        outer.addLayout(row)
        for b in self.findChildren(QPushButton):
            b.setAutoDefault(False)

        self._sources = [p for p in (self._s.value("script_publish/sources", [], type=list) or [])
                         if isinstance(p, str) and Path(p).exists()]
        self._published = None
        self._reread()
        self._read_published()

    # ---- the files ----
    def _pick_files(self):
        start = str(Path(self._sources[0]).parent) if self._sources else str(repos.packages_dir().parent / "scripts")
        paths, _ = QFileDialog.getOpenFileNames(self, self.tr("Choose Files"), start,
                                                self.tr("Python scripts (*.py)") + ";;" + self.tr("All files (*)"))
        if paths:
            self._use_sources(paths)

    def _pick_folder(self):
        start = self._sources[0] if self._sources else str(repos.packages_dir().parent / "scripts")
        d = QFileDialog.getExistingDirectory(self, self.tr("Choose Folder"), start)
        if d:
            self._use_sources([d])

    def _use_sources(self, paths: list[str]):
        self._sources = list(paths)
        self._id_edited = False
        for w in (self.ed_name, self.ed_version, self.ed_id):
            w.clear()
        self.ed_notes.clear()
        self.ed_desc.clear()
        self._reread()

    def _reread(self):
        self._files = repos.source_files([Path(p) for p in self._sources])
        self._report = rep = repos.inspect_source(self._files)
        self.list.clear()
        for rel in sorted(self._files, key=lambda f: (f not in rep.scripts, f.casefold())):
            it = QTreeWidgetItem([rel, ""])
            it.setToolTip(0, str(self._files[rel]))
            if rel in rep.scripts:
                it.setFlags(it.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                it.setCheckState(1, Qt.CheckState.Checked)
                it.setText(1, rep.meta.get(rel, {}).get("script_name", ""))
            self.list.addTopLevelItem(it)
        notes = list(rep.errors)
        if self._files and not rep.scripts and not notes:
            notes.append(self.tr("None of these files has a run(ctx) function, which is what the Scripts menu calls."))
        missing = repos.Package("x", "", "", [], "", "", 0, requires=rep.requires).missing_modules()
        if missing:
            notes.append(self.tr(
                "Your files import {0}, which SASpro does not include. If it is one of your own files, add "
                "it; if not, people without it can't run the script.").format(", ".join(missing)))
        self.lbl_files.setText("\n\n".join(notes))
        self.lbl_files.setVisible(bool(notes))
        self.ed_requires.setText(", ".join(rep.requires))
        meta = rep.meta.get(rep.scripts[0], {}) if rep.scripts else {}
        if not self.ed_name.text().strip():
            self.ed_name.setText(meta.get("script_name") or (Path(rep.scripts[0]).stem if rep.scripts else ""))
        v = meta.get("script_version") or meta.get("version") or meta.get("__version__") or ""
        v = v.lstrip("vV ")
        if v and not repos.check_version(v):
            self.ed_version.setText(v)
        if not self.ed_author.text().strip():
            self.ed_author.setText(meta.get("script_author") or meta.get("__author__") or "")
        self._suggest_id()

    def _menu_scripts(self) -> list[str]:
        return [self.list.topLevelItem(i).text(0) for i in range(self.list.topLevelItemCount())
                if self.list.topLevelItem(i).flags() & Qt.ItemFlag.ItemIsUserCheckable
                and self.list.topLevelItem(i).checkState(1) == Qt.CheckState.Checked]

    # ---- the package ----
    def _id_was_edited(self, *_):
        self._id_edited = bool(self.ed_id.text().strip())
        self._show_published()

    def _suggest_id(self, *_):
        if self._id_edited:
            return
        name = self.ed_name.text().strip()
        # a script that is in the repository already keeps the id it has there
        old = next((p for p in (self._published.packages if self._published else ())
                    if p.name.casefold() == name.casefold()), None)
        self.ed_id.setText(old.id if old else repos.suggest_id(self.ed_author.text(), name) if name else "")
        self._show_published()

    def _old_entry(self):
        pid = self.ed_id.text().strip()
        return next((p for p in (self._published.packages if self._published else ()) if p.id == pid), None)

    def _show_published(self):
        old = self._old_entry()
        self.lbl_published.setText(self.tr("In your repository now: {0}").format(old.version) if old else "")
        if old:
            if not self.ed_desc.toPlainText().strip():
                self.ed_desc.setPlainText(old.description)

    # ---- the repository ----
    def _pick_target(self):
        d = QFileDialog.getExistingDirectory(self, self.tr("Repository Folder"), self.ed_folder.text())
        if d:
            self.ed_folder.setText(d)
            self._read_published()

    def _read_published(self):
        self._published = None
        folder = self.ed_folder.text().strip()
        try:
            if folder and Path(folder).is_dir():
                self._published = repos.published(Path(folder))
        except repos.RepoError as e:
            point_at(self.ed_folder, str(e))
        if self._published:
            r = self._published
            self.ed_repo.setText(r.name)
            if r.author:
                self.ed_author.setText(r.author)
            self.ed_home.setText(r.homepage)
        self._suggest_id()
        self._show_published()

    def _problem(self):
        """(widget, what to do) for the first thing that is missing or wrong."""
        pid, ver, home = self.ed_id.text().strip(), self.ed_version.text().strip(), self.ed_home.text().strip()
        if not self._files:
            return self.btn_files, self.tr("Choose your script first.")
        if self._report.errors:
            return self.list, self._report.errors[0]
        if not self._menu_scripts():
            return self.list, self.tr("Tick at least one script for the Scripts menu.")
        if not self.ed_name.text().strip():
            return self.ed_name, self.tr("Give the script a name.")
        if not ver or repos.check_version(ver):
            return self.ed_version, self.tr("Type a version, such as 1.0 or 1.4.2.")
        if why := repos.check_id(pid):
            return self.ed_id, why[:1].upper() + why[1:] + "."
        if (m := self.ed_min.text().strip()) and repos.check_version(m):
            return self.ed_min, self.tr("Type a SASpro version, such as {0}, or leave it empty.").format(
                repos.saspro_version())
        if not any(cb.isChecked() for cb in self.cb_platform.values()):
            return self.cb_platform["windows"], self.tr("Tick at least one system.")
        if not self.ed_folder.text().strip():
            return self.ed_folder, self.tr("Choose the folder to put the two files in.")
        if not self.ed_repo.text().strip():
            return self.ed_repo, self.tr("Give your repository a name. People see it in their list.")
        if home and not home.startswith("https://"):
            return self.ed_home, self.tr("A web page must start with https://")
        return None

    def _create(self):
        self._files = repos.source_files([Path(p) for p in self._sources])
        self._report = repos.inspect_source(self._files)      # as they are now, not when chosen
        self._read_folder_only()
        if bad := self._problem():
            point_at(*bad)
            return
        if not self._id_is_right():
            return
        ver, old = self.ed_version.text().strip(), self._old_entry()
        if old and not repos.is_newer(ver, old.version):
            if ask_action(self, self.tr("Publish Scripts"), self.tr(
                    "Your repository already has version {0}, and {1} is not newer. People are only offered "
                    "an update when the version goes up.").format(old.version, ver), [
                    Action("go", self.tr("Replace It Anyway"), "risky",
                           self.tr("Only if you have not uploaded version {0} yet.").format(old.version)),
            ], cancel_label=self.tr("Change the Version")) != "go":
                point_at(self.ed_version)
                return
        systems = [k for k, cb in self.cb_platform.items() if cb.isChecked()]
        from datetime import date
        entry = {
            "id": self.ed_id.text().strip(), "name": self.ed_name.text().strip(), "version": ver,
            "date": date.today().isoformat(), "description": self.ed_desc.toPlainText().strip(),
            "notes": self.ed_notes.toPlainText().strip(), "scripts": self._menu_scripts(),
            "min_saspro": self.ed_min.text().strip(),
            "platforms": [] if len(systems) == len(self.cb_platform) else systems,
            "requires": [x.strip() for x in self.ed_requires.text().split(",") if x.strip()],
        }
        info = {"name": self.ed_repo.text().strip(), "author": self.ed_author.text().strip(),
                "homepage": self.ed_home.text().strip()}
        folder = Path(self.ed_folder.text().strip())
        try:
            zpath, sri = repos.build_package(folder, self._files, entry, info)
        except repos.RepoError as e:
            QMessageBox.warning(self, self.tr("Publish Scripts"), self.tr("The files were not made.\n\n{0}").format(e))
            return
        self._s.setValue("script_publish/folder", str(folder))
        self._s.setValue("script_publish/author", info["author"])
        self._s.setValue("script_publish/sources", self._sources)
        self._read_published()
        choice = ask_action(self, self.tr("Publish Scripts"), self.tr(
            "Made {0} and {1} in\n{2}\n\nUpload both to your repository. People who have the script are "
            "offered this version the next time SASpro starts. New people add your repository by its address, "
            "such as github.com/yourname/scripts.").format(zpath.name, sri.name, folder), [
            Action("folder", self.tr("Open Folder"), "recommended", self.tr("Shows the two files to upload.")),
            Action("test", self.tr("Test on This Computer"), "neutral",
                   self.tr("Installs the zip here, the way other people will get it.")),
        ], icon="info", cancel_label=self.tr("Close"))
        if choice == "folder":
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))
        elif choice == "test":
            self._test(sri, entry["id"])

    def _id_is_right(self) -> bool:
        """Asks when this script already has another id, installed here or in the
        repository folder: an update is only found under the id people installed.
        False = back to the window."""
        pid, mine = self.ed_id.text().strip(), {s.casefold() for s in self._menu_scripts()}
        here = [(i, str(r.get("version") or "?"), r["scripts"]) for i, r in repos.installed().items()]
        there = [(p.id, p.version, p.scripts) for p in (self._published.packages if self._published else ())]
        other = None
        for known in (here, there):
            if other is None and all(i != pid for i, _v, _s in known):
                other = next(((i, v) for i, v, s in known if mine & {str(x).casefold() for x in s}), None)
        if other is None:
            return True
        choice = ask_action(self, self.tr("Publish Scripts"), self.tr(
            "This script already has the package id {0} (version {1}).\n\nWith the id {2}, SASpro takes it for a "
            "different script, and people who have it are not offered this version.").format(*other, pid), [
            Action("old", self.tr("Use the Existing Id"), "recommended",
                   self.tr("People who have the script are offered this version.")),
            Action("new", self.tr("Use the New Id"), "risky", self.tr("Only if this is a different script.")),
        ])
        if choice == "old":
            self.ed_id.setText(other[0])
            self._id_edited = True
            self._show_published()
        elif choice is None:
            point_at(self.ed_id)
        return choice is not None

    def _read_folder_only(self):
        """What the folder holds now, without touching the fields."""
        self._published = None
        folder = self.ed_folder.text().strip()
        try:
            if folder and Path(folder).is_dir():
                self._published = repos.published(Path(folder))
        except repos.RepoError:
            pass                                    # build_package explains it

    def _test(self, sri: Path, pid: str):
        try:
            repo = repos.read_repo(repos.index_url(str(sri)))
            pkg = next(p for p in repo.packages if p.id == pid)
        except (repos.RepoError, StopIteration) as e:
            QMessageBox.warning(self, self.tr("Publish Scripts"), str(e))
            return
        results = install_all([pkg], lambda _t: None, replace_source=True)
        text = after_install(self.manager, self, results)
        if text:
            QMessageBox.information(self, self.tr("Publish Scripts"), text)
