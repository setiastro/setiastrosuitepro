# ops/command_help_dialog.py
from __future__ import annotations

import html
import os
import re
from dataclasses import replace
from typing import Dict, List, Tuple

from PyQt6.QtCore import Qt, QTimer, QUrl
from PyQt6.QtGui import QDesktopServices, QTextDocument
from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QListWidget, QListWidgetItem,
    QLineEdit, QTextBrowser, QPushButton, QLabel, QSplitter, QApplication
)

from setiastro.saspro.docs_explorer import SCRIPT_DOCS, _plain_text
from setiastro.saspro.help_support import _doc_title, find_doc_html, load_doc_into, show_tool_doc
from setiastro.saspro.ops.commands import COMMAND_REGISTRY, CommandSpec, PresetSpec
from setiastro.saspro.ops.tool_command_adapter import script_spec_for

_DOC = "doc:"                       # list entries that are help pages (docs/<id>.html)


def help_entries() -> Dict[str, CommandSpec]:
    """
    Every tool a script can run: the command table (ops/commands.py), plus what
    only the tool registry knows, which is some settings of those tools and a few
    whole tools (CLAHE, Levels, ...). The wiki's Command Reference
    (wiki_sync/command_ref.py) is made from the same list.
    """
    import setiastro.saspro.tool_cores  # noqa: F401  (registers the tools)
    from setiastro.saspro.ops.tool_registry import TOOLS

    out = dict(COMMAND_REGISTRY)
    for tid, tool in TOOLS.items():
        spec = script_spec_for(tool)
        old = COMMAND_REGISTRY.get(tid)
        if old is None:
            out[tid] = spec
            continue
        known = {ps.key for ps in old.presets}
        more = [ps for ps in spec.presets if ps.key not in known]
        if more:
            out[tid] = replace(old, presets=list(old.presets) + more)
    return out


def page_markdown(doc_id: str) -> str:
    """A help page as Markdown, to paste into a chat or an issue."""
    path = find_doc_html(doc_id)
    if not path:
        return ""
    with open(path, "r", encoding="utf-8") as fh:
        raw = fh.read()
    code: List[str] = []

    def _hold(m):
        code.append(m.group(1))
        return f"<p>SASPROCODE{len(code) - 1}X</p>"

    # Qt puts a blank line between all lines of a code block, so those go in afterwards.
    raw = re.sub(r"<style>.*?</style>", "", raw, flags=re.S)
    raw = re.sub(r'<table class="code".*?<pre[^>]*>(.*?)</pre></td></tr></table>', _hold, raw, flags=re.S)
    raw = re.sub(r'<div class="eq">(.*?)</div>', _hold, raw, flags=re.S)
    doc = QTextDocument()
    doc.setHtml(raw)
    md = doc.toMarkdown()
    for i, c in enumerate(code):
        c = html.unescape(re.sub(r"<[^>]+>", "", c))
        md = md.replace(f"SASPROCODE{i}X", "```\n" + c + "\n```")
    return md


def _spec_display_title(spec: CommandSpec) -> str:
    # prefer spec.name; fallback to id
    return spec.name or spec.title or spec.id


def _preset_line(ps: PresetSpec) -> str:
    facts = [ps.type]
    if ps.default is not None:
        facts.append(f"default {ps.default!r}")
    if ps.min is not None or ps.max is not None:
        facts.append(f"{'…' if ps.min is None else ps.min} to {'…' if ps.max is None else ps.max}")
    if ps.enum:
        facts.append("one of " + ", ".join(repr(e) for e in ps.enum))
    if not ps.optional:
        facts.append("**required**")
    line = f"**{ps.key}** ({', '.join(facts)})"
    return f"{line}: {ps.desc}" if ps.desc else line


def _supports_line(spec: CommandSpec) -> str:
    def yn(b): return "✅" if b else "❌"
    return (
        f"Mono {yn(spec.supports_mono)} · "
        f"RGB {yn(spec.supports_rgb)} · "
        f"Linear {yn(spec.supports_linear)} · "
        f"Nonlinear {yn(spec.supports_nonlinear)}"
    )


def render_spec_markdown(cid: str, spec: CommandSpec) -> str:
    notes = spec.notes or spec.summary or ""
    name = _spec_display_title(spec)

    # Facts first, each a paragraph of its own; then the lists.
    head = [f"## {name}  (`{cid}`)", f"**Group:** {spec.group}",
            f"**Call:** `ctx.run_command('{cid}', settings)`", f"**Supports:** {_supports_line(spec)}"]
    if spec.aliases:
        head.append(f"**Other names:** {', '.join(spec.aliases)}")
    if notes:
        head.append(notes)

    md = ["### Settings"]
    for ps in spec.presets:
        md.append(f"- {_preset_line(ps)}")
    if not spec.presets:
        md.append("- *(none)*")

    if spec.examples:
        md.append("")
        md.append("### Examples")
        for ex in spec.examples:
            md.append("```python")
            md.append(ex)
            md.append("```")

    return "\n\n".join(head) + "\n\n" + "\n".join(md)


class CommandHelpDialog(QDialog):
    """
    The scripting help pages, and every command a script can run.
    """
    def __init__(self, parent=None, editor=None):
        super().__init__(parent)
        self.setWindowTitle(self.tr("Command Help (Scriptable / Headless Ops)"))
        self.resize(980, 620)
        self.editor = editor  # optional CodeEditor to insert examples
        self._commands = help_entries()
        self._page_text: Dict[str, str] = {}      # for the search box

        root = QVBoxLayout(self)

        # ---- top search bar ----
        top = QHBoxLayout()
        self.search = QLineEdit()
        self.search.setPlaceholderText(self.tr("Search commands… (id, name, group, alias)"))
        self.search.setToolTip(self.tr(
            "Type part of a command's id, name, group or alias to filter the list. "
            "The Docs entries at the top explain how scripts work."))
        lbl_search = QLabel(self.tr("Search:"))
        lbl_search.setToolTip(self.search.toolTip())
        top.addWidget(lbl_search)
        top.addWidget(self.search, 1)
        root.addLayout(top)

        split = QSplitter(Qt.Orientation.Horizontal)
        root.addWidget(split, 1)

        # ---- left list ----
        self.listw = QListWidget()
        split.addWidget(self.listw)

        # ---- right detail ----
        right = QVBoxLayout()
        right_wrap = QDialog()
        right_wrap.setLayout(right)

        self.detail = QTextBrowser()
        self.detail.setOpenLinks(False)           # _on_link: pages link to each other
        self.detail.anchorClicked.connect(self._on_link)
        right.addWidget(self.detail, 1)

        btnrow = QHBoxLayout()
        self.btn_copy_md = QPushButton(self.tr("Copy Markdown"))
        self.btn_insert_ex = QPushButton(self.tr("Insert First Example"))
        self.btn_close = QPushButton(self.tr("Close"))
        self.btn_copy_md.setToolTip(self.tr("Copy the page shown on the right to the clipboard as Markdown text."))
        self.btn_insert_ex.setToolTip(self.tr(
            "Insert the selected command's first example into the Script Editor at the cursor. "
            "Docs pages and commands without examples insert nothing."))
        btnrow.addWidget(self.btn_copy_md)
        btnrow.addWidget(self.btn_insert_ex)
        btnrow.addStretch(1)
        btnrow.addWidget(self.btn_close)
        right.addLayout(btnrow)

        split.addWidget(right_wrap)
        split.setStretchFactor(1, 2)

        # ---- wiring ----
        self.btn_close.clicked.connect(self.close)
        self.btn_copy_md.clicked.connect(self.copy_markdown)
        self.btn_insert_ex.clicked.connect(self.insert_first_example)
        self.search.textChanged.connect(self.rebuild_list)
        self.listw.currentItemChanged.connect(self.show_selected)

        self.rebuild_list()
        if self.listw.count():
            self.listw.setCurrentRow(0)

    def rebuild_list(self):
        q = (self.search.text() or "").strip().lower()

        # sort by group then name
        items: List[Tuple[str, CommandSpec]] = sorted(
            self._commands.items(),
            key=lambda kv: (kv[1].group or "", _spec_display_title(kv[1]).lower(), kv[0])
        )

        self.listw.blockSignals(True)
        self.listw.clear()

        # ---- the help pages ----
        for doc in SCRIPT_DOCS:
            title = _doc_title(doc)
            if q and q not in title.lower():
                if doc not in self._page_text:
                    self._page_text[doc] = _plain_text(find_doc_html(doc))
                if q not in self._page_text[doc]:
                    continue
            it = QListWidgetItem(self.tr("Docs · {0}").format(title))
            it.setData(Qt.ItemDataRole.UserRole, _DOC + doc)
            self.listw.addItem(it)

        for cid, spec in items:
            searchable = " ".join([
                cid,
                _spec_display_title(spec),
                spec.group or "",
                " ".join(spec.aliases or []),
                " ".join(ps.key for ps in spec.presets),
            ]).lower()

            if q and q not in searchable:
                continue

            it = QListWidgetItem(f"{spec.group} · {_spec_display_title(spec)}")
            it.setData(Qt.ItemDataRole.UserRole, cid)
            self.listw.addItem(it)

        self.listw.blockSignals(False)
        if self.listw.count():
            self.listw.setCurrentRow(0)
        else:
            self.detail.setText(self.tr("No matches."))

    def show_selected(self, item: QListWidgetItem | None, _prev=None):
        if item is None:
            self.detail.setText("")
            return

        cid = item.data(Qt.ItemDataRole.UserRole)

        if cid.startswith(_DOC):
            doc = cid[len(_DOC):]
            load_doc_into(self.detail, doc, find_doc_html(doc))
            return

        # ---- normal command specs ----
        spec = self._commands.get(cid)
        if spec is None:
            self.detail.setText("")
            return

        self.detail.clear()          # a help page's own colours would stay behind
        self.detail.setMarkdown(render_spec_markdown(cid, spec))

    def _on_link(self, url: QUrl):
        if url.scheme() in ("http", "https", "mailto"):
            QDesktopServices.openUrl(url)
            return
        doc = os.path.splitext(os.path.basename(url.path()))[0]
        if doc and not self._select_page(doc):
            show_tool_doc(doc, self)
            return
        if url.hasFragment():
            QTimer.singleShot(0, lambda a=url.fragment(): self.detail.scrollToAnchor(a))

    def _select_page(self, doc: str) -> bool:
        """Show one of the listed help pages. False if it isn't one of them."""
        if doc not in SCRIPT_DOCS:
            return False
        for clear_search in (False, True):
            if clear_search:
                self.search.clear()
            for i in range(self.listw.count()):
                if self.listw.item(i).data(Qt.ItemDataRole.UserRole) == _DOC + doc:
                    self.listw.setCurrentRow(i)
                    return True
        return False

    def copy_markdown(self):
        item = self.listw.currentItem()
        if item is None:
            return

        cid = item.data(Qt.ItemDataRole.UserRole)
        if cid.startswith(_DOC):
            md = page_markdown(cid[len(_DOC):])
        else:
            spec = self._commands.get(cid)
            if spec is None:
                return
            md = render_spec_markdown(cid, spec)
        QApplication.clipboard().setText(md)

    def insert_first_example(self):
        if self.editor is None:
            return
        item = self.listw.currentItem()
        if item is None:
            return
        cid = item.data(Qt.ItemDataRole.UserRole)
        spec = self._commands.get(cid)
        if spec is None or not spec.examples:
            return
        ex = spec.examples[0]

        cur = self.editor.textCursor()
        cur.beginEditBlock()
        cur.insertText("\n\n# Example: " + _spec_display_title(spec) + "\n" + ex + "\n")
        cur.endEditBlock()
        self.editor.setTextCursor(cur)
