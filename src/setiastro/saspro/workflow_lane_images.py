# src/setiastro/saspro/workflow_lane_images.py
# SetiAstro Suite Pro — which image each lane of a workflow works on
# Copyright (c) 2026 Franklin Marek / SetiAstro
"""Opening a workflow step by hand works on the step's lane's image.

A tool opens on the active image. NBExtract opens Ha, then OIII, so OIII is
active when the Ha lane's first step is opened; Remove Stars opens a stars-only
image, which is active when the OIII lane's turn comes. LaneImages remembers
each lane's image and makes it the active one before the step's tool opens.

How a lane's image is settled (LaneImages._choose), first that applies:
  * the lane's own, once it has one, unless the user has since clicked another
    image that is not some other lane's, was not merely opened by a step, and
    does not name another line or colour than the lane;
  * a lane named for a line or colour (Ha, OIII, L, Red): the open image that
    says it is that, by its FILTER card or its name; the newest one the step
    before it opened, if several do;
  * a lane for the starless or the stars-only image: the image of the lane it
    branches off, or the stars-only image that lane's steps opened;
  * the active image, when it is not another lane's and not one a step opened;
  * else the user is asked, once per lane.
A tool that takes several images (Perfect Palette Picker, NB->RGB Stars, Add
Stars) has pickers of its own: it is never asked about.

Documents are held weakly: a closed image is forgotten, never kept in memory.
"""
from __future__ import annotations

import os
import re
import weakref
from dataclasses import dataclass, field

from PyQt6.QtCore import QCoreApplication, QObject
from PyQt6.QtWidgets import QInputDialog

from setiastro.saspro import nb_filter_names as names


def _tr(text: str) -> str:
    return QCoreApplication.translate("Workflows", text)


#: Tools that build one new image from several: the lane carries on with it.
_MAKES_ITS_IMAGE = frozenset({
    "rgb_combine", "ppp", "nbtorgb", "hdr_composition", "image_combine", "add_stars",
    "mosaic_master", "surface_mosaic"})
#: Tools that take several images and leave it open which one comes next.
_SEVERAL_IMAGES = frozenset({"star_align", "star_register", "contsub"})
#: Tools whose new images are parts of theirs, for other lanes.
_TAKES_APART = frozenset({"nbextract", "rgb_extract", "extract_luminance"})

#: Lane name words that say nothing about the image.
_PLAIN_WORDS = frozenset({"main", "lane", "image", "color", "colour", "combine", "only", "and", "the",
                          "linear", "nonlinear", "both"})


def _words(text) -> list:
    return re.findall(r"[a-z0-9α-ω]+", str(text or "").lower())


def _is_side_product(title) -> bool:
    """A stars-only image or a mask, not the picture itself."""
    return bool(set(_words(title)) & names._SIDE_PRODUCTS)


def _none():
    return None


@dataclass
class _Open:
    """The step last opened in a lane, watched for what it does."""
    step_id: str
    command_id: str
    source: object = _none          # weakref to the image it was opened on
    state: object = None            # that image's undo state, to see it change
    changed: bool = False
    made: list = field(default_factory=list)     # weakrefs: new images not looked at yet


class LaneImages(QObject):
    """main: the main window. workflow: a callable giving the WorkflowDefinition
    as it is now. parent: the workflow dialog, which the question is asked over."""

    def __init__(self, main, workflow, parent):
        super().__init__(parent)
        self._main, self._workflow = main, workflow
        self._lane: dict = {}                # lane -> weakref to its image
        self._open: dict = {}                # lane -> _Open
        self._latest = ""                    # the lane a step was last opened in
        self._arrived: list = []             # (weakref, self._latest) of new images, unsorted
        self._made: list = []                # (weakref, lane, step id) of the images steps opened
        self._seen = weakref.WeakSet()       # images that have been active
        self._last = _none                   # the active image
        self._clicked = self._new = _none    # it again, if the user clicked it / if it just opened
        self._quiet = False                  # our own doing, or Run All's
        for doc in self._docs():
            self._seen.add(doc)
        self._note_active()
        mdi, dm = getattr(main, "mdi", None), self._docman()
        if hasattr(mdi, "subWindowActivated"):
            mdi.subWindowActivated.connect(self._on_activated)
        if hasattr(dm, "documentAdded"):
            dm.documentAdded.connect(self._on_added)

    # ---- the main window's images --------------------------------------

    def _docman(self):
        return getattr(self._main, "docman", None) or getattr(self._main, "doc_manager", None)

    @staticmethod
    def _doc_of(sw):
        """The image document a subwindow shows, or None."""
        try:
            view = sw.widget()
            doc = getattr(view, "base_document", None) or getattr(view, "document", None)
            if type(doc).__name__ == "_DocProxy":
                doc = doc._target()
            return doc if getattr(doc, "image", None) is not None else None
        except (AttributeError, RuntimeError):
            return None

    def _windows(self) -> list:
        mdi = getattr(self._main, "mdi", None)
        return list(mdi.subWindowList()) if mdi is not None else []

    def _docs(self) -> list:
        docs = [self._doc_of(sw) for sw in self._windows()]
        return list(dict.fromkeys(d for d in docs if d is not None))

    def window_of(self, doc):
        return next((sw for sw in self._windows() if self._doc_of(sw) is doc), None) if doc is not None else None

    def _active(self):
        """The active image. Qt has none while another program is in front."""
        mdi = getattr(self._main, "mdi", None)
        doc = self._doc_of(mdi.activeSubWindow()) if mdi is not None else None
        return doc if doc is not None else self._here(self._last)

    def _here(self, ref):
        """A weakly held image, if it is still open."""
        doc = ref()
        return doc if doc is not None and self.window_of(doc) is not None else None

    def title(self, doc) -> str:
        sw = self.window_of(doc)
        for ask in (lambda: sw.widget()._effective_title(), lambda: self._main._doc_window_title(doc),
                    lambda: doc.display_name()):
            try:
                text = str(ask() or "").strip()
            except (AttributeError, RuntimeError, TypeError):
                continue
            if text:
                return text
        return ""

    @staticmethod
    def _state(doc):
        """Changes with every edit, undo included."""
        undo = getattr(doc, "_undo", None) or ()
        return len(undo), (undo[-1][0] if undo else None)

    # ---- what happens in the main window -------------------------------

    def _note_active(self):
        doc = self._active()
        if doc is not None:
            self._seen.add(doc)
            self._last = weakref.ref(doc)
        self._clicked = self._new = _none

    def _on_activated(self, sw):
        if self._quiet or sw is None:
            return
        doc = self._doc_of(sw)
        if doc is None:
            return
        before, was_new = self._last(), doc not in self._seen
        self._seen.add(doc)
        if before is doc:
            return                           # back from another program
        # A new image comes up by itself, and so does the next one when the
        # active one is closed or minimized (which hides it, window_shelf.py):
        # only the rest are the user's clicks.
        left = self.window_of(before)
        clicked = left is not None and not left.isHidden() and not was_new
        self._last = weakref.ref(doc)
        self._clicked = self._last if clicked else _none
        self._new = self._last if was_new else _none

    def _on_added(self, doc):
        if not self._quiet and doc is not None and self._latest:
            self._arrived.append((weakref.ref(doc), self._latest))

    def _settle(self):
        """Sort the images opened since the last look to the steps that opened
        them, and move the lanes those steps feed or carry on."""
        arrived, self._arrived = self._arrived, []
        for ref, latest in arrived:
            doc = self._here(ref)
            if doc is None and ref() is not None:
                self._arrived.append((ref, latest))      # its window is still to come
            if doc is None or self._opened_by_hand(doc):
                continue
            title, lane, best = self.title(doc), latest, 0
            for other, rec in self._open.items():
                src = self.title(rec.source()) if rec.source() is not None else ""
                if src and title.startswith(src) and len(src) > best:
                    lane, best = other, len(src)
            if lane in self._open:
                self._open[lane].made.append(ref)
                self._made.append((ref, lane, self._open[lane].step_id))
        for lane, rec in list(self._open.items()):
            self._follow(lane, rec)
        self._made = [m for m in self._made if m[0]() is not None]

    def _opened_by_hand(self, doc) -> bool:
        """An image from a file, or the user's own duplicate."""
        def path(d):
            return str((getattr(d, "metadata", None) or {}).get("file_path") or "").split("::")[0]
        mine = path(doc)
        # A result can carry its source's header, file name included.
        from_file = os.path.isfile(mine) and not any(d is not doc and path(d) == mine for d in self._docs())
        return from_file or "duplicate" in _words(self.title(doc))

    def _follow(self, lane: str, rec: _Open):
        src = self._here(rec.source)
        newly = False
        if src is not None and rec.state is not None and self._state(src) != rec.state:
            rec.state, rec.changed, newly = self._state(src), True, True
        made = [d for d in map(self._here, rec.made) if d is not None]
        rec.made = []
        if not (made or newly):
            return
        for fed in self._fed_by(rec.step_id):        # they start over from the new result
            self._forget_from(fed)
        pictures = [d for d in made if not _is_side_product(self.title(d))]
        if rec.command_id in _SEVERAL_IMAGES:
            self._lane.pop(lane, None)
        elif rec.command_id in _MAKES_ITS_IMAGE:
            if pictures:
                self._lane[lane] = weakref.ref(pictures[-1])
        elif rec.command_id not in _TAKES_APART and src is not None and not rec.changed:
            # Crop or Cosmic Clarity set to open its result as a new image
            results = [d for d in pictures if self.title(d).startswith(self.title(src))]
            if results:
                self._lane[lane] = weakref.ref(results[-1])

    # ---- the workflow ---------------------------------------------------

    def _links(self) -> list:
        """(step id, its lane, lane it leads into, step it joins or "")."""
        from setiastro.saspro.workflows import autorun_links
        wf = self._workflow()
        lane_of = {s.id: s.lane for s in wf.steps}
        return [(l.src, lane_of.get(l.src, ""), l.dst_lane or lane_of.get(l.dst, ""), l.dst)
                for l in autorun_links(wf)]

    def _fed_by(self, step_id: str) -> set:
        """Lanes that branch off a step, or off a split marker right under it."""
        steps = self._workflow().steps
        at = next((i for i, s in enumerate(steps) if s.id == step_id), None)
        if at is None:
            return set()
        own, lane = {step_id}, steps[at].lane
        for s in steps[at + 1:]:
            if s.lane != lane or s.parent_id:
                continue
            if s.kind == "action" or s.kind == "choice":
                break
            own.add(s.id)
        return {into for src, _l, into, joins in self._links() if src in own and not joins and into != lane}

    def _upstream(self, lane: str) -> set:
        out, todo = set(), [lane]
        while todo:
            at = todo.pop()
            for _s, src_lane, into, _j in self._links():
                if into == at and src_lane and src_lane not in out and src_lane != lane:
                    out.add(src_lane)
                    todo.append(src_lane)
        return out

    def _forget_from(self, lane: str, and_this=True, _been=None):
        """Forget a lane's image and those of the lanes that branch off it."""
        been = _been if _been is not None else set()
        if lane in been:
            return
        been.add(lane)
        if and_this:
            self._lane.pop(lane, None)
        for _s, src_lane, into, joins in self._links():
            if src_lane == lane and not joins and into != lane:
                self._forget_from(into, True, been)

    # ---- which image ------------------------------------------------------

    def _line_of(self, doc) -> str:
        """The line or colour an image says it is ("ha", "l"), "ha_oiii" for a
        dual-band colour one, "" when it does not say."""
        meta, title = getattr(doc, "metadata", None) or {}, self.title(doc)
        shape = getattr(getattr(doc, "image", None), "shape", ())
        slot, _score = names.palette_slot_for(meta, title, len(shape) == 3 and shape[2] >= 3)
        if slot:
            return slot
        said = names._WORD_ALIAS.get(names.norm_filter_key(names.filter_name_from_metadata(meta)))
        if said:
            return said
        hits = {names._WORD_ALIAS.get(w) for w in _words(title)} & {"l", "r", "g", "b"}
        return hits.pop() if len(hits) == 1 else ""

    @staticmethod
    def _line_of_lane(called: list) -> str:
        for name in called:
            line = names._WORD_ALIAS.get(names.norm_filter_key(name)) or names.line_in_title(name)[0]
            if line:
                return line
        return ""

    def _usable(self, doc, line: str, claimed: set, over_known: bool) -> bool:
        """Is the active image one the user means for this lane? over_known:
        for a lane that has an image, which it would take the place of."""
        if doc is None or doc in claimed:
            return False
        if self._clicked() is not doc and any(m[0]() is doc for m in self._made):
            return False                     # a step opened it, nobody clicked it
        if over_known and doc not in (self._clicked(), self._new()):
            return False                     # came up when another was closed or minimized
        return not (line and self._line_of(doc) not in ("", line))

    def _stars_or_starless(self, lane: str, called: list):
        words = {w for name in called for w in _words(name)}
        starless, stars = "starless" in words, bool(words & {"stars", "star"})
        if starless == stars:
            return None
        feeding = {src for _s, src, into, _j in self._links() if into == lane and src != lane}
        if len(feeding) != 1:
            return None
        source = feeding.pop()
        made = [d for d in (self._here(r) for r, l, _s in self._made if l == source) if d is not None]
        wanted = [d for d in made if set(_words(self.title(d)))
                  & ({"starless"} if starless else {"stars", "starsonly", "staronly"})]
        if wanted:
            return wanted[-1]
        return self._here(self._lane.get(source, _none)) if starless else None

    def _choose(self, lane: str, step, command_id: str):
        """The image a step opens on: None to leave the active one as it is,
        False when the user closed the question."""
        docs, active = self._docs(), self._active()
        known = self._here(self._lane.get(lane, _none))
        links = self._links()
        feeds = {src for _s, src, into, joins in links if into == lane and not joins}
        first = next((s.id for s in self._workflow().steps
                      if s.lane == lane and not s.parent_id and s.kind in ("action", "choice")), "")
        if (command_id in _MAKES_ITS_IMAGE or command_id in _SEVERAL_IMAGES
                or any(joins == step.id for *_x, joins in links)
                or (step.id == first and len(feeds) > 1)):
            return known
        if len(docs) == 1:
            return docs[0]
        called = [lane] + [str(i) for i in (step.inputs or [])]
        words = {w for name in called for w in _words(name)}
        line = "" if words & {"stars", "star", "starless"} else self._line_of_lane(called)
        others = {l: self._here(r) for l, r in self._lane.items() if l != lane}
        if known is not None:
            if active is not known and self._usable(active, line, set(others.values()), True):
                self._forget_from(lane, and_this=False)
                return active
            return known

        claimed = {d for l, d in others.items() if l not in self._upstream(lane)}
        hits = []
        if line:
            hits = [d for d in docs if d not in claimed and not _is_side_product(self.title(d))
                    and self._line_of(d) == line]
            if active in hits:
                return active
            made = [d for d in (self._here(r) for r, l, _s in self._made if l in feeds) if d in hits]
            if made or len(hits) == 1:
                return made[-1] if made else hits[0]
        else:
            doc = self._stars_or_starless(lane, called)
            if doc is not None:
                return doc
        if self._usable(active, line, claimed, False):
            return active
        if not line:
            tags = {w for w in _words(lane) if w not in _PLAIN_WORDS}
            hits = [d for d in docs if tags and d not in claimed and tags <= set(_words(self.title(d)))]
            if len(hits) == 1:
                return hits[0]
        return self._ask(lane, docs, hits[0] if hits else active)

    def _ask(self, lane: str, docs: list, likely):
        shown, by_text = [], {}
        for d in docs:
            text, n = self.title(d) or "Image", 2
            while text in by_text:
                text, n = f"{self.title(d)} ({n})", n + 1
            by_text[text] = d
            shown.append(text)
        at = next((i for i, t in enumerate(shown) if by_text[t] is likely), 0)
        text, ok = QInputDialog.getItem(
            self.parent(), _tr("Choose the Lane's Image"),
            _tr("Which image does the lane '{0}' work on?\n\nIts other steps will open on this image "
                "too. To change it later, right-click\nthe lane in the graph and pick Choose Image…"
                ).format(lane), shown, at, False)
        return by_text.get(text, False) if ok else False

    # ---- for the dialogs ------------------------------------------------

    def prepare(self, lane: str, step, command_id: str) -> bool:
        """Make the lane's image the active one, just before one of the lane's
        steps opens its tool. False when the user closed the question."""
        self._settle()
        if not self._docs():
            return True                      # the tool offers to open an image
        doc = self._choose(lane, step, str(command_id or ""))
        if doc is False:
            return False
        if doc is not None:
            self._show(doc)
            self._lane[lane] = weakref.ref(doc)
            for other, rec in self._open.items():
                if other != lane and rec.source() is doc:
                    rec.state = None         # from here on, its changes are this lane's
        self._open[lane] = _Open(step.id, str(command_id or ""), weakref.ref(doc) if doc is not None else _none,
                                 self._state(doc) if doc is not None else None)
        self._latest = lane
        return True

    def choose(self, lane: str) -> bool:
        """The lane's Choose Image… entry."""
        self._settle()
        docs = self._docs()
        doc = self._ask(lane, docs, self._here(self._lane.get(lane, _none)) or self._active()) if docs else False
        if doc is False:
            return False
        self._forget_from(lane, and_this=False)
        self._open.pop(lane, None)
        self._lane[lane] = weakref.ref(doc)
        self._show(doc)
        return True

    def has_images(self) -> bool:
        return bool(self._docs())

    def image_title(self, lane: str) -> str:
        """The name of the lane's image, "" while it has none."""
        self._settle()
        doc = self._here(self._lane.get(lane, _none))
        return self.title(doc) if doc is not None else ""

    def _show(self, doc):
        from setiastro.saspro.function_bundle import _activate_target_sw
        sw = self.window_of(doc)
        if sw is None:
            return
        was, self._quiet = self._quiet, True
        try:
            shelf = getattr(self._main, "window_shelf", None)
            if shelf is not None:
                shelf.restore_subwindow(sw)      # a minimized image
            _activate_target_sw(self._main, sw)
        finally:
            self._quiet = was
        self._seen.add(doc)
        self._last, self._clicked, self._new = weakref.ref(doc), _none, _none

    def forget(self):
        """Reset Progress, or another workflow."""
        self._lane, self._open, self._latest = {}, {}, ""
        self._arrived, self._made = [], []

    # ---- Run All, which keeps the views itself --------------------------

    def start_run(self, lane: str, active) -> tuple:
        """(the view Run All's first lane starts on, {lane: view} of the lanes
        worked on by hand so far). Quiet from here until end_run."""
        self._settle()
        views = {l: self.window_of(self._here(r)) for l, r in self._lane.items() if self._here(r) is not None}
        others = {self._doc_of(sw) for l, sw in views.items() if l != lane}
        start = views.get(lane, active)
        if self._usable(self._doc_of(active), self._line_of_lane([lane]), others, lane in views):
            start = active
        self._quiet = True
        return start, views

    def end_run(self, views: dict):
        self._quiet = False
        self.forget()
        for lane, sw in views.items():
            doc = self._doc_of(sw)
            if doc is not None and self.window_of(doc) is not None:
                self._lane[lane] = weakref.ref(doc)
        for doc in self._docs():
            self._seen.add(doc)
        self._note_active()
