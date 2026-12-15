# src/setiastro/saspro/stacking_plan_ui.py
# SetiAstro Suite Pro  ·  Franklin Marek  ·  www.setiastro.com
"""
Shows a stacking_master_plan.Plan: how many masters a run makes, what goes into
each, and why there is more than one, each reason with the button that changes
it (stack the Sets together, widen the Exposure Tolerance, turn the split off).

  * PlanBanner: the box over the Image Integration list.
  * RunPlanDialog: Run Full Pipeline's "this is what the run does" window.
  * MergeSetsDialog: which Sets to stack together, under which name.

The suite does the fixes (StackingSuiteDialog._plan_apply_fix); this module
only draws the plan and says which button was clicked.
"""
from __future__ import annotations

import re
from typing import Callable, Iterable, Optional

from PyQt6.QtCore import QCoreApplication, QEvent, Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QDialog, QFrame, QHBoxLayout,
    QHeaderView, QLabel, QPushButton, QSizePolicy, QTreeWidget, QTreeWidgetItem,
    QVBoxLayout, QWidget,
)

from setiastro.saspro.stacking_master_plan import SET_DEFAULT, Plan, Reason
from setiastro.saspro.widgets.action_prompt import ROLE_COLORS, style_action_button
from setiastro.saspro.widgets.theme_colors import soft_text


def _t(text: str) -> str:
    return QCoreApplication.translate("StackingPlan", text)


_NEUTRAL = "#888888"


# ── Words ────────────────────────────────────────────────────────────────────

def fmt_seconds(s: float) -> str:
    s = int(round(max(0.0, float(s or 0.0))))
    h, r = divmod(s, 3600)
    m, s = divmod(r, 60)
    if h:
        return f"{h}h {m:02d}m"
    if m:
        return f"{m}m {s:02d}s"
    return f"{s}s"


def fmt_exposures(exps) -> str:
    xs = [float(e) for e in exps or ()]
    if not xs:
        return "?"
    if len(xs) == 1:
        return "{0:g} s".format(xs[0])
    return "{0:g}–{1:g} s".format(min(xs), max(xs))


def _same_name_key(name: str) -> str:
    return re.sub(r"[\W_]+", "", str(name or "").casefold())


def sets_look_alike(names: Iterable[str]) -> bool:
    """True when two Set names differ only in case, spaces or punctuation
    ("M31", "M 31", "m-31"): one target written two ways."""
    keys = [_same_name_key(n) for n in names if n and n != SET_DEFAULT]
    keys = [k for k in keys if k]
    return len(keys) != len(set(keys))


def set_label(info) -> str:
    """A Set's name as the user should read it."""
    # "Default" is the Set's name as the Set combo and the Set column show it,
    # so it stays untranslated; only the explanation in brackets is translated.
    if info.name == SET_DEFAULT and not any(t for t in info.targets):
        return _t("Default (no target name)")
    return info.name


def frames_text(name: str, n: int) -> str:
    """'M31 (6 frames)', with the singular for one frame."""
    return _t("{0} (1 frame)").format(name) if n == 1 else _t("{0} ({1} frames)").format(name, n)


def headline(plan: Plan, *, run: bool = False) -> str:
    if plan.star_trail:
        return _t("Star-Trail Mode: {0} frames make one star-trail image").format(plan.n_frames)
    n = plan.count
    if run:
        return (_t("This run makes 1 master light") if n == 1 else
                _t("This run makes {0} master lights").format(n))
    return (_t("This list makes 1 master") if n == 1 else
            _t("This list makes {0} masters").format(n))


def reason_view(r: Reason, plan: Plan, exp_tol: int = 0, compact: bool = False) -> dict:
    """role (left stripe), title, text, fix label and tooltip for one reason.
    compact: the short form for the banner over the Image Integration list."""
    one_set = len(plan.sets) <= 1

    def where(set_name):
        return "" if one_set else _t(" in Set {0}").format(set_name)

    if r.kind == "sets":
        sets, shared = r.data
        alike = sets_look_alike(s.name for s in sets)
        tip = _t("Tick the Sets that are one target and give them one name. Their frames go "
                 "into one Set and stack as one master per filter. Leave mosaic panels and "
                 "other targets apart.")
        # Only true when two or more Sets carry target names; a Set named by
        # hand ("Short") beside one target Set is not a header mismatch.
        by_target = sum(1 for s in sets if s.by_target) >= 2
        if compact:
            parts = [_t("{0} ({1})").format(set_label(s), s.frames) for s in sets]
            text = [_t("Each Set is stacked on its own.")]
            if by_target:
                text.append(_t("Sets are named from the target name (OBJECT) in your FITS "
                               "headers, and it differs between your frames."))
            for filt, k in list(shared)[:2]:
                text.append(_t("{0} is in {1} Sets, so it makes {1} {0} masters.").format(filt, k))
            return dict(role="advanced",
                        title=_t("Your frames are in {0} Sets: {1}").format(len(sets), ", ".join(parts)),
                        text=" ".join(text), fix_label=_t("Stack These Sets Together…"),
                        fix_role="recommended" if (alike or shared) else "advanced", fix_tip=tip)
        parts = [frames_text(set_label(s), s.frames) for s in sets]
        text = [_t("{0}.").format(", ".join(parts)),
                _t("Each Set is aligned to its own reference frame and stacked on its own, "
                   "so every Set makes its own masters.")]
        if by_target:
            text.append(_t("These Sets are named from the target name (OBJECT) in your FITS "
                           "headers, which is not the same on all of your frames."))
        for filt, k in list(shared)[:3]:
            text.append(_t("{0} is in {1} Sets, so it makes {1} {0} masters.").format(filt, k))
        if alike:
            text.append(_t("Some of these names look like one target written differently."))
        text.append(_t("If they are all one target, stack them together. Leave them apart for "
                       "mosaic panels or different targets."))
        return dict(role="advanced", title=_t("Your frames are in {0} Sets").format(len(sets)),
                    text=" ".join(text), fix_label=_t("Stack These Sets Together…"),
                    fix_role="recommended" if (alike or shared) else "advanced", fix_tip=tip)
    if r.kind == "exposures":
        rows = [_t("{0}{1}: {2} → {3} masters").format(
                    filt, where(set_name), ", ".join("{0:g} s".format(e) for e in exps), len(exps))
                for set_name, filt, _size, exps, _need in r.data]
        text = _t("{0}. {1}").format(_t("; ").join(rows), _t(
            "Frames of one filter whose exposures are more than the Exposure Tolerance "
            "({0} s) apart stack as separate masters.").format(int(exp_tol)))
        need = r.fix_data[0] if r.fix_data else 0
        return dict(role="advanced", title=_t("Exposures stacked apart"), text=text,
                    fix_label=_t("Stack Exposures Together") if r.fix else "",
                    fix_role="advanced",
                    fix_tip=_t("Changes Exposure Tolerance to {0} s, so each filter's frames "
                               "stack as one master whatever their exposure.").format(need))
    if r.kind == "sizes":
        rows = [_t("{0}{1}: {2}").format(filt, where(set_name), ", ".join(s or "?" for s in sizes))
                for set_name, filt, sizes in r.data]
        return dict(role="neutral", title=_t("Different frame sizes"),
                    text=_t("{0}. {1}").format(_t("; ").join(rows), _t(
                        "Frames of different sizes (binning or camera) are never stacked "
                        "into one master.")))
    if r.kind == "split":
        (lines,) = r.data
        return dict(role="advanced", title=_t("Dual-band split is on"),
                    text=_t("Each Set makes one master per emission line: {0}.").format(
                        ", ".join(lines) or "—"),
                    fix_label=_t("Turn the Split Off"), fix_role="advanced",
                    fix_tip=_t("Unticks the dual-band split: each filter makes one master."))
    if r.kind == "left_out":
        rows = [frames_text(filt, n) for filt, n in r.data]
        return dict(role="risky", title=_t("The split makes no master from some frames"),
                    text=_t("{0}: left out while the dual-band split is on.").format(", ".join(rows)))
    if r.kind == "earlier":
        (n,) = r.data
        if n == 1:
            return dict(role="advanced",
                        title=_t("1 frame from an earlier run is stacked too"),
                        text=_t("It is in the Calibrated folder but is not among the lights "
                                "loaded now."),
                        fix_label=_t("Leave It Out"), fix_role="advanced",
                        fix_tip=_t("Takes it off the Image Integration list until you close "
                                   "the Stacking Suite. The file stays on disk."))
        return dict(role="advanced",
                    title=_t("{0} frames from an earlier run are stacked too").format(n),
                    text=_t("They are in the Calibrated folder but are not among the lights "
                            "loaded now."),
                    fix_label=_t("Leave Them Out"), fix_role="advanced",
                    fix_tip=_t("Takes them off the Image Integration list until you close "
                               "the Stacking Suite. The files stay on disk."))
    if r.kind == "trail":
        (n,) = r.data
        return dict(role="advanced", title=_t("Star-Trail Mode is on"),
                    text=_t("All {0} frames make one star-trail image; no masters are "
                            "stacked.").format(n),
                    fix_label=_t("Turn Star-Trail Off"), fix_role="advanced",
                    fix_tip=_t("Unticks Star-Trail Mode: the frames are aligned and stacked "
                               "into masters."))
    if r.kind == "filters":
        (filters,) = r.data
        return dict(role="neutral",
                    title=_t("One master per filter: {0}").format(", ".join(filters)), text="")
    return dict(role="neutral", title=r.kind, text="")


# ── Reason rows ──────────────────────────────────────────────────────────────

class _ReasonRow(QFrame):
    def __init__(self, view: dict, on_fix: Optional[Callable[[], None]], parent=None,
                 compact: bool = False):
        super().__init__(parent)
        self.setObjectName("PlanReasonRow")
        color = ROLE_COLORS.get(view.get("role"), (_NEUTRAL, ""))[0]
        self.setStyleSheet("QFrame#PlanReasonRow { border: none; border-left: 4px solid %s; }"
                           % color)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(8, 2 if compact else 4, 4, 2 if compact else 4)
        lay.setSpacing(10)
        col = QVBoxLayout()
        col.setSpacing(1)
        title = QLabel(view["title"], self)
        title.setWordWrap(True)
        f = title.font()
        f.setBold(True)
        title.setFont(f)
        col.addWidget(title)
        if view.get("text"):
            body = QLabel(view["text"], self)
            body.setWordWrap(True)
            body.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            soft_text(body)
            col.addWidget(body)
        lay.addLayout(col, 1)
        self.fix_btn = None
        if view.get("fix_label") and on_fix is not None:
            b = QPushButton(view["fix_label"], self)
            b.setAutoDefault(False)
            b.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
            style_action_button(b, view.get("fix_role") or "advanced")
            if view.get("fix_tip"):
                b.setToolTip(view["fix_tip"])
            b.clicked.connect(lambda _=False: on_fix())
            lay.addWidget(b, 0, Qt.AlignmentFlag.AlignVCenter)
            self.fix_btn = b


def _fill_reasons(layout: QVBoxLayout, plan: Plan, exp_tol: int,
                  on_fix: Callable[[Reason], None], parent, compact: bool = False) -> list:
    rows = []
    for r in plan.reasons:
        view = reason_view(r, plan, exp_tol, compact=compact)
        row = _ReasonRow(view, (lambda rr=r: on_fix(rr)) if r.fix else None, parent,
                         compact=compact)
        layout.addWidget(row)
        rows.append(row)
    return rows


def _clear_layout(layout):
    while layout.count():
        item = layout.takeAt(0)
        w = item.widget()
        if w is not None:
            w.hide()
            w.deleteLater()


# ── Over the Image Integration list ──────────────────────────────────────────

class PlanBanner(QFrame):
    """'This list makes N masters' and why, over the Image Integration list."""
    fixRequested = pyqtSignal(object)        # Reason

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("PlanBanner")
        self.setFrameShape(QFrame.Shape.StyledPanel)
        v = QVBoxLayout(self)
        v.setContentsMargins(8, 6, 8, 6)
        v.setSpacing(4)
        self.head = QLabel(self)
        f = self.head.font()
        f.setBold(True)
        f.setPointSizeF(f.pointSizeF() * 1.25)
        self.head.setFont(f)
        self.head.setWordWrap(True)
        v.addWidget(self.head)
        self._rows = QVBoxLayout()
        self._rows.setSpacing(3)
        v.addLayout(self._rows)
        self.note = QLabel(self)
        self.note.setWordWrap(True)
        soft_text(self.note)
        v.addWidget(self.note)
        self.plan: Optional[Plan] = None

    def set_plan(self, plan: Optional[Plan], *, exp_tol: int = 0, notes=()):
        self.plan = plan
        _clear_layout(self._rows)
        if plan is None or not plan.n_frames:
            self.setVisible(False)
            return
        text = headline(plan)
        if not plan.star_trail:
            text += (_t("  ·  1 frame") if plan.n_frames == 1 else
                     _t("  ·  {0} frames").format(plan.n_frames))
        self.head.setText(text)
        _fill_reasons(self._rows, plan, exp_tol, self.fixRequested.emit, self, compact=True)
        notes = [n for n in notes if n]
        self.note.setText(" ".join(notes))
        self.note.setVisible(bool(notes))
        self.setVisible(True)
        self._fit_height()

    # Wrapped text needs more lines as the list narrows; a layout squeezed
    # below that clips the reasons. Keep the minimum at what this width needs.
    def _fit_height(self):
        lay = self.layout()
        if lay is None or self.width() <= 0:
            return
        h = lay.totalHeightForWidth(self.width()) if lay.hasHeightForWidth() else lay.sizeHint().height()
        if h > 0 and h != self.minimumHeight():
            self.setMinimumHeight(h)

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        self._fit_height()

    # New reason rows are shown one event later than they are added, so the
    # height measured in set_plan can miss them; refit when the layout changes.
    def event(self, ev):
        handled = super().event(ev)
        if ev.type() == QEvent.Type.LayoutRequest:
            self._fit_height()
        return handled


# ── Which Sets to stack together ─────────────────────────────────────────────

class MergeSetsDialog(QDialog):
    def __init__(self, parent, sets, preselect: Optional[Iterable[str]] = None):
        super().__init__(parent)
        self.setWindowTitle(_t("Stack Sets Together"))
        self.setModal(True)
        self.sets = list(sets)
        pre = set(preselect) if preselect is not None else {s.name for s in self.sets}
        v = QVBoxLayout(self)
        v.setContentsMargins(16, 14, 16, 12)
        v.setSpacing(8)
        intro = QLabel(_t(
            "The frames of the ticked Sets go into one Set: they are aligned to one "
            "reference frame and stacked as one master per filter. Leave a Set unticked "
            "to keep it apart (a mosaic panel or another target)."), self)
        intro.setWordWrap(True)
        v.addWidget(intro)
        self.boxes = []
        for s in self.sets:
            filters = ", ".join(s.filters)
            cb = QCheckBox((_t("{0}  ·  1 frame  ·  {1}").format(set_label(s), filters or "—")
                            if s.frames == 1 else
                            _t("{0}  ·  {1} frames  ·  {2}").format(set_label(s), s.frames,
                                                                    filters or "—")), self)
            cb.setChecked(s.name in pre)
            cb.toggled.connect(self._update)
            v.addWidget(cb)
            self.boxes.append((cb, s))
        row = QHBoxLayout()
        row.addWidget(QLabel(_t("Name of the combined Set:"), self))
        self.name_combo = QComboBox(self)
        self.name_combo.setEditable(True)
        named = [s for s in self.sets if s.name != SET_DEFAULT]
        for s in sorted(named, key=lambda s: -s.frames):
            self.name_combo.addItem(s.name)
        if not named:
            self.name_combo.addItem(SET_DEFAULT)
        self.name_combo.setToolTip(_t(
            "Type a new name or pick one. The combined Set's masters carry it in their "
            "file names."))
        row.addWidget(self.name_combo, 1)
        v.addLayout(row)
        bottom = QHBoxLayout()
        bottom.addStretch(1)
        cancel = QPushButton(_t("Cancel"), self)
        cancel.setAutoDefault(False)
        cancel.clicked.connect(self.reject)
        bottom.addWidget(cancel)
        self.ok_btn = QPushButton(_t("Stack Together"), self)
        self.ok_btn.setAutoDefault(False)
        style_action_button(self.ok_btn, "recommended")
        self.ok_btn.clicked.connect(self.accept)
        bottom.addWidget(self.ok_btn)
        v.addLayout(bottom)
        self.setMinimumWidth(520)
        self._update()

    def chosen(self) -> list:
        return [s.name for cb, s in self.boxes if cb.isChecked()]

    def target_name(self) -> str:
        return (self.name_combo.currentText() or "").strip()

    def _update(self, *_):
        self.ok_btn.setEnabled(len(self.chosen()) >= 2)


def ask_merge_sets(parent, sets, preselect=None) -> Optional[tuple]:
    """(Set names to join, name to join them under), or None."""
    dlg = MergeSetsDialog(parent, sets, preselect)
    try:
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return None
        names, into = dlg.chosen(), dlg.target_name()
        if len(names) < 2 or not into:
            return None
        return names, into
    finally:
        dlg.deleteLater()


# ── Run Full Pipeline: what the run does ─────────────────────────────────────

class RunPlanDialog(QDialog):
    """The run's steps, each master it makes and why there are that many,
    with the fixes; then Run / Cancel.

    compute(): {"plan": Plan, "steps": [str], "notes": [str], "exp_tol": int},
    called again after each fix. apply_fix(reason, parent) -> True when done.
    """

    def __init__(self, parent, compute: Callable[[], dict],
                 apply_fix: Callable[[Reason, QWidget], bool], *, keep_showing: bool = True,
                 run_text: str = ""):
        super().__init__(parent)
        self.setWindowTitle(_t("Run Full Pipeline"))
        self.setModal(True)
        self._compute = compute
        self._apply_fix = apply_fix
        self.proceed = False
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 12)
        root.setSpacing(8)

        self.head = QLabel(self)
        f = self.head.font()
        f.setBold(True)
        f.setPointSizeF(f.pointSizeF() * 1.45)
        self.head.setFont(f)
        self.head.setWordWrap(True)
        root.addWidget(self.head)

        self.steps = QLabel(self)
        self.steps.setWordWrap(True)
        self.steps.setTextFormat(Qt.TextFormat.RichText)
        root.addWidget(self.steps)

        self.table = QTreeWidget(self)
        self.table.setRootIsDecorated(False)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.table.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.table.setHeaderLabels([_t("Master"), _t("Set"), _t("Filter"), _t("Exposure"),
                                    _t("Frames"), _t("Integration"), _t("Sessions")])
        hdr = self.table.header()
        hdr.setStretchLastSection(True)
        for c in range(6):
            hdr.setSectionResizeMode(c, QHeaderView.ResizeMode.ResizeToContents)
        root.addWidget(self.table, 1)

        self.why_head = QLabel(self)
        fw = self.why_head.font()
        fw.setBold(True)
        self.why_head.setFont(fw)
        root.addWidget(self.why_head)
        self._why = QVBoxLayout()
        self._why.setSpacing(4)
        root.addLayout(self._why)

        self.note = QLabel(self)
        self.note.setWordWrap(True)
        soft_text(self.note)
        root.addWidget(self.note)

        bottom = QHBoxLayout()
        self.keep_cb = QCheckBox(_t("Show this summary before each run"), self)
        self.keep_cb.setChecked(bool(keep_showing))
        self.keep_cb.setToolTip(_t(
            "Untick to start Run Full Pipeline without this window. The Image Integration "
            "tab still shows how many masters its list makes."))
        bottom.addWidget(self.keep_cb)
        bottom.addStretch(1)
        cancel = QPushButton(_t("Cancel"), self)
        cancel.setAutoDefault(False)
        cancel.clicked.connect(self.reject)
        bottom.addWidget(cancel)
        self.run_btn = QPushButton(run_text or _t("Run Full Pipeline"), self)
        self.run_btn.setAutoDefault(False)
        style_action_button(self.run_btn, "recommended")
        self.run_btn.clicked.connect(self._run)
        bottom.addWidget(self.run_btn)
        root.addLayout(bottom)
        self.setMinimumWidth(760)
        self.refresh()

    def refresh(self):
        info = self._compute() or {}
        plan: Plan = info.get("plan")
        exp_tol = int(info.get("exp_tol", 0) or 0)
        self.head.setText(headline(plan, run=True) if plan is not None else "")
        steps = [s for s in info.get("steps") or () if s]
        self.steps.setText("<ol style='margin-left:-20px'>" + "".join(
            f"<li>{s}</li>" for s in steps) + "</ol>" if steps else "")
        self.steps.setVisible(bool(steps))

        self.table.clear()
        show_sets = plan is not None and any(s.name != SET_DEFAULT for s in plan.sets)
        show_sessions = plan is not None and any(m.sessions for m in plan.masters)
        if plan is not None and not plan.star_trail:
            items = []
            for m in plan.masters:
                sessions = m.sessions
                sess_txt = ", ".join(sessions[:3]) + (
                    _t(" +{0} more").format(len(sessions) - 3) if len(sessions) > 3 else "")
                it = QTreeWidgetItem([
                    str(m.number),
                    m.set_name if m.set_name != SET_DEFAULT else "—",
                    m.filter + (f"  ({m.size})" if m.size else ""),
                    fmt_exposures(m.exposures), str(m.n), fmt_seconds(m.seconds), sess_txt])
                for c in (0, 4, 5):
                    it.setTextAlignment(c, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                items.append(it)
            self.table.addTopLevelItems(items)
        self.table.setColumnHidden(1, not show_sets)
        self.table.setColumnHidden(6, not show_sessions)
        n = plan.count if plan is not None else 0
        rows = max(1, min(n, 10))
        row_h = self.table.sizeHintForRow(0) if self.table.topLevelItemCount() else -1
        if row_h <= 0:
            row_h = self.table.fontMetrics().height() + 6
        h = self.table.header().sizeHint().height() + 2 * self.table.frameWidth() + 4 + rows * row_h
        self.table.setMinimumHeight(h)
        # Up to ten masters the table is exactly as tall as its rows; past that it scrolls.
        self.table.setMaximumHeight(h if n <= 10 else 16777215)
        self.table.setVisible(n > 0)

        _clear_layout(self._why)
        reasons = list(plan.reasons) if plan is not None else []
        if reasons:
            # The headline already says how many; no count here, so no plural
            # agreement for the translations to get wrong.
            self.why_head.setText(_t("Why one master:") if n == 1 else _t("Why this many masters:"))
            _fill_reasons(self._why, plan, exp_tol, self._fix, self)
        self.why_head.setVisible(bool(reasons))
        notes = [s for s in info.get("notes") or () if s]
        self.note.setText(" ".join(notes))
        self.note.setVisible(bool(notes))
        self.adjustSize()

    def _fix(self, reason: Reason):
        try:
            done = bool(self._apply_fix(reason, self))
        except Exception:
            done = False
        if done:
            self.refresh()

    def _run(self):
        self.proceed = True
        self.accept()


def show_run_plan(parent, compute, apply_fix, *, keep_showing=True) -> tuple:
    """Show the run's plan. Returns (run it, keep showing it)."""
    dlg = RunPlanDialog(parent, compute, apply_fix, keep_showing=keep_showing)
    try:
        dlg.exec()
        return bool(dlg.proceed), bool(dlg.keep_cb.isChecked())
    finally:
        dlg.deleteLater()
