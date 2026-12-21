# src/setiastro/saspro/stacking_prerun.py
# SetiAstro Suite Pro  ·  Franklin Marek  ·  www.setiastro.com
"""
Before a Stacking Suite run: the settings that would cost this stack quality.

Run Full Pipeline, Register and Integrate, and Integrate show them first, each
with a button that fixes it, so a choice that hurts the data is seen before an
hour of stacking rather than after it. The Pipeline page also lists them under
the Run button. "Show these warnings before each run" in the window (Stacking
Settings > General > "Warn about problems before each run") turns the pause
off; the Pipeline page line stays. A master dark or flat that doesn't match is
shown with each group's master list, the Lights tab's, so another master can
be picked, or added, right there.

find_issues() takes a plain dict, so the rules can be tested on their own. Each
rule rests on something measured or exact:
  * ESD: weak below 16 frames, close to a plain average below 8 (the Monte
    Carlo behind _esd_lowframe_guard).
  * Kappa-Sigma takes its spread about the median over the n kept frames, so no
    frame can sit more than sqrt(n) of it away: with n <= kappa^2 nothing can
    be rejected at all.
  * A clip threshold under 2 sigma throws out good data: the share of clean
    Gaussian values beyond it, erfc(k / sqrt 2) / 2 per side.
  * A median is noisier than an average of the same frames, by up to
    sqrt(pi / 2), about 25 %.
  * SNR weighting scores noise alone (see the Frame weighting tooltip).
  * CFA drizzle needs 64 frames (96 at 3x) to cover every output pixel.
  * Bias subtraction on top of a master dark takes the bias off twice.
  * The dual-band split makes line masters only: with it on, a colour group
    whose filter it doesn't know is split as Ha + OIII, and frames it can't
    split (mono L/R/G/B, a colour frame through one line filter) get no master
    (_split_dual_band_after_align replaces every group with its line groups).
  * A master dark or flat that differs from the frames it calibrates: size,
    exposure, gain, offset, temperature (darks, over 5 C: dark current
    doubles every 5-7 C) or filter (flats).
  * Two light filter names that may be one filter (Duo-Band next to HO or
    SO) and that the user hasn't answered when the lights were added
    (nb_filter_names.filters_may_be_same). Kept apart, each makes a master.
Star Trail mode picks Max Value on purpose, so the rejection rules stay quiet
while it is on.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Iterable, Optional

from PyQt6.QtCore import QCoreApplication, Qt, QTimer
from PyQt6.QtWidgets import (
    QCheckBox, QDialog, QFrame, QHBoxLayout, QLabel, QPushButton, QScrollArea,
    QSizePolicy, QVBoxLayout, QWidget,
)

from setiastro.saspro.stacking_master_picks import MasterPickRow
from setiastro.saspro.widgets.action_prompt import ROLE_COLORS, style_action_button
from setiastro.saspro.widgets.theme_colors import soft_text


def _t(text: str) -> str:
    return QCoreApplication.translate("StackingPreRun", text)


WINSORIZED = "Weighted Winsorized Sigma Clipping"
DEFAULT_SIGMA = 3.0       # Winsorized low / high, the factory value
DEFAULT_KAPPA = 3.0       # _KAPPA_RECOMMENDED
DEFAULT_TRIM = 0.1
LOW_SIGMA = 2.0           # below this a clip throws out good data


def cfa_min_frames(scale: float) -> int:
    """Frames per group CFA drizzle needs to cover every output pixel."""
    return {1.0: 64, 2.0: 64, 3.0: 96}.get(float(scale), 64)


def clean_share_beyond(k: float) -> float:
    """Share of clean Gaussian values more than k sigma to one side."""
    return 0.5 * math.erfc(max(0.0, float(k)) / math.sqrt(2.0))


@dataclass(frozen=True)
class Issue:
    key: str              # stable id, e.g. "esd_shallow"
    role: str             # "risky" (red) or "advanced" (amber): ask_action's colours
    title: str
    text: str
    fix: str = ""         # what the suite does for the fix button (see apply_fix)
    fix_label: str = ""
    fix_detail: str = ""
    data: tuple = ()      # what the fix needs (same_filter: the two names and their frames)
    picks: tuple = ()     # master mismatch: the Lights tab's Dark / Flat rows that don't match (row specs)


def _to_winsorized() -> dict:
    return dict(fix="winsorized", fix_label=_t("Switch to Winsorized"),
                fix_detail=_t("Sets the rejection to Weighted Winsorized Sigma Clipping "
                              "(saved). It works at every stack depth."))


def _pct(x: float) -> str:
    return "{0:.0f}%".format(100.0 * x) if x >= 0.01 else "{0:.1f}%".format(100.0 * x)


DARK_TEMP_TOLERANCE = 5.0   # °C; the Lights tab badge flags 2, the pre-run check only more


def _groups_text(groups) -> str:
    """'L-Pro (40 frames), UV/IR (12 frames)'."""
    return ", ".join(_t("{0} ({1} frames)").format(name, n) for name, n in groups)


def split_casualties(filter_groups) -> tuple[list, list]:
    """With the dual-band split on: (groups split as Ha + OIII although their
    filter names no dual-band filter, groups the split leaves out).

    filter_groups: [(filter name, frames, colour)], colour True / False /
    None (not known: the group is not judged). The split reads the filter
    the same way (nb_filter_names), falling back to Ha + OIII for a colour
    frame it can't place. That fallback is only flagged for a named filter
    next to the split's own targets (a dual-band name, or colour frames of
    unknown filter): a set that is all one unknown name may well be a
    dual-band filter under a name nb_filter_names doesn't know. Frames are
    only lost when the split makes some line group at all."""
    from setiastro.saspro.nb_filter_names import classify_filter_name
    split_as, left_out = [], []
    makes_lines, dual_too = False, False
    for name, n, colour in filter_groups or ():
        if colour is None:
            continue
        cls = classify_filter_name(name)
        unnamed = not str(name or "").strip() or str(name).strip().casefold() == "unknown"
        if colour:
            if cls.startswith("DUAL_") or cls == "UNKNOWN":
                makes_lines = True
                if cls.startswith("DUAL_") or unnamed:
                    dual_too = True
                else:
                    split_as.append((name, n))
            else:                       # a colour frame through one line filter
                left_out.append((name, n))
        elif cls.startswith("MONO_"):
            makes_lines = True
        else:
            left_out.append((name, n))
    if not dual_too:
        split_as = []
    if not makes_lines:
        left_out = []
    return split_as, left_out


_LINES_LABEL = {
    "MONO_HA": "Hα", "MONO_OIII": "OIII", "MONO_SII": "SII", "MONO_HB": "Hβ",
    "DUAL_HA_OIII": "Hα + OIII", "DUAL_SII_OIII": "SII + OIII", "DUAL_SII_HB": "SII + Hβ",
}


def same_filter_question(a: str, na: int, b: str, nb: int) -> tuple[str, str]:
    """(title, text) about light groups `a` and `b`, whose filter names may or
    may not be one filter (nb_filter_names.filters_may_be_same). The Stacking
    Suite asks it once lights are added, and here while it is unanswered."""
    from setiastro.saspro.nb_filter_names import classify_filter_name, is_generic_dual
    title = _t("'{0}' and '{1}' may be one filter").format(a, b)
    ga, gb = is_generic_dual(a), is_generic_dual(b)
    if ga != gb:
        generic, other = (a, b) if ga else (b, a)
        why = _t("'{0}' says the filter is dual-band but not which lines it passes, so it "
                 "may be the {1} filter under another name, or a different dual-band "
                 "filter.").format(generic, other)
    elif ga:
        why = _t("Neither name says which lines its dual-band filter passes, so they may "
                 "be one filter written two ways, or two different filters.")
    else:
        why = _t("Both name a {0} filter, written two different ways: one filter named by "
                 "two capture programs, or two different filters.").format(
            _LINES_LABEL.get(classify_filter_name(a), "?"))
    text = (_t("Loaded: {0}.").format(_groups_text([(a, na), (b, nb)])) + "\n\n" + why
            + "\n\n" + _t("Stacked together they make one master. Kept apart, each name "
                          "makes its own."))
    return title, text


def _cal_problem_text(kind: str, code: str, a, b) -> str:
    if code == "size":
        return _t("{0} master, {1} frames").format(a, b)
    if code == "exposure":
        return _t("{0:g} s dark, {1:g} s frames").format(a, b)
    if code == "gain":
        return _t("gain {0:g}, frames {1:g}").format(a, b)
    if code == "offset":
        return _t("offset {0:g}, frames {1:g}").format(a, b)
    if code == "temp":
        return _t("dark {0:+.0f} °C, frames {1:+.0f} °C").format(a, b)
    if code == "filter":
        return _t("the {0} flat").format(a)
    return str(code)


def _want_text(kind: str, want: dict, codes) -> str:
    """The master that would match, from its frames: '30 s, gain 110, -10 °C'."""
    want = want or {}
    parts = []
    if kind == "dark":
        if want.get("exposure"):
            parts.append(_t("{0:g} s").format(want["exposure"]))
    elif want.get("filter") and str(want["filter"]).strip().casefold() != "unknown":
        parts.append(str(want["filter"]))
    if want.get("gain") is not None:
        parts.append(_t("gain {0:g}").format(want["gain"]))
    if kind == "dark" and "offset" in codes and want.get("offset") is not None:
        parts.append(_t("offset {0:g}").format(want["offset"]))
    if kind == "dark" and want.get("temp") is not None:
        parts.append("{0:+.0f} °C".format(want["temp"]))
    if "size" in codes and want.get("size"):
        parts.append(str(want["size"]))
    return ", ".join(parts)


FRAMES_NAMED = 3    # off frames a hint names before "and N more"


def _frame_problem_text(kind: str, code: str, master, frame) -> str:
    """One frame against its master: '-7 °C, dark -15 °C'."""
    if code == "size":
        return _t("{0}, master {1}").format(frame, master)
    if code == "exposure":
        return _t("{0:g} s, dark {1:g} s").format(frame, master)
    if code == "gain":
        return _t("gain {0:g}, master {1:g}").format(frame, master)
    if code == "offset":
        return _t("offset {0:g}, master {1:g}").format(frame, master)
    if code == "temp":
        return _t("{0:+.0f} °C, dark {1:+.0f} °C").format(frame, master)
    return _cal_problem_text(kind, code, master, frame)


def _off_frames_text(kind: str, off, n: int) -> str:
    """The master fits most of the group: name the frames it doesn't, and why."""
    shown = []
    for name, codes in off[:FRAMES_NAMED]:
        what = "; ".join(dict.fromkeys(_frame_problem_text(kind, *c) for c in codes))
        shown.append("{0} ({1})".format(name, what))
    names = ", ".join(shown)
    if len(off) > FRAMES_NAMED:
        names += " " + _t("and {0} more").format(len(off) - FRAMES_NAMED)
    if kind == "dark":
        return _t("Frames this master dark doesn't match ({0} of {1}): {2}. The others match "
                  "it. Run anyway, or give those frames their own dark on the Lights tab: "
                  "select them, right-click, Override Dark Frame.").format(len(off), n, names)
    return _t("Frames this master flat doesn't match ({0} of {1}): {2}. The others match "
              "it. Run anyway, or give those frames their own flat on the Lights tab: "
              "select them, right-click, Override Flat Frame.").format(len(off), n, names)


def pick_hint(kind: str, spec: dict) -> str:
    """Under a group's master list in the window: what would fix it. When the
    master fits most of the group, the frames it doesn't fit, by name; when
    it fits none, the master that would."""
    if not spec.get("problems"):
        return ""
    if spec.get("match_loaded"):
        return _t("A loaded master matches these frames: pick it in the list.")
    off = list(spec.get("off_frames") or ())
    n = int(spec.get("n_frames") or 0)
    if off and len(off) < n:
        return _off_frames_text(kind, off, n)
    want = _want_text(kind, spec.get("want"), {p[0] for p in spec["problems"]})
    if kind == "dark":
        return _t("No loaded master dark is {0}. Build one from darks shot that way, or "
                  "run anyway with this one.").format(want)
    return _t("No loaded master flat is {0}. Build one from flats shot that way, or "
              "run anyway with this one.").format(want)


def _cal_issue(kind: str, groups, picks=()) -> Issue:
    """groups: [(group label, [(code, master value, frames value), ...])].
    picks: the Lights rows (specs) the window shows with their master lists;
    without them the text lists the groups."""
    if picks:
        if kind == "dark":
            title = (_t("The master dark doesn't match '{0}'").format(groups[0][0]) if len(groups) == 1
                     else _t("Master darks don't match {0} light groups").format(len(groups)))
            why = _t("A dark from another exposure, gain or temperature takes off the wrong "
                     "amount of dark current, so hot pixels and amp glow are left behind or "
                     "dug out. Pick another master below, or run anyway with the ones shown.")
        else:
            title = (_t("The master flat doesn't match '{0}'").format(groups[0][0]) if len(groups) == 1
                     else _t("Master flats don't match {0} light groups").format(len(groups)))
            why = _t("A flat from another filter, size or gain corrects the wrong vignetting "
                     "and dust. Pick another master below, or run anyway with the ones shown.")
        return Issue(kind + "_mismatch", "advanced", title, why, data=(kind,), picks=tuple(picks))
    lines = []
    for label, probs in groups[:4]:
        texts = list(dict.fromkeys(_cal_problem_text(kind, *p) for p in probs))
        shown = " · ".join(texts[:3]) + (" …" if len(texts) > 3 else "")
        lines.append("{0}: {1}".format(label, shown))
    if len(groups) > 4:
        lines.append(_t("… and {0} more groups").format(len(groups) - 4))
    if kind == "dark":
        title = (_t("The master dark doesn't match '{0}'").format(groups[0][0]) if len(groups) == 1
                 else _t("Master darks don't match {0} light groups").format(len(groups)))
        why = _t("A dark from another temperature, gain or exposure takes off the wrong "
                 "amount of dark current, so hot pixels and amp glow are left behind or "
                 "dug out. Pick another master in the group's Dark row on the Lights tab, "
                 "or run anyway if none matches better.")
    else:
        title = (_t("The master flat doesn't match '{0}'").format(groups[0][0]) if len(groups) == 1
                 else _t("Master flats don't match {0} light groups").format(len(groups)))
        why = _t("A flat from another filter, size or gain corrects the wrong vignetting "
                 "and dust. Pick another master in the group's Flat row on the Lights tab, "
                 "or run anyway if none matches better.")
    return Issue(kind + "_mismatch", "advanced", title, "\n".join(lines) + "\n\n" + why)


def find_issues(st: dict) -> list[Issue]:
    """The settings in `st` that would cost this stack quality, worst first.

    Keys (all optional): stages (what the run does: "calibrate", "integrate";
    both by default), in_run (False on the Pipeline page, where a fix can't be
    "for this run only"), algo, star_trail, group_counts {label: frames},
    kappa, sigma_low, sigma_high, trim_fraction, weight_mode, cfa_drizzle,
    drizzle_scale, bias_on, has_darks, esd_min_frames, esd_blind_frames,
    split_on, filter_groups [(filter, frames, colour)], cal_mismatch
    {"dark" / "flat": [(group label, [(code, master value, frames value)])]},
    cal_rows {"dark" / "flat": [Lights row spec]} (the rows that don't match,
    shown with their master lists), filter_pairs [(name, frames, name, frames)]
    not yet answered."""
    stages = set(st.get("stages") or ("calibrate", "integrate"))
    out: list[Issue] = []
    for a, na, b, nb in st.get("filter_pairs") or ():
        title, text = same_filter_question(a, na, b, nb)
        out.append(Issue(
            "same_filter:{0}|{1}".format(a, b), "advanced", title,
            text + "\n\n" + _t("Run anyway to keep them apart."),
            fix="same_filter", fix_label=_t("Stack Them Together"),
            fix_detail=_t("Groups both names as one filter, for as long as these lights "
                          "stay loaded."),
            data=(a, na, b, nb)))
    if "calibrate" in stages:
        for kind in ("dark", "flat"):
            groups = [(g[0], g[1]) for g in ((st.get("cal_mismatch") or {}).get(kind) or ()) if g[1]]
            if groups:
                rows = [r for r in ((st.get("cal_rows") or {}).get(kind) or ()) if r.get("problems")]
                out.append(_cal_issue(kind, groups, rows))
    if "calibrate" in stages and st.get("bias_on") and st.get("has_darks"):
        out.append(Issue(
            "bias_twice", "advanced",
            _t("The bias may come off twice"),
            _t("Apply Bias Subtraction is on, and these lights also get a master dark. A "
               "master dark built from raw darks already holds the bias, so it is "
               "subtracted twice: the background drops by the bias level and pixels "
               "pushed below zero are lost. Leave it on only if your master dark had "
               "the bias taken out."),
            fix="bias_off", fix_label=_t("Turn Off Bias Subtraction")))
    if "integrate" not in stages:
        return out

    algo = str(st.get("algo") or "")
    counts = {str(g): int(n) for g, n in (st.get("group_counts") or {}).items() if n}
    deepest = max(counts.values()) if counts else 0
    # Below 3 frames no rejection can work, so those groups say nothing about
    # which method to use.
    rej = {g: n for g, n in counts.items() if n >= 3}
    worst_g, worst_n = min(rej.items(), key=lambda kv: kv[1]) if rej else ("", 0)
    esd_min = int(st.get("esd_min_frames", 16))
    esd_blind = int(st.get("esd_blind_frames", 8))

    if not st.get("star_trail"):
        if "Extreme Studentized Deviate" in algo and rej and worst_n < esd_min:
            blind = worst_n < esd_blind
            out.append(Issue(
                "esd_shallow", "risky" if blind else "advanced",
                (_t("ESD can't reject anything useful in '{0}' ({1} frames)") if blind else
                 _t("ESD is weak in '{0}' ({1} frames)")).format(worst_g, worst_n),
                _t("ESD is the most cautious rejection and needs about {0} frames to pay "
                   "off. On {1} frames satellite trails and hot pixels can stay in the "
                   "master. Winsorized works at every depth.").format(esd_min, worst_n),
                **_to_winsorized()))

        elif algo == "Kappa-Sigma Clipping":
            k = float(st.get("kappa", DEFAULT_KAPPA) or DEFAULT_KAPPA)
            if rej and worst_n <= k * k:
                out.append(Issue(
                    "kappa_shallow", "risky",
                    _t("Kappa-Sigma can't reject anything in '{0}' ({1} frames)").format(
                        worst_g, worst_n),
                    _t("On {0} frames no frame can sit more than {1:.2f} sigma from the "
                       "median, so nothing clears the {2:g} sigma bar: satellite trails "
                       "and hot pixels stay in the master. Kappa-Sigma needs more than "
                       "{3} frames at this setting. Winsorized works at every depth.").format(
                        worst_n, math.sqrt(worst_n), k, int(math.floor(k * k))),
                    **_to_winsorized()))
            elif k < LOW_SIGMA:
                out.append(Issue(
                    "low_kappa", "advanced",
                    _t("Kappa {0:g} throws out good data").format(k),
                    _t("At {0:g} sigma about {1} of every pixel's clean values are thrown "
                       "out with the outliers, and each iteration clips more. The "
                       "default is {2:g}.").format(k, _pct(2 * clean_share_beyond(k)),
                                                     DEFAULT_KAPPA),
                    fix="reset_kappa",
                    fix_label=_t("Set Kappa to {0:g}").format(DEFAULT_KAPPA)))

        elif "Winsorized" in algo:
            lo = float(st.get("sigma_low", DEFAULT_SIGMA) or DEFAULT_SIGMA)
            hi = float(st.get("sigma_high", DEFAULT_SIGMA) or DEFAULT_SIGMA)
            if min(lo, hi) < LOW_SIGMA:
                out.append(Issue(
                    "low_sigma", "advanced",
                    _t("Sigma {0:g} / {1:g} throws out good data").format(lo, hi),
                    _t("At these thresholds about {0} of every pixel's clean values are "
                       "thrown out with the outliers. The default is {1:g} / {1:g}.").format(
                        _pct(clean_share_beyond(lo) + clean_share_beyond(hi)), DEFAULT_SIGMA),
                    fix="reset_sigma",
                    fix_label=_t("Set Sigma to {0:g} / {0:g}").format(DEFAULT_SIGMA)))

        elif algo == "Simple Average (No Rejection)" and deepest >= 3:
            out.append(Issue(
                "no_rejection", "advanced",
                _t("No rejection"),
                _t("Satellite and plane trails, cosmic rays and hot pixels all go into "
                   "the master: nothing is thrown out."),
                **_to_winsorized()))

        elif algo == "Simple Median (No Rejection)" and deepest >= 3:
            out.append(Issue(
                "median", "advanced",
                _t("A median is noisier than an average"),
                _t("A median keeps trails out, but it has up to 25% more noise than an "
                   "average of the same frames, as if about a third of them had been "
                   "left out. Winsorized removes trails and keeps the averaging."),
                **_to_winsorized()))

        elif algo == "Trimmed Mean":
            f = float(st.get("trim_fraction", DEFAULT_TRIM) or 0.0)
            if 2 * f >= 0.5:
                out.append(Issue(
                    "heavy_trim", "advanced",
                    _t("Trimmed Mean throws out {0} of every pixel's values").format(_pct(2 * f)),
                    _t("A trim of {0:g} drops that share from each end of every pixel's "
                       "values, good or bad. The default is {1:g}.").format(f, DEFAULT_TRIM),
                    fix="reset_trim",
                    fix_label=_t("Set Trim to {0:g}").format(DEFAULT_TRIM)))

        elif algo == "Max Value":
            out.append(Issue(
                "max_value", "risky",
                _t("Max Value is for star trails"),
                _t("It keeps the brightest frame at every pixel, so every satellite trail, "
                   "hot pixel and noise peak ends up in the master. Star-Trail Mode uses "
                   "it on purpose; a normal stack shouldn't."),
                **_to_winsorized()))

    if str(st.get("weight_mode") or "") == "SNR-weighted":
        out.append(Issue(
            "snr_weighting", "advanced",
            _t("SNR weighting can favour the worst frames"),
            _t("It scores noise alone, with no signal term, so anything that removes "
               "photons scores well: dew, haze, or cloud at a dark site. A badly dimmed "
               "frame can outweigh a clear one."),
            fix="balanced", fix_label=_t("Switch to Balanced"),
            fix_detail=_t("Star count × roundness × dark sky × sharpness (saved).")))

    if st.get("cfa_drizzle") and counts:
        scale = float(st.get("drizzle_scale", 2.0) or 2.0)
        need = cfa_min_frames(scale)
        thin_g, thin_n = min(counts.items(), key=lambda kv: kv[1])
        if thin_n < need:
            fix = (dict(fix="cfa_debayered", fix_label=_t("Drizzle the Debayered Frames"),
                        fix_detail=_t("For this run only: drizzles the normal debayered "
                                      "frames instead of the raw CFA pixels. The CFA "
                                      "Drizzle box stays ticked."))
                   if st.get("in_run", True) else
                   dict(fix="cfa_off", fix_label=_t("Turn Off CFA Drizzle"),
                        fix_detail=_t("Unticks CFA Drizzle: drizzle then uses the normal "
                                      "debayered frames.")))
            out.append(Issue(
                "cfa_thin", "advanced",
                _t("CFA Drizzle on {0} frames in '{1}'").format(thin_n, thin_g),
                _t("CFA Drizzle needs about {0} frames at {1:g}× to cover every output "
                   "pixel; with fewer, the result shows patches.").format(need, scale),
                **fix))

    if st.get("split_on"):
        split_as, left_out = split_casualties(st.get("filter_groups"))
        if split_as or left_out:
            parts = []
            if split_as:
                parts.append(_t("Split into Hα and OIII, with no colour master: {0}. Right for a "
                                "dual-band filter under another name, wrong for a broadband or "
                                "light-pollution filter such as L-Pro or UV/IR.").format(
                    _groups_text(split_as)))
            if left_out:
                parts.append(_t("Left out of the stack: {0}. The split stacks emission lines "
                                "only, and these are neither dual-band colour frames nor mono "
                                "frames through a line filter.").format(_groups_text(left_out)))
            parts.append(_t("Stack them in a run of their own with the split off."))
            out.append(Issue(
                "split_mixed", "risky",
                _t("Not every light group is dual-band"),
                "\n\n".join(parts),
                fix="split_off", fix_label=_t("Turn Off the Split"),
                fix_detail=_t("Unticks Split dual-band OSC before integration, and Advanced "
                              "Dual NB Split (saved).")))

    out.sort(key=lambda i: 0 if i.role == "risky" else 1)
    return out


class _IssueRow(QFrame):
    def __init__(self, issue: Issue, on_fix: Callable[["_IssueRow"], None], parent=None,
                 on_pick: Optional[Callable[["_IssueRow", object, object], None]] = None):
        super().__init__(parent)
        self.issue = issue
        self.setObjectName("PreRunRow")
        self._paint(ROLE_COLORS.get(issue.role, ("#888888", ""))[0])
        lay = QHBoxLayout(self)
        lay.setContentsMargins(10, 6, 6, 6)
        lay.setSpacing(10)
        col = QVBoxLayout()
        col.setSpacing(2)
        title = QLabel(issue.title, self)
        title.setWordWrap(True)
        f = title.font()
        f.setBold(True)
        title.setFont(f)
        col.addWidget(title)
        body = QLabel(issue.text, self)
        body.setWordWrap(True)
        body.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        soft_text(body)
        col.addWidget(body)
        self.picks = []          # (MasterPickRow, hint label)
        if issue.picks:
            col.addSpacing(4)
            fm = self.fontMetrics()
            lw = max(fm.horizontalAdvance(s["label"]) for s in issue.picks) + 6
            tags = [s.get("tag") or "" for s in issue.picks]
            tw = (max(fm.horizontalAdvance(t) for t in tags) + 8) if any(tags) else 0
            for spec in issue.picks:
                pr = MasterPickRow(spec["key"], spec["label"], label_width=lw,
                                   tag=spec.get("tag") or "", tag_width=tw, parent=self)
                pr.badge.setWordWrap(True)
                hint = QLabel(self)
                hint.setWordWrap(True)
                hint.setContentsMargins(lw + 10, 0, 0, 2)
                soft_text(hint)
                col.addWidget(pr)
                col.addWidget(hint)
                self.picks.append((pr, hint))
                self._show_pick(pr, hint, spec)
                if on_pick is not None:
                    pr.picked.connect(lambda key, data: on_pick(self, key, data))
        lay.addLayout(col, 1)
        self.fix_btn = None
        if issue.fix:
            b = QPushButton(issue.fix_label, self)
            b.setAutoDefault(False)
            b.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
            style_action_button(b, "recommended")
            if issue.fix_detail:
                b.setToolTip(issue.fix_detail)
            b.clicked.connect(lambda _=False: on_fix(self))
            lay.addWidget(b, 0, Qt.AlignmentFlag.AlignVCenter)
            self.fix_btn = b

    def _paint(self, color: str):
        self.setStyleSheet("QFrame#PreRunRow { border: none; border-left: 4px solid %s; }" % color)

    def _show_pick(self, pr, hint, spec):
        kind = spec.get("kind") or (self.issue.data[0] if self.issue.data else "dark")
        pr.set_choices(auto_text=spec["auto_text"], masters=spec["masters"],
                       current=spec["current"], none_text=spec["none_text"],
                       browse_text=spec["browse_text"], empty_text=spec["empty_text"])
        pr.set_badge(spec.get("badge") or ())
        text = pick_hint(kind, spec)
        hint.setText(text)
        hint.setVisible(bool(text))

    def update_picks(self, specs: dict) -> bool:
        """Show each group's master list as it now stands (specs by row key).
        True when none of them is off any more."""
        ok = True
        for pr, hint in self.picks:
            spec = specs.get(pr.key)
            if spec is None:
                continue
            self._show_pick(pr, hint, spec)
            ok = ok and not spec.get("problems")
        return ok

    def mark_fixed(self):
        self._paint(ROLE_COLORS["recommended"][0])
        if self.fix_btn is not None:
            self.fix_btn.setText(_t("✓ Fixed"))
            self.fix_btn.setEnabled(False)

    def mark_open(self):
        self._paint(ROLE_COLORS.get(self.issue.role, ("#888888", ""))[0])


class PreRunDialog(QDialog):
    """The issues, one row each with its fix button, then Run / Cancel.
    review_only: opened from the Pipeline page; Close instead of Run.
    pick_master(issue, row key, choice): a master list in a mismatch row was
    used; store the pick and return every Lights row spec of that kind by key."""

    def __init__(self, parent: Optional[QWidget], issues: Iterable[Issue],
                 apply_fix: Callable[[Issue], bool], *, review_only: bool = False,
                 keep_checking: bool = True,
                 pick_master: Optional[Callable[[Issue, object, object], dict]] = None):
        super().__init__(parent)
        self.setWindowTitle(_t("Check Before Stacking") if review_only else _t("Before You Run"))
        self.setModal(True)
        self.issues = list(issues)
        self.fixed: set[str] = set()
        self.proceed = False
        self._apply_fix = apply_fix
        self._pick_master = pick_master
        self._review_only = review_only

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 12)
        root.setSpacing(10)
        intro = QLabel(
            _t("These may cost this stack quality. Fix them here, or leave them as "
               "they are.") if review_only else
            _t("These may cost this stack quality. Fix them here, or run anyway to "
               "stack as things are."), self)
        intro.setWordWrap(True)
        root.addWidget(intro)

        holder = QWidget(self)
        rows = QVBoxLayout(holder)
        rows.setContentsMargins(0, 0, 0, 0)
        rows.setSpacing(8)
        self.rows = []
        for iss in self.issues:
            r = _IssueRow(iss, self._fix, holder,
                          on_pick=self._picked if pick_master is not None else None)
            rows.addWidget(r)
            self.rows.append(r)
        rows.addStretch(1)
        if len(self.issues) > 4:
            sc = QScrollArea(self)
            sc.setWidgetResizable(True)
            sc.setFrameShape(QFrame.Shape.NoFrame)
            sc.setWidget(holder)
            sc.setMinimumHeight(360)
            root.addWidget(sc, 1)
        else:
            root.addWidget(holder, 1)

        bottom = QHBoxLayout()
        self.keep_cb = QCheckBox(_t("Show these warnings before each run"), self)
        self.keep_cb.setChecked(bool(keep_checking))
        self.keep_cb.setToolTip(_t(
            "Untick to start runs without this window. The Pipeline page still lists "
            "these warnings under Run Full Pipeline. Turn it back on in Stacking "
            "Settings > General."))
        bottom.addWidget(self.keep_cb)
        bottom.addStretch(1)
        if review_only:
            self.run_btn = None
            close = QPushButton(_t("Close"), self)
            close.setAutoDefault(False)
            close.clicked.connect(self.reject)
            bottom.addWidget(close)
        else:
            cancel = QPushButton(_t("Cancel"), self)
            cancel.setAutoDefault(False)
            cancel.clicked.connect(self.reject)
            bottom.addWidget(cancel)
            self.run_btn = QPushButton(self)
            self.run_btn.setAutoDefault(False)
            self.run_btn.clicked.connect(self._run)
            bottom.addWidget(self.run_btn)
            self._update_run_btn()
        root.addLayout(bottom)
        self.setMinimumWidth(780 if any(i.picks for i in self.issues) else 620)

    def open_issues(self) -> list[Issue]:
        return [i for i in self.issues if i.key not in self.fixed]

    def _fix(self, row: _IssueRow):
        try:
            ok = bool(self._apply_fix(row.issue))
        except Exception:
            ok = False
        if ok:
            self.fixed.add(row.issue.key)
            row.mark_fixed()
            self._update_run_btn()

    def _picked(self, row: _IssueRow, key, data):
        # Later, not inside the list's own signal: the pick refills that list
        # and "Add a master…" opens a file dialog.
        QTimer.singleShot(0, lambda: self._apply_pick(row, key, data))

    def _apply_pick(self, row: _IssueRow, key, data):
        try:
            specs = self._pick_master(row.issue, key, data) or {}
        except Exception:
            specs = {}
        if not specs:
            return
        try:
            if row.update_picks(specs):
                self.fixed.add(row.issue.key)
                row.mark_fixed()
            else:
                self.fixed.discard(row.issue.key)
                row.mark_open()
            self._update_run_btn()
        except RuntimeError:
            pass        # the window closed first

    def _update_run_btn(self):
        if self.run_btn is None:
            return
        left = self.open_issues()
        if not left:
            self.run_btn.setText(_t("Run"))
            style_action_button(self.run_btn, "recommended")
            self.run_btn.setToolTip("")
        else:
            role = "risky" if any(i.role == "risky" for i in left) else "advanced"
            self.run_btn.setText(_t("Run Anyway"))
            style_action_button(self.run_btn, role)
            self.run_btn.setToolTip(_t("Runs with the settings that are not fixed."))

    def _run(self):
        self.proceed = True
        self.accept()


def review_before_run(parent, issues, apply_fix, *, review_only=False, keep_checking=True,
                      pick_master=None):
    """Show the check. Returns (proceed, fixed keys, keep checking)."""
    dlg = PreRunDialog(parent, issues, apply_fix, review_only=review_only,
                       keep_checking=keep_checking, pick_master=pick_master)
    dlg.exec()
    result = (bool(dlg.proceed), set(dlg.fixed), bool(dlg.keep_cb.isChecked()))
    dlg.deleteLater()
    return result
