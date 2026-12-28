# src/setiastro/saspro/stacking_master_plan.py
# SetiAstro Suite Pro  ·  Franklin Marek  ·  www.setiastro.com
"""
How many master lights a Stacking Suite run makes, which frames go into each,
and why there is more than one.

The Image Integration list and Run Full Pipeline show this before a run
(stacking_plan_ui), so a run that would make one master per night is seen
before the hours of stacking, with the fix one click away. The plan follows
the run step by step:

  * extract_light_files_from_tree merges list rows whose filter and size match
    and whose exposures are within the Exposure Tolerance (merge_groups, which
    the run calls too). Rows of different Sets never merge.
  * register_images runs one Set after another
    (_partition_light_files_by_set): a group whose frames are in two Sets makes
    a master in each. Frames are put in a Set named for their target (OBJECT in
    the FITS header), so a target spelled differently on two nights is two
    Sets.
  * With the dual-band split on, each Set's frames are pooled by emission line
    (_split_dual_band_after_align): one master per line and exposure, and the
    frames it can't place make no master.
  * Star-Trail Mode makes one image of every frame and no masters.

Pure Python: no Qt and no file reads, so the rules can be tested on their own.
"""
from __future__ import annotations

import math
import os
import re
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Callable, Iterable, Optional

SET_DEFAULT = "Default"

# _split_dual_band_after_align's line per filter class.
_DUAL_LINES = {
    "DUAL_HA_OIII": ("Ha", "OIII"),
    "DUAL_SII_OIII": ("SII", "OIII"),
    "DUAL_SII_HB": ("SII", "Hb"),
}
_MONO_LINE = {"MONO_HA": "Ha", "MONO_SII": "SII", "MONO_OIII": "OIII", "MONO_HB": "Hb"}
_LINE_ORDER = ("Ha", "SII", "OIII", "Hb")


# ── The run's own grouping ───────────────────────────────────────────────────

def parse_group_key(key: str) -> dict:
    """Filter, exposure (s), gain and (width, height) of a group key such as
    "Ha - 300.0s (6224x4168)", the way the run's tolerance merge reads it.
    Parts it can't find are None (the filter is the whole key then)."""
    exp = gain = dims = None
    m = re.search(r'(\d+(?:\.\d+)?)s', key)
    if m:
        try:
            exp = float(m.group(1))
        except Exception:
            pass
    m = re.search(r'(\d+)g', key)
    if m:
        try:
            gain = int(m.group(1))
        except Exception:
            pass
    m = re.search(r'(\d+)x(\d+)', key)
    if m:
        dims = (int(m.group(1)), int(m.group(2)))
    parts = key.split(' - ')
    filt = parts[0].strip() if parts else key
    return {"filter": filt, "exp": exp, "gain": gain, "dims": dims}


def path_key(path: str) -> str:
    """One spelling per file, for dicts keyed by a frame's path."""
    return os.path.normcase(os.path.normpath(path))


def merge_groups(light_files: dict, set_of: Callable[[str], str], exp_tol, gain_tol,
                 members: Optional[dict] = None) -> dict:
    """extract_light_files_from_tree's tolerance merge: {group key: [paths]}
    with the groups that may be stacked together joined under the first one's
    key. Two groups join when they are in one Set (a group whose frames are in
    two Sets joins nothing), name one filter, have one size and expose within
    exp_tol seconds (+0.5 s for driver jitter) and gain_tol of each other.
    Nothing is merged when both tolerances are 0.

    members, when given, gets {merged key: [the keys joined under it]}."""
    if members is not None:
        members.clear()
        members.update({k: [k] for k in light_files})
    if not (exp_tol > 0 or gain_tol > 0):
        return dict(light_files)

    def _set_of_key(k: str) -> str:
        # A group's set = the unique set of all its frames; mixed => a
        # sentinel that never matches, so mixed groups never merge.
        s = {set_of(p) for p in light_files.get(k, [])}
        return next(iter(s)) if len(s) == 1 else "__mixed__"

    def _can_merge(a: str, b: str) -> bool:
        """True if two group keys are tolerance-compatible AND same set."""
        # Never merge across registration sets (mosaic panels / targets).
        if _set_of_key(a) != _set_of_key(b):
            return False
        pa = parse_group_key(a)
        pb = parse_group_key(b)
        # Different filter → never merge
        if pa["filter"] != pb["filter"]:
            return False
        # Different dimensions → never merge
        if pa["dims"] != pb["dims"] and pa["dims"] is not None and pb["dims"] is not None:
            return False
        # Exposure tolerance (+0.5s epsilon: sub-second EXPTIME jitter)
        if pa["exp"] is not None and pb["exp"] is not None:
            if abs(pa["exp"] - pb["exp"]) > exp_tol + 0.5:
                return False
        # Gain tolerance
        if pa["gain"] is not None and pb["gain"] is not None:
            if abs(pa["gain"] - pb["gain"]) > gain_tol:
                return False
        return True

    # Union-find merge
    keys = list(light_files.keys())
    parent = {k: k for k in keys}

    def _find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(x, y):
        rx, ry = _find(x), _find(y)
        if rx != ry:
            parent[ry] = rx

    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            if _can_merge(keys[i], keys[j]):
                _union(keys[i], keys[j])

    merged: dict = {}
    for k in keys:
        root = _find(k)
        if root not in merged:
            merged[root] = []
        merged[root].extend(light_files[k])
    if members is not None:
        members.clear()
        for k in keys:
            members.setdefault(_find(k), []).append(k)
    return merged


def set_run_order(set_names: Iterable[str]) -> list:
    """The order the run takes the Sets in (_partition_light_files_by_set):
    the Sets as created, "Default" first when it isn't among them."""
    order = list(dict.fromkeys(set_names))
    if SET_DEFAULT not in order:
        order = [SET_DEFAULT] + order
    return order


def tolerance_to_join(exposures: Iterable[float]) -> int:
    """Smallest whole-second Exposure Tolerance that stacks all these
    exposures as one group (the merge chains: each needs a neighbour within
    tolerance + 0.5 s)."""
    xs = sorted({float(e) for e in exposures if e is not None})
    if len(xs) < 2:
        return 0
    gap = max(b - a for a, b in zip(xs, xs[1:]))
    return max(0, int(math.ceil(gap - 0.5 - 1e-9)))


# ── The plan ─────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Frame:
    path: str
    group: str                    # its list row's key: "L - 300.0s (6248x4176)"
    set_name: str = SET_DEFAULT
    target: str = ""              # OBJECT in its header ("" = none)
    exp: Optional[float] = None   # seconds; the row key's when None
    colour: Optional[bool] = None # one-shot colour (only read with the split on)
    session: str = ""             # capture night / session, when known
    origin: str = "listed"        # listed | new (this run calibrates it) | earlier


@dataclass
class Master:
    number: int
    set_name: str
    key: str                      # the group key the run stacks it under
    filter: str                   # filter name, or the line with the split on
    size: str = ""
    line: str = ""                # emission line when the split makes it
    frames: list = field(default_factory=list)   # [Frame]
    groups: list = field(default_factory=list)   # list row keys that feed it

    @property
    def n(self) -> int:
        return len(self.frames)

    @property
    def seconds(self) -> float:
        return float(sum(_frame_exp(f) or 0.0 for f in self.frames))

    @property
    def exposures(self) -> list:
        return sorted({e for e in (_frame_exp(f) for f in self.frames) if e is not None})

    @property
    def sessions(self) -> list:
        return sorted({f.session for f in self.frames if f.session and f.session != SET_DEFAULT})

    @property
    def targets(self) -> list:
        return sorted({f.target for f in self.frames if f.target})


@dataclass(frozen=True)
class Reason:
    """Why the plan makes more than one master, or makes fewer than the frames
    suggest. kind: sets | filters | exposures | sizes | split | left_out |
    earlier | trail. fix names what the suite does for its button."""
    kind: str
    data: tuple = ()
    fix: str = ""
    fix_data: tuple = ()


@dataclass
class SetInfo:
    name: str
    frames: int
    targets: dict                 # {OBJECT name: frames}; "" = frames with none
    filters: tuple                # filters (or lines) it makes masters of
    by_target: bool               # the Set is named for its frames' target


@dataclass
class Plan:
    masters: list
    sets: list                    # [SetInfo] in run order
    reasons: list                 # [Reason]
    n_frames: int
    star_trail: bool = False
    split: bool = False
    left_out: list = field(default_factory=list)   # [(filter, frames)] the split drops

    @property
    def count(self) -> int:
        return 0 if self.star_trail else len(self.masters)

    def numbers_by_path(self) -> dict:
        """{frame path: (master numbers it goes into)}."""
        out: dict = {}
        for m in self.masters:
            for f in m.frames:
                out.setdefault(f.path, []).append(m.number)
        return {p: tuple(v) for p, v in out.items()}

    def reason(self, kind: str) -> Optional[Reason]:
        return next((r for r in self.reasons if r.kind == kind), None)


def _frame_exp(f: Frame) -> Optional[float]:
    return f.exp if f.exp is not None else parse_group_key(f.group)["exp"]


def _dims_text(dims) -> str:
    return f"{dims[0]}x{dims[1]}" if dims else ""


def _lines_of(f: Frame, cls: str) -> tuple:
    """Lines the split makes of one frame (none when it can't place it)."""
    colour = f.colour
    if colour is None:                      # header not read: judge by the class
        colour = cls in _DUAL_LINES
    if colour:
        return _DUAL_LINES.get(cls, ())
    line = _MONO_LINE.get(cls)
    return (line,) if line else ()


def _split_set(groups: dict, by_path: dict, classify: Callable[[str], str], exp_tol) -> tuple:
    """One Set's {line key: [Frame]} as the split pools them, and the
    [(filter, frames)] it leaves out."""
    bands = OrderedDict((b, []) for b in _LINE_ORDER)
    left: dict = {}
    for _root, paths in groups.items():
        for p in paths:
            f = by_path[p]
            filt = parse_group_key(f.group)["filter"]
            lines = _lines_of(f, classify(filt))
            if not lines:
                left[filt] = left.get(filt, 0) + 1
            for line in lines:
                bands[line].append(f)
    out: "OrderedDict[str, list]" = OrderedDict()
    for line, frames in bands.items():
        for f in frames:
            exp = _frame_exp(f) or 0.0
            key = None
            for k in out:
                pk = parse_group_key(k)
                if pk["filter"] == line and pk["exp"] is not None \
                        and abs(exp - pk["exp"]) <= float(exp_tol) + 0.5:
                    key = k
                    break
            if key is None:
                key = f"{line} - {exp:.1f}s"
            out.setdefault(key, []).append(f)
    return out, list(left.items())


def build_plan(frames: Iterable[Frame], *, exp_tol=0, gain_tol=10, set_order=(),
               split: bool = False, classify: Optional[Callable[[str], str]] = None,
               star_trail: bool = False) -> Plan:
    """The masters a run over these frames makes, in the order it makes them.

    frames: one per frame, in list order (a path listed twice counts once).
    set_order: the Sets as the suite created them (reg_sets order).
    classify: the split's filter class for a filter name; needed with split.
    """
    by_path: "OrderedDict[str, Frame]" = OrderedDict()
    for f in frames:
        if f.path and f.path not in by_path:
            by_path[f.path] = f
    n_frames = len(by_path)

    # The run reads the list into {row key: paths}; rows of one key join.
    light_files: "OrderedDict[str, list]" = OrderedDict()
    for f in by_path.values():
        light_files.setdefault(f.group, []).append(f.path)
    members: dict = {}
    merged = merge_groups(light_files, lambda p: by_path[p].set_name, exp_tol, gain_tol,
                          members=members)

    buckets: "OrderedDict[str, OrderedDict]" = OrderedDict(
        (s, OrderedDict()) for s in set_run_order(set_order))
    for root, paths in merged.items():
        for p in paths:
            buckets.setdefault(by_path[p].set_name, OrderedDict()).setdefault(root, []).append(p)

    masters: list = []
    left_total: dict = {}
    for set_name, groups in buckets.items():
        if not groups:
            continue
        if split and classify is not None:
            lines, left = _split_set(groups, by_path, classify, exp_tol)
            for filt, n in left:
                left_total[filt] = left_total.get(filt, 0) + n
            for key, fl in lines.items():
                line = parse_group_key(key)["filter"]
                rows = list(dict.fromkeys(f.group for f in fl))
                masters.append(Master(len(masters) + 1, set_name, key, line,
                                      size=_dims_text(parse_group_key(fl[0].group)["dims"]),
                                      line=line, frames=list(fl), groups=rows))
        else:
            for root, paths in groups.items():
                pk = parse_group_key(root)
                fl = [by_path[p] for p in paths]
                rows = [k for k in members.get(root, [root])
                        if any(f.group == k for f in fl)]
                masters.append(Master(len(masters) + 1, set_name, root, pk["filter"],
                                      size=_dims_text(pk["dims"]), frames=fl, groups=rows))

    sets = []
    for set_name in buckets:
        fl = [f for f in by_path.values() if f.set_name == set_name]
        if not fl:
            continue
        targets: dict = {}
        for f in fl:
            targets[f.target] = targets.get(f.target, 0) + 1
        named = [t for t in targets if t]
        sets.append(SetInfo(
            name=set_name, frames=len(fl), targets=targets,
            filters=tuple(dict.fromkeys(m.filter for m in masters if m.set_name == set_name)),
            by_target=bool(named) and set_name in named))

    plan = Plan(masters=masters, sets=sets, reasons=[], n_frames=n_frames,
                star_trail=bool(star_trail), split=bool(split and classify is not None),
                left_out=sorted(left_total.items()))
    plan.reasons = _reasons(plan, by_path, exp_tol)
    return plan


def _reasons(plan: Plan, by_path: dict, exp_tol) -> list:
    out: list = []
    if plan.star_trail:
        if plan.n_frames:
            out.append(Reason("trail", (plan.n_frames,), fix="trail_off"))
        return out

    earlier = [f for f in by_path.values() if f.origin == "earlier"]
    if earlier:
        out.append(Reason("earlier", (len(earlier),), fix="leave_out_earlier",
                          fix_data=tuple(f.path for f in earlier)))

    if len(plan.sets) > 1:
        # Filters made in more than one Set: what the Sets cost in masters.
        seen: dict = {}
        for s in plan.sets:
            for filt in s.filters:
                seen.setdefault(filt, []).append(s.name)
        shared = tuple((filt, len(names)) for filt, names in seen.items() if len(names) > 1)
        out.append(Reason("sets", (tuple(plan.sets), shared), fix="merge_sets",
                          fix_data=tuple(s.name for s in plan.sets)))

    if plan.split:
        lines = tuple(dict.fromkeys(m.line for m in plan.masters))
        out.append(Reason("split", (lines,), fix="split_off"))
        if plan.left_out:
            out.append(Reason("left_out", tuple(plan.left_out)))
    else:
        # One filter, one Set, several masters: exposures or sizes apart.
        by_filter: dict = {}
        for m in plan.masters:
            by_filter.setdefault((m.set_name, m.filter), []).append(m)
        exp_rows, size_rows = [], []
        for (set_name, filt), ms in by_filter.items():
            if len(ms) < 2:
                continue
            by_size: dict = {}
            for m in ms:
                by_size.setdefault(m.size, []).append(m)
            if len(by_size) > 1:
                size_rows.append((set_name, filt, tuple(by_size)))
            for size, same in by_size.items():
                exps = sorted({parse_group_key(m.key)["exp"] for m in same} - {None})
                if len(same) > 1 and len(exps) > 1:
                    exp_rows.append((set_name, filt, size, tuple(exps), tolerance_to_join(exps)))
        if exp_rows:
            need = max(r[4] for r in exp_rows)
            fixable = need > int(exp_tol) and need <= 900
            out.append(Reason("exposures", tuple(exp_rows),
                              fix="exposure_tol" if fixable else "",
                              fix_data=(need,) if fixable else ()))
        if size_rows:
            out.append(Reason("sizes", tuple(size_rows)))

    filters = tuple(dict.fromkeys(m.filter for m in plan.masters))
    if len(filters) > 1:
        out.append(Reason("filters", (filters,)))
    return out
