# src/setiastro/saspro/mosaic_cli.py
# SetiAstro Suite Pro  ·  Franklin Marek  ·  www.setiastro.com
"""
setiastrosuitepro mosaic: Mosaic Master's Build from the command line.

It is the window's own build, not a second engine: a Mosaic Master is made
with no window on screen, the panels go in as + Files / + Folder adds them,
and its Build runs: plate solving whatever is not solved yet, the crop, SRGC,
placement, brightness matching, the seam blend, one mosaic per filter (all
on one canvas) and the Gaia solve of the finished mosaic. --robotic is the
Robotic Mosaic card (Seestar and other smart-telescope frames): every frame
is plate-solved, placed by its own solution, and the frames are averaged.

Settings: a copy of the user's own settings, made for the run and deleted
after it, so nothing the run does is written back. The flags and --set
KEY=VALUE change the copy only. A saved Astrometry.net key is read where it
is saved and never copied.

Questions: where the window would stop and ask, the command takes the answer
the window recommends and prints it ("Mixed Panel Scales" recommends
stopping, so the run stops). What can't be done from here (open the Gaia
Library, type an API key) is declined, and a failed fetch is tried again
once. --strict stops at the first question instead.

Human-readable output goes to stderr; with --json the summary is the only
thing on stdout. Exit codes: 0 the mosaic(s) were written, 1 the build
failed or was stopped, 2 a usage or file error, 3 --strict stopped at a
question.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import time

from setiastro.saspro.stacking_suite_cli import (
    _SECRET_RE, _Out, _Prompts, _SettingsCopy, _StdoutHold, _offscreen, _one_line,
    _parse_value, _pump, _quiet_qt)

PROG = "setiastrosuitepro mosaic"

_BRIGHTNESS = ("off", "standard", "advanced")
# Mosaic Master's own setting values (the English keys it saves and tests).
_PLACEMENT = {"exact": "Exact — SIP-aware remap (recommended)",
              "fast": "Fast — Homography (Global H)"}
_REFINE = {"affine": "Affine Transform", "off": "off",
           "partial-affine": "Partial Affine Transform",
           "homography": "Homography Transform",
           "polynomial": "Polynomial Warp Based Transform"}
_FORMATS = ("fits", "xisf", "tif")
_DEPTHS = {"16": "16-bit", "32u": "32-bit unsigned", "32f": "32-bit floating point"}
_FILE_EXTS = (".fit", ".fits", ".fts", ".xisf", ".tif", ".tiff")
# What + Folder… adds from a folder.
_FOLDER_EXTS = (".fit", ".fits", ".fts", ".fz", ".xisf", ".tif", ".tiff")
# What a run with no one at the window needs, whatever the user's settings say.
_RUN_KEYS = {"mosaic/watch_build": False, "plate_solver/watch_solve": False}
# This command's own output names, left out when a folder of panels is also -o.
_OWN_OUTPUT = re.compile(r"^Mosaic(_[^.]*)?\.(fit|fits|fts|xisf|tif|tiff)$", re.I)

EPILOG = """\
examples:
  A folder of panels (plate-solved or not), one mosaic per filter:
    setiastrosuitepro mosaic -i ./panels -o ./mosaic

  Named panels, the mosaic as one file:
    setiastrosuitepro mosaic -i p1.fit p2.fit p3.fit p4.fit -o M31_mosaic.fit

  Seestar or other smart-telescope frames (the sub folder):
    setiastrosuitepro mosaic --robotic -i ./seestar/lights -o ./mosaic

  Advanced brightness match, polynomial star refine, and survey gradient
  correction against the NSNS SHO survey:
    setiastrosuitepro mosaic -i ./panels -o ./mosaic --brightness advanced \\
        --star-refine polynomial --srgc --srgc-survey "NSNS SHO"

  The panels, their filters and plate solutions, without building:
    setiastrosuitepro mosaic -i ./panels --list

settings:
  The run starts from a copy of your own settings (what Mosaic Master shows
  when it opens), then applies the flags, then --set. The copy is deleted
  after the run: your settings are not changed. Star refine follows the
  window's own rule unless --star-refine is given: Off when most panels carry
  SIP distortion, else Affine. "Watch it build" and the solver's "Watch it
  solve" window are always off.

questions:
  Where the window would stop and ask, the command takes the answer it
  recommends and prints the question and the answer (lines starting ->):
  a panel with a broken plate solution is solved again; panels that all
  report one sky position are all solved again; a survey reference that
  can't be fetched is tried once more, then the mosaic is built without SRGC;
  panels that are not all linear (or all stretched alike) stop the run.
  Opening the Gaia Library and typing an Astrometry.net key can't be done
  from here, so those are declined. --strict stops at the first question
  instead (exit code 3).

output:
  One file per mosaic, Mosaic_<filter>.fit (Mosaic.fit when the panels have
  no filter), 32-bit float unless --bit-depth says otherwise. Each carries the
  mosaic's plate solution and its FILTER card. Nothing is overwritten without
  --overwrite (NAME_2, NAME_3 ... instead).

exit codes: 0 = the mosaic(s) were written, 1 = the build failed or was
stopped (Ctrl+C), 2 = usage or file error, 3 = --strict stopped at a question.
"""


def build_parser() -> argparse.ArgumentParser:
    from setiastro.saspro.ops.tool_cli import ROW_ORDERS, ROW_ORDER_HELP
    ap = argparse.ArgumentParser(
        prog=PROG,
        description=("Mosaic Master's Build from the command line: plate-solve, place, "
                     "brightness-match and blend panels into one mosaic per filter, or "
                     "stack a smart telescope's frames into one (--robotic), with your "
                     "Mosaic Master settings."),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=EPILOG)
    g = ap.add_argument_group("panels")
    g.add_argument("-i", "--input", nargs="+", action="extend", required=True, metavar="PATH",
                   help="Panel files, and folders of them (the image files directly in each "
                        "folder, as + Folder… adds them). A panel without a plate solution is "
                        "solved when the build starts. With --robotic: the frames.")
    g.add_argument("--robotic", "--seestar", action="store_true",
                   help="Robotic Mosaic: many short frames from a Seestar or other smart "
                        "telescope. Every frame is plate-solved against your Gaia catalogue "
                        "(solutions are cached), placed by its own solution, and the frames "
                        "are averaged. Default: Traditional Panels.")
    g.add_argument("--resolve-all", action="store_true",
                   help="Plate-solve every panel again, ignoring the solutions they carry "
                        "(the window's Re-solve every panel).")
    o = ap.add_argument_group("output")
    o.add_argument("-o", "--output", metavar="PATH",
                   help="A folder (created if needed) for one file per mosaic, or a file name "
                        "(.fit, .fits, .xisf, .tif); with several filters the filter is added "
                        "to that name.")
    o.add_argument("--format", choices=_FORMATS,
                   help="File format in an output folder. Default: fits.")
    o.add_argument("--bit-depth", choices=list(_DEPTHS), metavar="DEPTH",
                   help="16, 32u or 32f. Default: 32f (32-bit float).")
    o.add_argument("--row-order", choices=list(ROW_ORDERS), default="source", metavar="ORDER",
                   help=ROW_ORDER_HELP)
    o.add_argument("--overwrite", action="store_true",
                   help="Replace files that already exist (default: write NAME_2, NAME_3, ...).")
    s = ap.add_argument_group("settings (this run only)")
    s.add_argument("--brightness", choices=_BRIGHTNESS,
                   help="Brightness match: off, standard, or advanced (all overlaps at once).")
    s.add_argument("--placement", choices=list(_PLACEMENT),
                   help="exact (SIP-aware remap) or fast (one homography per panel).")
    s.add_argument("--star-refine", choices=list(_REFINE), metavar="MODE",
                   help="Star refinement after WCS placement: " + ", ".join(_REFINE) + ". "
                        "Default: the window's rule (off when most panels carry SIP).")
    s.add_argument("--seam-sharpness", type=float, metavar="X",
                   help="Seam blend sharpness, 1.0 (soft) to 6.0 (sharp).")
    c = s.add_mutually_exclusive_group()
    c.add_argument("--crop", type=int, nargs=4, metavar=("LEFT", "RIGHT", "TOP", "BOTTOM"),
                   help="Crop every panel by these many pixels before it is placed.")
    c.add_argument("--no-crop", action="store_true", help="Don't crop the panels.")
    s.add_argument("--srgc", action=argparse.BooleanOptionalAction, default=None,
                   help="Survey gradient correction on every panel (or frame) after it is "
                        "plate-solved. Needs a network connection; much slower.")
    s.add_argument("--srgc-survey", metavar="NAME",
                   help="The survey SRGC fetches its reference from: a name as the window "
                        "lists it, or the start of one, e.g. \"NSNS SHO\" or \"SHASSA\".")
    s.add_argument("--solve-final", action=argparse.BooleanOptionalAction, default=None,
                   help="Plate-solve the finished mosaic against your Gaia catalogue (or not).")
    s.add_argument("--reject", action=argparse.BooleanOptionalAction, default=None,
                   help="--robotic: reject satellites and other outliers while averaging "
                        "(or not).")
    s.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="Any other Mosaic Master setting by its key (mosaic/ may be left "
                        "off), e.g. --set star_target=400. May be given more than once.")
    r = ap.add_argument_group("run")
    r.add_argument("--strict", action="store_true",
                   help="Stop at the first question Mosaic Master asks instead of answering it.")
    r.add_argument("--list", action="store_true",
                   help="List the panels (size, filter, plate solution) and the mosaics they "
                        "make, then stop. Nothing is built or written; -o is not needed.")
    r.add_argument("--json", action="store_true",
                   help="Print a machine-readable result on stdout (implies --quiet).")
    r.add_argument("-q", "--quiet", action="store_true", help="Only report errors.")
    r.add_argument("--verbose", action="store_true",
                   help="Also show Mosaic Master's debug lines and Qt's messages, on stderr.")
    return ap


# ── progress lines ───────────────────────────────────────────────────────────

class _Progress:
    """Mosaic Master's status and progress texts as lines: a new step at
    once, the same step's counter at most every 5 s."""

    def __init__(self, out: _Out):
        self.out = out
        self.last = ""
        self.last_stem = ""
        self.t = 0.0

    def show(self, text) -> None:
        t = " ".join(str(text or "").split())
        if not t or t == self.last:
            return
        stem = re.sub(r"\d+", "#", t)
        now = time.monotonic()
        if stem == self.last_stem and now - self.t < 5.0:
            return
        self.last, self.last_stem, self.t = t, stem, now
        self.out.say(t)


# ── questions with no one to answer them ─────────────────────────────────────

# Actions only a person at the window can carry out.
_CANT = {"gaia": "opening the Gaia Library", "key": "typing an Astrometry.net key"}


class _MosaicPrompts(_Prompts):
    """The Stacking Suite command's patches (message boxes, dialogs, file
    pickers), with Mosaic Master's own answers to ask_action."""

    def __init__(self, out: _Out, strict: bool, progress: _Progress):
        super().__init__(out, strict)
        self.progress = progress
        self._tries: dict = {}

    def _choose(self, title, text, actions, cancel_label):
        # One retry per kind of failure (the title and the first line; the
        # error text after it can differ from try to try), five in all.
        key = (str(title), str(text).strip().splitlines()[0] if str(text).strip() else "")
        tries = self._tries.get(key, 0)
        if sum(self._tries.values()) >= 5:
            tries = max(tries, 1)
        usable = [a for a in actions if a.key not in _CANT
                  and not (a.key == "retry" and tries >= 1)]
        pick = next((a for a in usable if getattr(a, "role", "") == "recommended"), None)
        if pick is None and tries >= 1:
            # tried again once already: the next way on ("Build Without SRGC")
            pick = next((a for a in usable if getattr(a, "role", "") not in ("risky", "advanced")),
                        None)
        if pick is None:
            cant = [_CANT[a.key] for a in actions if a.key in _CANT]
            why = f" ({' and '.join(cant)} can't be done from the command line)" if cant else ""
            self._answer(title, text, str(cancel_label or "cancel") + why)
            return None
        if pick.key == "retry":
            self._tries[key] = tries + 1
        self._answer(title, text, str(pick.label))
        if pick.run is not None:
            pick.run()
        return pick.key

    def _strict_stop(self, title, text) -> None:
        if self.stopped_at is None:
            self.stopped_at = {"title": _one_line(title, 120), "question": _one_line(text)}
            self.out.error(f"--strict: Mosaic Master asked \"{_one_line(title, 120)}\": "
                           f"{_one_line(text, 400)}")
        self._cancel_run()

    def _cancel_run(self) -> None:
        dlg = self.dlg
        if dlg is None:
            return
        try:
            dlg._solve_cancel_event().set()
        except Exception:
            pass
        try:
            dlg.cancel_build()
        except Exception:
            pass
        try:
            from PyQt6.QtWidgets import QProgressDialog
            for p in dlg.findChildren(QProgressDialog):
                p.cancel()
        except Exception:
            pass

    def install(self, MM) -> None:
        super().install(MM)
        from PyQt6.QtWidgets import QProgressDialog
        orig = QProgressDialog.__dict__.get("setLabelText")
        base = QProgressDialog.setLabelText
        P = self

        def setLabelText(dlg, text):
            P.progress.show(text)
            return base(dlg, text)

        self._installed.append((QProgressDialog, "setLabelText", orig))
        QProgressDialog.setLabelText = setLabelText


# ── panels in, mosaics out ───────────────────────────────────────────────────

def _expand(paths, out_dir: str) -> list:
    """The image files under `paths`, each once. A folder gives the image
    files directly in it, as + Folder… adds them; in the output folder this
    command's own earlier mosaics are left out."""
    from setiastro.saspro.file_utils import is_appledouble
    out_key = os.path.normcase(os.path.normpath(out_dir)) if out_dir else None
    res, seen = [], set()
    for p in paths:
        p = os.path.abspath(os.path.expanduser(p))
        if os.path.isdir(p):
            own = os.path.normcase(os.path.normpath(p)) == out_key
            cand = [os.path.join(p, n) for n in sorted(os.listdir(p))
                    if n.lower().endswith(_FOLDER_EXTS) and not is_appledouble(n)
                    and not (own and _OWN_OUTPUT.match(n))
                    and os.path.isfile(os.path.join(p, n))]
        else:
            cand = [p]
        for c in cand:
            k = os.path.normcase(os.path.normpath(c))
            if k not in seen:
                seen.add(k)
                res.append(c)
    return res


def _output_plan(args):
    """(folder, ext, single_file): -o is a file when its extension is a format."""
    o = os.path.normpath(os.path.expanduser(args.output))
    ext = os.path.splitext(o)[1].lower()
    if ext in _FILE_EXTS:
        if args.format:
            raise ValueError("--format is for an output folder; -o names a file")
        return os.path.dirname(os.path.abspath(o)), ext, os.path.abspath(o)
    if os.path.isfile(o):
        raise ValueError(f"-o is an existing file without an image extension: {o}")
    return os.path.abspath(o), "." + (args.format or "fits").replace("fits", "fit"), None


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9.+-]+", "_", str(name or "")).strip("_.")


def _out_path(plan, name: str, n_results: int) -> str:
    folder, ext, single = plan
    tag = _safe(name)
    if single:
        if n_results == 1:
            return single
        base, e = os.path.splitext(single)
        return f"{base}_{tag or 'nofilter'}{e}"
    return os.path.join(folder, f"Mosaic_{tag}{ext}" if tag else f"Mosaic{ext}")


def _save(img, meta, path: str, bit_depth, row_order: str) -> str:
    """File > Save As's own writer, with the metadata Push to New View gives."""
    from setiastro.saspro.process_cli import _document_class, _save_document
    m = dict(meta)
    m.setdefault("bit_depth", "32-bit floating point")
    doc = _document_class()(img, m)
    ro = row_order if row_order in ("top-down", "bottom-up") else None
    return _save_document(doc, path, bit_depth, ro)


def _match_survey(text: str) -> str:
    from setiastro.saspro.survey_gradient import SURVEYS
    names = list(SURVEYS)
    t = " ".join(str(text).split()).casefold()
    for test in (lambda n: n.casefold() == t, lambda n: n.casefold().startswith(t),
                 lambda n: t in n.casefold()):
        hits = [n for n in names if test(n)]
        if len(hits) == 1:
            return hits[0]
        if len(hits) > 1:
            raise ValueError(f"--srgc-survey {text!r} fits {len(hits)} surveys: "
                             + "; ".join(hits) + ". Give more of the name.")
    raise ValueError(f"no SRGC survey is called {text!r}. The surveys: " + "; ".join(names))


def _quiet_astropy(verbose: bool) -> None:
    """astropy's header warnings (a comment too long for its card, a
    non-standard WCS keyword fixed) only with --verbose: a panel's header
    gives dozens of them."""
    if verbose:
        return
    import logging
    import warnings
    try:
        from astropy.io.fits.verify import VerifyWarning
        from astropy.wcs import FITSFixedWarning
        warnings.simplefilter("ignore", VerifyWarning)
        warnings.simplefilter("ignore", FITSFixedWarning)
    except Exception:
        pass
    logging.getLogger("astropy").setLevel(logging.ERROR)


def _real_astrometry_key() -> str:
    """The saved Astrometry.net key, read from the real settings and kept in
    memory for this run only."""
    try:
        from PyQt6.QtCore import QSettings
        from setiastro.saspro import settings_sandbox as SB
        real = SB._store(QSettings.Format.NativeFormat)
        for k in ("api/astrometry_key", "astrometry_api_key"):
            v = real.value(k, "")
            if isinstance(v, str) and v.strip():
                return v.strip()
    except Exception:
        pass
    return ""


def _apply_settings(store, args, out: _Out) -> list:
    """Layer the run's settings onto the copy. Returns [(key, value)] of what
    the options set, for the summary."""
    changed = []
    args.refine_given = bool(args.star_refine)

    def put(key, val, shown=None):
        store.setValue(key, val)
        changed.append((key, val if shown is None else shown))

    if args.brightness:
        put("mosaic/brightness", args.brightness)
    if args.placement:
        put("mosaic/reproject_mode", _PLACEMENT[args.placement], args.placement)
    if args.star_refine:
        put("mosaic/star_refine", _REFINE[args.star_refine], args.star_refine)
    if args.seam_sharpness is not None:
        put("mosaic/blend_sharp", float(args.seam_sharpness))
    if args.crop is not None:
        put("mosaic/crop_each", True)
        for side, v in zip(("left", "right", "top", "bottom"), args.crop):
            put(f"mosaic/crop_{side}", int(v))
    elif args.no_crop:
        put("mosaic/crop_each", False)
    if args.srgc is not None:
        put("mosaic/srgc_each", bool(args.srgc))
    if args.srgc_survey:
        put("mosaic/srgc_survey", _match_survey(args.srgc_survey))
    if args.solve_final is not None:
        put("mosaic/gaia_solve_final", bool(args.solve_final))
    if args.reject is not None:
        put("mosaic/seestar_reject", bool(args.reject))
    for item in args.set:
        key, sep, val = item.partition("=")
        key = key.strip()
        if not sep or not key:
            raise ValueError(f"--set wants KEY=VALUE, not {item!r}")
        if "/" not in key:
            key = "mosaic/" + key
        if _SECRET_RE.search(key):
            raise ValueError(f"--set cannot change {key}")
        if key in _RUN_KEYS or key == "mosaic/panel_source":
            out.say(f"Note: {key} is fixed for a command line run; --set ignored.")
            continue
        if key == "mosaic/star_refine":
            args.refine_given = True
        put(key, _parse_value(val.strip()))

    if args.robotic:
        for flag, name in ((args.brightness, "--brightness"), (args.placement, "--placement"),
                           (args.star_refine, "--star-refine"),
                           (args.seam_sharpness, "--seam-sharpness")):
            if flag is not None:
                out.say(f"Note: {name} is for Traditional Panels; --robotic averages the "
                        "frames, each placed by its own plate solution.")
    elif args.reject is not None:
        out.say("Note: --reject is for --robotic frames; panels are blended, not averaged.")

    store.setValue("mosaic/panel_source", "seestar" if args.robotic else "generic")
    for k, v in _RUN_KEYS.items():
        store.setValue(k, v)
    store.sync()
    return changed


def _panel_rows(dlg, MM) -> list:
    rows = []
    for it in dlg.loaded_images:
        shape = it.get("shape") or (getattr(it.get("image"), "shape", None) or (0, 0))[:2]
        w = it.get("wcs")
        if w is not None:
            state = "cached" if it.get("solve_state") == "cached" else "in its header"
        elif it.get("solve_state") == "failed":
            state = "failed before: " + _one_line(it.get("solve_error", ""), 120)
        else:
            state = "none (solved when building)"
        try:
            sip = bool(w is not None and dlg._wcs_has_sip(w))
        except Exception:
            sip = False
        rows.append({"file": it.get("path", ""), "width": int(shape[1]) if len(shape) > 1 else 0,
                     "height": int(shape[0]) if shape else 0,
                     "filter": MM.panel_filter_name(it) or "",
                     "plate_solution": state, "sip": sip})
    return rows


def _groups(dlg) -> list:
    if dlg._opt_seestar():
        return [{"filter": "", "panels": len(dlg.loaded_images)}]
    return [{"filter": gname or "", "panels": len(items)}
            for _k, gname, items in dlg._filter_groups(dlg.loaded_images)]


def _print_list(rows, groups, robotic: bool, to) -> None:
    kind = "frames" if robotic else "panels"
    print(f"{len(rows)} {kind}:", file=to)
    shown = rows if not robotic or len(rows) <= 20 else rows[:20]
    for r in shown:
        sip = ", SIP" if r["sip"] else ""
        filt = r["filter"] or "no filter"
        print(f"  {os.path.basename(r['file'])}  {r['width']}x{r['height']}  {filt}  "
              f"plate solution: {r['plate_solution']}{sip}", file=to)
    if len(shown) < len(rows):
        n_sol = sum(1 for r in rows if not r["plate_solution"].startswith(("none", "failed")))
        print(f"  ... and {len(rows) - len(shown)} more ({n_sol} of all {len(rows)} solved "
              f"already)", file=to)
    if robotic:
        print("Makes one mosaic: every frame plate-solved, placed by its own solution, "
              "averaged.", file=to)
    else:
        print("Makes " + ("one mosaic" if len(groups) == 1 else
                          f"{len(groups)} mosaics, one per filter, on one canvas") + ":", file=to)
        for g in groups:
            print(f"  {g['filter'] or 'no filter'}: {g['panels']} panel(s)", file=to)


def _results(dlg) -> list:
    """[(filter name, image, metadata, panels)] of the finished build."""
    res = []
    if dlg._opt_seestar():
        if dlg.final_mosaic is None:
            return res
        fin = dlg.finalize_mosaic()
        if fin is not None:
            n = 0
            try:
                n = int((dlg.wcs_metadata or {}).get("NCOMBINE", 0) or 0)
            except Exception:
                pass
            res.append(("", fin[0], fin[1], n))
        return res
    for k, r in enumerate(getattr(dlg, "_mosaic_results", None) or []):
        dlg._use_result(k)
        fin = dlg.finalize_mosaic()
        if fin is not None:
            res.append((r.get("name") or "", fin[0], fin[1], int(r.get("n_panels") or 0)))
    return res


# ── main ─────────────────────────────────────────────────────────────────────

def main(argv: list[str] | None = None) -> int:
    from setiastro.saspro.process_cli import _tolerant_streams
    _tolerant_streams()
    args = build_parser().parse_args(argv)
    quiet = bool(args.quiet or args.json)
    out = _Out(quiet)
    t_run = time.perf_counter()

    for p in args.input:
        if not os.path.exists(p):
            out.error(f"does not exist: {p}")
            return 2
    if not args.output and not args.list:
        out.error("-o / --output (a folder or a file name) is needed, or --list")
        return 2
    plan = None
    if args.output:
        try:
            plan = _output_plan(args)
        except ValueError as e:
            out.error(str(e))
            return 2
    if args.seam_sharpness is not None and not 1.0 <= args.seam_sharpness <= 6.0:
        out.error("--seam-sharpness runs from 1.0 to 6.0")
        return 2
    if args.crop is not None and any(v < 0 for v in args.crop):
        out.error("--crop margins are pixels, 0 or more")
        return 2

    _offscreen()
    copy = _SettingsCopy(prefix="saspro-mosaic-")
    held = _StdoutHold(bool(args.verbose))
    progress = _Progress(out)
    prompts = _MosaicPrompts(out, bool(args.strict), progress)
    try:
        from setiastro.saspro.plate_solve_cli import _ensure_qapp
        api_key = _real_astrometry_key()
        copy.enter()
        _ensure_qapp()
        _quiet_qt(bool(args.verbose))
        _quiet_astropy(bool(args.verbose))
        held.hold()
        return _run(args, copy, plan, out, prompts, progress, held, t_run, api_key)
    finally:
        held.release()
        prompts.uninstall()
        copy.leave()


def _run(args, copy, plan, out: _Out, prompts: _MosaicPrompts, progress: _Progress,
         held: _StdoutHold, t_run: float, api_key: str) -> int:
    try:
        changed = _apply_settings(copy.store(), args, out)
    except ValueError as e:
        out.error(str(e))
        return 2

    from setiastro.saspro import mosaic_master as MM

    # A Python error in one of Mosaic Master's slots: printed, the run goes on
    # as it would in the window (PyQt would otherwise abort the process).
    def _hook(etype, value, tb):
        import traceback
        prompts.errors.append({"level": "error", "title": type(value).__name__,
                               "text": _one_line(value, 600)})
        print("".join(traceback.format_exception(etype, value, tb)), file=sys.stderr, flush=True)

    old_hook = sys.excepthook
    sys.excepthook = _hook
    prompts.install(MM)
    dlg = None
    robotic = bool(args.robotic)
    try:
        files = _expand(args.input, plan[0] if plan and not plan[2] else "")
        if not files:
            out.error("no image files in " + ", ".join(args.input))
            return 2
        if not out.quiet:
            print(f"Mosaic Master ({'Robotic Mosaic' if robotic else 'Traditional Panels'}): "
                  + (f"output {plan[2] or plan[0]}" if plan else "--list (nothing is written)"),
                  file=sys.stderr, flush=True)
            for k, v in changed:
                out.say(f"setting for this run: {k} = {v}")

        dlg = MM.MosaicMasterDialog(settings=copy.store(), parent=None)
        prompts.dlg = dlg
        dlg._set_source_mode("seestar" if robotic else "generic")
        if args.resolve_all:
            dlg.forceBlindCheckBox.setChecked(True)
        if args.refine_given:
            dlg._starrefine_user_touched = True      # as if picked in the window
        dlg._get_astrometry_api_key = lambda: api_key
        label_set = dlg.status_label.setText

        def _status(text):
            progress.show(text)
            return label_set(text)

        dlg.status_label.setText = _status

        out.say(f"Reading {len(files)} {'frame' if robotic else 'panel'} file(s)…")
        dlg._add_paths(files)
        _pump(0.1)
        loaded = {os.path.normcase(os.path.abspath(str(it.get("path", ""))))
                  for it in dlg.loaded_images}
        unreadable = [f for f in files if os.path.normcase(os.path.abspath(f)) not in loaded]
        for f in unreadable[:8]:
            prompts.notice("warning", "Not read", f"{f} (not an image Mosaic Master can read)")
        if len(unreadable) > 8:
            prompts.notice("warning", "Not read", f"... and {len(unreadable) - 8} more")
        if not dlg.loaded_images:
            out.error("none of the files could be read")
            if args.json:
                held.release()
                json.dump({"ok": False, "error": "none of the files could be read"},
                          sys.stdout, indent=2)
                sys.stdout.write("\n")
            return 2

        rows = _panel_rows(dlg, MM)
        groups = _groups(dlg)
        if args.list:
            held.release()
            if args.json:
                json.dump({"ok": True, "mode": "robotic" if robotic else "panels",
                           "panels": rows, "mosaics": groups, "unreadable": unreadable,
                           "notices": prompts.notices}, sys.stdout, indent=2, default=str)
                sys.stdout.write("\n")
            else:
                _print_list(rows, groups, robotic, sys.stdout)
            return 0
        if not out.quiet:
            _print_list(rows, groups, robotic, sys.stderr)

        return _build(args, dlg, out, prompts, held, plan, rows, unreadable, t_run)
    finally:
        sys.excepthook = old_hook
        if dlg is not None:
            try:
                dlg.close()
                dlg.deleteLater()
                _pump(0.2)
            except Exception:
                pass


def _build(args, dlg, out: _Out, prompts: _MosaicPrompts, held: _StdoutHold, plan,
           rows, unreadable, t_run: float) -> int:
    import signal
    from PyQt6.QtCore import QTimer
    robotic = dlg._opt_seestar()
    stop_requested = threading.Event()

    def _on_int(_sig, _frm):
        if stop_requested.is_set():
            print("Stopped.", file=sys.stderr, flush=True)
            os._exit(130)
        stop_requested.set()
        print("Stopping (Ctrl+C again to quit at once)…", file=sys.stderr, flush=True)
        prompts._cancel_run()

    try:
        old_int = signal.signal(signal.SIGINT, _on_int)
    except Exception:
        old_int = None
    # A Python signal handler only runs when Python code runs; the solver waits
    # in Qt's event loop, so a timer gives Ctrl+C its chance there too.
    wake = QTimer()
    wake.setInterval(250)
    wake.timeout.connect(lambda: None)
    wake.start()

    dlg.final_mosaic = None
    dlg._mosaic_results = []
    if not out.quiet:
        print(f"Building from {len(dlg.loaded_images)} {'frame' if robotic else 'panel'}(s)…",
              file=sys.stderr, flush=True)
    try:
        dlg._on_build()
        # "Re-solve Every Panel and Build" queues a second build: it runs here.
        _pump(0.3)
        while getattr(dlg, "_building", False):
            _pump(0.1)
    finally:
        wake.stop()
        if old_int is not None:
            try:
                signal.signal(signal.SIGINT, old_int)
            except Exception:
                pass

    stopped = stop_requested.is_set()
    try:
        status = " ".join(dlg.status_label.text().split())
    except Exception:
        status = ""
    results = [] if (stopped or prompts.stopped_at is not None) else _results(dlg)

    written, save_errors = [], []
    bit_depth = _DEPTHS[args.bit_depth] if args.bit_depth else None
    taken: set = set()
    for name, img, meta, n in results:
        path = _out_path(plan, name, len(results))
        base, ext = os.path.splitext(path)
        cand, k = path, 1
        while os.path.normcase(cand) in taken or (os.path.exists(cand) and not args.overwrite):
            k += 1
            cand = f"{base}_{k}{ext}"
        try:
            os.makedirs(os.path.dirname(cand), exist_ok=True)
            depth = _save(img, meta, cand, bit_depth, args.row_order)
        except Exception as e:
            save_errors.append(f"{cand}: {e}")
            out.error(f"could not write {cand}: {e}")
            continue
        taken.add(os.path.normcase(cand))
        shp = getattr(img, "shape", (0, 0))
        written.append({"file": cand, "filter": name, "width": int(shp[1]),
                        "height": int(shp[0]), "channels": int(shp[2]) if len(shp) > 2 else 1,
                        "panels": n, "bit_depth": depth})

    secs = round(time.perf_counter() - t_run, 1)
    if prompts.stopped_at is not None:
        code = 3
    elif written and not save_errors:
        code = 0
    else:
        code = 1
    ok = code == 0

    if args.json:
        held.release()
        json.dump({"ok": ok, "mode": "robotic" if robotic else "panels", "stopped": stopped,
                   "stopped_at_question": prompts.stopped_at, "status": status,
                   "mosaics": written, "panels": rows, "unreadable": unreadable,
                   "answers": prompts.answers, "errors": prompts.errors + [
                       {"level": "error", "title": "save", "text": t} for t in save_errors],
                   "seconds": secs}, sys.stdout, indent=2, default=str)
        sys.stdout.write("\n")
        return code

    if written:
        print("Mosaics written:" if len(written) > 1 else "Mosaic written:", file=sys.stderr)
        for w in written:
            what = f"{w['width']}x{w['height']}" + (", colour" if w["channels"] == 3 else "")
            if w["filter"]:
                what += f", {w['filter']}"
            if w["panels"]:
                what += f", {w['panels']} {'frames' if robotic else 'panels'}"
            print(f"  {w['file']}  ({what})", file=sys.stderr)
    if prompts.answers and not out.quiet:
        print(f"{len(prompts.answers)} question(s) answered for you (listed above with ->).",
              file=sys.stderr)
    if code == 0:
        if status and not out.quiet:
            print(status, file=sys.stderr)
        print(f"Done in {secs:.0f} s.", file=sys.stderr, flush=True)
    elif code == 3:
        print("Stopped at a question (--strict). Nothing was written.", file=sys.stderr,
              flush=True)
    elif stopped:
        print("Stopped (Ctrl+C). Nothing was written.", file=sys.stderr, flush=True)
    elif not results:
        # The status line says why when the build stopped itself ("Not built:
        # ...", "Cancelled ..."); else the last warning Mosaic Master gave.
        warned = [n for n in prompts.notices if n["level"] in ("warning", "error")]
        if status.startswith(("Not built", "Cancelled")) or not warned:
            why = status
        else:
            why = warned[-1]["text"]
        print("No mosaic was made" + (f": {why}" if why else " (see the lines above)."),
              file=sys.stderr, flush=True)
    return code
