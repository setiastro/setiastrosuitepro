# src/setiastro/saspro/stacking_suite_cli.py
# SetiAstro Suite Pro  ·  Franklin Marek  ·  www.setiastro.com
"""
setiastrosuitepro stack: the Stacking Suite's Run Full Pipeline from the
command line.

It is the window's own run, not a second engine: a Stacking Suite is built
with no window on screen, the frames go in through its Add Folder intake
(each file sorted by its header, masters to the master lists, pipeline output
folders skipped), and Run Full Pipeline makes the masters, calibrates,
registers and integrates, every registration Set in turn. The stacking folder
(-o) gets the same Calibrated / Aligned_Images / Master_Light ... layout.

Settings: a copy of the user's own Stacking Suite settings, made for the run
and deleted after it, so nothing the run does is written back. A settings
file from the Suite's Export Settings, the --rejection / --drizzle /
--weighting ... flags and --set KEY=VALUE change the copy only.

Questions: where the window would stop and ask (the pre-run check, ESD on a
shallow stack, low disk space, ...), the command takes the answer the Full
Pipeline leans to and prints it; --strict stops at the first question
instead. Left out for now: comet stacking, MFDeconv, star trails and the
interactive reviews (sub rejection uses its automatic rule; the reference
frame is accepted).

Human-readable output goes to stderr; with --json the summary is the only
thing on stdout. Exit codes: 0 the run finished, 1 it failed or was stopped,
2 a usage or file error (nothing to stack, ...), 3 --strict stopped at a
question.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import tempfile
import threading
import time

PROG = "setiastrosuitepro stack"

_REJECTION = {
    "winsorized": "Weighted Winsorized Sigma Clipping",
    "kappa-sigma": "Kappa-Sigma Clipping",
    "esd": "Extreme Studentized Deviate (ESD)",
    "trimmed": "Trimmed Mean",
    "biweight": "Biweight Estimator",
    "modz": "Modified Z-Score Clipping",
    "average": "Simple Average (No Rejection)",
    "median": "Simple Median (No Rejection)",
    "max": "Max Value",
}
_WEIGHTING = {"balanced": "Balanced", "psf": "PSF-weighted", "snr": "SNR-weighted",
              "stars": "Star-count-weighted"}

# What a run with no one at the window needs, whatever the user's settings say:
# no run summary or review windows to wait on, nothing this command leaves out.
_RUN_KEYS = {
    "stacking/plan_before_run": False,
    "stacking/prerun_check": True,            # its questions are answered (and printed)
    "stacking/interactive_flat_strength": False,
    "stacking/reject_outliers_interactive": False,
    "stacking/auto_accept_ref": True,
    "stacking/auto_register_after_cal": True,
    "stacking/mfdeconv/enabled": False,
    "stacking/comet/enabled": False,
    "stacking/star_trail_mode": False,
    "stacking/star_trail_enabled": False,
    "stacking/bias_enabled": False,           # --bias turns it on with its file
    "stacking/auto_show_log": False,
    "stacking/completion_sound": False,
}
# Carried between sessions of the window; a command line run starts without them.
_DROPPED_KEYS = ("stacking/master_darks", "stacking/master_flats",
                 "stacking/user_reference_frame")
# Never copied into the run's settings file.
_SECRET_RE = re.compile(r"(^|/)api(/|_|$)|api_?key|token|passw|secret|licen[cs]e", re.I)

EPILOG = """\
examples:
  A night's frames in one folder (lights, darks, flats and masters, each file
  sorted by its IMAGETYP card, else its file or folder name):
    setiastrosuitepro stack -i ./M42 -o ./M42/stacking

  Lights with their calibration given separately (raw frames or masters):
    setiastrosuitepro stack -i ./lights --darks ./darks --flats ./flats -o ./stacking

  Masters you already have, drizzled 2x, Winsorized rejection:
    setiastrosuitepro stack -i ./lights --darks MasterDark_300s.fit \\
        --flats ./masters/flats -o ./stacking --drizzle 2 --rejection winsorized

  A settings file from the Stacking Suite's Export Settings, or a saved
  profile, for this run only:
    setiastrosuitepro stack -i ./lights -o ./stacking --settings my_stacking.json
    setiastrosuitepro stack -i ./lights -o ./stacking --profile "Narrowband"

  See what the run would make, without running it:
    setiastrosuitepro stack -i ./M42 -o ./M42/stacking --list

settings:
  The run starts from a copy of your own Stacking Suite settings (or Frank's
  recommended ones with --recommended, or a saved profile with --profile),
  then applies --settings FILE, then the flags, then --set. The copy is deleted after the run: your settings are not
  changed. Saved master lists and a reference frame picked in the window are
  not carried over.

questions:
  Where the window would stop and ask, the command answers as Run Full
  Pipeline leans and prints the question and the answer: the pre-run check
  runs with your settings (ESD on a stack too shallow for it switches to
  Winsorized; CFA drizzle on too few frames uses the debayered frames), the
  reference frame is accepted, sub rejection applies its automatic rule, and
  a stacking folder short of disk space stops the run. --strict stops at the
  first question instead (exit code 3).

output:
  The stacking folder gets the Suite's usual layout: Calibrated/,
  Aligned_Images/, Master_Calibration_Files/ and the stacks in Master_Light/.
  Calibrated and aligned frames already there from an earlier run of the same
  lights are reused, as Run Full Pipeline does; --clean makes them again.

exit codes: 0 = the run finished, 1 = it failed or was stopped (Ctrl+C stops
after the frame in hand), 2 = usage or file error, 3 = --strict stopped at a
question.
"""


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog=PROG,
        description=("The Stacking Suite's Run Full Pipeline from the command line: build "
                     "the masters, calibrate, register and integrate, with your Stacking "
                     "Suite settings."),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=EPILOG)
    g = ap.add_argument_group("frames")
    g.add_argument("-i", "--input", nargs="+", action="extend", required=True, metavar="PATH",
                   help="Light frames, and folders of them (searched with their subfolders; "
                        "Stacking Suite output folders are skipped). Darks, flats and masters "
                        "may be among them: each file goes where its IMAGETYP card, else its "
                        "file or folder name, says. A file that says nothing is a light.")
    g.add_argument("--darks", nargs="+", action="extend", default=[], metavar="PATH",
                   help="Dark frames or master darks, files and folders. A file that says "
                        "nothing is taken as a dark.")
    g.add_argument("--flats", nargs="+", action="extend", default=[], metavar="PATH",
                   help="Flat frames or master flats (flat darks may be with the darks). A "
                        "file that says nothing is taken as a flat.")
    g.add_argument("--bias", metavar="FILE",
                   help="A master bias to subtract from every light (CCD cameras; CMOS "
                        "cameras don't need one).")
    g.add_argument("--reference", metavar="FILE",
                   help="The frame to register to. Default: the Suite picks the best frame.")
    o = ap.add_argument_group("output")
    o.add_argument("-o", "--output", metavar="FOLDER",
                   help="The stacking folder (created if needed): the Suite's Calibrated, "
                        "Aligned_Images, Master_Calibration_Files and Master_Light folders go "
                        "in it.")
    o.add_argument("--clean", action="store_true",
                   help="Calibrate and register every light again, instead of reusing the "
                        "frames an earlier run left in the stacking folder.")
    s = ap.add_argument_group("settings (this run only)")
    base = s.add_mutually_exclusive_group()
    base.add_argument("--recommended", action="store_true",
                      help="Start from Frank's recommended stacking settings instead of yours.")
    base.add_argument("--profile", metavar="NAME",
                      help="Start from one of your saved Stacking Suite profiles instead of "
                           "your current settings.")
    s.add_argument("--settings", metavar="FILE",
                   help="A settings file from the Stacking Suite's Export Settings.")
    s.add_argument("--rejection", choices=list(_REJECTION), metavar="NAME",
                   help="Pixel rejection: " + ", ".join(_REJECTION) + ".")
    d = s.add_mutually_exclusive_group()
    d.add_argument("--drizzle", type=int, choices=(1, 2, 3), metavar="SCALE",
                   help="Also drizzle each master at 1, 2 or 3x.")
    d.add_argument("--no-drizzle", action="store_true", help="No drizzle.")
    s.add_argument("--weighting", choices=list(_WEIGHTING), metavar="MODE",
                   help="Frame weighting: " + ", ".join(_WEIGHTING) + ".")
    s.add_argument("--autocrop", action=argparse.BooleanOptionalAction, default=None,
                   help="Also save an auto-cropped copy of each master (or not).")
    s.add_argument("--rgb-align", choices=("off", "master", "frames"), metavar="WHERE",
                   help="Colour stacks: align red and blue onto green. off; master (RGB Align's "
                        "EDGE fit on each colour master); or frames (also each frame's own "
                        "shift, folded into its registration warp).")
    s.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="Any other Stacking Suite setting, by its key as Export Settings "
                        "writes it (stacking/ may be left off), e.g. --set sigma_high=2.5. "
                        "May be given more than once.")
    r = ap.add_argument_group("run")
    r.add_argument("--strict", action="store_true",
                   help="Stop at the first question the Suite asks instead of answering it.")
    r.add_argument("--list", action="store_true",
                   help="Show what the run would make (the Suite's run summary and the masters "
                        "each group of lights would use), then stop. Nothing is written.")
    r.add_argument("--json", action="store_true",
                   help="Print a machine-readable result on stdout (implies --quiet).")
    r.add_argument("-q", "--quiet", action="store_true", help="Only report errors.")
    r.add_argument("--verbose", action="store_true",
                   help="Also show the Suite's debug lines and Qt's messages, on stderr.")
    return ap


# ── reporting ────────────────────────────────────────────────────────────────

class _Out:
    """Lines for people on stderr; nothing with --quiet / --json. The Suite's
    progress lines (they start with \\r in its log) at most every 2 s."""

    def __init__(self, quiet: bool):
        self.quiet = quiet
        self._t = 0.0
        self._last = ""

    def say(self, line: str) -> None:
        if self.quiet:
            return
        for part in str(line).rstrip("\n").splitlines() or [""]:
            print(f"   {part}", file=sys.stderr, flush=True)

    def log(self, msg: str) -> None:
        """One line from the Suite's log."""
        if self.quiet or not msg:
            return
        msg = str(msg)
        if msg.startswith("\r"):
            msg = msg.lstrip("\r")
            now = time.monotonic()
            if now - self._t < 2.0:
                return
            self._t = now
        if msg == self._last:
            return
        self._last = msg
        self.say(msg)

    def note(self, line: str) -> None:
        """A question the Suite asked and the answer given for it."""
        if not self.quiet:
            print(f"-> {line}", file=sys.stderr, flush=True)

    def error(self, line: str) -> None:
        print(f"ERROR: {line}", file=sys.stderr, flush=True)


def _one_line(text, limit: int = 300) -> str:
    t = " ".join(str(text or "").split())
    return t if len(t) <= limit else t[:limit - 1] + "…"


class _StdoutHold:
    """Stdout is kept for the result. The Suite prints its debug lines on it,
    in this process and in the worker processes, which inherit its handle, so
    for the run the handle itself points at stderr (--verbose) or nowhere."""

    def __init__(self, verbose: bool):
        self.verbose = verbose
        self._saved = None

    def hold(self) -> None:
        try:
            sys.stdout.flush()
            self._saved = os.dup(1)
            target = os.dup(2) if self.verbose else os.open(os.devnull, os.O_WRONLY)
            os.dup2(target, 1)
            os.close(target)
        except OSError:
            self._saved = None

    def release(self) -> None:
        if self._saved is None:
            return
        try:
            sys.stdout.flush()
        except Exception:
            pass
        try:
            os.dup2(self._saved, 1)
        finally:
            os.close(self._saved)
            self._saved = None


# ── the run's own settings ───────────────────────────────────────────────────

class _SettingsCopy:
    """The user's settings, copied into an INI file in a temp folder that
    QSettings() then opens in this process and in the worker processes
    (star_alignment._settings_identity). Deleted afterwards."""

    def __init__(self, prefix: str = "saspro-stack-"):
        self.folder = None
        self.prefix = prefix

    def enter(self) -> int:
        from PyQt6.QtCore import QSettings
        from setiastro.saspro import settings_sandbox as SB
        real = SB._store(QSettings.Format.NativeFormat)
        values = {k: real.value(k) for k in real.allKeys() if not _SECRET_RE.search(k)}
        self.folder = tempfile.mkdtemp(prefix=self.prefix)
        QSettings.setDefaultFormat(QSettings.Format.IniFormat)
        QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, self.folder)
        os.environ["SASPRO_SETTINGS_SANDBOX"] = self.folder
        copy = SB._store(QSettings.Format.IniFormat)
        for k, v in values.items():
            if v is not None:
                copy.setValue(k, v)
        copy.sync()
        return len(values)

    def store(self):
        from PyQt6.QtCore import QSettings
        from setiastro.saspro import settings_sandbox as SB
        return SB._store(QSettings.Format.IniFormat)

    def leave(self) -> None:
        if self.folder:
            shutil.rmtree(self.folder, ignore_errors=True)
            self.folder = None


def _parse_value(text: str):
    try:
        return json.loads(text)
    except Exception:
        return text


def _read_settings_file(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    if not isinstance(payload, dict) or payload.get("format") != "saspro-stacking-settings":
        raise ValueError("not a Stacking Suite settings file (Export Settings writes them)")
    data = payload.get("settings")
    if not isinstance(data, dict) or not data:
        raise ValueError("the file holds no settings")
    return data


def _apply_settings(store, args, out_dir: str, file_values: dict, out: _Out) -> list:
    """Layer the run's settings onto the copy. Returns [(key, value)] of what
    the options set, for the summary."""
    from setiastro.saspro import stacking_suite as SS
    shareable = SS.StackingSuiteDialog._is_shareable_stacking_key
    changed = []

    if args.recommended:
        for sub in SS.StackingSuiteDialog._FACTORY_EXTRA_KEYS:
            store.remove("stacking/" + sub)
        for sub, val in SS._RECOMMENDED_STACKING.items():
            store.setValue("stacking/" + sub, val)
        changed.append(("settings", "Frank's recommended"))
    elif args.profile:
        prefix = f"stacking/profiles/{args.profile.strip()}/"
        keys = [k for k in store.allKeys() if k.startswith(prefix)]
        if not keys:
            names = sorted({k[len("stacking/profiles/"):].split("/", 1)[0]
                            for k in store.allKeys() if k.startswith("stacking/profiles/")
                            and k.count("/") >= 3})
            raise ValueError(f"no saved profile named {args.profile!r}"
                             + (": the profiles are " + ", ".join(repr(n) for n in names)
                                if names else " (none are saved)"))
        for k in keys:
            store.setValue("stacking/" + k[len(prefix):], store.value(k))
        SS._keep_typed_pedestal(store, {k[len(prefix):] for k in keys})
        changed.append(("profile", args.profile.strip()))
    for k, v in (file_values or {}).items():
        if shareable(k):
            store.setValue(k, v)
    if file_values:
        SS._keep_typed_pedestal(store, {str(k)[len("stacking/"):] for k in file_values})
        changed.append(("settings file", os.path.basename(args.settings)))

    # What the window does when it opens, done here so that the options below
    # have the last word over a one-time change of a default.
    SS._seed_recommended_stacking_defaults(store)
    SS._migrate_stacking_settings(store)

    def put(key, val):
        store.setValue(key, val)
        changed.append((key, val))

    if args.rejection:
        put("stacking/rejection_algorithm", _REJECTION[args.rejection])
    if args.drizzle:
        put("stacking/drizzle_enabled", True)
        put("stacking/drizzle_scale", f"{args.drizzle}x")
    elif args.no_drizzle:
        put("stacking/drizzle_enabled", False)
    if args.weighting:
        put("stacking/weight_mode", _WEIGHTING[args.weighting])
    if args.autocrop is not None:
        put("stacking/autocrop_enabled", bool(args.autocrop))
    if getattr(args, "rgb_align", None):
        put("stacking/rgb_align_mode", str(args.rgb_align))
    for item in args.set:
        key, sep, val = item.partition("=")
        key = key.strip()
        if not sep or not key:
            raise ValueError(f"--set wants KEY=VALUE, not {item!r}")
        if not key.startswith("stacking/"):
            key = "stacking/" + key
        if not shareable(key):
            raise ValueError(f"--set cannot change {key} (use -o for the stacking folder)")
        if key in _RUN_KEYS:
            out.say(f"Note: {key} is fixed for a command line run; --set ignored.")
            continue
        put(key, _parse_value(val.strip()))

    for k in _DROPPED_KEYS:
        store.remove(k)
    for k, v in _RUN_KEYS.items():
        store.setValue(k, v)
    store.setValue("stacking/pipeline_force_clean_slate", bool(args.clean))
    store.setValue("stacking/dir", out_dir)
    store.sync()
    return changed


# ── questions with no one to answer them ─────────────────────────────────────

class _Stop(Exception):
    pass


class _Prompts:
    """Every way the Suite asks (ask_action, the pre-run window, message
    boxes, modal dialogs, file pickers), answered as the Full Pipeline leans
    and recorded; with --strict the first question stops the run."""

    def __init__(self, out: _Out, strict: bool):
        self.out = out
        self.strict = strict
        self.answers: list = []        # {"title", "question", "answer"}
        self.notices: list = []        # {"level", "title", "text"}
        self.errors: list = []
        self.stopped_at = None         # the question --strict stopped at
        self.dlg = None
        self._installed = []

    # -- bookkeeping --
    def _answer(self, title, text, answer) -> None:
        self.answers.append({"title": _one_line(title, 120), "question": _one_line(text),
                             "answer": answer})
        self.out.note(f"{_one_line(title, 120)}: {_one_line(text, 200)}")
        self.out.note(f"   answered: {answer}")

    def _strict_stop(self, title, text) -> None:
        if self.stopped_at is None:
            self.stopped_at = {"title": _one_line(title, 120), "question": _one_line(text)}
            self.out.error(f"--strict: the Suite asked \"{_one_line(title, 120)}\": "
                           f"{_one_line(text, 400)}")
        self._cancel_run()

    def _cancel_run(self) -> None:
        dlg = self.dlg
        if dlg is not None:
            try:
                dlg.request_cancel()
            except Exception:
                pass

    def notice(self, level, title, text) -> None:
        item = {"level": level, "title": _one_line(title, 120), "text": _one_line(text, 600)}
        self.notices.append(item)
        if level == "error":
            self.errors.append(item)
            self.out.error(f"{item['title']}: {item['text']}")
        elif not self.out.quiet:
            self.out.say(f"[{level}] {item['title']}: {item['text']}")

    def _choose(self, title, text, actions, cancel_label):
        """The answer to one ask_action: its recommended action, run here."""
        rec = next((a for a in actions if getattr(a, "role", "") == "recommended"), None)
        if rec is not None and rec.key == "change":
            self._answer(title, text, "stop the run (a stacking folder with more free space "
                                      "is needed; give another -o)")
            self._cancel_run()
            return None
        if rec is None:
            self._answer(title, text, str(cancel_label or "cancel"))
            return None
        self._answer(title, text, str(rec.label))
        if rec.run is not None:
            rec.run()
        return rec.key

    # -- the patches --
    def install(self, SS) -> None:
        from PyQt6.QtWidgets import (QDialog, QFileDialog, QInputDialog, QMessageBox)
        from setiastro.saspro.widgets import action_prompt
        from setiastro.saspro import stacking_prerun as PR
        P = self

        # ask_action: the recommended action; none recommended -> the cancel
        # choice ("Decide later", "Skip"...). "change" (pick another stacking
        # folder, the disk-space prompt) can't be done here: stop.
        original = action_prompt.ask_action

        def ask_action(parent, title, text, actions, *, details="", icon="warning",
                       cancel_label=None):
            if P.strict:
                P._strict_stop(title, text)
                return None
            return P._choose(title, text, actions, cancel_label)

        for mod in list(sys.modules.values()):
            try:
                if getattr(mod, "ask_action", None) is original:
                    setattr(mod, "ask_action", ask_action)
                    self._installed.append((mod, "ask_action", original))
            except Exception:
                pass

        # The pre-run check: run with the user's settings, except the two the
        # mid-run guards would ask about again and recommend changing.
        orig_review = PR.review_before_run

        def review_before_run(parent, issues, apply_fix, *, review_only=False,
                              keep_checking=True, pick_master=None):
            if review_only:
                return False, set(), keep_checking
            if P.strict and issues:
                P._strict_stop("Pre-run check", "; ".join(i.title for i in issues))
                return False, set(), True
            fixed = set()
            for i in issues:
                if (i.key, i.fix) in (("esd_shallow", "winsorized"), ("cfa_thin", "cfa_debayered")):
                    if apply_fix(i):
                        fixed.add(i.key)
                        P._answer("Pre-run check", f"{i.title}. {i.text}", str(i.fix_label))
                        continue
                P._answer("Pre-run check", f"{i.title}. {i.text}",
                          "run with the settings as they are")
            return True, fixed, True

        PR.review_before_run = review_before_run
        self._installed.append((PR, "review_before_run", orig_review))

        # Hints the window points at a button with: the reason a step stopped.
        orig_point = SS.point_at

        def point_at(widget, text="", *, msec=7000):
            if text:
                P.notice("hint", "Stacking Suite", text)

        SS.point_at = point_at
        self._installed.append((SS, "point_at", orig_point))

        # Message boxes.
        SB = QMessageBox.StandardButton

        def _static(level, answer):
            def box(*a, **k):
                title = a[1] if len(a) > 1 else k.get("title", "")
                text = a[2] if len(a) > 2 else k.get("text", "")
                if level == "question":
                    if P.strict:
                        P._strict_stop(title, text)
                        return SB.No
                    P._answer(title, text, "No")
                    return SB.No
                P.notice(level, title, text)
                return answer
            return staticmethod(box)

        for name, level, answer in (("information", "info", SB.Ok), ("warning", "warning", SB.Ok),
                                    ("critical", "error", SB.Ok), ("question", "question", SB.No)):
            self._installed.append((QMessageBox, name, QMessageBox.__dict__.get(name)))
            setattr(QMessageBox, name, _static(level, answer))

        def box_exec(box):
            buttons = list(box.buttons())
            title, text = box.windowTitle(), box.text()
            if len(buttons) <= 1:
                P.notice("info", title, text)
                if buttons:
                    buttons[0].click()
                return box.result()
            if P.strict:
                P._strict_stop(title, text)
                btn = box.escapeButton() or buttons[-1]
                btn.click()
                return box.result()
            btn = box.defaultButton() or box.escapeButton() or buttons[0]
            P._answer(title, text, btn.text().replace("&", ""))
            btn.click()
            return box.result()

        self._installed.append((QMessageBox, "exec", QMessageBox.__dict__.get("exec")))
        QMessageBox.exec = box_exec

        # Any other modal window: closed unanswered.
        def dialog_exec(dlg):
            title = dlg.windowTitle() or type(dlg).__name__
            if P.strict:
                P._strict_stop(title, "a window that needs an answer")
            else:
                P._answer(title, f"{type(dlg).__name__} window", "closed (cancel)")
            dlg.reject()
            return 0

        self._installed.append((QDialog, "exec", QDialog.__dict__.get("exec")))
        QDialog.exec = dialog_exec

        def _no_file(kind):
            def pick(*a, **k):
                title = a[1] if len(a) > 1 else k.get("caption", "")
                P.notice("warning", title or "File picker",
                         "the Suite asked for a file; none given on the command line")
                return "" if kind == "dir" else ([] if kind == "files" else "", "")
            return staticmethod(pick)

        for name, kind in (("getOpenFileName", "file"), ("getOpenFileNames", "files"),
                           ("getSaveFileName", "file"), ("getExistingDirectory", "dir")):
            self._installed.append((QFileDialog, name, QFileDialog.__dict__.get(name)))
            setattr(QFileDialog, name, _no_file(kind))

        def _no_input(*a, **k):
            title = a[1] if len(a) > 1 else k.get("title", "")
            P.notice("warning", title or "Input", "the Suite asked for a value; left empty")
            return "", False

        for name in ("getText", "getItem"):
            self._installed.append((QInputDialog, name, QInputDialog.__dict__.get(name)))
            setattr(QInputDialog, name, staticmethod(_no_input))

    def uninstall(self) -> None:
        for owner, name, orig in reversed(self._installed):
            try:
                if orig is None:
                    delattr(owner, name)
                else:
                    setattr(owner, name, orig)
            except Exception:
                pass
        self._installed = []


# ── the Suite ────────────────────────────────────────────────────────────────

def _offscreen() -> None:
    """No window on screen: the Suite's progress windows and log are not
    for anyone here."""
    if os.environ.get("QT_QPA_PLATFORM"):
        return
    try:
        from PyQt6.QtCore import QLibraryInfo
        plug = os.path.join(QLibraryInfo.path(QLibraryInfo.LibraryPath.PluginsPath), "platforms")
        if any(n.lower().startswith(("qoffscreen", "libqoffscreen")) for n in os.listdir(plug)):
            os.environ["QT_QPA_PLATFORM"] = "offscreen"
    except Exception:
        pass


_QT_HANDLER = None


def _quiet_qt(verbose: bool) -> None:
    """Qt's own warnings (offscreen platform, fonts) only with --verbose."""
    global _QT_HANDLER
    if verbose:
        return
    try:
        from PyQt6.QtCore import QtMsgType, qInstallMessageHandler

        def handler(mode, _ctx, msg):
            if mode in (QtMsgType.QtCriticalMsg, QtMsgType.QtFatalMsg):
                print(f"Qt: {msg}", file=sys.stderr, flush=True)

        _QT_HANDLER = handler
        qInstallMessageHandler(handler)
    except Exception:
        pass


def _pump(seconds: float) -> None:
    from PyQt6.QtWidgets import QApplication
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        QApplication.processEvents()
        time.sleep(0.02)


def _expand(paths, dlg, seen: set) -> list:
    """The files under `paths`, each once across the whole run (a darks folder
    inside the -i folder goes in as darks only)."""
    out = []
    for p in paths:
        p = os.path.abspath(os.path.expanduser(p))
        if os.path.isdir(p):
            out.extend(dlg._collect_fits_paths(p, recursive=True))
        else:
            out.append(p)
    uniq = []
    for p in out:
        k = os.path.normcase(os.path.normpath(p))
        if k not in seen:
            seen.add(k)
            uniq.append(p)
    return uniq


class _RunState:
    def __init__(self):
        self.depth = 0
        self.done = False
        self.masters: list = []
        self.started = False


def _track(obj, name: str, state: _RunState) -> None:
    """While one of the Suite's synchronous steps is on the stack (it pumps
    events itself), the run is not idle."""
    orig = getattr(obj, name)

    def wrapped(*a, **k):
        state.depth += 1
        try:
            return orig(*a, **k)
        finally:
            state.depth -= 1

    setattr(obj, name, wrapped)


def _busy(dlg, state: _RunState) -> bool:
    if state.depth > 0 or getattr(dlg, "_registration_busy", False):
        return True
    if getattr(dlg, "_cal_scan_stop", None) is not None:
        return True
    for name in ("alignment_thread", "post_thread", "_mf_thread"):
        t = getattr(dlg, name, None)
        try:
            if t is not None and t.isRunning():
                return True
        except Exception:
            pass
    return False


def _snapshot(folder: str) -> dict:
    out = {}
    for sub in ("Master_Light", "Master_Calibration_Files"):
        root = os.path.join(folder, sub)
        for d, _dirs, files in os.walk(root):
            for n in files:
                p = os.path.join(d, n)
                try:
                    out[os.path.normcase(p)] = (p, os.path.getmtime(p))
                except OSError:
                    pass
    return out


def _new_files(before: dict, after: dict, sub: str) -> list:
    res = []
    for k, (p, t) in after.items():
        if os.sep + sub.lower() + os.sep not in k.lower():
            continue
        old = before.get(k)
        if old is None or old[1] != t:
            res.append(p)
    return sorted(res)


def _plan(dlg) -> dict:
    """The Suite's run summary (what Run Full Pipeline shows before it starts)
    and the master each Lights row would use."""
    info = dlg._run_plan_info()
    plan = info["plan"]
    masters = []
    for m in plan.masters:
        masters.append({"number": m.number, "set": m.set_name, "filter": m.filter,
                        "size": m.size, "frames": m.n, "seconds": round(m.seconds, 1),
                        "exposures": list(m.exposures)})
    rows = []
    try:
        dlg._refresh_master_picks()
    except Exception:
        pass
    for spec in (getattr(dlg, "_light_row_specs", None) or {}).values():
        try:
            badge = [t for _lvl, t in (spec.get("badge") or ()) if t]
            rows.append({"group": spec.get("label", ""), "kind": spec.get("kind", ""),
                         "master": spec.get("auto_text", ""), "notes": badge})
        except Exception:
            pass
    rows.sort(key=lambda r: (r["group"], r["kind"]))
    return {"steps": [str(s) for s in info.get("steps") or ()],
            "masters": masters, "notes": [str(n) for n in info.get("notes") or ()],
            "calibration": rows}


def _print_plan(plan: dict, to) -> None:
    print("Run summary:", file=to)
    for s in plan["steps"]:
        print(f"  - {s}", file=to)
    if plan["masters"]:
        print("Masters it makes:", file=to)
        for m in plan["masters"]:
            where = f"{m['set']} / " if m["set"] and m["set"] != "Default" else ""
            size = f"  {m['size']}" if m["size"] else ""
            hrs = m["seconds"] / 3600.0
            print(f"  {m['number']}. {where}{m['filter']}{size}: {m['frames']} frames, "
                  f"{hrs:.2f} h", file=to)
    if plan["calibration"]:
        print("Calibration of each group of lights:", file=to)
        for r in plan["calibration"]:
            extra = ("  (" + "; ".join(r["notes"]) + ")") if r["notes"] else ""
            print(f"  {r['group']}  {r['kind']}: {r['master']}{extra}", file=to)
    for n in plan["notes"]:
        print(f"  * {n}", file=to)


# ── main ─────────────────────────────────────────────────────────────────────

def main(argv: list[str] | None = None) -> int:
    from setiastro.saspro.process_cli import _tolerant_streams
    _tolerant_streams()
    args = build_parser().parse_args(argv)
    quiet = bool(args.quiet or args.json)
    out = _Out(quiet)
    t_run = time.perf_counter()

    for p in list(args.input) + list(args.darks) + list(args.flats) + [
            x for x in (args.bias, args.reference, args.settings) if x]:
        if not os.path.exists(p):
            out.error(f"does not exist: {p}")
            return 2
    if not args.output and not args.list:
        out.error("-o / --output (the stacking folder) is needed, or --list")
        return 2
    file_values = {}
    if args.settings:
        try:
            file_values = _read_settings_file(args.settings)
        except Exception as e:
            out.error(f"--settings {args.settings}: {e}")
            return 2
    out_dir = os.path.abspath(os.path.expanduser(args.output)) if args.output else ""
    if out_dir and os.path.isfile(out_dir):
        out.error(f"-o is a file; it should be the stacking folder: {out_dir}")
        return 2

    _offscreen()
    copy = _SettingsCopy()
    held = _StdoutHold(bool(args.verbose))
    prompts = _Prompts(out, bool(args.strict))
    try:
        copy.enter()
        if not out_dir:                  # --list without -o: an empty folder of its own
            out_dir = os.path.join(copy.folder, "stacking")
        from setiastro.saspro.plate_solve_cli import _ensure_qapp
        app = _ensure_qapp()
        _quiet_qt(bool(args.verbose))
        held.hold()
        return _run(args, app, copy, out_dir, file_values, out, prompts, held, t_run)
    finally:
        held.release()
        prompts.uninstall()
        copy.leave()


def _run(args, app, copy, out_dir, file_values, out: _Out, prompts: _Prompts,
         held: _StdoutHold, t_run: float) -> int:
    from setiastro.saspro import stacking_suite as SS

    try:
        changed = _apply_settings(copy.store(), args, out_dir, file_values, out)
    except ValueError as e:
        out.error(str(e))
        return 2
    if not args.list:
        try:
            os.makedirs(out_dir, exist_ok=True)
        except OSError as e:
            out.error(f"cannot make the stacking folder {out_dir}: {e}")
            return 2

    # A Python error in one of the Suite's slots: printed, the run goes on as
    # it would in the window (PyQt would otherwise abort the process).
    def _hook(etype, value, tb):
        import traceback
        prompts.errors.append({"level": "error", "title": type(value).__name__,
                               "text": _one_line(value, 600)})
        print("".join(traceback.format_exception(etype, value, tb)), file=sys.stderr, flush=True)

    old_hook = sys.excepthook
    sys.excepthook = _hook
    prompts.install(SS)
    dlg = None
    try:
        if not out.quiet:
            print(f"Stacking Suite: stacking folder {out_dir}" if args.output else
                  "Stacking Suite: --list (nothing is written)", file=sys.stderr, flush=True)
            for k, v in changed:
                out.say(f"setting for this run: {k} = {v}")
        dlg = SS.StackingSuiteDialog(parent=None)
        prompts.dlg = dlg
        try:
            dlg._log_bus.posted.connect(out.log)
        except Exception:
            pass
        # Wait for the folder's earlier calibrated frames to load (a background scan).
        t0 = time.monotonic()
        while getattr(dlg, "_cal_scan_stop", None) is not None and time.monotonic() - t0 < 600:
            _pump(0.1)

        missing_filter = {"said": False}

        def _prompt_missing_filter(path):
            if not missing_filter["said"]:
                missing_filter["said"] = True
                prompts.notice("info", "No FILTER card",
                               f"{os.path.basename(path)} and any others without one are "
                               "grouped as 'Unknown'")
            return "Unknown", True

        dlg._prompt_missing_filter = _prompt_missing_filter
        dlg._maybe_offer_new_stacking_dir = lambda _paths: True
        dlg._show_intake_summary = lambda b, anchor=None, clicked=None: (
            out.say(dlg._intake_summary_text(b).replace("\n", " ")) if b else None)
        try:
            dlg.auto_accept_ref_cb.setChecked(True)
        except Exception:
            pass
        if args.reference:
            dlg._set_user_reference(os.path.abspath(args.reference))

        # The frames: calibration first, lights last, as Add Folder orders them.
        seen: set = set()
        for paths, kind in ((args.darks, "DARK"), (args.flats, "FLAT"), (args.input, "LIGHT")):
            if paths:
                files = _expand(paths, dlg, seen)
                out.say(f"Reading {len(files)} file(s) given as {kind.lower()}s…")
                if files:
                    dlg._ingest_mixed(files, default_type=kind)
        if args.bias:
            dlg.master_files["Bias"] = os.path.abspath(args.bias)
            dlg.bias_checkbox.setChecked(True)
        _pump(0.2)

        try:
            n_lights = len(dlg._tree_frame_paths(dlg.light_tree))
        except Exception:
            n_lights = sum(len(v or ()) for v in (getattr(dlg, "light_files", None) or {}).values())
        if not n_lights:
            out.error("no light frames: nothing to stack")
            if args.json:
                held.release()
                json.dump({"ok": False, "error": "no light frames"}, sys.stdout, indent=2)
                sys.stdout.write("\n")
            return 2

        try:
            plan = _plan(dlg)
        except Exception as e:
            plan = None
            out.say(f"(run summary not available: {e})")
        if args.list:
            held.release()
            if args.json:
                json.dump({"ok": True, "stacking_folder": out_dir, "lights": n_lights,
                           "plan": plan, "answers": prompts.answers,
                           "notices": prompts.notices}, sys.stdout, indent=2, default=str)
                sys.stdout.write("\n")
            elif plan:
                _print_plan(plan, sys.stdout)
            return 0
        if plan and not out.quiet:
            _print_plan(plan, sys.stderr)

        return _drive(args, dlg, out, prompts, held, out_dir, n_lights, plan, t_run)
    finally:
        sys.excepthook = old_hook
        if dlg is not None:
            try:
                dlg._log_bus.posted.disconnect(out.log)
            except Exception:
                pass
            try:
                dlg.close()
                _pump(0.2)
            except Exception:
                pass


def _drive(args, dlg, out: _Out, prompts: _Prompts, held: _StdoutHold, out_dir: str,
           n_lights: int, plan, t_run: float) -> int:
    from PyQt6.QtCore import QEventLoop, QTimer
    state = _RunState()
    for name in ("_run_full_pipeline", "register_images", "on_registration_complete",
                 "integrate_registered_images", "_on_post_pipeline_finished"):
        if hasattr(dlg, name):
            _track(dlg, name, state)

    def _finished(message, master_paths):
        state.done = True
        for p in master_paths or ():
            if p not in state.masters:
                state.masters.append(p)
        if message:
            out.say(_one_line(message, 400))

    dlg._show_post_alignment_complete_popup = _finished

    def _multiset_done():
        buf = getattr(dlg, "_reg_summary_buffer", None) or []
        dlg._reg_summary_buffer = []
        if buf:
            _finished("", [m for e in buf for m in (e.get("masters") or ())])

    dlg._show_multiset_summary = _multiset_done

    before = _snapshot(out_dir)
    stop_requested = threading.Event()
    import signal
    old_int = None

    def _on_int(_sig, _frm):
        if stop_requested.is_set():
            print("Stopped.", file=sys.stderr, flush=True)
            os._exit(130)
        stop_requested.set()
        print("Stopping after the frame in hand (Ctrl+C again to quit at once)…",
              file=sys.stderr, flush=True)
        try:
            dlg.request_cancel()
        except Exception:
            pass

    try:
        old_int = signal.signal(signal.SIGINT, _on_int)
    except Exception:
        old_int = None

    loop = QEventLoop()
    idle = {"since": None}

    def _tick():
        try:
            if not state.started or _busy(dlg, state):
                idle["since"] = None
                return
            now = time.monotonic()
            if idle["since"] is None:
                idle["since"] = now
                return
            if now - idle["since"] >= (1.0 if state.done else 3.0):
                loop.quit()
        except Exception:
            loop.quit()

    timer = QTimer()
    timer.setInterval(250)
    timer.timeout.connect(_tick)

    def _start():
        state.started = True
        if not out.quiet:
            print(f"Running the Full Pipeline on {n_lights} light frame(s)…",
                  file=sys.stderr, flush=True)
        dlg._run_full_pipeline()

    QTimer.singleShot(0, _start)
    timer.start()
    try:
        loop.exec()
    finally:
        timer.stop()
        if old_int is not None:
            try:
                signal.signal(signal.SIGINT, old_int)
            except Exception:
                pass

    after = _snapshot(out_dir)
    stacks = _new_files(before, after, "Master_Light")
    cal = _new_files(before, after, "Master_Calibration_Files")
    for p in state.masters:
        if os.path.exists(p) and os.path.normcase(p) not in {os.path.normcase(s) for s in stacks}:
            stacks.append(p)
    stopped = stop_requested.is_set()
    ok = bool(state.done and not stopped and prompts.stopped_at is None)
    secs = round(time.perf_counter() - t_run, 1)

    if prompts.stopped_at is not None:
        code = 3
    elif ok:
        code = 0
    else:
        code = 1

    if args.json:
        held.release()
        json.dump({"ok": ok, "stopped": stopped, "stopped_at_question": prompts.stopped_at,
                   "stacking_folder": out_dir, "lights": n_lights, "stacks": stacks,
                   "calibration_masters": cal, "answers": prompts.answers,
                   "errors": prompts.errors, "seconds": secs,
                   "plan": plan}, sys.stdout, indent=2, default=str)
        sys.stdout.write("\n")
        return code

    if stacks:
        print("Masters written:", file=sys.stderr)
        for p in stacks:
            print(f"  {p}", file=sys.stderr)
    if cal and not out.quiet:
        print("Calibration masters made:", file=sys.stderr)
        for p in cal:
            print(f"  {p}", file=sys.stderr)
    if prompts.answers and not out.quiet:
        print(f"{len(prompts.answers)} question(s) answered for you (listed above with ->).",
              file=sys.stderr)
    if code == 0:
        print(f"Done in {secs:.0f} s.", file=sys.stderr, flush=True)
    elif code == 3:
        print("Stopped at a question (--strict). Nothing after it ran.", file=sys.stderr,
              flush=True)
    elif stopped:
        print("Stopped (Ctrl+C).", file=sys.stderr, flush=True)
    else:
        last = prompts.errors[-1]["text"] if prompts.errors else ""
        print("The run did not finish" + (f": {last}" if last else
                                          " (see the lines above)."), file=sys.stderr, flush=True)
    return code
