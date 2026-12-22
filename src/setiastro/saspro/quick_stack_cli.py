# src/setiastro/saspro/quick_stack_cli.py
# SetiAstro Suite Pro  ·  Franklin Marek  ·  www.setiastro.com
"""
setiastrosuitepro quickstack: Quick Stack from the command line.

The window's own engine and run loop (quick_stack_worker.stack_groups): the
same grouping (target, filter, exposure, frame size), the same masters picked
for each group (or made in memory from single dark and flat frames), the same
shared reference per target, and the same GPU session (any backend SASpro
installs, falling back to the CPU). Each group's stack is written to a file
instead of opening as a view; nothing else is written.

Human-readable output goes to stderr; with --json the summary is the only
thing on stdout. Exit codes: 0 every group stacked and written, 1 a group
failed or the run was stopped, 2 a usage or file error (nothing to stack,
an output that cannot be written, ...).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import time

PROG = "setiastrosuitepro quickstack"

# Output formats Quick Stack writes: they hold 32-bit float.
_FILE_EXTS = {".fit": "fit", ".fits": "fits", ".fts": "fts", ".xisf": "xisf",
              ".tif": "tif", ".tiff": "tif"}
_FORMATS = ("fits", "xisf", "tif")
_DEPTHS = {"16": "16-bit", "32u": "32-bit unsigned", "32f": "32-bit floating point"}

EPILOG = """\
examples:
  Stack a folder of lights (one file per filter / exposure / size group):
    setiastrosuitepro quickstack -i ./M42/lights -o ./M42/stacks

  Lights, darks and flats in one go (each file sorted by its IMAGETYP card,
  else its file or folder name, as when dropping them on the window):
    setiastrosuitepro quickstack -i ./M42 -o ./stacks

  Calibration given separately: masters, or single frames to make them from:
    setiastrosuitepro quickstack -i ./lights --darks ./darks --flats ./flats -o ./stacks

  One group, straight to a file:
    setiastrosuitepro quickstack -i ./lights/Ha -o M42_Ha.fit

  See the groups and the masters each would use, without stacking:
    setiastrosuitepro quickstack -i ./M42 --list

how it stacks:
  Frames are grouped by target (OBJECT), filter, exposure and frame size, and
  each group of two or more frames becomes one stack. Each frame is aligned by
  position, rotation and scale (meridian flips included), calibrated with the
  group's master dark and flat if there are any, put on the reference's sky
  level, weighted by the stars found in it, and combined as a trimmed mean.
  A target's filters line up on one reference (its largest group's), so its
  stacks come out on the same pixels. Settings come from SASpro: the Stacking
  Suite's star detection and "Use hardware acceleration if available".

output:
  -o FOLDER writes each stack as QuickStack_<target>_<filter>_<N>x<exp>s.fit
  (--format for XISF or TIFF). -o FILE writes the one stack there. A name
  that is taken gets _2, _3, ... unless --overwrite. 32-bit float unless
  --bit-depth says otherwise. Masters made from single frames are not saved.

exit codes: 0 = every group stacked and written, 1 = a group failed or the
run was stopped (Ctrl+C stops between frames), 2 = usage or file error.
"""


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog=PROG,
        description=("Quick Stack: align, calibrate and stack frames in one pass, with the "
                     "same engine as the Quick Stack window. A fast look at a night's data, "
                     "not a replacement for the Stacking Suite."),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=EPILOG)
    g = ap.add_argument_group("frames")
    g.add_argument("-i", "--input", nargs="+", action="extend", required=True, metavar="PATH",
                   help="Light frames, and folders of them (searched with their subfolders; "
                        "Stacking Suite output folders are skipped). Master darks and flats, or "
                        "single dark and flat frames, may be among them: each file goes where its "
                        "IMAGETYP card, else its file or folder name, says. Bias and flat-dark "
                        "frames are left out (Quick Stack does not use them).")
    g.add_argument("--darks", nargs="+", action="extend", default=[], metavar="PATH",
                   help="Master darks, or single dark frames to make masters from in memory "
                        "(per frame size, gain and exposure). Files and folders; taken as darks "
                        "whatever they say. Each group gets the closest match.")
    g.add_argument("--flats", nargs="+", action="extend", default=[], metavar="PATH",
                   help="Master flats, or single flat frames to make masters from in memory "
                        "(per frame size, gain, filter and night). Each group gets the one for "
                        "its filter, from the night nearest its own.")
    g.add_argument("--reference", metavar="FILE",
                   help="The frame to line up on, for its own target. Default: the first frame "
                        "with enough stars in each target's largest group.")
    o = ap.add_argument_group("output")
    o.add_argument("-o", "--output", metavar="PATH",
                   help="A folder (created if needed) for one file per group, or a file name "
                        "(.fit, .fits, .xisf, .tif) when the frames make one group.")
    o.add_argument("--format", choices=_FORMATS,
                   help="File format in an output folder. Default: fits.")
    o.add_argument("--bit-depth", choices=list(_DEPTHS), metavar="DEPTH",
                   help="16, 32u or 32f. Default: 32f (32-bit float).")
    from setiastro.saspro.ops.tool_cli import ROW_ORDERS, ROW_ORDER_HELP
    o.add_argument("--row-order", choices=list(ROW_ORDERS), default="source", metavar="ORDER",
                   help=ROW_ORDER_HELP)
    o.add_argument("--overwrite", action="store_true",
                   help="Replace files that already exist (default: write NAME_2, NAME_3, ...).")
    e = ap.add_argument_group("engine")
    e.add_argument("--cpu", action="store_true",
                   help="Stack on the CPU even when a GPU could be used.")
    e.add_argument("--workers", type=int, default=0, metavar="N",
                   help="CPU worker processes. Default: chosen from the frame size and free memory.")
    r = ap.add_argument_group("reporting")
    r.add_argument("--list", action="store_true",
                   help="List the groups and the masters each would use, then stop. Nothing is "
                        "stacked or written; -o is not needed.")
    r.add_argument("--json", action="store_true",
                   help="Print a machine-readable result on stdout (implies --quiet).")
    r.add_argument("-q", "--quiet", action="store_true", help="Only report errors.")
    r.add_argument("--verbose", action="store_true",
                   help="Also show the image loaders' own lines (a few per frame), on stderr.")
    return ap


class _StdoutHold:
    """Stdout is kept for the result (--json, --list). The image loaders print
    a few lines per frame on it, in this process and in the worker processes,
    which inherit its handle, so for the run the handle itself (not just
    sys.stdout) points at stderr (--verbose) or nowhere."""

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
        except OSError:                 # no usable stdout (a windowed build): nothing to keep clean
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


# ── reporting ────────────────────────────────────────────────────────────────

class _Out:
    """Lines for people on stderr; nothing with --quiet / --json."""

    def __init__(self, quiet: bool):
        self.quiet = quiet
        self._stage = None
        self._t = 0.0
        self._lock = threading.Lock()

    def say(self, line: str) -> None:
        if not self.quiet:
            for part in str(line).rstrip("\n").splitlines() or [""]:
                print(f"   {part}", file=sys.stderr, flush=True)

    def step(self, done: int, total: int, msg: str) -> None:
        """The engine's progress: a new stage at once, its count every 2 s."""
        if self.quiet:
            return
        stage = re.sub(r"\d+", "#", str(msg))
        now = time.monotonic()
        with self._lock:
            if stage == self._stage and now - self._t < 2.0 and not (total and done >= total):
                return
            self._stage, self._t = stage, now
        print(f"   {msg}", file=sys.stderr, flush=True)

    def error(self, line: str) -> None:
        print(f"ERROR: {line}", file=sys.stderr, flush=True)


# ── frames ───────────────────────────────────────────────────────────────────

def _probe_all(paths: list) -> list:
    from concurrent.futures import ThreadPoolExecutor
    from setiastro.saspro import quick_stack_worker as engine
    with ThreadPoolExecutor(8) as ex:
        return list(ex.map(engine.probe_frame, paths))


def _sort_frames(args, out: _Out) -> dict:
    """Lights, masters and single calibration frames, as the window sorts what
    is dropped on it (-i) and what is added as darks or flats (--darks,
    --flats). Returns the pools and what was left out."""
    from setiastro.saspro import quick_stack_worker as engine
    light_paths = engine.collect_frames(args.input)
    dark_paths = engine.collect_frames(args.darks)
    flat_paths = engine.collect_frames(args.flats)
    forced = {os.path.normcase(p) for p in dark_paths + flat_paths}
    light_paths = [p for p in light_paths if os.path.normcase(p) not in forced]
    out.say(f"Reading {len(light_paths) + len(dark_paths) + len(flat_paths)} headers…")
    infos = _probe_all(light_paths + dark_paths + flat_paths)
    n_l, n_d = len(light_paths), len(dark_paths)
    lights, darks, flats, raw_darks, raw_flats = [], [], [], [], []
    left: dict = {}
    for info in infos[:n_l]:
        where = engine.route_file(info)
        if where == "light":
            lights.append(info)
        elif where == "dark":
            darks.append(info)
        elif where == "flat":
            flats.append(info)
        elif where == "dark-frames":
            raw_darks.append(info)
        elif where == "flat-frames":
            raw_flats.append(info)
        else:
            left.setdefault(where, []).append(info.path)
    for kind, chunk in (("dark", infos[n_l:n_l + n_d]), ("flat", infos[n_l + n_d:])):
        for info in chunk:
            if engine.is_master(info):
                (darks if kind == "dark" else flats).append(info)
            else:
                (raw_darks if kind == "dark" else raw_flats).append(info)
    dark_sets = engine.raw_sets(raw_darks, "dark")
    flat_sets = engine.raw_sets(raw_flats, "flat")
    return dict(lights=lights, darks=darks + dark_sets, flats=flats + flat_sets,
                n_master_darks=len(darks), n_master_flats=len(flats),
                n_dark_frames=len(raw_darks), n_flat_frames=len(raw_flats), left=left)


_LEFT_WHY = {
    "bias": "bias frame(s): Quick Stack does not use bias (the master dark holds it)",
    "darkflat": "flat-dark frame(s): Quick Stack does not use them (a master flat should "
                "already be calibrated)",
}


def _report_sort(pools: dict, out: _Out) -> None:
    got = [f"{len(pools['lights'])} light frame(s)"]
    if pools["n_master_darks"]:
        got.append(f"{pools['n_master_darks']} master dark(s)")
    if pools["n_master_flats"]:
        got.append(f"{pools['n_master_flats']} master flat(s)")
    if pools["n_dark_frames"]:
        got.append(f"{pools['n_dark_frames']} dark frame(s) to make master darks from")
    if pools["n_flat_frames"]:
        got.append(f"{pools['n_flat_frames']} flat frame(s) to make master flats from")
    out.say("Found " + ", ".join(got) + ".")
    for kind, paths in pools["left"].items():
        out.say(f"Left out {len(paths)} {_LEFT_WHY.get(kind, kind + ' file(s)')}:")
        for p in paths[:5]:
            out.say(f"    {p}")
        if len(paths) > 5:
            out.say(f"    ... and {len(paths) - 5} more")


# ── output names ─────────────────────────────────────────────────────────────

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


def _free_name(path: str, taken: set, overwrite: bool) -> str:
    """`path`, or NAME_2, NAME_3, ... when it exists (and --overwrite was not
    given) or this run has already written it."""
    base, ext = os.path.splitext(path)
    cand, k = path, 1
    while os.path.normcase(cand) in taken or (os.path.exists(cand) and not overwrite):
        k += 1
        cand = f"{base}_{k}{ext}"
    return cand


def _save(r, path: str, bit_depth: str | None, row_order: str) -> str:
    """File > Save As's own writer, through the process command's document."""
    from setiastro.saspro.process_cli import _document_class, _save_document
    meta = {"source": "QuickStack", "frames_stacked": int(r.used),
            "bit_depth": "32-bit floating point", "is_mono": r.image.ndim == 2,
            "original_header": r.header}
    doc = _document_class()(r.image, meta)
    ro = row_order if row_order in ("top-down", "bottom-up") else None
    return _save_document(doc, path, bit_depth, ro)


# ── main ─────────────────────────────────────────────────────────────────────

def main(argv: list[str] | None = None) -> int:
    from setiastro.saspro.process_cli import _tolerant_streams
    _tolerant_streams()
    args = build_parser().parse_args(argv)
    quiet = bool(args.quiet or args.json)
    out = _Out(quiet)
    t_run = time.perf_counter()

    for p in list(args.input) + list(args.darks) + list(args.flats) + (
            [args.reference] if args.reference else []):
        if not os.path.exists(p):
            out.error(f"does not exist: {p}")
            return 2
    if not args.list and not args.output:
        out.error("-o / --output is needed (a folder, or a file for one group), or --list")
        return 2
    plan = None
    if not args.list:
        try:
            plan = _output_plan(args)
        except ValueError as e:
            out.error(str(e))
            return 2

    from setiastro.saspro.process_cli import _ensure_app
    _ensure_app()                       # the GUI's settings identity: star detection, GPU choice
    held = _StdoutHold(bool(args.verbose))
    held.hold()
    try:
        return _run(args, plan, out, quiet, held, t_run)
    finally:
        held.release()


def _run(args, plan, out: _Out, quiet: bool, held: _StdoutHold, t_run: float) -> int:
    from setiastro.saspro import quick_stack_worker as engine

    pools = _sort_frames(args, out)
    _report_sort(pools, out)
    groups = engine.group_frames(pools["lights"])
    too_small = [g for g in groups if len(g.frames) < 2]
    groups = engine.reference_order([g for g in groups if len(g.frames) >= 2])
    for g in too_small:
        out.say(f"Skipping {g.label}: only one frame")
    if not groups:
        out.error("nothing to stack: each group needs at least two matching frames "
                  "(same target, filter, exposure and frame size)")
        if args.json:
            held.release()
            json.dump({"ok": False, "error": "nothing to stack", "groups": []}, sys.stdout, indent=2)
            sys.stdout.write("\n")
        return 2

    if args.list:
        held.release()
        return _list(groups, too_small, pools, args, out)

    folder, ext, single = plan
    if single and len(groups) > 1:
        out.error(f"-o names one file, but the frames make {len(groups)} groups: give a folder. "
                  "The groups:\n  " + "\n  ".join(g.label for g in groups))
        return 2
    try:
        os.makedirs(folder, exist_ok=True)
    except OSError as e:
        out.error(f"cannot make the output folder {folder}: {e}")
        return 2
    bit_depth = _DEPTHS[args.bit_depth] if args.bit_depth else None
    if bit_depth:
        from setiastro.saspro.doc_manager import _ALLOWED_DEPTHS, _normalize_ext
        allowed = _ALLOWED_DEPTHS.get(_normalize_ext(ext.lstrip(".")))
        if allowed and bit_depth not in allowed:
            out.error(f"{ext.lstrip('.').upper()} cannot hold {bit_depth}")
            return 2

    # Ctrl+C stops between frames, as the window's Cancel does; a second one
    # stops at once.
    stop = threading.Event()
    import signal
    old_int = None
    try:
        def _on_int(_sig, _frm):
            if stop.is_set():
                raise KeyboardInterrupt
            stop.set()
            print("Stopping after the frames in hand (Ctrl+C again to quit at once)…",
                  file=sys.stderr, flush=True)
        old_int = signal.signal(signal.SIGINT, _on_int)
    except Exception:
        old_int = None

    session = None
    if not args.cpu:
        from setiastro.saspro import quick_stack_gpu as gpu
        session = gpu.GpuSession(args.workers)
        session.start()

    taken: set = set()
    records: list = []

    def _stacked(r, g):
        info = g.frames[0]
        name = single or os.path.join(folder, engine.stack_name(info, r.used) + ext)
        path = _free_name(name, taken, bool(args.overwrite))
        rec = {"group": g.label, "target": info.obj, "filter": info.filter,
               "exposure": info.exposure, "frames": len(g.frames), "used": int(r.used),
               "skipped": [{"path": p, "reason": why} for p, why in r.skipped],
               "rotated_180": int(r.flipped), "rms_px": round(float(r.rms), 3),
               "reference": r.ref, "engine": r.engine, "weighted": bool(r.weighted),
               "seconds": round(float(r.seconds), 1), "ok": False}
        try:
            depth = _save(r, path, bit_depth, args.row_order)
            taken.add(os.path.normcase(path))
            rec.update(ok=True, output=path, bit_depth=depth)
            if path != name:
                out.say(f"{os.path.basename(name)} exists: written as {os.path.basename(path)}")
            out.say(f"Saved {path}")
        except Exception as e:
            rec.update(error=f"could not write {path}: {e}", io_error=True)
            out.error(rec["error"])
        records.append(rec)

    def _failed(label, msg):
        records.append({"group": label, "ok": False, "error": msg})
        out.error(f"{label}: {msg}")

    if not quiet:
        print(f"Quick Stack: {len(groups)} group(s)", file=sys.stderr, flush=True)
    try:
        ok, n = engine.stack_groups(
            groups, ref_path=(os.path.normpath(args.reference) if args.reference else None),
            darks=pools["darks"], flats=pools["flats"], workers=max(0, int(args.workers)),
            session=session, log=out.say, progress=out.step, should_stop=stop.is_set,
            on_stacked=_stacked, on_failed=_failed)
    finally:
        if session is not None:
            try:
                session.close()
            except Exception:
                pass
        try:
            engine.forget_made()
        except Exception:
            pass
        if old_int is not None:
            try:
                signal.signal(signal.SIGINT, old_int)
            except Exception:
                pass

    written = sum(1 for r in records if r.get("ok"))
    stopped = stop.is_set() and written < n
    secs = round(time.perf_counter() - t_run, 1)
    held.release()
    if args.json:
        json.dump({"ok": written == n and not stopped, "stopped": stopped, "groups": records,
                   "stacked": written, "total": n,
                   "single_frame_groups": [g.label for g in too_small],
                   "left_out": pools["left"], "seconds": secs},
                  sys.stdout, indent=2, default=str)
        sys.stdout.write("\n")
    elif not quiet:
        tail = " (stopped)" if stopped else ""
        print(f"{written} of {n} group(s) stacked and written in {secs:.0f} s{tail}.",
              file=sys.stderr, flush=True)
    return 0 if (written == n and not stopped) else 1


def _list(groups, too_small, pools, args, out: _Out) -> int:
    """--list: the groups in stacking order and the masters each would get."""
    from setiastro.saspro import quick_stack_worker as engine
    rows = []
    for g in groups:
        f = g.frames[0]
        notes: list = []
        dark = flat = None
        if pools["darks"] or pools["flats"]:
            try:
                choice, notes = engine.pick_masters(f, pools["darks"], pools["flats"])
                dark, flat = choice.dark, choice.flat
            except Exception as e:
                notes = [f"the masters could not be matched ({type(e).__name__}: {e})"]
        rows.append({"group": g.label, "target": f.obj, "filter": f.filter,
                     "exposure": f.exposure, "width": f.width, "height": f.height,
                     "frames": len(g.frames), "dark": dark, "flat": flat, "notes": notes,
                     "name": engine.stack_name(f, len(g.frames))})
    if args.json:
        json.dump({"groups": rows, "single_frame_groups": [g.label for g in too_small],
                   "left_out": pools["left"]}, sys.stdout, indent=2, default=str)
        sys.stdout.write("\n")
        return 0
    for i, row in enumerate(rows, 1):
        print(f"[{i}/{len(rows)}] {row['group']}: {row['frames']} frames -> {row['name']}")
        if pools["darks"] or pools["flats"]:
            # A master made from single frames is named for them, not a file.
            print(f"      dark: {os.path.basename(row['dark']) if row['dark'] else 'none'}")
            print(f"      flat: {os.path.basename(row['flat']) if row['flat'] else 'none'}")
        else:
            print("      no darks or flats given: not calibrated")
        for line in row["notes"]:
            print(f"      {line}")
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
