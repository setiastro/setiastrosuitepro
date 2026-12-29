# src/setiastro/saspro/cli.py
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# macOS: hold OpenBLAS to one thread, as gui_entry.py does for the GUI.
# Multithreaded OpenBLAS in the Mac builds hangs, crashes, and draws red/blue
# lines after ADBE / SRGC (fixed for Mike 2026-12-09). This module is the
# headless entry for both `setiastrosuitepro <command>` and the `cosmicclarity`
# script, and nothing above this line loads numpy, so the setting is read when
# OpenBLAS loads. setdefault, so a user's own value still wins.
if sys.platform == "darwin":
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")


# ───────────────────────────────────────────────────────────────
# GUI dispatch (you already have a main entrypoint elsewhere)
# ───────────────────────────────────────────────────────────────
def _launch_gui(open_paths: list[str] | None = None) -> int:
    """
    Launch SASpro GUI. If open_paths provided, open them on startup.
    Implement this using your existing __main__.py entrypoint / main_window logic.
    """
    from setiastro.saspro.gui_entry import main as gui_main
    return int(gui_main(open_paths) or 0)


def _looks_like_path_token(tok: str) -> bool:
    if not tok or tok.startswith("-"):
        return False
    try:
        p = Path(tok)
        return p.exists()
    except Exception:
        return False


# ───────────────────────────────────────────────────────────────
# Top-level help
# ───────────────────────────────────────────────────────────────
HELP_TOKENS = {"-h", "--help", "--h", "-help", "help", "-?", "/?", "/h"}
VERSION_TOKENS = {"--version", "version"}


def _cc_subcommands() -> list[str]:
    """Read the CC subcommand list off its own parser so it cannot drift."""
    try:
        for a in build_cc_parser()._actions:
            if isinstance(a, argparse._SubParsersAction):
                return sorted(a.choices)
    except Exception:
        pass
    return ["both", "correct", "darkstar", "denoise", "dust", "licence", "license",
            "planetary", "satellite", "sharpen", "superres"]


def _process_tools() -> list[str]:
    """The process tool names, read off its own table so they cannot drift."""
    try:
        from setiastro.saspro.process_cli import all_tools
        return sorted(all_tools())
    except Exception:
        return []


def _version_string() -> str:
    # The app's own answer first (build_info in a frozen build, then the install record, then
    # pyproject): the install record alone is stale in a frozen build made from an old editable
    # install, where 2.3.2 answered --version with 1.23.2.
    try:
        from setiastro.saspro.versioning import get_app_version
        v = get_app_version()
        if isinstance(v, str) and v and v != "0.0.0":
            return v
    except Exception:
        pass
    for mod, attrs in (("setiastro.saspro.versioning",
                        ("__version__", "VERSION", "version")),
                       ("setiastro.saspro", ("__version__",))):
        try:
            m = __import__(mod, fromlist=["*"])
            for a in attrs:
                v = getattr(m, a, None)
                if isinstance(v, str) and v:
                    return v
        except Exception:
            pass
    try:
        from importlib.metadata import version
        return version("setiastrosuitepro")
    except Exception:
        return "unknown"


def top_level_help() -> str:
    # Wrapped rather than joined: the list is generated from the CC parser, so
    # it grows every time a subcommand is added and would otherwise run off
    # the page. The whole line is wrapped, label included, because the label
    # takes 13 of the first line's columns.
    import textwrap
    cc = textwrap.fill(f"Subcommands: {', '.join(_cc_subcommands())}",
                       width=78, initial_indent=" " * 15,
                       subsequent_indent=" " * 15).lstrip()
    tools = textwrap.fill(f"Tools: {', '.join(_process_tools())}",
                          width=78, initial_indent=" " * 15,
                          subsequent_indent=" " * 15).lstrip()
    return f"""Seti Astro Suite Pro \u2014 command line

USAGE
  setiastrosuitepro                          launch the GUI
  setiastrosuitepro IMAGE [IMAGE ...]        launch the GUI with files opened
  setiastrosuitepro <command> [options]      run a command headlessly
  setiastrosuitepro <command> --help         full options for that command
  setiastrosuitepro help <command|tool>      the same, e.g. "help solve", "help abe"
  setiastrosuitepro --run-script SCRIPT.py   run a script in the SASpro that is open

COMMANDS
  solve        Plate-solve images. In-house Gaia solver (blind or seeded),
               falling back to ASTAP and Astrometry.net. Blind solving needs no
               coordinates at all \u2014 it identifies the field from the star
               pattern using a quad index built from your local Gaia data.
               Can write its result as a .wcs sidecar or an ASTAP-style .ini,
               so it can stand in for ASTAP in imaging software.
               Aliases: platesolve

  cc           Cosmic Clarity image processing, in-process.
               {cc}
               These may be run directly, with or without the leading "cc".
               --ai-version AI5 runs Cosmic Clarity 5 (sharpen, correct,
               denoise, both, superres, darkstar); "cc licence" unlocks it
               on this computer with the key from your member page.
               Aliases: cosmicclarity

  process      Run SASpro's own processing tools on image files, with the
               same code and preset keys as the app's shortcuts: one image,
               a folder (--batch), or several tools in one pass (pipeline).
               {tools}
               "process list" describes each tool; "process TOOL --help"
               gives its options and examples.

  quickstack   Quick Stack from the command line: align, calibrate and stack
               frames in one pass, one stack per target / filter / exposure /
               size group, on the GPU when there is one. Lights, masters and
               single dark / flat frames can be given together.
               Aliases: quick-stack

  stack        The Stacking Suite's Run Full Pipeline: build the masters,
               calibrate, register (every registration Set) and integrate,
               with your Stacking Suite settings (a copy; this run's options
               change the copy only). Questions the window would ask are
               answered as the pipeline leans and printed (--strict stops).
               Aliases: stacking-suite

  mosaic       Mosaic Master's Build: plate-solve, place, brightness-match
               and blend panels, one mosaic per filter on one canvas, or
               stack Seestar / smart-telescope frames into one (--robotic),
               with your Mosaic Master settings (a copy; this run's options
               change the copy only). Questions are answered as the window
               recommends and printed (--strict stops).
               Aliases: mosaic-master

  report       Write a diagnostics report (versions, paths, GPU, libraries).
               Attach its output to bug reports.

  --run-script SCRIPT.py
               Run a Python script in the SASpro that is already open, on the
               image you are looking at, as the Scripts menu does: run(ctx)
               on the GUI thread, dialogs allowed. Read from disk each time.
               The command stays until the script is done; print() and
               ctx.log() come back on stdout a line at a time, a traceback on
               stderr. "--run-script --help" lists its exit codes.

EXAMPLES
  Solve one image, writing a new FITS:
    setiastrosuitepro solve -i light.fits -o light_solved.fits

  Solve with no coordinates in the header (blind):
    setiastrosuitepro solve -i unknown.fits -o solved.fits

  The header has coordinates but they are WRONG:
    setiastrosuitepro solve -i light.fits --in-place --force-blind

  Solve a whole folder, machine-readable output:
    setiastrosuitepro solve -i ./lights -o ./solved --batch --json

  Write a .wcs sidecar and leave the image untouched:
    setiastrosuitepro solve -i light.fit --wcs-only

  Write an ASTAP-style .ini instead — what N.I.N.A. and other
  ASTAP-driven software read a solve back from:
    setiastrosuitepro solve -i light.fit --ini-only

  Which blind-solve index layers are built:
    setiastrosuitepro solve --index-status

  Denoise an image on the GPU:
    setiastrosuitepro cc denoise -i in.tif -o out.tif --denoise-luma 0.6

  Unlock Cosmic Clarity 5 on this computer, then sharpen with it:
    setiastrosuitepro cc licence --key-file ai5_licence.txt
    setiastrosuitepro cc sharpen -i in.fit -o out.fit --ai-version AI5

  Stretch an image:
    setiastrosuitepro process stat_stretch -i stack.fits -o stretched.fits --target-median 0.2

  Remove the gradient from every image in a folder:
    setiastrosuitepro process abe -i ./stacks -o ./abe --batch --degree 3

  Several tools in one pass (steps.json in Function Bundle form):
    setiastrosuitepro process pipeline -i stack.fits -o final.tif --steps steps.json

  Colour-calibrate with SPCC or SSSC (options left out: the window's settings):
    setiastrosuitepro process spcc -i stack.fits -o spcc.fits
    setiastrosuitepro process sssc -i stack.fits -o sssc.fits

  Split a dual-band colour stack into its two lines (m16_Ha.fits, m16_OIII.fits):
    setiastrosuitepro process nbextract -i duoband.fits -o m16.fits

  Quick Stack a night's lights with their darks and flats, one file per group:
    setiastrosuitepro quickstack -i ./lights --darks ./darks --flats ./flats -o ./stacks

  The Stacking Suite's Full Pipeline on a night's frames, into a stacking folder:
    setiastrosuitepro stack -i ./M42 -o ./M42/stacking

  A mosaic from a folder of panels (one file per filter):
    setiastrosuitepro mosaic -i ./panels -o ./mosaic

  One tool's options and examples:
    setiastrosuitepro process wavescale_hdr --help

  Diagnostics for a bug report:
    setiastrosuitepro report --save

NOTES
  Exit codes are 0 on success, 1 when the work failed, 2 for a usage or I/O
  error, so these commands can be driven from a script.

  Run "setiastrosuitepro <command> --help" for the full option list of any
  command \u2014 this page is only the overview. -h, --help, -help, --h, -?, /?
  and "help" all work, here and after any command or tool.
"""


def _print_top_level_help(stream=None) -> int:
    (stream or sys.stdout).write(top_level_help())
    return 0


# ───────────────────────────────────────────────────────────────
# Existing CC CLI
# ───────────────────────────────────────────────────────────────
def _progress_print(done: int, total: int) -> bool:
    pct = int(0 if total <= 0 else (100 * done / total))
    print(f"PROGRESS: {pct}%", flush=True)
    return True


def build_cc_parser() -> argparse.ArgumentParser:
    # Derived from the specs in tool_specs/cc.py: options, defaults and choices live there.
    from setiastro.saspro.ops.tool_cli import build_command_parser
    from setiastro.saspro.tool_specs.cc import CC_COMMANDS
    ap = build_command_parser(
        "setiastrosuitepro cc", "SetiAstro Cosmic Clarity (in-process) CLI", CC_COMMANDS)
    _add_cc_licence_parser(ap)
    return ap


# `cc licence` is not an image command (no input or output file), so it is not a ToolSpec.
_LICENCE_CMDS = ("licence", "license")


def _add_cc_licence_parser(ap: argparse.ArgumentParser) -> None:
    sub = next(a for a in ap._actions if isinstance(a, argparse._SubParsersAction))
    p = sub.add_parser(
        "licence", aliases=["license"],
        help="Cosmic Clarity 5 (AI5): enter or remove the licence key, download the models, show the status",
        description=(
            "Cosmic Clarity 5 (AI5) on this computer. With no option it shows whether AI5 is licensed and "
            "whether its models are downloaded. The key is checked on this computer; entering it sends "
            "nothing anywhere. Only the model download uses the network."),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "examples:\n"
            "  setiastrosuitepro cc licence                         status\n"
            "  setiastrosuitepro cc licence --key-file key.txt      save the key, download the models\n"
            "  setiastrosuitepro cc licence --download              get new or missing AI5 models\n"
            "  setiastrosuitepro cc licence --remove                forget the key on this computer\n"
            "\n"
            "then:  setiastrosuitepro cc sharpen -i in.fit -o out.fit --ai-version AI5\n"
            "\n"
            "exit codes: 0 = done (status alone: licensed and the models are here), 1 = not licensed, models\n"
            "missing, or the key or download failed, 2 = usage or file error.\n"
            "\n"
            "licence terms: https://www.setiastro.com/cosmic-clarity-ai5-terms"))
    g = p.add_mutually_exclusive_group()
    g.add_argument("--key", metavar="KEY",
                   help="The licence key from your member page (it starts with SASPRO-AI5). "
                        "Use - to read it from standard input.")
    g.add_argument("--key-file", metavar="FILE",
                   help="A text file that holds the key (the member page's Save as a file). "
                        "Keeps the key out of the shell history.")
    g.add_argument("--remove", action="store_true",
                   help="Forget the licence on this computer. The downloaded models stay; they cannot "
                        "be used without a key.")
    p.add_argument("--download", action="store_true",
                   help="Download the AI5 models, or bring them up to the current release. "
                        "Runs by itself after --key / --key-file.")
    p.add_argument("--no-download", action="store_true",
                   help="With --key / --key-file: save the key only.")
    p.add_argument("--json", action="store_true", help="Print the status as JSON.")


def _run_cc_licence(args) -> int:
    from setiastro.saspro import ai5_license as lic

    def _status() -> dict:
        st = lic.status()
        return {"licensed": bool(st.get("licensed")), "licensed_to": st.get("name"),
                "models_ready": bool(st.get("models_ready")), "release": st.get("release"),
                "models": list(st.get("models") or []), "folder": st.get("folder")}

    def _show(st: dict) -> None:
        if args.json:
            import json
            print(json.dumps(st, indent=2), flush=True)
            return
        print("Cosmic Clarity 5 (AI5)")
        print("  Licence: " + (f"licensed to {st['licensed_to']}" if st["licensed"]
                               else "not licensed on this computer"))
        if st["models_ready"]:
            print(f"  Models:  release {st['release']}, {len(st['models'])} models, in {st['folder']}")
        else:
            print(f"  Models:  not downloaded (folder: {st['folder']})")
        if not st["licensed"]:
            print("  Enter the key from your member page:  setiastrosuitepro cc licence --key-file FILE")
        elif not st["models_ready"]:
            print("  Download the models:  setiastrosuitepro cc licence --download")
        else:
            print("  Use it with --ai-version AI5 (sharpen, correct, denoise, both, superres, darkstar) "
                  "or the dust and planetary commands.")
        sys.stdout.flush()

    acted = False
    try:
        if args.remove:
            lic.clear_licence()
            acted = True
            if not args.json:
                print("The AI5 licence was removed from this computer.")
        text = None
        if args.key_file:
            try:
                text = Path(args.key_file).read_text(encoding="utf-8", errors="ignore")
            except OSError as e:
                print(f"ERROR: could not read {args.key_file}: {e}", file=sys.stderr, flush=True)
                return 2
        elif args.key:
            text = sys.stdin.read() if args.key == "-" else args.key
        if text is not None:
            info = lic.save_licence(text)
            acted = True
            if not args.json:
                print(f"Licence saved. Licensed to {info['name']}.", flush=True)
        if args.download or (text is not None and not args.no_download):
            last = {"pct": -1, "text": ""}

            def _prog(done, total, line):
                if line and line != last["text"]:
                    last["text"] = line
                    print(line, flush=True)
                if total:
                    pct = int(100 * done / total)
                    if pct != last["pct"]:
                        last["pct"] = pct
                        print(f"PROGRESS: {pct}%", flush=True)

            out = lic.sync_models(progress=None if args.json else _prog)
            acted = True
            if not args.json:
                print(f"AI5 models: release {out['release']}, {out['downloaded']} file(s) downloaded.",
                      flush=True)
    except KeyboardInterrupt:
        print("Stopped. What arrived is kept: run the command again to carry on.", file=sys.stderr, flush=True)
        return 1
    except lic.Ai5Error as e:
        print(f"ERROR: {e}", file=sys.stderr, flush=True)
        if getattr(e, "detail", ""):
            print(f"  details: {e.detail}", file=sys.stderr, flush=True)
        return 1

    st = _status()
    _show(st)
    return 0 if (acted or (st["licensed"] and st["models_ready"])) else 1


def _run_cc(argv: list[str]) -> int:
    # Parse FIRST. argparse exits during parse_args for --help and for a bad
    # option, so importing the engine above this line made `cc --help` pay for
    # loading torch, and made it fail outright on an install where the engine
    # is missing -- printing help is exactly when you can least afford that.
    args = build_cc_parser().parse_args(argv)
    if args.cmd in _LICENCE_CMDS:
        return _run_cc_licence(args)

    _numba_bootstrap()
    from setiastro.saspro.ops.tool_cli import preset_from_args
    from setiastro.saspro.tool_specs.cc import CC_BY_COMMAND

    spec = CC_BY_COMMAND.get(args.cmd)
    if spec is None:
        raise RuntimeError(f"Unknown cmd: {args.cmd}")

    inp = str(Path(args.input))
    out = str(Path(args.output))
    preset = preset_from_args(spec, args)

    try:
        spec.cli.engine(inp, out, preset, progress_cb=_progress_print,
                        row_order=getattr(args, "row_order", "source"))
        return 0
    except RuntimeError as e:
        msg = str(e)
        print(f"ERROR: {msg}", file=sys.stderr, flush=True)
        if type(e).__name__ == "AI5NotReady":       # its message names the app's window; here it is:
            print('       From the command line: "setiastrosuitepro cc licence" shows what is missing, '
                  'and --key-file / --download fix it.', file=sys.stderr, flush=True)
        return 2
    except Exception as e:
        # A Cosmic Clarity 5 licence or model problem: its message is already plain words.
        from setiastro.saspro.ai5_license import Ai5Error
        if not isinstance(e, Ai5Error):
            raise
        print(f"ERROR: {e}", file=sys.stderr, flush=True)
        return 2


def _numba_bootstrap() -> None:
    """Pick numba's threading layer the way gui_entry does, before a headless
    command runs its first numba kernel. Without it these commands got numba's
    built-in choice: omp in the Intel Mac DMG, where omp next to torch's OpenMP
    hangs AI5, and TBB on Windows + Python 3.14, where TBB crashes. Never lets a
    failure here stop the command."""
    try:
        import importlib
        importlib.import_module("setiastro.saspro.numba_bootstrap")   # runs on import
    except Exception:
        pass


def _run_process(argv: list[str]) -> int:
    _numba_bootstrap()
    from setiastro.saspro.process_cli import main as process_main
    return int(process_main(argv))


def _run_solve(argv: list[str]) -> int:
    _numba_bootstrap()
    from setiastro.saspro.plate_solve_cli import main as solve_main
    return int(solve_main(argv))


QUICKSTACK_NAMES = ("quickstack", "quick-stack")


def _run_quickstack(argv: list[str]) -> int:
    _numba_bootstrap()
    from setiastro.saspro.quick_stack_cli import main as quickstack_main
    return int(quickstack_main(argv))


STACK_NAMES = ("stack", "stacking-suite")


def _run_stack(argv: list[str]) -> int:
    _numba_bootstrap()
    from setiastro.saspro.stacking_suite_cli import main as stack_main
    return int(stack_main(argv))


MOSAIC_NAMES = ("mosaic", "mosaic-master")


def _run_mosaic(argv: list[str]) -> int:
    _numba_bootstrap()
    from setiastro.saspro.mosaic_cli import main as mosaic_main
    return int(mosaic_main(argv))


def build_report_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="setiastrosuitepro report",
        description="Generate a SASpro diagnostics report",
    )
    ap.add_argument(
        "--save",
        action="store_true",
        help="Also save the report to the default support/reports folder.",
    )
    ap.add_argument(
        "--output",
        help="Write the report to an explicit path.",
    )
    return ap


def _run_report(argv: list[str]) -> int:
    args = build_report_parser().parse_args(argv)

    from setiastro.saspro.diagnostics import collect_diagnostics, write_report

    report = collect_diagnostics()
    sys.stdout.write(report.markdown)
    if args.save or args.output:
        path = write_report(report.markdown, output_path=args.output)
        print(f"[report] wrote diagnostics report to: {path}", file=sys.stderr, flush=True)
    return 0


def _help_for(rest: list[str]) -> int:
    """`setiastrosuitepro help <command|tool> [...]`: that thing's own help."""
    target = rest[0].lower()
    if target == "process":
        return _run_process(["help", *rest[1:2]])
    if target in ("solve", "platesolve"):
        return _run_solve(["--help"])
    if target in QUICKSTACK_NAMES:
        return _run_quickstack(["--help"])
    if target in STACK_NAMES:
        return _run_stack(["--help"])
    if target in MOSAIC_NAMES:
        return _run_mosaic(["--help"])
    if target == "report":
        return _run_report(["--help"])
    if target in ("cc", "cosmicclarity"):
        return _run_cc(["--help"] if len(rest) < 2 else [rest[1], "--help"])
    if target in set(_cc_subcommands()):
        return _run_cc([target, "--help"])
    if target in ("pipeline", "list"):
        return _run_process([target, "--help"])
    try:
        from setiastro.saspro.process_cli import resolve_tool
        if resolve_tool(target) is not None:
            return _run_process([target, "--help"])
    except Exception:
        pass
    print(f"setiastrosuitepro: no command or tool named {rest[0]!r}\n", file=sys.stderr)
    _print_top_level_help(sys.stderr)
    return 2


def tolerant_console() -> None:
    """Never let a print fail on an encoding.

    Redirected to a file or a pipe on Windows, stdout encodes in the ANSI code
    page (cp1252), which has no σ, → or ✓: printing one raised
    UnicodeEncodeError, and inside the Gaia solver's try block that came back
    as "star detection failed". Keep the encoding; escape what it can't hold.
    """
    for stream in (sys.stdout, sys.stderr):
        try:
            if stream is not None and hasattr(stream, "reconfigure"):
                stream.reconfigure(errors="backslashreplace")
        except Exception:
            pass


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    tolerant_console()

    # Same trust-store bootstrap the GUI entry does, because the headless
    # paths reach the network too (plate solving, catalogue pulls). Cheap,
    # idempotent, and a no-op once the GUI entry has already run it.
    try:
        from setiastro.saspro import ssl_bootstrap
        ssl_bootstrap.apply()
    except Exception:
        pass

    if not argv:
        return _launch_gui()

    head = argv[0].lower()

    # Top-level help must be checked BEFORE the CC aliases: "--help" used to
    # reach the Cosmic Clarity parser, which advertised only the CC commands
    # as though they were the whole CLI. "--h" matched nothing at all and fell
    # through to launching the GUI.
    if head in HELP_TOKENS and len(argv) == 1:
        return _print_top_level_help()

    # "help solve", "--help abe", "-? process"
    if head in HELP_TOKENS and len(argv) > 1:
        return _help_for(argv[1:])

    # Any help spelling after a command means --help to its parser; argparse
    # would read "--h" as an ambiguous abbreviation and "/?" as a stray
    # argument. ("help" stays literal there: it could be an option's value.
    # process handles its own.)
    if head in {"solve", "platesolve", "report", "cc", "cosmicclarity", *QUICKSTACK_NAMES,
                *STACK_NAMES, *MOSAIC_NAMES} \
            | set(_cc_subcommands()):
        argv = [argv[0], *("--help" if a in HELP_TOKENS - {"help"} else a for a in argv[1:])]
        if len(argv) == 2 and argv[1] == "help":     # "solve help": nothing else it could mean
            argv[1] = "--help"

    if head in VERSION_TOKENS and len(argv) == 1:
        print(f"Seti Astro Suite Pro {_version_string()}")
        return 0

    if argv and argv[0].lower() in ("cc", "cosmicclarity"):
        return _run_cc(argv[1:] or ["--help"])

    if argv and argv[0].lower() in ("solve", "platesolve"):
        return _run_solve(argv[1:])

    if argv and argv[0].lower() == "report":
        return _run_report(argv[1:])

    if argv and argv[0].lower() == "process":
        return _run_process(argv[1:])

    if head in QUICKSTACK_NAMES:
        return _run_quickstack(argv[1:] or ["--help"])

    if head in STACK_NAMES:
        return _run_stack(argv[1:] or ["--help"])

    if head in MOSAIC_NAMES:
        return _run_mosaic(argv[1:] or ["--help"])

    # "benchmark" is reserved in __main__.CLI_SUBCOMMANDS but has no headless
    # implementation (the benchmark runs from the GUI's Benchmark dialog).
    # Say so and exit instead of falling through to launching the GUI.
    if head == "benchmark":
        print("setiastrosuitepro: 'benchmark' is not available from the command line "
              "(use the Benchmark dialog in the GUI).", file=sys.stderr)
        return 2

    if _looks_like_path_token(argv[0]):
        paths = [str(Path(a)) for a in argv if _looks_like_path_token(a)]
        return _launch_gui(open_paths=paths)

    if head in set(_cc_subcommands()) | HELP_TOKENS:
        return _run_cc(argv)

    # A leading dash is a flag, never a file. Opening the GUI on an unknown
    # flag loses the typo silently and looks like the command was accepted.
    if head.startswith("-"):
        print(f"setiastrosuitepro: unknown option: {argv[0]}\n", file=sys.stderr)
        _print_top_level_help(sys.stderr)
        return 2

    return _launch_gui()


if __name__ == "__main__":
    raise SystemExit(main())