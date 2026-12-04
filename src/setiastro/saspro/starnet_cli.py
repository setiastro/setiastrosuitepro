# src/setiastro/saspro/starnet_cli.py
"""The StarNet program SASpro runs, and its command line.

One place for Remove Stars (its dialog and presets), comet stacking and the
array-in / array-out helper. Each had its own copy, and they drifted: comet
stacking always sent the StarNet++ v2 command line on Windows and Linux, so
StarNet2 2.5+ failed there, and it wrote its files into the StarNet folder.

Settings: paths/starnet (Settings > Preferences > StarNet executable) is the
one that counts; starnet/exe_path is the older key, read only when Preferences
has none. Before 2.1.4 the old key was read first, so a program picked once in
Remove Stars beat every later change in Preferences. Both are written together
now.

Two StarNet command lines exist, under overlapping file names:
  StarNet++ v2 (TensorFlow):  starnet++ in.tif out.tif 256
                              (an old macOS build named starnet2 took --input/--output)
  StarNet2 2.5+ (ONNX):       starnet2 -i in.tif -o out.tif -s 256

The program may be a wrapper: a shell script or .bat that sets up a GPU
runtime and then runs StarNet (a user's AMD/MIGraphX one execs
/opt/StarNetv2CLI/starnet2), or a symlink. SASpro runs it as given, so the
wrapper does its setup, but takes the command-line style from the StarNet
program behind it and runs in that program's folder: classic StarNet++ loads
its weights from the working folder.
"""
from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess

SETTINGS_KEYS = ("paths/starnet", "starnet/exe_path")

V25 = "v25"     # StarNet2 2.5+: -i / -o / -s
V2 = "v2"       # StarNet++ v2: positional in out stride


def clean_path(p) -> str:
    """A path as typed or pasted: no quotes round it, ~ and $VARS expanded."""
    s = str(p or "").strip().strip('"').strip("'").strip()
    if not s:
        return ""
    return os.path.expandvars(os.path.expanduser(s))


def resolve_program(p) -> str:
    """The program a setting names: an existing file, or a bare command name
    found on PATH (a wrapper in ~/.local/bin, say). '' when there is none."""
    s = clean_path(p)
    if not s:
        return ""
    if os.path.isfile(s):
        return s
    if not os.path.dirname(s):
        hit = shutil.which(s)
        if hit:
            return hit
    return ""


def _setting(settings, key: str) -> str:
    try:
        v = settings.value(key, "", type=str)
    except Exception:
        try:
            v = settings.value(key, "")
        except Exception:
            v = ""
    return v.strip() if isinstance(v, str) else ""


def configured_program(settings) -> tuple[str, str]:
    """(program to run, or '' if none is usable; the path as set, for messages).
    Preferences' key decides when it is set, even when it names nothing that
    exists (then the caller asks, rather than running another StarNet than the
    one Preferences shows). The old key is used only when Preferences has none."""
    if settings is None:
        return "", ""
    for key in SETTINGS_KEYS:
        raw = _setting(settings, key)
        if raw:
            return resolve_program(raw), raw
    return "", ""


def remember_program(settings, exe: str) -> None:
    """Store a program picked in a file dialog under both keys, so they agree."""
    if settings is None:
        return
    for key in SETTINGS_KEYS:
        try:
            settings.setValue(key, exe)
        except Exception:
            pass


# -- wrappers and symlinks ---------------------------------------------------
_SCRIPT_EXTS = (".sh", ".bash", ".zsh", ".command", ".bat", ".cmd")
_TOKEN = re.compile(r'"([^"]+)"|\'([^\']+)\'|(\S+)')


def _is_script(path: str) -> bool:
    if path.lower().endswith(_SCRIPT_EXTS):
        return True
    try:
        with open(path, "rb") as f:
            return f.read(2) == b"#!"
    except OSError:
        return False


def _is_program(path: str) -> bool:
    if not os.path.isfile(path):
        return False
    if os.name == "nt":
        return path.lower().endswith((".exe", ".bat", ".cmd"))
    return os.access(path, os.X_OK)


def wrapped_program(exe: str, _depth: int = 0) -> str:
    """The StarNet program behind exe: through symlinks, and through a wrapper
    script to the last StarNet program it names by full path (followed through
    up to three wrappers). exe's real path when it is the program, or when the
    script names none (it may build the path from its own variables)."""
    real = os.path.realpath(exe)
    if _depth >= 3 or not _is_script(real):
        return real
    try:
        with open(real, "r", encoding="utf-8", errors="replace") as f:
            text = f.read(65536)
    except OSError:
        return real
    found = ""
    for line in text.splitlines():
        s = line.strip()
        low = s.lower()
        if not s or s.startswith("#") or low.startswith(("rem ", "::", "@rem ")):
            continue
        for m in _TOKEN.finditer(s):
            tok = next(g for g in m.groups() if g is not None)
            if "starnet" not in os.path.basename(tok).lower():
                continue
            cand = os.path.expandvars(os.path.expanduser(tok))
            if (os.path.isabs(cand) and _is_program(cand)
                    and os.path.realpath(cand) != real):
                found = cand
    return wrapped_program(found, _depth + 1) if found else real


# -- which StarNet ------------------------------------------------------------
_probe_cache: dict = {}


def _probe_version(exe: str) -> str:
    """Ask the program (through its wrapper, so the wrapper's setup applies):
    StarNet2 2.5+ answers --version; StarNet++ v2 takes it for an input file."""
    try:
        st = os.stat(exe)
        key = (os.path.realpath(exe), st.st_mtime, st.st_size)
    except OSError:
        key = (exe, None, None)
    if key in _probe_cache:
        return _probe_cache[key]
    version = V2
    try:
        r = subprocess.run([exe, "--version"], capture_output=True, text=True, timeout=8)
        out = (r.stdout or "") + (r.stderr or "")
        # New version reports "StarNet2 v2.5.x"
        if "2.5" in out or "onnx" in out.lower() or "-i " in out or "--input" in out:
            version = V25
    except Exception:
        pass
    _probe_cache[key] = version
    return version


def starnet_version(exe: str) -> str:
    """V25 (StarNet2 2.5+) or V2 (classic StarNet++ v2): by the file name of
    the program behind exe, else by asking it."""
    name = os.path.basename(wrapped_program(exe)).lower()
    # New 2.5+ CLI uses 'starnet2' as the binary name
    if "starnet2" in name and "++" not in name:
        return V25
    # Classic v2 uses 'starnet++' or 'starnetv2' etc.
    if "++" in name or "starnetv2" in name:
        return V2
    return _probe_version(exe)


def command(exe: str, in_path: str, out_path: str, *, stride: int = 256):
    """(argv, working folder, a line for the log) for one StarNet run."""
    target = wrapped_program(exe)
    version = starnet_version(exe)
    name = os.path.basename(target).lower()
    if version == V25:
        argv = [exe, "-i", in_path, "-o", out_path, "-s", str(stride)]
        style = "StarNet2 2.5+ (-i/-o/-s)"
    elif platform.system() == "Darwin" and "starnet2" in name:
        # old macOS starnet2 variant used --input/--output
        argv = [exe, "--input", in_path, "--output", out_path]
        style = "old macOS starnet2 (--input/--output)"
    elif platform.system() == "Darwin":
        argv = [exe, in_path, out_path]
        style = "StarNet++ v2 (in out)"
    else:
        argv = [exe, in_path, out_path, str(stride)]
        style = "StarNet++ v2 (in out stride)"
    cwd = os.path.dirname(target) or os.path.dirname(exe) or os.getcwd()
    via = f" (runs {target})" if target != os.path.realpath(exe) else ""
    note = f"StarNet program: {exe}{via}; {style} command line"
    return argv, cwd, note
