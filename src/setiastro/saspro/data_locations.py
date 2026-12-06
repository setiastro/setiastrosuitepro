# src/setiastro/saspro/data_locations.py
# SetiAstro Suite Pro - Copyright (c) Franklin Marek (www.setiastro.com)
"""
Where SASpro keeps its two big downloads: the GPU runtime (the PyTorch venv)
and the AI models. By default both live under the per-user data folder
(%LOCALAPPDATA%\\SASpro on Windows); a user short of space can move either
one, from Settings.

The choice is kept in a small JSON file at the default folder, never in
QSettings: spawned workers, the command line and the frozen start-up path
must all resolve the same folders, and some of them never touch Qt. Standard
library only, so it can be imported from anywhere, early.

Keys in locations.json:
  models_dir           a folder chosen for the models (absent = default)
  runtime_dir          a folder chosen for the runtime base, the folder that
                       holds py312/, py313/, ... (absent = default)
  pending_runtime_delete
                       a runtime base the runtime was moved away from; its
                       py3*/ folders are deleted on the next start, once
                       nothing has loaded them (Windows locks loaded DLLs)
"""
from __future__ import annotations

import json
import os
import platform
import re
import shutil
from pathlib import Path

MODELS = "models_dir"
RUNTIME = "runtime_dir"
PENDING_RUNTIME_DELETE = "pending_runtime_delete"

_cache: dict = {"key": None, "data": {}}


def default_root() -> Path:
    """The per-user SASpro data folder. locations.json always lives here."""
    sysname = platform.system()
    if sysname == "Windows":
        base = Path(os.getenv("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
    elif sysname == "Darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path(os.getenv("XDG_DATA_HOME") or (Path.home() / ".local" / "share"))
    return base / "SASpro"


def default_runtime_base() -> Path:
    return default_root() / "runtime"


def locations_file() -> Path:
    return default_root() / "locations.json"


def read_locations() -> dict:
    """The stored choices; {} when there are none. Cached on the file's
    size and time, because models_root() asks once per model file."""
    p = locations_file()
    try:
        st = p.stat()
        key = (st.st_size, st.st_mtime_ns)
    except OSError:
        _cache["key"], _cache["data"] = None, {}
        return {}
    if key != _cache["key"]:
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                data = {}
        except Exception:
            data = {}
        _cache["key"], _cache["data"] = key, data
    return dict(_cache["data"])


def get_location(key: str) -> str | None:
    v = read_locations().get(key)
    return v.strip() if isinstance(v, str) and v.strip() else None


def set_location(key: str, path: str | os.PathLike | None) -> None:
    """Store a folder for `key`, or forget it (None). Written whole and
    swapped in, so a crash never leaves half a file."""
    data = read_locations()
    if path:
        data[key] = str(Path(path))
    else:
        data.pop(key, None)
    p = locations_file()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, p)
    _cache["key"] = None


# ── folder checks shared by the two moves ───────────────────────────────────
def same_folder(a: str | os.PathLike, b: str | os.PathLike) -> bool:
    try:
        return os.path.normcase(str(Path(a).resolve())) == os.path.normcase(str(Path(b).resolve()))
    except OSError:
        return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


def same_or_nested(a: str | os.PathLike, b: str | os.PathLike) -> bool:
    """True when a and b are the same folder or one holds the other."""
    try:
        pa, pb = Path(a).resolve(), Path(b).resolve()
    except OSError:
        pa, pb = Path(os.path.abspath(a)), Path(os.path.abspath(b))
    na = os.path.normcase(str(pa)).rstrip("\\/") + os.sep
    nb = os.path.normcase(str(pb)).rstrip("\\/") + os.sep
    return na.startswith(nb) or nb.startswith(na)


def folder_is_writable(folder: str | os.PathLike) -> bool:
    try:
        Path(folder).mkdir(parents=True, exist_ok=True)
        probe = Path(folder) / f".saspro_write_test_{os.getpid()}"
        probe.write_bytes(b"ok")
        probe.unlink()
        return True
    except OSError:
        return False


def free_bytes(folder: str | os.PathLike) -> int | None:
    p = Path(folder)
    while not p.exists() and p.parent != p:
        p = p.parent
    try:
        return shutil.disk_usage(p).free
    except OSError:
        return None


def tree_size(folder: str | os.PathLike) -> tuple[int, int]:
    """(files, bytes) under a folder; links are not followed."""
    n = size = 0
    for dirpath, _dirs, files in os.walk(folder):
        for f in files:
            fp = os.path.join(dirpath, f)
            try:
                if not os.path.islink(fp):
                    size += os.path.getsize(fp)
                    n += 1
            except OSError:
                pass
    return n, size


# ── moving the runtime ──────────────────────────────────────────────────────
_PY_TAG = re.compile(r"^py3\d+$")


def runtime_tags(base: str | os.PathLike) -> list[Path]:
    """The py3*/ runtime folders in a runtime base (one per Python minor)."""
    b = Path(base)
    try:
        return sorted(d for d in b.iterdir() if d.is_dir() and _PY_TAG.match(d.name))
    except OSError:
        return []


def _venv_python(tag_dir: Path) -> Path:
    v = tag_dir / "venv"
    return v / "Scripts" / "python.exe" if platform.system() == "Windows" else v / "bin" / "python"


def _check_moved_venv(tag_dir: Path) -> str | None:
    """Run the copied venv's Python from its new place: it must start, report
    the new folder as its prefix, and still find torch if the old one had it.
    Returns what is wrong, or None."""
    import subprocess
    vpy = _venv_python(tag_dir)
    if not vpy.exists():
        return None                        # no venv here (models / caches only)
    try:
        from setiastro.saspro.runtime_torch import _clean_subprocess_env
        env = _clean_subprocess_env()
    except Exception:
        env = None
    code = ("import sys, importlib.util; print(sys.prefix); "
            "print(int(importlib.util.find_spec('torch') is not None))")
    try:
        out = subprocess.run(
            [str(vpy), "-c", code], capture_output=True, text=True, timeout=120, env=env,
            **({"creationflags": 0x08000000} if os.name == "nt" else {}),
        )
    except Exception as e:
        return f"{vpy} did not start: {e}"
    if out.returncode != 0:
        return f"{vpy} exited with code {out.returncode}: {(out.stderr or '').strip()[-300:]}"
    lines = (out.stdout or "").strip().splitlines()
    if len(lines) < 2 or not same_folder(lines[0], tag_dir / "venv"):
        return f"{vpy} reports its prefix as {lines[0] if lines else '?'}"
    return None


def copy_runtime(old_base: str | os.PathLike, new_base: str | os.PathLike, *,
                 progress_cb=None, should_cancel=None) -> int:
    """Copy every py3*/ folder of the runtime base `old_base` into `new_base`
    and check each copied venv runs from there. The old folders are not
    touched. On any failure or cancel the copies are removed and the error
    raised. Returns the bytes copied.

    SASpro never runs the venv's pip.exe-style launchers (they hold absolute
    paths); it runs `python -m pip` and imports torch by path, and the venv's
    python finds its base interpreter through pyvenv.cfg, so a copied venv
    works from its new folder. The check proves that before anything
    switches."""
    old_base, new_base = Path(old_base), Path(new_base)
    tags = runtime_tags(old_base)
    total = sum(tree_size(t)[0] for t in tags) or 1
    nbytes = [0, 0]                        # files, bytes

    def _copy(src, dst, *, follow_symlinks=True):
        if should_cancel is not None and should_cancel():
            raise RuntimeError("Cancelled")
        r = shutil.copy2(src, dst, follow_symlinks=follow_symlinks)
        nbytes[0] += 1
        try:
            nbytes[1] += os.path.getsize(dst)
        except OSError:
            pass
        if progress_cb is not None and (nbytes[0] % 200 == 0 or nbytes[0] == total):
            progress_cb(f"Copying the runtime: {nbytes[0]:,} of {total:,} files")
        return r

    made: list[Path] = []
    try:
        new_base.mkdir(parents=True, exist_ok=True)
        for t in tags:
            dst = new_base / t.name
            if dst.exists():
                raise RuntimeError(f"{dst} already exists")
            part = new_base / (t.name + ".part")
            shutil.rmtree(part, ignore_errors=True)
            made.append(part)
            shutil.copytree(t, part, symlinks=True, copy_function=_copy)
            # The import caches name the old folder: drop them, so the first
            # start from the new folder probes torch there and writes new ones.
            for marker in ("torch_cache.json", "torch_installed.json"):
                try:
                    (part / marker).unlink()
                except FileNotFoundError:
                    pass
            os.replace(part, dst)
            made[-1] = dst
        for t in tags:
            if progress_cb is not None:
                progress_cb(f"Checking the copied runtime ({t.name})…")
            had_torch = any((t / "venv").glob("Lib/site-packages/torch/__init__.py")) or \
                any((t / "venv").glob("lib/python3*/site-packages/torch/__init__.py"))
            problem = _check_moved_venv(new_base / t.name)
            if problem is None and had_torch:
                vdir = new_base / t.name / "venv"
                if not (any(vdir.glob("Lib/site-packages/torch/__init__.py")) or
                        any(vdir.glob("lib/python3*/site-packages/torch/__init__.py"))):
                    problem = f"torch is missing from the copy in {vdir}"
            if problem:
                raise RuntimeError(problem)
        return nbytes[1]
    except BaseException:
        for p in made:
            shutil.rmtree(p, ignore_errors=True)
        raise


# ── the moved-away runtime, cleaned up on the next start ────────────────────


def _rescue_new_models(old_models: Path, new_models: Path, log) -> None:
    """Model files saved into the old runtime after it was copied (a download
    made before the restart) move across instead of being deleted."""
    if not old_models.is_dir():
        return
    for dirpath, _dirs, files in os.walk(old_models):
        rel = Path(dirpath).relative_to(old_models)
        for f in files:
            if f.endswith(".part"):
                continue
            d = new_models / rel / f
            if d.exists():
                continue
            try:
                d.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(Path(dirpath) / f), str(d))
                log(f"[Runtime] moved {rel / f} across to {new_models}")
            except OSError as e:
                log(f"[Runtime] could not move {rel / f} across: {e}")


def cleanup_pending_runtime(log=print) -> None:
    """Delete the runtime the user moved away from, if one is waiting.

    Only the py3*/ folders SASpro made there are removed, only when the
    runtime in use has the same folder (the copy), and only when they hold
    neither the runtime in use nor the models folder in use; the base folder
    itself goes only if that leaves it empty. A folder still locked (another
    SASpro running from it) stays listed for the next start."""
    old = get_location(PENDING_RUNTIME_DELETE)
    if not old:
        return
    old_p = Path(old)
    try:
        from setiastro.saspro.runtime_torch import _runtime_base_dir
        current = _runtime_base_dir()
    except Exception:
        log("[Runtime] old runtime not deleted: the runtime in use is unknown")
        return
    if same_folder(old_p, current):
        set_location(PENDING_RUNTIME_DELETE, None)   # moved back here
        return
    keep = [x for x in (current, get_location(MODELS)) if x]
    if not old_p.is_dir():
        set_location(PENDING_RUNTIME_DELETE, None)
        return
    left = False
    for child in old_p.iterdir():
        if not (child.is_dir() and _PY_TAG.match(child.name)):
            continue
        if any(same_or_nested(child, k) for k in keep):
            log(f"[Runtime] kept {child}: it holds a folder still in use")
            continue
        twin = Path(current) / child.name
        if not twin.is_dir():
            log(f"[Runtime] kept {child}: the runtime in use has no {child.name}")
            continue
        _rescue_new_models(child / "models", twin / "models", log)
        try:
            shutil.rmtree(child)
            log(f"[Runtime] deleted the old runtime folder {child}")
        except OSError as e:
            left = True
            log(f"[Runtime] could not delete {child} yet ({e}); trying again next start")
    try:
        if not any(old_p.iterdir()):
            old_p.rmdir()
    except OSError:
        pass
    if not left:
        set_location(PENDING_RUNTIME_DELETE, None)
