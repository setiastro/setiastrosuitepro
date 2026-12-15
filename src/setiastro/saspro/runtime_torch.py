# src/setiastro/saspro/runtime_torch.py  (index-url strategy; Python 3.12/3.13/3.14 compatible)
from __future__ import annotations
import os
import sys
import subprocess
import platform
import shutil
import json
import time
import errno
import importlib
import re
from pathlib import Path
from contextlib import contextmanager

# AMD (ROCm): MIOpen's fp16 Winograd convolutions return NaN on RDNA4. On a
# user's RX 9070 XT (gfx1201, ROCm 7.2, torch 2.15 nightly) every Dark Star and
# Cosmic Clarity tile came back NaN -- a black image. fp32, and fp16 with
# Winograd off, both matched the CPU (fp16 within 7e-4, as on NVIDIA). The same
# solvers overflow to inf on gfx1100/gfx1151/gfx950 (ROCm/rocm-libraries#16595).
# It must be set before torch loads MIOpen, and the runtime torch is only
# importable through this module, so here is early enough; spawned workers
# inherit it. Only MIOpen reads it -- CUDA, MPS, DirectML and CPU ignore it.
# setdefault: exporting MIOPEN_DEBUG_CONV_WINOGRAD=1 still brings Winograd back.
os.environ.setdefault("MIOPEN_DEBUG_CONV_WINOGRAD", "0")

# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def _safe_text_kwargs() -> dict:
    import locale
    if platform.system() == "Windows":
        enc = locale.getpreferredencoding(False) or "cp1252"
    else:
        enc = locale.getpreferredencoding(False) or "utf-8"
    return {"text": True, "encoding": enc, "errors": "replace"}

# Python start-up variables that an interpreter we launch (the runtime venv's
# python, or the system Python that builds it) must never inherit. A PYTHONHOME
# left behind by some other project points that python.exe at a foreign
# standard library, so it dies before printing anything. _venv_pyver() then
# reads the silence as "base Python uninstalled", and _ensure_venv() deletes the
# 2.5 GB runtime. `py -3.12` fails the same way, so the startup preflight
# reports Python 3.12 missing on a machine that has it. The frozen app itself
# was never exposed (PyInstaller starts its interpreter isolated); only these
# children were. The encoding switches stay: they change how output is written,
# not what runs.
_PY_ENV_KEEP = frozenset({
    "PYTHONIOENCODING", "PYTHONUTF8",
    "PYTHONLEGACYWINDOWSFSENCODING", "PYTHONLEGACYWINDOWSSTDIO",
})
# pip settings that send an install somewhere other than the venv pip runs in.
_PIP_ENV_DROP = frozenset({"PIP_TARGET", "PIP_PREFIX", "PIP_ROOT", "PIP_USER"})


def _clean_subprocess_env() -> dict:
    """Environment for every interpreter this module launches."""
    env = os.environ.copy()
    for k in list(env):
        ku = k.upper()
        if (ku.startswith("PYTHON") and ku not in _PY_ENV_KEEP) or ku in _PIP_ENV_DROP:
            env.pop(k, None)
    if getattr(sys, "frozen", False):
        # Drop the bundle's own entries: _internal on PATH / LD_LIBRARY_PATH /
        # DYLD_*, the Qt plugin path, the bundled certifi file, _PYI_*.
        try:
            from setiastro.saspro.subprocess_isolation import child_env
            env = child_env(env)
        except Exception:
            pass
    return env

def _rt_dbg(msg: str, status_cb=print):
    try:
        status_cb(f"[RT] {msg}")
    except Exception:
        print(f"[RT] {msg}", flush=True)


# ──────────────────────────────────────────────────────────────────────────────
# Paths & runtime selection
# ──────────────────────────────────────────────────────────────────────────────

def _venv_pyver(venv_python: Path) -> tuple[int, int] | None:
    """
    Return (major, minor) for the venv interpreter, or None if unknown.

    None is a NORMAL, expected result, not a freak case: a venv's python.exe is
    a thin launcher that reads pyvenv.cfg and loads the DLL of the *base* Python
    it was created from. Uninstall that base Python -- which is exactly what a
    user does when they swap 3.12 for 3.14 -- and python.exe still EXISTS but
    can no longer run. Every caller must therefore handle None; treating it as
    "unknown, carry on" leaves the caller holding an unusable venv, and
    unpacking it (actual_ver[0]) raises a TypeError that reaches the user as
    "'NoneType' object is not subscriptable" with no hint of the real cause.

    timeout= matters for the same reason: an orphaned launcher can hang rather
    than fail, and this runs on the startup path before the window appears.
    """
    try:
        out = subprocess.check_output(
            [str(venv_python), "-c",
             "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"],
            stderr=subprocess.DEVNULL,
            timeout=30,
            env=_clean_subprocess_env(),
            **_safe_text_kwargs(),
        ).strip()
        maj, min_ = out.split(".")
        return int(maj), int(min_)
    except Exception:
        return None


def _tag_for_pyver(maj: int, min_: int) -> str:
    return f"py{maj}{min_}"


def _runtime_base_dir() -> Path:
    """The folder that holds py312/, py313/, ...: SASPRO_RUNTIME_DIR if set,
    else the folder chosen in Settings (Hardware Acceleration, Change
    Folder…, kept in data_locations' locations.json), else the per-user
    default."""
    env_override = os.getenv("SASPRO_RUNTIME_DIR")
    chosen = None
    if not env_override:
        try:
            from setiastro.saspro.data_locations import get_location, RUNTIME
            chosen = get_location(RUNTIME)
        except Exception:
            chosen = None
    if env_override:
        base = Path(env_override).expanduser().resolve()
    elif chosen:
        base = Path(chosen)
    else:
        sysname = platform.system()
        if sysname == "Windows":
            base = Path(os.getenv("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
        elif sysname == "Darwin":
            base = Path.home() / "Library" / "Application Support"
        else:
            base = Path(os.getenv("XDG_DATA_HOME", Path.home() / ".local" / "share"))
        base = base / "SASpro" / "runtime"
    return base


# Supported Python minor versions in preference order.
_SUPPORTED_PY_MINORS = [12, 13, 14]


def supported_python_version_strings() -> list[str]:
    return [f"3.{minor}" for minor in _SUPPORTED_PY_MINORS]


def supported_python_versions_text(*, conjunction: str = "or") -> str:
    versions = supported_python_version_strings()
    if not versions:
        return ""
    if len(versions) == 1:
        return versions[0]
    return f"{', '.join(versions[:-1])}, {conjunction} {versions[-1]}"


def is_supported_runtime_python(version: tuple[int, int] | None = None) -> bool:
    if version is None:
        version = (sys.version_info.major, sys.version_info.minor)
    major, minor = version
    return major == 3 and minor in _SUPPORTED_PY_MINORS


def _required_runtime_minor() -> int | None:
    """
    The ONLY Python minor whose torch build can be imported IN-PROCESS.

    torch is loaded into *this* interpreter (import_torch adds the venv
    site-packages to sys.path and imports torch here), so the runtime venv must
    be built with a Python of the same major.minor. A frozen build embeds a
    fixed PyInstaller Python (sys.version_info) that cannot change, so that
    embedded minor -- NOT whatever system Python happens to be installed -- is
    the one and only acceptable venv version. Returns None if not CPython 3.x.
    """
    if sys.version_info.major != 3:
        return None
    return sys.version_info.minor


def _discover_existing_runtime_dir(status_cb=print) -> Path | None:
    global _RUNTIME_DISCOVERY_LOGGED

    base = _runtime_base_dir()
    if not base.exists():
        return None

    # The runtime venv is imported IN-PROCESS, so it must match this interpreter
    # exactly -- including in frozen builds, where the embedded Python is fixed.
    # (Previously frozen builds set cur_minor=None and accepted any supported
    #  venv, which is exactly how a py312 app ended up bound to a py314 torch
    #  venv. The guard just below now protects frozen builds too.)
    cur_minor = _required_runtime_minor()

    # If the current interpreter is a supported version, ONLY accept a runtime
    # that matches it exactly. Never fall back to a different Python version's
    # venv — that would mean running py314 SASpro against a py312 torch venv.
    if cur_minor in _SUPPORTED_PY_MINORS:
        tag = _tag_for_pyver(3, cur_minor)
        candidate = base / tag
        vpy = (candidate / "venv" / "Scripts" / "python.exe"
               if platform.system() == "Windows"
               else candidate / "venv" / "bin" / "python")

        if vpy.exists():
            actual_ver = _venv_pyver(vpy)
            if actual_ver == (3, cur_minor):
                if not _RUNTIME_DISCOVERY_LOGGED:
                    _rt_dbg(f"Found runtime: {candidate} (Python {actual_ver[0]}.{actual_ver[1]})", status_cb)
                    _RUNTIME_DISCOVERY_LOGGED = True
                return candidate
            elif actual_ver is None:
                # python.exe is present but will not run -- the base Python it
                # was built from is gone. Do NOT format actual_ver here: that
                # subscript is the startup TypeError users were seeing.
                _rt_dbg(
                    f"Skipping {candidate}: the venv interpreter exists but would "
                    f"not run (its base Python 3.{cur_minor} has most likely been "
                    f"uninstalled). The runtime will be rebuilt.",
                    status_cb,
                )
            else:
                _rt_dbg(
                    f"Skipping {candidate}: folder tag says py3{cur_minor} but venv "
                    f"reports Python {actual_ver[0]}.{actual_ver[1]}",
                    status_cb,
                )
        # No matching runtime for current Python — return None to trigger fresh install
        return None

    # Current interpreter is not a supported version (shouldn't normally happen).
    # Fall back to scanning all supported versions in preference order.
    for minor in _SUPPORTED_PY_MINORS:
        tag = _tag_for_pyver(3, minor)
        candidate = base / tag
        vpy = (candidate / "venv" / "Scripts" / "python.exe"
               if platform.system() == "Windows"
               else candidate / "venv" / "bin" / "python")

        if not vpy.exists():
            continue

        actual_ver = _venv_pyver(vpy)
        if actual_ver is None:
            _rt_dbg(f"Skipping {candidate}: could not determine venv Python version", status_cb)
            continue

        if actual_ver != (3, minor):
            _rt_dbg(
                f"Skipping {candidate}: folder tag says py3{minor} but venv "
                f"reports Python {actual_ver[0]}.{actual_ver[1]}",
                status_cb,
            )
            continue

        if not _RUNTIME_DISCOVERY_LOGGED:
            _rt_dbg(f"Found runtime: {candidate} (Python {actual_ver[0]}.{actual_ver[1]})", status_cb)
            _RUNTIME_DISCOVERY_LOGGED = True
        return candidate

    return None

def _detect_rocm_arch() -> str:
    """Return AMD ROCm gfx architecture string if detected (Linux only)."""
    try:
        if platform.system() != "Linux":
            return ""
        r = subprocess.run(
            ["rocminfo"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            timeout=8, **_safe_text_kwargs(),
        )
        out = r.stdout or ""
        for line in out.splitlines():
            s = line.strip()
            if s.startswith("Name:") and "gfx" in s:
                parts = s.split()
                for p in reversed(parts):
                    if p.startswith("gfx"):
                        return p
    except Exception:
        pass
    return ""

def _user_runtime_dir(status_cb=print) -> Path:
    global _RUNTIME_DIR_CACHED, _RUNTIME_USERDIR_LOGGED

    if _RUNTIME_DIR_CACHED is None:
        existing = _discover_existing_runtime_dir(status_cb=status_cb)
        if existing:
            _RUNTIME_DIR_CACHED = existing
        else:
            # The runtime venv is imported IN-PROCESS, so it is tagged by THIS
            # interpreter's minor -- the embedded Python in a frozen build, the
            # running Python from source. It must NOT be tagged by whatever
            # system Python happens to be installed: a py312 app importing a
            # py314 venv is unloadable by construction.
            want = _required_runtime_minor()
            if want is not None and want in _SUPPORTED_PY_MINORS:
                tag = _tag_for_pyver(3, want)
            else:
                tag = _tag_for_pyver(3, _SUPPORTED_PY_MINORS[0])
            _RUNTIME_DIR_CACHED = _runtime_base_dir() / tag

    if not _RUNTIME_USERDIR_LOGGED:
        _rt_dbg(f"_user_runtime_dir() -> {_RUNTIME_DIR_CACHED}", status_cb)
        _RUNTIME_USERDIR_LOGGED = True

    return _RUNTIME_DIR_CACHED

def np_to_torch(arr, device=None, dtype=None, torch=None):
    """numpy → torch without torch's numpy C-bridge (dead under numpy 2.x +
    torch 2.2.2 on Intel Mac). DLPack is a separate zero-copy protocol that
    does NOT go through _ARRAY_API, so it works regardless of the bridge state."""
    import numpy as np
    if torch is None:
        import torch
    a = np.ascontiguousarray(arr)
    try:
        t = torch.from_dlpack(a)              # numpy ndarrays expose __dlpack__ (numpy≥1.22)
    except Exception:
        # buffer-protocol fallback (one copy, still bridge-free)
        t = torch.frombuffer(bytearray(a.astype(np.float32, copy=False).tobytes()),
                             dtype=torch.float32).reshape(a.shape)
    if dtype is not None: t = t.to(dtype)
    if device is not None: t = t.to(device)
    return t

def torch_to_np(t):
    """torch → numpy without .numpy() (dead under the same conditions)."""
    import numpy as np
    tc = t.detach().cpu().contiguous()
    return np.from_dlpack(tc)                 # torch tensors expose __dlpack__; DLPack manages lifetime

def mps_is_usable(torch=None) -> bool:
    """
    True ONLY on Apple Silicon with a working MPS backend.

    Intel Macs can report torch.backends.mps.is_available()==True — the AMD/Intel
    GPU is Metal-capable and the x86_64 wheel is built with MPS — but the MPS
    backend is not functional there: selecting it "loads" fine and then faults on
    the first real op (surfaces as a bogus "NumPy not available" error). Gate on
    architecture FIRST; never trust is_available() alone on macOS.
    """
    if platform.system() != "Darwin":
        return False
    m = platform.machine().lower()
    if not ("arm64" in m or "aarch64" in m):
        return False
    try:
        if torch is None:
            import torch as _t
            torch = _t
        b = getattr(getattr(torch, "backends", None), "mps", None)
        return bool(b and torch.backends.mps.is_available())
    except Exception:
        return False


_DML_PROBE_CACHE = None   # None=unknown, else cached bool for this process
# The verdict is also put in the environment, so processes spawned afterwards
# (registration / finalize workers, whose gpu_star_detect and gpu_warp call
# best_device(prefer_dml=True)) inherit it instead of each starting its own
# torch + torch_directml subprocess: ~4.5 s per worker, per pool, all at once.
_DML_PROBE_ENV = "SASPRO_DML_PROBE_OK"

def directml_probe_ok(status_cb=lambda *_: None, timeout=60, force=False) -> bool:
    """True iff `import torch_directml` + a trivial device op succeed in a
    THROWAWAY subprocess.

    A broken torch / torch-directml pair fails with a NATIVE fatal exception
    (Windows 0xc0000139 / STATUS_ENTRYPOINT_NOT_FOUND) that a Python `except`
    CANNOT catch — it terminates the whole process. Importing torch_directml
    in-process 'to see if it works' therefore crashes the app. Probing in a
    subprocess turns that crash into a survivable non-zero exit, so callers can
    skip the in-process import and fall back to CPU. Result cached per process
    (pass force=True to re-probe after an install/uninstall).
    """
    global _DML_PROBE_CACHE
    if platform.system() != "Windows":
        return False
    if _DML_PROBE_CACHE is not None and not force:
        return _DML_PROBE_CACHE
    if not force:
        _inherited = os.environ.get(_DML_PROBE_ENV)
        if _inherited in ("0", "1"):           # probed by the process that spawned this one
            _DML_PROBE_CACHE = (_inherited == "1")
            return _DML_PROBE_CACHE
    ok = False
    try:
        rt = _user_runtime_dir(status_cb=lambda *_: None)
        vpy = _venv_paths(rt)["python"]
        if Path(vpy).exists():
            code = ("import torch, torch_directml; d=torch_directml.device(); "
                    "print(int((torch.tensor([1]).to(d)+torch.tensor([2]).to(d)).item()))")
            r = subprocess.run(
                [str(vpy), "-c", code],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                env=_clean_subprocess_env(), timeout=timeout,
            )
            ok = (r.returncode == 0 and "3" in (r.stdout or ""))
            if not ok:
                status_cb(
                    f"[RT] torch-directml probe failed (rc={r.returncode}); treating "
                    "DirectML as unavailable. This is usually a torch / torch-directml "
                    "version mismatch \u2014 delete the runtime folder and reinstall "
                    "hardware acceleration."
                )
    except Exception as e:
        status_cb(f"[RT] torch-directml probe error: {e}")
        ok = False
    _DML_PROBE_CACHE = ok
    try:
        os.environ[_DML_PROBE_ENV] = "1" if ok else "0"
    except Exception:
        pass
    return ok


def best_device(torch, *, prefer_cuda=True, prefer_dml=False, prefer_xpu=False):
    if prefer_cuda and getattr(torch, "cuda", None) and torch.cuda.is_available():
        return torch.device("cuda")
    if prefer_xpu and hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu")
    if prefer_dml and platform.system() == "Windows" and directml_probe_ok():
        try:
            import torch_directml
            d = torch_directml.device()
            _ = (torch.ones(1, device=d) + 1).item()
            return d
        except Exception:
            pass
    if (prefer_cuda or prefer_xpu or prefer_dml) and mps_is_usable(torch):
        return torch.device("mps")
    return torch.device("cpu")


# ──────────────────────────────────────────────────────────────────────────────
# CUDA version detection (system-level, no pip)
# ──────────────────────────────────────────────────────────────────────────────

def _detect_cuda_version(status_cb=print) -> tuple[int, int] | None:
    # ---- 1. nvidia-smi ----
    try:
        r = subprocess.run(
            ["nvidia-smi"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            timeout=10, **_safe_text_kwargs(),
        )
        out = r.stdout or ""
        m = re.search(r"CUDA (?:UMD )?Version:\s*([0-9]+)\.([0-9]+)", out)
        if m:
            ver = (int(m.group(1)), int(m.group(2)))
            _rt_dbg(f"CUDA {ver[0]}.{ver[1]} detected via nvidia-smi", status_cb)
            return ver
    except Exception:
        pass

    # ---- 2. nvcc ----
    try:
        r = subprocess.run(
            ["nvcc", "--version"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            timeout=8, **_safe_text_kwargs(),
        )
        out = r.stdout or ""
        m = re.search(r"release\s+([0-9]+)\.([0-9]+)", out, re.I)
        if m:
            ver = (int(m.group(1)), int(m.group(2)))
            _rt_dbg(f"CUDA {ver[0]}.{ver[1]} detected via nvcc", status_cb)
            return ver
    except Exception:
        pass

    # ---- 3. Linux version files ----
    if platform.system() == "Linux":
        for cuda_root in ["/usr/local/cuda", "/usr/cuda"]:
            vj = Path(cuda_root) / "version.json"
            vt = Path(cuda_root) / "version.txt"
            if vj.exists():
                try:
                    data = json.loads(vj.read_text(encoding="utf-8", errors="replace"))
                    vs = (data.get("cuda", {}) or data).get("version", "")
                    if vs:
                        parts = str(vs).split(".")
                        ver = (int(parts[0]), int(parts[1]))
                        _rt_dbg(f"CUDA {ver[0]}.{ver[1]} detected via {vj}", status_cb)
                        return ver
                except Exception:
                    pass
            if vt.exists():
                try:
                    content = vt.read_text(encoding="utf-8", errors="replace")
                    m = re.search(r"([0-9]+)\.([0-9]+)", content)
                    if m:
                        ver = (int(m.group(1)), int(m.group(2)))
                        _rt_dbg(f"CUDA {ver[0]}.{ver[1]} detected via {vt}", status_cb)
                        return ver
                except Exception:
                    pass

    # ---- 4. Windows registry ----
    if platform.system() == "Windows":
        try:
            import winreg
            key_path = r"SOFTWARE\NVIDIA Corporation\GPU Computing Toolkit\CUDA"
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key_path) as key:
                i = 0
                best: tuple[int, int] | None = None
                while True:
                    try:
                        sub_name = winreg.EnumKey(key, i)
                        m = re.match(r"v?([0-9]+)\.([0-9]+)", sub_name)
                        if m:
                            candidate = (int(m.group(1)), int(m.group(2)))
                            if best is None or candidate > best:
                                best = candidate
                        i += 1
                    except OSError:
                        break
                if best:
                    _rt_dbg(f"CUDA {best[0]}.{best[1]} detected via Windows registry", status_cb)
                    return best
        except Exception:
            pass

    _rt_dbg("CUDA not detected on this system", status_cb)
    return None


def _cuda_ver_to_cu_tag(cuda_ver: tuple[int, int]) -> str | None:
    """
    Map (major, minor) CUDA version to nearest supported PyTorch cu-tag.
      CUDA 13.x      -> cu130
      CUDA 12.9      -> cu129
      CUDA 12.8      -> cu128
      CUDA 12.6-12.7 -> cu126
      CUDA 12.4-12.5 -> cu124
      CUDA 12.1-12.3 -> cu121
      CUDA 11.8      -> cu118
      CUDA < 11.8    -> None (too old)
    """
    maj, min_ = cuda_ver
    if maj >= 13:
        return "cu130"
    if maj == 12:
        if min_ >= 9:
            return "cu129"
        if min_ >= 8:
            return "cu128"
        if min_ >= 6:
            return "cu126"
        if min_ >= 4:
            return "cu124"
        return "cu121"
    if maj == 11:
        if min_ >= 8:
            return "cu118"
        return None
    return None


# ──────────────────────────────────────────────────────────────────────────────
# Version ladder & availability tables
# ──────────────────────────────────────────────────────────────────────────────

# Ordered newest-first — used when iterating CUDA install attempts
_TORCH_VERSION_LADDER_ORDERED = [
    "2.11.0", "2.10.0", "2.9.1", "2.9.0",
    "2.8.0",
    "2.7.0",
    "2.6.0",
    "2.5.1", "2.5.0",
    "2.4.1", "2.4.0",
    "2.3.1", "2.3.0",
]

# torchvision companion version for each torch version
_TORCHVISION_FOR_TORCH: dict[str, str] = {
    "2.11.0": "0.26.0",
    "2.10.0": "0.25.0",
    "2.9.1":  "0.24.1",
    "2.9.0":  "0.24.0",
    "2.8.0":  "0.23.0",
    "2.7.0":  "0.22.0",
    "2.6.0":  "0.21.0",
    "2.5.1":  "0.20.1",
    "2.5.0":  "0.20.0",
    "2.4.1":  "0.19.1",
    "2.4.0":  "0.19.0",
    "2.3.1":  "0.18.1",
    "2.3.0":  "0.18.0",
}

# Which cu-tags have published CUDA wheels for each torch version
_TORCH_CUDA_AVAILABILITY: dict[str, set[str]] = {
    "2.11.0": {"cu128", "cu129", "cu130"},
    "2.10.0": {"cu126", "cu128", "cu129"},
    "2.9.1":  {"cu126", "cu128", "cu130"},
    "2.9.0":  {"cu126", "cu128", "cu130"},
    "2.8.0":  {"cu126", "cu128", "cu129"},
    "2.7.0":  {"cu126", "cu128", "cu129"},
    "2.6.0":  {"cu124", "cu126", "cu128", "cu129"},
    "2.5.1":  {"cu118", "cu121", "cu124", "cu128"},
    "2.5.0":  {"cu118", "cu121", "cu124", "cu128"},
    "2.4.1":  {"cu118", "cu121", "cu124"},
    "2.4.0":  {"cu118", "cu121", "cu124"},
    "2.3.1":  {"cu118", "cu121"},
    "2.3.0":  {"cu118", "cu121"},
}

# Which Python versions have CUDA wheels for each torch version
# cp314 CUDA wheels exist from torch 2.9.x onward (cu126+)
_TORCH_CUDA_PYTHON_AVAILABILITY: dict[str, set[str]] = {
    "2.11.0": {"cp312", "cp313", "cp314"},
    "2.10.0": {"cp312", "cp313", "cp314"},
    "2.9.1":  {"cp312", "cp313", "cp314"},
    "2.9.0":  {"cp312", "cp313", "cp314"},
    "2.8.0":  {"cp312", "cp313"},
    "2.7.0":  {"cp312", "cp313"},
    "2.6.0":  {"cp312", "cp313"},
    "2.5.1":  {"cp312", "cp313"},
    "2.5.0":  {"cp312", "cp313"},
    "2.4.1":  {"cp312"},
    "2.4.0":  {"cp312"},
    "2.3.1":  {"cp312"},
    "2.3.0":  {"cp312"},
}

# Which Python versions have CPU wheels for each torch version (broader)
_TORCH_CPU_PYTHON_AVAILABILITY: dict[str, set[str]] = {
    "2.11.0": {"cp312", "cp313", "cp314"},
    "2.10.0": {"cp312", "cp313", "cp314"},
    "2.9.1":  {"cp312", "cp313", "cp314"},
    "2.9.0":  {"cp312", "cp313", "cp314"},
    "2.8.0":  {"cp312", "cp313", "cp314"},
    "2.7.0":  {"cp312", "cp313"},
    "2.6.0":  {"cp312", "cp313"},
    "2.5.1":  {"cp312", "cp313"},
    "2.5.0":  {"cp312", "cp313"},
    "2.4.1":  {"cp312"},
    "2.4.0":  {"cp312"},
    "2.3.1":  {"cp312"},
    "2.3.0":  {"cp312"},
}

_PYTORCH_WHL_BASE = "https://download.pytorch.org/whl"

# Per-Python-version version ladder for index-url installs (ROCm, XPU, CPU fallback)
_TORCH_VERSION_LADDER: dict[tuple[int, int], list[str]] = {
    (3, 12): ["2.11.*", "2.10.*", "2.9.*", "2.8.*", "2.7.*", "2.6.*", "2.5.*", "2.4.*", "2.3.*"],
    (3, 13): ["2.11.*", "2.10.*", "2.9.*", "2.8.*", "2.7.*", "2.6.*", "2.5.*"],
    (3, 14): ["2.11.*", "2.10.*", "2.9.*", "2.8.*"],
}

_TORCH_COMPAT: dict[str, tuple[str, str]] = {
    "2.11": ("0.26.*", "2.11.*"),
    "2.10": ("0.25.*", "2.10.*"),
    "2.9":  ("0.24.*", "2.9.*"),
    "2.8":  ("0.23.*", "2.8.*"),
    "2.7":  ("0.22.*", "2.7.*"),
    "2.6":  ("0.21.*", "2.6.*"),
    "2.5":  ("0.20.*", "2.5.*"),
    "2.4":  ("0.19.*", "2.4.*"),
    "2.3":  ("0.18.*", "2.3.*"),
    "2.2":  ("0.17.*", "2.2.*"),
    "2.1":  ("0.16.*", "2.1.*"),
    "2.0":  ("0.15.*", "2.0.*"),
}


# ──────────────────────────────────────────────────────────────────────────────
# Platform helpers
# ──────────────────────────────────────────────────────────────────────────────

def _platform_tag(venv_python: Path | None = None) -> str:
    sysname = platform.system()
    machine = platform.machine().lower()
    if sysname == "Windows":
        return "win_amd64"
    if sysname == "Darwin":
        if "arm64" in machine or "aarch64" in machine:
            return "macosx_11_0_arm64"
        return "macosx_10_9_x86_64"
    if "aarch64" in machine or "arm64" in machine:
        return "linux_aarch64"
    return "linux_x86_64"


def _cp_tag(venv_python: Path) -> str | None:
    ver = _venv_pyver(venv_python)
    if ver is None:
        return None
    return f"cp{ver[0]}{ver[1]}"


# ──────────────────────────────────────────────────────────────────────────────
# Shadowing & sanity checks
# ──────────────────────────────────────────────────────────────────────────────

def _is_compiled_torch_dir(d: Path) -> bool:
    return any(d.glob("_C.*.pyd")) or any(d.glob("_C.*.so")) or any(d.glob("_C.cpython*"))

def _read_venv_home(vp: Path) -> Path | None:
    """Base Python dir a venv was created from (pyvenv.cfg 'home=').

    On Windows this is where python3XX.dll and the VC-runtime the wheel was
    built against live — the venv's own Scripts folder often doesn't copy them.
    """
    try:
        cfg = vp.parent.parent / "pyvenv.cfg"   # <venv>/pyvenv.cfg
        if not cfg.exists():
            return None
        for line in cfg.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.strip().lower().startswith("home"):
                _, _, val = line.partition("=")
                p = Path(val.strip())
                return p if p.is_dir() else None
    except Exception:
        return None
    return None


_DLL_PRELOAD_DONE = False

def _preload_torch_dlls(site: Path, status_cb=print) -> None:
    """Force-load torch's own DLLs by absolute path before importing torch.

    Loading each torch/lib DLL with its full path resolves its siblings from
    torch/lib (LOAD_WITH_ALTERED_SEARCH_PATH), so the correct copies become
    resident regardless of the frozen process's DLL search quirks. This covers
    the case where add_dll_directory alone doesn't get _C.pyd's dependency
    chain loaded in the bundled context. Fully tolerant: never raises, and a
    DLL that legitimately can't preload (e.g. torch_cuda.dll without a GPU
    runtime) is just skipped — torch loads those lazily anyway.
    """
    global _DLL_PRELOAD_DONE
    if _DLL_PRELOAD_DONE or platform.system() != "Windows":
        return
    try:
        import ctypes
    except Exception:
        return

    # MSVC runtime shipped in the bundle root by the .spec. Preload the pieces
    # Python/Qt startup doesn't already pull in (vcruntime140_1.dll, msvcp140.dll)
    # so torch's C++ DLLs resolve them even without the VC++ redistributable.
    mei = getattr(sys, "_MEIPASS", None)
    if mei:
        for _vc in ("vcruntime140_1.dll", "msvcp140.dll", "vcruntime140.dll"):
            _p = Path(mei) / _vc
            if _p.exists():
                try:
                    ctypes.WinDLL(str(_p))
                except Exception:
                    pass

    torch_lib = site / "torch" / "lib"
    if not torch_lib.is_dir():
        return

    # rough dependency order: VC-runtime + low-level libs first, torch_python last
    priority = [
        "vcruntime140.dll", "vcruntime140_1.dll", "msvcp140.dll",
        "libiomp5md.dll", "uv.dll", "asmjit.dll", "fbgemm.dll",
        "c10.dll", "c10_cuda.dll", "torch_cpu.dll", "torch_cuda.dll",
        "shm.dll", "torch.dll", "torch_python.dll",
    ]
    ordered, seen = [], set()
    for n in priority:
        p = torch_lib / n
        if p.exists() and n.lower() not in seen:
            ordered.append(p); seen.add(n.lower())
    for p in sorted(torch_lib.glob("*.dll")):
        if p.name.lower() not in seen:
            ordered.append(p); seen.add(p.name.lower())

    loaded = 0
    pending = list(ordered)
    for _ in range(3):                     # a few passes to resolve inter-deps
        still = []
        for p in pending:
            try:
                ctypes.WinDLL(str(p))
                loaded += 1
            except Exception:
                still.append(p)
        pending = still
        if not pending:
            break

    if not pending:
        _DLL_PRELOAD_DONE = True
    if loaded:
        status_cb(f"[RT] Preloaded {loaded} torch DLLs from {torch_lib}")
    if pending:
        names = ", ".join(p.name for p in pending[:8]) + (" …" if len(pending) > 8 else "")
        status_cb(f"[RT] Could not preload (may be fine if lazy/GPU-only): {names}")


def _host_abi_tag() -> str:
    """CPython ABI tag of the interpreter that will import torch (e.g. 'cp312')."""
    return f"cp{sys.version_info.major}{sys.version_info.minor}"


def _installed_torch_abi_tag(site: Path) -> str | None:
    """
    ABI tag torch was actually built for, read from its compiled core extension
    filename (torch/_C.cp314-win_amd64.pyd -> 'cp314';
    torch/_C.cpython-312-...so -> 'cp312'). None if not found.
    """
    import re
    torch_dir = Path(site) / "torch"
    if not torch_dir.is_dir():
        return None
    for pat in ("_C*.pyd", "_C*.so"):
        for f in sorted(torch_dir.glob(pat)):
            name = f.name
            m = re.search(r"cp(\d{2,3})", name)          # cp312 / cp314
            if m:
                return "cp" + m.group(1)
            m = re.search(r"cpython-(\d)(\d+)", name)     # cpython-312
            if m:
                return "cp" + m.group(1) + m.group(2)
    return None


def _abi_mismatch(site: Path) -> tuple[str, str] | None:
    """
    (installed_tag, host_tag) when the installed torch is built for a different
    Python than this process -- i.e. it can NEVER load in-process -- else None.
    This is precisely the failure the out-of-process venv probe cannot see.
    """
    installed = _installed_torch_abi_tag(site)
    host = _host_abi_tag()
    if installed and installed != host:
        return installed, host
    return None


def _diagnose_win_torch_dlls(site: Path) -> str:
    """Pinpoint why the in-process torch import failed on Windows.

    The previous version loaded c10/torch_cpu/torch_python by ABSOLUTE path,
    which resolves their siblings straight out of torch\\lib and so reports
    "loads OK" even when the real import fails — the "present and loadable but
    import fails" paradox users report. That masks the actual cause. This
    version instead:

      1. Loads the actual extension the import binds — torch\\_C*.pyd — so it
         hits the SAME dependency resolution `import torch` does, and reports
         the NUMERIC WinError. The code disambiguates the whole problem:
             126 (ERROR_MOD_NOT_FOUND) -> a dependency DLL is genuinely MISSING
             127 (ERROR_PROC_NOT_FOUND) -> an ENTRYPOINT is missing: a wrong/old
                  copy of some DLL is shadowing the one torch was built against
                  (the 0xC0000139 STATUS_ENTRYPOINT_NOT_FOUND class)
      2. For the runtime DLLs most likely to shadow (msvcp140 / vcruntime140_1 /
         libiomp5md), reports which copy is ALREADY RESIDENT in this process and
         from what path — a resident copy under _internal or system32 that isn't
         torch\\lib's is the smoking gun for an entrypoint mismatch in a frozen
         app that already loaded Qt/Python/VC-runtime before torch.

    Returns a human-readable block (or '').
    """
    if platform.system() != "Windows":
        return ""
    try:
        import ctypes
        from ctypes import wintypes
    except Exception:
        return ""

    lines = []

    # If the compiled extension is built for a different Python than this
    #sasprocess, the "missing dependency" is the interpreter DLL itself
    # (pythonXY.dll), not a shadowed/absent CRT. Report that and stop -- the
    # resident-CRT walk below would only mislead here.
    _mm = _abi_mismatch(site)
    if _mm is not None:
        _inst, _host = _mm
        return (
            "Windows DLL diagnostic:\n"
            f"  torch is built for {_inst} but this process is {_host}.\n"
            f"  torch\\_C.{_inst}-....pyd depends on python{_inst[2:]}.dll, which "
            f"does not exist in a {_host} process -- this IS the WinError 126, not "
            f"a missing or shadowed CRT. Rebuild the runtime with Python "
            f"{_host[2]}.{_host[3:]}."
        )

    def _resident_path(name: str):
        """Full path of `name` if it is already loaded in THIS process, else None."""
        try:
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.GetModuleHandleW.restype = wintypes.HMODULE
            k32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
            h = k32.GetModuleHandleW(name)
            if not h:
                return None
            k32.GetModuleFileNameW.restype = wintypes.DWORD
            k32.GetModuleFileNameW.argtypes = [wintypes.HMODULE, wintypes.LPWSTR, wintypes.DWORD]
            buf = ctypes.create_unicode_buffer(2048)
            if k32.GetModuleFileNameW(h, buf, 2048):
                return buf.value
        except Exception:
            pass
        return None

    # 1) Runtime / OpenMP DLLs: is one already resident, and from WHERE?
    #    A resident copy whose path isn't torch\lib is the shadow suspect.
    torch_lib = site / "torch" / "lib"
    for name in ("vcruntime140.dll", "vcruntime140_1.dll", "msvcp140.dll", "libiomp5md.dll"):
        resident = _resident_path(name)
        if resident:
            in_torch = torch_lib.is_dir() and Path(resident).parent == torch_lib
            if in_torch:
                tag = " (torch\\lib — expected)"
            elif name in ("vcruntime140.dll", "vcruntime140_1.dll", "msvcp140.dll"):
                # A frozen app legitimately ships the CRT in _internal / Qt bin;
                # a resident copy there is normal, NOT a torch shadow. Only the
                # OpenMP runtime (libiomp5md) or torch-owned DLLs resident from
                # outside torch\\lib are genuine shadow suspects.
                tag = " (app/system CRT — normal for a frozen app, not a shadow)"
            else:
                tag = " (NOT torch\\lib — possible shadow)"
            lines.append(f"  {name}: RESIDENT <- {resident}{tag}")
        else:
            try:
                ctypes.WinDLL(name)  # bare name -> current search path
                lines.append(f"  {name}: loadable (not yet resident)")
            except Exception:
                extra = ("  — install the Microsoft Visual C++ 2015–2022 x64 Redistributable"
                         if name.startswith(("vcruntime", "msvcp")) else "")
                lines.append(f"  {name}: NOT FOUND{extra}")

    # 2) Load the real extension the import binds and capture the exact WinError.
    torch_dir = site / "torch"
    pyd = None
    if torch_dir.is_dir():
        cands = sorted(torch_dir.glob("_C*.pyd")) or sorted(torch_dir.rglob("_C*.pyd"))[:1]
        pyd = cands[0] if cands else None

    if pyd is None:
        lines.append(f"  torch\\_C*.pyd: NOT FOUND under {torch_dir} (broken/partial wheel)")
        # fall back to the old sibling probe so we still say something
        if torch_lib.is_dir():
            for n in ("c10.dll", "torch_cpu.dll", "torch_python.dll"):
                p = torch_lib / n
                if not p.exists():
                    lines.append(f"  {n}: MISSING from torch\\lib")
                    continue
                try:
                    ctypes.WinDLL(str(p))
                    lines.append(f"  {n}: loads OK in isolation")
                except OSError as e:
                    lines.append(f"  {n}: FAILS -> WinError {getattr(e, 'winerror', '?')}: {e}")
                    break
    else:
        try:
            ctypes.WinDLL(str(pyd))
            lines.append(
                f"  {pyd.name}: loads OK in isolation — if `import torch` still "
                f"fails, the conflict is a module ALREADY RESIDENT in the frozen "
                f"process (see the RESIDENT lines above), not a missing file."
            )
        except OSError as e:
            code = getattr(e, "winerror", None)
            meaning = {
                126: "ERROR_MOD_NOT_FOUND — a dependency DLL is MISSING from the search path.",
                127: "ERROR_PROC_NOT_FOUND — an expected ENTRYPOINT is missing: a wrong/old "
                     "DLL version is shadowing the one torch needs (fix the RESIDENT shadow above).",
                182: "ERROR_INVALID_DLL — a DLL version is incompatible.",
                1114: "DLL initialization routine failed.",
            }.get(code, "")
            lines.append(f"  {pyd.name}: FAILS TO LOAD -> WinError {code}: {e}")
            if meaning:
                lines.append(f"      => {meaning}")

    return "Windows DLL diagnostic (hardened):\n" + "\n".join(lines) if lines else ""


def _register_dll_dirs_for_frozen(site: Path, vp: Path, status_cb=print) -> None:
    """
    PyInstaller-frozen builds don't get the normal DLL search behavior that a
    standalone venv python.exe gets just by living inside the venv folder.
    torch's _C.pyd depends on DLLs under torch/lib (torch_cpu.dll, c10.dll,
    fbgemm.dll, etc.), and sometimes the venv's own Scripts/DLLs folders.
    Without registering those directories explicitly, an in-process import
    inside the frozen exe can fail with "Failed to load PyTorch C extensions"
    even though a subprocess probe using the venv's own python.exe imports
    torch fine (this is exactly the venv-probe-ok/in-process-fails mismatch
    reported by users).

    HISTORY: 1.20.6 briefly expanded this candidate list to also include
      site (site-packages root), the base Python dir + its DLLs, nvidia/*/bin,
      and sys._MEIPASS (the frozen bundle root), and added a
      _preload_torch_dlls(site, ...) call at the end. That combination -- plus
      the .spec change that shipped vcruntime140.dll / vcruntime140_1.dll /
      msvcp140.dll into _internal/ -- caused numba first-compile access
      violations on user boxes where the shipped MSVC runtime shadowed the
      system copy numba/llvmlite were built against. Reverted to the 1.20.5
      short list. _preload_torch_dlls and _diagnose_win_torch_dlls remain
      DEFINED for use from the torch-import failure diagnostic path, but are
      no longer invoked from the frozen-DLL registration path.

    venv\\Library\\bin (every Windows run, frozen or not): pip installs the
      Intel runtime wheels the XPU torch build depends on (intel-sycl-rt,
      intel-cmplr-lib-rt/-ur, mkl, onemkl-sycl-*, intel-openmp, tbb, umf,
      tcmlib, intel-pti, intel-opencl-rt) into <venv>\\Library\\bin, and
      torch\\lib\\c10_xpu.dll needs sycl8.dll etc. from there. torch's own
      _load_dll_libraries() registers sys.exec_prefix\\Library\\bin, which is
      the runtime venv only when the venv's python.exe runs (the probe). In
      SASpro's process exec_prefix is the app (frozen) or the host Python (pip
      install), so the probe passed while the in-process import failed with
      WinError 126 on c10_xpu.dll. Those wheels ship no VC++ runtime (checked
      against 2025.3.x); the folder is skipped if one ever appears there, so
      this cannot bring back the 1.20.6 shadowing.

      Library\\bin goes on PATH as well, because add_dll_directory alone is not
      enough: 2.1.1 shipped with only that, and an Arc 140V user still got
      WinError 126 on c10_xpu.dll. Measured on the real torch 2.11 XPU and
      Intel 2025.3.2 DLLs, plain Python and a PyInstaller build alike: the
      Intel DLLs' imports of their own siblings (sycl8.dll -> libmmd.dll and
      ur_win_proxy_loader.dll, umf.dll -> libhwloc-15.dll, ...) are NOT found
      through AddDllDirectory dirs, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR or
      LOAD_WITH_ALTERED_SEARCH_PATH -- not even with the sibling in the same
      folder -- but ARE found through PATH or SetDllDirectory. Why, is not
      known. Registered only -> 126; registered + PATH -> loads. torch relies
      on PATH here too: run from the venv, its LoadLibraryExW fails the same
      way, and its LoadLibraryW retry works only because exec_prefix\\Library\\bin
      is among the dll_paths it puts on PATH.
    """
    if platform.system() != "Windows":
        return
    candidates = []
    if getattr(sys, "frozen", False):
        candidates += [
            site / "torch" / "lib",
            vp.parent,                   # venv\Scripts
            vp.parent / "DLLs",
            vp.parent.parent / "DLLs",   # venv\DLLs, if present
        ]
    lib_bin = vp.parent.parent / "Library" / "bin"
    path_dirs = []
    if lib_bin.is_dir():
        crt = [n for n in ("msvcp140.dll", "vcruntime140.dll", "vcruntime140_1.dll")
               if (lib_bin / n).exists()]
        if crt:
            status_cb(f"[RT] Not registering {lib_bin}: it contains {', '.join(crt)}, "
                      f"which would shadow the system VC++ runtime.")
        else:
            candidates.append(lib_bin)
            path_dirs.append(lib_bin)
    registered = []
    for d in candidates:
        try:
            if d.is_dir():
                os.add_dll_directory(str(d))
                registered.append(str(d))
        except Exception:
            pass
    if registered:
        status_cb(f"[RT] Registered DLL search dirs for the in-process torch import: {registered}")
    # PATH too, for the Intel DLLs' own imports (see the docstring). Prepended,
    # as torch does, so an unrelated oneAPI install on PATH can't win.
    for d in path_dirs:
        try:
            cur = os.environ.get("PATH", "")
            want = os.path.normcase(os.path.normpath(str(d)))
            if any(os.path.normcase(os.path.normpath(p)) == want for p in cur.split(os.pathsep) if p):
                continue
            os.environ["PATH"] = str(d) + (os.pathsep + cur if cur else "")
            status_cb(f"[RT] Prepended {d} to PATH (the Intel runtime DLLs resolve their own imports there)")
        except Exception:
            pass

def _looks_like_source_tree_torch(d: Path) -> bool:
    # A real source tree has _C/__init__.py AND setup.py or CMakeLists.txt
    # alongside the torch directory — the wheel install does NOT have those.
    if not (d / "_C" / "__init__.py").exists():
        return False
    # Check for source tree indicators in the parent directory
    parent = d.parent
    return (parent / "setup.py").exists() or (parent / "CMakeLists.txt").exists()


def _ban_shadow_torch_paths(status_cb=print) -> None:
    keep: list[str] = []
    banned: list[str] = []
    for entry in list(sys.path):
        try:
            base = Path(entry) if entry else Path.cwd()
            td = base / "torch"
            if td.is_dir():
                if _looks_like_source_tree_torch(td):
                    banned.append(entry or "<cwd>")
                    continue
                if not _is_compiled_torch_dir(td):
                    banned.append(entry or "<cwd>")
                    continue
        except Exception:
            pass
        keep.append(entry)
    if banned:
        sys.path[:] = keep
        try:
            status_cb("Removed shadowing torch paths: " + ", ".join(banned))
        except Exception:
            pass


_demote_shadow_torch_paths = _ban_shadow_torch_paths


def _purge_bad_torch_from_sysmodules(status_cb=print, *, rocm: bool = False) -> None:
    try:
        if "torch" in sys.modules:
            mod = sys.modules["torch"]
            tf = getattr(mod, "__file__", "") or ""

            is_stub = (
                not tf and
                getattr(mod, "__version__", "") == "0.0.0+unavailable"
            )

            is_shadow = bool(
                tf and
                ("site-packages" not in tf) and
                ("dist-packages" not in tf)
            )

            is_partial = (
                "torch._C" not in sys.modules and
                getattr(mod, "_C", None) is not None
            )

            if is_stub or is_shadow or is_partial:
                for k in list(sys.modules.keys()):
                    if k == "torch" or k.startswith("torch."):
                        sys.modules.pop(k, None)
                if is_stub:
                    status_cb("[RT] Purged torch stub from sys.modules before real import")
                elif is_partial:
                    status_cb("[RT] Purged partial torch import before retry")
                else:
                    status_cb(f"[RT] Purged shadowed torch import: {tf}")

        importlib.invalidate_caches()
    except Exception:
        pass

def _torch_sanity_check(status_cb=print):
    try:
        import torch
        tf = getattr(torch, "__file__", "") or ""
        pkg_dir = Path(tf).parent if tf else None

        if ("site-packages" not in tf) and ("dist-packages" not in tf):
            raise RuntimeError(f"Shadow import: torch.__file__ = {tf}")
        if not _is_compiled_torch_dir(pkg_dir):
            raise RuntimeError(f"Wheel missing torch._C in {pkg_dir}")
        if (pkg_dir / "_C" / "__init__.py").exists():
            raise RuntimeError(f"Source tree detected at torch/_C: {pkg_dir / '_C'}")

        importlib.import_module("torch._C")

        x = torch.ones(1)
        if int((x + 1).item()) != 2:
            raise RuntimeError("Unexpected tensor arithmetic result.")

        if hasattr(torch, "inference_mode"):
            try:
                with torch.inference_mode():
                    _ = (torch.ones(1) + 1).item()
            except Exception as e:
                _rt_dbg(f"torch.inference_mode not available in this build ({e}); continuing.", status_cb)

    except Exception as e:
        raise RuntimeError(f"PyTorch C-extension check failed: {e}") from e


# ──────────────────────────────────────────────────────────────────────────────
# OS / permissions helpers
# ──────────────────────────────────────────────────────────────────────────────

def _pip_run(venv_python: Path, args: list[str], status_cb=print) -> subprocess.CompletedProcess:
    env = _clean_subprocess_env()
    return subprocess.run(
        [str(venv_python), "-m", "pip", *args],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        env=env, **_safe_text_kwargs(),
    )


def _pip_ok(venv_python: Path, args: list[str], status_cb=print) -> bool:
    r = _pip_run(venv_python, args, status_cb=status_cb)
    if r.returncode != 0:
        tail = (r.stdout or "").strip()
        try:
            status_cb(tail[-4000:])
        except Exception:
            pass
    return r.returncode == 0


def _ensure_numpy(venv_python: Path, status_cb=print) -> None:
    def _numpy_state() -> tuple[bool, int | None, str | None]:
        code = (
            "import json, importlib.util\n"
            "spec = importlib.util.find_spec('numpy')\n"
            "if spec is None:\n"
            "    print(json.dumps({'present': False, 'major': None, 'version': None}))\n"
            "else:\n"
            "    import numpy as np\n"
            "    v = str(np.__version__).split('+',1)[0]\n"
            "    try:\n"
            "        major = int(v.split('.',1)[0])\n"
            "    except Exception:\n"
            "        major = None\n"
            "    print(json.dumps({'present': True, 'major': major, 'version': v}))\n"
        )
        try:
            out = subprocess.check_output(
                [str(venv_python), "-c", code],
                env=_clean_subprocess_env(), **_safe_text_kwargs(),
            ).strip()
            data = json.loads(out) if out else {}
            return bool(data.get("present")), data.get("major"), data.get("version")
        except Exception:
            return False, None, None

    present, major, version = _numpy_state()

    # For Python 3.14, torch 2.9+ supports numpy 2.x — don't force numpy<2
    # The numpy<2 MINGW experimental build causes warnings and slowdowns
    ver = _venv_pyver(venv_python)
    if ver and ver[1] >= 14:
        if present:
            return  # whatever numpy is installed is fine for cp314
        status_cb("[RT] Installing NumPy for Python 3.14 (no version pin)…")
        _pip_ok(venv_python, ["install", "--prefer-binary", "--no-cache-dir", "numpy"], status_cb=status_cb)
        return

    if present and (major is None or major < 2):
        return  # healthy for py312/313, no-op

    _pip_ok(venv_python, ["install", "--upgrade", "pip", "setuptools", "wheel"], status_cb=status_cb)

    if not present:
        status_cb("[RT] Installing NumPy (pinning to numpy<2 for torch wheel compatibility)…")
        if not _pip_ok(venv_python, ["install", "--prefer-binary", "--no-cache-dir", "numpy<2"], status_cb=status_cb):
            _pip_ok(venv_python, ["install", "--prefer-binary", "--no-cache-dir", "numpy==1.26.*"], status_cb=status_cb)
    elif major is not None and major >= 2:
        status_cb(f"[RT] NumPy {version or '2.x'} detected; downgrading to numpy<2…")
        if not _pip_ok(venv_python, ["install", "--prefer-binary", "--no-cache-dir", "--force-reinstall", "numpy<2"], status_cb=status_cb):
            _pip_ok(venv_python, ["install", "--prefer-binary", "--no-cache-dir", "--force-reinstall", "numpy==1.26.*"], status_cb=status_cb)

    present2, major2, version2 = _numpy_state()
    if not present2:
        raise RuntimeError("Failed to install NumPy into the SASpro runtime venv.")
    if major2 is not None and major2 >= 2:
        raise RuntimeError(f"NumPy is still {version2 or '2.x'} after pinning; torch stack may not import.")


def _is_access_denied(exc: BaseException) -> bool:
    if not isinstance(exc, OSError):
        return False
    if getattr(exc, "errno", None) == errno.EACCES:
        return True
    return getattr(exc, "winerror", None) == 5


def _access_denied_msg(base_path: Path) -> str:
    return (
        "Access denied while preparing the SASpro runtime at:\n"
        f"  {base_path}\n\n"
        "Possible causes:\n"
        " • A corporate policy blocks writing to %LOCALAPPDATA%.\n"
        " • Security software is sandboxing the app.\n\n"
        "Fixes:\n"
        " 1) Run SASpro once as Administrator (right-click -> Run as administrator), or\n"
        " 2) Set an alternate writable folder via environment variable SASPRO_RUNTIME_DIR\n"
        "    (e.g. C:\\Users\\<you>\\SASproRuntime) and relaunch."
    )


# ──────────────────────────────────────────────────────────────────────────────
# Venv creation & site discovery
# ──────────────────────────────────────────────────────────────────────────────

def _venv_paths(rt: Path):
    return {
        "venv": rt / "venv",
        "python": (rt / "venv" / "Scripts" / "python.exe")
                  if platform.system() == "Windows"
                  else (rt / "venv" / "bin" / "python"),
        "marker": rt / "torch_installed.json",
    }


def _site_packages(venv_python: Path) -> Path:
    code = "import site, sys; print([p for p in site.getsitepackages() if 'site-packages' in p][-1])"
    out = subprocess.check_output(
        [str(venv_python), "-c", code],
        env=_clean_subprocess_env(), **_safe_text_kwargs(),
    ).strip()
    return Path(out)


def _ensure_venv(rt: Path, status_cb=print) -> Path:
    p = _venv_paths(rt)
    bootstrap_marker = p["venv"] / ".saspro_bootstrapped"

    if not p["python"].exists():
        try:
            status_cb(f"Setting up SASpro runtime venv at: {p['venv']}")
            p["venv"].mkdir(parents=True, exist_ok=True)

            py_cmd = _find_system_python_cmd() if getattr(sys, "frozen", False) else [sys.executable]
            out = subprocess.check_output(
                py_cmd + ["-c", "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"],
                env=_clean_subprocess_env(), **_safe_text_kwargs(),
            ).strip()
            maj, min_ = map(int, out.split("."))

            if maj != 3 or min_ not in _SUPPORTED_PY_MINORS:
                raise RuntimeError(
                    f"SASpro runtime requires Python 3.12, 3.13, or 3.14, "
                    f"but found {maj}.{min_}.\n"
                    "Install a supported Python version and relaunch SAS Pro."
                )

            # In-process import guard: torch is loaded into THIS interpreter, so
            # the venv interpreter's minor MUST equal ours. Refuse the build
            # otherwise. This is the one comparison that turns a guaranteed
            # WinError 126 (and a ~2.5 GB wasted download) into a clear message.
            want = _required_runtime_minor()
            if want is not None and min_ != want:
                raise RuntimeError(
                    f"Refusing to build the AI runtime with Python {maj}.{min_}: "
                    f"SAS Pro runs Python 3.{want} and imports torch in-process, "
                    f"so the runtime must be Python 3.{want}. Wheels for 3.{min_} "
                    f"cannot load into a 3.{want} process. Install Python 3.{want} "
                    f"and relaunch."
                )

            expected_tag = _tag_for_pyver(maj, min_)
            if rt.name != expected_tag:
                correct_rt = _runtime_base_dir() / expected_tag
                status_cb(f"Redirecting venv creation to {correct_rt} (interpreter is {maj}.{min_})")
                # Update the global cache to point at the correct runtime dir
                global _RUNTIME_DIR_CACHED
                _RUNTIME_DIR_CACHED = correct_rt
                return _ensure_venv(correct_rt, status_cb=status_cb)

            env = _clean_subprocess_env()
            try:
                subprocess.check_call(py_cmd + ["-m", "venv", str(p["venv"])], env=env)
            except subprocess.CalledProcessError as e:
                print(f"[RT] venv creation failed: {e}")
                raise

            try:
                subprocess.check_call([str(p["python"]), "-m", "ensurepip", "--upgrade"], env=env)
            except subprocess.CalledProcessError as e:
                print(f"[RT] ensurepip failed (non-fatal): {e}")

            try:
                subprocess.check_call(
                    [str(p["python"]), "-m", "pip", "install", "--upgrade", "pip", "wheel", "setuptools"],
                    env=env,
                )
            except subprocess.CalledProcessError as e:
                print(f"[RT] pip bootstrap failed (non-fatal): {e}")

        except subprocess.CalledProcessError:
            try:
                if p["venv"].exists():
                    shutil.rmtree(p["venv"], ignore_errors=True)
            finally:
                raise
        except Exception as e:
            if _is_access_denied(e):
                raise OSError(_access_denied_msg(rt)) from e
            raise
    else:
        ver = _venv_pyver(p["python"])

        # python.exe exists but will not run. An orphaned venv (base Python
        # uninstalled) is unusable and every downstream step -- site-packages
        # discovery, pip, the torch import -- fails against it in a way that
        # looks like a torch problem. Throw it away and rebuild; if no matching
        # system Python is installed, the rebuild raises the clear "install
        # Python 3.x" message instead of a mystery TypeError later.
        if ver is None:
            status_cb(
                "Runtime venv interpreter will not run (its base Python was most "
                "likely uninstalled). Discarding the orphaned venv and rebuilding."
            )
            shutil.rmtree(p["venv"], ignore_errors=True)
            # rmtree is ignore_errors, so a locked file leaves python.exe in
            # place -- and recursing on an unchanged tree would spin forever.
            if p["python"].exists():
                raise OSError(
                    f"Could not remove the unusable runtime venv at:\n  {p['venv']}\n\n"
                    "Close any other SAS Pro windows (and any antivirus scan of that "
                    "folder), delete the folder manually, then relaunch."
                )
            return _ensure_venv(rt, status_cb=status_cb)

        if ver and (ver[0] != 3 or ver[1] not in _SUPPORTED_PY_MINORS):
            status_cb(
                f"Runtime venv is Python {ver[0]}.{ver[1]} which is no longer supported. Rebuilding."
            )
            shutil.rmtree(p["venv"], ignore_errors=True)
            return _ensure_venv(rt, status_cb=status_cb)

        want = _required_runtime_minor()
        if ver and want is not None and ver[1] != want:
            status_cb(
                f"Runtime venv is Python {ver[0]}.{ver[1]} but SAS Pro runs "
                f"Python 3.{want} (torch is imported in-process). Rebuilding to match."
            )
            shutil.rmtree(p["venv"], ignore_errors=True)
            return _ensure_venv(rt, status_cb=status_cb)

        if ver:
            expected_minor = int(rt.name.replace("py3", "")) if rt.name.startswith("py3") else None
            if expected_minor and ver[1] != expected_minor:
                status_cb(
                    f"Runtime venv is Python {ver[0]}.{ver[1]} but folder tag is {rt.name}. Rebuilding."
                )
                shutil.rmtree(p["venv"], ignore_errors=True)
                return _ensure_venv(rt, status_cb=status_cb)

    return p["python"]


# ──────────────────────────────────────────────────────────────────────────────
# Install locking
# ──────────────────────────────────────────────────────────────────────────────

@contextmanager
def _install_lock(rt: Path, timeout_s: int = 600):
    lock = rt / ".install.lock"
    rt.mkdir(parents=True, exist_ok=True)
    start = time.time()
    while True:
        try:
            fd = os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.close(fd)
            break
        except FileExistsError:
            if time.time() - start > timeout_s:
                raise RuntimeError(f"Another install is running (lock: {lock})")
            time.sleep(0.5)
    try:
        yield
    finally:
        try:
            lock.unlink()
        except Exception:
            pass


# ──────────────────────────────────────────────────────────────────────────────
# Module-level caches & ROCm constants
# ──────────────────────────────────────────────────────────────────────────────

_TORCH_CACHED = None
_STARTUP_TORCH_ERROR: str | None = None   # gui_entry's startup import failure, if any
_RUNTIME_DIR_CACHED: Path | None = None
_RUNTIME_DISCOVERY_LOGGED = False
_RUNTIME_USERDIR_LOGGED = False

_ROCM_PYTORCH_NIGHTLY_INDICES: list[tuple[str, str]] = [
    ("rocm7.2", "https://download.pytorch.org/whl/nightly/rocm7.2"),
    ("rocm7.1", "https://download.pytorch.org/whl/nightly/rocm7.1"),
    ("rocm7.0", "https://download.pytorch.org/whl/nightly/rocm7.0"),
    ("rocm6.4", "https://download.pytorch.org/whl/nightly/rocm6.4"),
    ("rocm6.3", "https://download.pytorch.org/whl/nightly/rocm6.3"),
    ("rocm6.2", "https://download.pytorch.org/whl/nightly/rocm6.2"),
]

# AMD's per-architecture nightly buckets (https://rocm.nightlies.amd.com/v2/).
# APUs (gfx115x) historically fall outside the generic PyTorch ROCm wheels'
# compiled kernel set, so they NEED the arch-specific bucket — being absent
# here means falling through to a generic wheel that raises
# "HIP error: invalid device function" at first real op.
_ROCM_AMD_GFX_BUCKETS_WITH_TORCH = {
    "gfx1150", "gfx1151",
    "gfx1100", "gfx1101", "gfx1102",
    "gfx1200", "gfx1201",
}


# ──────────────────────────────────────────────────────────────────────────────
# Per-venv hardware checks
# ──────────────────────────────────────────────────────────────────────────────

def _check_cuda_in_venv(venv_python: Path, status_cb=print) -> tuple[bool, str | None, str | None]:
    code = r"""
import json, sys
try:
    import torch
    info = {
        "cuda_tag": getattr(getattr(torch, "version", None), "cuda", None),
        "has_cuda": bool(getattr(torch, "cuda", None) and torch.cuda.is_available()),
        "err": None,
    }
    if info["has_cuda"]:
        x = torch.rand((256, 256), device="cuda", dtype=torch.float32)
        y = torch.rand((256, 256), device="cuda", dtype=torch.float32)
        _ = (x @ y).sum().item()
    print(json.dumps(info))
except Exception as e:
    print(json.dumps({"cuda_tag": None, "has_cuda": False, "err": str(e)}))
    sys.exit(1)
"""
    r = subprocess.run(
        [str(venv_python), "-c", code],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        env=_clean_subprocess_env(), **_safe_text_kwargs(),
    )
    out = (r.stdout or "").strip()
    last = out.splitlines()[-1] if out else ""
    try:
        data = json.loads(last) if last else {}
    except Exception as e:
        msg = f"Failed to parse CUDA check output: {e}\nRaw:\n{out}"
        try:
            status_cb(msg)
        except Exception:
            pass
        return False, None, msg
    return bool(data.get("has_cuda")), data.get("cuda_tag"), data.get("err")


def _check_xpu_in_venv(venv_python: Path, status_cb=print) -> tuple[bool, str | None]:
    code = r"""
import json, sys
try:
    import torch
    has_xpu = hasattr(torch, "xpu") and torch.xpu.is_available()
    if has_xpu:
        x = torch.rand((128, 128), device="xpu")
        y = torch.rand((128, 128), device="xpu")
        _ = (x @ y).sum().item()
    print(json.dumps({"has_xpu": bool(has_xpu)}))
except Exception as e:
    print(json.dumps({"has_xpu": False, "err": str(e)}))
    sys.exit(1)
"""
    r = subprocess.run(
        [str(venv_python), "-c", code],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        env=_clean_subprocess_env(), **_safe_text_kwargs(),
    )
    out = (r.stdout or "").strip()
    last = out.splitlines()[-1] if out else ""
    try:
        data = json.loads(last) if last else {}
    except Exception as e:
        msg = f"Failed to parse XPU check output: {e}\nRaw:\n{out}"
        try:
            status_cb(msg)
        except Exception:
            pass
        return False, msg
    return bool(data.get("has_xpu")), data.get("err")


def _detect_rocm_version(status_cb=print) -> str:
    if platform.system() != "Linux":
        return ""

    patterns = [
        re.compile(r"\bHIP(?:\s+runtime)?\s+version\s*:\s*([0-9]+)\.([0-9]+)", re.I),
        re.compile(r"\bROCm(?:\s+version)?\s*[:=]?\s*([0-9]+)\.([0-9]+)", re.I),
        re.compile(r"\brocm[-\s]?([0-9]+)\.([0-9]+)(?:\.[0-9]+)?\b", re.I),
    ]

    def _extract_ver(text: str) -> str:
        for line in (text or "").splitlines():
            for pat in patterns:
                m = pat.search(line.strip())
                if m:
                    return f"{m.group(1)}.{m.group(2)}"
        return ""

    for cmd, timeout_s in [(["hipconfig", "--version"], 6), (["rocminfo", "--support"], 8), (["rocminfo"], 8)]:
        try:
            r = subprocess.run(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                timeout=timeout_s, **_safe_text_kwargs(),
            )
            ver = _extract_ver(r.stdout or "")
            if ver:
                try:
                    status_cb(f"[RT] Detected ROCm version: {ver} (via {' '.join(cmd)})")
                except Exception:
                    pass
                return ver
        except Exception:
            continue
    return ""


def _ordered_rocm_nightly_indices(detected_rocm_ver: str, status_cb=print) -> list[tuple[str, str]]:
    base = list(_ROCM_PYTORCH_NIGHTLY_INDICES)
    if not detected_rocm_ver:
        return base
    target_label = f"rocm{detected_rocm_ver}"
    preferred = [(l, u) for l, u in base if l == target_label]
    rest = [(l, u) for l, u in base if l != target_label]
    if preferred:
        try:
            status_cb(f"[RT] Prioritizing ROCm nightly index for detected ROCm {detected_rocm_ver}")
        except Exception:
            pass
    return preferred + rest


# ──────────────────────────────────────────────────────────────────────────────
# Optional torchaudio (best-effort; not required by any SASpro tool)
# ──────────────────────────────────────────────────────────────────────────────

def _best_effort_torchaudio(venv_python, pip_base: list[str], torch_family: str, status_cb=print) -> None:
    """
    Opportunistically add a matching torchaudio using the SAME pip args/index the
    torch install just used. NOT required by any SASpro tool — any failure is
    logged and ignored, never gates a launch. Reusing the caller's index matters:
    an unpinned torchaudio from the wrong index can pull a mismatched (e.g. CPU)
    torch and clobber a freshly installed GPU build.
    """
    _tv, ta = _TORCH_COMPAT.get(torch_family, (None, None))
    spec = f"torchaudio=={ta}" if ta else "torchaudio"
    try:
        env = _clean_subprocess_env()
        r = subprocess.run(
            [str(venv_python), "-m", "pip", *pip_base, spec],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, **_safe_text_kwargs(),
        )
        if r.returncode == 0:
            status_cb(f"[RT] Added optional torchaudio ({spec}).")
        else:
            status_cb("[RT] torchaudio unavailable on this index/Python — skipping (optional).")
    except Exception as e:
        status_cb(f"[RT] torchaudio best-effort install errored ({type(e).__name__}); skipping (optional).")


# ──────────────────────────────────────────────────────────────────────────────
# Core torch install — index-url strategy (no URL probing)
# ──────────────────────────────────────────────────────────────────────────────

def _install_torch(
    venv_python,
    prefer_cuda: bool,
    prefer_xpu: bool,
    prefer_dml: bool,
    prefer_rocm: bool = False,
    status_cb=print,
):
    """
    Install torch/torchvision into the runtime venv using pip --index-url.
    No URL probing — the PyTorch CDN blocks HEAD requests (403).
    pip handles 404/no-match gracefully.

    cp314 + CUDA: wheels exist from torch 2.9.x onward on cu126+.
    """
    sysname = platform.system()
    machine = platform.machine().lower()

    def _pip_install_ok(cmd: list[str]) -> bool:
        env = _clean_subprocess_env()
        r = subprocess.run(
            [str(venv_python), "-m", "pip", *cmd],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            env=env, **_safe_text_kwargs(),
        )
        if r.returncode != 0:
            tail = (r.stdout or "").strip()
            status_cb(tail[-4000:])
        return r.returncode == 0

    # Keep venv tools fresh
    _pip_install_ok(["install", "--upgrade", "pip", "setuptools", "wheel"])

    cp = _cp_tag(venv_python)
    ver = _venv_pyver(venv_python)

    if not cp or not ver:
        raise RuntimeError("Could not determine Python version of the runtime venv.")

    plat = _platform_tag(venv_python)
    status_cb(f"[RT] Runtime: Python {ver[0]}.{ver[1]}, cp={cp}, platform={plat}")

    # ── macOS Apple Silicon → MPS (PyPI, no CUDA) ─────────────────────────────
    if sysname == "Darwin" and ("arm64" in machine or "aarch64" in machine):
        status_cb("Installing PyTorch for macOS arm64 (MPS via PyPI)…")
        ladder = _TORCH_VERSION_LADDER.get((ver[0], ver[1]), ["2.11.*"])
        base_pypi = ["install", "--prefer-binary", "--no-cache-dir"]
        for tv in ladder:
            fam = tv.replace(".*", "")
            if _pip_install_ok(base_pypi + [f"torch=={tv}", "torchvision"]):
                _best_effort_torchaudio(venv_python, base_pypi, fam, status_cb=status_cb)
                return
        raise RuntimeError("Failed to find a matching PyTorch wheel for macOS arm64.")

    # ── macOS Intel (x86_64) → CPU only, PyPI ─────────────────────────────────
    # PyTorch's last x86_64 macOS wheels are torch 2.2.2 / torchvision 0.17.2,
    # covering cp38–cp312.  There are NO cp313/cp314 x86_64 wheels, and 2.3.0+
    # dropped x86_64 macOS entirely.  So Python 3.12 works (CPU only); 3.13+ has
    # nothing, and we bail early so pip never tries to build torch from sdist.
    if sysname == "Darwin":
        # Only 3.13+ is unsupported on Intel — 3.12 has a real cp312 2.2.2 wheel.
        if ver[1] >= 13:
            raise RuntimeError(
                f"PyTorch publishes no macOS x86_64 (Intel) wheels for "
                f"Python 3.{ver[1]}. The last Intel-Mac build is torch 2.2.2, "
                f"which supports Python ≤ 3.12. Run the SASpro runtime under "
                f"Python 3.12 to enable (CPU-only) torch on this Intel Mac, or "
                f"switch to Apple Silicon / Linux for GPU acceleration."
            )
        status_cb("Installing PyTorch for macOS Intel x86_64 (CPU only, PyPI)…")
        # torch 2.2.2 / torchvision 0.17.2 / torchaudio 2.2.2 are the last
        # x86_64 macOS wheels (cp38–cp312).  Install all three as a matched set —
        # Cosmic Clarity / SyQon import torchaudio, and a cp312 wheel exists, so
        # there is no reason to omit it (this was the "No module named
        # 'torchaudio'" failure Intel users hit after a "successful" install).
        macos_x86_ladder = ["2.2.*", "2.1.*", "2.0.*"]
        base_pypi = ["install", "--prefer-binary", "--no-cache-dir"]
        for v in macos_x86_ladder:
            fam = v.replace(".*", "")
            tv_v, _ta = _TORCH_COMPAT.get(fam, (None, None))
            if tv_v and _pip_install_ok(base_pypi + [f"torch=={v}", f"torchvision=={tv_v}"]):
                _best_effort_torchaudio(venv_python, base_pypi, fam, status_cb=status_cb)
                status_cb(f"Installed torch {v} for macOS x86_64 (CPU).")
                return
            if _pip_install_ok(base_pypi + [f"torch=={v}", "torchvision"]):
                _best_effort_torchaudio(venv_python, base_pypi, fam, status_cb=status_cb)
                status_cb(f"Installed torch {v} for macOS x86_64 (CPU).")
                return
        raise RuntimeError(
            "Failed to install PyTorch for macOS x86_64. No compatible wheel "
            "was found on PyPI for this Python version. PyTorch x86_64 macOS "
            "support ended after 2.2.x."
        )

    # ── AMD ROCm (Linux only) ──────────────────────────────────────────────────
    rocm_arch = _detect_rocm_arch() if (prefer_rocm and sysname == "Linux") else ""
    rocm_ver = _detect_rocm_version(status_cb=status_cb) if (prefer_rocm and sysname == "Linux") else ""

    if rocm_arch:
        status_cb(f"ROCm GPU detected: {rocm_arch}" + (f" (ROCm {rocm_ver})" if rocm_ver else ""))
        rocm_candidates: list[tuple[str, str, bool]] = []

        if rocm_arch in _ROCM_AMD_GFX_BUCKETS_WITH_TORCH:
            rocm_candidates.append((
                f"amd-gfx-nightly:{rocm_arch}",
                f"https://rocm.nightlies.amd.com/v2/{rocm_arch}/",
                True,
            ))
        else:
            status_cb(f"ROCm arch {rocm_arch}: no AMD gfx nightly bucket; trying PyTorch nightly ROCm.")

        env_rocm_nightly = (os.getenv("SASPRO_ROCM_NIGHTLY_INDEX") or "").strip()
        if env_rocm_nightly:
            rocm_candidates.insert(0, ("env-rocm-nightly", env_rocm_nightly.rstrip("/"), True))

        for label, url in _ordered_rocm_nightly_indices(rocm_ver, status_cb=status_cb):
            rocm_candidates.append((f"pytorch-nightly:{label}", url, True))

        ladder = _TORCH_VERSION_LADDER.get((ver[0], ver[1]), ["2.11.*"])

        for label, url, use_pre in rocm_candidates:
            status_cb(f"Trying PyTorch ROCm wheels from {label}…")
            base = ["install", "--prefer-binary", "--no-cache-dir", "--index-url", url]
            if use_pre:
                base.append("--pre")

            installed = False
            for v in ladder:
                fam = v.replace(".*", "")
                tv_v, _ = _TORCH_COMPAT.get(fam, (None, None))
                if tv_v and _pip_install_ok(base + [f"torch=={v}", f"torchvision=={tv_v}"]):
                    installed = True
                    break
            if not installed:
                installed = _pip_install_ok(base + ["torch", "torchvision"])

            if installed:
                ok, cuda_tag, err = _check_cuda_in_venv(venv_python, status_cb=status_cb)
                if ok:
                    _best_effort_torchaudio(venv_python, base, fam, status_cb=status_cb)
                    status_cb(f"Installed PyTorch ROCm from {label} (torch.version.cuda={cuda_tag}).")
                    return
                # Distinguish the two ROCm failure modes so the log points at the
                # actual fix, rather than just cycling indices silently.
                errs = (err or "")
                if "invalid device function" in errs.lower() or "no kernel image" in errs.lower():
                    status_cb(
                        f"ROCm wheel from {label} has NO kernels for {rocm_arch} "
                        f"(HIP: invalid device function). This is an arch/wheel mismatch, "
                        f"not a driver problem — trying next index…"
                    )
                elif "hsa" in errs.lower() or "page fault" in errs.lower() or "walker_error" in errs.lower():
                    status_cb(
                        f"ROCm wheel from {label} loaded but the GPU faulted "
                        f"({errs[:200]}). Often a driver/runtime mismatch (DKMS on an "
                        f"APU, or a stale HSA_OVERRIDE_GFX_VERSION). Trying next index…"
                    )
                else:
                    status_cb(f"ROCm check failed from {label} (cuda_tag={cuda_tag!r}, err={errs[:200]!r}). Trying next…")
                _pip_install_ok(["uninstall", "-y", "torch", "torchvision", "torchaudio"])
            else:
                status_cb(f"No compatible PyTorch ROCm wheels from {label}.")

        status_cb("ROCm install attempts failed. Falling back to other backends…")

    # ── Intel XPU ─────────────────────────────────────────────────────────────
    INTEL_XPU_INDEX = "https://download.pytorch.org/whl/xpu"
    if prefer_xpu and sysname in ("Windows", "Linux"):
        status_cb("Trying PyTorch Intel XPU wheels…")
        ladder = _TORCH_VERSION_LADDER.get((ver[0], ver[1]), ["2.11.*"])
        base = ["install", "--prefer-binary", "--no-cache-dir", "--index-url", INTEL_XPU_INDEX]
        installed = False
        for v in ladder:
            fam = v.replace(".*", "")
            tv_v, _ = _TORCH_COMPAT.get(fam, (None, None))
            if tv_v and _pip_install_ok(base + [f"torch=={v}", f"torchvision=={tv_v}"]):
                installed = True
                break
        if not installed:
            installed = _pip_install_ok(base + ["torch", "torchvision"])

        if installed:
            ok, err = _check_xpu_in_venv(venv_python, status_cb=status_cb)
            if ok:
                _best_effort_torchaudio(venv_python, base, fam, status_cb=status_cb)
                status_cb("Installed PyTorch Intel XPU.")
                return
            status_cb(f"XPU runtime test failed: {err!r}. Uninstalling and falling back…")
            _pip_install_ok(["uninstall", "-y", "torch", "torchvision", "torchaudio"])
        else:
            status_cb("No matching Intel XPU wheel for this Python/OS.")

    # ── CUDA: index-url installs walking version + cu-tag ladder ──────────────
    if prefer_cuda and sysname in ("Windows", "Linux"):
        cuda_ver = _detect_cuda_version(status_cb=status_cb)

        if cuda_ver is None:
            status_cb("[RT] CUDA not detected on this system; skipping CUDA install.")
        else:
            cu_tag = _cuda_ver_to_cu_tag(cuda_ver)
            if cu_tag is None:
                status_cb(
                    f"[RT] CUDA {cuda_ver[0]}.{cuda_ver[1]} is too old for current PyTorch wheels. "
                    "Falling back to CPU."
                )
            else:
                status_cb(
                    f"[RT] CUDA {cuda_ver[0]}.{cuda_ver[1]} -> {cu_tag}, "
                    f"installing via pip index-url for {cp}…"
                )

                all_cu_tags = ["cu130", "cu129", "cu128", "cu126", "cu124", "cu121", "cu118"]
                cu_tag_order = [cu_tag] + [t for t in all_cu_tags if t != cu_tag]

                installed_cuda = False
                for try_cu in cu_tag_order:
                    index_url = f"{_PYTORCH_WHL_BASE}/{try_cu}"

                    for torch_ver in _TORCH_VERSION_LADDER_ORDERED:
                        avail_cu = _TORCH_CUDA_AVAILABILITY.get(torch_ver, set())
                        avail_cp = _TORCH_CUDA_PYTHON_AVAILABILITY.get(torch_ver, set())
                        if try_cu not in avail_cu or cp not in avail_cp:
                            continue

                        tv_ver = _TORCHVISION_FOR_TORCH.get(torch_ver, "")
                        status_cb(f"[RT] Trying torch=={torch_ver}+{try_cu} via {index_url}…")

                        base = ["install", "--prefer-binary", "--no-cache-dir",
                                "--index-url", index_url]

                        if tv_ver:
                            ok = _pip_install_ok(base + [f"torch=={torch_ver}", f"torchvision=={tv_ver}"])
                        else:
                            ok = _pip_install_ok(base + [f"torch=={torch_ver}", "torchvision"])

                        if not ok:
                            continue

                        cuda_ok, cuda_tag_found, err = _check_cuda_in_venv(venv_python, status_cb=status_cb)
                        if cuda_ok:
                            _best_effort_torchaudio(
                                venv_python, base,
                                ".".join(torch_ver.split(".")[:2]),
                                status_cb=status_cb,
                            )
                            status_cb(f"[RT] CUDA verified (torch {torch_ver}+{try_cu}, cuda={cuda_tag_found}).")
                            installed_cuda = True
                            break
                        else:
                            status_cb(
                                f"[RT] Installed from {try_cu} but CUDA not active "
                                f"(cuda_tag={cuda_tag_found!r}, err={err!r}). Uninstalling…"
                            )
                            _pip_install_ok(["uninstall", "-y", "torch", "torchvision"])

                    if installed_cuda:
                        return

                if not installed_cuda:
                    status_cb(
                        f"[RT] Could not install a working CUDA torch for {cp}. "
                        "Falling back to CPU."
                    )

    # ── DirectML (Windows, non-NVIDIA) ────────────────────────────────────────
    if sysname == "Windows" and prefer_dml:
        status_cb("Installing PyTorch with DirectML (torch-directml)…")
        _pip_install_ok(["uninstall", "-y", "torch", "torchvision", "torch-directml"])

        dml_ok = _pip_install_ok(["install", "--prefer-binary", "--no-cache-dir", "torch-directml"])

        if not dml_ok:
            status_cb("[RT] torch-directml is not available for this system/Python. Falling back to CPU.")
        else:
            _pip_install_ok(["install", "--prefer-binary", "--no-cache-dir", "torchvision"])

            code = (
                "import torch, torch_directml; d=torch_directml.device(); "
                "x=torch.tensor([1]).to(d); y=torch.tensor([2]).to(d); print(int((x+y).item()))"
            )
            r = subprocess.run(
                [str(venv_python), "-c", code],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                env=_clean_subprocess_env(), **_safe_text_kwargs(),
            )
            if r.returncode != 0 or "3" not in (r.stdout or ""):
                status_cb((r.stdout or "")[-2000:])
                status_cb("[RT] torch-directml installed but verification failed. Falling back to CPU.")
                _pip_install_ok(["uninstall", "-y", "torch", "torchvision", "torch-directml"])
            else:
                status_cb("Installed DirectML backend successfully.")
                return

    # ── CPU fallback ──────────────────────────────────────────────────────────
    status_cb(f"[RT] Installing PyTorch (CPU) for {cp}…")

    ladder = _TORCH_VERSION_LADDER.get((ver[0], ver[1]), ["2.11.*"])

    cpu_index = f"{_PYTORCH_WHL_BASE}/cpu"
    base_cpu = ["install", "--prefer-binary", "--no-cache-dir", "--index-url", cpu_index]

    for v in ladder:
        fam = v.replace(".*", "")
        tv_v, _ta = _TORCH_COMPAT.get(fam, (None, None))
        if tv_v and _pip_install_ok(base_cpu + [f"torch=={v}", f"torchvision=={tv_v}"]):
            _best_effort_torchaudio(venv_python, base_cpu, fam, status_cb=status_cb)
            status_cb(f"[RT] CPU torch {v} installed via PyTorch CPU index.")
            return
        if _pip_install_ok(base_cpu + [f"torch=={v}", "torchvision"]):
            _best_effort_torchaudio(venv_python, base_cpu, fam, status_cb=status_cb)
            status_cb(f"[RT] CPU torch {v} installed via PyTorch CPU index.")
            return

    status_cb("[RT] PyTorch CPU index failed; trying PyPI…")
    base_pypi = ["install", "--prefer-binary", "--no-cache-dir"]
    for v in ladder:
        fam = v.replace(".*", "")
        tv_v, _ta = _TORCH_COMPAT.get(fam, (None, None))
        if tv_v and _pip_install_ok(base_pypi + [f"torch=={v}", f"torchvision=={tv_v}"]):
            _best_effort_torchaudio(venv_python, base_pypi, fam, status_cb=status_cb)
            return
        if _pip_install_ok(base_pypi + [f"torch=={v}", "torchvision"]):
            _best_effort_torchaudio(venv_python, base_pypi, fam, status_cb=status_cb)
            return

    raise RuntimeError(
        f"Failed to install any compatible PyTorch wheel for {cp}."
    )


# ──────────────────────────────────────────────────────────────────────────────
# Public entry points
# ──────────────────────────────────────────────────────────────────────────────

def _venv_import_probe(venv_python: Path, modname: str) -> tuple[bool, str]:
    code = (
        "import warnings as _w\n"
        "_w.filterwarnings('ignore')\n"
        "import importlib, sys\n"
        f"m=importlib.import_module('{modname}')\n"
        "print('OK', getattr(m,'__version__',None), getattr(m,'__file__',None))\n"
    )
    r = subprocess.run(
        [str(venv_python), "-c", code],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        env=_clean_subprocess_env(), **_safe_text_kwargs(),
    )
    out = (r.stdout or "").strip()

    if r.returncode == 0:
        for line in out.splitlines():
            line = line.strip()
            if line.startswith("OK"):
                return True, line

    return False, out[-4000:] if out else "no output"


def _write_torch_marker(marker: Path, status_cb=print, *, require_torchaudio: bool = False) -> None:
    rt = marker.parent
    vp = _venv_paths(rt)["python"]

    ok_t, out_t = _venv_import_probe(vp, "torch")
    ok_v, out_v = _venv_import_probe(vp, "torchvision")
    ok_a, out_a = _venv_import_probe(vp, "torchaudio")

    payload = {
        "installed": bool(ok_t),
        "when": int(time.time()),
        "python": None,
        "torch": None, "torchvision": None, "torchaudio": None,
        "torch_file": None, "torchvision_file": None, "torchaudio_file": None,
        "require_torchaudio": bool(require_torchaudio),
        "probe": {"torch": out_t, "torchvision": out_v, "torchaudio": out_a},
    }

    try:
        r = subprocess.run(
            [str(vp), "-c", "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            env=_clean_subprocess_env(), **_safe_text_kwargs(),
        )
        if r.returncode == 0:
            payload["python"] = (r.stdout or "").strip()
    except Exception:
        pass

    def _parse_ok(s: str):
        try:
            parts = s.split(" ", 2)
            return (parts[1] if len(parts) > 1 else None), (parts[2] if len(parts) > 2 else None)
        except Exception:
            return None, None

    if ok_t:
        payload["torch"], payload["torch_file"] = _parse_ok(out_t)
    if ok_v:
        payload["torchvision"], payload["torchvision_file"] = _parse_ok(out_v)
    if ok_a:
        payload["torchaudio"], payload["torchaudio_file"] = _parse_ok(out_a)

    try:
        marker.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        status_cb(f"[RT] Wrote marker: {marker}")
    except Exception as e:
        status_cb(f"[RT] Failed to write marker {marker}: {e!r}")


def _venv_has_torch_stack(
    vp: Path,
    status_cb=print,
    *,
    require_torchaudio: bool = False,
) -> tuple[bool, dict]:
    ok_t, out_t = _venv_import_probe(vp, "torch")
    ok_v, out_v = _venv_import_probe(vp, "torchvision")
    ok_a, out_a = _venv_import_probe(vp, "torchaudio")
    info = {
        "torch": (ok_t, out_t),
        "torchvision": (ok_v, out_v),
        "torchaudio": (ok_a, out_a),
    }
    ok_all = (ok_t and ok_v and ok_a) if require_torchaudio else (ok_t and ok_v)
    return ok_all, info


def _marker_says_ready(
    marker: Path,
    site: Path,
    venv_ver: tuple[int, int] | None,
    *,
    require_torchaudio: bool = False,
    max_age_days: int = 180,
) -> bool:
    try:
        if not marker.exists():
            return False
        raw = marker.read_text(encoding="utf-8", errors="replace")
        data = json.loads(raw) if raw else {}
        if not isinstance(data, dict) or not data.get("installed", False):
            return False

        when = data.get("when")
        if isinstance(when, (int, float)):
            if max(0.0, time.time() - float(when)) > (max_age_days * 86400):
                return False

        py = data.get("python")
        if not (isinstance(py, str) and py.strip()):
            return False
        try:
            maj_s, min_s = py.strip().split(".", 1)
            marker_ver = (int(maj_s), int(min_s))
        except Exception:
            return False
        if venv_ver is None or marker_ver != venv_ver:
            return False

        site_s = str(site)

        def _under_site(p: str | None) -> bool:
            return bool(p and isinstance(p, str) and site_s in p)

        if not _under_site(data.get("torch_file")):
            return False
        if not _under_site(data.get("torchvision_file")):
            return False
        if require_torchaudio and not _under_site(data.get("torchaudio_file")):
            return False
        return True
    except Exception:
        return False


def _cache_file(rt: Path) -> Path:
    return rt / "torch_cache.json"


def _fcache_get(rt: Path) -> dict | None:
    try:
        p = _cache_file(rt)
        if not p.exists():
            return None
        raw = p.read_text(encoding="utf-8", errors="replace")
        return json.loads(raw) if raw else None
    except Exception:
        return None


def _fcache_set(rt: Path, payload: dict) -> None:
    try:
        p = _cache_file(rt)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp.replace(p)
    except Exception:
        pass


def _fcache_clear(rt: Path) -> None:
    try:
        p = _cache_file(rt)
        if p.exists():
            p.unlink()
    except Exception:
        pass


# ──────────────────────────────────────────────────────────────────────────────
# Swapping a CPU build for a GPU one
# ──────────────────────────────────────────────────────────────────────────────
# import_torch only installs when torch is missing, so a CPU build put in while
# the graphics driver was down stayed after the driver was fixed. The running
# SASpro has that build loaded (and Windows locks its DLLs), so it is never
# replaced in place: Install/Repair asks for the swap (request_torch_swap), the
# next start sets the old venv aside before anything loads it
# (apply_pending_torch_swap), and the setup manager then installs the right
# build in the background (take_swap_install). The models folder sits beside
# the venv by default and is left alone.

_SWAP_FILE = "replace_torch.json"


def torch_build(torch) -> str:
    """What a loaded torch was built for: cuda, rocm, xpu or cpu ('' for the
    stub injected when torch is missing)."""
    if str(getattr(torch, "__version__", "")) == "0.0.0+unavailable":
        return ""
    ver = getattr(torch, "version", None)
    if getattr(ver, "hip", None):
        return "rocm"
    if getattr(ver, "cuda", None):
        return "cuda"
    if "+xpu" in str(getattr(torch, "__version__", "")):
        return "xpu"
    try:
        if torch.xpu._is_compiled():
            return "xpu"
    except Exception:
        pass
    return "cpu"


def torch_is_from_runtime(torch) -> bool:
    """True when the loaded torch lives in SASpro's runtime, not in the Python
    SASpro itself runs on (a source checkout with its own torch)."""
    try:
        here = Path(torch.__file__).resolve()
        rt = _user_runtime_dir(status_cb=lambda *_: None).resolve()
        return rt in here.parents
    except Exception:
        return False


def _swap_path(rt: Path) -> Path:
    return rt / _SWAP_FILE


def _read_swap(rt: Path) -> dict | None:
    try:
        data = json.loads(_swap_path(rt).read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _write_swap(rt: Path, data: dict) -> None:
    p = _swap_path(rt)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(p)


def request_torch_swap(backend: str, preferred: str, found: str, hw: str = "") -> None:
    """Replace the runtime's PyTorch (`found`, a CPU build) with a `backend`
    build, starting at the next start. `hw` is what the driver offered then
    ("CUDA 12.8"); see swap_note."""
    rt = _user_runtime_dir(status_cb=lambda *_: None)
    _write_swap(rt, {"stage": "restart", "backend": backend,
                     "preferred": preferred or "auto", "found": found, "hw": hw,
                     "asked": time.strftime("%Y-%m-%d %H:%M:%S")})


def swap_note() -> dict | None:
    """The swap note: stage "restart" (asked for), "install" (old build set
    aside at this start), "installed" (the new build was installed; kept so a
    swap that ended on the CPU build again isn't repeated with the same
    driver)."""
    try:
        return _read_swap(_user_runtime_dir(status_cb=lambda *_: None))
    except Exception:
        return None


def clear_torch_swap() -> None:
    """Forget a swap: nothing to replace (the build is right, or the user
    chose CPU). A note at stage "install" belongs to this start's install and
    stays."""
    try:
        rt = _user_runtime_dir(status_cb=lambda *_: None)
        req = _read_swap(rt)
        if req is not None and req.get("stage") != "install":
            _swap_path(rt).unlink()
    except Exception:
        pass


def torch_swap_pending() -> bool:
    """A swap was asked for and waits for SASpro to restart."""
    req = swap_note()
    return bool(req) and req.get("stage") == "restart"


def apply_pending_torch_swap(status_cb=print) -> None:
    """At start, before anything imports torch: if a swap was asked for, move
    the runtime venv aside (nothing has it loaded yet), so this start finds no
    PyTorch, and leave the note for take_swap_install. Venvs set aside before
    are deleted in the background. A venv that can't be moved yet (another
    SASpro still running from it) is tried again on the next start."""
    try:
        rt = _user_runtime_dir(status_cb=lambda *_: None)
    except Exception:
        return
    req = _read_swap(rt)
    if req and req.get("stage") == "restart":
        venv = rt / "venv"
        if venv.exists():
            aside = rt / f"venv.replaced-{time.strftime('%Y%m%d-%H%M%S')}"
            try:
                venv.rename(aside)
            except OSError as e:
                status_cb(f"[RT] PyTorch swap waits: could not set {venv} aside ({e}); "
                          "trying again on the next start")
                return
        for p in (rt / "torch_installed.json", _cache_file(rt)):
            try:
                p.unlink()
            except OSError:
                pass
        req["stage"] = "install"
        try:
            _write_swap(rt, req)
        except OSError:
            pass
        status_cb(f"[RT] PyTorch swap: set the {req.get('found')} build aside; "
                  f"the {req.get('backend')} build installs once SASpro is up")
    try:
        old = sorted(p for p in rt.glob("venv.replaced-*") if p.is_dir())
    except OSError:
        old = []
    if old:
        import threading

        def _delete():
            for d in old:
                shutil.rmtree(d, ignore_errors=True)

        threading.Thread(target=_delete, name="saspro-old-torch-cleanup", daemon=True).start()


def take_swap_install() -> str | None:
    """After a start that set the old build aside: the Preferences backend to
    install with, once (the note moves on to "installed"). None if there is
    nothing to do."""
    try:
        rt = _user_runtime_dir(status_cb=lambda *_: None)
        req = _read_swap(rt)
        if not req or req.get("stage") != "install":
            return None
        req["stage"] = "installed"
        _write_swap(rt, req)
    except Exception:
        return None
    return str(req.get("preferred") or "auto")


def import_torch(
    prefer_cuda: bool = True,
    prefer_xpu: bool = False,
    prefer_dml: bool = False,
    prefer_rocm: bool = False,
    status_cb=print,
    *,
    require_torchaudio: bool = False,
    allow_install: bool = False,
):
    # Guard: callers may pass status_cb=None. Normalize to a no-op so the
    # many status_cb(...) calls below don't crash with 'NoneType' not callable.
    if not callable(status_cb):
        status_cb = lambda *a, **k: None    

    """Return the runtime-venv torch module, installing if allow_install=True."""
    global _TORCH_CACHED
    if _TORCH_CACHED is not None:
        return _TORCH_CACHED
    _install_worker_path_guard()      # every path below may prepend the venv
    prefer_runtime_torch()            # in a worker it is already on the path, but not first

    # torchaudio is installed opportunistically (see _install_torch) but is NOT a
    # required dependency of any SASpro tool. Never let its absence gate import,
    # marker validation, or install — force off regardless of caller so a missing
    # or failed torchaudio can't block startup.
    require_torchaudio = False

    # Conservative ROCm redirect on Linux
    if platform.system() == "Linux" and prefer_cuda and not prefer_rocm:
        try:
            rocm_arch = _detect_rocm_arch()
            if rocm_arch:
                try:
                    import importlib as _il
                    _t = _il.import_module("torch")
                    has_cuda_now = bool(getattr(_t, "cuda", None) and _t.cuda.is_available())
                    hip_now = bool(getattr(getattr(_t, "version", None), "hip", None))
                    if not (has_cuda_now and not hip_now):
                        prefer_cuda = False
                        prefer_rocm = True
                        status_cb(f"[RT] AMD ROCm GPU detected ({rocm_arch}); redirecting to ROCm.")
                except Exception:
                    prefer_cuda = False
                    prefer_rocm = True
                    status_cb(f"[RT] AMD ROCm GPU detected ({rocm_arch}); redirecting to ROCm.")
        except Exception:
            pass

    if platform.system() == "Windows" and prefer_cuda:
        prefer_dml = False

    def _write_cache_best_effort(rt: Path, site: Path, venv_ver: tuple[int, int] | None):
        try:
            import torch as _t
            import torchvision as _tv
            _ta = None
            if require_torchaudio:
                import torchaudio as _ta
            _fcache_set(rt, {
                "tag": rt.name,
                "rt_dir": str(rt),
                "site": str(site),
                "python": (f"{venv_ver[0]}.{venv_ver[1]}" if venv_ver else ""),
                "torch": getattr(_t, "__version__", None),
                "torchvision": getattr(_tv, "__version__", None),
                "torchaudio": getattr(_ta, "__version__", None) if _ta else None,
                "when": int(time.time()),
                "require_torchaudio": bool(require_torchaudio),
            })
        except Exception:
            pass

    def _raise_missing_runtime(info: dict, fallback_detail: str | None = None) -> None:
        missing = [k for k in ("torch", "torchvision") if not info[k][0]]
        if require_torchaudio and not info["torchaudio"][0]:
            missing.append("torchaudio")
        gpu = prefer_cuda or prefer_xpu or prefer_dml or prefer_rocm
        head = (
            "GPU acceleration runtime is not installed or is incomplete."
            if gpu else
            "Hardware acceleration runtime is not installed or is incomplete."
        )
        parts = [head, f"Missing packages in runtime venv: {', '.join(missing)}"]
        # When the in-process fallback below tried to import torch/torchvision
        # itself and hit a concrete error (typically an ABI mismatch such as
        # ``operator torchvision::nms does not exist`` from a torch and
        # torchvision that were built against different releases, or a HIP
        # library the installed torch expects that this GPU / driver does not
        # actually support), thread that error through the message so the
        # popup shows something searchable instead of a generic "install GPU
        # Acceleration" hint that will not help.
        if fallback_detail:
            parts.append(f"Underlying error: {fallback_detail}")
            parts.append(
                "This usually means the installed torch and torchvision were "
                "built against different versions of each other, or the GPU / "
                "driver combination is not fully supported by the installed "
                "runtime."
            )
        if gpu:
            parts.append(
                "Please go to Settings -> Preferences and install GPU "
                "Acceleration before running Cosmic Clarity, SyQon, or other "
                "hardware accelerated tools."
            )
        msg = "\n\n".join(parts)
        status_cb(f"[RT] {msg}")
        raise RuntimeError(msg)

    _rt_dbg(f"sys.frozen={getattr(sys, 'frozen', False)}", status_cb)
    _rt_dbg(f"sys.executable={sys.executable}", status_cb)
    _rt_dbg(f"sys.version={sys.version}", status_cb)
    _rt_dbg(f"SASPRO_RUNTIME_DIR={os.getenv('SASPRO_RUNTIME_DIR')!r}", status_cb)
    _rt_dbg(
        f"prefs: cuda={prefer_cuda} xpu={prefer_xpu} dml={prefer_dml} rocm={prefer_rocm} "
        f"allow_install={allow_install}",
        status_cb,
    )

    _ban_shadow_torch_paths(status_cb=status_cb)
    _purge_bad_torch_from_sysmodules(status_cb=status_cb, rocm=prefer_rocm)

    rt = _user_runtime_dir(status_cb=status_cb)
    vp = _ensure_venv(rt, status_cb=status_cb)

    # In-process loadability guard. Must run BEFORE any import path -- including
    # the fast caches below -- because a wrong-ABI runtime can never import here,
    # and the out-of-process venv probe (which runs the venv's own python) will
    # happily report ok=True for it. Subprocess-free (a filesystem glob), so it
    # does not defeat the zero-subprocess fast-cache path below.
    try:
        if platform.system() == "Windows":
            _abi_sites = [vp.parent.parent / "Lib" / "site-packages"]
        else:
            _abi_sites = list((vp.parent.parent / "lib").glob("python3.*/site-packages"))
    except Exception:
        _abi_sites = []
    for _site in _abi_sites:
        _mm = _abi_mismatch(_site)
        if _mm is not None:
            _inst, _host = _mm
            _detail = (
                "AI runtime / interpreter version mismatch.\n"
                f"  App interpreter : {_host} (Python {sys.version_info.major}.{sys.version_info.minor})\n"
                f"  Installed torch : {_inst}\n\n"
                f"torch/_C.{_inst}-... is built for Python {_inst[2]}.{_inst[3:]} and "
                f"cannot load into this Python {sys.version_info.major}.{sys.version_info.minor} "
                f"process (it needs python{_inst[2:]}.dll, which is not this "
                f"interpreter). The runtime was built with the wrong Python.\n\n"
                f"Fix: delete the runtime folder below and reinstall Hardware "
                f"Acceleration; SAS Pro will rebuild it with Python "
                f"3.{sys.version_info.minor}.\n  {rt}"
            )
            status_cb("[RT] " + _detail.replace("\n", " "))
            raise RuntimeError(_detail)

    # Ultra-fast file cache path
    try:
        qc = _fcache_get(rt)
        if qc:
            site_s = (qc.get("site") or "").strip()
            rt_s = (qc.get("rt_dir") or "").strip()
            req_ta = bool(qc.get("require_torchaudio", False))
            tag = (qc.get("tag") or "").strip()
            # rt_dir must be THIS runtime: a cache copied along with a moved
            # runtime names the old folder, which may still exist until the
            # deferred delete and must not be imported from.
            if (
                tag == rt.name
                and site_s and Path(site_s).exists()
                and rt_s and Path(rt_s).exists()
                and os.path.normcase(os.path.abspath(rt_s)) == os.path.normcase(os.path.abspath(str(rt)))
                and (req_ta == require_torchaudio)
            ):
                status_cb("[RT] File cache hit; attempting zero-subprocess import.")
                _put_runtime_site_on_path(site_s)
                _demote_shadow_torch_paths(status_cb=status_cb)
                _purge_bad_torch_from_sysmodules(status_cb=status_cb, rocm=prefer_rocm)
                _register_dll_dirs_for_frozen(Path(site_s), vp, status_cb=status_cb)
                if getattr(sys, "frozen", False):
                    try:
                        os.chdir(Path.home())
                    except Exception:
                        pass
                import torch
                # No torchvision here. Importing it costs ~2.5 s per session
                # (it pulls in torch._dynamo, sympy and its custom-op registry)
                # and only the satellite engine uses it, which imports it
                # itself. This cache entry was written after torchvision
                # imported cleanly, and the slower paths below still check it.
                if require_torchaudio:
                    import torchaudio
                _TORCH_CACHED = torch
                return torch
    except Exception as e:
        status_cb(f"[RT] File-cache fast-path failed: {type(e).__name__}: {e}. Continuing…")
        _fcache_clear(rt)

    site = _site_packages(vp)
    marker = rt / "torch_installed.json"
    venv_ver = _venv_pyver(vp)

    _rt_dbg(f"venv_ver={venv_ver}", status_cb)
    _rt_dbg(f"rt={rt}", status_cb)
    _rt_dbg(f"venv_python={vp}", status_cb)
    _rt_dbg(f"marker={marker} exists={marker.exists()}", status_cb)
    _rt_dbg(f"site={site}", status_cb)

    try:
        _ensure_numpy(vp, status_cb=status_cb)
    except Exception:
        pass

    # Marker fast path
    try:
        if _marker_says_ready(marker, site, venv_ver, require_torchaudio=require_torchaudio):
            status_cb("[RT] Marker valid; attempting fast in-process import.")
            _put_runtime_site_on_path(str(site))
            _demote_shadow_torch_paths(status_cb=status_cb)
            _purge_bad_torch_from_sysmodules(status_cb=status_cb, rocm=prefer_rocm)
            _register_dll_dirs_for_frozen(site, vp, status_cb=status_cb) 
            if getattr(sys, "frozen", False):
                try:
                    os.chdir(Path.home())
                except Exception:
                    pass
            import torch
            import torchvision
            if require_torchaudio:
                import torchaudio
            try:
                _write_torch_marker(marker, status_cb=status_cb)
            except Exception:
                pass
            _TORCH_CACHED = torch
            _write_cache_best_effort(rt, site, venv_ver)
            return torch
    except Exception as e:
        status_cb(f"[RT] Marker fast-path failed: {type(e).__name__}: {e}. Falling back…")
        try:
            _fcache_clear(rt)
        except Exception:
            pass

    # Definitive venv probe
    ok_all, info = _venv_has_torch_stack(vp, status_cb=status_cb, require_torchaudio=require_torchaudio)
    status_cb(
        "[RT] venv probe: "
        f"torch={info['torch'][0]} "
        f"torchvision={info['torchvision'][0]} "
        f"torchaudio={info['torchaudio'][0]}"
    )

    if not ok_all:
        # In-process false-negative recovery.
        #
        # The subprocess probe above runs ``venv_python -c "import torch"``.
        # It's the safest way to check whether the venv is really installable
        # WITHOUT risking a hard crash of THIS interpreter — but it can also
        # be a false negative. Two scenarios we've hit in the wild:
        #
        #   1. A user manually pip-installed a working torch build into the
        #      venv (e.g. ROCm on Linux). No fast-path marker got written,
        #      so we fell through to the subprocess probe, which reports
        #      "not installed" because the parent process's environment
        #      (LD_LIBRARY_PATH pointing at bundled libs, PYTHONHOME, or a
        #      PyInstaller _MEIPASS trail) breaks the venv python's own
        #      import of torch — even though the same import works fine
        #      IN THIS process, which has already been configured for the
        #      venv's runtime.
        #   2. Any environment where the parent has GPU-vendor env vars
        #      that only make sense once torch is loaded in-process
        #      (ROCM_PATH pointing at libs an isolated subprocess can't
        #      resolve, etc.).
        #
        # settings.py's Backend line proves this happens: it does an
        # in-process import via ``importlib.import_module("torch")`` and
        # cheerfully shows "ROCm (…)" while THIS function was about to
        # raise "GPU acceleration runtime is not installed" for the same
        # runtime. Reconcile the two by trying an in-process import here
        # before we conclude anything. If it works, we know torch is
        # really usable and we cache/marker it so the next launch takes
        # the fast path.
        _fallback_detail: str | None = None
        try:
            _put_runtime_site_on_path(str(site))
            _demote_shadow_torch_paths(status_cb=status_cb)
            _purge_bad_torch_from_sysmodules(status_cb=status_cb, rocm=prefer_rocm)
            _register_dll_dirs_for_frozen(site, vp, status_cb=status_cb)
            if getattr(sys, "frozen", False):
                try:
                    os.chdir(Path.home())
                except Exception:
                    pass
            import torch as _t_probe
            import torchvision as _tv_probe  # noqa: F401
            if require_torchaudio:
                import torchaudio as _ta_probe  # noqa: F401
            # Only accept it if it actually resolves under the runtime
            # venv's site — otherwise we'd be honouring a system torch we
            # explicitly don't want to promote. ``_torch_sanity_check``
            # separately guards against shadow torches and missing C-ext.
            tf = getattr(_t_probe, "__file__", "") or ""
            site_str = str(site)
            site_alt = str(site.parent / "site-packages")
            site_dist = str(site.parent / "dist-packages")
            resolves_under_venv = tf and (
                site_str in tf or site_alt in tf or site_dist in tf
            )
            if resolves_under_venv:
                _torch_sanity_check(status_cb=status_cb)
                status_cb(
                    "[RT] Subprocess probe reported torch missing, but "
                    f"in-process import from the venv succeeded ({tf}). "
                    "Trusting the in-process import."
                )
                _TORCH_CACHED = _t_probe
                # Write the marker + fast-path cache so future launches
                # skip the subprocess probe entirely.
                try:
                    _write_torch_marker(marker, status_cb=status_cb)
                except Exception:
                    pass
                _write_cache_best_effort(rt, site, venv_ver)
                return _t_probe
            else:
                _fallback_detail = (
                    f"in-process torch resolved outside the venv ({tf!r})"
                )
                status_cb(
                    "[RT] In-process fallback imported torch but it does "
                    f"not resolve under the venv ({tf!r}); ignoring."
                )
        except Exception as e:
            _fallback_detail = f"{type(e).__name__}: {e}"
            status_cb(
                f"[RT] In-process fallback also failed "
                f"({_fallback_detail}); honouring the subprocess probe."
            )

        if not allow_install:
            _raise_missing_runtime(info, fallback_detail=_fallback_detail)

        status_cb("[RT] Runtime torch stack missing/incomplete; explicit install allowed. Starting…")
        try:
            _fcache_clear(rt)
        except Exception:
            pass

        with _install_lock(rt):
            ok_all_2, _ = _venv_has_torch_stack(vp, status_cb=status_cb, require_torchaudio=require_torchaudio)
            if not ok_all_2:
                status_cb("[RT] Installing torch stack into runtime venv…")
                _install_torch(
                    vp,
                    prefer_cuda=prefer_cuda,
                    prefer_xpu=prefer_xpu,
                    prefer_dml=prefer_dml,
                    prefer_rocm=prefer_rocm,
                    status_cb=status_cb,
                )

            ok_all_3, info_3 = _venv_has_torch_stack(vp, status_cb=status_cb, require_torchaudio=require_torchaudio)
            status_cb(
                "[RT] post-install probe: "
                f"torch={info_3['torch'][0]} "
                f"torchvision={info_3['torchvision'][0]} "
                f"torchaudio={info_3['torchaudio'][0]}"
            )

            if not ok_all_3:
                missing = [k for k in ("torch", "torchvision") if not info_3[k][0]]
                if require_torchaudio and not info_3["torchaudio"][0]:
                    missing.append("torchaudio")
                msg = (
                    "Hardware acceleration install completed, but runtime is still incomplete.\n\n"
                    f"Missing packages in runtime venv: {', '.join(missing)}\n\n"
                    "Please delete the SASpro runtime folder and try Install/Repair again."
                )
                status_cb(f"[RT] {msg}")
                raise RuntimeError(msg)

            try:
                _write_torch_marker(marker, status_cb=status_cb)
            except Exception:
                pass

        # After a fresh install, skip the in-process import entirely.
        # The first in-process import after a cold install can fail on some cp314
        # builds due to torch.hub side-effect imports that don't work in this
        #sasprocess context. The marker is written and the next launch will use
        # the fast marker path which works cleanly.
        status_cb(
            "[RT] Hardware Acceleration installed successfully. "
            "Please restart SASpro to activate GPU acceleration."
        )
        raise RuntimeError(
            "Hardware Acceleration installed successfully.\n\n"
            "Please restart SASpro to activate GPU acceleration.\n\n"
            "This is expected after a fresh installation — your settings have been saved."
        )

    else:
        try:
            _write_torch_marker(marker, status_cb=status_cb)
        except Exception:
            pass

    # Final in-process import (only reached when torch was already installed
    # before this call — not after a fresh install)
    _put_runtime_site_on_path(str(site))
    _demote_shadow_torch_paths(status_cb=status_cb)
    _purge_bad_torch_from_sysmodules(status_cb=status_cb, rocm=prefer_rocm)
    _register_dll_dirs_for_frozen(site, vp, status_cb=status_cb)
    if getattr(sys, "frozen", False):
        try:
            os.chdir(Path.home())
        except Exception:
            pass
    try:
        import torch
        import torchvision
        if require_torchaudio:
            import torchaudio
        _torch_sanity_check(status_cb=status_cb)
        _TORCH_CACHED = torch
        _write_cache_best_effort(rt, site, venv_ver)
        return torch
    except Exception as e:
        try:
            _fcache_clear(rt)
        except Exception:
            pass

        # One retry: purge and re-register DLL dirs in case torch partially
        # populated sys.modules before add_dll_directory ran, or the first
        # registration attempt missed a required folder.
        retry_err = None
        if not getattr(import_torch, "_dll_retry_done", False):
            import_torch._dll_retry_done = True
            status_cb(f"[RT] In-process import failed ({type(e).__name__}: {e}); retrying once after DLL directory registration…")
            _purge_bad_torch_from_sysmodules(status_cb=status_cb, rocm=prefer_rocm)
            _register_dll_dirs_for_frozen(site, vp, status_cb=status_cb)
            try:
                import torch
                import torchvision
                if require_torchaudio:
                    import torchaudio
                _torch_sanity_check(status_cb=status_cb)
                _TORCH_CACHED = torch
                _write_cache_best_effort(rt, site, venv_ver)
                return torch
            except Exception as e2:
                # Keep e: the first failure is the real one. A second import in
                # the same process can fail for a different reason (newer torch:
                # "... can only be initialized once per process") and hide it.
                retry_err = e2

        ok_all_final, info_final = _venv_has_torch_stack(vp, status_cb=status_cb, require_torchaudio=require_torchaudio)
        msg = "\n".join([f"{k}: ok={ok} :: {out}" for k, (ok, out) in info_final.items()])

        # If the installed runtime's ABI doesn't match this interpreter, THAT is
        # the cause -- say so exactly, and skip the DLL forensic (its shadow
        # heuristics are noise here and point away from the real problem).
        _mm = _abi_mismatch(site)
        if _mm is not None:
            _inst, _host = _mm
            raise RuntimeError(
                "AI runtime / interpreter version mismatch.\n"
                f"  App interpreter : {_host} (Python {sys.version_info.major}.{sys.version_info.minor})\n"
                f"  Installed torch : {_inst}\n\n"
                f"torch/_C.{_inst}-... is built for Python {_inst[2]}.{_inst[3:]} and can "
                f"never load into this Python {sys.version_info.major}.{sys.version_info.minor} "
                f"process. The runtime was built with the wrong interpreter.\n\n"
                f"Fix: delete the runtime folder below and reinstall Hardware "
                f"Acceleration so it rebuilds with Python 3.{sys.version_info.minor}:\n"
                f"  {rt}\n\n"
                f"Original error: {type(e).__name__}: {e}"
            ) from e

        try:
            win_diag = _diagnose_win_torch_dlls(site)
        except Exception:
            win_diag = ""
        raise RuntimeError(
            "Runtime venv probe says torch stack exists, but the in-process import failed.\n"
            "The runtime ABI matches this interpreter, so this points to a packaging "
            "issue, a shadowed torch import, or a broken wheel.\n\n"
            f"Original error: {type(e).__name__}: {e}\n\n"
            + (f"Retry error: {type(retry_err).__name__}: {retry_err}\n\n"
               if retry_err is not None and str(retry_err) != str(e) else "")
            + (f"Startup import error: {_STARTUP_TORCH_ERROR}\n\n"
               if _STARTUP_TORCH_ERROR and str(e) not in _STARTUP_TORCH_ERROR else "")
            + f"Probe ok_all={ok_all_final}\n"
            "Runtime venv probe:\n" + msg
            + (("\n\n" + win_diag) if win_diag else "")
        ) from e


# ──────────────────────────────────────────────────────────────────────────────
# System Python discovery
# ──────────────────────────────────────────────────────────────────────────────

def _find_system_python_cmd_for_minor(minor: int) -> list[str] | None:
    """Find a system Python 3.minor command. Returns argv list or None."""
    sysname = platform.system()

    def _is_target(cmd: list[str]) -> bool:
        try:
            r = subprocess.run(
                cmd + ["-c", "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                env=_clean_subprocess_env(), **_safe_text_kwargs(),
            )
            return r.returncode == 0 and (r.stdout or "").strip() == f"3.{minor}"
        except Exception:
            return False

    if sysname == "Windows":
        for c in (["py", f"-3.{minor}"], [f"python3.{minor}"], ["python"]):
            if _is_target(c):
                return c
        p = shutil.which(f"python3.{minor}")
        if p and _is_target([p]):
            return [p]
        return None

    if sysname == "Darwin":
        for path in [
            f"/opt/homebrew/bin/python3.{minor}",
            f"/usr/local/bin/python3.{minor}",
            f"/usr/bin/python3.{minor}",
        ]:
            if os.path.exists(path) and os.access(path, os.X_OK) and _is_target([path]):
                return [path]
        p = shutil.which(f"python3.{minor}")
        if p and _is_target([p]):
            return [p]
        return None

    # Linux
    for name in [f"python3.{minor}", "python3", "python"]:
        p = shutil.which(name)
        if p and _is_target([p]):
            return [p]
    for path in [
        f"/usr/bin/python3.{minor}",
        f"/usr/local/bin/python3.{minor}",
        f"/opt/python3.{minor}/bin/python3.{minor}",
    ]:
        if os.path.isfile(path) and _is_target([path]):
            return [path]
    return None


def _find_system_python_cmd() -> list[str]:
    """
    Find the best available system Python for creating a SASpro runtime venv.
    Preference order: 3.12, 3.13, 3.14.
    """
    want = _required_runtime_minor()  # == sys.version_info.minor

    # Source run: this very interpreter builds AND imports the venv, so it
    # matches by construction; use it directly.
    if not getattr(sys, "frozen", False):
        maj, min_ = sys.version_info.major, sys.version_info.minor
        if maj == 3 and min_ in _SUPPORTED_PY_MINORS:
            return [sys.executable]
        raise RuntimeError(
            f"SAS Pro is running on Python {maj}.{min_}, which the AI runtime "
            f"does not support ({supported_python_versions_text()}). Relaunch "
            f"with a supported Python."
        )

    # Frozen: sys.executable is the .exe. torch is imported into the embedded
    # Python 3.{want}, so the venv MUST be built with a system Python 3.{want}
    # EXACTLY. A 3.13/3.14 interpreter would build wheels that can never load
    # into this 3.{want} process -- the WinError 126 users hit. Do NOT fall back
    # to any-supported-minor here.
    if want is None or want not in _SUPPORTED_PY_MINORS:
        raise RuntimeError(
            f"This SAS Pro build embeds Python 3.{want}, which is not a supported "
            f"AI-runtime Python ({supported_python_versions_text()})."
        )

    cmd = _find_system_python_cmd_for_minor(want)
    if cmd:
        return cmd

    raise RuntimeError(
        f"SAS Pro's bundled interpreter is Python 3.{want}. The GPU/AI runtime is "
        f"loaded inside this same interpreter, so it must be built with a matching "
        f"system Python 3.{want}; packages built for other versions (3.13, 3.14, "
        f"...) cannot load into a 3.{want} process.\n\n"
        f"No Python 3.{want} was found on this system. Install it and relaunch:\n\n"
        f"Windows:  py install 3.{want}   (then check 'py -3.{want}' works)\n"
        f"macOS:    brew install python@3.{want}\n"
        f"Linux:    install python3.{want} from your package manager"
    )


def _detected_python_versions() -> list[str]:
    """
    Best-effort list of Python versions actually installed, e.g. ['3.14'].

    Only used to make an error message concrete ("you have 3.14, you need
    3.12"). Never raises; an empty list just means the message stays generic.
    """
    seen: list[str] = []

    def _add(v: str) -> None:
        if v and v not in seen:
            seen.append(v)

    code = "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"

    if platform.system() == "Windows":
        # `py -0p` lists every registered install. The tag is the first token
        # and has varied by launcher version ('-V:3.14 *' vs '-3.12-64'), so
        # pull the first x.y out of that token rather than matching a format.
        try:
            r = subprocess.run(
                ["py", "-0p"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                timeout=15, env=_clean_subprocess_env(), **_safe_text_kwargs(),
            )
            if r.returncode == 0:
                for line in (r.stdout or "").splitlines():
                    parts = line.split()
                    if not parts:
                        continue
                    m = re.search(r"(\d+\.\d+)", parts[0])
                    if m:
                        _add(m.group(1))
        except Exception:
            pass

    for cmd in (["python"], ["python3"], ["py"]):
        try:
            r = subprocess.run(
                cmd + ["-c", code], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                timeout=15, env=_clean_subprocess_env(), **_safe_text_kwargs(),
            )
            if r.returncode == 0:
                _add((r.stdout or "").strip())
        except Exception:
            pass

    return seen


def python_download_url(need: str) -> str:
    """Where to get Python `need` ("3.12"): the installer itself on Windows."""
    full = {"3.12": "3.12.10", "3.13": "3.13.9", "3.14": "3.14.2"}.get(need)
    if full and sys.platform.startswith("win"):
        return f"https://www.python.org/ftp/python/{full}/python-{full}-amd64.exe"
    return "https://www.python.org/downloads/"


def runtime_python_preflight(status_cb=None) -> dict | None:
    """
    Answer one question at startup: can this build ever stand up its AI runtime?

    Returns None when the answer is yes (or the question does not apply), else a
    dict describing the problem so the caller can show a real message instead of
    letting the user discover it as a mid-bootstrap traceback.

    Why this exists: the frozen build embeds a fixed Python, and torch is
    imported IN-PROCESS, so the runtime venv must be built by a system Python of
    that exact minor. A user who installs only 3.14 and runs the 3.12 installer
    is in a state that cannot work, and every symptom they hit afterwards points
    somewhere else (a torch error, a DLL error, a TypeError in path discovery).

    Cost: zero extra work on the happy path. A runtime that already exists and
    runs ends the check immediately, and the discovery result is cached exactly
    as _user_runtime_dir would have cached it, so the later bootstrap call is
    free. The system-Python scan only runs when there is no usable runtime --
    the case where SAS Pro is about to spend minutes downloading torch anyway.
    """
    global _RUNTIME_DIR_CACHED

    # Running from source: this interpreter builds AND imports the venv, so it
    # matches by construction. Nothing to warn about.
    if not getattr(sys, "frozen", False):
        return None

    want = _required_runtime_minor()
    if want is None or want not in _SUPPORTED_PY_MINORS:
        return None

    _quiet = (lambda *_a, **_k: None) if status_cb is None else status_cb

    try:
        found = _discover_existing_runtime_dir(status_cb=_quiet)
        if found is not None:
            # Already built and version-matched -- no system Python needed.
            if _RUNTIME_DIR_CACHED is None:
                _RUNTIME_DIR_CACHED = found
            return None

        if _find_system_python_cmd_for_minor(want) is not None:
            return None   # we can build the runtime when we need to

        rt = _runtime_base_dir() / _tag_for_pyver(3, want)
        return {
            "required": f"3.{want}",
            "detected": _detected_python_versions(),
            "runtime_dir": str(rt),
            "orphaned_venv": _venv_paths(rt)["python"].exists(),
        }
    except Exception:
        # A preflight must never be the reason the app fails to start.
        return None


def _put_runtime_site_on_path(sp: str) -> None:
    """Make the runtime venv's site-packages importable.

    Frozen build: APPEND. The bundle is a fixed set of packages built and
    tested together; the venv holds whatever pip resolved on the user's machine
    the day torch went in. At sys.path[0] the venv won for every package both
    carry that the app imports after startup -- PyInstaller's frozen importer
    is a path hook on the _MEIPASS entry, so sys.path order decides. A plain
    CUDA torch install already duplicates 12 bundled packages (Pillow,
    packaging, setuptools, fsspec, sympy, ... at different versions), and
    anything a user adds to the venv joins them: a full opencv-python there
    would replace the bundle's headless cv2, Qt DLLs and all. The bundle never
    holds torch (the spec excludes it), so torch and torchvision still resolve
    from the venv, which now only fills gaps. numpy/numba/llvmlite are
    unaffected either way: numba_bootstrap imports them before this runs.

    Source / pip run: PREPEND, as before. There the "bundle" is the user's own
    environment, which may carry its own (often CPU) torch that must not win
    over the runtime's GPU build.
    """
    if getattr(sys, "frozen", False):
        if sp not in sys.path:
            sys.path.append(sp)
    elif sp not in sys.path:
        sys.path.insert(0, sp)


# ── Spawned workers must import the parent's numpy ──────────────────────────
# From source/pip the runtime venv's site-packages goes to sys.path[0] so
# `import torch` finds the wheel. (A frozen build appends it instead -- see
# _put_runtime_site_on_path -- and this guard then finds nothing to move.)
# By then the parent has already imported numpy (numba_bootstrap,
# first thing in gui_entry), so the parent keeps the numpy it ships with. A
# spawned worker does not: multiprocessing hands it the parent's sys.path
# before it imports anything (a frozen worker reaches freeze_support() in
# __main__.entry() before numba_bootstrap), so its first `import numpy` finds
# the venv's copy -- whatever the torchvision install left there. With numpy
# 2.4 in the venv, the bundle's numba 0.63 refused to import and every worker
# died: "Numba needs NumPy 2.3 or less. Got NumPy 2.4." With the py312/313
# pin (numpy 1.26) workers silently ran a different numpy from the parent.
#
# So a worker's sys.path puts the venv after the entry that supplied the
# parent's numpy. In a frozen build that entry is the bundle, which never holds
# torch (the spec excludes it): torch still comes from the venv, and what the
# app ships comes from the app, as in the parent. In a pip/source install it is
# the user's environment, which may have a torch of its own (a CPU wheel, say);
# prefer_runtime_torch() below keeps torch itself coming from the venv there.

def _worker_path_key(p) -> str:
    return os.path.normcase(os.path.abspath(str(p))).rstrip("\\/")


def _worker_sys_path(path: list) -> list:
    """`path` (the parent's sys.path) as a spawned worker should start with
    it: runtime-venv entries ahead of the entry holding the parent's numpy
    move to just after that entry. Returned unchanged when numpy isn't
    imported, came from the venv itself, or its entry isn't on the path."""
    np_mod = sys.modules.get("numpy")
    np_file = getattr(np_mod, "__file__", None) if np_mod is not None else None
    if not np_file:
        return path
    try:
        rt = _worker_path_key(_runtime_base_dir())
        np_root = _worker_path_key(Path(np_file).parent.parent)
        keys = [_worker_path_key(p) if isinstance(p, str) and p else "" for p in path]
    except Exception:
        return path

    def _in_rt(k: str) -> bool:
        return bool(k) and (k == rt or k.startswith(rt + os.sep))

    if _in_rt(np_root) or np_root not in keys:
        return path
    k = keys.index(np_root)
    early = [i for i in range(k) if _in_rt(keys[i])]
    if not early:
        return path
    moved = [path[i] for i in early]
    rest = [p for i, p in enumerate(path) if i not in early]
    k -= len(early)
    out = rest[:k + 1] + moved + rest[k + 1:]
    if not getattr(_worker_sys_path, "_logged", False):
        _worker_sys_path._logged = True
        print(f"[RT] worker processes: runtime site-packages placed after "
              f"{path[keys.index(np_root)]} so workers import numpy "
              f"{getattr(np_mod, '__version__', '?')} like this process")
    return out


def _install_worker_path_guard() -> None:
    """Start every spawned worker from _worker_sys_path(sys.path). Idempotent;
    on any failure multiprocessing is left as it was."""
    try:
        import multiprocessing.spawn as _spawn
        orig = _spawn.get_preparation_data
        if getattr(orig, "_saspro_worker_path_guard", False):
            return

        def get_preparation_data(name):
            d = orig(name)
            try:
                if d.get("sys_path"):
                    d["sys_path"] = _worker_sys_path(list(d["sys_path"]))
            except Exception:
                pass
            return d

        get_preparation_data._saspro_worker_path_guard = True
        _spawn.get_preparation_data = get_preparation_data
    except Exception:
        pass


# torch, and the packages that must be the build that goes with it.
_RUNTIME_TORCH_NAMES = frozenset({
    "torch", "torchvision", "torchaudio", "torchgen", "functorch",
    "torch_directml", "torch_directml_native",
})


class _RuntimeTorchFinder:
    """Looks for torch in the runtime venv before the rest of sys.path, and
    leaves every other import alone."""

    def __init__(self, sites: list):
        self.sites = sites

    def find_spec(self, name, path=None, target=None):
        if path is not None or name not in _RUNTIME_TORCH_NAMES:
            return None
        from importlib.machinery import PathFinder
        return PathFinder.find_spec(name, self.sites, target)


def prefer_runtime_torch() -> bool:
    """Make `import torch` find the runtime venv's torch although the app's
    environment comes first on sys.path, which is how a spawned worker of a
    source/pip run starts (_worker_sys_path). Without this such a worker found
    the environment's own torch if it had one, usually a CPU wheel, and star
    detection, the warp and the demosaic quietly left the GPU.

    Only for a runtime venv that is already on sys.path. Runs nothing, installs
    nothing, safe in a worker. True if torch comes, or will come, from there."""
    try:
        if getattr(sys, "frozen", False):
            return False                # the bundle holds no torch to get in the way
        rt = _worker_path_key(_runtime_base_dir())
        sites = [p for p in sys.path if isinstance(p, str) and p
                 and _worker_path_key(p).startswith(rt + os.sep)
                 and os.path.isdir(os.path.join(p, "torch"))]
        if not sites:
            return False
        loaded = sys.modules.get("torch")
        if loaded is not None:          # too late to choose: never mix two builds
            return _worker_path_key(getattr(loaded, "__file__", None) or "").startswith(rt + os.sep)
        for f in sys.meta_path:
            if isinstance(f, _RuntimeTorchFinder):
                f.sites = sites
                return True
        sys.meta_path.insert(0, _RuntimeTorchFinder(sites))
        return True
    except Exception:
        return False


def in_spawned_worker() -> bool:
    try:
        import multiprocessing
        return multiprocessing.parent_process() is not None
    except Exception:
        return False


def add_runtime_to_sys_path(status_cb=print) -> None:
    _install_worker_path_guard()
    rt = _user_runtime_dir(status_cb=status_cb)
    p = _venv_paths(rt)
    vpy = p["python"]
    if not vpy.exists():
        return

    # Verify version match before injecting — prevents stale py312 polluting py314
    ver = _venv_pyver(vpy)
    if ver is None:
        # Orphaned venv: do not inject its site-packages. _site_packages() would
        # fail anyway, but it fails inside a bare `except Exception: return`,
        # so without this the log says nothing about why torch never appeared.
        _rt_dbg(
            f"add_runtime_to_sys_path: skipping {rt} — the venv interpreter will "
            f"not run (base Python uninstalled?). Runtime will be rebuilt on next use.",
            status_cb,
        )
        return
    if ver:
        expected_minor = None
        try:
            expected_minor = int(rt.name[2:]) % 100  # "py314" -> 314 -> 14
        except Exception:
            pass

        if expected_minor is not None and ver[1] != expected_minor:
            _rt_dbg(
                f"add_runtime_to_sys_path: skipping {rt} — venv is Python "
                f"{ver[0]}.{ver[1]} but folder tag implies 3.{expected_minor}",
                status_cb,
            )
            return

    try:
        site = _site_packages(vpy)
        sp = str(site)
        if sp not in sys.path:
            _put_runtime_site_on_path(sp)
            try:
                status_cb(f"Added runtime site-packages to sys.path: {sp}")
            except Exception:
                pass
        for c in (site, site.parent / "site-packages", site.parent / "dist-packages"):
            if c.exists():
                _put_runtime_site_on_path(str(c))
        _demote_shadow_torch_paths(status_cb=status_cb)
        prefer_runtime_torch()
        _register_dll_dirs_for_frozen(site, vpy, status_cb=status_cb)   # <-- add
    except Exception:
        return


def prewarm_torch_cache(
    status_cb=print,
    *,
    require_torchaudio: bool = False,
    ensure_venv: bool = True,
    ensure_numpy: bool = False,
    validate_marker: bool = True,
) -> None:
    # Keep in lockstep with import_torch: torchaudio never gates anything, so the
    # cached require_torchaudio flag must match (else the fast-path misses every launch).
    require_torchaudio = False
    try:
        _ban_shadow_torch_paths(status_cb=status_cb)
        _purge_bad_torch_from_sysmodules(status_cb=status_cb)

        rt = _user_runtime_dir(status_cb=status_cb)
        p = _venv_paths(rt)
        vp = p["python"]

        if ensure_venv:
            vp = _ensure_venv(rt, status_cb=status_cb)
        if not vp.exists():
            return

        if ensure_numpy:
            try:
                _ensure_numpy(vp, status_cb=status_cb)
            except Exception:
                pass

        site = _site_packages(vp)
        marker = rt / "torch_installed.json"
        venv_ver = _venv_pyver(vp)

        if validate_marker:
            if not _marker_says_ready(marker, site, venv_ver, require_torchaudio=require_torchaudio):
                status_cb("[RT] prewarm: marker not valid; skipping cache write.")
                return

        _fcache_set(rt, {
            "tag": rt.name,
            "rt_dir": str(rt),
            "site": str(site),
            "python": (f"{venv_ver[0]}.{venv_ver[1]}" if venv_ver else ""),
            "torch": None,
            "torchvision": None,
            "torchaudio": None,
            "when": int(time.time()),
            "require_torchaudio": bool(require_torchaudio),
        })
        status_cb("[RT] prewarm: file cache written.")
    except Exception as e:
        try:
            status_cb(f"[RT] prewarm failed: {type(e).__name__}: {e}")
        except Exception:
            pass