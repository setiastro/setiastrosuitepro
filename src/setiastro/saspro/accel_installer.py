# saspro/accel_installer.py
from __future__ import annotations
import platform
import subprocess
import sys
import os
from typing import Callable, Optional

from setiastro.saspro.runtime_torch import (
    import_torch, add_runtime_to_sys_path,
    _user_runtime_dir, _venv_paths, _SUPPORTED_PY_MINORS,
    mps_is_usable, directml_probe_ok, _clean_subprocess_env,
    torch_build, torch_is_from_runtime, request_torch_swap, swap_note, clear_torch_swap,
    _detect_cuda_version, _detect_rocm_version,
)

LogCB = Callable[[str], None]


def _tr(text: str) -> str:
    """Messages the user reads (Preferences and the setup window show them).
    QCoreApplication.translate is safe from the install thread."""
    try:
        from PyQt6.QtCore import QCoreApplication
        return QCoreApplication.translate("AccelInstaller", text)
    except Exception:
        return text


def _run(cmd):
    return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


def _has_amd_rocm() -> tuple[bool, str]:
    try:
        if platform.system() != "Linux":
            return False, ""
        from setiastro.saspro.runtime_torch import _detect_rocm_arch
        arch = _detect_rocm_arch()
        return (True, arch) if arch else (False, "")
    except Exception:
        return False, ""


def _has_intel_arc() -> bool:
    try:
        sysname = platform.system()
        if sysname == "Windows":
            ps = _run(["powershell", "-NoProfile", "-Command",
                       "(Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty Name) -join ';'"])
            out = (ps.stdout or "").lower()
            return ("intel" in out) and (
                "arc" in out or "iris xe" in out
                or "a770" in out or "a750" in out or "a580" in out or "a380" in out
            )
        if sysname == "Linux":
            r = _run(["bash", "-lc", "lspci -nn | grep -i 'vga\\|3d'"])
            s = (r.stdout or "").lower()
            return ("intel" in s) and ("arc" in s or "iris xe" in s or "xe" in s)
        return False
    except Exception:
        return False


def _has_nvidia() -> bool:
    try:
        sysname = platform.system()
        if sysname == "Windows":
            ps = _run(["powershell", "-NoProfile", "-Command",
                       "(Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty Name) -join ';'"])
            out = (ps.stdout or "").lower()
            if "nvidia" in out:
                return True
            w = _run(["wmic", "path", "win32_VideoController", "get", "name"])
            return "nvidia" in (w.stdout or "").lower()
        if sysname == "Linux":
            r = _run(["nvidia-smi", "-L"])
            return "GPU" in (r.stdout or "")
        return False
    except Exception:
        return False


def _nvidia_driver_ok(log_cb: LogCB) -> bool:
    try:
        r = _run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"])
        drv = (r.stdout or "").strip()
        if not drv:
            log_cb("nvidia-smi not found or driver not detected.")
            return False
        log_cb(f"NVIDIA driver detected: {drv}")
        return True
    except Exception:
        log_cb("Unable to query NVIDIA driver via nvidia-smi.")
        return False


def _nvidia_driver_down() -> tuple[str, str] | None:
    """Linux: (card, what nvidia-smi said) when lspci lists an NVIDIA card that
    nvidia-smi can't see, i.e. its driver isn't running; None otherwise.
    Installing then would quietly give the CPU build of PyTorch."""
    if platform.system() != "Linux":
        return None
    try:
        from setiastro.saspro.setup_manager import gpu_names
        card = next((n for n in gpu_names()
                     if "nvidia" in n.lower() or "geforce" in n.lower()), "")
    except Exception:
        card = ""
    if not card:
        return None
    try:
        r = subprocess.run(["nvidia-smi", "-L"], stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, text=True, timeout=30)
        said = (r.stdout or "").strip()
    except FileNotFoundError:
        said = "nvidia-smi: command not found"
    except Exception as e:
        said = f"{type(e).__name__}: {e}"
    if "GPU" in said:
        return None
    return card, (said.splitlines()[0] if said else "no output")


def _gpu_driver_signature(backend: str) -> str:
    """What the driver offers for `backend` ("CUDA 12.8", ...). A swap that
    ended on the CPU build is tried again only once this changes."""
    try:
        if backend == "cuda":
            v = _detect_cuda_version(status_cb=lambda *_: None)
            return f"CUDA {v[0]}.{v[1]}" if v else ""
        if backend == "rocm":
            return f"ROCm {_detect_rocm_version(status_cb=lambda *_: None)}"
    except Exception:
        pass
    return ""


_BACKEND_NAMES = {"cuda": "CUDA (NVIDIA)", "rocm": "ROCm (AMD)", "xpu": "Intel XPU"}


def ensure_torch_installed(
    prefer_gpu: bool,
    log_cb: LogCB,
    preferred_backend: str = "auto",
) -> tuple[bool, Optional[str]]:

    try:
        preferred_backend = (preferred_backend or "auto").lower()
        is_windows = platform.system() == "Windows"
        is_linux = platform.system() == "Linux"

        has_nv = _has_nvidia() and platform.system() in ("Windows", "Linux")
        has_intel = (not has_nv) and _has_intel_arc() and platform.system() in ("Windows", "Linux")
        has_amd, amd_arch = ((False, "") if not is_linux else _has_amd_rocm())

        # An NVIDIA card whose driver isn't running (often after a kernel or
        # distribution upgrade): stop, rather than install the CPU build and
        # call it done.
        if prefer_gpu and is_linux and not has_nv and preferred_backend in ("auto", "cuda"):
            down = _nvidia_driver_down()
            if down:
                log_cb(f"NVIDIA card found ({down[0]}) but nvidia-smi can't see it: {down[1]}. "
                       "Nothing installed.")
                return False, _tr(
                    "Your NVIDIA card ({0}) was found, but its driver isn't running, so "
                    "SASpro can't set up the GPU version of PyTorch. Nothing was changed.\n\n"
                    "nvidia-smi says: {1}\n\n"
                    "Install or repair the NVIDIA driver (on Ubuntu: sudo ubuntu-drivers "
                    "install), restart the computer, and check that nvidia-smi in a terminal "
                    "lists your card. Then run Install/Repair again.\n\n"
                    "To run on the CPU instead, open Settings > Preferences, set Preference "
                    "under Acceleration to CPU only, and run Install/Repair."
                ).format(down[0], down[1])

        prefer_cuda = False
        prefer_xpu = False
        prefer_rocm = False
        prefer_dml = False

        if preferred_backend == "cpu":
            pass
        elif preferred_backend == "cuda":
            prefer_cuda = prefer_gpu and has_nv
        elif preferred_backend == "xpu":
            prefer_xpu = prefer_gpu and (is_windows or is_linux) and (not has_nv) and has_intel
        elif preferred_backend == "rocm":
            prefer_rocm = prefer_gpu and is_linux and (not has_nv) and has_amd
        elif preferred_backend == "directml":
            prefer_dml = prefer_gpu and is_windows and (not has_nv)
        else:  # auto
            prefer_cuda = prefer_gpu and has_nv
            prefer_xpu = prefer_gpu and (is_windows or is_linux) and (not has_nv) and has_intel
            prefer_rocm = prefer_gpu and is_linux and (not has_nv) and (not has_intel) and has_amd
            prefer_dml = prefer_gpu and is_windows and (not has_nv) and (not prefer_xpu)

        log_cb(
            f"Accel preference='{preferred_backend}' -> "
            f"cuda={prefer_cuda}, xpu={prefer_xpu}, rocm={prefer_rocm}, dml={prefer_dml}"
        )

        torch = import_torch(
            prefer_cuda=prefer_cuda,
            prefer_xpu=prefer_xpu,
            prefer_dml=prefer_dml,
            prefer_rocm=prefer_rocm,
            status_cb=log_cb,
            allow_install=True,
            require_torchaudio=False,
        )

        add_runtime_to_sys_path(status_cb=log_cb)

        # import_torch keeps whatever build is already there, so a CPU build
        # stays even once the card is usable. The running SASpro has it loaded,
        # so it is swapped as SASpro restarts (runtime_torch, "Swapping").
        wanted = "cuda" if prefer_cuda else "rocm" if prefer_rocm else "xpu" if prefer_xpu else ""
        built = torch_build(torch)
        if wanted and built == "cpu" and torch_is_from_runtime(torch):
            found = str(getattr(torch, "__version__", "cpu"))
            hw = _gpu_driver_signature(wanted)
            note = swap_note()
            if (note and note.get("stage") == "installed" and note.get("backend") == wanted
                    and note.get("hw", "") == hw):
                # Swapped before with this same driver and still got the CPU
                # build: the GPU build can't install here. Don't loop.
                log_cb(f"PyTorch {found} is a CPU build; a swap to {wanted} with {hw or 'this driver'} "
                       "already ended on the CPU build. Not swapping again.")
                return False, _tr(
                    "SASpro already replaced its CPU version of PyTorch once to use your "
                    "graphics card, but the {0} version couldn't be installed with this "
                    "graphics driver, so the CPU version is still in place. Update the "
                    "graphics driver, then run Install/Repair again."
                ).format(_BACKEND_NAMES.get(wanted, wanted))
            request_torch_swap(wanted, preferred_backend, found, hw)
            log_cb(f"PyTorch {found} is a CPU build; {wanted} wanted ({hw or 'no driver version'}). "
                   "It is replaced when SASpro restarts.")
            return True, None
        clear_torch_swap()

        cuda_ok = bool(getattr(torch, "cuda", None) and torch.cuda.is_available())
        xpu_ok = bool(hasattr(torch, "xpu") and torch.xpu.is_available())

        rocm_ok = False
        rocm_ver = None
        try:
            rocm_ver = getattr(getattr(torch, "version", None), "hip", None)
            rocm_ok = bool(cuda_ok and rocm_ver)
        except Exception:
            rocm_ok = False

        # Uninstall DML if a real GPU backend won
        _maybe_uninstall_dml = has_nv or xpu_ok or rocm_ok
        if _maybe_uninstall_dml:
            try:
                rt = _user_runtime_dir()
                vpy = _venv_paths(rt)["python"]
                r = subprocess.run(
                    [str(vpy), "-m", "pip", "show", "torch-directml"],
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                    env=_clean_subprocess_env(),
                )
                if r.returncode == 0 and r.stdout:
                    log_cb("Non-DML path selected -> uninstalling torch-directml.")
                    subprocess.run(
                        [str(vpy), "-m", "pip", "uninstall", "-y", "torch-directml"],
                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                        env=_clean_subprocess_env(),
                    )
            except Exception:
                pass

        if rocm_ok:
            arch_msg = f" ({amd_arch})" if amd_arch else ""
            log_cb(f"AMD ROCm available{arch_msg}; using ROCm backend (HIP {rocm_ver}).")
            return True, None

        if cuda_ok:
            log_cb("CUDA available; using NVIDIA backend.")
            return True, None

        if xpu_ok:
            try:
                name = None
                if hasattr(torch.xpu, "get_device_name"):
                    name = torch.xpu.get_device_name(0)
                log_cb(f"Intel XPU available{f' ({name})' if name else ''}.")
            except Exception:
                log_cb("Intel XPU available.")
            return True, None

        # No CUDA/XPU/ROCm — evaluate DML on Windows non-NVIDIA.
        #sasprobe torch_directml in a subprocess FIRST: a torch/torch-directml
        # mismatch crashes the process with an uncatchable 0xc0000139 if imported
        # in-process, so we never import it here unless the probe survived.
        if is_windows and (not has_nv):
            _dml_ready = directml_probe_ok(log_cb)
            if _dml_ready:
                try:
                    import importlib
                    importlib.invalidate_caches()
                    import torch_directml  # noqa
                    log_cb("DirectML detected (already installed).")
                except Exception:
                    _dml_ready = False
            if not _dml_ready:
                rt = _user_runtime_dir()
                vpy = _venv_paths(rt)["python"]
                log_cb("Installing torch-directml (Windows fallback)…")
                r = subprocess.run(
                    [str(vpy), "-m", "pip", "install", "--prefer-binary", "torch-directml"],
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                    env=_clean_subprocess_env(),
                )
                if r.returncode == 0:
                    if directml_probe_ok(log_cb, force=True):   # re-probe after install
                        try:
                            import importlib
                            importlib.invalidate_caches()
                            import torch_directml  # noqa
                            log_cb("DirectML backend available.")
                        except Exception:
                            log_cb("DirectML import failed after install; staying on CPU.")
                    else:
                        log_cb("DirectML unusable after install (probe failed); staying on CPU.")
                else:
                    log_cb("DirectML install failed; staying on CPU.")

        try:
            import importlib
            _ = importlib.import_module("torch")
        except Exception as e:
            return False, f"PyTorch import failed after install: {e}"

        return True, None

    except Exception as e:
        msg = str(e)
        if "PyTorch C-extension check failed" in msg or "Failed to load PyTorch C extensions" in msg:
            msg += (
                "\n\nHints:\n"
                " • Make sure you are not launching SAS Pro from a folder that contains a 'torch' directory.\n"
                " • If you previously ran a local PyTorch checkout, remove it from PYTHONPATH.\n"
                f" • To force a clean reinstall, delete: "
                f"{os.path.join(str(_user_runtime_dir()), 'venv')} and click Install/Update again."
            )
        return False, msg


def current_backend() -> str:
    try:
        add_runtime_to_sys_path(status_cb=lambda *_: None)
        import importlib
        import platform as _plat
        torch = importlib.import_module("torch")

        # check for stub (injected when torch isn't installed yet)
        if getattr(torch, "__version__", "") == "0.0.0+unavailable":
            return "Not installed"

        try:
            hip_ver = getattr(getattr(torch, "version", None), "hip", None)
        except Exception:
            hip_ver = None

        if getattr(torch, "cuda", None) and torch.cuda.is_available():
            if hip_ver:
                try:
                    name = torch.cuda.get_device_name(0)
                except Exception:
                    name = "AMD GPU"
                return f"ROCm ({name}, HIP {hip_ver})"
            try:
                name = torch.cuda.get_device_name(0)
            except Exception:
                name = "CUDA"
            return f"CUDA ({name})"

        if hasattr(torch, "xpu") and torch.xpu.is_available():
            try:
                name = None
                if hasattr(torch.xpu, "get_device_name"):
                    name = torch.xpu.get_device_name(0)
            except Exception:
                name = None
            return f"Intel XPU{f' ({name})' if name else ''}"

        cuda_tag = getattr(getattr(torch, "version", None), "cuda", None)
        has_nv = _has_nvidia() and _plat.system() in ("Windows", "Linux")
        if cuda_tag and has_nv:
            return f"CPU (CUDA {cuda_tag} not available — check NVIDIA driver/CUDA runtime)"

        # is_available() is True on Intel Macs with a Metal-capable Radeon, but
        # MPS faults on first use there — only Apple Silicon reports it usable.
        if mps_is_usable(torch):
            return "Apple MPS"

        if _plat.system() == "Windows" and not has_nv and directml_probe_ok():
            try:
                import torch_directml  # noqa
                return "DirectML"
            except Exception:
                pass

        return "CPU"
    except ModuleNotFoundError:
        # torch not installed yet (first run) — silent, expected
        return "Not installed"
    except Exception as e:
        # Unexpected failure — log concisely, no traceback spam
        import logging
        logging.debug("[current_backend] failed: %s: %s", type(e).__name__, e)
        return "Not installed"
