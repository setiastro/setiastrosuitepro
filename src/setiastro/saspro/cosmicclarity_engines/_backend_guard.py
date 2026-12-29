# src/setiastro/saspro/cosmicclarity_engines/_backend_guard.py
#
# SetiAstro Suite Pro
# Copyright (c) Franklin Marek / www.setiastro.com
#
# Shared GPU backend guard for the Cosmic Clarity engines.
#
# A D3D12 device removal is permanent and PROCESS-WIDE. If the denoise engine
# loses the adapter, the sharpen engine must not then load models onto it.
# That is the entire reason this state lives here and not inside any one engine.
from __future__ import annotations

import functools
import os
import re
import threading

__all__ = [
    "DeviceLostError", "EngineCancelled", "NonFiniteOutputError",
    "safe_exception_str", "native_error_text", "forward_finite",
    "full_error_text", "gpu_failure_reason", "say_gpu_failure",
    "is_device_lost_error", "is_backend_unusable_error", "is_recoverable_batch_error",
    "device_type", "dml_disabled", "disable_dml", "reset_dml_disabled",
    "prefer_ort_dml", "tick", "evict_models", "iter_batch_sizes",
    "cap_chunk_size_for_device", "directml_likely",
]


# Deliberately private. Always read through dml_disabled() — a
# `from _backend_guard import _DML_DISABLED` would copy the value at import
# time and never observe the update.
_DML_DISABLED = False
_DML_DISABLED_REASON = ""


class DeviceLostError(RuntimeError):
    """The GPU device was removed or hung. Nothing on it is recoverable."""


class EngineCancelled(RuntimeError):
    """User cancelled via a progress callback. Must never be swallowed."""


class NonFiniteOutputError(RuntimeError):
    """The net returned NaN/inf for a finite input, in fp32 too. The backend
    computes wrong answers; the engines fall back to CPU on it."""


# Set once fp16 autocast has given NaN/inf where fp32 did not. Every later
# batch then goes straight to fp32 instead of paying for both.
_AMP_UNRELIABLE = False


def forward_finite(torch, model, x, amp_ctx, *, label: str):
    """
    model(x) under amp_ctx (the engine's autocast context, or a null one), as
    float32. A NaN batch must never be stitched into a result -- it shows as a
    black image. Under ROCm an RX 9070 XT returned all-NaN fp16 output while
    fp32 was right (see MIOPEN_DEBUG_CONV_WINOGRAD in runtime_torch). So on
    NaN/inf: re-run in fp32, and if that is bad too, raise NonFiniteOutputError.
    NaN already in the input is passed through as before: not the backend's fault.
    """
    global _AMP_UNRELIABLE
    if not _AMP_UNRELIABLE:
        with torch.no_grad(), amp_ctx:
            y = model(x).float()
        if bool(torch.isfinite(y).all()) or not bool(torch.isfinite(x).all()):
            return y
    with torch.no_grad():
        y = model(x).float()
    if bool(torch.isfinite(y).all()):
        if not _AMP_UNRELIABLE:
            _AMP_UNRELIABLE = True
            print(f"[{label}] fp16 output had NaN/inf on {x.device}; "
                  f"running in fp32 for the rest of this session.", flush=True)
        return y
    if not bool(torch.isfinite(x).all()):
        return y
    raise NonFiniteOutputError(
        f"{label}: the model returned NaN/inf on {x.device} in fp16 and in fp32")


def native_error_text(err: BaseException) -> str | None:
    """The real message behind a native error that arrived as a bare
    UnicodeDecodeError, else None.

    ONNX Runtime and torch hand a C++ error's what() to Python, which decodes
    it as UTF-8. On a non-English Windows the driver's part of that text is in
    the ANSI code page: Spanish "La GPU no responderá a más comandos" (887A0006)
    fails on the 'á' (0xe1), and the user sees only "'utf-8' codec can't decode
    byte 0xe1 ...". The original bytes are still on the error; decode them as
    the code page they were written in."""
    if not isinstance(err, UnicodeDecodeError):
        return None
    raw = getattr(err, "object", None)
    enc = str(getattr(err, "encoding", "")).lower().replace("-", "").replace("_", "")
    if not isinstance(raw, (bytes, bytearray)) or enc != "utf8" or len(raw) > 16384:
        return None                   # not a message (a large file read, another codec)
    for codec in (("mbcs",) if os.name == "nt" else ()) + ("utf-8",):
        try:
            return bytes(raw).decode(codec, errors="replace").strip() or None
        except LookupError:
            continue
    return None


def safe_exception_str(err: BaseException) -> str:
    """str() an exception without dying on non-UTF-8 driver text.
    Japanese and Dutch Windows both emit these."""
    native = native_error_text(err)
    if native:
        return f"{type(err).__name__}: {native}"
    try:
        return f"{type(err).__name__}: {err}"
    except Exception:
        pass
    try:
        return f"{type(err).__name__}: {str(err).encode('utf-8', errors='replace').decode('utf-8')}"
    except Exception:
        return type(err).__name__


# The Windows error codes that ONNX Runtime and the drivers write at the END of a message, in plain words. The more
# telling code first: a message about a removed card can carry the reason for the removal as well.
_GPU_ERROR_CODES = (
    ("8007000e", "there was not enough memory for the graphics card"),
    ("887a0006", "the graphics card took too long to answer and Windows reset it"),
    ("887a0020", "the graphics driver had an internal error"),
    ("887a0005", "Windows removed or reset the graphics card"),
    ("887a0007", "Windows removed or reset the graphics card"),
)


def full_error_text(err: BaseException, limit: int = 2000) -> str:
    """The whole message of an error on one line, for the log. Never cut the end off: an ONNX Runtime message starts
    with the operator's name and a source path, and the reason comes last ("8007000E Not enough memory resources are
    available"). A log cut at 160 characters hid it (GitHub issue 181). A message over `limit` loses its middle."""
    s = " ".join(safe_exception_str(err).split())
    if len(s) > limit:
        head = limit // 3
        s = f"{s[:head]} ... {s[head - limit:]}"
    return s


def gpu_failure_reason(err: BaseException) -> str:
    """Why the graphics card failed, in plain words with the Windows error code; "" when the message does not say."""
    s = safe_exception_str(err).lower()
    for code, words in _GPU_ERROR_CODES:
        if re.search(rf"(?<![0-9a-f]){code}(?![0-9a-f])", s):
            return f"{words} ({code.upper()})"
    if any(t in s for t in ("out of memory", "not enough memory", "insufficient memory")):
        return "there was not enough memory for the graphics card"
    return ""


def say_gpu_failure(what: str, err: BaseException, then: str, status_cb=print, hint: str = "") -> str:
    """The log lines for a net that failed on the graphics card: what failed and why, what happens now, the whole
    error, and a hint for the user. Returns the whole error. Never raises."""
    full, why = full_error_text(err), gpu_failure_reason(err)
    for line in (f"{what}{': ' + why if why else ''}. {then}", f"    Full error: {full}", f"    {hint}" if hint else ""):
        if not line:
            continue
        try:
            status_cb(line)
        except UnicodeError:              # a console that cannot show a driver's text in the user's language
            try:
                status_cb(line.encode("ascii", "replace").decode("ascii"))
            except Exception:
                pass
        except Exception:
            pass
    return full


# Unambiguous device loss. A hit here means the adapter is gone for the life of
# the process, and DirectML gets poisoned for every engine.
_HARD_DEVICE_LOST = (
    "887a0005",   # DXGI_ERROR_DEVICE_REMOVED
    "887a0006",   # DXGI_ERROR_DEVICE_HUNG
    "887a0007",   # DXGI_ERROR_DEVICE_RESET
    "887a0020",   # DXGI_ERROR_DRIVER_INTERNAL_ERROR
    "getdeviceremovedreason",
    "will not respond to more commands",   # the AMD TDR text
    "re-create the device",
    "device removed",
    "device lost",
    "device hung",
    "device reset",
    "gpu-apparaat",     # nl-NL
    "onderbroken",      # nl-NL
)

# Ambiguous. These appear on genuine device loss, but ALSO on ordinary OOM and
# on unsupported-op dispatch failures. Enough to abandon the GPU path for this
# run — not enough to disable DirectML for the whole session.
_SOFT_BACKEND_FAIL = (
    "dmlexecutionprovider",
    "executionprovider.cpp",
    "privateuseone",
    "private use",
    "dxgi",
    "887a0001",   # DXGI_ERROR_INVALID_CALL
)

_MEMORY_PRESSURE = (
    "out of memory", "insufficient memory", "bad allocation",
    "allocation", "alloc", "oom",
)


def is_device_lost_error(err: BaseException) -> bool:
    """Hard device loss only. Triggers session-wide DirectML poisoning."""
    if isinstance(err, DeviceLostError):
        return True
    if isinstance(err, EngineCancelled):
        return False
    s = safe_exception_str(err).lower()
    return any(n in s for n in _HARD_DEVICE_LOST)


def is_backend_unusable_error(err: BaseException) -> bool:
    """Soft failure — this backend can't complete the work, but the device is
    probably still alive. Fall back to CPU without poisoning DirectML."""
    if isinstance(err, (DeviceLostError, EngineCancelled)):
        return False
    if isinstance(err, NonFiniteOutputError):
        return True
    s = safe_exception_str(err).lower()
    if any(n in s for n in _MEMORY_PRESSURE):
        return False          # that's a batch-size problem, let the retry loop own it
    return any(n in s for n in _SOFT_BACKEND_FAIL)


def is_recoverable_batch_error(err: BaseException) -> bool:
    """True only if shrinking the batch could plausibly help."""
    if isinstance(err, (DeviceLostError, EngineCancelled, NonFiniteOutputError)):
        return False
    if is_device_lost_error(err):
        return False          # a smaller batch cannot resurrect a removed device
    msg = safe_exception_str(err).lower()
    needles = (
        "out of memory", "cuda", "cudnn", "cublas",
        "directml", "dml", "mps",
        "allocation", "alloc", "resource",
        "execution provider",
        "insufficient memory", "bad allocation", "memory",
        "unknown error",      # torch-directml's catch-all when it runs dry
    )
    return any(n in msg for n in needles)


def device_type(device) -> str:
    """Normalize a device to a short tag. torch-directml reports
    'privateuseone'; the ONNX bundles carry the string 'DirectML'."""
    t = getattr(device, "type", None) or str(device)
    t = str(t).strip().lower()
    if t == "privateuseone" or t.startswith("directml"):
        return "dml"
    return t


def dml_disabled() -> bool:
    return bool(_DML_DISABLED)


def disable_dml(reason: str = "", status_cb=print) -> None:
    global _DML_DISABLED, _DML_DISABLED_REASON
    if _DML_DISABLED:
        return
    _DML_DISABLED = True
    _DML_DISABLED_REASON = str(reason)
    try:
        status_cb(f"[CC] DirectML disabled for this session. {reason}")
    except Exception:
        pass


def reset_dml_disabled() -> None:
    """Manual troubleshooting only. A removed D3D12 device does not come back
    within the same process — this exists for the case where the flag was set
    by a misclassified error, not for real recovery."""
    global _DML_DISABLED, _DML_DISABLED_REASON
    _DML_DISABLED = False
    _DML_DISABLED_REASON = ""


def prefer_ort_dml() -> bool:
    """Set SASPRO_CC_PREFER_ORT_DML=1 to route DirectML through ONNX Runtime
    instead of torch-directml. ORT's DML EP has better op coverage and is
    markedly more robust on AMD. Zero-risk A/B for a user hitting device hangs."""
    return os.environ.get("SASPRO_CC_PREFER_ORT_DML", "").strip().lower() in ("1", "true", "yes", "on")


def tick(progress_cb, done: int, total: int, stage: str | None = None) -> None:
    """Report progress and honour cancellation.

    The old inline pattern raised RuntimeError("Cancelled.") inside a
    `try: ... except Exception: pass`, or inside a batch-retry `except`, so a
    cancel was either discarded or laundered through the batch machinery.
    Here only genuine callback errors are ignored."""
    if progress_cb is None:
        return
    try:
        if stage is None:
            cont = progress_cb(int(done), int(total))
        else:
            try:
                cont = progress_cb(int(done), int(total), str(stage))
            except TypeError:
                cont = progress_cb(int(done), int(total))
    except EngineCancelled:
        raise
    except Exception:
        return
    if cont is False:
        raise EngineCancelled("Cancelled.")


_MODEL_ATTRS = (
    "mono", "color",                                  # denoise
    "stellar", "ns1", "ns2", "ns4", "ns8", "ns_cond", # sharpen
    "correct", "correct_v2",
    "mono_model", "color_model",                      # darkstar
    "detection_model1", "detection_model2",           # satellite
    "removal_model", "tfm",
    "torch",
)


def evict_models(cache: dict, models, *, tag: str = "CC", status_cb=print) -> None:
    """Drop a dead bundle from an engine's cache and release its references.

    After device removal the parameter tensors live on a device that no longer
    exists. Freeing them is never guaranteed safe — but doing it HERE, at a
    controlled point before we allocate the CPU models, beats letting a random
    GC or interpreter shutdown do it inside the DML allocator."""
    if models is None:
        return
    try:
        dead = [k for k, v in cache.items() if v is models]
        for k in dead:
            cache.pop(k, None)
        status_cb(f"[{tag}] Evicted {len(dead)} cached bundle(s) for the lost device.")
    except Exception:
        pass

    # Satellite caches plain dicts rather than a dataclass bundle.
    if isinstance(models, dict):
        for attr in _MODEL_ATTRS:
            try:
                if attr in models:
                    models[attr] = None
            except Exception:
                pass
    else:
        for attr in _MODEL_ATTRS:
            try:
                if hasattr(models, attr):
                    setattr(models, attr, None)
            except Exception:
                pass

    # Highest-risk line in this module: a native fault would land here if
    # torch-directml cannot free a removed device's allocations. Deleting the
    # call does not remove the risk, it only defers it to an arbitrary GC.
    try:
        import gc
        gc.collect()
    except Exception:
        pass


def iter_batch_sizes(initial: int):
    bs = max(1, int(initial))
    yielded = set()
    while bs >= 1:
        if bs not in yielded:
            yielded.add(bs)
            yield bs
        if bs == 1:
            break
        bs = max(1, bs // 2)


def cap_chunk_size_for_device(device, chunk_size: int, *, max_dml: int = 256) -> int:
    """DirectML runs against the Windows TDR watchdog: one dispatch past
    TdrDelay and the D3D12 device is lost permanently. This is a LATENCY
    budget, not a VRAM budget — a 16GB card does not help."""
    if device_type(device) != "dml":
        return int(chunk_size)
    return int(min(int(chunk_size), int(max_dml)))


_DML_LIKELY = None


def directml_likely() -> bool:
    """Would the engines most likely run on DirectML? Windows, no NVIDIA driver
    and torch-directml in a SASpro runtime. Cheap (looks at folders, never
    imports torch; the check gpu_possible uses), for the dialogs' Chunk Size
    defaults: DirectML runs 256 px tiles at most (cap_chunk_size_for_device),
    where the local channel attention of _tlc.py changes nothing."""
    global _DML_LIKELY
    if _DML_LIKELY is None:
        _DML_LIKELY = False
        try:
            import sys
            if sys.platform == "win32":
                from setiastro.saspro.quick_stack_gpu import nvidia_driver_present
                if not nvidia_driver_present():
                    import glob
                    from setiastro.saspro.runtime_torch import _runtime_base_dir
                    _DML_LIKELY = bool(glob.glob(os.path.join(
                        str(_runtime_base_dir()), "py3*", "venv", "Lib", "site-packages",
                        "torch_directml*")))
        except Exception:
            pass
    return bool(_DML_LIKELY)


# ---------------------------------------------------------------------------
# Cosmic Clarity 5 on Apple's GPU (MPS)
# ---------------------------------------------------------------------------
# Through 2.3.0.post1 the AI5 engines chose "CUDA, else the CPU", so an Apple Silicon Mac ran every AI5 net on the
# CPU (a user's M5 MacBook Air, 8 megapixels: Sharpen over 10 minutes, Denoise about 90). AI4 has used MPS all along.
# MPS could not be run where this was written (Windows), so it is fenced in:
#   * ai5_device() gives MPS only on Apple Silicon (runtime_torch.mps_is_usable) and only while it has not failed
#   * mps_verify() runs one small tile on MPS and on the CPU the first time a model is used in a session and
#     compares the two (backends have given wrong pixels without an error before: DirectML, ROCm)
#   * mps_fallback, on the engines' run functions: when a run fails on MPS it is started again on the CPU, which is
#     what every Mac did before; if the CPU run goes through, MPS stays off for the rest of the session
# SASPRO_AI5_NO_MPS=1 turns MPS off by hand.
_AI5_MPS = {"off": False, "why": "", "said": False, "checked": set()}
_AI5_MPS_RUN = threading.local()        # .depth: inside a fenced run; .used: that run was given the MPS device


class MpsMismatch(RuntimeError):
    """Apple's GPU and the CPU gave different results for the same tile."""


def ai5_mps_off() -> bool:
    return bool(_AI5_MPS["off"]) or os.environ.get("SASPRO_AI5_NO_MPS", "").strip() not in ("", "0")


def ai5_device(torch, use_gpu):
    """The device of a Cosmic Clarity 5 run: CUDA; else Apple's GPU on an Apple Silicon Mac; else the CPU."""
    if use_gpu:
        try:
            if torch.cuda.is_available():
                return torch.device("cuda")
        except Exception:
            pass
        if not ai5_mps_off():
            try:
                from setiastro.saspro.runtime_torch import mps_is_usable
                if mps_is_usable(torch):
                    _AI5_MPS_RUN.used = True
                    if not _AI5_MPS["said"]:
                        _AI5_MPS["said"] = True
                        print("Cosmic Clarity 5: using Apple's GPU (MPS).")
                    return torch.device("mps")
            except Exception:
                pass
    return torch.device("cpu")


def mps_empty_cache(torch, dev) -> None:
    if device_type(dev) == "mps":
        try:
            torch.mps.empty_cache()
        except Exception:
            pass


def mps_verify(torch, net, inputs, key, *, tol_max: float = 0.02, tol_mean: float = 0.002) -> None:
    """Once per model and session: the same small input through net on its device (MPS) and on the CPU. Raises
    MpsMismatch when the results differ by more than rounding (values are 0 - 1 images; float32 on both)."""
    if key in _AI5_MPS["checked"]:
        return
    try:
        dev = next(net.parameters()).device
    except Exception:
        return
    if dev.type == "cpu":
        return
    with torch.no_grad():
        a = net(*inputs)
        try:
            net.to("cpu")
            b = net(*[t.to("cpu") for t in inputs])
        finally:
            net.to(dev)
    a = a if isinstance(a, (tuple, list)) else (a,)
    b = b if isinstance(b, (tuple, list)) else (b,)
    worst = mean = 0.0
    for u, v in zip(a, b):
        d = (u.detach().float().to("cpu") - v.detach().float()).abs()
        if not bool(torch.isfinite(d).all()):
            raise MpsMismatch("it returned values that are not finite")
        worst, mean = max(worst, float(d.max())), max(mean, float(d.mean()))
    if worst > tol_max or mean > tol_mean:
        raise MpsMismatch(f"its result differs from the CPU's on the same tile (largest difference {worst:.4f}, "
                          f"mean {mean:.5f})")
    _AI5_MPS["checked"].add(key)


def _not_the_device(e) -> bool:
    """Errors a different device would not cure: a licence or model-file problem, a missing file."""
    names = {c.__name__ for c in type(e).__mro__}
    return bool(names & {"Ai5Error", "LicenceError", "OSError", "KeyboardInterrupt"})


def mps_fallback(fn):
    """For a Cosmic Clarity 5 run function: a run that fails on Apple's GPU is started again on the CPU. If that
    run goes through, MPS stays off for the session and the reason is printed; if it fails too, the error was not
    the GPU's and MPS is left as it was. A cancelled run is never repeated. Run functions call each other (Dark
    Star -> run_model): only the outermost one starts again, so a run never mixes the two devices."""
    @functools.wraps(fn)
    def run(*args, **kwargs):
        if getattr(_AI5_MPS_RUN, "depth", 0):
            return fn(*args, **kwargs)
        _AI5_MPS_RUN.depth, _AI5_MPS_RUN.used = 1, False
        try:
            try:
                return fn(*args, **kwargs)
            except EngineCancelled:
                raise
            except Exception as e:
                if not _AI5_MPS_RUN.used or _AI5_MPS["off"] or _not_the_device(e):
                    raise
                why = full_error_text(e)                          # already starts with the error's type
                print(f"Cosmic Clarity 5: the run failed on Apple's GPU (MPS): {why}. Starting it again on the CPU.")
                _AI5_MPS["off"] = True
                try:
                    out = fn(*args, **kwargs)
                except BaseException:
                    _AI5_MPS["off"] = False             # the CPU failed as well, or the run was cancelled
                    raise
                _AI5_MPS["why"] = why
                print("Cosmic Clarity 5: Apple's GPU (MPS) stays off until SASpro is restarted; AI5 runs on the CPU.")
                return out
        finally:
            _AI5_MPS_RUN.depth = 0
    return run
