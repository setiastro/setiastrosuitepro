#saspro/aberration_ai.py
from __future__ import annotations
import os
import webbrowser
import requests
import numpy as np
import sys
import platform  # add
import time
import subprocess
from setiastro.saspro.help_support import make_help_button
IS_APPLE_ARM = (sys.platform == "darwin" and platform.machine() == "arm64")

def _has_nvidia_gpu() -> bool:
    """Check if system has an NVIDIA GPU (Linux/Windows)."""
    try:
        if platform.system() == "Linux":
            r = subprocess.run(["nvidia-smi", "-L"], capture_output=True, timeout=2)
            return "GPU" in (r.stdout.decode("utf-8", errors="ignore") or "")
        elif platform.system() == "Windows":
            try:
                ps = subprocess.run(
                    ["powershell", "-NoProfile", "-Command",
                     "(Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty Name) -join ';'"],
                    capture_output=True, timeout=2
                )
                out = (ps.stdout.decode("utf-8", errors="ignore") or "").lower()
                return "nvidia" in out
            except Exception:
                w = subprocess.run(["wmic", "path", "win32_VideoController", "get", "name"],
                                  capture_output=True, timeout=2)
                return "nvidia" in (w.stdout.decode("utf-8", errors="ignore") or "").lower()
    except Exception:
        pass
    return False

from PyQt6.QtCore import Qt, QThread, pyqtSignal, QStandardPaths, QSettings
from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QFileDialog,
    QComboBox, QSpinBox, QProgressBar, QMessageBox, QCheckBox, QLineEdit, QApplication
)
from PyQt6.QtGui import QIcon
from setiastro.saspro.config import Config
from setiastro.saspro.widgets.factory_reset import (
    make_reset_button, snapshot_controls, restore_controls)

# Optional import (soft dep)
try:
    import onnxruntime as ort
except Exception:
    ort = None


# =============================================================================
#  ONNX model self-heal: TopK opset-10 scalar K -> opset-11+ shape [1]
#
#  Third-party aberration_ai models (model_v2_0_0.onnx and friends) were
#  exported when TopK's `K` input was still allowed as a 0-D scalar
#  (opset 10 spec, or an exporter bug under opset 11+). onnxruntime >= 1.14
#  tightened its shape validator to enforce the current spec:
#      "K input must be a one-dimensional tensor of size 1"
#  and refuses to load the model at all -- fails identically on GPU and CPU
#  because the check runs during graph validation, before any provider is
#  actually engaged. Since we don't own the model, we can't just re-export
#  it, so we patch the K initializer (and any Constant node feeding K) in
#  place the first time we hit the error. The fix is durable: after the
#  first successful patch, subsequent launches load without the try/except
#  triggering.
# =============================================================================
def _patch_topk_k_shape(model_path: str, log_cb=None):
    """
    Rewrite scalar TopK K inputs to shape [1] and save back to `model_path`.

    Returns a tuple ``(ok: bool, message: str)`` where `message` is a short
    human-readable summary. Callers include the message in any raised error
    so the user's log/error dialog shows what the auto-patch tried and why
    it did / didn't work (crucial when the log_cb isn't reaching a visible
    surface).

    Handles every ONNX-legal form of a scalar TopK K:
      - initializer tensor (0-D)
      - Constant node with ``value``       (0-D TensorProto)
      - Constant node with ``value_int``   (implicit scalar int64)
      - Constant node with ``value_ints``  (only when length == 0, treated
                                            as scalar; length == 1 is fine)
      - Constant node with ``value_float`` (implicit scalar float; cast to int64)
      - ConstantOfShape / Cast chains feeding K are NOT rewritten -- those
        require graph surgery and are reported so we can add them if seen.

    After saving, re-loads the file and verifies that every K-input tensor
    now has rank 1 / size 1. If not, returns ok=False with a diagnostic.
    """
    try:
        import onnx
        from onnx import numpy_helper, helper, TensorProto
    except ImportError:
        msg = ("'onnx' Python package is not installed — cannot auto-patch "
               "the model. Install with: pip install onnx")
        if log_cb: log_cb(f"⚠️ {msg}")
        return False, msg

    try:
        model = onnx.load(model_path)
    except Exception as e:
        msg = f"cannot read model for patching: {e}"
        if log_cb: log_cb(f"⚠️ {msg}")
        return False, msg

    topk_k_names = {
        n.input[1] for n in model.graph.node
        if n.op_type == "TopK" and len(n.input) >= 2
    }
    if not topk_k_names:
        msg = "no TopK nodes with a K input found — nothing to patch."
        if log_cb: log_cb(f"⚠️ {msg}")
        return False, msg

    fixed = 0
    skipped: list[str] = []   # reasons we couldn't rewrite a particular K

    # ---- Case A: initializer ----
    for init in model.graph.initializer:
        if init.name not in topk_k_names:
            continue
        arr = numpy_helper.to_array(init)
        if arr.ndim == 0:
            new_arr = np.array([int(arr)], dtype=np.int64)
            init.CopyFrom(numpy_helper.from_array(new_arr, name=init.name))
            fixed += 1

    # ---- Case B: Constant node in the graph ----
    for node in model.graph.node:
        if node.op_type != "Constant":
            continue
        if not node.output or node.output[0] not in topk_k_names:
            continue

        # A Constant node has exactly one value-bearing attribute. Find it.
        attrs = {a.name: a for a in node.attribute}
        target_int_scalar: int | None = None
        origin_attr = None

        if "value" in attrs:
            arr = numpy_helper.to_array(attrs["value"].t)
            if arr.ndim == 0:
                target_int_scalar = int(arr)
                origin_attr = "value"
            elif arr.ndim == 1 and arr.size == 1:
                pass  # already fine
            else:
                skipped.append(f"{node.name or '<TopK/K Constant>'}: "
                               f"value tensor shape {list(arr.shape)} (not scalar)")

        elif "value_int" in attrs:
            target_int_scalar = int(attrs["value_int"].i)
            origin_attr = "value_int"

        elif "value_ints" in attrs:
            vals = list(attrs["value_ints"].ints)
            if len(vals) == 0:
                target_int_scalar = 0
                origin_attr = "value_ints"
            elif len(vals) == 1:
                # Legal shape [1] already, but stored as attribute — re-emit
                # as a tensor so ORT is definitely happy with the shape.
                target_int_scalar = int(vals[0])
                origin_attr = "value_ints"
            else:
                skipped.append(f"{node.name or '<TopK/K Constant>'}: "
                               f"value_ints has {len(vals)} elements (unexpected for K)")

        elif "value_float" in attrs:
            target_int_scalar = int(attrs["value_float"].f)
            origin_attr = "value_float"

        else:
            skipped.append(
                f"{node.name or '<TopK/K Constant>'}: Constant uses "
                f"unhandled attribute(s) {list(attrs.keys())}"
            )

        if target_int_scalar is not None:
            # Rewrite this Constant node to a canonical shape-[1] int64 tensor.
            new_tensor = numpy_helper.from_array(
                np.array([target_int_scalar], dtype=np.int64)
            )
            # Wipe existing attributes and install a single 'value' tensor attr.
            del node.attribute[:]
            node.attribute.append(helper.make_attribute("value", new_tensor))
            fixed += 1

    # ---- Report if there are TopK K inputs we couldn't touch by scalar-fix ----
    handled_names: set[str] = set()
    for init in model.graph.initializer:
        if init.name in topk_k_names:
            handled_names.add(init.name)
    for node in model.graph.node:
        if node.op_type == "Constant" and node.output and node.output[0] in topk_k_names:
            handled_names.add(node.output[0])
    unhandled = topk_k_names - handled_names

    # ---- Graph surgery for runtime-computed K ------------------------------
    # Common PyTorch->ONNX pattern: K comes from Shape/Gather chain (e.g.
    #   torch.topk(x, k=x.size(1)//N)  =>
    #   Shape(x) -> Gather(indices=<scalar>) -> scalar -> TopK
    # We can't rewrite the Gather (it's doing real work) but we can insert
    # a Reshape([1]) between the runtime producer and the TopK's K input so
    # K arrives as a shape-[1] tensor. Safe no-op if the input was already
    # shape [1]; a real fix if it was rank-0.
    if unhandled:
        # Ensure a shared int64 [1] initializer exists for Reshape's shape arg.
        SHAPE_INIT = "_saspro_topk_k_reshape_shape_"
        has_shape_init = any(i.name == SHAPE_INIT for i in model.graph.initializer)
        if not has_shape_init:
            model.graph.initializer.append(
                numpy_helper.from_array(np.array([1], dtype=np.int64),
                                        name=SHAPE_INIT)
            )

        # Walk nodes; when we hit an affected TopK, insert a Reshape just
        # before it and rewire its K input to the Reshape's output.
        new_nodes = []
        surgery = 0
        for i, node in enumerate(model.graph.node):
            if (node.op_type == "TopK"
                    and len(node.input) >= 2
                    and node.input[1] in unhandled):
                k_name = node.input[1]
                # Unique per-node output name so multiple TopKs don't collide.
                reshaped = f"{k_name}__saspro_as_1d_{i}"
                reshape_node = helper.make_node(
                    "Reshape",
                    inputs=[k_name, SHAPE_INIT],
                    outputs=[reshaped],
                    name=f"{node.name or f'TopK_{i}'}_K_to_1d",
                )
                new_nodes.append(reshape_node)
                node.input[1] = reshaped
                surgery += 1
            new_nodes.append(node)

        if surgery > 0:
            del model.graph.node[:]
            model.graph.node.extend(new_nodes)
            fixed += surgery
            skipped = []   # unhandled list was resolved by surgery; clear the warning

    if fixed == 0:
        msg = "found TopK node(s) but nothing to rewrite"
        if skipped:
            msg += "; " + " | ".join(skipped)
        if log_cb: log_cb(f"⚠️ Auto-patch: {msg}")
        return False, msg

    # ---- Save ----
    try:
        onnx.save(model, model_path)
    except Exception as e:
        msg = (f"patched {fixed} K input(s) in memory but couldn't save: {e} "
               f"(check write permissions on {model_path})")
        if log_cb: log_cb(f"⚠️ {msg}")
        return False, msg

    # ---- Verify the patch actually landed on disk ----
    try:
        verify_model = onnx.load(model_path)
        bad: list[str] = []
        v_topk_k = {
            n.input[1] for n in verify_model.graph.node
            if n.op_type == "TopK" and len(n.input) >= 2
        }
        # Check initializers
        for init in verify_model.graph.initializer:
            if init.name in v_topk_k:
                dims = list(init.dims)
                if dims != [1]:
                    bad.append(f"initializer {init.name} dims={dims}")
        # Check Constant nodes
        for node in verify_model.graph.node:
            if node.op_type == "Constant" and node.output and node.output[0] in v_topk_k:
                for attr in node.attribute:
                    if attr.name == "value":
                        dims = list(attr.t.dims)
                        if dims != [1]:
                            bad.append(f"Constant {node.output[0]} dims={dims}")
        if bad:
            msg = (f"patched {fixed} K input(s) and saved, but verification "
                   f"still shows non-[1] shapes: " + "; ".join(bad))
            if log_cb: log_cb(f"⚠️ {msg}")
            return False, msg
    except Exception as e:
        # Verification failed but the write happened — trust and continue.
        if log_cb: log_cb(f"(note) post-patch verify failed to load: {e}")

    tail = ""
    if skipped:
        tail = " (some K inputs left as-is: " + " | ".join(skipped) + ")"
    msg = f"patched {fixed} TopK K input(s) in {os.path.basename(model_path)}{tail}"
    if log_cb: log_cb(f"✅ {msg}")
    return True, msg


def _is_topk_k_shape_error(err: BaseException) -> bool:
    """
    Recognise the ORT load-time error that this patch fixes. Different ORT
    versions phrase it slightly differently, so match on the common pieces
    rather than an exact substring.
    """
    msg = str(err)
    if "TopK" not in msg:
        return False
    return any(needle in msg for needle in (
        "one-dimensional",     # current wording
        "K input",             # partial match on common phrasing
        "ShapeInferenceError", # generic bucket the check reports through
    ))


def _open_session_with_topk_fix(model_path: str, providers, log_cb=None,
                                sess_options=None):
    """
    Drop-in wrapper for ort.InferenceSession that self-heals models tripped
    up by the opset-11 TopK K-shape tightening.

    On the specific error, we call _patch_topk_k_shape and retry ONCE. On
    any failure (patch didn't apply, verification failed, etc.) we raise a
    new RuntimeError that includes both the original ORT error and the
    patch attempt's diagnostic message -- that way the user's error dialog
    shows exactly what we tried, not just the raw ORT text (which by itself
    gives no hint that an auto-patch was attempted).
    """
    if ort is None:
        raise RuntimeError("onnxruntime is not installed.")

    def _open():
        if sess_options is None:
            return ort.InferenceSession(model_path, providers=providers)
        return ort.InferenceSession(model_path, sess_options=sess_options,
                                    providers=providers)

    try:
        return _open()
    except Exception as e:
        if not _is_topk_k_shape_error(e):
            raise
        if log_cb:
            log_cb("Detected stale TopK K shape in ONNX model — "
                   "attempting automatic patch…")
        ok, patch_msg = _patch_topk_k_shape(model_path, log_cb=log_cb)
        if not ok:
            raise RuntimeError(
                f"ONNX model has a stale TopK K shape (scalar, needs [1]).\n"
                f"Automatic patch could not fix it: {patch_msg}\n"
                f"Original ORT error:\n{e}"
            ) from e
        try:
            return _open()
        except Exception as e2:
            # We patched successfully but ORT still refuses. Surface both
            # pieces so the user's dialog has all the info at once.
            raise RuntimeError(
                f"Auto-patched ONNX model ({patch_msg}) but ORT still "
                f"failed to load it.\nOriginal error:\n{e}\n"
                f"Post-patch error:\n{e2}"
            ) from e2


# ---------- GitHub model fetching ----------
GITHUB_REPO = Config.GITHUB_ABERRATION_REPO
LATEST_API  = f"https://api.github.com/repos/{GITHUB_REPO}/releases/latest"

def _model_required_patch(model_path: str) -> int | None:
    """
    Returns the fixed spatial size the model expects (e.g. 512), or None if dynamic.
    """
    if ort is None or not os.path.isfile(model_path):
        return None
    try:
        sess = _open_session_with_topk_fix(model_path, ["CPUExecutionProvider"])
        shp = sess.get_inputs()[0].shape  # e.g. [1, 1, 512, 512] or ['N','C',512,512]
        h = shp[-2]; w = shp[-1]
        if isinstance(h, int) and isinstance(w, int) and h == w:
            return int(h)
    except Exception:
        pass
    return None


def _app_model_dir() -> str:
    d = Config.get_aberration_models_dir()
    os.makedirs(d, exist_ok=True)
    return d

def _download_latest_model_sync(
    dst_dir: str | None = None,
    *,
    progress_cb=None,   # callable(frac_0_to_1)
    cancel_cb=None,     # callable() -> bool
    log_cb=None,        # callable(str)
) -> str:
    """
    Download the latest aberration ONNX model synchronously.
    Returns the downloaded model path.
    Raises RuntimeError on failure/cancel.
    """
    if cancel_cb and cancel_cb():
        raise RuntimeError("Canceled")

    dst_dir = dst_dir or _app_model_dir()
    os.makedirs(dst_dir, exist_ok=True)

    if log_cb:
        log_cb("⬇️ Aberration AI: checking latest model release...")

    try:
        r = requests.get(LATEST_API, timeout=10)
        if r.status_code != 200:
            raise RuntimeError(f"GitHub API error: {r.status_code}")

        js = r.json()
        assets = js.get("assets", [])
        onnx_assets = [a for a in assets if a.get("name", "").lower().endswith(".onnx")]
        if not onnx_assets:
            raise RuntimeError("No .onnx asset found in latest release.")

        asset = onnx_assets[0]
        url = asset["browser_download_url"]
        name = asset["name"]
        out_path = os.path.join(dst_dir, name)
        tmp_path = out_path + ".part"

        if log_cb:
            log_cb(f"⬇️ Aberration AI: downloading model {name}...")

        got = 0
        with requests.get(url, stream=True, timeout=60) as rr:
            rr.raise_for_status()
            total = int(rr.headers.get("Content-Length", "0") or 0)
            chunk = 1 << 20

            with open(tmp_path, "wb") as f:
                for blk in rr.iter_content(chunk):
                    if cancel_cb and cancel_cb():
                        raise RuntimeError("Canceled")
                    if blk:
                        f.write(blk)
                        got += len(blk)
                        if total > 0 and progress_cb is not None:
                            try:
                                progress_cb(min(1.0, got / total))
                            except Exception:
                                pass

        os.replace(tmp_path, out_path)
        QSettings().setValue("AberrationAI/model_path", out_path)

        if log_cb:
            log_cb(f"✅ Aberration AI: downloaded model to {out_path}")

        return out_path

    except Exception as e:
        try:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        except Exception:
            pass
        raise RuntimeError(str(e))

class _DownloadWorker(QThread):
    progressed = pyqtSignal(int)      # 0..100 (downloaded)
    failed     = pyqtSignal(str)
    finished_ok= pyqtSignal(str)      # path

    def __init__(self, dst_dir: str):
        super().__init__()
        self.dst_dir = dst_dir

    def run(self):
        try:
            r = requests.get(LATEST_API, timeout=10)
            if r.status_code != 200:
                raise RuntimeError(f"GitHub API error: {r.status_code}")
            js = r.json()
            assets = js.get("assets", [])
            onnx_assets = [a for a in assets if a.get("name","").lower().endswith(".onnx")]
            if not onnx_assets:
                raise RuntimeError("No .onnx asset found in latest release.")
            asset = onnx_assets[0]
            url = asset["browser_download_url"]
            name = asset["name"]
            out_path = os.path.join(self.dst_dir, name)

            with requests.get(url, stream=True, timeout=60) as rr:
                rr.raise_for_status()
                total = int(rr.headers.get("Content-Length", "0") or 0)
                got = 0
                chunk = 1 << 20
                with open(out_path, "wb") as f:
                    for blk in rr.iter_content(chunk):
                        if blk:
                            f.write(blk)
                            got += len(blk)
                            if total > 0:
                                self.progressed.emit(int(got * 100 / total))
            self.finished_ok.emit(out_path)
        except Exception as e:
            self.failed.emit(str(e))


# ---------- core: tiling + hann blend ----------
def _hann2d(n: int) -> np.ndarray:
    w = np.hanning(n).astype(np.float32)
    return (w[:, None] * w[None, :])

def _tile_indices(n: int, patch: int, overlap: int) -> list[int]:
    stride = patch - overlap
    if patch >= n:
        return [0]
    idx, pos = [], 0
    while True:
        if pos + patch >= n:
            idx.append(n - patch)
            break
        idx.append(pos); pos += stride
    return sorted(set(idx))

def _pad_C_HW(arr: np.ndarray, patch: int) -> tuple[np.ndarray, int, int]:
    C, H, W = arr.shape
    pad_h = max(0, patch - H)
    pad_w = max(0, patch - W)
    if pad_h or pad_w:
        arr = np.pad(arr, ((0,0),(0,pad_h),(0,pad_w)), mode="edge")
    return arr, H, W

def _prepare_input(img: np.ndarray) -> tuple[np.ndarray, bool, bool]:
    """
    Returns (C,H,W) float32 in [0..1]; also returns (channels_last, was_uint16)
    """
    channels_last = (img.ndim == 3)
    if channels_last:
        arr = img.transpose(2,0,1)  # (C,H,W)
    else:
        arr = img[np.newaxis, ...]   # (1,H,W)
    was_uint16 = (arr.dtype == np.uint16)
    if was_uint16:
        arr = arr.astype(np.float32) / 65535.0
    else:
        arr = arr.astype(np.float32)
    return arr, channels_last, was_uint16

def _restore_output(arr: np.ndarray, channels_last: bool, was_uint16: bool, H: int, W: int) -> np.ndarray:
    arr = arr[:, :H, :W]
    arr = np.clip(np.nan_to_num(arr), 0.0, 1.0)
    if was_uint16:
        arr = (arr * 65535.0).astype(np.uint16)
    if channels_last:
        arr = arr.transpose(1,2,0)   # (H,W,C)
    else:
        arr = arr[0]                 # (H,W)
    return arr

def run_onnx_tiled(session, img: np.ndarray, patch_size=512, overlap=64,
                  progress_cb=None, cancel_cb=None) -> np.ndarray:
    """
    session: onnxruntime.InferenceSession
    img: mono (H,W) or RGB (H,W,3) numpy array

    cancel_cb: callable -> bool, return True to cancel
    """
    arr, channels_last, was_uint16 = _prepare_input(img)      # (C,H,W)
    arr, H0, W0 = _pad_C_HW(arr, patch_size)
    C, H, W = arr.shape

    win = _hann2d(patch_size)
    out = np.zeros_like(arr, dtype=np.float32)
    wgt = np.zeros_like(arr, dtype=np.float32)

    hs = _tile_indices(H, patch_size, overlap)
    ws = _tile_indices(W, patch_size, overlap)

    inp_name = session.get_inputs()[0].name
    total = len(hs) * len(ws) * C
    done = 0

    for c in range(C):
        for i in hs:
            for j in ws:
                if cancel_cb and cancel_cb():
                    raise RuntimeError("Canceled")

                patch = arr[c:c+1, i:i+patch_size, j:j+patch_size]  # (1,P,P)
                inp = np.ascontiguousarray(patch[np.newaxis, ...], dtype=np.float32)  # (1,1,P,P)

                try:
                    out_patch = session.run(None, {inp_name: inp})[0]
                except Exception as e:
                    if "cuda" in str(e).lower() or "kernel image" in str(e).lower():
                        raise RuntimeError(f"CUDA_FALLBACK:{e}")
                    raise
                out_patch = np.squeeze(out_patch, axis=0)           # (1,P,P)

                out[c:c+1, i:i+patch_size, j:j+patch_size] += out_patch * win
                wgt[c:c+1, i:i+patch_size, j:j+patch_size] += win

                done += 1
                if progress_cb:
                    progress_cb(done / max(1, total))

    wgt[wgt == 0] = 1.0
    arr = out / wgt
    return _restore_output(arr, channels_last, was_uint16, H0, W0)

# ---------- providers ----------
def pick_providers(auto_gpu=True) -> list[str]:
    """
    Windows: DirectML -> CUDA -> CPU
    Linux: CUDA -> CPU (with runtime fallback if CUDA kernel mismatch)
    mac(Intel): CPU -> CoreML (optional)
    mac(Apple Silicon): CPU only (avoid CoreML artifact path)
    """
    if ort is None:
        return []

    avail = set(ort.get_available_providers())

    if IS_APPLE_ARM:
        return ["CPUExecutionProvider"] if "CPUExecutionProvider" in avail else []

    if not auto_gpu:
        return ["CPUExecutionProvider"] if "CPUExecutionProvider" in avail else []

    order = []
    if "DmlExecutionProvider" in avail:
        order.append("DmlExecutionProvider")
    if "CUDAExecutionProvider" in avail:
        order.append("CUDAExecutionProvider")
    if "CPUExecutionProvider" in avail:
        order.append("CPUExecutionProvider")
    if "CoreMLExecutionProvider" in avail:
        order.append("CoreMLExecutionProvider")

    return order

def resolve_aberration_model_path() -> str:
    """
    Resolve the active Aberration AI model path from QSettings.
    Prefers custom model when enabled; otherwise uses downloaded model.
    Returns "" if no valid model exists.
    """
    s = QSettings()
    use_custom = s.value("AberrationAI/use_custom_model", False, type=bool)
    downloaded = s.value("AberrationAI/model_path", type=str) or ""
    custom = s.value("AberrationAI/custom_model_path", type=str) or ""

    if use_custom and custom and os.path.isfile(custom):
        return custom
    if downloaded and os.path.isfile(downloaded):
        return downloaded
    return ""

def resolve_or_download_aberration_model_path(
    requested_model_path: str | None = None,
    *,
    auto_download: bool = True,
    progress_cb=None,   # callable(frac_0_to_1)
    cancel_cb=None,     # callable() -> bool
    log_cb=None,        # callable(str)
) -> tuple[str, bool]:
    """
    Resolve the best usable model path.

    Order:
      1) explicit requested_model_path if valid
      2) custom model if enabled and valid
      3) downloaded model if valid
      4) auto-download latest model if allowed

    Returns:
        (model_path, did_download)

    Raises:
        RuntimeError if no model can be resolved/downloaded.
    """
    s = QSettings()
    use_custom = s.value("AberrationAI/use_custom_model", False, type=bool)
    downloaded = s.value("AberrationAI/model_path", type=str) or ""
    custom = s.value("AberrationAI/custom_model_path", type=str) or ""

    # Explicit path wins if valid
    if requested_model_path and os.path.isfile(requested_model_path):
        return requested_model_path, False

    # If caller passed a bad explicit path, log it but continue to fallback
    if requested_model_path and not os.path.isfile(requested_model_path):
        if log_cb:
            log_cb(f"⚠️ Aberration AI: requested model not found: {requested_model_path}")

    # Valid custom model
    if use_custom and custom and os.path.isfile(custom):
        return custom, False

    # Custom was enabled but missing: warn and continue
    if use_custom and custom and not os.path.isfile(custom):
        if log_cb:
            log_cb("⚠️ Aberration AI: custom model is enabled but missing; falling back to downloaded/latest model.")

    # Valid downloaded model
    if downloaded and os.path.isfile(downloaded):
        return downloaded, False

    # Nothing valid: auto-download latest
    if auto_download:
        if log_cb:
            log_cb("⬇️ Aberration AI: no local model found; downloading latest model automatically...")
        path = _download_latest_model_sync(
            _app_model_dir(),
            progress_cb=progress_cb,
            cancel_cb=cancel_cb,
            log_cb=log_cb,
        )
        return path, True

    raise RuntimeError("No valid Aberration AI model is configured.")

def run_aberration_ai_on_array(
    image: np.ndarray,
    *,
    model_path: str | None = None,
    patch: int = 512,
    overlap: int = 64,
    border_px: int = 10,
    auto_gpu: bool = True,
    provider: str | None = None,
    providers: list[str] | None = None,
    progress_cb=None,   # callable(frac_0_to_1)
    cancel_cb=None,     # callable() -> bool
    log_cb=None,        # callable(str)
) -> tuple[np.ndarray, str]:
    """
    Synchronous reusable Aberration AI runner.

    Returns:
        (output_image, used_provider)

    Raises:
        RuntimeError on failure/cancel
    """
    if ort is None:
        raise RuntimeError("onnxruntime is not installed.")

    if image is None:
        raise RuntimeError("No image supplied.")

    img = np.asarray(image)
    orig = img.copy()

    if cancel_cb and cancel_cb():
        raise RuntimeError("Canceled")

    # Resolve or auto-download model if needed
    did_download = False
    model_path, did_download = resolve_or_download_aberration_model_path(
        model_path,
        auto_download=True,
        progress_cb=(lambda f: progress_cb(0.15 * float(f))) if progress_cb is not None else None,
        cancel_cb=cancel_cb,
        log_cb=log_cb,
    )

    if not model_path or not os.path.isfile(model_path):
        raise RuntimeError("No valid Aberration AI model is configured.")

    #sasprovider selection
    if IS_APPLE_ARM:
        resolved_providers = ["CPUExecutionProvider"]
    elif providers:
        resolved_providers = list(providers)
    else:
        if auto_gpu:
            resolved_providers = pick_providers(auto_gpu=True)
        else:
            resolved_providers = [provider or "CPUExecutionProvider"]

    if not resolved_providers:
        resolved_providers = ["CPUExecutionProvider"]

    avail_providers = ort.get_available_providers()

    if log_cb:
        log_cb(f"🔍 Available ONNX providers: {', '.join(avail_providers)}")
        log_cb(f"🔍 Attempting providers: {', '.join(resolved_providers)}")

    # Match model-required patch if fixed
    req = _model_required_patch(model_path)
    if req and req > 0:
        patch = req

    # CoreML guard
    if "CoreMLExecutionProvider" in resolved_providers and req and req > 128:
        if log_cb:
            log_cb(f"CoreML limited to small tiles; model requires {req}px → using CPU.")
        resolved_providers = ["CPUExecutionProvider"]

    gpu_providers = [p for p in resolved_providers if p != "CPUExecutionProvider"]

    # Init session, fallback to CPU if needed
    try:
        sess = _open_session_with_topk_fix(model_path, resolved_providers, log_cb=log_cb)
        used_provider = (sess.get_providers()[0] if sess.get_providers() else "CPUExecutionProvider")

        if log_cb:
            if used_provider != "CPUExecutionProvider" and gpu_providers:
                log_cb(f"✅ Aberration AI: Using GPU provider {used_provider}")
            else:
                log_cb(f"✅ Aberration AI using provider: {used_provider}")

    except Exception as e:
        error_msg = str(e)

        if log_cb:
            log_cb(f"⚠️ Aberration AI: GPU provider failed: {error_msg}")
            log_cb(f"Available providers: {', '.join(avail_providers)}")
            log_cb(f"Attempted providers: {', '.join(resolved_providers)}")

        try:
            sess = _open_session_with_topk_fix(model_path, ["CPUExecutionProvider"], log_cb=log_cb)
            used_provider = "CPUExecutionProvider"
            if log_cb:
                log_cb(f"⚠️ Aberration AI: Falling back to CPU (GPU initialization failed: {error_msg})")
        except Exception as e2:
            raise RuntimeError(f"Failed to init ONNX session:\nGPU error: {error_msg}\nCPU error: {e2}")

    def _cb(frac):
        if cancel_cb and cancel_cb():
            raise RuntimeError("Canceled")
        if progress_cb is not None:
            try:
                frac = float(frac)
                if did_download:
                    progress_cb(0.15 + 0.85 * frac)
                else:
                    progress_cb(frac)
            except Exception:
                pass

    try:
        out = run_onnx_tiled(
            sess,
            img,
            patch_size=int(patch),
            overlap=int(overlap),
            progress_cb=_cb,
            cancel_cb=cancel_cb,
        )
    except RuntimeError as e:
        if str(e).startswith("CUDA_FALLBACK:"):
            if log_cb:
                log_cb(f"CUDA kernel mismatch detected — falling back to CPU...")
            sess = _open_session_with_topk_fix(model_path, ["CPUExecutionProvider"], log_cb=log_cb)
            used_provider = "CPUExecutionProvider"
            out = run_onnx_tiled(
                sess,
                img,
                patch_size=int(patch),
                overlap=int(overlap),
                progress_cb=_cb,
                cancel_cb=cancel_cb,
            )
        else:
            raise      

    if cancel_cb and cancel_cb():
        raise RuntimeError("Canceled")

    out = _preserve_border(out, orig, int(border_px))
    return out, used_provider

def _preserve_border(dst: np.ndarray, src: np.ndarray, px: int = 10) -> np.ndarray:
    """
    Copy a px-wide ring from src → dst, in-place. Handles mono/RGB.
    Expects same shape for src and dst. Clamps px to image size.
    """
    if px <= 0 or dst is None or src is None:
        return dst
    if dst.shape != src.shape:
        return dst  # shapes differ; skip quietly

    h, w = dst.shape[:2]
    px = int(max(0, min(px, h // 2, w // 2)))
    if px == 0:
        return dst

    s = src.astype(dst.dtype, copy=False)

    # top & bottom
    dst[:px, ...]  = s[:px, ...]
    dst[-px:, ...] = s[-px:, ...]
    # left & right
    dst[:, :px, ...]  = s[:, :px, ...]
    dst[:, -px:, ...] = s[:, -px:, ...]

    return dst

# ---------- worker ----------
class _ONNXWorker(QThread):
    progressed   = pyqtSignal(int)          # 0..100
    failed       = pyqtSignal(str)
    finished_ok  = pyqtSignal(np.ndarray)
    canceled     = pyqtSignal()
    log_message  = pyqtSignal(str)          # for console logging

    def __init__(self, model_path: str, image: np.ndarray, patch: int, overlap: int, providers: list[str]):
        super().__init__()
        self.model_path = model_path
        self.image = image
        self.patch = patch
        self.overlap = overlap
        self.providers = providers
        self.used_provider = None
        self._cancel = False  # cooperative flag

    def cancel(self):
        # Safe to call from UI thread
        self._cancel = True
        self.requestInterruption()

    def _is_canceled(self) -> bool:
        return self._cancel or self.isInterruptionRequested()

    def run(self):
        if ort is None:
            self.failed.emit("onnxruntime is not installed.")
            return

        if self._is_canceled():
            self.canceled.emit()
            return

        def _prog(frac):
            self.progressed.emit(int(frac * 100))

        try:
            out, used_provider = run_aberration_ai_on_array(
                self.image,
                model_path=self.model_path,
                patch=self.patch,
                overlap=self.overlap,
                border_px=0,  # dialog preserves border afterward
                providers=self.providers,   # <-- THIS is the key fix
                progress_cb=_prog,
                cancel_cb=self._is_canceled,
                log_cb=lambda s: self.log_message.emit(str(s)),
            )
            self.used_provider = used_provider
        except Exception as e:
            msg = str(e) or "Error"
            if "Canceled" in msg:
                self.canceled.emit()
            else:
                self.failed.emit(msg)
            return

        if self._is_canceled():
            self.canceled.emit()
            return

        self.finished_ok.emit(out)


# ---------- dialog ----------
class AberrationAIDialog(QDialog):
    def __init__(self, parent, docman, get_active_doc_callable, icon: QIcon | None = None):
        super().__init__(parent)
        self.setWindowTitle(self.tr("R.A.'s Aberration Correction (AI)"))
        if icon is not None:
            self.setWindowIcon(icon)

        # Normalize window behavior across platforms
        self.setWindowFlag(Qt.WindowType.Window, True)
        import platform
        if platform.system() == "Darwin":
            self.setWindowFlag(Qt.WindowType.Tool, True)  
        # Non-modal: allow user to switch between images while dialog is open
        self.setWindowModality(Qt.WindowModality.NonModal)
        self.setModal(False)
        #self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)

        self.docman = docman
        self.get_active_doc = get_active_doc_callable
        self._t_start = None
        self._last_used_provider = None

        v = QVBoxLayout(self)

        # Model row
        row = QHBoxLayout()
        row.addWidget(QLabel(self.tr("Model:")))
        self.model_label = QLabel("—")
        self.model_label.setToolTip(self._no_model_tip())
        btn_browse = QPushButton(self.tr("Browse…")); btn_browse.clicked.connect(self._browse_active_model)
        btn_browse.setToolTip(self.tr(
            "Choose an ONNX model file (.onnx). A file inside the model folder becomes the "
            "downloaded model; a file anywhere else becomes your custom model."))
        self.btn_browse = btn_browse
        row.addWidget(self.model_label, 1)
        row.addWidget(btn_browse)
        v.addLayout(row)
        # Custom model row (NEW)
        row_custom = QHBoxLayout()
        self.chk_use_custom = QCheckBox(self.tr("Use custom model file"))
        self.chk_use_custom.setChecked(False)
        self.chk_use_custom.setToolTip(self.tr(
            "Run with the custom .onnx file you picked with Browse… instead of the downloaded "
            "model. If that file is missing, the downloaded model is used (downloaded first if needed)."))
        self.chk_use_custom.toggled.connect(self._on_use_custom_toggled)

        self.le_custom_model = QLineEdit()
        self.le_custom_model.setReadOnly(True)
        self.le_custom_model.setPlaceholderText(self.tr("No custom model selected"))
        self.le_custom_model.setToolTip(self.tr("Click Browse… to pick a custom .onnx model file."))

        btn_custom_clear = QPushButton(self.tr("Clear"))
        btn_custom_clear.setToolTip(self.tr(
            "Forget the custom model file and go back to the downloaded model."))
        btn_custom_clear.clicked.connect(self._clear_custom_model)

        row_custom.addWidget(self.chk_use_custom)
        row_custom.addWidget(self.le_custom_model, 1)

        row_custom.addWidget(btn_custom_clear)
        v.addLayout(row_custom)
        #sasproviders row
        row2 = QHBoxLayout()
        self.chk_auto = QCheckBox(self.tr("Auto GPU (if available)"))
        self.chk_auto.setChecked(True)
        self.chk_auto.setToolTip(self.tr(
            "Picks the GPU automatically (DirectML, then CUDA) and falls back to the CPU. "
            "Turn off to choose a Provider yourself. Apple Silicon always runs on the CPU."))
        row2.addWidget(self.chk_auto)
        self.cmb_provider = QComboBox()
        lbl_provider = QLabel(self.tr("Provider:"))
        row2.addWidget(lbl_provider)
        row2.addWidget(self.cmb_provider, 1)
        tip = self.tr("Backend used when Auto GPU is off: DmlExecutionProvider (DirectML, any "
                      "Windows GPU), CUDAExecutionProvider (NVIDIA), CPUExecutionProvider "
                      "(slowest, always works).")
        lbl_provider.setToolTip(tip)
        self.cmb_provider.setToolTip(tip)
        v.addLayout(row2)

        # Params row
        row3 = QHBoxLayout()
        lbl_patch = QLabel(self.tr("Patch"))
        row3.addWidget(lbl_patch)
        self.spin_patch = QSpinBox(minimum=128, maximum=2048); self.spin_patch.setValue(512)
        row3.addWidget(self.spin_patch)
        tip = self.tr("Tile size in pixels the model processes at a time. If the model needs a "
                      "fixed size, Run sets it automatically. 512 is the default.")
        lbl_patch.setToolTip(tip)
        self.spin_patch.setToolTip(tip)
        lbl_overlap = QLabel(self.tr("Overlap"))
        row3.addWidget(lbl_overlap)
        self.spin_overlap = QSpinBox(minimum=16, maximum=512); self.spin_overlap.setValue(64)
        row3.addWidget(self.spin_overlap)
        tip = self.tr("Pixels shared by neighboring tiles, blended to hide seams. Higher = smoother "
                      "seams but slower. 64 is the default; try 128 if you see seams.")
        lbl_overlap.setToolTip(tip)
        self.spin_overlap.setToolTip(tip)
        v.addLayout(row3)

        # Download / Open folder
        row4 = QHBoxLayout()
        btn_latest = QPushButton(self.tr("Download latest model…"))
        btn_latest.setToolTip(self.tr(
            "Download the newest model from the author's GitHub releases into the model folder "
            "and use it. Run also does this by itself when no model is installed."))
        btn_latest.clicked.connect(self._download_latest_model)
        row4.addWidget(btn_latest)
        btn_openfolder = QPushButton(self.tr("Open model folder"))
        btn_openfolder.setToolTip(self.tr(
            "Show the folder where downloaded models are kept, in your file browser."))
        btn_openfolder.clicked.connect(self._open_model_folder)
        row4.addWidget(btn_openfolder)
        row4.addStretch(1)
        v.addLayout(row4)

        #sasprogress + actions
        self.progress = QProgressBar(); self.progress.setRange(0, 100); v.addWidget(self.progress)
        row5 = QHBoxLayout()
        self.btn_run = QPushButton(self.tr("Run")); self.btn_run.clicked.connect(self._run)
        self.btn_run.setToolTip(self.tr(
            "Correct the active image (the window closes when done). With no model installed, the "
            "latest is downloaded first. An active mask limits the change to its white areas."))
        btn_close = QPushButton(self.tr("Close")); btn_close.clicked.connect(self.reject)
        btn_reset = make_reset_button(self); btn_reset.clicked.connect(self._reset_to_factory)
        row5.addStretch(1); row5.addWidget(self.btn_run); row5.addWidget(btn_reset); row5.addWidget(btn_close)
        v.addLayout(row5)

        # --- preset drag handle (grip), pinned lower-left ---
        try:
            from setiastro.saspro.shortcuts import PresetDragHandle
            try:
                from setiastro.saspro.resources import aberration_path
                _grip_icon = QIcon(aberration_path)
            except Exception:
                _grip_icon = QIcon()
            drag_row = QHBoxLayout()
            drag_row.setContentsMargins(0, 0, 0, 0)
            self.preset_drag_handle = PresetDragHandle(
                "aberrationai", self.get_preset, icon=_grip_icon,
                tooltip=self.tr(
                    "Drag to the canvas to create an Aberration AI shortcut with these settings.\n"
                    "Drop directly on an image to apply them headlessly."),
                parent=self,
            )
            drag_row.addWidget(self.preset_drag_handle)
            drag_row.addStretch(1)   # push grip hard to the LEFT edge
            drag_row.addWidget(make_help_button("aberration_ai", self))
            v.addLayout(drag_row)
        except Exception:
            pass

        info = QLabel(self.tr(
            "Model and weights © Riccardo Alberghi — "
            "<a href='https://github.com/riccardoalberghi'>more information</a>."
        ))
        info.setTextFormat(Qt.TextFormat.RichText)
        info.setTextInteractionFlags(Qt.TextInteractionFlag.TextBrowserInteraction)
        info.setOpenExternalLinks(True)
        info.setWordWrap(True)
        info.setStyleSheet("color:#888; font-size:11px; margin-top:4px;")
        v.addWidget(info)

        self._model_path = None
        self._refresh_providers()
        # Factory: patch/overlap and the provider this machine defaults to.
        # Which model file is used (downloaded vs custom) is left alone.
        self._factory = snapshot_controls(self, exclude=(self.chk_use_custom,))
        self._load_last_model_from_settings()
        self._load_last_custom_model_from_settings()
        use_custom = QSettings().value("AberrationAI/use_custom_model", False, type=bool)
        self.chk_use_custom.setChecked(bool(use_custom))
        if IS_APPLE_ARM:
            self.chk_auto.setChecked(False)
            self.chk_auto.setEnabled(False)

    def _reset_to_factory(self):
        w = getattr(self, "_worker", None)
        try:
            if w is not None and w.isRunning():
                return
        except RuntimeError:
            pass
        restore_controls(self._factory)

    # ----- model helpers -----
    def _no_model_tip(self) -> str:
        return self.tr("No model yet. Click Run (it downloads the latest model first), "
                       "Download latest model…, or Browse… to pick an .onnx file.")

    def _set_model_path(self, p: str | None):
        self._model_path = p
        if p:
            self.model_label.setText(os.path.basename(p))
            self.model_label.setToolTip(p)
            QSettings().setValue("AberrationAI/model_path", p)
        else:
            self.model_label.setText("—")
            self.model_label.setToolTip(self._no_model_tip())
            QSettings().remove("AberrationAI/model_path")

    def _load_last_model_from_settings(self):
        p = QSettings().value("AberrationAI/model_path", type=str)
        if p and os.path.isfile(p):
            self._set_model_path(p)

    def _browse_active_model(self):
        """
        Single Browse button.
        - If user picks a file inside the app model folder -> treat as "downloaded" selection (use_custom_model=False)
        - If user picks a file outside -> treat as "custom" (use_custom_model=True)
        """
        app_dir = os.path.abspath(_app_model_dir())

        # Start in last-used folder if possible
        last_custom = QSettings().value("AberrationAI/custom_model_path", type=str) or ""
        last_downloaded = QSettings().value("AberrationAI/model_path", type=str) or ""
        start_dir = None
        for candidate in (last_custom, last_downloaded):
            if candidate and os.path.isfile(candidate):
                d = os.path.dirname(candidate)
                if os.path.isdir(d):
                    start_dir = d
                    break
        if start_dir is None:
            start_dir = app_dir

        p, _ = QFileDialog.getOpenFileName(self, self.tr("Select ONNX model"), start_dir, "ONNX (*.onnx)")
        if not p:
            return

        p_abs = os.path.abspath(p)
        # Determine if picked file is inside app model folder
        in_app_dir = False
        try:
            in_app_dir = os.path.commonpath([app_dir, p_abs]) == app_dir
        except Exception:
            in_app_dir = p_abs.startswith(app_dir)

        if in_app_dir:
            # "Downloaded" selection
            self._set_model_path(p_abs)
            self._set_custom_model_path(None)
            QSettings().setValue("AberrationAI/use_custom_model", False)
            if hasattr(self, "chk_use_custom"):
                self.chk_use_custom.setChecked(False)
        else:
            # "Custom" selection
            self._set_custom_model_path(p_abs)
            QSettings().setValue("AberrationAI/use_custom_model", True)
            if hasattr(self, "chk_use_custom"):
                self.chk_use_custom.setChecked(True)

        # Keep visuals in sync
        self._refresh_model_label()
        self._refresh_custom_row_visibility()


    def _refresh_model_label(self):
        downloaded = QSettings().value("AberrationAI/model_path", type=str) or ""
        custom     = QSettings().value("AberrationAI/custom_model_path", type=str) or ""
        use_custom = QSettings().value("AberrationAI/use_custom_model", False, type=bool)

        if use_custom and custom:
            self.model_label.setText(self.tr("Custom: {0}").format(os.path.basename(custom)))
            self.model_label.setToolTip(custom)
        elif downloaded:
            self.model_label.setText(self.tr("Downloaded: {0}").format(os.path.basename(downloaded)))
            self.model_label.setToolTip(downloaded)
        else:
            self.model_label.setText("—")
            self.model_label.setToolTip("")


    def _open_model_folder(self):
        d = _app_model_dir()
        try:
            if os.name == "nt":
                os.startfile(d)  # type: ignore
            elif sys.platform == "darwin":
                import subprocess; subprocess.Popen(["open", d])
            else:
                import subprocess; subprocess.Popen(["xdg-open", d])
        except Exception:
            webbrowser.open(f"file://{d}")
    # ----- custom model helpers (NEW) -----
    def _set_custom_model_path(self, p: str | None):
        if p:
            self.le_custom_model.setText(os.path.basename(p))
            self.le_custom_model.setToolTip(p)
            QSettings().setValue("AberrationAI/custom_model_path", p)
        else:
            self.le_custom_model.clear()
            self.le_custom_model.setToolTip(self.tr("Click Browse… to pick a custom .onnx model file."))
            QSettings().remove("AberrationAI/custom_model_path")

    def _load_last_custom_model_from_settings(self):
        p = QSettings().value("AberrationAI/custom_model_path", type=str)
        if p:
            if os.path.isfile(p):
                self._set_custom_model_path(p)
            else:
                # Keep the broken path visible in tooltip for debugging
                if hasattr(self, "le_custom_model"):
                    self.le_custom_model.setText(self.tr("{0}  (missing)").format(os.path.basename(p)))
                    self.le_custom_model.setToolTip(p)

        # After both loads, sync labels/visibility
        self._refresh_model_label()
        self._refresh_custom_row_visibility()

    def _refresh_custom_row_visibility(self):
        """
        If you keep the custom row in the UI, hide the path field unless custom is enabled.
        """
        if not hasattr(self, "le_custom_model"):
            return
        use_custom = QSettings().value("AberrationAI/use_custom_model", False, type=bool)
        self.le_custom_model.setVisible(bool(use_custom))


    def _refresh_model_label(self):
        downloaded = QSettings().value("AberrationAI/model_path", type=str) or ""
        custom     = QSettings().value("AberrationAI/custom_model_path", type=str) or ""
        use_custom = QSettings().value("AberrationAI/use_custom_model", False, type=bool)

        # Prefer custom only if enabled AND the file exists
        if use_custom and custom:
            if os.path.isfile(custom):
                self.model_label.setText(self.tr("Custom: {0}").format(os.path.basename(custom)))
                self.model_label.setToolTip(custom)
                return
            else:
                self.model_label.setText(self.tr("Custom: {0}  (missing)").format(os.path.basename(custom)))
                self.model_label.setToolTip(custom)
                return

        # Otherwise show downloaded if valid
        if downloaded and os.path.isfile(downloaded):
            self.model_label.setText(self.tr("Downloaded: {0}").format(os.path.basename(downloaded)))
            self.model_label.setToolTip(downloaded)
        else:
            self.model_label.setText("—")
            self.model_label.setToolTip(self._no_model_tip())


    def _browse_custom_model(self):
        # Start at last dir if possible, else app model dir
        last = QSettings().value("AberrationAI/custom_model_path", type=str) or ""
        start_dir = os.path.dirname(last) if last and os.path.isdir(os.path.dirname(last)) else _app_model_dir()
        p, _ = QFileDialog.getOpenFileName(self, self.tr("Select custom ONNX model"), start_dir, "ONNX (*.onnx)")
        if p:
            self._set_custom_model_path(p)
            QSettings().setValue("AberrationAI/use_custom_model", True)
            if not self.chk_use_custom.isChecked():
                self.chk_use_custom.setChecked(True)

    def _clear_custom_model(self):
        self._set_custom_model_path(None)
        QSettings().setValue("AberrationAI/use_custom_model", False)
        if hasattr(self, "chk_use_custom"):
            self.chk_use_custom.setChecked(False)

        self._refresh_model_label()
        self._refresh_custom_row_visibility()


    def _on_use_custom_toggled(self, on: bool):
        QSettings().setValue("AberrationAI/use_custom_model", bool(on))

        if on:
            p = QSettings().value("AberrationAI/custom_model_path", type=str) or ""
            if not (p and os.path.isfile(p)):
                # Don’t spawn another browse button path; use the ONE browse if they want
                from setiastro.saspro.widgets.guide_hint import point_at
                point_at(self.btn_browse, self.tr(
                    "No custom model file is chosen yet. Click Browse… and pick your .onnx model file."))
                # Optional: auto-open the single browse:
                # self._browse_active_model()
                # return

        self._refresh_model_label()
        self._refresh_custom_row_visibility()


    # ----- provider UI -----
    def _log(self, msg: str):  # NEW
        mw = self.parent()
        try:
            if hasattr(mw, "_log"):
                mw._log(msg)
            elif hasattr(mw, "update_status"):
                mw.update_status(msg)
        except Exception:
            pass

    def _refresh_providers(self):
        if ort is None:
            self.cmb_provider.clear()
            self.cmb_provider.addItem("onnxruntime not installed")
            self.cmb_provider.setEnabled(False)
            return

        avail = ort.get_available_providers()
        self.cmb_provider.clear()

        if IS_APPLE_ARM:
            # Hard lock to CPU on M-series
            self.cmb_provider.addItem("CPUExecutionProvider")
            self.cmb_provider.setCurrentText("CPUExecutionProvider")
            self.cmb_provider.setEnabled(False)
            # also turn off Auto GPU and disable that checkbox
            self.chk_auto.setChecked(False)
            self.chk_auto.setEnabled(False)
            return

        # Other platforms: show all, sane default
        for name in avail:
            self.cmb_provider.addItem(name)

        if "DmlExecutionProvider" in avail:
            self.cmb_provider.setCurrentText("DmlExecutionProvider")
        elif "CUDAExecutionProvider" in avail:
            self.cmb_provider.setCurrentText("CUDAExecutionProvider")
        elif "CPUExecutionProvider" in avail:
            self.cmb_provider.setCurrentText("CPUExecutionProvider")
        elif "CoreMLExecutionProvider" in avail:
            self.cmb_provider.setCurrentText("CoreMLExecutionProvider")

    # ----- download -----
    def _download_latest_model(self):
        if requests is None:
            QMessageBox.warning(self, self.tr("Network"), self.tr("The 'requests' package is required.")); return
        dst = _app_model_dir()
        self.progress.setRange(0, 0)  # busy
        self.btn_run.setEnabled(False)
        self._dl = _DownloadWorker(dst)
        self._dl.progressed.connect(self.progress.setValue)
        self._dl.failed.connect(self._on_download_failed)
        self._dl.finished_ok.connect(self._on_download_ok)
        self._dl.finished.connect(lambda: (self.progress.setRange(0, 100), self.btn_run.setEnabled(True)))
        self._dl.start()

    def _on_download_failed(self, msg: str):
        from setiastro.saspro.widgets.action_prompt import Action, ask_action
        choice = ask_action(
            self, self.tr("Download"),
            self.tr("The Aberration AI model could not be downloaded:\n{0}").format(msg),
            [Action("retry", self.tr("Try Again"), "recommended",
                    self.tr("Downloads the latest model again."))],
            icon="error", cancel_label=self.tr("Close"),
        )
        if choice == "retry":
            dl = getattr(self, "_dl", None)
            if dl is not None and dl.isRunning():
                # The failed worker is still winding down: start once it has.
                dl.finished.connect(self._download_latest_model)
            else:
                self._download_latest_model()

    def _on_download_ok(self, path: str):
        self.progress.setValue(100)
        self._set_model_path(path)

        # Download becomes the active model unless custom is explicitly enabled
        if not QSettings().value("AberrationAI/use_custom_model", False, type=bool):
            self._set_custom_model_path(None)

        QMessageBox.information(self, self.tr("Model"), self.tr("Downloaded: {0}").format(os.path.basename(path)))

        self._refresh_model_label()
        self._refresh_custom_row_visibility()

    # ----- run -----
    def _run(self):
        if ort is None:
            QMessageBox.critical(
                self,
                self.tr("Unsupported ONNX Runtime"),
                self.tr("The currently installed onnxruntime is not supported on this machine.\n"
                "Please try installing an earlier version (for example 1.19.x) and try again.")
            )
            return
        
        # Choose model path (normal vs custom)
        use_custom = QSettings().value("AberrationAI/use_custom_model", False, type=bool)
        downloaded = QSettings().value("AberrationAI/model_path", type=str) or ""
        custom     = QSettings().value("AberrationAI/custom_model_path", type=str) or ""

        model_path = custom if use_custom else downloaded
        # Choose model path (normal vs custom), but allow auto-download fallback later
        use_custom = QSettings().value("AberrationAI/use_custom_model", False, type=bool)
        downloaded = QSettings().value("AberrationAI/model_path", type=str) or ""
        custom     = QSettings().value("AberrationAI/custom_model_path", type=str) or ""

        model_path = custom if use_custom else downloaded

        if self.chk_use_custom.isChecked():
            cp = QSettings().value("AberrationAI/custom_model_path", type=str) or ""
            if cp and os.path.isfile(cp):
                model_path = cp
            else:
                self._log("Aberration AI: custom model is enabled but missing; will download/use latest release model.")
                model_path = ""
        elif model_path and not os.path.isfile(model_path):
            self._log("Aberration AI: configured model is missing; will download latest release model automatically.")
            model_path = ""

        doc = self.get_active_doc()
        if doc is None or getattr(doc, "image", None) is None:
            # Offer File > Open (the main window's prompt); once an image is
            # open, run on it.
            prompt = getattr(self.parent(), "_prompt_open_image", None)
            if callable(prompt):
                if not prompt("Aberration AI"):
                    return
                doc = self.get_active_doc()
            if doc is None or getattr(doc, "image", None) is None:
                if not callable(prompt):
                    from setiastro.saspro.widgets.action_prompt import offer_open_image
                    offer_open_image(self, self.tr("Image"))
                return

        img = np.asarray(doc.image)
        self._orig_for_border = img.copy()

        patch   = int(self.spin_patch.value())
        overlap = int(self.spin_overlap.value())

        # -------- providers (always choose, then always run) --------
        if IS_APPLE_ARM:
            providers = ["CPUExecutionProvider"]
            self.chk_auto.setChecked(False)
        else:
            if self.chk_auto.isChecked():
                providers = pick_providers(auto_gpu=True)
            else:
                sel = self.cmb_provider.currentText()
                providers = [sel] if sel else ["CPUExecutionProvider"]

        # --- make patch match the model's requirement (if fixed) ---
        req = _model_required_patch(model_path)
        if req and req > 0:
            patch = req
            try:
                self.spin_patch.blockSignals(True)
                self.spin_patch.setValue(req)
            finally:
                self.spin_patch.blockSignals(False)

        # --- CoreML guard on Intel: if model needs >128, run on CPU instead ---
        if ("CoreMLExecutionProvider" in providers) and (req and req > 128):
            self._log(f"CoreML limited to small tiles; model requires {req}px → using CPU.")
            providers = ["CPUExecutionProvider"]
            try:
                self.cmb_provider.setCurrentText("CPUExecutionProvider")
                self.chk_auto.setChecked(False)
            except Exception:
                pass

        self._t_start = time.perf_counter()
        prov_txt = ("auto" if self.chk_auto.isChecked() else self.cmb_provider.currentText() or "CPU")
        model_txt = os.path.basename(model_path) if (model_path and os.path.isfile(model_path)) else "auto-download/latest"
        self._log(f"🚀 Aberration AI: model={model_txt}, provider={prov_txt}, patch={patch}, overlap={overlap}")
        
        self._effective_model_path = model_path

        # -------- run worker --------
        self.progress.setValue(0)
        self.btn_run.setEnabled(False)

        self._worker = _ONNXWorker(model_path, img, patch, overlap, providers)
        self._worker.progressed.connect(self.progress.setValue)
        self._worker.failed.connect(self._on_failed)
        self._worker.finished_ok.connect(self._on_ok)
        self._worker.finished.connect(self._on_worker_finished)
        self._worker.log_message.connect(self._log)  # Connect log messages to console
        self._worker.start()


    def _on_failed(self, msg: str):
        model_path = getattr(self, "_effective_model_path", self._model_path)
        self._log(f"❌ Aberration AI failed: {msg}")
        QMessageBox.critical(self, self.tr("ONNX Error"), msg)
        self.reject()   # closes the dialog

    def _active_mask_id(self, doc) -> str | None:
        return getattr(doc, "active_mask_id", None) or None

    def _blend_with_mask(self, processed: np.ndarray, doc) -> np.ndarray:
        mid = self._active_mask_id(doc)
        if not mid:
            return processed

        layer = getattr(doc, "masks", {}).get(mid)
        if layer is None:
            return processed

        m = np.asarray(getattr(layer, "data", None))
        if m is None or m.size == 0:
            return processed

        m = m.astype(np.float32)
        if m.dtype.kind in "ui":
            m /= float(np.iinfo(m.dtype).max)
        else:
            mx = float(m.max()) if m.size else 1.0
            if mx > 1.0:
                m /= mx
        m = np.clip(m, 0.0, 1.0)

        # resample mask to match output if needed
        mh, mw = m.shape[:2]
        oh, ow = processed.shape[:2]
        if (mh, mw) != (oh, ow):
            yi = np.linspace(0, mh - 1, oh).astype(np.int32)
            xi = np.linspace(0, mw - 1, ow).astype(np.int32)
            m = m[yi][:, xi]

        src = np.asarray(doc.image).astype(np.float32)

        out = processed.astype(np.float32)
        if out.ndim == 3 and out.shape[2] >= 3:
            m = m[..., None]  # broadcast across channels

        # shape reconcile (mono src + RGB out or vice versa)
        if src.ndim == 2 and out.ndim == 3:
            src = np.stack([src] * 3, axis=-1)
        elif src.ndim == 3 and out.ndim == 2:
            src = src[..., 0]

        return (m * out + (1.0 - m) * src).astype(np.float32)

    def _on_ok(self, out: np.ndarray):
        used = getattr(self._worker, "used_provider", None) or \
            (self.cmb_provider.currentText() if not self.chk_auto.isChecked() else "auto")        
        model_path = getattr(self, "_effective_model_path", self._model_path)
        if not model_path or not os.path.isfile(model_path):
            model_path = resolve_aberration_model_path()
        doc = self.get_active_doc()
        if doc is None or getattr(doc, "image", None) is None:
            QMessageBox.warning(self, self.tr("Image"), self.tr(
                "The result could not be applied because no image is active. Click the image's "
                "window so it is the active image, then click Run again."))
            return

        # 1) Preserve a thin border from the original image (prevents “eaten” edges)
        BORDER_PX = 10
        src = getattr(self, "_orig_for_border", None)
        if src is None or src.shape != out.shape:
            try:
                src = np.asarray(doc.image)
            except Exception:
                src = None
        out = _preserve_border(out, src, BORDER_PX)
        out = self._blend_with_mask(out, doc)

        # 2) Metadata for this step (stored on the document)
        meta = {
            "is_mono": (out.ndim == 2),
            "command_id": "aberrationai",
            "preset": self.get_preset(),
            "processing_parameters": {
                **(getattr(doc, "metadata", {}) or {}).get("processing_parameters", {}),
                "AberrationAI": {
                    "model_path": model_path,
                    "patch_size": int(self.spin_patch.value()),
                    "overlap": int(self.spin_overlap.value()),
                    "provider": used,
                    "border_px": BORDER_PX,
                }
            },
            "masked": bool(self._active_mask_id(doc)),
            "mask_id": self._active_mask_id(doc),
            "mask_blend": "m*out+(1-m)*src",
        }

        # 3) Apply through history-aware API (either path is fine)
        try:
            # Preferred: directly on the document
            if hasattr(doc, "apply_edit"):
                doc.apply_edit(out, meta, step_name="Aberration AI")
            # Or via DocManager (same effect)
            elif hasattr(self.docman, "update_active_document"):
                self.docman.update_active_document(out, metadata=meta, step_name="Aberration AI")
            else:
                # Last-resort fallback (no undo): avoid if possible
                doc.image = out
                try:
                    doc.metadata.update(meta)
                    doc.changed.emit()
                except Exception:
                    pass
        except Exception as e:
            self._log(f"❌ Aberration AI apply failed: {e}")
            QMessageBox.critical(self, self.tr("Apply Error"), self.tr("Failed to apply result:\n{0}").format(e))
            return

        # 3.5) Register this as last_headless_command for Replay Last Action  ← NEW
        try:
            main = self.parent()
            if main is not None:
                auto_gpu = bool(self.chk_auto.isChecked())
                preset = {
                    "model": model_path,
                    "patch": int(self.spin_patch.value()),
                    "overlap": int(self.spin_overlap.value()),
                    "border_px": int(BORDER_PX),
                    "auto_gpu": auto_gpu,
                }
                if not auto_gpu:
                    preset["provider"] = self.cmb_provider.currentText() or "CPUExecutionProvider"

                payload = {
                    "command_id": "aberrationai",
                    "preset": preset,
                }
                setattr(main, "_last_headless_command", payload)

                # optional log
                try:
                    if hasattr(main, "_log"):
                        prov = preset.get("provider", "auto" if auto_gpu else "CPUExecutionProvider")
                        main._log(
                            f"[Replay] Registered Aberration AI as last action "
                            f"(patch={preset['patch']}, overlap={preset['overlap']}, "
                            f"border={preset['border_px']}px, provider={prov})"
                        )
                except Exception:
                    pass
        except Exception:
            # never break the tool if replay wiring fails
            pass

        # 4) Refresh the active view
        mw = self.parent()
        sw = getattr(getattr(mw, "mdi", None), "activeSubWindow", lambda: None)()
        if sw and hasattr(sw, "widget"):
            w = sw.widget()
            if hasattr(w, "reload_from_doc"):
                try: w.reload_from_doc()
                except Exception as e:
                    import logging
                    logging.debug(f"Exception suppressed: {type(e).__name__}: {e}")
            elif hasattr(w, "update_view"):
                try: w.update_view()
                except Exception as e:
                    import logging
                    logging.debug(f"Exception suppressed: {type(e).__name__}: {e}")
            elif hasattr(w, "update"):
                w.update()

        dt = 0.0
        try:
            if self._t_start is not None:
                dt = time.perf_counter() - self._t_start
        except Exception:
            pass
        used = getattr(self._worker, "used_provider", None) or \
               (self.cmb_provider.currentText() if not self.chk_auto.isChecked() else "auto")
        BORDER_PX = 10  # same value used above
        self._log(
            f"✅ Aberration AI applied "
            f"(model={os.path.basename(model_path)}, provider={used}, "
            f"patch={int(self.spin_patch.value())}, overlap={int(self.spin_overlap.value())}, "
            f"border={BORDER_PX}px, time={dt:.2f}s)"
        )

        self.progress.setValue(100)
        # NEW: close this UI after a successful run
        self.accept()   # or self.close()
        return

    def _on_worker_finished(self):
        # Dialog might have been closed by _on_ok()
        if not self.isVisible():
            return

        if hasattr(self, "btn_run"):
            try:
                self.btn_run.setEnabled(True)
            except RuntimeError:
                pass
        self._worker = None

    # ── preset emit / seed ─────────────────────────────────────────────
    def get_preset(self) -> dict:
        """
        Emit side — mirrors what _on_ok records into _last_headless_command.
        border_px is hardcoded to 10 in _on_ok (no border widget), so it's
        emitted as 10. model is the currently-resolved QSettings model
        (custom-if-enabled else downloaded); '' → headless consumer falls
        back to QSettings at drop time.
        """
        auto_gpu = bool(self.chk_auto.isChecked())
        preset = {
            "model": resolve_aberration_model_path(),
            "patch": int(self.spin_patch.value()),
            "overlap": int(self.spin_overlap.value()),
            "border_px": 10,
            "auto_gpu": auto_gpu,
        }
        if not auto_gpu:
            preset["provider"] = self.cmb_provider.currentText() or "CPUExecutionProvider"
        return preset

    def seed_from_preset(self, p: dict | None):
        """
        Inverse of get_preset for the widgets that exist. Does NOT write the
        model path to QSettings (global, destructive) and there is no border
        widget (dialog always applies border=10) — both noted asymmetries vs
        get_preset. On Apple Silicon the CPU / Auto-off lock is left intact.
        """
        p = dict(p or {})

        try:
            patch = int(p.get("patch", 512))
        except (TypeError, ValueError):
            patch = 512
        patch = max(128, min(2048, patch))

        try:
            overlap = int(p.get("overlap", 64))
        except (TypeError, ValueError):
            overlap = 64
        overlap = max(16, min(512, overlap))

        self.spin_patch.blockSignals(True)
        self.spin_overlap.blockSignals(True)
        try:
            self.spin_patch.setValue(patch)
            self.spin_overlap.setValue(overlap)
        finally:
            self.spin_patch.blockSignals(False)
            self.spin_overlap.blockSignals(False)

        # Apple Silicon is hard-locked to CPU / Auto-off in __init__ — respect it.
        if not IS_APPLE_ARM:
            auto_gpu = bool(p.get("auto_gpu", True))
            self.chk_auto.blockSignals(True)
            try:
                self.chk_auto.setChecked(auto_gpu)
            finally:
                self.chk_auto.blockSignals(False)

            if not auto_gpu:
                prov = str(p.get("provider", "") or "")
                if prov:
                    i = self.cmb_provider.findText(prov)
                    if i >= 0:
                        self.cmb_provider.blockSignals(True)
                        try:
                            self.cmb_provider.setCurrentIndex(i)
                        finally:
                            self.cmb_provider.blockSignals(False)


def open_aberration_ai_with_preset(main_window, preset: dict | None = None):
    doc = None
    try:
        sw = main_window.mdi.activeSubWindow()
        if sw is not None:
            doc = getattr(sw.widget(), "document", None)
    except Exception:
        doc = None
    if doc is None:
        dm0 = getattr(main_window, "doc_manager", getattr(main_window, "docman", None))
        if dm0 is not None:
            try:
                doc = (dm0.get_active_document() if hasattr(dm0, "get_active_document")
                       else getattr(dm0, "active_document", None))
            except Exception:
                doc = None
    if doc is None:
        try:
            ad = getattr(main_window, "_active_doc", None)
            if callable(ad):
                doc = ad()
        except Exception:
            doc = None
    if doc is None or getattr(doc, "image", None) is None:
        return None

    _icon = QIcon()
    try:
        from setiastro.saspro.resources import aberration_path
        _icon = QIcon(aberration_path)
    except Exception:
        _icon = QIcon()

    docman = getattr(main_window, "doc_manager", getattr(main_window, "docman", None))
    get_active = getattr(main_window, "_active_doc", None)
    if not callable(get_active):
        _dm = docman
        def get_active():
            try:
                if _dm is not None:
                    return (_dm.get_active_document() if hasattr(_dm, "get_active_document")
                            else getattr(_dm, "active_document", None))
            except Exception:
                return None
            return None

    dlg = AberrationAIDialog(main_window, docman, get_active, icon=_icon)  # (parent, docman, get_active_doc, icon)
    try:
        dlg.seed_from_preset(preset or {})
    except Exception:
        pass
    try:
        main_window._aberration_ai_dialog = dlg   # retain against GC (not WA_DeleteOnClose here)
    except Exception:
        pass
    dlg.show(); dlg.raise_(); dlg.activateWindow()
    return dlg