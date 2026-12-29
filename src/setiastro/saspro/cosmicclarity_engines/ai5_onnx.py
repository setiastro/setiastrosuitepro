# src/setiastro/saspro/cosmicclarity_engines/ai5_onnx.py
# SetiAstro Suite Pro -- Cosmic Clarity 5 (AI5): the released nets through ONNX Runtime (DirectML).
#
# Copyright (c) 2026 Franklin Marek / SetiAstro
"""
Cosmic Clarity 5 on a Windows computer whose graphics card is not NVIDIA's (AMD, Intel): the released nets as ONNX
files, run by ONNX Runtime's DirectML provider, as Cosmic Clarity AI4 does on those computers. With CUDA nothing
here is used; with Use GPU off nothing here is used.

The ONNX files are the same nets as the PyTorch files, exported with their local pooling in them (release tool
export_onnx.py) and shipped the same way: encrypted, listed in the AI5 download list as the set "onnx", unlocked
in memory (ai5_license). Measured 2026-12-14 on the released nets, ONNX Runtime 1.23, DirectML on an RTX 3070 Ti:
every output within 1.1e-6 of PyTorch's; per 512 px tile 0.06 - 0.13 s against 2.5 - 7 s for PyTorch on the CPU
(Denoise at its 1024 px tile: 0.6 s against 26 s). NOT tested on an AMD or an Intel card.

  OrtNet     one net as an ONNX Runtime session, called like the PyTorch net: net(x) or net(x, ctrl) with CPU
             tensors. An ONNX file serves ONE tile size (the local pooling takes its window from the tile size
             when the net is exported); a smaller tile is padded up to it by reflection and the result cut back.
  usable()   is the ONNX twin of a released model on this computer, and may it be used?
  wanted()   should this computer download the ONNX set? Cheap: no torch, no onnxruntime import.
  load()     the twin of a released model as an OrtNet.

Windows watches every graphics device: one that does not answer for about two seconds is reset (a "TDR"), and
DirectML is then gone for the rest of the session (_backend_guard). So the sessions run with graph fusion off
(the net goes to the card operator by operator instead of as one block: +0.04 s per 512 px tile on the 3070 Ti,
the same numbers out), and when DirectML fails for any reason the same file carries on with ONNX Runtime on the
CPU, in the same tiles, and the run's info line says so.

Switches for support: SASPRO_AI5_ONNX=0 never uses or downloads the ONNX set, =1 wants it on any Windows
computer; SASPRO_AI5_DML_FUSION=1 turns graph fusion back on; SASPRO_AI5_ONNX_WIDE=0 / 1 never / always uses
Dark Star's 1024 px twins (the set "onnx1024"; by default only on a card with 10 GB or more, see WIDE_MIN_VRAM).
"""

from __future__ import annotations

import os
import sys

import numpy as np

from setiastro.saspro.cosmicclarity_engines._backend_guard import (disable_dml, dml_disabled, is_device_lost_error,
                                                                    say_gpu_failure)
from setiastro.saspro.runtime_torch import np_to_torch, torch_to_np

ONNX_SET = "onnx"                      # the name of these files' set in the AI5 download list (ai5_license)
# Dark Star's twins for 1024 px tiles (SASpro 2.3.2, ai5_engine.darkstar_tile), named NAME_1024.onnx: a set of
# their own, so the apps before 2.3.2, which run 512 px tiles, never download them. The 512 px twins stay the
# fall-back.
ONNX_WIDE_SET = "onnx1024"
# Measured 2026-12-18, DirectML on an RTX 3070 Ti (8 GB), ONNX Runtime 1.23: Dark Star at 1024 px tiles took
# 6.3 GB of the card's memory (fp32, graph fusion off), the whole 3600 x 2600 frame 31 s, the result within
# 1.4e-3 of CUDA's (12 pixels of 28 million over 1e-3). So these twins are used, and downloaded, only on a card
# with WIDE_MIN_VRAM or more of its own memory; below that, and when the size cannot be read, the 512 px twins
# run as before. NOT tested on an AMD or an Intel card.
WIDE_MIN_VRAM = 10 * 2 ** 30
DML = "DmlExecutionProvider"
CPU = "CPUExecutionProvider"


def onnx_name(model_name: str, tile=None) -> str:
    """deep_sharpen_AI5.pth -> deep_sharpen_AI5.onnx (the ONNX twin's name in the download list). tile: the second
    twin of a model, exported for that tile size: darkstar_mono_AI5.pth, 1024 -> darkstar_mono_AI5_1024.onnx."""
    return os.path.splitext(str(model_name))[0] + (f"_{int(tile)}" if tile else "") + ".onnx"


def _switch() -> str:
    return os.environ.get("SASPRO_AI5_ONNX", "").strip().lower()


def _off() -> bool:
    return _switch() in ("0", "false", "no", "off")


def wanted() -> bool:
    """Should this computer have the ONNX set? Windows, ONNX Runtime installed, and no NVIDIA driver (with one,
    AI5 runs on CUDA). Cheap, for the download list: it imports neither torch nor onnxruntime."""
    if sys.platform != "win32" or _off():
        return False
    try:
        import importlib.util
        if importlib.util.find_spec("onnxruntime") is None:
            return False
    except Exception:
        return False
    if _switch() in ("1", "true", "yes", "on"):
        return True
    try:
        from setiastro.saspro.quick_stack_gpu import nvidia_driver_present
        return not nvidia_driver_present()
    except Exception:
        return False


def card_memory() -> int:
    """The largest dedicated memory of this computer's graphics cards, in bytes; 0 when it cannot be read. From
    the display drivers' registry entries (HardwareInformation.qwMemorySize, which unlike AdapterRAM does not
    stop at 4 GB). Cheap: no torch, no onnxruntime. An integrated chip reports its small fixed share."""
    if sys.platform != "win32":
        return 0
    best = 0
    try:
        import winreg
        base = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, base) as root:
            for i in range(64):
                try:
                    sub = winreg.EnumKey(root, i)
                except OSError:
                    break
                if not sub.isdigit():
                    continue
                try:
                    with winreg.OpenKey(root, sub) as key:
                        v, _ = winreg.QueryValueEx(key, "HardwareInformation.qwMemorySize")
                except OSError:
                    continue
                if isinstance(v, (bytes, bytearray)):
                    v = int.from_bytes(bytes(v)[:8], "little")
                best = max(best, int(v))
    except Exception:
        return 0
    return best


def wide_wanted() -> bool:
    """Should this computer use (and download) Dark Star's 1024 px twins? A card with WIDE_MIN_VRAM or more.
    Switch for support: SASPRO_AI5_ONNX_WIDE=0 never, =1 always. Cheap, like wanted()."""
    sw = os.environ.get("SASPRO_AI5_ONNX_WIDE", "").strip().lower()
    if sw in ("0", "false", "no", "off"):
        return False
    if sw in ("1", "true", "yes", "on"):
        return True
    return card_memory() >= WIDE_MIN_VRAM


def _cuda_hidden() -> bool:
    """CUDA_VISIBLE_DEVICES is set on a computer with an NVIDIA driver. Measured 2026-12-14 (RTX 3070 Ti, ONNX
    Runtime 1.23): with a value that hides the card (-1, or an index it does not have) creating a DirectML
    session dies with an access violation, which nothing in Python can catch. So DirectML is not tried then."""
    if not os.environ.get("CUDA_VISIBLE_DEVICES", "").strip():
        return False
    try:
        from setiastro.saspro.quick_stack_gpu import nvidia_driver_present
        return bool(nvidia_driver_present())
    except Exception:
        return False


def _ort():
    try:
        import onnxruntime as ort
        return ort
    except Exception:
        return None


def usable(model_name: str) -> bool:
    """Is the ONNX twin of this released model on this computer, with an ONNX Runtime to run it? Windows only:
    that is where these files were tested."""
    if sys.platform != "win32" or _off():
        return False
    try:
        from setiastro.saspro import ai5_license
        if not ai5_license.has_model(onnx_name(model_name)):
            return False
    except Exception:
        return False
    return _ort() is not None


class OrtNet:
    """A released AI5 net as an ONNX Runtime session. Called like the PyTorch net it stands in for:
    net(x) or net(x, ctrl), x a float tensor [B, 3, h, w] with h, w <= tile; the answers are CPU float32
    tensors of x's size: (image, star layer) for a net with controls, the image alone for the others.
    backend: "DIRECTML", or "CPU (ONNX Runtime)" when DirectML was not there or failed during the run."""

    def __init__(self, model_name, torch, status_cb=print, tile=None):
        self._torch = torch
        self._status = status_cb
        self.name = onnx_name(model_name, tile)
        self.fell_back = ""                    # why the CPU, when DirectML was tried and failed
        ort = _ort()
        if ort is None:
            raise RuntimeError("ONNX Runtime is not installed")
        self._ort = ort
        self._sess = None
        want_dml = DML in ort.get_available_providers() and not dml_disabled() and not _cuda_hidden()
        if want_dml:
            try:
                self._sess = self._make(True)
            except Exception as e:             # no DirectX 12 card, a driver that refuses, ...
                self._note_failure(e)
        if self._sess is None:
            self._sess = self._make(False)
        self._read_shape()

    # the model's bytes are unlocked each time a session is made and never kept (Denoise is 235 MB)
    def _make(self, dml: bool):
        from setiastro.saspro import ai5_license
        ort = self._ort
        so = ort.SessionOptions()
        so.log_severity_level = 3
        so.enable_mem_pattern = False          # DirectML needs both of these
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        if dml:
            if os.environ.get("SASPRO_AI5_DML_FUSION", "").strip().lower() not in ("1", "true", "yes", "on"):
                so.add_session_config_entry("ep.dml.disable_graph_fusion", "1")
            # a laptop with two cards: the fast one, never a software adapter
            providers = [(DML, {"performance_preference": "high_performance", "device_filter": "gpu"}), CPU]
        else:
            providers = [CPU]
        blob = ai5_license.open_model(self.name).getvalue()
        try:
            sess = ort.InferenceSession(blob, sess_options=so, providers=providers)
        finally:
            del blob
        on_dml = DML in sess.get_providers()
        if dml and not on_dml:
            raise RuntimeError("ONNX Runtime did not take the DirectML provider")
        self.backend = "DIRECTML" if on_dml else "CPU (ONNX Runtime)"
        return sess

    def _read_shape(self):
        ins = self._sess.get_inputs()
        shape = [int(d) for d in ins[0].shape]
        if len(shape) != 4 or shape[0] != 1 or shape[1] != 3 or shape[2] != shape[3]:
            raise RuntimeError(f"{self.name}: unexpected input shape {shape}")
        self.tile = shape[2]
        self._x = ins[0].name
        self._c = ins[1].name if len(ins) > 1 else None
        self.n_ctrl = int(ins[1].shape[1]) if len(ins) > 1 else 0
        self.n_out = len(self._sess.get_outputs())
        meta = dict(self._sess.get_modelmeta().custom_metadata_map or {})
        self.meta = meta
        self.ds_head = None                    # the released Dark Star nets are the engine's own layout
        self.dn_scheme = meta.get("ai5_scheme") or None
        # AI5 Planetary Sharpening's control scheme (export_onnx writes it from the released model)
        self.pl_meta = ({"blur_ctrl": meta.get("ai5_pl_blur_ctrl") == "1",
                         "code_div": float(meta.get("ai5_pl_code_div") or 4.0),
                         "ctrl_gain": float(meta.get("ai5_pl_ctrl_gain") or 1.0)}
                        if "ai5_pl_blur_ctrl" in meta else {})
        step = meta.get("ai5_step") or ""
        self.desc = (f"AI5 {meta.get('ai5_kind', '?')} {meta.get('ai5_release', '')}".strip()
                     + (f", step {step}" if step else "") + ", ONNX")

    def _note_failure(self, err):
        lost = is_device_lost_error(err)       # the card was reset: DirectML is gone for this session
        hint = ""
        if self.name.startswith("deep_denoise") and "_lite" not in self.name:
            # measured on an RTX 3070 Ti, one 1024 px tile: the standard Denoise nets 6.1 GB, Lite 3.2 GB
            hint = ("Denoise takes about 6 GB of graphics memory; the Lite model takes about half and is about twice as "
                    f"fast. {'Restart the program, then set' if lost else 'Set'} Denoise Model to Lite (it has the "
                    "options Normal and Luminance / Color).")
        self.fell_back = say_gpu_failure(f"Cosmic Clarity 5: DirectML could not run {self.name}", err,
                                         "Carrying on with the CPU, which is slower.", self._status, hint)
        if lost:
            disable_dml("The graphics card stopped answering during Cosmic Clarity 5.", self._status)

    def _run(self, feed):
        try:
            return self._sess.run(None, feed)
        except Exception as e:
            if not self.backend.startswith("DIRECTML"):
                raise
            self._note_failure(e)
            self._sess = None
            self._sess = self._make(False)
            return self._sess.run(None, feed)

    def __call__(self, x, ctrl=None):
        torch = self._torch
        a = np.ascontiguousarray(torch_to_np(x.float()), dtype=np.float32)
        if a.ndim != 4 or a.shape[1] != 3:
            raise RuntimeError(f"{self.name}: expected [B, 3, h, w], got {tuple(a.shape)}")
        B, _, h, w = a.shape
        T = self.tile
        if h > T or w > T:
            raise RuntimeError(f"{self.name} takes tiles up to {T} px and was given {w} x {h}")
        if (h, w) != (T, T):
            a = np.pad(a, ((0, 0), (0, 0), (0, T - h), (0, T - w)), mode="reflect")
        c = None
        if self._c is not None:
            if ctrl is None:
                raise RuntimeError(f"{self.name} needs its {self.n_ctrl} controls")
            c = np.ascontiguousarray(torch_to_np(ctrl.float()), dtype=np.float32).reshape(-1, self.n_ctrl)
        outs = [[] for _ in range(self.n_out)]
        for b in range(B):
            feed = {self._x: a[b:b + 1]}
            if c is not None:
                feed[self._c] = c[min(b, c.shape[0] - 1)][None]
            for k, y in enumerate(self._run(feed)):
                outs[k].append(y[:, :, :h, :w])
        res = [np_to_torch(np.concatenate(o, 0), torch=torch) for o in outs]
        if self._c is None:
            return res[0]
        return (res[0], res[1]) if len(res) > 1 else (res[0], None)

    # asked of a PyTorch module by code that is handed one; nothing to do here
    def eval(self):
        return self

    def to(self, *a, **k):
        return self

    def parameters(self):
        return iter(())


def load(model_name, torch, need_tile=None, status_cb=print, prefer_tile=None):
    """The ONNX twin of the released model `model_name` -> (OrtNet, description). need_tile: the tile size the
    caller will use; a file exported for smaller tiles is refused (the caller then runs the PyTorch net).
    prefer_tile: the model's second twin for that bigger tile size (onnx_name(model_name, prefer_tile)) when it
    is on this computer, the card has the memory for it (wide_wanted) and it opens; else the standard twin.
    The caller reads net.tile to see which it got."""
    if prefer_tile and wide_wanted():
        wide = onnx_name(model_name, prefer_tile)
        try:
            from setiastro.saspro import ai5_license
            have = bool(ai5_license.has_model(wide))
        except Exception:
            have = False
        if have:
            try:
                net = OrtNet(model_name, torch, status_cb, tile=prefer_tile)
                if net.tile == int(prefer_tile):
                    return net, net.desc
                why = f"it is for {net.tile} px tiles"
                del net
            except Exception as e:
                why = type(e).__name__
            try:
                status_cb(f"Cosmic Clarity 5: {wide} could not be used ({why}). Using {onnx_name(model_name)}.")
            except Exception:
                pass
    net = OrtNet(model_name, torch, status_cb)
    if need_tile is not None and net.tile < int(need_tile):
        raise RuntimeError(f"{net.name} is for {net.tile} px tiles; this run needs {int(need_tile)} px")
    return net, net.desc


def backend_label(net, dev) -> str:
    """What a net ran on, for a run's info line: CUDA / CPU for a PyTorch net, the OrtNet's own word otherwise."""
    if isinstance(net, OrtNet):
        return net.backend + (", after DirectML failed" if (net.fell_back and not net.backend.startswith("DIRECTML")) else "")
    return str(getattr(dev, "type", dev)).upper()
