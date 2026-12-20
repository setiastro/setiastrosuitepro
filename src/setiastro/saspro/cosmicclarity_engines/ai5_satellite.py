# src/setiastro/saspro/cosmicclarity_engines/ai5_satellite.py
# SetiAstro Suite Pro -- Cosmic Clarity 5: satellite trail removal.
#
# Copyright (c) 2026 Franklin Marek / SetiAstro
"""
AI5 satellite trail removal: ONE small network finds the trails, a measuring step takes their light out.

  1. the finder (TrailNet, 1.7 M parameters; AI4's satellite set is three networks, 28 M). The whole frame goes in
     at reduced size (long side at most 1536 px), in noise units; out comes where trail light is. Before it decides
     it adds the light up along straight lines at 96 angles and three lengths (LineFront), so a trail too faint to
     see in any one place is still found along its length, and the star a diffraction spike hangs on is in view.
  2. the removal step (ai5_sat_strip.py, no network): each trail gets its own line fitted at full size, is followed
     across the frame, and its measured cross profile is subtracted from the original pixels. Nothing is resampled
     and nothing is invented; stars under a trail stay.

The rules:
  diffraction spikes     never trails. The finder is trained not to mark them, and the removal step has its own,
                         independent guard (a line that fades away from a star it runs through, or that leaves the
                         frame through a bright star's halo, is left alone).
  0.0 = no data          left out of every statistic, never answered as trail, never written.
  a raw Bayer mosaic     a 2-D frame whose four pixel phases have different sky levels (looks_bayer, or the
                         caller says so) is done phase by phase: each colour has its own sky and trail brightness.
  a 3-channel picture    channel by channel; the finder's answers are joined by maximum.
  no stretch, no tiles   the frame is read in its own noise units, whatever its range.

Where it runs (the choice is made once, when the model is loaded):
  NVIDIA (CUDA)          the whole net on the card, in full precision (float32). Half precision is NOT used: on
                         real frames it moved the finder's marks on 3 - 13 % of the marked pixels against the CPU
                         path every result was judged on; float32 agrees with it (0 - 2 px) at the same speed.
  AMD / Intel, Windows   the ONNX twins (SAT_ONNX_FRONT, SAT_ONNX_BODY: the net's two convolution halves) on ONNX
                         Runtime with DirectML, the line sums between them on the CPU (ai5_sat_beams.py). If
                         DirectML fails the same files run on ONNX Runtime's CPU provider.
  Apple's GPU (MPS)      the two halves on MPS, the line sums on the CPU; checked once per session against the CPU
                         (mps_verify) and started again on the CPU if a run fails there (mps_fallback).
                         NOT run on a real Mac where this was written.
  the CPU                PyTorch for the two halves, the line sums as above.

  available()                              is the released model (or, in --ai5debug, a chosen checkpoint) here?
  get_models(use_gpu)                      -> the loaded finder, to hand to the two functions below
  detect_tiles(image, models, ...)         -> [(y0, x0, h, w)]: the fast scan (the finder alone): the cells of a
                                              fixed grid that its lines cross
  remove_image(image, models, ...)         -> (image without the trails, found any[, the clip mask])

detect_tiles and remove_image answer like satellite_engine's AI4 functions of the same names, which hand over to
them when the models are AI5's (satellite_engine.get_satellite_models decides): Cosmic Clarity's Satellite window,
Blink and the Stacking Suite call one interface for both generations.

THE RELEASED MODEL (model set 5.4.0, 2026-12-20) is the FULL-SIZE network, not the finder: get_models loads it
and detect_tiles / remove_image hand the frame to ai5_sat_full.py (one network at the frame's own size answers the
mask itself; no removal step; see that module for what it does and where it runs). With no NVIDIA card its ONNX
twins are three files (SAT_ONNX_FRONT, SAT_ONNX_BODY, SAT_ONNX_REF; beside a debug checkpoint <name>_front.onnx,
_body.onnx, _ref.onnx). The finder and the removal step described above run only for a FINDER checkpoint chosen in
--ai5debug (the finder b2 was rejected on 2026-12-19 and was never released).

numpy and OpenCV at import; torch, numba and ONNX Runtime only when a net is built or run.
"""

from __future__ import annotations

import collections
import math
import os
import sys
import threading
import time

import cv2
import numpy as np

from setiastro.saspro.cosmicclarity_engines import ai5_sat_strip as strip
from setiastro.saspro.cosmicclarity_engines._backend_guard import (EngineCancelled, ai5_device, dml_disabled,
                                                                    is_device_lost_error, disable_dml, mps_empty_cache,
                                                                    mps_fallback, mps_verify, safe_exception_str,
                                                                    tick as _tick)
from setiastro.saspro.runtime_torch import np_to_torch, torch_to_np

SAT_MODEL = "satellite_AI5.pth"                     # the released model (ai5_license)
SAT_ONNX_FRONT = "satellite_AI5_front.onnx"         # its ONNX twins, in the download list's set "onnx"
SAT_ONNX_BODY = "satellite_AI5_body.onnx"
SAT_ONNX_REF = "satellite_AI5_ref.onnx"             # the full-size network's third twin (its three last layers)
SAT_LONG = 1536                                     # the finder's frame: long side at most this (never enlarged)
SAT_A = 2.0                                         # z = asinh((u - median) / (SAT_A sigma))
SAT_TAU = 0.12                                      # the finder's answer above this is trail
BAYER_SPREAD = 0.25                                 # sigma: phase sky levels further apart than this = a mosaic
#                                                     (measured: mono frames 0.000 - 0.03, raw one-shot-colour 4.6)
TILE = 256                                          # the grid detect_tiles answers on (AI4's tile size)
MULT = 16                                           # the net's frame sides are multiples of this
CFG = dict(widths=(16, 32, 64, 128, 192), enc=(0, 2, 3, 4), mid=6, dec=(1, 1, 1, 1), kern=(3, 3, 5, 7, 7), expand=2,
           in_ch=1, in_scale=1.0 / 3.0, line=None)

_NET_LOCK = threading.RLock()        # one frame in the finder at a time: one GPU, one submitter (see satellite_engine)
_CACHE: dict = {}
# The finder's answers of the frames seen lately (only the marked pixels: a few kB a frame). Blink and the Stacking
# Suite SCAN a whole set first and take the trails out afterwards: the removal then finds its frame's answer here and
# the network runs once per frame, not twice.
_ANS_CACHE: "collections.OrderedDict" = collections.OrderedDict()
_ANS_LOCK = threading.Lock()
_ANS_MAX = 4096


# ----------------------------------------------------------------------------- the network
def _trailnet_class(torch):
    """TrailNet: a plain U-shaped network of depthwise blocks, large kernels at the deep levels (none at full size on
    the way down: that level only carries the detail across), a per-pixel norm and PixelShuffle. No pooling over the
    whole picture anywhere: the answer for a crop equals the answer for the frame.
    In:  [B, 1, H, W]  asinh((u - median) / (2 sigma)) of the reduced frame in noise units; H, W multiples of 16
    Out: [B, 1, H, W]  how much of that value is trail light (clamp at 0 for use)
    front / body: the same net in two halves with the line sums between them, for the devices that do those sums on
    the CPU. forward = body(x, line.feats(front(x)))."""
    nn = torch.nn
    F = torch.nn.functional

    class LN(nn.Module):
        """norm over the channels of each pixel (no spatial statistics)"""
        def __init__(self, c):
            super().__init__()
            self.w = nn.Parameter(torch.ones(1, c, 1, 1))
            self.b = nn.Parameter(torch.zeros(1, c, 1, 1))

        def forward(self, x):
            x32 = x.float()
            m = x32.mean(1, keepdim=True)
            v = (x32 - m).pow(2).mean(1, keepdim=True)
            return (((x32 - m) / torch.sqrt(v + 1e-6)).to(x.dtype)) * self.w + self.b

    class Block(nn.Module):
        def __init__(self, c, k, e):
            super().__init__()
            self.dw = nn.Conv2d(c, c, k, padding=k // 2, groups=c)
            self.n = LN(c)
            self.p1 = nn.Conv2d(c, e * c, 1)
            self.act = nn.GELU()
            self.p2 = nn.Conv2d(e * c, c, 1)
            self.g = nn.Parameter(torch.ones(1, c, 1, 1))

        def forward(self, x):
            return x + self.g * self.p2(self.act(self.p1(self.n(self.dw(x)))))

    class Up(nn.Module):
        def __init__(self, ci, co):
            super().__init__()
            self.c = nn.Conv2d(ci, co * 4, 1)
            self.ps = nn.PixelShuffle(2)

        def forward(self, x):
            return self.ps(self.c(x))

    class LineFront(nn.Module):
        """Light added up along straight lines, at every angle, before the network decides.
        e = tanh(a few 3x3 layers on the input), at half size: "a thin line runs through this cell", bounded so a
        bright star counts for at most 1. Then for each of n_ang angles: turn the map, average along the rows over L
        cells (a beam one cell thin), turn it back. Per cell and per length the network is handed the best angle's
        value (less the mean over all angles when rel: zero wherever every direction agrees, as in a clipped core),
        that angle (cos 2a, sin 2a, times the value), and the mean over all angles. A trail at S/N s per cell reads
        about s * sqrt(L) here. No learned weights in the beams themselves."""
        def __init__(self, lc, out_ch):
            super().__init__()
            self.ce, self.n_ang = int(lc.get("ce", 2)), int(lc.get("n_ang", 96))
            self.lens, self.chunk = tuple(int(v) for v in lc.get("lens", (13, 49))), int(lc.get("chunk", 16))
            self.rel = bool(lc.get("rel", False))
            m = int(lc.get("mid", 16))
            self.f = nn.Sequential(nn.Conv2d(1, m, 3, padding=1), nn.GELU(), nn.Conv2d(m, m, 3, padding=1), nn.GELU(),
                                   nn.Conv2d(m, m, 3, padding=1), nn.GELU(), nn.Conv2d(m, self.ce, 2, stride=2))
            self.inj = nn.Conv2d(self.ce * (4 * len(self.lens) + 1), out_ch, 1)
            self.register_buffer("ang", torch.arange(self.n_ang, dtype=torch.float32) * (math.pi / self.n_ang),
                                 persistent=False)

        def _beams(self, src, a, h, w, S):
            """src [1, n, h, w], a [k] angles -> [k, n * len(lens), h, w]: the mean along a line of each length"""
            k = a.shape[0]
            c, s = torch.cos(a), torch.sin(a)
            z = torch.zeros_like(c)
            # turned picture (u, v) <- source: x = c u - s v, y = s u + c v (offsets from the centres)
            tf = torch.stack([torch.stack([c * S / w, -s * S / w, z], 1), torch.stack([s * S / h, c * S / h, z], 1)], 1)
            rot = F.grid_sample(src.expand(k, -1, -1, -1), F.affine_grid(tf, (k, 1, S, S), align_corners=False),
                                mode="bilinear", padding_mode="zeros", align_corners=False)
            pooled = torch.cat([F.avg_pool2d(rot, (1, L), 1, (0, L // 2)) for L in self.lens], 1)
            # and back: u = c x + s y, v = -s x + c y
            tb = torch.stack([torch.stack([c * w / S, s * h / S, z], 1), torch.stack([-s * w / S, c * h / S, z], 1)], 1)
            return F.grid_sample(pooled, F.affine_grid(tb, (k, 1, h, w), align_corners=False),
                                 mode="bilinear", padding_mode="zeros", align_corners=False)

        def beams(self, e):
            """e [B, C, h, w] (float32) -> the best value over the angles, its angle index, the mean over the
            angles; each [B, len(lens) * C, h, w]"""
            B, C, h, w = e.shape
            S = int(math.ceil(math.hypot(h, w))) + 2
            src = e.reshape(1, B * C, h, w)
            mx = ix = sm = None
            for i in range(0, self.n_ang, self.chunk):               # kept up chunk by chunk: the turned maps are large
                b = self._beams(src, self.ang[i:i + self.chunk], h, w, S)
                cmx, cix = b.max(0)
                cs = b.sum(0)
                del b
                if mx is None:
                    mx, ix, sm = cmx, cix + i, cs
                else:
                    up = cmx > mx
                    mx = torch.where(up, cmx, mx)
                    ix = torch.where(up, cix + i, ix)
                    sm = sm + cs
            mean = sm / float(self.n_ang)
            nL = len(self.lens)

            def shp(t):
                return t.reshape(nL, B, C, h, w).permute(1, 0, 2, 3, 4).reshape(B, nL * C, h, w)
            return shp(mx), shp(ix), shp(mean)

        def feats(self, e):
            """what the network is handed: [B, C * (4 * len(lens) + 1), h, w] (line_feats_cpu makes the same)"""
            mx, ix, mean = self.beams(e)
            if self.rel:
                mx = mx - mean                                        # how much more one direction holds than all of them
            a2 = 2.0 * self.ang[ix]
            return torch.cat([mx, mx * torch.cos(a2), mx * torch.sin(a2), mean, e], 1)

        def forward(self, x):
            return self.inj(4.0 * self.feats(torch.tanh(self.f(x).float())))

    class TrailNet(nn.Module):
        def __init__(self, cfg=None):
            super().__init__()
            cfg = dict(CFG, **(cfg or {}))
            self.cfg = cfg
            w, k, e = cfg["widths"], cfg["kern"], cfg["expand"]
            self.stem = nn.Conv2d(cfg["in_ch"], w[0], 3, padding=1)
            self.line = LineFront(cfg["line"], w[1]) if cfg.get("line") else None
            self.enc = nn.ModuleList()
            self.down = nn.ModuleList()
            for i, n in enumerate(cfg["enc"]):
                self.enc.append(nn.Sequential(*[Block(w[i], k[i], e) for _ in range(n)]))
                self.down.append(nn.Conv2d(w[i], w[i + 1], 2, stride=2))
            self.mid = nn.Sequential(*[Block(w[-1], k[-1], e) for _ in range(cfg["mid"])])
            self.mult = MULT
            self.up = nn.ModuleList()
            self.dec = nn.ModuleList()
            for i in reversed(range(len(cfg["enc"]))):
                self.up.append(Up(w[i + 1], w[i]))
                self.dec.append(nn.Sequential(*[Block(w[i], k[i], e) for _ in range(cfg["dec"][i])]))
            self.head = nn.Conv2d(w[0], 1, 3, padding=1)

        def front(self, x):
            """x -> the line evidence e [B, ce, H / 2, W / 2] (float32)"""
            return torch.tanh(self.line.f(x * self.cfg["in_scale"]).float())

        def body(self, x, feats=None):
            """x and the line features (LineFront.feats, or line_feats_cpu) -> the raw trail value"""
            x = self.stem(x * self.cfg["in_scale"])
            skips = []
            for i, (enc, down) in enumerate(zip(self.enc, self.down)):
                if i == 1 and feats is not None:
                    x = x + self.line.inj(4.0 * feats).to(x.dtype)
                x = enc(x)
                skips.append(x)
                x = down(x)
            x = self.mid(x)
            for up, dec in zip(self.up, self.dec):
                x = dec(up(x) + skips.pop())
            return self.head(x)

        def forward(self, x):
            return self.body(x, None if self.line is None else self.line.feats(self.front(x)))

    return TrailNet


def load_net(model, ema, torch, dev):
    """model: "ai5:<released model name>" (unlocked in memory through ai5_license) or the path of a training
    checkpoint. -> (net on dev in eval mode, description)."""
    if str(model).startswith("ai5:"):
        from setiastro.saspro import ai5_license
        ck = ai5_license.load_checkpoint(str(model)[4:], torch)
        tag = (ck.get("ai5") or {}) if isinstance(ck, dict) else {}
        desc = f"AI5 {tag.get('kind', 'satellite')} {tag.get('release', '')} ({tag.get('run', '?')})".replace("  ", " ")
    else:
        ck = torch.load(model, map_location="cpu", weights_only=False)     # a training file of one's own
        desc = (f"{os.path.basename(os.path.dirname(model))}/{os.path.basename(model)}, "
                f"{'EMA' if (ema and 'ema' in ck) else 'raw'}")
    cfg = dict(CFG)
    given = ck.get("cfg") if isinstance(ck.get("cfg"), dict) else {}
    if given.get("attn"):
        raise ValueError("this checkpoint is an attention variant; the engine runs the line finder")
    cfg.update({k: (tuple(v) if isinstance(v, (list, tuple)) else v) for k, v in given.items() if k in CFG})
    if not cfg.get("line"):
        raise ValueError("this checkpoint has no line front end; the engine runs the line finder")
    net = _trailnet_class(torch)(cfg)
    net.load_state_dict(ck["ema"] if (ema and "ema" in ck) else ck["net"])
    return net.to(dev).eval(), desc


# ----------------------------------------------------------------------------- is it here?
def dev_checkpoint() -> str:
    """--ai5debug only: a training checkpoint to run in place of the released model (the AI5 Debug menu's
    "AI5 Satellite checkpoint..." sets SASPRO_AI5_SAT_CKPT). Empty outside that mode or when the file is gone."""
    if os.environ.get("SASPRO_AI5DEBUG", "") != "1":
        return ""
    p = os.environ.get("SASPRO_AI5_SAT_CKPT", "").strip()
    return p if p and os.path.isfile(p) else ""


def model_ref() -> str:
    """What load_net is given: the debug checkpoint when one is set, else the released model."""
    return dev_checkpoint() or ("ai5:" + SAT_MODEL)


RELEASED = True     # 2026-12-20 (Frank: "i think satellite is ready"): the full-size network (u4, step 3000) is
#                     the released Cosmic Clarity 5 satellite model, in model set 5.4.0. From 2026-12-19 until then
#                     this was False (the finder b2 was rejected: the model had to outperform AI4's first). While it
#                     is False no tool offers the model and nothing runs it, whatever files are on the computer:
#                     only --ai5debug with a checkpoint chosen in the AI5 Debug menu does.


def available() -> bool:
    """Does this user have the AI5 satellite model? A saved Cosmic Clarity 5 licence and the model's file at its
    full size (it arrives with a model update: an older download does not hold it). Never before the model is
    released (RELEASED), a debug checkpoint aside."""
    if dev_checkpoint():
        return True
    if not RELEASED:
        return False
    try:
        from setiastro.saspro import ai5_license
        return ai5_license.load_licence() is not None and bool(ai5_license.has_model(SAT_MODEL))
    except Exception:
        return False


def _onnx_files(ref: str):
    """The ONNX twins of this model when this computer can use them, else None. Windows only (where the ONNX
    path was tested). The released model: its three files of the download list (the full-size network's). A debug
    checkpoint: <name>_front.onnx and <name>_body.onnx beside it, and <name>_ref.onnx for the full-size network."""
    if sys.platform != "win32":
        return None
    try:
        from setiastro.saspro.cosmicclarity_engines import ai5_onnx
        if ai5_onnx._off() or ai5_onnx._ort() is None:
            return None
        if ref.startswith("ai5:"):
            from setiastro.saspro import ai5_license
            trio = (SAT_ONNX_FRONT, SAT_ONNX_BODY, SAT_ONNX_REF)
            return trio if all(ai5_license.has_model(n) for n in trio) else None
        stem = os.path.splitext(ref)[0]
        pair = (stem + "_front.onnx", stem + "_body.onnx")
        if not all(os.path.isfile(p) for p in pair):
            return None
        third = stem + "_ref.onnx"                       # the full-size network has three twins (ai5_sat_full)
        return pair + ((third,) if os.path.isfile(third) else ())
    except Exception:
        return None


class _OrtPart:
    """One half of the finder as an ONNX Runtime session: DirectML, or ONNX Runtime's CPU provider when DirectML is
    not there or fails during a run (the session options are ai5_onnx.OrtNet's: see there for the reasons)."""

    def __init__(self, name, status_cb=print):
        from setiastro.saspro.cosmicclarity_engines import ai5_onnx
        self._ao = ai5_onnx
        self.name = str(name)
        self._status = status_cb
        self.fell_back = ""
        ort = ai5_onnx._ort()
        if ort is None:
            raise RuntimeError("ONNX Runtime is not installed")
        self._ort = ort
        self._sess = None
        if ai5_onnx.DML in ort.get_available_providers() and not dml_disabled() and not ai5_onnx._cuda_hidden():
            try:
                self._sess = self._make(True)
            except Exception as e:                       # no DirectX 12 card, a driver that refuses, ...
                self._note_failure(e)
        if self._sess is None:
            self._sess = self._make(False)
        self.meta = dict(self._sess.get_modelmeta().custom_metadata_map or {})

    def _make(self, dml: bool):
        ao, ort = self._ao, self._ort
        so = ort.SessionOptions()
        so.log_severity_level = 3
        so.enable_mem_pattern = False                    # DirectML needs both of these
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        if dml:
            if os.environ.get("SASPRO_AI5_DML_FUSION", "").strip().lower() not in ("1", "true", "yes", "on"):
                so.add_session_config_entry("ep.dml.disable_graph_fusion", "1")
            providers = [(ao.DML, {"performance_preference": "high_performance", "device_filter": "gpu"}), ao.CPU]
        else:
            providers = [ao.CPU]
        if os.path.isfile(self.name):                    # a debug checkpoint's own export
            with open(self.name, "rb") as f:
                blob = f.read()
        else:
            from setiastro.saspro import ai5_license
            blob = ai5_license.open_model(self.name).getvalue()
        try:
            sess = ort.InferenceSession(blob, sess_options=so, providers=providers)
        finally:
            del blob
        on_dml = ao.DML in sess.get_providers()
        if dml and not on_dml:
            raise RuntimeError("ONNX Runtime did not take the DirectML provider")
        self.backend = "DIRECTML" if on_dml else "CPU (ONNX Runtime)"
        return sess

    def _note_failure(self, err):
        txt = safe_exception_str(err).strip()
        why = txt.splitlines()[0][:160] if txt else type(err).__name__
        self.fell_back = why
        if is_device_lost_error(err):                    # the card was reset: DirectML is gone for this session
            disable_dml("The graphics card stopped answering during Cosmic Clarity 5.", self._status)
        try:
            self._status(f"Cosmic Clarity 5: DirectML could not run {os.path.basename(self.name)} ({why}). "
                         f"Carrying on with the CPU.")
        except Exception:
            pass

    def run(self, feed):
        try:
            return self._sess.run(None, feed)
        except Exception as e:
            if not self.backend.startswith("DIRECTML"):
                raise
            self._note_failure(e)
            self._sess = None
            self._sess = self._make(False)
            return self._sess.run(None, feed)


def _cpu_beams() -> str:
    """"cpu": the line sums from ai5_sat_beams (numba); "torch": PyTorch's own, when numba is not there or the
    support switch SASPRO_AI5_SAT_BEAMS=torch asks for them."""
    if os.environ.get("SASPRO_AI5_SAT_BEAMS", "").strip().lower() == "torch":
        return "torch"
    try:
        from setiastro.saspro.cosmicclarity_engines import ai5_sat_beams
        return "cpu" if ai5_sat_beams is not None else "torch"
    except Exception:
        return "torch"


def _stamp(ref: str):
    try:
        return None if ref.startswith("ai5:") else os.path.getmtime(ref)
    except OSError:
        return None


def prepare_removal(status_cb=None) -> None:
    """The removal step's compiled routines (ai5_sat_kern), loaded. numba compiles them the first time on a computer,
    about 20 seconds, and reads them from its disk cache after that. Done at model loading, which every tool shows
    as a stage, so that the wait has a name and the first frame does not carry it. Without numba the removal step
    runs its numpy form: the same pixels, on one core."""
    if strip._KERN is not None and _PREP is not None:
        return
    if status_cb is not None:
        try:
            status_cb("Cosmic Clarity 5: preparing the trail removal step (compiled once per computer: "
                      "about 20 seconds the first time)...")
        except Exception:
            pass
    strip._kern()
    _prep()                                              # ... and the finder's compiled pre-processing


def get_models(use_gpu: bool = True, status_cb=print, model=None, beams=None):
    """The model, loaded once per model and device -> a dict for detect_tiles / remove_image (it carries "ai5":
    True, which is how satellite_engine tells it from AI4's models). model: "ai5:<name>" or a checkpoint path;
    default the released model (or the --ai5debug checkpoint). beams: "torch" / "cpu" to choose where the line
    sums are made (tests); default: on the card with CUDA, else on the CPU with ai5_sat_beams."""
    def say(msg):
        try:
            status_cb(msg)
        except Exception:
            pass

    prepare_removal(status_cb)                           # outside the lock: it can take 20 s the first time
    with _NET_LOCK:
        from setiastro.saspro.runtime_torch import import_torch
        torch = import_torch(prefer_cuda=bool(use_gpu), prefer_xpu=False, prefer_dml=False, status_cb=status_cb)
        dev = ai5_device(torch, use_gpu)                 # CUDA, Apple's GPU (MPS) or the CPU
        ref = str(model or model_ref())
        onnx = _onnx_files(ref) if (use_gpu and dev.type == "cpu") else None
        key = (ref, _stamp(ref), "onnx" if onnx else dev.type, beams, bool(use_gpu))
        b = _CACHE.get(key)
        if b is not None:
            return b
        b = None
        if onnx:
            try:
                front, body = _OrtPart(onnx[0], status_cb), _OrtPart(onnx[1], status_cb)
                m = front.meta
                line = dict(n_ang=int(m.get("ai5_sat_n_ang") or 96), rel=(m.get("ai5_sat_rel", "1") == "1"),
                            lens=tuple(int(v) for v in (m.get("ai5_sat_lens") or "13,49,145").split(",")))
                step = m.get("ai5_step") or ""
                desc = (f"AI5 satellite {m.get('ai5_release', '')}".strip() + (f", step {step}" if step else "") + ", ONNX")
                if m.get("ai5_sat_net") == "full":       # the full-size network's twins (ai5_sat_full)
                    if len(onnx) < 3:
                        raise RuntimeError("the full-size network's third ONNX file (_ref.onnx) is not there")
                    b = dict(kind="full", net=None, line=line, beams="cpu", mult=int(m.get("ai5_sat_mult") or 64),
                             ort=dict(front=front, body=body, ref=_OrtPart(onnx[2], status_cb)),
                             desc=f"AI5 satellite {m.get('ai5_release', '')}".strip()
                                  + f" ({m.get('ai5_run', '') or '?'}" + (f", step {step}" if step else "")
                                  + "), ONNX")
                else:
                    b = dict(kind="onnx", front=front, body=body, line=line, desc=desc, beams="cpu")
            except Exception as e:
                say(f"Cosmic Clarity 5: the ONNX satellite model could not be used ({type(e).__name__}: "
                    f"{safe_exception_str(e)[:200]}). Running on the CPU.")
        at = dev
        if b is None:
            # The full-size network (ai5_sat_full: that module runs the frame): the released model is one, and so
            # is a training checkpoint of it chosen in --ai5debug. A finder checkpoint (--ai5debug) goes on below.
            from setiastro.saspro.cosmicclarity_engines import ai5_sat_full
            got = ai5_sat_full.load(ref, torch, dev)
            if got is not None:
                net, desc, at = got
                b = dict(kind="full", net=net, line=dict(net.cfg["line"]), desc=desc,
                         beams=beams or ("torch" if at.type == "cuda" else _cpu_beams()))
        if b is None:
            try:
                net, desc = load_net(ref, True, torch, dev)
            except Exception:
                if dev.type != "mps":
                    raise
                # Apple's GPU would not take the net: it stays on the CPU here, and the first run tries the move
                # again inside its fence (_ready under mps_fallback), where a failure turns MPS off for the session
                at = torch.device("cpu")
                net, desc = load_net(ref, True, torch, at)
            b = dict(kind="torch", net=net, line=dict(net.cfg["line"]), desc=desc,
                     beams=beams or ("torch" if dev.type == "cuda" else _cpu_beams()))
        b.update(ai5=True, torch=torch, device=at, use_gpu=bool(use_gpu),
                 is_onnx=(b["kind"] == "onnx" or bool(b.get("ort"))), key=key)
        _CACHE[key] = b
        say(f"Cosmic Clarity 5 satellite model: {b['desc']}, {backend_label(b)}.")
        return b


def backend_label(b) -> str:
    """What the finder runs on, for a status line: CUDA, MPS, CPU, DIRECTML, CPU (ONNX Runtime)."""
    if b.get("kind") == "onnx" or b.get("ort"):
        f = b["front"] if b.get("kind") == "onnx" else b["ort"]["front"]
        return f.backend + (", after DirectML failed" if (f.fell_back and not f.backend.startswith("DIRECTML")) else "")
    return str(getattr(b.get("device"), "type", "cpu")).upper()


def _ready(b) -> None:
    """The net on the device this run may use: Apple's GPU can be turned off during a session (mps_fallback, or
    another Cosmic Clarity 5 tool), and a run that failed on the card stays on the CPU."""
    if b.get("kind") not in ("torch", "full") or b.get("ort") or b.get("pin_cpu"):
        return
    dev = ai5_device(b["torch"], b["use_gpu"])
    with _NET_LOCK:
        if dev.type != b["device"].type:
            b["net"].to(dev)
            b["device"] = dev
            if dev.type != "cuda" and b["beams"] == "torch" and b["key"][3] is None:
                b["beams"] = _cpu_beams()


# ----------------------------------------------------------------------------- the finder on a frame
def line_feats_cpu(e, line):
    """e [C, h, w] (the front half's output) -> what LineFront.feats hands the network, [C * (4 nL + 1), h, w],
    with the line sums made on the CPU (ai5_sat_beams)."""
    from setiastro.saspro.cosmicclarity_engines import ai5_sat_beams
    n_ang = int(line.get("n_ang", 96))
    e = np.ascontiguousarray(e, np.float32)
    mx, ix, mean = ai5_sat_beams.beams(e, n_ang, tuple(int(v) for v in line.get("lens", (13, 49))))
    if line.get("rel"):
        mx = mx - mean
    ang = np.arange(n_ang, dtype=np.float32) * np.float32(math.pi / n_ang)
    a2 = 2.0 * ang[ix]
    return np.ascontiguousarray(np.concatenate([mx, mx * np.cos(a2), mx * np.sin(a2), mean, e], 0), np.float32)


def _mps_check(b, t) -> None:
    """Once per session: a corner of the frame through both halves on Apple's GPU and on the CPU (mps_verify raises
    when they differ, and the run is then started again on the CPU by mps_fallback)."""
    if b.get("mps_ok"):
        return
    torch, net = b["torch"], b["net"]

    class Front(torch.nn.Module):
        def __init__(self, n):
            super().__init__()
            self.n = n

        def forward(self, x):
            return self.n.front(x)

    class Body(torch.nn.Module):
        def __init__(self, n):
            super().__init__()
            self.n = n

        def forward(self, x, f):
            return self.n.body(x, f)

    x = t[..., :256, :256]
    mps_verify(torch, Front(net), (x,), ("satellite", "front"))
    f = np_to_torch(line_feats_cpu(np.array(torch_to_np(net.front(x)[0].float()), np.float32), b["line"]),
                    torch=torch)[None].to(x.device)
    mps_verify(torch, Body(net), (x, f), ("satellite", "body"))
    b["mps_ok"] = True


def _answer_torch(b, zp):
    torch, net, dev = b["torch"], b["net"], b["device"]
    try:
        with torch.no_grad():
            t = np_to_torch(zp, torch=torch)[None, None].to(dev)             # DLPack: see runtime_torch
            if b["beams"] == "torch":
                y = net(t)                               # float32 on every device: see "Where it runs" above
            else:
                if dev.type == "mps":
                    _mps_check(b, t)
                e = np.array(torch_to_np(net.front(t)[0].float()), np.float32)
                f = np_to_torch(line_feats_cpu(e, b["line"]), torch=torch)[None].to(dev)
                y = net.body(t, f)
            return np.array(torch_to_np(y.float()[0, 0]), np.float32)
    except EngineCancelled:
        raise
    except Exception as e:
        if dev.type != "cuda":
            raise                                        # Apple's GPU: mps_fallback starts the run again on the CPU
        # the card could not run it (its memory is taken by something else, a driver error): this model stays on
        # the CPU until SASpro is restarted
        print(f"Cosmic Clarity 5 satellite: the run failed on the graphics card ({safe_exception_str(e)[:200]}). "
              f"Carrying on with the CPU.")
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass
        net.to("cpu")
        b["device"] = torch.device("cpu")
        b["pin_cpu"] = True
        if b["key"][3] is None:
            b["beams"] = _cpu_beams()
        return _answer_torch(b, zp)


def _answer_onnx(b, zp):
    x = np.ascontiguousarray(zp[None, None], np.float32)
    e = b["front"].run({"z": x})[0]
    f = line_feats_cpu(e[0], b["line"])
    y = b["body"].run({"z": x, "feats": f[None]})[0]
    return np.array(y[0, 0], np.float32)


def _answer(b, z):
    """z [H, W]: the reduced frame, asinh of its noise units -> the finder's answer [H, W], zero or more"""
    H, W = z.shape
    ph, pw = (-H) % MULT, (-W) % MULT
    zp = np.pad(z, ((0, ph), (0, pw)), mode="reflect") if (ph or pw) else z
    zp = np.ascontiguousarray(zp, np.float32)
    with _NET_LOCK:
        y = _answer_onnx(b, zp) if b["kind"] == "onnx" else _answer_torch(b, zp)
    return np.maximum(y[:H, :W], 0.0)


def _stats(u, ok=None):
    s = u[::3, ::3]
    if ok is not None:
        k = ok[::3, ::3]
        s = s[k] if int(k.sum()) >= 200 else s
    s = s.ravel()
    med = float(np.median(s))
    return med, max(1.4826 * float(np.median(np.abs(s - med))), 1e-7)


def phase_units(p, ok=None):
    """noise units per 2x2 phase (statistics over the data only; a no-data pixel keeps its own value, in those
    units): a raw Bayer mosaic then looks like a mono frame, and on a mono frame nothing changes"""
    out = np.empty(p.shape, np.float32)
    for dy in (0, 1):
        for dx in (0, 1):
            q = p[dy::2, dx::2]
            m, s = _stats(q, None if ok is None else ok[dy::2, dx::2])
            out[dy::2, dx::2] = (q - m) / s
    return out


def _area_long(u):
    """a halved frame area-reduced so that its long side is at most SAT_LONG -> (reduced, full-size px per px)"""
    H, W = u.shape
    r = max(1.0, max(H, W) / float(SAT_LONG))
    if r > 1.0:
        u = cv2.resize(u, (int(round(W / r)), int(round(H / r))), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(u, np.float32), 2.0 * r


def reduce_long(u):
    """2x2 cells first (every output pixel then holds each Bayer phase equally: reducing a mosaic by a non-whole
    factor in one go leaves a moire of dots wherever the phases differ, e.g. in a saturated core), then area-reduce
    so the long side is at most SAT_LONG. Returns (reduced, full-size px per reduced px)."""
    H2, W2 = (u.shape[0] // 2) * 2, (u.shape[1] // 2) * 2
    u = u[:H2, :W2].reshape(H2 // 2, 2, W2 // 2, 2).mean(axis=(1, 3))
    return _area_long(u)


def _units_reduced_np(p):
    """One 2-D plane -> (the plane in noise units on the finder's reduced frame, full-size px per reduced px, the
    share of data in each reduced pixel or None when every pixel holds data). The numpy form: the reference, and
    what runs without numba."""
    p = np.ascontiguousarray(p, np.float32)
    ok = (p != 0) & np.isfinite(p)
    if ok.all():
        ok = okr = None
    else:
        p = np.where(np.isfinite(p), p, 0.0).astype(np.float32)
        okr, _ = reduce_long(ok.astype(np.float32))              # share of data in each reduced pixel
    u, r = reduce_long(phase_units(p, ok))
    return u, r, okr


_PREP = None       # the compiled pre-processing (ai5_sat_kern): None = not tried yet, False = not there, else the module


def _prep():
    """The compiled pre-processing routines, ready to call, or False (no numba, or the numpy form was asked for)."""
    global _PREP
    if _PREP is None:
        k = strip._kern()
        if k:
            try:
                z = np.ones((4, 4, 1), np.float32); o = np.ones((2, 2), np.float32); h = np.zeros((2, 2), np.float32)
                k.all_data(z, 0, 0, 4); k.units_half(z, 0, o, o, h, 0, 2); k.ok_half(z, 0, h, 0, 2)
            except Exception:
                k = False
        _PREP = k or False
    return _PREP


def _row_blocks(n: int):
    """[(first, end)]: n rows in blocks, a few per thread"""
    step = max(64, -(-n // 64))
    return [(i, min(n, i + step)) for i in range(0, n, step)]


def _units_reduced(x3, c: int):
    """_units_reduced_np for plane c of x3 (H, W, C; float32, contiguous), through the compiled routines: one pass
    over the plane instead of a dozen whole-frame arrays, on the removal step's threads. The same numbers, bit for
    bit: the statistics are numpy's own on the same sample (every third pixel of each 2x2 phase), the rest is
    ai5_sat_kern's."""
    k = _prep()
    if not k:
        return _units_reduced_np(x3[..., c])
    H, W = x3.shape[:2]
    all_ok = all(strip._each(lambda j: k.all_data(x3, c, j[0], j[1]), _row_blocks(H)))
    M = np.empty((2, 2), np.float32); S = np.empty((2, 2), np.float32)
    for dy in (0, 1):
        for dx in (0, 1):
            s = x3[dy::6, dx::6, c]                              # = phase (dy, dx), every third pixel: _stats' sample
            if not all_ok:
                fin = np.isfinite(s)
                kk = (s != 0) & fin
                s = np.where(fin, s, 0.0).astype(np.float32)
                s = s[kk] if int(kk.sum()) >= 200 else s
            s = s.ravel()
            med = float(np.median(s))
            M[dy, dx] = med
            S[dy, dx] = max(1.4826 * float(np.median(np.abs(s - med))), 1e-7)
    Hh, Wh = H // 2, W // 2
    uh = np.empty((Hh, Wh), np.float32)
    strip._each(lambda j: k.units_half(x3, c, M, S, uh, j[0], j[1]), _row_blocks(Hh))
    okr = None
    if not all_ok:
        okh = np.empty((Hh, Wh), np.float32)
        strip._each(lambda j: k.ok_half(x3, c, okh, j[0], j[1]), _row_blocks(Hh))
        okr, _ = _area_long(okh)                                 # share of data in each reduced pixel
    u, r = _area_long(uh)
    return u, r, okr


def _find_plane(b, x3, c: int = 0):
    """plane c of x3 (H, W, C) -> (the answer on its reduced frame, full-size px per reduced px)"""
    u, r, okr = _units_reduced(x3, c)
    if min(u.shape) < 2 * MULT:                                  # too small a picture to hold a trail
        return np.zeros(u.shape, np.float32), r
    m, s = _stats(u, None if okr is None else okr > 0.999)
    y = _answer(b, np.arcsinh((u - m) / (SAT_A * s)).astype(np.float32))
    if okr is not None:                                          # nothing is a trail where there is no data
        y = y * (cv2.erode((okr > 0.5).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
    return y, r


def find(b, x, cancelled=None):
    """x: (H, W) mono or raw mosaic, or (H, W, 3) -> the finder's answer on the reduced frame (float32, zero or
    more; a 3-channel picture's answers joined by maximum). Kept to half precision, the form it was tested in."""
    x3 = np.ascontiguousarray(x if x.ndim == 3 else x[..., None], np.float32)
    ans = None
    for c in range(x3.shape[2]):
        if cancelled is not None and cancelled():
            raise EngineCancelled("Cancelled.")
        y, _r = _find_plane(b, x3, c)
        ans = y if ans is None else np.maximum(ans, y)
    return ans.astype(np.float16).astype(np.float32)


# ----------------------------------------------------------------------------- the removal step on a frame
def looks_bayer(p) -> bool:
    """A 2-D frame: is it a raw colour mosaic? Its four pixel phases then have their own sky levels (measured: a raw
    one-shot-colour sub 4.6 sigma apart, mono subs and masters 0.000 - 0.03). A mono frame read as a mosaic only
    loses a little reach on the faintest trails; a mosaic read as mono would be measured wrongly, so the bar is low."""
    if p.ndim != 2 or min(p.shape) < 64:
        return False
    med, sig = [], []
    for py in (0, 1):
        for px in (0, 1):
            s = p[py::2, px::2][::5, ::5]
            s = s[(s != 0) & np.isfinite(s)]
            if s.size < 500:
                return False
            m = float(np.median(s))
            med.append(m)
            sig.append(max(1.4826 * float(np.median(np.abs(s - m))), 1e-12))
    return (max(med) - min(med)) > BAYER_SPREAD * float(np.mean(sig))


def _quiet(_msg):
    pass


def take_out(x, ans, bayer=None, say=None, tick=None):
    """The removal step (ai5_sat_strip.run) on a frame and the finder's answer for it.
    -> dict(out: the frame without the trails, model: the light taken out (None when nothing was), mask: where a
    removed trail was brighter than 3 sigma (None when nothing was), trails, spikes: lines left alone as diffraction
    spikes, bayer: read as a mosaic, seconds)"""
    color = x.ndim == 3
    if bayer is None:
        bayer = (not color) and looks_bayer(x)
    bayer = bool(bayer) and not color
    if int((ans > SAT_TAU).sum()) < 18:                           # no line comes out of fewer marked pixels
        return dict(out=x, model=None, mask=None, trails=[], spikes=[], bayer=bayer, seconds=0.0)
    out, model, trails, spikes, dt, _bands, rest = strip.run(x, ans, bayer=bayer, tau=SAT_TAU,
                                                              say=(say or (print if strip.DEBUG else _quiet)),
                                                              tick=tick, stats=False)
    if not trails:
        return dict(out=x, model=None, mask=None, trails=[], spikes=spikes, bayer=bayer, seconds=dt)
    return dict(out=out, model=model, mask=strip.clip_mask(x.shape[:2], rest[6]), trails=trails, spikes=spikes,
                bayer=bayer, seconds=dt)


def tiles_of(touched, chunk: int = TILE):
    """The cells of a fixed, non-overlapping chunk grid that hold removed trail light -> [(y0, x0, h, w)] in image
    coordinates (the grid satellite_engine's fixed-pattern map counts on)."""
    H, W = touched.shape[:2]
    chunk = max(16, int(chunk))
    ys, xs = np.nonzero(touched)
    if ys.size == 0:
        return []
    ncol = W // chunk + 1
    cells, counts = np.unique((ys // chunk).astype(np.int64) * ncol + (xs // chunk), return_counts=True)
    out = []
    for c, n in zip(cells.tolist(), counts.tolist()):
        if n < 4:
            continue
        y0, x0 = (c // ncol) * chunk, (c % ncol) * chunk
        out.append((int(y0), int(x0), int(min(chunk, H - y0)), int(min(chunk, W - x0))))
    return out


def _touched(model):
    return (model != 0) if model.ndim == 2 else (model != 0).any(axis=2)


def _fingerprint(models, x):
    """which frame is this? (its shape and a sum over 4,096 pixels spread across it; with the model it was read by)"""
    f = x.reshape(-1)
    # NaN and infinities count as 0.0, as _as_frame makes them: the scan reads a frame as it is, the removal reads
    # its cleaned copy, and both must name the frame alike (and a NaN in a key never equals itself)
    s = np.nan_to_num(f[::max(1, f.size // 4096)].astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    return (models.get("key", (None, None))[:2], x.shape, float(s.sum()), float(s[:97] @ np.arange(1.0, s[:97].size + 1.0)))


def answer_for(models, x, cancelled=None):
    """The finder's answer for a frame: from the answers kept of the frames seen lately, else from the network."""
    key = _fingerprint(models, x)
    with _ANS_LOCK:
        hit = _ANS_CACHE.get(key)
        if hit is not None:
            _ANS_CACHE.move_to_end(key)
    if hit is not None:
        shape, idx, val = hit
        ans = np.zeros(shape, np.float32)
        ans.reshape(-1)[idx] = val
        return ans
    ans = find(models, x, cancelled)
    idx = np.flatnonzero(ans > SAT_TAU).astype(np.int32)          # the removal step reads nothing below the bar
    with _ANS_LOCK:
        _ANS_CACHE[key] = (ans.shape, idx, ans.reshape(-1)[idx].copy())
        while len(_ANS_CACHE) > _ANS_MAX:
            _ANS_CACHE.popitem(last=False)
    return ans


def band_tiles(ans, shape, chunk: int = TILE):
    """The cells of the chunk grid that the finder's lines cross, each line followed across the whole frame (a
    satellite crosses the frame, and the removal step follows its line the same way) -> [(y0, x0, h, w)].
    No line (fewer than 18 marked pixels, or a patch that is no line) -> []."""
    H, W = int(shape[0]), int(shape[1])
    chunk = max(16, int(chunk))
    if int((ans > SAT_TAU).sum()) < 18:
        return []
    bands, _patch = strip.lines_from_answer(ans, SAT_TAU)
    if not bands:
        return []
    R = 0.5 * (H / ans.shape[0] + W / ans.shape[1])
    ncol = W // chunk + 1
    cells = []
    for b in bands:
        c = (np.asarray(b["c"], np.float64) + 0.5) * R - 0.5
        d = np.asarray(b["d"], np.float64)
        lo, hi = strip.frame_span((H, W), c, d)
        if not (math.isfinite(lo) and math.isfinite(hi)) or hi <= lo:
            continue
        half = float(b["hw"]) * R + 8.0
        u = np.arange(lo, hi + chunk / 4.0, chunk / 4.0)
        for off in (-half, 0.0, half):
            px = c[0] + d[0] * u - d[1] * off
            py = c[1] + d[1] * u + d[0] * off
            ok = (px >= 0) & (px <= W - 1) & (py >= 0) & (py <= H - 1)
            cells.append((py[ok] // chunk).astype(np.int64) * ncol + (px[ok] // chunk).astype(np.int64))
    if not cells:
        return []
    out = []
    for cidx in np.unique(np.concatenate(cells)).tolist():
        y0, x0 = (cidx // ncol) * chunk, (cidx % ncol) * chunk
        out.append((int(y0), int(x0), int(min(chunk, H - y0)), int(min(chunk, W - x0))))
    return out


def _as_frame(image):
    """-> (float32 (H, W) or (H, W, 3), a new array; NaN and infinities are no data, was it mono-like)"""
    a = np.asarray(image)
    mono = a.ndim == 2 or (a.ndim == 3 and a.shape[2] == 1)
    if a.ndim == 3 and a.shape[2] == 1:
        a = a[..., 0]
    elif a.ndim == 3 and a.shape[2] > 3:
        a = a[..., :3]
    if a.ndim not in (2, 3) or (a.ndim == 3 and a.shape[2] != 3):
        raise ValueError(f"Unsupported image shape: {np.asarray(image).shape}")
    x = np.nan_to_num(a.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    return np.ascontiguousarray(x), mono


def _as_scan_frame(image):
    """_as_frame for the scan, which only reads: a float32, contiguous frame is used as it is (no copy; the finder
    takes NaN and infinities as no data by itself), anything else is converted once."""
    a = np.asarray(image)
    if a.ndim == 3 and a.shape[2] == 1:
        a = a[..., 0]
    elif a.ndim == 3 and a.shape[2] > 3:
        a = a[..., :3]
    if a.ndim not in (2, 3) or (a.ndim == 3 and a.shape[2] != 3):
        raise ValueError(f"Unsupported image shape: {np.asarray(image).shape}")
    return np.ascontiguousarray(a, np.float32)


def _summary(res, b, seconds, frac):
    n, k = len(res["trails"]), len(res["spikes"])
    what = (f"{n} trail(s) taken out, {100.0 * frac:.3f} % of the frame touched" if n else "no trail found")
    return ("AI5 satellite: " + what
            + (f"; {k} diffraction spike(s) left alone" if k else "")
            + ("; read as a raw colour mosaic" if res["bayer"] else "")
            + f" | {backend_label(b)}, {seconds:.1f} s")


@mps_fallback
def detect_tiles(image, models, *, chunk_size: int = TILE, stop_after=None, bayer=None, status_cb=None,
                 cancelled=None):
    """The fast scan: which cells of the chunk_size grid do the finder's lines cross? The finder alone (one pass of
    a small network over the reduced frame): nothing is fitted or taken out here, so a scan costs a fraction of a
    removal. A line needs 18 marked pixels in a row-like shape; each line is followed across the whole frame.
    -> [(y0, x0, h, w)] in image coordinates, empty for a clean frame. The answer is kept (answer_for), so a
    removal of the same frame afterwards does not run the network again.
    stop_after: at most this many tiles (a yes / no caller passes 1)."""
    if models.get("kind") == "full":                     # the full-size network: the released model
        from setiastro.saspro.cosmicclarity_engines import ai5_sat_full
        return ai5_sat_full.detect_tiles(image, models, chunk_size=chunk_size, stop_after=stop_after,
                                         cancelled=cancelled)
    x = _as_scan_frame(image)
    _ready(models)
    tiles = band_tiles(answer_for(models, x, cancelled), x.shape[:2], chunk_size)
    return tiles[:max(1, int(stop_after))] if stop_after else tiles


@mps_fallback
def remove_image(image, models, *, clip_trail: bool = True, return_mask: bool = False, veto_mask=None,
                 veto_frac: float = 0.7, detect_tiles=None, progress_cb=None, status_cb=None, bayer=None,
                 cancelled=None):
    """The trails of one frame taken out. image: (H, W), (H, W, 1) or (H, W, 3), any range, linear or stretched.

    clip_trail      where a removed trail was brighter than 3 sigma the result is set to 0.0 (no data: a stacker
                    leaves those pixels out). The trail's faint wings are subtracted either way.
    veto_mask       bool (H, W), the fixed-pattern map of a whole set (satellite_engine.ArtifactMapBuilder): when
                    every tile this frame's trails cross lies on it, the frame is left as it is. As AI4's.
    detect_tiles    [(y0, x0, h, w)] from a scan (detect_tiles above, less the tiles the fixed-pattern map threw
                    out). The scan's tiles that are MISSING from this list were thrown out by the caller: nothing is
                    changed inside those. (A trail is followed across the frame, also past the scan's tiles.)
    -> (result: float32, (H, W, 1) for a mono-like image and (H, W, 3) for colour, as AI4's; found any;
        with return_mask the clip mask as bool (H, W))"""
    if models.get("kind") == "full":                     # the full-size network: the released model
        from setiastro.saspro.cosmicclarity_engines import ai5_sat_full
        return ai5_sat_full.remove_image(image, models, clip_trail=clip_trail, return_mask=return_mask,
                                         veto_mask=veto_mask, veto_frac=veto_frac, detect_tiles=detect_tiles,
                                         progress_cb=progress_cb, status_cb=status_cb, cancelled=cancelled)

    def tick(i):
        _tick(progress_cb, i, 100)               # a callback that returns False cancels (EngineCancelled)

    def step(i, total):                          # from inside the removal step, before every search for a line
        if cancelled is not None and cancelled():
            raise EngineCancelled("Cancelled.")
        tick(10 + int(85.0 * i / max(1, total)))

    t0 = time.time()
    x, mono = _as_frame(image)
    H, W = x.shape[:2]
    _ready(models)
    tick(0)
    ans = answer_for(models, x, cancelled)
    tick(10)
    if cancelled is not None and cancelled():
        raise EngineCancelled("Cancelled.")
    res = take_out(x, ans, bayer, tick=step)
    tick(95)
    out, mask, detected, frac = res["out"], np.zeros((H, W), bool), bool(res["trails"]), 0.0
    if detected:
        touched, mask = _touched(res["model"]), res["mask"]
        keep = None
        if detect_tiles:
            given = set((int(y0), int(x0)) for (y0, x0, _h, _w) in detect_tiles)
            chunk = max([TILE] + [int(v) for (_y, _x, h, w) in detect_tiles for v in (h, w)]) if len(given) else TILE
            thrown = [t for t in band_tiles(ans, (H, W), chunk) if (t[0], t[1]) not in given]
            if thrown:
                keep = np.ones((H, W), bool)
                for (y0, x0, h, w) in thrown:
                    keep[y0:y0 + h, x0:x0 + w] = False
        elif veto_mask is not None and np.asarray(veto_mask).shape[:2] == (H, W):
            vm = np.asarray(veto_mask, bool)
            tl = tiles_of(touched, TILE)
            if tl and all(float(vm[y0:y0 + h, x0:x0 + w].mean()) >= float(veto_frac) for (y0, x0, h, w) in tl):
                keep = np.zeros((H, W), bool)             # every trail sits on fixed-pattern structure: a clean frame
        if keep is not None:
            out = np.where(keep if out.ndim == 2 else keep[..., None], out, x)
            mask, touched = mask & keep, touched & keep
            detected = bool(touched.any())
        frac = float(touched.mean())
        if clip_trail and mask.any():
            out[mask] = 0.0
    out = np.ascontiguousarray(out, np.float32)
    if mono:
        out = out.reshape(H, W, 1)
    mps_empty_cache(models["torch"], models["device"])
    if status_cb is not None:
        try:
            status_cb(_summary(dict(res, trails=res["trails"] if detected else []), models, time.time() - t0, frac))
        except Exception:
            pass
    tick(100)
    return (out, detected, mask) if return_mask else (out, detected)
