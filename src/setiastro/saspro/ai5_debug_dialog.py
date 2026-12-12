# src/setiastro/saspro/ai5_debug_dialog.py
# SetiAstro Suite Pro  ·  Franklin Marek  ·  www.setiastro.com
"""
The --ai5debug dialogs (see ai5_debug.py): run an AI5 training checkpoint on
the active view, the way the training evaluations run it.

  AI5 Sharpen     AI5Net = the AI4 Sharpen stellar body + FiLM on the three
                  controls (star amount, nebula amount, correction), from a
                  training checkpoint (stepNNNNNN.pt / last.pt: 'net' and 'ema').
                  Optional Correct pre-pass (two-net pipeline, 2026-12-09): a
                  correct-only checkpoint (runs/c1, c2, ...) runs over the whole
                  image at 0 / 0 / 1 first, then the Sharpen checkpoint at the
                  star / nebula amounts with correction 0, in one stretch.
  AI5 Dark Star   TWO models, as SASpro's engine (2026-12-10, Frank: "we need TWO
                  ai5 models a mono AND a color"): a colour and a mono checkpoint
                  (AI4 layout: runs/d3c, runs/d3m, B2_ft + B2_ft_mono) run through
                  SASpro's own Dark Star code - remove_stars' preparation (NaN -> 0,
                  / max when > 1, clip, 64 px reflect pad) and darkstar_engine's
                  _darkstar_impl with these two nets as its mono / colour models
                  (its stretch, Hybrid = mono model on the luminance + colour model
                  for chroma, or Colour only / Mono per channel), then
                  starless = min(starless, input). The engine's model cache is not
                  touched: Dark Star itself keeps the shipped models.
                  Before 12-10 the dialog ran ONE net on RGB (= Colour only) with
                  starless = min(net(x), x); an AI5Net Dark Star colour checkpoint
                  (PoC train_ds5.py: DS5 = input - star head, DS6 = the image
                  output itself, as its 'head' says; controls 0 / 0 / 0) still runs
                  that way, alone. Files: stepNNNNNN.pt ('model_state'), last.pt
                  ('ema' / 'model') or a PoC best_ema.pt.
  AI5 Denoise     AI5Net at width 64 with seven controls (train_dn.py, runs/n1,
                  n2, ...): luma fine / coarse, colour fine / coarse (1 = removed),
                  the fine / coarse split scale (1.5 - 32 px on a log scale),
                  walking and banding. The network's image output is the result.
                  The control count and width come from the checkpoint itself.
                  Mode nets (Frank 2026-12-12; n6 on: four trained modes, the
                  Mode buttons set them: Normal 1 1 1 1, Walking = that with
                  walking 1, High freq 1 0 1 0, Low freq 0 1 0 1; luminance and
                  colour are tied in the net). With "L / colour as a blend" ticked
                  the net gets the mode and the luma / colour slider values take
                  their share of what it removed (_dn_blend: BT.601 luma / chroma),
                  in the network's stretch, before the unstretch. High / low
                  frequency are NOT blends (Frank: the net itself must find the
                  large blotchy noise). Unticked = n1 - n4's own four sliders.

Pipeline (all): each engine's own linear test, stretch and unstretch, so a
comparison with AI4 differs only by the network (Sharpen: sharpen_engine,
median - min < 0.08; Dark Star: darkstar_engine, < 0.125; Denoise:
denoise_engine, < 0.05, unstretched by the exact inverse; each channel's
median -> 0.25, back with the output's median mapped to the input's, the
minimum added back and clipped to [0, 1]); the
engines' tiling (5 px median border, 512 px tiles, 64 px overlap,
darkstar_engine's split and soft-blend stitch), TLC 256; mono runs as R = G = B
and comes back mono. The result is an undoable edit of the active
view; Dark Star can also open its star layer (input - starless) as a new view.
Debug only: nothing is replayable, nothing goes into presets, and the strings
are deliberately not translated.
"""
import contextlib
import glob
import math
import os
import re
import time
import traceback

import numpy as np
from PyQt6.QtCore import QSettings, QThread, pyqtSignal
from PyQt6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDoubleSpinBox, QFileDialog, QFormLayout,
                             QHBoxLayout, QLabel, QLineEdit, QMessageBox, QProgressBar, QPushButton,
                             QVBoxLayout)

# Frank's training folders (this mode only exists for his AI5 work)
SHARPEN_RUNS = r"G:\data\cc_sharpen_ai5\runs"
DARKSTAR_RUNS = r"G:\data\ai5_darkstar\runs"
DARKSTAR_POC_RUNS = r"G:\data\darkstar_ai5_poc\runs"     # DS5_a, DS6_a, ... (AI5Net Dark Star trials)
DARKSTAR_POC = r"G:\data\darkstar_ai5_poc\runs\B2_ft\best_ema.pt"
DARKSTAR_POC_MONO = r"G:\data\darkstar_ai5_poc\runs\B2_ft_mono\best_ema.pt"
DS_PATHS = (("hybrid_luma_color", "Hybrid: mono model on the luminance + colour model (SASpro's default)"),
            ("color_only", "Colour model only"),
            ("mono_per_channel", "Mono model on each channel"))
DENOISE_RUNS = r"G:\data\ai5_denoise\runs"           # AI5 Denoise (n1, n2, ...)
DN_SCALE_LO, DN_SCALE_HI, DN_SCALE_DEFAULT = 1.5, 32.0, 6.0   # px; dn_generator's scale control (log 1.5 - 32)
CHUNK, OVERLAP, BORDER, TLC = 512, 64, 5, 256
# AI5 Denoise is locked to 512 px tiles, whatever CHUNK becomes (Frank 2026-12-11). n2 leans on the pooled SCA
# statistics, so the tile size moves its coarse output: single passes of 640 / 768 px shifted the Polaris glow by
# up to 3 % (1024: 1.2 %, 512: 0.4 %); n1 stayed under 0.5 % at every size. When AI5 Denoise moves into the Cosmic
# Clarity dialog it must ignore that dialog's Chunk Size combo (it offers 640 and 768) and use this.
DN_CHUNK = 512
TITLES = {"sharpen": "AI5 Sharpen (debug)", "darkstar": "AI5 Dark Star (debug)", "denoise": "AI5 Denoise (debug)"}

_LIVE = set()           # running workers: kept alive here until finished, whatever the dialog does


class Cancelled(Exception):
    pass


# ----------------------------------------------------------------------------- checkpoints
def _is_correct_run(path: str) -> bool:
    """The correct-only nets live in runs/c1, runs/c2, ...; with the halo control in runs/h1, runs/h2, ..."""
    return re.fullmatch(r"[ch]\d+", os.path.basename(os.path.dirname(path))) is not None


def _is_mono_run(path: str) -> bool:
    """The Dark Star mono models live in runs/d3m, d4m, ..."""
    return re.fullmatch(r"d\d+m", os.path.basename(os.path.dirname(path))) is not None


def _is_color_run(path: str) -> bool:
    """The Dark Star colour models live in runs/d3c, d4c, ... (d1 / d2 were one net for both slots)."""
    return re.fullmatch(r"d\d+c", os.path.basename(os.path.dirname(path))) is not None


def newest_checkpoint(kind: str) -> str:
    """kind: sharpen (any run but the correct-only ones), correct (runs/c<N>), darkstar (the colour model: runs/d<N>c,
    else B2_ft), darkstar_mono (runs/d<N>m, else B2_ft_mono) or denoise."""
    if kind in ("sharpen", "correct"):
        files = [f for f in glob.glob(os.path.join(SHARPEN_RUNS, "*", "step*.pt"))
                 if _is_correct_run(f) == (kind == "correct") and "_init" not in os.path.basename(f)]
    elif kind == "denoise":
        files = glob.glob(os.path.join(DENOISE_RUNS, "*", "step*.pt"))
    elif kind == "darkstar_mono":
        files = [f for f in glob.glob(os.path.join(DARKSTAR_RUNS, "*", "step*.pt")) if _is_mono_run(f)]
    else:
        files = [f for f in glob.glob(os.path.join(DARKSTAR_RUNS, "*", "step*.pt")) if _is_color_run(f)]
    if files:
        return max(files, key=os.path.getmtime)
    if kind == "darkstar" and os.path.isfile(DARKSTAR_POC):
        return DARKSTAR_POC
    if kind == "darkstar_mono" and os.path.isfile(DARKSTAR_POC_MONO):
        return DARKSTAR_POC_MONO
    return ""


def _ds_start_ckpt(saved: str, kind: str, picked_t: float = 0.0) -> str:
    """Dark Star's starting checkpoint (Frank 12-10: "i can try the latest mono and color"): the remembered one,
    unless training has written a newer checkpoint since, or it is no longer a model of this slot (d1 / d2 were one
    mixed net, DS* the AI5Net trials; a file outside the runs folder is his own pick and stays).
    picked_t (12-11, Frank: "try like the model at step 2000 and compare it to any other"): when the pick was last
    run. "Since" counts from then, not from the file's own date, so an earlier step chosen on purpose stays."""
    new = newest_checkpoint(kind)
    if not saved or not os.path.isfile(saved):
        return new
    fits = _is_mono_run if kind == "darkstar_mono" else _is_color_run
    base = DARKSTAR_POC_MONO if kind == "darkstar_mono" else DARKSTAR_POC
    norm = lambda p: os.path.normcase(os.path.abspath(p))
    in_runs = norm(saved).startswith(norm(DARKSTAR_RUNS) + os.sep)
    in_poc = norm(saved).startswith(norm(DARKSTAR_POC_RUNS) + os.sep)
    if (in_runs and not fits(saved)) or (in_poc and norm(saved) != norm(base)):
        return new
    if new and os.path.isfile(new) and os.path.getmtime(new) > (picked_t or os.path.getmtime(saved)):
        return new
    return saved


def training_status() -> str:
    """A warning when a trainer looks active (its log written in the last 3 minutes, no PAUSE file)."""
    logs = (glob.glob(os.path.join(SHARPEN_RUNS, "*", "log.txt")) + glob.glob(os.path.join(DARKSTAR_RUNS, "*", "log.txt"))
            + glob.glob(os.path.join(DARKSTAR_POC_RUNS, "DS*", "log.txt"))
            + glob.glob(os.path.join(DENOISE_RUNS, "*", "log.txt")))
    # only that run's own PAUSE file (<project>/PAUSE) counts: one trainer can hold another paused while it trains
    # (run_d2.sh keeps ai5_denoise/PAUSE for all of d2), and any PAUSE silenced the warning for every run
    logs = [f for f in logs if time.time() - os.path.getmtime(f) <= 180
            and not os.path.exists(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(f))), "PAUSE"))]
    if not logs:
        return ""
    newest = max(logs, key=os.path.getmtime)
    age = time.time() - os.path.getmtime(newest)
    run = os.path.basename(os.path.dirname(newest))
    proj = os.path.dirname(os.path.dirname(os.path.dirname(newest)))     # that run's own project: its PAUSE file
    cmd = os.path.join(proj, "pause_training.cmd")
    how = cmd if os.path.isfile(cmd) else f"create {os.path.join(proj, 'PAUSE')}"
    return (f"Training is running ({run}, log written {age:.0f} s ago): the 8 GB card has no room for this. "
            f"Pause it first ({how}) or run on the CPU.")


def _ai5net_class(torch, n_ctrl=3):
    """AI5 Sharpen's network (G:/data/cc_sharpen_ai5/scripts/ai5_model.py), same parameter names.
    n_ctrl: 3 (Sharpen, Dark Star) or 7 (Denoise)."""
    nn = torch.nn
    F = torch.nn.functional
    emb = 64

    class LayerNorm2d(nn.Module):
        def __init__(self, c, eps=1e-6):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(1, c, 1, 1))
            self.bias = nn.Parameter(torch.zeros(1, c, 1, 1))
            self.eps = eps

        def forward(self, x):
            c = x.shape[1]
            y = F.layer_norm(x.permute(0, 2, 3, 1), (c,), self.weight.view(c), self.bias.view(c), self.eps)
            return y.permute(0, 3, 1, 2)

    class SimpleGate(nn.Module):
        def forward(self, x):
            a, b = x.chunk(2, dim=1)
            return a * b

    class GlobalAvgPool2d(nn.Module):      # this name is how _tlc.set_tlc finds the SCA blocks
        def forward(self, x):
            return x.mean(dim=(2, 3), keepdim=True)

    class NAFBlock(nn.Module):
        def __init__(self, c):
            super().__init__()
            self.norm1 = LayerNorm2d(c)
            self.conv1 = nn.Conv2d(c, c * 2, 1)
            self.dwconv = nn.Conv2d(c * 2, c * 2, 3, padding=1, groups=c * 2)
            self.sg = SimpleGate()
            self.sca = nn.Sequential(GlobalAvgPool2d(), nn.Conv2d(c, c, 1))
            self.conv2 = nn.Conv2d(c, c, 1)
            self.norm2 = LayerNorm2d(c)
            self.ffn1 = nn.Conv2d(c, c * 2, 1)
            self.ffn2 = nn.Conv2d(c, c, 1)
            self.beta = nn.Parameter(torch.zeros(1, c, 1, 1))
            self.gamma = nn.Parameter(torch.zeros(1, c, 1, 1))
            self.film = nn.Linear(emb, 4 * c)

        def forward(self, x, e):
            g1, b1, g2, b2 = self.film(e)[:, :, None, None].chunk(4, dim=1)
            y = self.norm1(x) * (1 + g1) + b1
            y = self.sg(self.dwconv(self.conv1(y)))
            y = self.conv2(y * self.sca(y))
            x = x + y * self.beta
            y = self.norm2(x) * (1 + g2) + b2
            y = self.ffn2(self.sg(self.ffn1(y)))
            return x + y * self.gamma

    class Stage(nn.ModuleList):
        def forward(self, x, e):
            for blk in self:
                x = blk(x, e)
            return x

    # Nebula refiner (research, ai5_model.NebRefiner): a correction to the nonstellar layer, zero on and around
    # the star head; present only when the checkpoint has refiner.* keys.
    # the star mask's threshold / growth px are buffers in the checkpoint (mask_thr, mask_r); older ones used 0.004 / 7
    ref_thr, ref_r = 0.004, 7

    class NebRefiner(nn.Module):
        def __init__(self, width=24, enc_blk_nums=(1, 1), middle_blk_num=2, feat=32):
            super().__init__()
            self.register_buffer("mask_thr", torch.tensor(float(ref_thr)))
            self.register_buffer("mask_r", torch.tensor(float(ref_r)))
            self.intro = nn.Conv2d(feat + 9, width, 3, padding=1)
            self.encoders, self.downs = nn.ModuleList(), nn.ModuleList()
            self.decoders, self.ups = nn.ModuleList(), nn.ModuleList()
            ch = width
            for n in enc_blk_nums:
                self.encoders.append(Stage([NAFBlock(ch) for _ in range(n)]))
                self.downs.append(nn.Conv2d(ch, ch * 2, 2, stride=2))
                ch *= 2
            self.middle = Stage([NAFBlock(ch) for _ in range(middle_blk_num)])
            for n in reversed(enc_blk_nums):
                self.ups.append(nn.Sequential(nn.Conv2d(ch, ch * 2, 1), nn.PixelShuffle(2)))
                ch //= 2
                self.decoders.append(Stage([NAFBlock(ch) for _ in range(n)]))
            self.ending = nn.Conv2d(width, 3, 3, padding=1)

        def forward(self, x, out, st, e, feat):
            thr, r = float(self.mask_thr), int(round(float(self.mask_r)))
            m = (F.max_pool2d(st.float().amax(1, keepdim=True), 2 * r + 1, 1, r) / thr).clamp(0.0, 1.0)
            m = F.avg_pool2d(F.avg_pool2d(m, 5, 1, 2, count_include_pad=False), 5, 1, 2, count_include_pad=False)
            y = self.intro(torch.cat([feat, x, out - st, st], 1))
            skips = []
            for enc, down in zip(self.encoders, self.downs):
                y = enc(y, e)
                skips.append(y)
                y = down(y)
            y = self.middle(y, e)
            for up, dec in zip(self.ups, self.decoders):
                y = up(y) + skips.pop()
                y = dec(y, e)
            return out + (1.0 - m) * self.ending(y)

    class AI5Net(nn.Module):
        def __init__(self, width=32, enc_blk_nums=(2, 4, 6, 8), dec_blk_nums=(2, 2, 2, 2), middle_blk_num=4):
            super().__init__()
            self.refiner = None
            self.embed = nn.Sequential(nn.Linear(n_ctrl, emb), nn.SiLU(), nn.Linear(emb, emb), nn.SiLU())
            self.intro = nn.Conv2d(3, width, 3, padding=1)
            self.encoders, self.downs = nn.ModuleList(), nn.ModuleList()
            self.decoders, self.ups = nn.ModuleList(), nn.ModuleList()
            ch = width
            for n in enc_blk_nums:
                self.encoders.append(Stage([NAFBlock(ch) for _ in range(n)]))
                self.downs.append(nn.Conv2d(ch, ch * 2, 2, stride=2))
                ch *= 2
            self.middle = Stage([NAFBlock(ch) for _ in range(middle_blk_num)])
            for n in dec_blk_nums:
                self.ups.append(nn.Sequential(nn.Conv2d(ch, ch * 2, 1), nn.PixelShuffle(2)))
                ch //= 2
                self.decoders.append(Stage([NAFBlock(ch) for _ in range(n)]))
            self.ending = nn.Conv2d(width, 3, 3, padding=1)
            self.ending_stars = nn.Conv2d(width, 3, 3, padding=1)

        def forward(self, x, ctrl):
            e = self.embed(ctrl)
            y = self.intro(x)
            skips = []
            for enc, down in zip(self.encoders, self.downs):
                y = enc(y, e)
                skips.append(y)
                y = down(y)
            y = self.middle(y, e)
            for up, dec in zip(self.ups, self.decoders):
                y = up(y) + skips.pop()
                y = dec(y, e)
            out, st = x + self.ending(y), self.ending_stars(y)
            if self.refiner is not None:
                out = self.refiner(x, out, st, e, y)
            return out, st

        def load_state_dict(self, state_dict, *args, **kwargs):
            if any(k.startswith("refiner.") for k in state_dict):
                if "refiner.mask_thr" not in state_dict:
                    state_dict = dict(state_dict)
                    state_dict["refiner.mask_thr"] = torch.tensor(float(ref_thr))
                    state_dict["refiner.mask_r"] = torch.tensor(float(ref_r))
                if self.refiner is None:
                    self.refiner = NebRefiner()
            return super().load_state_dict(state_dict, *args, **kwargs)

    return AI5Net


def load_net(kind, path, ema, torch, dev):
    """-> (net on dev with TLC 256, description)."""
    from setiastro.saspro.cosmicclarity_engines._tlc import set_tlc
    from setiastro.saspro.cosmicclarity_engines.darkstar_engine import (_build_darkstar_nafnet_model,
                                                                         _extract_state_dict, _strip_common_prefixes)
    ck = torch.load(path, map_location="cpu", weights_only=False)    # Frank's own training files
    which = "weights"
    if isinstance(ck, dict) and ema and isinstance(ck.get("ema"), dict):
        sd, which = ck["ema"], "EMA"
    elif isinstance(ck, dict) and isinstance(ck.get("net"), dict):
        sd, which = ck["net"], "raw"
    else:
        sd = _extract_state_dict(ck)
    sd = _strip_common_prefixes(sd)
    head = None                   # Dark Star only: None = AI4 layout; 'star' / 'out' = an AI5Net Dark Star (train_ds5)
    if kind in ("sharpen", "denoise") or any(k.startswith("embed.") for k in sd):
        # the control count and width as the checkpoint has them (Denoise: 7 controls, width 64)
        n_ctrl = int(sd["embed.0.weight"].shape[1]) if "embed.0.weight" in sd else 3
        width = int(sd["intro.weight"].shape[0]) if "intro.weight" in sd else 32
        net = _ai5net_class(torch, n_ctrl)(width=width)
        if kind == "darkstar":
            head = (ck.get("head") if isinstance(ck, dict) else None) or "star"
    else:
        net = _build_darkstar_nafnet_model(torch)(in_ch=3, out_ch=3, width=32, enc_blk_nums=(2, 4, 6, 8),
                                                  dec_blk_nums=(2, 2, 2, 2), middle_blk_num=4)
    net.load_state_dict(sd, strict=True)
    net = net.eval().to(dev)
    set_tlc(net, TLC)
    net.ds_head = head
    step = None
    if isinstance(ck, dict):
        step = ck.get("step") or (ck.get("ai5_darkstar") or {}).get("step") or (ck.get("poc") or {}).get("iter")
    # the run folder too (c2, s1, DS6_a ...): every run names its files step*.pt / last.pt
    run = os.path.basename(os.path.dirname(path))
    return net, (f"{run}/{os.path.basename(path)}" + (f", step {step}" if step is not None else "") + f", {which}"
                 + (f", AI5 head '{head}'" if head else ""))


# ----------------------------------------------------------------------------- inference
def _pad16(t):
    h, w = t.shape[:2]
    ph, pw = (-h) % 16, (-w) % 16
    if not (ph or pw):
        return t, h, w
    mode = "reflect" if min(h, w) > max(ph, pw) else "edge"
    return np.pad(t, ((0, ph), (0, pw), (0, 0)), mode=mode), h, w


def _dn_blend(x, y, w_luma, w_colour):
    """AI5 Denoise, mode nets (n5 on). Frank 2026-12-12: "L vs color we dont need to train on actually. if we are
    removing l or color we just run the denoiser on that specific part and blend them back."
    x = the network's input, y = its output in the chosen mode (HWC, the network's own stretch). What the net removed
    is split BT.601 luma / chroma and each amount takes its share off the input: 1 = that part removed, 0 = kept.
    Both at 1 returns y itself. (Only L / colour are blends: high / low frequency are trained modes of the net.
    Frank: "there is no way a high and low blend is going to work ... low frequency noise is large blotchy areas.
    the general denoising will never see that".)"""
    if abs(float(w_luma) - 1.0) < 1e-6 and abs(float(w_colour) - 1.0) < 1e-6:
        return y
    d = (x - y).astype(np.float32)
    luma = (d @ np.array([0.299, 0.587, 0.114], np.float32))[..., None]
    return np.clip(x - float(w_luma) * luma - float(w_colour) * (d - luma), 0.0, 1.0).astype(np.float32)


def run_model(kind, path, ema, img, ctrl, use_gpu, progress=lambda i, n: None, cancelled=lambda: False, pre=None,
              blend=None, halo=0.0):
    """img: the view's image (HW, HW1 or HWC float). -> (result like img, star layer or None, info).
    pre (Sharpen only): a correct-only checkpoint, run over the whole image at 0 / 0 / 1 first (same stretch).
    blend (Denoise only): (luminance amount, colour amount) applied by _dn_blend to what the net removed at ctrl.
    halo (Sharpen only): the halo amount, given to any net that has a 4th control (the h1 Correct runs on)."""
    from setiastro.saspro.runtime_torch import import_torch
    from setiastro.saspro.cosmicclarity_engines import sharpen_engine as se
    from setiastro.saspro.cosmicclarity_engines import darkstar_engine as ds
    from setiastro.saspro.cosmicclarity_engines import denoise_engine as de
    from setiastro.saspro.cosmicclarity_engines.darkstar_engine import (add_border, remove_border,
                                                                         split_image_into_chunks_with_overlap,
                                                                         stitch_chunks_soft_blend)
    t0 = time.time()
    torch = import_torch(prefer_cuda=bool(use_gpu), prefer_xpu=False, prefer_dml=False, status_cb=print)
    dev = torch.device("cuda" if use_gpu and torch.cuda.is_available() else "cpu")
    a = np.asarray(img, np.float32)
    mono = a.ndim == 2 or a.shape[2] == 1
    x = np.repeat(a.reshape(a.shape[0], a.shape[1], 1), 3, 2) if mono else np.ascontiguousarray(a[..., :3])
    x = np.clip(x, 0.0, 1.0)                            # both engines clip their input first

    # Each engine's own linear test, stretch and unstretch, so AI4 and AI5 differ only by the network.
    # Sharpen: sharpen_engine (median - min < 0.08, one global min); Dark Star: darkstar_engine (< 0.125,
    # per-channel min). Was the exact inverse + min, unclipped: stretched 1.0 came back as 1 + min (> 1), and
    # the view treats max > 1 as HDR and rescales the whole display (Frank 2026-12-08, hiddengalaxy max 1.051).
    if kind == "sharpen":
        linear = float(np.median(x - float(np.min(x)))) < 0.08
        if linear:
            s, mn, meds, used = se.stretch_image_unlinked_rgb(x, 0.25)
    elif kind == "denoise":                             # denoise_rgb01: < 0.05, one global min
        linear = float(np.median(x - float(np.min(x)))) < 0.05
        if linear:
            s, mn, meds = de.stretch_image_unlinked(x, 0.25)
    else:
        linear = float(np.median(x - float(np.min(x)))) < 0.125
        if linear:
            s, mn, meds = ds.stretch_image_unlinked_rgb(x, 0.25)
    if not linear:
        s = x
    s = np.ascontiguousarray(s, np.float32)

    # passes: (network kind, checkpoint, controls); the optional Correct net runs first, the result feeds the next
    passes = [("sharpen", pre, (0.0, 0.0, 1.0))] if (pre and kind == "sharpen") else []
    if kind != "denoise":
        blend = None
    passes.append((kind, path, tuple(ctrl)))
    s_in = s                                            # the network's input, for the Denoise L / colour blend
    chunk = DN_CHUNK if kind == "denoise" else CHUNK
    n_tiles = len(split_image_into_chunks_with_overlap(add_border(s, BORDER), chunk, OVERLAP))
    descs = []
    for p, (pkind, ppath, pctrl) in enumerate(passes):
        net, desc = load_net(pkind, ppath, ema, torch, dev)
        descs.append(desc)
        head = getattr(net, "ds_head", None)
        try:
            if pkind in ("sharpen", "denoise"):
                pc = list(pctrl)
                if pkind == "sharpen":                  # a halo-trained Correct net has a 4th control
                    pc += [float(halo)] * max(0, int(net.embed[0].in_features) - len(pc))
                c = torch.tensor([pc], dtype=torch.float32, device=dev)
            else:                                       # Dark Star: AI5Net at controls 0 / 0 / 0, AI4 layout none
                c = torch.zeros(1, 3, dtype=torch.float32, device=dev) if head else None
            # exactly as the engines: a 5 px median border (the stitch gives tile edges zero weight, so without
            # it the image's first row and column come out black), their split, their stitch
            b = add_border(s, BORDER)
            chunks = split_image_into_chunks_with_overlap(b, chunk, OVERLAP)
            outs = []
            for k, (tile, i, j) in enumerate(chunks):
                if cancelled():
                    raise Cancelled()
                tp, h, w = _pad16(tile)
                t = torch.from_numpy(np.ascontiguousarray(tp.transpose(2, 0, 1)))[None].to(dev)
                amp = torch.autocast("cuda", dtype=torch.bfloat16) if dev.type == "cuda" else contextlib.nullcontext()
                with torch.no_grad(), amp:
                    if c is None:
                        y = net(t)                      # AI4-layout Dark Star
                    else:
                        y, st = net(t, c)
                        if head == "star":              # DS5: starless = input - star head
                            y = t.float() - st.float()
                y = y.float().clamp(0.0, 1.0)[0].permute(1, 2, 0).cpu().numpy()[:h, :w]
                if pkind == "darkstar" and head != "out":
                    y = np.minimum(y, tile)             # the AI5 rule: the star layer is never below 0
                outs.append((y, i, j))
                progress(p * n_tiles + k + 1, len(passes) * n_tiles)
            s = remove_border(stitch_chunks_soft_blend(outs, b.shape, chunk_size=chunk, overlap=OVERLAP,
                                                       border_size=BORDER), BORDER)
        finally:
            del net
            if dev.type == "cuda":
                torch.cuda.empty_cache()
    out = s
    if blend is not None:                               # in the network's own stretch, before the unstretch
        out = _dn_blend(s_in, out, blend[0], blend[1])
    desc = descs[-1] + (f"; after Correct {descs[0]}" if len(descs) > 1 else "")

    if linear:                                          # the engine's unstretch: median back, + min, clip
        if kind == "sharpen":
            out = se.unstretch_image_unlinked_rgb(out, meds, mn, False, used_meds=used, target_median=0.25)
        elif kind == "denoise":
            out = de.unstretch_image_unlinked(out, meds, mn, 0.25)
        else:
            out = ds.unstretch_image_unlinked_rgb(out, meds, mn)
    out = np.clip(out, 0.0, 1.0)
    if kind == "darkstar" and head != "out":            # DS6 (head 'out'): the starless image as the net made it
        out = np.minimum(out, x)
    out = out.astype(np.float32)
    stars = np.clip(x - out, 0.0, None) if kind == "darkstar" else None
    if mono:
        out = out.mean(-1)
        stars = None if stars is None else stars.mean(-1)
        if a.ndim == 3:
            out = out[..., None]
            stars = None if stars is None else stars[..., None]
    info = (f"{desc}, {'linear (CC stretch)' if linear else 'stretched'}, {dev.type.upper()}, "
            f"{len(chunks)} tiles, {time.time() - t0:.0f} s" + (", L / colour blended" if blend is not None else ""))
    return out, stars, info


def _is_ai5net_ckpt(torch, path) -> bool:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = ck.get("ema") or ck.get("net") or ck.get("model_state") or ck.get("model") or ck if isinstance(ck, dict) else {}
    return isinstance(sd, dict) and any(str(k).split("module.")[-1].startswith("embed.") for k in sd)


def run_darkstar_engine(color_path, mono_path, ema, img, proc_path, use_gpu, progress=lambda i, n: None,
                        cancelled=lambda: False):
    """Two AI4-layout Dark Star checkpoints through SASpro's own Dark Star code: remove_stars' preparation (NaN -> 0,
    / max when > 1, clip, 64 px reflect pad), darkstar_engine._darkstar_impl with these nets as its mono / colour
    models (its linear test and stretch, its Hybrid / Colour only / Mono per channel, tiling, unstretch), unpad,
    the max back; then the AI5 rule starless = min(starless, input). A bundle of our own is handed to the engine, so
    its model cache (the shipped models Dark Star uses) is never touched. An AI5Net colour checkpoint (PoC DS5 / DS6)
    runs alone as before (run_model). -> (result like img, star layer, info 'short | details')."""
    from setiastro.saspro.runtime_torch import import_torch
    from setiastro.saspro.cosmicclarity_engines import darkstar_engine as dse
    from setiastro.saspro.remove_stars import _crop_unpad, _pad_reflect
    t0 = time.time()
    torch = import_torch(prefer_cuda=bool(use_gpu), prefer_xpu=False, prefer_dml=False, status_cb=print)
    if proc_path != "mono_per_channel" and _is_ai5net_ckpt(torch, color_path):
        return run_model("darkstar", color_path, ema, img, (0.0, 0.0, 0.0), use_gpu, progress, cancelled)
    dev = torch.device("cuda" if use_gpu and torch.cuda.is_available() else "cpu")
    a = np.asarray(img, np.float32)
    x = np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)
    if x.ndim == 3 and x.shape[2] > 3:
        x = x[..., :3]
    h, w = x.shape[:2]
    sc = float(np.max(x)) if x.size else 1.0             # remove_stars: / max when > 1, clip, pad 64
    if sc > 1.0:
        x = x / sc
    x = np.clip(x, 0.0, 1.0).astype(np.float32)
    mono_in = x.ndim == 2 or x.shape[2] == 1
    mono_net, mdesc = load_net("darkstar", mono_path, ema, torch, dev)
    color_net, cdesc = (None, "") if (mono_in or proc_path == "mono_per_channel") else \
        load_net("darkstar", color_path, ema, torch, dev)
    models = dse.DarkStarModels(device=dev, is_onnx=False, mono_model=mono_net, color_model=color_net,
                                torch=torch, chunk_size=512)
    params = dse.DarkStarParams(use_gpu=bool(use_gpu), chunk_size=dse._cap_chunk_size_for_device(dev, 512),
                                overlap_frac=0.125, mode="unscreen", output_stars_only=False,
                                processing_path=proc_path, edge_padding=64)
    seen = {"n": 0}

    def pcb(done, total, stage):
        if cancelled():
            raise Cancelled()
        seen["n"] = int(total)
        progress(int(done), int(total))

    try:
        S, _, _ = dse._darkstar_impl(_pad_reflect(x, 64), models=models, params=params, progress_cb=pcb,
                                     status_cb=print)
    finally:
        del models, mono_net, color_net
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    S = _crop_unpad(np.asarray(S, np.float32), 64, h, w)
    S = S.reshape(x.shape) if S.size == x.size else (S[..., 0] if x.ndim == 2 else S)
    if sc > 1.0:
        S, x = S * sc, x * sc
    S = np.minimum(S, x).astype(np.float32)                # the AI5 rule: the star layer is never below 0
    stars = np.clip(x - S, 0.0, None).astype(np.float32)
    if a.ndim == 3 and a.shape[2] > 3:                       # (never seen: a 4th channel passes through)
        S = np.concatenate([S, a[..., 3:]], 2)
    way = {"hybrid_luma_color": "hybrid", "color_only": "colour only", "mono_per_channel": "mono per channel"}[proc_path]
    run = lambda d: d.split(",")[0].replace(".pt", "")
    if proc_path == "color_only" and not mono_in:       # colour only never uses the mono model on a colour image
        short = f"{way}: colour {run(cdesc)}"
    else:
        short = f"{way if not mono_in else 'mono image'}: mono {run(mdesc)}" + (f" + colour {run(cdesc)}" if cdesc else "")
    info = (f"{short} | mono {mdesc}" + (f"; colour {cdesc}" if cdesc else "") +
            f"; {dev.type.upper()}, {seen['n']} tile passes, {time.time() - t0:.0f} s")
    return S, stars, info


class _Worker(QThread):
    progress = pyqtSignal(int, int)
    done = pyqtSignal(object, object, str)
    failed = pyqtSignal(str)

    def __init__(self, kind, path, ema, img, ctrl, use_gpu, pre=None, engine=None, blend=None, halo=0.0):
        super().__init__(None)                           # Qt lifetime rule: workers have no parent
        self.args = (kind, path, ema, img, ctrl, use_gpu)
        self.pre = pre
        self.blend = blend                               # Denoise: (luminance amount, colour amount), blended
        self.halo = halo                                 # Sharpen: the halo amount for a 4-control net
        self.engine = engine                             # Dark Star: (mono checkpoint, processing path)
        self._cancel = False

    def cancel(self):
        self._cancel = True

    def run(self):
        try:
            prog, canc = (lambda i, n: self.progress.emit(i, n)), (lambda: self._cancel)
            if self.engine is not None:
                kind, path, ema, img, ctrl, use_gpu = self.args
                out, stars, info = run_darkstar_engine(path, self.engine[0], ema, img, self.engine[1], use_gpu,
                                                       progress=prog, cancelled=canc)
            else:
                out, stars, info = run_model(*self.args, progress=prog, cancelled=canc, pre=self.pre,
                                             blend=self.blend, halo=self.halo)
            self.done.emit(out, stars, info)
        except Cancelled:
            self.failed.emit("cancelled")
        except Exception:
            tb = traceback.format_exc()
            print(tb)
            self.failed.emit(tb.strip().splitlines()[-1])


# ----------------------------------------------------------------------------- dialog
class AI5DebugDialog(QDialog):
    def __init__(self, mw, kind: str):
        super().__init__(mw)
        self.mw, self.kind = mw, kind
        self._worker, self._closed, self._doc, self._pre = None, False, None, None
        self.setWindowTitle(TITLES[kind])
        self.setMinimumWidth(560)
        st = QSettings()
        lay = QVBoxLayout(self)
        note = QLabel("Debug mode (--ai5debug): AI5 training checkpoints on the active view. "
                      "Runs as the training evals do; the result is one undoable step.")
        note.setWordWrap(True)
        lay.addWidget(note)

        form = QFormLayout()
        row = QHBoxLayout()
        saved = st.value(f"ai5debug/{kind}_ckpt", "", type=str)
        self.ed_ckpt = QLineEdit(_ds_start_ckpt(saved, "darkstar", st.value("ai5debug/darkstar_ckpt_t", 0.0, type=float))
                                 if kind == "darkstar" else saved or newest_checkpoint(kind))
        b_browse, b_newest = QPushButton("Browse..."), QPushButton("Newest")
        b_browse.clicked.connect(lambda: self._browse(self.ed_ckpt))
        b_newest.clicked.connect(lambda: self.ed_ckpt.setText(newest_checkpoint(kind)))
        row.addWidget(self.ed_ckpt, 1)
        row.addWidget(b_browse)
        row.addWidget(b_newest)
        form.addRow("Colour model:" if kind == "darkstar" else "Checkpoint:", row)
        if kind == "darkstar":                      # the engine's second model (12-10): mono, on the luminance
            mrow = QHBoxLayout()
            self.ed_mono = QLineEdit(_ds_start_ckpt(st.value("ai5debug/darkstar_mono_ckpt", "", type=str),
                                                    "darkstar_mono",
                                                    st.value("ai5debug/darkstar_mono_ckpt_t", 0.0, type=float)))
            b_mb, b_mn = QPushButton("Browse..."), QPushButton("Newest")
            b_mb.clicked.connect(lambda: self._browse(self.ed_mono))
            b_mn.clicked.connect(lambda: self.ed_mono.setText(newest_checkpoint("darkstar_mono")))
            mrow.addWidget(self.ed_mono, 1)
            mrow.addWidget(b_mb)
            mrow.addWidget(b_mn)
            form.addRow("Mono model:", mrow)
            self.cmb_path = QComboBox()
            for key, lab in DS_PATHS:
                self.cmb_path.addItem(lab, key)
            i = self.cmb_path.findData(st.value("ai5debug/darkstar_path", "hybrid_luma_color", type=str))
            self.cmb_path.setCurrentIndex(max(i, 0))
            self.cmb_path.setToolTip("As Dark Star's Processing path. Hybrid: the mono model removes the stars from "
                                     "the luminance, the colour model supplies only the colour.")
            form.addRow("Path:", self.cmb_path)
        self.cb_ema = QCheckBox("Use the EMA weights (when the file has them)")
        self.cb_ema.setChecked(st.value(f"ai5debug/{kind}_ema", True, type=bool))
        form.addRow("", self.cb_ema)

        self.sp = []
        if kind == "sharpen":
            for key, lab in (("star", "Star amount:"), ("neb", "Nebula amount:"), ("corr", "Correction:")):
                sb = QDoubleSpinBox()
                sb.setRange(0.0, 1.0)
                sb.setSingleStep(0.05)
                sb.setDecimals(2)
                sb.setValue(st.value(f"ai5debug/sharpen_{key}", 0.5, type=float))
                form.addRow(lab, sb)
                self.sp.append(sb)
            # two-net pipeline (2026-12-09): a correct-only net first, then this checkpoint without correction
            self.cb_pre = QCheckBox("Run a Correct net first (at 0 / 0 / 1); the checkpoint above then runs "
                                    "with correction 0")
            self.cb_pre.setChecked(st.value("ai5debug/sharpen_pre_on", False, type=bool))
            form.addRow("", self.cb_pre)
            prow = QHBoxLayout()
            self.ed_pre = QLineEdit(st.value("ai5debug/sharpen_pre_ckpt", "", type=str) or newest_checkpoint("correct"))
            self.b_pre_browse, self.b_pre_newest = QPushButton("Browse..."), QPushButton("Newest")
            self.b_pre_browse.clicked.connect(lambda: self._browse(self.ed_pre))
            self.b_pre_newest.clicked.connect(lambda: self.ed_pre.setText(newest_checkpoint("correct")))
            prow.addWidget(self.ed_pre, 1)
            prow.addWidget(self.b_pre_browse)
            prow.addWidget(self.b_pre_newest)
            form.addRow("Correct net:", prow)
            # h1 on (2026-12-12): Correct runs trained with a halo control take a 4th input
            self.sp_halo = QDoubleSpinBox()
            self.sp_halo.setRange(0.0, 1.0)
            self.sp_halo.setSingleStep(0.05)
            self.sp_halo.setDecimals(2)
            self.sp_halo.setValue(st.value("ai5debug/sharpen_halo", 0.0, type=float))
            self.sp_halo.setToolTip("Halo removal, for a net trained with the halo control (Correct runs h1 on): "
                                    "0 keeps the halos around bright stars, 1 removes them. A net without that "
                                    "control ignores it.")
            form.addRow("Halo removal:", self.sp_halo)
            self.cb_pre.toggled.connect(self._pre_toggled)
            self._pre_toggled(self.cb_pre.isChecked())
        elif kind == "denoise":
            # 1 = that noise removed, 0 = kept; Simple fills the four bands with Frank's fade plan
            srow = QHBoxLayout()
            self.sp_simple = QDoubleSpinBox()
            self.sp_simple.setRange(0.0, 1.0)
            self.sp_simple.setSingleStep(0.05)
            self.sp_simple.setDecimals(2)
            self.sp_simple.setValue(st.value("ai5debug/denoise_simple", 1.0, type=float))
            b_simple = QPushButton("Set the four bands")
            b_simple.setToolTip("Luma fine = amount; luma coarse and both colour bands = min(1, 2 x amount)")
            b_simple.clicked.connect(self._apply_simple)
            srow.addWidget(self.sp_simple)
            srow.addWidget(b_simple)
            srow.addStretch(1)
            form.addRow("Simple amount:", srow)
            for key, lab, lo, hi, dflt in (("lum_fine", "Luma fine:", 0.0, 1.0, 1.0),
                                           ("lum_coarse", "Luma coarse:", 0.0, 1.0, 1.0),
                                           ("col_fine", "Colour fine:", 0.0, 1.0, 1.0),
                                           ("col_coarse", "Colour coarse:", 0.0, 1.0, 1.0),
                                           ("scale", "Fine / coarse scale (px):", DN_SCALE_LO, DN_SCALE_HI,
                                            DN_SCALE_DEFAULT),
                                           ("walking", "Walking noise:", 0.0, 1.0, 0.0),
                                           ("banding", "Banding:", 0.0, 1.0, 0.0)):
                sb = QDoubleSpinBox()
                sb.setRange(lo, hi)
                sb.setSingleStep(0.5 if key == "scale" else 0.05)
                sb.setDecimals(1 if key == "scale" else 2)
                sb.setValue(st.value(f"ai5debug/denoise_{key}", dflt, type=float))
                form.addRow(lab, sb)
                self.sp.append(sb)
            self.sp[5].setToolTip("Mode nets (n5 on): 0 = Normal / High freq / Low freq, 1 = Walking (a full denoise "
                                  "that also removes walking noise).")
            mrow = QHBoxLayout()                        # the four trained modes of n6 on, as slider settings
            for lab, vals in (("Normal", (1.0, 1.0, 1.0, 1.0, 0.0)), ("Walking", (1.0, 1.0, 1.0, 1.0, 1.0)),
                              ("High freq", (1.0, 0.0, 1.0, 0.0, 0.0)), ("Low freq", (0.0, 1.0, 0.0, 1.0, 0.0))):
                b_mode = QPushButton(lab)
                b_mode.clicked.connect(lambda _=False, v=vals: self._set_mode(v))
                mrow.addWidget(b_mode)
            mrow.addStretch(1)
            form.addRow("Mode (n6 on):", mrow)
            self.cb_blend = QCheckBox("L / colour as a blend of what the net removed (mode nets: n5 on)")
            self.cb_blend.setToolTip(
                "On: the net is given fine = 1 if either fine slider is above 0, and coarse likewise (Normal 1 1 1 1,\n"
                "High freq 1 0 1 0, Low freq 0 1 0 1; walking 1 = Walking). The larger luma slider is then the\n"
                "share of the removed luminance that is taken, the larger colour slider the share of the colour.\n"
                "Off: the four sliders are given to the net itself, as n1 - n4 were trained.")
            self.cb_blend.setChecked(st.value("ai5debug/denoise_blend", True, type=bool))
            form.addRow("", self.cb_blend)
        else:
            self.cb_stars = QCheckBox("Also open the star layer (input - starless) as a new view")
            self.cb_stars.setChecked(st.value("ai5debug/darkstar_stars", True, type=bool))
            form.addRow("", self.cb_stars)

        self.cmb_dev = QComboBox()
        self.cmb_dev.addItems(["GPU (CUDA)", "CPU"])
        warn = training_status()
        self.cmb_dev.setCurrentIndex(1 if warn else 0)
        form.addRow("Device:", self.cmb_dev)
        lay.addLayout(form)
        self.lbl_warn = QLabel(warn)
        self.lbl_warn.setWordWrap(True)
        self.lbl_warn.setStyleSheet("color: #d08020;")
        self.lbl_warn.setVisible(bool(warn))
        lay.addWidget(self.lbl_warn)

        self.bar = QProgressBar()
        self.bar.setVisible(False)
        lay.addWidget(self.bar)
        self.lbl_status = QLabel("")
        self.lbl_status.setWordWrap(True)
        lay.addWidget(self.lbl_status)
        btns = QHBoxLayout()
        btns.addStretch(1)
        self.b_run, self.b_cancel, b_close = QPushButton("Run on active view"), QPushButton("Cancel"), QPushButton("Close")
        self.b_cancel.setEnabled(False)
        self.b_run.clicked.connect(self._run)
        self.b_cancel.clicked.connect(self._cancel)
        b_close.clicked.connect(self.close)
        for b in (self.b_run, self.b_cancel, b_close):
            btns.addWidget(b)
        lay.addLayout(btns)

    # ------------------------------------------------------------------ helpers
    def _browse(self, ed):
        start = os.path.dirname(ed.text()) or {"sharpen": SHARPEN_RUNS, "denoise": DENOISE_RUNS}.get(self.kind,
                                                                                                   DARKSTAR_RUNS)
        fn, _ = QFileDialog.getOpenFileName(self, "AI5 checkpoint", start, "Checkpoints (*.pt *.pth);;All files (*)")
        if fn:
            ed.setText(fn)

    def _set_mode(self, v):
        for sb, x in zip(self.sp[:4], v[:4]):
            sb.setValue(x)
        self.sp[5].setValue(v[4])

    def _apply_simple(self):
        s = self.sp_simple.value()
        for sb, v in zip(self.sp[:4], (s, min(1.0, 2 * s), min(1.0, 2 * s), min(1.0, 2 * s))):
            sb.setValue(v)

    def _pre_toggled(self, on):
        for w in (self.ed_pre, self.b_pre_browse, self.b_pre_newest):
            w.setEnabled(on)
        self.sp[2].setEnabled(not on)                   # the Sharpen pass runs at correction 0 after a Correct net
        self.sp[2].setToolTip("Correction is 0 for this checkpoint while a Correct net runs first." if on else "")

    def _docman(self):
        return getattr(self.mw, "docman", None) or getattr(self.mw, "doc_manager", None)

    def _active_doc(self):
        """As the other tools: DocManager's active document (a Preview tab gives its ROI document)."""
        doc = None
        dm = self._docman()
        try:
            doc = dm.get_active_document() if dm is not None else None
        except Exception:
            doc = None
        if doc is None:
            mdi = getattr(self.mw, "mdi", None)
            sw = mdi.activeSubWindow() if mdi is not None else None
            doc = getattr(sw.widget(), "document", None) if sw is not None else None
        return doc if doc is not None and getattr(doc, "image", None) is not None else None

    # ------------------------------------------------------------------ run
    def _run(self):
        if self._worker is not None:
            return
        doc = self._active_doc()
        if doc is None:
            QMessageBox.information(self, TITLES[self.kind], "Open or select an image view first.")
            return
        path = self.ed_ckpt.text().strip().strip('"')
        if not os.path.isfile(path):
            QMessageBox.warning(self, TITLES[self.kind], f"Checkpoint not found:\n{path}")
            return
        st = QSettings()
        st.setValue(f"ai5debug/{self.kind}_ckpt", path)
        st.setValue(f"ai5debug/{self.kind}_ema", self.cb_ema.isChecked())
        ctrl = tuple(round(sb.value(), 4) for sb in self.sp)
        pre = blend = None
        halo = 0.0
        if self.kind == "sharpen":
            for key, v in zip(("star", "neb", "corr"), ctrl):
                st.setValue(f"ai5debug/sharpen_{key}", v)
            st.setValue("ai5debug/sharpen_pre_on", self.cb_pre.isChecked())
            halo = round(self.sp_halo.value(), 4)
            st.setValue("ai5debug/sharpen_halo", halo)
            if self.cb_pre.isChecked():
                pre = self.ed_pre.text().strip().strip('"')
                if not os.path.isfile(pre):
                    QMessageBox.warning(self, TITLES[self.kind], f"Correct checkpoint not found:\n{pre}")
                    return
                st.setValue("ai5debug/sharpen_pre_ckpt", pre)
                ctrl = (ctrl[0], ctrl[1], 0.0)
        elif self.kind == "denoise":
            st.setValue("ai5debug/denoise_simple", self.sp_simple.value())
            for key, v in zip(("lum_fine", "lum_coarse", "col_fine", "col_coarse", "scale", "walking", "banding"), ctrl):
                st.setValue(f"ai5debug/denoise_{key}", v)
            self._dn_shown = ctrl                       # the name shows the scale in px
            st.setValue("ai5debug/denoise_blend", self.cb_blend.isChecked())
            if self.cb_blend.isChecked():               # the net gets the mode, L / colour amounts are blended
                f_on, c_on = float(max(ctrl[0], ctrl[2]) > 0), float(max(ctrl[1], ctrl[3]) > 0)
                blend = (max(ctrl[0], ctrl[1]), max(ctrl[2], ctrl[3]))
                ctrl = (f_on, c_on, f_on, c_on) + ctrl[4:]
            sc = math.log(ctrl[4] / DN_SCALE_LO) / math.log(DN_SCALE_HI / DN_SCALE_LO)    # dn_generator.scale_to_ctrl
            ctrl = ctrl[:4] + (round(sc, 4),) + ctrl[5:]
        engine = None
        if self.kind == "darkstar":
            st.setValue("ai5debug/darkstar_stars", self.cb_stars.isChecked())
            mono = self.ed_mono.text().strip().strip('"')
            if not os.path.isfile(mono):
                QMessageBox.warning(self, TITLES[self.kind], f"Mono checkpoint not found:\n{mono}")
                return
            st.setValue("ai5debug/darkstar_mono_ckpt", mono)
            st.setValue("ai5debug/darkstar_ckpt_t", time.time())       # _ds_start_ckpt: newer than this pick only
            st.setValue("ai5debug/darkstar_mono_ckpt_t", time.time())
            st.setValue("ai5debug/darkstar_path", self.cmb_path.currentData())
            engine = (mono, self.cmb_path.currentData())
        self._doc = doc
        self._ctrl = ctrl
        self._pre = pre
        self._dn_blended = blend is not None
        self._halo = halo
        w = _Worker(self.kind, path, self.cb_ema.isChecked(), doc.image, ctrl, self.cmb_dev.currentIndex() == 0, pre,
                    engine, blend, halo)
        w.progress.connect(self._on_progress)
        w.done.connect(self._on_done)
        w.failed.connect(self._on_failed)
        _LIVE.add(w)
        w.finished.connect(lambda w=w: _LIVE.discard(w))
        self._worker = w
        self.b_run.setEnabled(False)
        self.b_cancel.setEnabled(True)
        self.bar.setVisible(True)
        self.bar.setRange(0, 0)
        self.lbl_status.setText("Loading the checkpoint...")
        w.start()

    def _cancel(self):
        if self._worker is not None:
            self._worker.cancel()
            self.lbl_status.setText("Cancelling after the current tile...")

    def _finish(self):
        self._worker = None
        self.b_run.setEnabled(True)
        self.b_cancel.setEnabled(False)
        self.bar.setVisible(False)

    def _on_progress(self, i, n):
        if self._closed:
            return
        self.bar.setRange(0, n)
        self.bar.setValue(i)
        self.lbl_status.setText(f"Tile {i} / {n}")

    def _on_failed(self, msg):
        if self._closed:
            return
        self._finish()
        self.lbl_status.setText(f"Failed: {msg}" if msg != "cancelled" else "Cancelled.")

    def _on_done(self, out, stars, info):
        if self._closed:
            return
        self._finish()
        doc = self._doc
        step = info.split(",")[1].strip() if ", step " in info else ""
        if self.kind == "sharpen":
            name = ("AI5 Correct + Sharpen debug " if self._pre else "AI5 Sharpen debug ")
            name += "{0:g}/{1:g}/{2:g}".format(*self._ctrl) + (f", halo {self._halo:g}" if self._halo > 0 else "")
            name += f" ({step})" if step else ""
        elif self.kind == "denoise":
            c = self._dn_shown
            name = ("AI5 Denoise debug L {0:g}/{1:g} C {2:g}/{3:g} at {4:g} px, walk {5:g}, band {6:g}".format(*c)
                    + (", blended" if self._dn_blended else "") + (f" ({step})" if step else ""))
        elif " | " in info:                     # the engine path: 'hybrid: mono d3m/step... + colour d3c/step...'
            name = "AI5 Dark Star debug, " + info.split(" | ")[0]
        else:
            name = "AI5 Dark Star debug" + (f" ({step})" if step else "")
        try:
            doc.apply_edit(out, {"step_name": name}, step_name=name)
        except Exception as e:
            traceback.print_exc()
            self.lbl_status.setText(f"Could not apply the result: {e}")
            return
        if stars is not None and getattr(self, "cb_stars", None) is not None and self.cb_stars.isChecked():
            dm = self._docman()
            try:
                base = os.path.splitext(str(doc.display_name() if callable(getattr(doc, "display_name", None))
                                            else getattr(doc, "display_name", "image") or "image"))[0]
            except Exception:
                base = "image"
            if dm is not None:
                dm.open_array(stars, metadata={"bit_depth": "32-bit floating point",
                                               "is_mono": stars.ndim == 2 or stars.shape[-1] == 1},
                              title=f"{base}_AI5_stars")
        self.lbl_status.setText(f"Done: {info}")
        print(f"[ai5debug] {name}: {info}")

    def closeEvent(self, ev):
        self._closed = True
        if self._worker is not None:            # it finishes on its own (kept in _LIVE); its result is dropped
            self._worker.cancel()
        super().closeEvent(ev)
