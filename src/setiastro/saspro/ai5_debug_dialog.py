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
                  walking and banding. The dialog has no banding slider (Frank
                  2026-12-12; the mode nets always remove banding in Normal /
                  Walking and their banding input means nothing): the net is
                  given 0 there. The network's image output is the result.
                  The control count and width come from the checkpoint itself.
                  Mode nets (Frank 2026-12-12; n6 on: four trained modes:
                  Normal 1 1 1 1, Walking = that with walking 1, High freq
                  1 0 1 0, Low freq 0 1 0 1; luminance and colour are tied in
                  the net; those control values are only the modes' names
                  inside the net). The dialog has three options, one at a time
                  (Frank 2026-12-12: "Normal is just normal without any
                  frequency stuff. then if you want to enable frequency based
                  denoising normal goes to 0 and we do the frequency based
                  slider. walking would be yet a 3rd option where the others
                  are all 0"): Normal (the plain denoiser, trained noisy ->
                  clean) and Walking noise, each with a luminance and a colour
                  amount, and Frequency, whose fine sliders take a share of
                  what the High frequency mode removes and whose coarse sliders
                  of what the Low frequency mode removes (_dn_freq_weights,
                  _dn_mix; one network pass per mode needed; Normal is never
                  used there). Every amount acts on the luminance of what was
                  removed or on its colour (BT.601), in the network's stretch,
                  before the unstretch. No result is ever split into frequency
                  bands (Frank: the net itself must find the large blotchy
                  noise). "Older net" under Frequency = n1 - n4: the sliders
                  and walking are given to the net itself.
                  "Coarse only below SNR" (Frank 2026-12-13: "we probably
                  shouldnt be running low freq denoise on higher snr areas and
                  only on low snr areas where background blotchiness is
                  apparent"): the Low frequency mode's removal is taken only
                  where the smoothed, star-free signal stands less than that
                  many times the sky's own large-scale scatter above a fitted
                  smooth sky (_dn_snr_gate), fading out by twice that; 0 =
                  everywhere. The mask can be opened as a view.
                  Normal runs as the High frequency mode at 32 px, and "No
                  change above" keeps every mode but Low frequency from
                  changing the image above that size (Frank 2026-12-13, tile
                  bands at a strong stretch; DN_NORMAL_SCALE, DN_KEEP_ABOVE).
                  Banding is a fourth option (Frank the same day: "normal
                  may just need to be normal noise nothing else. then we have
                  a seperate mode for banding noise, then our frequency
                  seperated mode, then our walking mode"): the trained Normal
                  mode finds it, and only what runs along whole rows and
                  whole columns of the frame is removed (_dn_banding).
  AI5 Dust and    The dust net (G:/data/ai5_dust, runs/d1, d2, ...) through the
  Donut Remover   training scripts' own apply code (dust_apply_v2.py, imported
                  from that folder so there is one copy): each channel is
                  shrunk to a working width, put in noise units, and the net
                  writes a smooth map of the light the dust took (or added,
                  where a flat over-corrected). The image is divided by the
                  dust flat made from that map (or has the map added back:
                  Subtract). Meant for LINEAR images: no stretch, no tiling,
                  no pipeline of the engines below; 0.0 stays 0.0. Option
                  "three sizes agree": the map from three working widths, kept
                  only where they agree (d2 / d3 invent patches that change
                  with the size; real donuts do not). The map can be opened as
                  its own view (mid grey = nothing found, dark = dust shadow,
                  bright = light the dust added), drawn at +-3 sigma of the
                  frame's noise.

AI5 Super Resolution...   one checkpoint and a scale (2x, 3x, 4x): the image as the
                  Sharpen engine stretches it, a bicubic enlargement, then the
                  net (the scale is its control) takes out what the bicubic
                  left. The result is a larger image. See run_superres.

Pipeline (Sharpen, Dark Star, Denoise): each engine's own linear test, stretch and unstretch, so a
comparison with AI4 differs only by the network (Sharpen: sharpen_engine,
median - min < 0.08; Dark Star: darkstar_engine, < 0.125; Denoise:
denoise_engine, < 0.05, unstretched by the exact inverse; each channel's
median -> 0.25, back with the output's median mapped to the input's, the
minimum added back and clipped to [0, 1]); the
engines' tiling (5 px median border, 512 px tiles, 64 px overlap,
darkstar_engine's split and soft-blend stitch; AI5 Denoise has its own tiling,
large half-overlapped tiles, see DN_TILE_GPU), TLC 256; mono runs as R = G = B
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
from PyQt6.QtCore import QSettings, Qt, QThread, pyqtSignal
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
DS_TILE = 1024                        # Dark Star's tile (ai5_engine.darkstar_tile)
# AI5 Denoise has its own tiling, whatever CHUNK becomes: full-size tiles at steps of half a tile, blended with
# weights that fall to 0 at a tile's edges over half the tile, so the image is built from tile centres (_dn_starts,
# _dn_window, _dn_stitch); an image that fits one tile is one pass. Frank 2026-12-12, n6 at the engines' tiling
# (512 px tiles, 64 px overlap): "look at the tiling pattern you can see here ... it is very apparent". Measured on
# n6 30k (CPU, Polaris, a 1024 px tile against a 2048 px pass; large-scale difference x1000, pixel noise 12): a tile
# edge moves the net's answer by 3 - 8 within 256 px of it, ~1 at 256 - 384 px, 0.5 beyond. A 512 px tile has no
# pixel further than 256 px from an edge (Low freq: 19 - 43 everywhere in it), and a 64 px overlap hides none of
# that. The net was trained on 256 px tiles, where every pixel is near an edge. So: tiles as large as the device
# takes, and nothing used near a tile's edge unless it is the image's own edge.
# 2026-12-11 (n2) this was locked to 512 px tiles, because single passes of 640 / 768 px moved the Polaris glow;
# with n6 the 512 px tile is the worst size. When AI5 Denoise moves into the Cosmic Clarity dialog it must ignore
# that dialog's Chunk Size combo and use this tiling.
DN_TILE_GPU, DN_TILE_CPU = 1024, 2048
# Frank 2026-12-13, n7 Normal on his IC 434 HO stack at a strong stretch: "still shows tiling ... the tile not knowing
# the broader context it is sitting in so the brightness is shifting tile to tile slightly". Measured on that stack
# (2560 px dark crop, the tile grid moved by 256 px; change above 32 px in units of the fine noise, rms / p99):
# AI4 colour 0.003 / 0.015, n7 Normal 0.015 / 0.066, n6 Normal 0.042 / 0.166; the High frequency mode at 32 px:
# n7 0.003 / 0.016, n6 0.004 / 0.014, with the fine noise left as AI4's (0.054 / 0.042 against 0.048). So it is not
# the stitch or the pooling. The trained Normal mode removes banding and large-scale differences (row / column bars
# are 12 - 25 % of what it removes at 24 - 200 px, 4 % for AI4 and for High frequency), and a tile can only guess
# those; High frequency was trained to keep everything coarser than its scale, with no banding. Normal therefore
# runs as High frequency at DN_NORMAL_SCALE. Against clean truth (val_plain's Normal tiles, error left, his AI4
# pairs / our scenes): AI4 as SASpro runs it 0.137 / 0.245, n7 Normal as trained 0.078 / 0.158, n7 at 32 px
# 0.091 / 0.166, n6 at 32 px 0.099 / 0.155 (at 16 px the same within 0.01, but coarser grain is left as mottle).
DN_NORMAL_SCALE = 32.0
# ... and nothing but the Low frequency mode may change the image above DN_KEEP_ABOVE px: what a mode did at that
# size and above is undone (_dn_mix). On Frank's shrimp (walking noise added, truth known) the Walking mode ADDED
# large-scale error: above 30 px n6 left 1.21 x the input's, n7 1.30, AI4 Walking 1.02; with this rule 1.00 / 1.01,
# and the error left at all scales fell (n6 0.676 -> 0.664, n7 0.687 -> 0.670; AI4 Walking 0.660).
DN_KEEP_ABOVE = 32.0
# Banding, its own option (Frank 2026-12-13). A band runs the whole width (or height) of the frame, so it is never
# removed tile by tile: the trained Normal mode (the one that was taught banding) runs once, and of what it removed
# only the part that is the same along a whole row, then a whole column, is taken from the image (_dn_banding); the
# rest of that pass (its denoise, its large-scale changes, its tile bars) is thrown away. Nothing wider than
# DN_BAND_WINDOW lines is touched: known banding added to Frank's IC 434 HO stack (linear, whole frame, rows 0.5 x
# the fine noise; n6), banding left by width - line to line / 6 - 40 lines / wider than 40: window 65 -> 0.08 /
# 0.32 / 0.74, window 257 -> 0.08 / 0.42 / 1.64 (the net's guess at wide bands is as large as the band and only
# 0.74 correlated with it, so a wide window ADDS error). The trained mode per tile removed the same line-to-line
# part and ~30 % of the wide part, a different share in each tile (the bars).
# The fixed Normal already takes line-to-line banding with the fine noise (0.06 left); this option takes it and the
# bands up to DN_BAND_WINDOW lines without touching the grain.
DN_BAND_WINDOW = 65
# Wider bands (Frank 2026-12-13: "for the banding denoising, do you think it worth also running the banding blaster
# algorithm"). Banding Blaster (Georg Viehoever's CanonBandingReduction) moves every line's median to the global
# median: on a galaxy on plain sky it takes wide bands the net cannot (NGC 660 L, known banding added: 0.27 of it
# left, 0.44 of the wide part), but where nebula crosses the frame the line medians ARE the picture (IC 434 HO:
# 2.2 x the banding left, 1.07 x the fine noise of real signal removed). A band is the same number in every part
# of its line and real structure is not, so after the net's step the frame is cut into DN_BAND_STRIPS strips
# across the line, each strip's line medians are taken with Banding Blaster's highlight protection (pixels above
# the global median + 1 x its robust sigma do not vote), each strip loses its own running median over
# DN_BAND_WIDE lines, and only the MEDIAN ACROSS STRIPS is removed. Same test, rows left - all / line to line /
# wide: IC 434 net only 0.51 / 0.10 / 0.82, with this step 0.31 / 0.12 / 0.49 (0.06 x the noise taken from the
# clean frame); NGC 660 this step alone 0.26 / 0.11 / 0.42, as Banding Blaster. 0 = off.
DN_BAND_WIDE = 513
DN_BAND_STRIPS = 16
SHARPEN_SCRIPTS = r"G:\data\cc_sharpen_ai5\scripts"   # the far-spike rule is imported from here (spike_guard.py),
#                                                      and Dark Star's spike-leftover clean-up (ds_spike_clean.py)
DUST_RUNS = r"G:\data\ai5_dust\runs"                 # AI5 Dust and Donut Remover (d1, d2, ...)
DUST_SCRIPTS = r"G:\data\ai5_dust\scripts"           # its apply code is imported from here (dust_apply_v2.py)
DUST_WIDTH = 1152                                    # working width its checks ran at (trained on 640 - 1536 px frames)
DUST_WIDTH_WIDE = 2048                               # the optional second working width (as ai5_dust.DUST_WIDTH_WIDE)
PLANETARY_RUNS = r"C:\ai5_runs\ai5_planetary\runs"    # AI5 Planetary Sharpening (p1, ...): see run_planetary
SUPERRES_RUNS = r"C:\ai5_runs\ai5_superres\runs"      # AI5 Super Resolution (s1, ...): one net, the scale is its control
SR_SCALES = (2, 3, 4)                                # the one-hot order train_sr.py trained with
# Super Resolution tiles must start on the enlarged image's own s x s pixel blocks AND on the net's 16 px grid: the
# net undoes the enlargement block by block, and a tile that starts off that grid (the engines' 5 px border, an odd
# shift) gets the pattern doubled instead of removed (Frank 12-14: "the stars in ai5 look much blockier than ai4";
# measured: steps across block edges / inside blocks on stars 0.50 with the 5 px border, 1.0-1.15 aligned, truth 1.00).
# 48 = 16 x 3 is a multiple of 2, 3, 4 and 16; the tile step 512 - 80 = 432 = 9 x 48 as well.
SR_PAD, SR_OVERLAP = 48, 80
TITLES = {"sharpen": "AI5 Sharpen (debug)", "darkstar": "AI5 Dark Star (debug)", "denoise": "AI5 Denoise (debug)",
          "dust": "AI5 Dust and Donut Remover (debug)", "superres": "AI5 Super Resolution (debug)",
          "planetary": "AI5 Planetary Sharpening (debug)"}

_LIVE = set()           # running workers: kept alive here until finished, whatever the dialog does


class Cancelled(Exception):
    pass


# ----------------------------------------------------------------------------- checkpoints
def _is_correct_run(path: str) -> bool:
    """The correct-only nets live in runs/c1, runs/c2, ... and their follow-ups (runs/c7b)."""
    return re.fullmatch(r"c\d+[a-z]?", os.path.basename(os.path.dirname(path))) is not None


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
    elif kind == "dust":
        files = glob.glob(os.path.join(DUST_RUNS, "*", "step*.pt"))
    elif kind == "superres":
        files = glob.glob(os.path.join(SUPERRES_RUNS, "*", "step*.pt"))
    elif kind == "planetary":
        files = glob.glob(os.path.join(PLANETARY_RUNS, "*", "step*.pt"))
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
    dust = glob.glob(os.path.join(DUST_RUNS, "*_console.txt"))           # the dust trainer logs beside its run folders
    up = os.path.dirname
    proj_of = lambda f: up(up(f)) if f in dust else up(up(up(f)))        # that run's own project: its PAUSE file
    # only that run's own PAUSE file (<project>/PAUSE) counts: one trainer can hold another paused while it trains
    # (run_d2.sh keeps ai5_denoise/PAUSE for all of d2), and any PAUSE silenced the warning for every run
    logs = [f for f in logs + dust if time.time() - os.path.getmtime(f) <= 180
            and not os.path.exists(os.path.join(proj_of(f), "PAUSE"))]
    if not logs:
        return ""
    newest = max(logs, key=os.path.getmtime)
    age = time.time() - os.path.getmtime(newest)
    run = os.path.basename(newest)[:-len("_console.txt")] if newest in dust else os.path.basename(up(newest))
    proj = proj_of(newest)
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
        def __init__(self, width=32, enc_blk_nums=(2, 4, 6, 8), dec_blk_nums=(2, 2, 2, 2), middle_blk_num=4, stem=1):
            super().__init__()
            self.refiner = None
            # stem 2 (a Lite net): the picture goes in as 12 channels at half size (a pixel-unshuffle, nothing is
            # lost), the trunk works there and both heads come back through a pixel-shuffle. 1 = the released layout.
            self.stem = int(stem)
            k = 3 * self.stem * self.stem
            self.embed = nn.Sequential(nn.Linear(n_ctrl, emb), nn.SiLU(), nn.Linear(emb, emb), nn.SiLU())
            self.intro = nn.Conv2d(k, width, 3, padding=1)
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
            self.ending = nn.Conv2d(width, k, 3, padding=1)
            self.ending_stars = nn.Conv2d(width, k, 3, padding=1)

        def forward(self, x, ctrl):
            e = self.embed(ctrl)
            y = self.intro(x if self.stem == 1 else F.pixel_unshuffle(x, self.stem))
            skips = []
            for enc, down in zip(self.encoders, self.downs):
                y = enc(y, e)
                skips.append(y)
                y = down(y)
            y = self.middle(y, e)
            for up, dec in zip(self.ups, self.decoders):
                y = up(y) + skips.pop()
                y = dec(y, e)
            if self.stem == 1:
                out, st = x + self.ending(y), self.ending_stars(y)
            else:
                out = x + F.pixel_shuffle(self.ending(y), self.stem)
                st = F.pixel_shuffle(self.ending_stars(y), self.stem)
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
        from setiastro.saspro.cosmicclarity_engines.ai5_engine import _ai5_layout
        net = _ai5net_class(torch, n_ctrl)(**_ai5_layout(sd))     # width, block counts, stem: as the file has them
        if kind == "darkstar":
            head = (ck.get("head") if isinstance(ck, dict) else None) or "star"
    else:
        net = _build_darkstar_nafnet_model(torch)(in_ch=3, out_ch=3, width=32, enc_blk_nums=(2, 4, 6, 8),
                                                  dec_blk_nums=(2, 2, 2, 2), middle_blk_num=4)
    net.load_state_dict(sd, strict=True)
    net = net.eval().to(dev)
    stem = int(getattr(net, "stem", 1))
    set_tlc(net, TLC // stem)                           # a half-resolution trunk: the same window in picture pixels
    net.ds_head = head
    # AI5 Denoise: which mode labels the net was trained with (train_dn.py writes it; None = n6 and earlier)
    net.dn_scheme = ck.get("scheme") if isinstance(ck, dict) else None
    step = None
    if isinstance(ck, dict):
        step = ck.get("step") or (ck.get("ai5_darkstar") or {}).get("step") or (ck.get("poc") or {}).get("iter")
    # the run folder too (c2, s1, DS6_a ...): every run names its files step*.pt / last.pt
    run = os.path.basename(os.path.dirname(path))
    return net, (f"{run}/{os.path.basename(path)}" + (f", step {step}" if step is not None else "") + f", {which}"
                 + (f", AI5 head '{head}'" if head else "")
                 + (f", half-resolution trunk (stem {stem})" if stem > 1 else "")
                 + (", one switch per mode" if (kind == "denoise" and net.dn_scheme == "plain") else ""))


# ----------------------------------------------------------------------------- inference
def _pad16(t):
    h, w = t.shape[:2]
    ph, pw = (-h) % 16, (-w) % 16
    if not (ph or pw):
        return t, h, w
    mode = "reflect" if min(h, w) > max(ph, pw) else "edge"
    return np.pad(t, ((0, ph), (0, pw), (0, 0)), mode=mode), h, w


# AI5 Denoise, mode nets (n6 on): the trained modes as (luma fine, luma coarse, colour fine, colour coarse, walking)
_DN_MODES = {"high": (1.0, 0.0, 1.0, 0.0, 0.0), "low": (0.0, 1.0, 0.0, 1.0, 0.0),
             "normal": (1.0, 1.0, 1.0, 1.0, 0.0), "walking": (1.0, 1.0, 1.0, 1.0, 1.0)}
_DN_LUMA = (0.299, 0.587, 0.114)                        # BT.601


def _dn_scale_ctrl(px):
    """The net's scale control (0 - 1) for a fine / coarse split at px (dn_generator.scale_to_ctrl)."""
    return round(math.log(float(px) / DN_SCALE_LO) / math.log(DN_SCALE_HI / DN_SCALE_LO), 4)


def _dn_mode_ctrl(mode, ctrl, scheme, trained=False):
    """The seven controls an AI5 Denoise net takes for one trained mode. ctrl: the dialog's values (the scale is
    ctrl[4]). Normal is the High frequency mode at DN_NORMAL_SCALE (see there) for every net; trained = True gives
    the Normal mode as the net was trained, for comparison (it shows tile bands).
    n6: the fine / coarse / walking settings of _DN_MODES. 'plain' nets (n7 on, the clean retrain; Frank
    2026-12-12: "Normal is just normal without any frequency stuff. then if you want to enable frequency based
    denoising normal goes to 0 and we do the frequency based slider. walking would be yet a 3rd option where the
    others are all 0"): one switch per option, the others all 0 - Normal is the last control, Walking the sixth,
    High / Low are fine / coarse with the scale."""
    if mode == "normal" and not trained:
        return (1.0, 0.0, 1.0, 0.0, _dn_scale_ctrl(DN_NORMAL_SCALE), 0.0, 0.0)
    if scheme == "plain":
        if mode == "normal":
            return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)
        if mode == "walking":
            return (0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0)
        return _DN_MODES[mode][:4] + (float(ctrl[4]), 0.0, 0.0)
    return _DN_MODES[mode][:4] + (ctrl[4], _DN_MODES[mode][4]) + tuple(ctrl[6:])


def _dn_freq_weights(lum_fine, lum_coarse, col_fine, col_coarse):
    """AI5 Denoise, the Frequency option: the fine sliders are the share taken of what the High frequency mode removes
    (luminance, colour), the coarse sliders of what the Low frequency mode removes. Normal is never used (Frank
    2026-12-12: "if you want to enable frequency based denoising normal goes to 0 and we do the frequency based
    slider ... that is how the net was trained"). -> {mode: (luminance share, colour share)}, only the modes that are
    needed: one network pass each, their removals added (_dn_mix), so fine 1 / coarse 1 takes both whole.
    Same day, before this: the dialog gave the net coarse = 1 for any value above 0 (Frank: coarse 0.10 and 1.00 came
    out pixel identical), then it mixed Normal in for the amount fine and coarse share. Nothing here splits a result
    into frequency bands (his rule: the net itself must find the large blotchy noise): both are whole results of
    trained modes."""
    lf, lc, cf, cc = (float(min(max(v, 0.0), 1.0)) for v in (lum_fine, lum_coarse, col_fine, col_coarse))
    out = {}
    if lf > 1e-6 or cf > 1e-6:
        out["high"] = (lf, cf)
    if lc > 1e-6 or cc > 1e-6:
        out["low"] = (lc, cc)
    return out


def _dn_sky_fit(small, ok):
    """A smooth sky under a small, star-free, smoothed image: a 2nd-order surface fitted to its LOWER side (points
    more than 1 sigma of the residuals above the fit are dropped, 12 rounds), so a gradient is sky and nebula is not."""
    h, w = small.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    u, v = xx / max(w - 1, 1) - 0.5, yy / max(h - 1, 1) - 0.5
    A = np.stack([np.ones_like(u), u, v, u * u, u * v, v * v], -1).reshape(-1, 6)
    z = small.reshape(-1).astype(np.float64)
    ok = ok.reshape(-1)
    if int(ok.sum()) < 24:
        return np.full((h, w), float(np.median(z)), np.float32)
    keep = ok.copy()
    fit = np.full(z.shape, float(np.median(z[keep])))
    for _ in range(12):
        if int(keep.sum()) < 24:
            break
        fit = A @ np.linalg.lstsq(A[keep], z[keep], rcond=None)[0]
        r = z - fit
        sd = 1.4826 * float(np.median(np.abs(r[keep] - np.median(r[keep])))) + 1e-9
        keep = ok & (r < sd) & (r > -3.0 * sd)
    return fit.reshape(h, w).astype(np.float32)


def _dn_snr_gate(x, limit, smooth=16.0, open_px=21):
    """Where the Low frequency mode may work (Frank 2026-12-13: "for low frequency noise, maybe size is only half the
    issue, maybe snr is the other, we probably shouldnt be running low freq denoise on higher snr areas and only on
    low snr areas where background blotchiness is apparent").
    x: the network's input (HWC, its own stretch). -> (weight HW, 0 - 1: 1 = the Low frequency mode's removal is taken
    whole there, 0 = none of it; the share of the frame with weight above 0.5; the blotch amplitude used, as a share
    of the fine noise).
    Signal: the luminance with the stars opened away (open_px) and smoothed over `smooth` px, above a fitted smooth
    sky (_dn_sky_fit: a gradient is not read as signal; 0.0 = no data is left out). Noise: the sky's own scatter at
    that scale, from the side of it that lies below the fit: the blotchiness itself. Weight 1 while the signal is
    below `limit` x that, falling smoothly to 0 at twice that. On real masters (Iris, M83, Wizard, Soul) a limit of 3
    keeps the sky and drops the galaxy, the nebula and the bright stars' surroundings."""
    import cv2
    Y = (np.asarray(x, np.float32) @ np.array(_DN_LUMA, np.float32)).astype(np.float32)
    H, W = Y.shape
    valid = Y > 0
    if not valid.any():
        return np.ones((H, W), np.float32), 1.0, 0.0
    fine = (Y - cv2.GaussianBlur(Y, (0, 0), 1.5))[valid]
    sig = 1.4826 * float(np.median(np.abs(fine - np.median(fine)))) + 1e-6
    Yo = cv2.morphologyEx(cv2.GaussianBlur(Y, (0, 0), 2.0), cv2.MORPH_OPEN,
                          cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(open_px), int(open_px))))
    Ys = cv2.GaussianBlur(Yo, (0, 0), float(smooth))
    ws = min(W, 96)
    hs = max(2, int(round(H * ws / W)))
    small = cv2.resize(Ys, (ws, hs), interpolation=cv2.INTER_AREA)
    ok = cv2.resize(valid.astype(np.float32), (ws, hs), interpolation=cv2.INTER_AREA) > 0.99
    sky = cv2.resize(_dn_sky_fit(small, ok), (W, H), interpolation=cv2.INTER_CUBIC)
    r = (Ys - sky)[valid]
    neg = r[r < 0]
    blotch = float(np.sqrt((neg.astype(np.float64) ** 2).mean())) + 1e-9 if neg.size > 100 else sig
    t = np.clip(((Ys - sky) / blotch - float(limit)) / max(float(limit), 1e-6), 0.0, 1.0)
    w = (1.0 - t * t * (3.0 - 2.0 * t)).astype(np.float32)
    return w, float((w > 0.5).mean()), blotch / sig


def _dn_run_median(p, win):
    """Running median of a line profile p over win entries (mirrored ends)."""
    win = int(min(win, 2 * (len(p) // 2) - 1)) | 1
    if win < 3:
        return np.full_like(p, np.median(p))
    q = np.pad(p, win // 2, mode="reflect")
    return np.median(np.lib.stride_tricks.sliding_window_view(q, win), axis=1).astype(p.dtype)


def _dn_band_agree(img, strips=DN_BAND_STRIPS, window=DN_BAND_WIDE, protect=1.0):
    """img HW, NaN = no vote. -> one number per ROW: what the strips across the row agree on (see DN_BAND_WIDE)."""
    h, w = img.shape
    strips = int(max(1, min(strips, w // 64)))
    with np.errstate(all="ignore"):
        gmed = float(np.nanmedian(img))
        rs = float(1.4826 * np.nanmean(np.abs(img - gmed)))
        a = np.where(img > gmed + protect * rs, np.nan, img) if (protect and rs > 0) else img
        edges = np.linspace(0, w, strips + 1).astype(int)
        prof = []
        for s in range(strips):
            p = np.nanmedian(a[:, edges[s]:edges[s + 1]], axis=1).astype(np.float32)
            ok = np.isfinite(p)
            if ok.sum() < max(8, h // 4):                # a strip of stars or no data: it has no say
                continue
            if not ok.all():
                p[~ok] = np.interp(np.flatnonzero(~ok), np.flatnonzero(ok), p[ok])
            prof.append(p - _dn_run_median(p, window))
    if len(prof) < 3:
        return np.zeros(h, np.float32)
    return np.median(np.array(prof), axis=0).astype(np.float32)


def _dn_banding(x, out, window=DN_BAND_WINDOW, wide=None):
    """x = the image (HWC), out = a net's result on it. -> (x minus the whole-line part of x - out, note): per
    channel the median of what was removed along each whole row, then along each whole column, each less its own
    running median over window lines. Then (wide lines, default DN_BAND_WIDE; 0 = off) the wider bands that every
    part of a line agrees on, _dn_band_agree. The result differs from x by one number per row and one per column
    only. Pixels that are exactly 0 (no data) stay 0 and do not vote."""
    wide = DN_BAND_WIDE if wide is None else wide
    res = np.array(x, np.float32, copy=True)
    amp, amp_w = [], []
    for ch in range(x.shape[2]):
        r_img = (x[..., ch] - out[..., ch]).astype(np.float32)
        nodata = x[..., ch] == 0.0
        if nodata.any():
            r_img = np.where(nodata, np.nan, r_img)
            line = lambda a, ax: np.nan_to_num(np.nanmedian(a, axis=ax))
        else:
            line = lambda a, ax: np.median(a, axis=ax)
        with np.errstate(all="ignore"):
            r = line(r_img, 1).astype(np.float32)
            r -= _dn_run_median(r, window)
            k = line(r_img - r[:, None], 0).astype(np.float32)
            k -= _dn_run_median(k, window)
        res[..., ch] -= r[:, None] + k[None, :]
        if wide and wide > window:
            v = np.where(nodata, np.nan, res[..., ch]) if nodata.any() else res[..., ch]
            rw = _dn_band_agree(v, window=wide)
            kw = _dn_band_agree((v - rw[:, None]).T, window=wide)
            res[..., ch] -= rw[:, None] + kw[None, :]
            amp_w.append((float(rw.std()), float(kw.std())))
        if nodata.any():
            res[..., ch][nodata] = 0.0
        amp.append((float(r.std()), float(k.std())))
    note = (", Banding: whole lines only; found rows " + " / ".join(f"{1e4 * a[0]:.2f}" for a in amp)
            + ", columns " + " / ".join(f"{1e4 * a[1]:.2f}" for a in amp) + " (rms x 1e-4, per channel)"
            + ((f"; wider bands up to {int(wide)} lines, agreed by {DN_BAND_STRIPS} strips: rows "
                + " / ".join(f"{1e4 * a[0]:.2f}" for a in amp_w) + ", columns "
                + " / ".join(f"{1e4 * a[1]:.2f}" for a in amp_w)) if amp_w else ""))
    return np.clip(res, 0.0, 1.0), note


def _dn_lowpass(d, sigma):
    """d (HWC float32) blurred by a Gaussian of sigma px, on a grid shrunk by sigma / 8 (the result is smooth: the
    same within rounding, at a hundredth of the cost on a 60 MP image)."""
    import cv2
    h, w = d.shape[:2]
    f = max(1, int(sigma // 8))
    p = int(math.ceil(3.0 * sigma / f)) * f             # mirrored margin: the image's edges are blurred as inside
    if f == 1 or min(h, w) <= p + 1:
        return cv2.GaussianBlur(d, (0, 0), float(sigma)).reshape(d.shape)
    big = cv2.copyMakeBorder(d, p, p + (-h) % f, p, p + (-w) % f, cv2.BORDER_REFLECT_101)
    H, W = big.shape[:2]
    small = cv2.resize(big, (W // f, H // f), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), float(sigma) / f)
    big = cv2.resize(small, (W, H), interpolation=cv2.INTER_CUBIC)
    return np.ascontiguousarray(big[p:p + h, p:p + w]).reshape(d.shape)


def _dn_mix(x, outs, weights, gate=None, keep_above=0.0):
    """x = the network's input, outs = {mode: its result on x} (HWC, the network's own stretch), weights =
    {mode: (luminance share, colour share)}. out = x + sum over the modes of [wL x luminance(result - x) + wC x colour(result - x)]
    (Frank 2026-12-12: "L vs color we dont need to train on actually. if we are removing l or color we just run the
    denoiser on that specific part and blend them back."). One mode at 1 / 1 returns its result itself.
    gate (HW, 0 - 1, _dn_snr_gate): the share of the LOW frequency mode's removal taken at each pixel; other modes are
    not touched by it.
    keep_above (px, 0 = off; DN_KEEP_ABOVE): what any mode but Low frequency did at that size and above is undone
    (its change loses the part blurred by that sigma), so a tile cannot shift in brightness against its neighbours."""
    keep = float(keep_above or 0.0)
    if len(weights) == 1:
        name, (wl, wc) = next(iter(weights.items()))
        if (abs(wl - 1.0) < 1e-6 and abs(wc - 1.0) < 1e-6 and (gate is None or name != "low")
                and (keep <= 0 or name == "low")):
            return outs[name]
    out = np.array(x, np.float32, copy=True)
    k = np.array(_DN_LUMA, np.float32)
    for name, (wl, wc) in weights.items():
        d = (outs[name] - x).astype(np.float32)
        if keep > 0 and name != "low":
            d -= _dn_lowpass(d, keep)
        luma = (d @ k)[..., None]
        d = float(wl) * luma + float(wc) * (d - luma)
        out += d * gate[..., None] if (gate is not None and name == "low") else d
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def _dn_starts(n, t):
    """AI5 Denoise tiling: tile starts along an axis of n px for t px tiles. One tile when it fits, else full-size
    tiles at even steps of at most half a tile, the first at 0 and the last ending at n (no short tile at the far
    edge: a short tile is all edge)."""
    if n <= t:
        return [0]
    k = int(math.ceil((n - t) / (t // 2))) + 1
    return sorted({int(round(i * (n - t) / (k - 1))) for i in range(k)})


def _dn_window(n, lo_edge, hi_edge):
    """AI5 Denoise tiling: the blend weight along one axis of an n px tile. 1 at the centre, falling to ~0 at an edge
    over half the tile (raised cosine); a side that is the image's own edge keeps weight 1."""
    k = (np.arange(n, dtype=np.float32) + 0.5) / n
    cw = (0.5 - 0.5 * np.cos(2.0 * np.pi * k)).astype(np.float32)
    w = np.ones(n, np.float32)
    h = n // 2
    if not lo_edge:
        w[:h] = cw[:h]
    if not hi_edge:
        w[n - h:] = cw[n - h:]
    return np.maximum(w, 1e-4)


def _dn_tiles(img, t):
    """AI5 Denoise tiling: [(tile view, row, column)] of img (HWC) for t px tiles, see DN_TILE_GPU."""
    return [(img[i:i + t, j:j + t], i, j) for i in _dn_starts(img.shape[0], t) for j in _dn_starts(img.shape[1], t)]


def _dn_accum_start(shape):
    """AI5 Denoise tiling: empty accumulators for one image of shape (H, W, C)."""
    H, W = shape[:2]
    C = shape[2] if len(shape) > 2 else 1
    return np.zeros((H, W, C), np.float32), np.zeros((H, W, 1), np.float32)


def _dn_accum_tile(acc, wt, y, i, j):
    """AI5 Denoise tiling: blend one tile into the accumulators, same weights as _dn_stitch."""
    H, W = acc.shape[:2]
    th, tw = y.shape[:2]
    w2 = (_dn_window(th, i == 0, i + th >= H)[:, None] * _dn_window(tw, j == 0, j + tw >= W)[None, :])[..., None]
    acc[i:i + th, j:j + tw] += y * w2
    wt[i:i + th, j:j + tw] += w2


def _dn_stitch(outs, shape):
    """AI5 Denoise tiling: the tiles' results [(result, row, column)] blended into one image of shape (H, W, C)."""
    acc, wt = _dn_accum_start(shape)
    for y, i, j in outs:
        _dn_accum_tile(acc, wt, y, i, j)
    return acc / wt


# Colour, linear data: the Sharpen engine stretches each channel by its own median above ONE global minimum, so
# channels whose backgrounds differ get different curves and a star's profile differs per channel in the stretched
# image the net sees. Sharpen then turns stars magenta and digs holes round them, and Dark Star cannot repair that
# afterwards (Frank 2026-12-13: "if you run sharpen and denoise first then dark star it is a mess"). Measured on
# his NGC 660 RGB (medians R 0.008 / G 0.023 / B 0.021), pixels within 45 px of a bright star more than 3 sigma
# below Dark Star's own result on the unsharpened image: G 34 %, B 13 % as stacked; 0.0 % / 0.1 % with the
# backgrounds made equal first. So for these kinds each channel is mapped x -> 1 - (1 - x) * k before the stretch
# (k puts its median on the highest channel median; 1.0 stays 1.0, nothing clips) and mapped back exactly after
# the unstretch: the image keeps its own backgrounds and colour.
# Denoise has the same flaw (one global minimum, a curve per channel): on the same crop it leaves green specks in
# the sky and Dark Star after it is off on 14 % (G) / 8 % (R) of those pixels; 0.3 % / 0.4 % equalised.
EQ_BG_KINDS = ("sharpen", "denoise")


def _eq_backgrounds(x):
    """x HWC in 0..1 -> (x with equal channel medians, k per channel or None when they already are)."""
    med = np.median(x.reshape(-1, x.shape[-1]), axis=0).astype(np.float64)
    ref = float(med.max())
    if not (ref < 0.5 and ref - float(med.min()) > 1e-6):
        return x, None
    k = ((1.0 - ref) / (1.0 - med)).astype(np.float32)
    return (1.0 - (1.0 - x) * k).astype(np.float32), k


# 0.0 = no-data in SASpro (the border of an uncropped registered stack, a clipped trail). The engines stretch from
# the frame MINIMUM, so one such pixel changes what every net is given: on Frank's NGC 660 L the sky noise is 0.04
# in the net's units as the master is and 0.0005 with a single 0.0 pixel (measured 12-14: Denoise then leaves 90 % of
# the fine noise instead of 2 %, Dark Star leaves a bump on 13 of 58 stars instead of 0, Sharpen's stars change).
# Every AI5 net was trained, tested and judged on masters without such pixels. So for the engines those pixels take
# their channel's median (the frame's minimum and median are then those of the real pixels), and get 0.0 back after.
NODATA_FILL = True


def _fill_nodata(x):
    """x: HW or HWC float32. -> (x with its no-data pixels (0.0 in every channel) at each channel's median of the
    others, their HW mask), or (x, None) when there are none, or nothing else."""
    # The rule, and when 0.0 is an ordinary value in a frame (a clipped sky, a disc on black: nothing is filled),
    # live in _stretch_guard, shared with the AI4 engines.
    if not NODATA_FILL:
        return x, None
    from setiastro.saspro.cosmicclarity_engines._stretch_guard import fill_nodata
    return fill_nodata(x)


# The bright-star pass: a TEST option of this dialog (2026-12-17), not in the engine and not judged by Frank yet.
# At the engine's stretch (sky at 0.25) a bright star sits at 0.98 - 1.0. The nets are good to about 0.001 there
# and the unstretch multiplies that by up to 1000: a saturated core comes back as speckle, and Sharpen takes 60 %
# of a bright star's light (measured on a user's NGC 6819 frame and on Frank's NGC 660 L and Soul crops; the
# released nets do the same). Run with the sky at BRIGHT_SKY the same nets treat those stars properly, but faint
# halos worse. So: both runs, and the pixels that are near white at the engine's stretch (BRIGHT_LO .. BRIGHT_HI,
# the largest of the channels) are taken from the dark run. Under 1 % of a frame.
BRIGHT_SKY = 0.02
BRIGHT_LO, BRIGHT_HI = 0.96, 0.99


def bright_weight(img):
    """HW float32, 1 where the dark run's result is used, or None when there is nothing to do (the image is not
    linear by the run's own test, or it holds no pixel near white)."""
    import cv2
    from setiastro.saspro.cosmicclarity_engines import sharpen_engine as se
    a = np.asarray(img, np.float32)
    mono = a.ndim == 2 or a.shape[2] == 1
    x = np.repeat(a.reshape(a.shape[0], a.shape[1], 1), 3, 2) if mono else np.ascontiguousarray(a[..., :3])
    x, _ = _fill_nodata(np.clip(x, 0.0, 1.0))
    if not float(np.median(x - float(np.min(x)))) < 0.08:
        return None
    s = se.stretch_image_unlinked_rgb(x, 0.25)[0].max(2)
    r = np.clip((s - BRIGHT_LO) / (BRIGHT_HI - BRIGHT_LO), 0.0, 1.0)
    if not r.any():
        return None
    return cv2.GaussianBlur((r * r * (3.0 - 2.0 * r)).astype(np.float32), (0, 0), 1.5)


def bright_merge(out, dark, w):
    """out and dark: two results like the image (HW, HW1 or HWC); w from bright_weight."""
    o, d = np.asarray(out, np.float32), np.asarray(dark, np.float32)
    ww = w if o.ndim == 2 else w[..., None]
    return np.ascontiguousarray(o + ww * (d - o), np.float32)


def run_model(kind, path, ema, img, ctrl, use_gpu, progress=lambda i, n: None, cancelled=lambda: False, pre=None,
              blend=None, gate=None, keep_above=DN_KEEP_ABOVE, normal_trained=False, banding=False, equalize=None,
              spike_rule=False, star_colour=False, star_light=False, status=lambda text: None, round_stars=False,
              round_final=False, sky=0.25):
    """img: the view's image (HW, HW1 or HWC float). -> (result like img, star layer or None, info).
    sky (Sharpen, linear images): the level the stretch brings the sky to. 0.25 is the engine's. The bright-star
    pass (a TEST option of this dialog, see bright_weight) runs the same nets a second time at BRIGHT_SKY.
    pre (Sharpen only): a correct-only checkpoint, run over the whole image at 0 / 0 / 1 first (same stretch).
    blend (Denoise mode nets only): {mode: (luminance share, colour share)}; every mode in it is
    run on the input (ctrl gives the scale and banding values) and _dn_mix combines the results.
    gate (Denoise, with the Low frequency mode in blend): the SNR limit of _dn_snr_gate, in units of the sky's own
    large-scale scatter; the second result is then the mask (HW, 1 = Low frequency denoise applied) in place of a
    star layer.
    keep_above (Denoise mode nets, px, 0 = off): see DN_KEEP_ABOVE. normal_trained: the Normal mode as the net was
    trained, not the High frequency mode at DN_NORMAL_SCALE. banding (with blend = the trained Normal mode): the
    Banding option, see DN_BAND_WINDOW - the result is the image less the whole-line part of what that pass removed.
    equalize: equal channel backgrounds for the net (see EQ_BG_KINDS); None = the kind's default.
    spike_rule (Sharpen): after the net, the faint far ends of diffraction spikes get back what the Sharpen pass was
    given (SHARPEN_SCRIPTS/spike_guard.py). The nonstellar control thins a 2 - 5 sigma spike to a 3 px crest that
    follows the noise (Frank 12-13: the spikes "wobble"); a tile cannot tell that line from a filament, the whole
    frame can (bright stars, a cross of opposite arms at the same angles). No cross found = nothing changes.
    star_colour (Sharpen, colour images): each star keeps the colour the Sharpen pass was given; the net decides only
    how much light each pixel gains or loses (ai5_star_colour.keep_colour, with the net's own star layer as the
    mask). On a faint linear image the channels of one star leave the net with very different gains (Frank 12-14:
    peach stars came out with white cores and magenta halos). Nothing outside the star layer changes.
    star_light (Sharpen, LINEAR images, mono or colour; includes the star colour rule on colour): a star may not
    gain more light than it lost; the net's gains are only ever cut, never raised, and a star near clipping going
    in is left to the net (keep_colour's light=True; Frank 12-14: "a version that conserves star light ... only on
    faint stars"). Without it the light inside 14 px of a star grows 20 - 35 % on a faint linear frame. Off by
    default: it lowers the sharpened cores, which he has not judged yet."""
    from setiastro.saspro.runtime_torch import import_torch
    from setiastro.saspro.cosmicclarity_engines import sharpen_engine as se
    from setiastro.saspro.cosmicclarity_engines import darkstar_engine as ds
    from setiastro.saspro.cosmicclarity_engines import denoise_engine as de
    from setiastro.saspro.cosmicclarity_engines.darkstar_engine import (add_border, remove_border,
                                                                         split_image_into_chunks_with_overlap,
                                                                         SoftBlendAccum)
    t0 = time.time()
    torch = import_torch(prefer_cuda=bool(use_gpu), prefer_xpu=False, prefer_dml=False, status_cb=print)
    dev = torch.device("cuda" if use_gpu and torch.cuda.is_available() else "cpu")
    a = np.asarray(img, np.float32)
    mono = a.ndim == 2 or a.shape[2] == 1
    x = np.repeat(a.reshape(a.shape[0], a.shape[1], 1), 3, 2) if mono else np.ascontiguousarray(a[..., :3])
    x = np.clip(x, 0.0, 1.0)                            # both engines clip their input first
    x, nodata = _fill_nodata(x)                         # 0.0 = no-data stays out of the stretch (NODATA_FILL)

    # Each engine's own linear test, stretch and unstretch, so AI4 and AI5 differ only by the network.
    # Sharpen: sharpen_engine (median - min < 0.08, one global min); Dark Star: darkstar_engine (< 0.125,
    # per-channel min). Was the exact inverse + min, unclipped: stretched 1.0 came back as 1 + min (> 1), and
    # the view treats max > 1 as HDR and rescales the whole display (Frank 2026-12-08, hiddengalaxy max 1.051).
    linear = float(np.median(x - float(np.min(x)))) < {"sharpen": 0.08, "denoise": 0.05}.get(kind, 0.125)
    xs, eq = x, None                                    # xs = what the engine stretches; x stays the image itself
    if linear and not mono and (kind in EQ_BG_KINDS if equalize is None else equalize):
        xs, eq = _eq_backgrounds(x)
    if linear:
        if kind == "sharpen":
            s, mn, meds, used = se.stretch_image_unlinked_rgb(xs, sky)
        elif kind == "denoise":                         # denoise_rgb01: < 0.05, one global min
            s, mn, meds = de.stretch_image_unlinked(xs, 0.25)
        else:
            s, mn, meds = ds.stretch_image_unlinked_rgb(xs, 0.25)
    else:
        s = x
    s = np.ascontiguousarray(s, np.float32)

    # passes: (network kind, checkpoint, controls); the optional Correct net runs first, the result feeds the next
    passes = [("sharpen", pre, (0.0, 0.0, 1.0))] if (pre and kind == "sharpen") else []
    if kind != "denoise":
        blend = None
    modes = list(blend) if blend else []                # Denoise mode nets: one pass per trained mode, each on the input
    if modes:
        passes += [(kind, path, _DN_MODES[m][:4] + (ctrl[4], _DN_MODES[m][4]) + tuple(ctrl[6:])) for m in modes]
    else:
        passes.append((kind, path, tuple(ctrl)))
    s_in = s                                            # the network's input: every Denoise mode pass starts from it
    mode_out = {}
    chunk = CHUNK
    dn = kind == "denoise"                              # its own tiling, see DN_TILE_GPU
    if dn:
        chunk = DN_TILE_GPU if dev.type == "cuda" else DN_TILE_CPU
        n_tiles = len(_dn_tiles(s, chunk))
    else:
        n_tiles = len(split_image_into_chunks_with_overlap(add_border(s, BORDER), chunk, OVERLAP))
    descs = []
    s_last_in = s                                       # what the last pass is given (after Correct, when it runs)
    want_light = bool(star_light) and kind == "sharpen" and linear and not modes    # star light: linear images only
    want_heads = kind == "sharpen" and not modes and ((bool(star_colour) and not mono) or want_light)
    star_heads = []                                     # per pass: the net's star layer, stitched like the image
    given_cache = []

    def sharpen_given():                                # what the Sharpen pass was given, in the image's own units
        if not given_cache:
            g = x                                       # no Correct pass: Sharpen was given the image itself
            if len(passes) > 1:                         # after Correct: its result, brought back like the output
                g = np.array(s_last_in, np.float32)
                if linear:
                    g = se.unstretch_image_unlinked_rgb(g, meds, mn, False, used_meds=used, target_median=sky)
                g = np.clip(g, 0.0, 1.0)
                if eq is not None:
                    g = np.clip(1.0 - (1.0 - g) / eq, 0.0, 1.0)
            given_cache.append(np.ascontiguousarray(g, np.float32))
        return given_cache[0]

    def given_windows(wins):                            # the same, for a few equal windows of a large frame only
        g = np.concatenate([np.array(s_last_in[y0:y1, x0:x1], np.float32) for (y0, y1, x0, x1) in wins], 0)
        if linear:
            g = se.unstretch_image_unlinked_rgb(g, meds, mn, False, used_meds=used, target_median=sky)
        g = np.clip(g, 0.0, 1.0)
        if eq is not None:
            g = np.clip(1.0 - (1.0 - g) / eq, 0.0, 1.0)
        hh = wins[0][1] - wins[0][0]
        return [np.ascontiguousarray(g[q * hh:(q + 1) * hh], np.float32) for q in range(len(wins))]

    # round_stars / round_final: as ai5_engine.run_model's (cosmicclarity_engines/ai5_round.py; Frank 12-17: "yes wire
    # the round stars step in"). Where neighbouring stars share one three-pointed shape (a phone lens; a crowded
    # field shares none, 12-19) the single stars in step with it are made round after the Correct pass; any other
    # frame is not changed, bit for bit.
    round_note = ""
    round_k, round_x = 0, None                          # stars rounded; the image as it was before the Correct pass
    for p, (pkind, ppath, pctrl) in enumerate(passes):
        if p == len(passes) - 1 and not modes:
            s_last_in = s
            if round_stars and kind == "sharpen" and len(passes) > 1:       # see ai5_round
                from setiastro.saspro.cosmicclarity_engines import ai5_round as ar
                if cancelled():
                    raise Cancelled()
                status("checking star shapes")
                wins = ar.gate_windows(s.shape)
                gw = [sharpen_given()] if len(wins) == 1 else given_windows(wins)
                fire, r_med, r_n = ar.gate([w[..., 0] for w in gw] if mono else gw)
                del gw
                if fire:
                    g = sharpen_given()
                    r, round_k, _, _ = ar.round_stars(g[..., 0] if mono else g, cancelled=cancelled)
                    if cancelled():
                        raise Cancelled()
                    if round_k:                         # from here the run is a Sharpen run on the rounded image
                        round_x = x
                        x = np.ascontiguousarray(np.clip(np.repeat(r[..., None], 3, 2) if mono else r, 0.0, 1.0),
                                                 np.float32)
                        linear = float(np.median(x - float(np.min(x)))) < 0.08
                        xs, eq = x, None
                        if linear and not mono and (kind in EQ_BG_KINDS if equalize is None else equalize):
                            xs, eq = _eq_backgrounds(x)
                        if linear:
                            s, mn, meds, used = se.stretch_image_unlinked_rgb(xs, sky)
                        else:
                            s = x
                        s = np.ascontiguousarray(s, np.float32)
                        s_last_in = s
                        given_cache[:] = [x]            # ... and that image is what Sharpen was given
                        want_light = bool(star_light) and linear
                        want_heads = (bool(star_colour) and not mono) or want_light
                    del r, g
                round_note = ", round-stars step: " + ar.note(round_k, r_n, r_med)
        net, desc = load_net(pkind, ppath, ema, torch, dev)
        descs.append(desc)
        head = getattr(net, "ds_head", None)
        if modes:                                       # the labels this net was trained with (n6 / 'plain')
            pctrl = _dn_mode_ctrl(modes[p], ctrl, getattr(net, "dn_scheme", None), normal_trained)
        try:
            if pkind in ("sharpen", "denoise"):
                c = torch.tensor([list(pctrl)], dtype=torch.float32, device=dev)
            else:                                       # Dark Star: AI5Net at controls 0 / 0 / 0, AI4 layout none
                c = torch.zeros(1, 3, dtype=torch.float32, device=dev) if head else None
            # exactly as the engines: a 5 px median border (the stitch gives tile edges zero weight, so without
            # it the image's first row and column come out black), their split, their stitch
            if dn:                                      # Denoise: large half-overlapped tiles, no border needed
                b = s_in if modes else s
                chunks = _dn_tiles(b, chunk)
            else:
                b = add_border(s_in if modes else s, BORDER)
                chunks = split_image_into_chunks_with_overlap(b, chunk, OVERLAP)
            want_heads_now = bool(want_heads and pkind == "sharpen")
            if dn:
                dn_acc, dn_wt = _dn_accum_start(b.shape)
                tile_accum = head_blend = None
            else:
                dn_acc = dn_wt = None
                tile_accum = SoftBlendAccum(b.shape, chunk_size=chunk, overlap=OVERLAP, border_size=BORDER)
                head_blend = (SoftBlendAccum(b.shape[:2], chunk_size=chunk, overlap=OVERLAP, border_size=BORDER)
                              if want_heads_now else None)
            for k, (tile, i, j) in enumerate(chunks):
                if cancelled():
                    raise Cancelled()
                tp, h, w = _pad16(tile)
                t = torch.from_numpy(np.ascontiguousarray(tp.transpose(2, 0, 1)))[None].to(dev)
                amp = torch.autocast("cuda", dtype=torch.bfloat16) if dev.type == "cuda" else contextlib.nullcontext()
                head_tile = None
                with torch.no_grad(), amp:
                    if c is None:
                        y = net(t)                      # AI4-layout Dark Star
                    else:
                        y, st = net(t, c)
                        if want_heads_now:              # the star layer, for the star colour rule
                            head_tile = st.float().amax(1)[0].cpu().numpy()[:h, :w]
                        if head == "star":              # DS5: starless = input - star head
                            y = t.float() - st.float()
                y = y.float().clamp(0.0, 1.0)[0].permute(1, 2, 0).cpu().numpy()[:h, :w]
                if pkind == "darkstar" and head != "out":
                    y = np.minimum(y, tile)             # the AI5 rule: the star layer is never below 0
                if dn:
                    _dn_accum_tile(dn_acc, dn_wt, y, i, j)
                else:
                    tile_accum.add(y, i, j)
                    if head_blend is not None:
                        head_blend.add(head_tile, i, j)
                progress(p * n_tiles + k + 1, len(passes) * n_tiles)
            status("joining the tiles")                  # status: what runs while the bar stands still
            if dn:
                s = dn_acc / dn_wt
                del dn_acc, dn_wt
            else:
                s = remove_border(tile_accum.finish(), BORDER)
                del tile_accum
                if head_blend is not None:
                    star_heads.append(remove_border(head_blend.finish(), BORDER))
                    del head_blend
            if modes:
                mode_out[modes[p]] = s
        finally:
            del net
            if dev.type == "cuda":
                torch.cuda.empty_cache()
    out = s
    gate_map = gate_note = None
    if modes:                                           # in the network's own stretch, before the unstretch
        if gate and "low" in blend:
            gate_map, share, gsig = _dn_snr_gate(s_in, float(gate))
            gate_note = (f", Low frequency only where the signal is below {float(gate):g} x the sky's blotchiness "
                         f"({100 * share:.0f} % of the frame; blotchiness {gsig:.2f} x the fine noise)")
        out = _dn_mix(s_in, mode_out, blend, gate_map, keep_above)
        if "normal" in blend:
            gate_note = (gate_note or "") + (", Normal as trained" if normal_trained else
                                             f", Normal = fine noise up to {DN_NORMAL_SCALE:g} px")
        if keep_above and any(m != "low" for m in blend):
            gate_note = (gate_note or "") + f", no change above {float(keep_above):g} px"
    desc = descs[-1] + (f"; after Correct {descs[0]}" if (len(descs) > 1 and not modes) else "")

    if linear:                                          # the engine's unstretch: the exact inverse, + min, clip
        status("restoring the image's levels")
        if kind == "sharpen":
            out = se.unstretch_image_unlinked_rgb(out, meds, mn, False, used_meds=used, target_median=sky)
        elif kind == "denoise":
            out = de.unstretch_image_unlinked(out, meds, mn, 0.25)
        else:
            out = ds.unstretch_image_unlinked_rgb(out, meds, mn)
    out = np.clip(out, 0.0, 1.0)
    if eq is not None:                                  # back to the image's own backgrounds, exactly
        out = np.clip(1.0 - (1.0 - out) / eq, 0.0, 1.0)
    spike_note = ""
    if spike_rule and kind == "sharpen":                # in the image's own units, where a spike's SNR is what it is
        import sys
        if not os.path.isfile(os.path.join(SHARPEN_SCRIPTS, "spike_guard.py")):
            raise RuntimeError(f"spike_guard.py not found in {SHARPEN_SCRIPTS}")
        if SHARPEN_SCRIPTS not in sys.path:
            sys.path.append(SHARPEN_SCRIPTS)
        import spike_guard as sg
        status("checking diffraction spikes")
        out, _, notes = sg.guard_any(sharpen_given(), np.ascontiguousarray(out, np.float32), linear=linear)
        spike_note = ", far-spike rule: " + "; ".join(notes)
    colour_note = ""
    if want_heads and star_heads:                       # after the far-spike rule: what that put back is 'unchanged'
        from setiastro.saspro.cosmicclarity_engines import ai5_star_colour as sc
        status("keeping star light" if mono else "keeping star colors")
        out, note = sc.keep_colour(sharpen_given(), np.ascontiguousarray(out, np.float32), star_heads[-1],
                                   star_heads[-2] if len(star_heads) > 1 else None, cancelled,
                                   light=want_light, mono=mono)
        if cancelled():
            raise Cancelled()
        colour_note = (", star light rule: " if mono else ", star colour rule: ") + note
    if star_light and kind == "sharpen" and not modes and not linear:
        colour_note += ", star light rule: not applied (the image is not linear)"
    if round_k and round_x is not None:                 # ai5_round: the pits Sharpen dug beside the rounded stars
        from setiastro.saspro.cosmicclarity_engines import ai5_round as ar
        status("checking star shapes")
        out = np.ascontiguousarray(out, np.float32)
        if mono:
            o1, lifted, _ = ar.hole_floor(round_x[..., 0], out[..., 0])
            out = np.repeat(o1[..., None], 3, 2)
        else:
            out, lifted, _ = ar.hole_floor(round_x, out)
        round_note = ", round-stars step: " + ar.note(round_k, r_n, r_med, lifted)
    elif round_final and kind == "sharpen" and len(passes) == 1 and not modes:
        from setiastro.saspro.cosmicclarity_engines import ai5_round as ar
        status("checking star shapes")
        out = np.ascontiguousarray(out, np.float32)
        o1, round_k, r_n, r_med = ar.round_auto(out[..., 0] if mono else out, cancelled)
        if cancelled():
            raise Cancelled()
        lifted = None
        if round_k:
            o1, lifted, _ = ar.hole_floor(x[..., 0] if mono else x, o1)
            out = np.repeat(o1[..., None], 3, 2) if mono else o1
        round_note = ", round-stars step: " + ar.note(round_k, r_n, r_med, lifted).replace(" before Sharpen", "")
    band_note = ""
    if banding and kind == "denoise":                   # in the image's own units: a band is one number per line there
        out, band_note = _dn_banding(x, out)
    if kind == "darkstar" and head != "out":            # DS6 (head 'out'): the starless image as the net made it
        out = np.minimum(out, x)
    out = out.astype(np.float32)
    stars = np.clip(x - out, 0.0, None) if kind == "darkstar" else None
    if nodata is not None:                              # no-data stays no-data
        out[nodata] = 0.0
        if stars is not None:
            stars[nodata] = 0.0
    if mono:
        out = out.mean(-1)
        stars = None if stars is None else stars.mean(-1)
        if a.ndim == 3:
            out = out[..., None]
            stars = None if stars is None else stars[..., None]
    if gate_map is not None:                            # Denoise: the second picture is the low-SNR mask
        stars = gate_map
    info = (f"{desc}, {'linear (CC stretch)' if linear else 'stretched'}"
            + (", channel backgrounds equalised for the net" if eq is not None else "") + f", {dev.type.upper()}, "
            f"{len(chunks)} tiles" + (f" of {chunk} px at half-tile steps" if dn and len(chunks) > 1 else "")
            + f", {time.time() - t0:.0f} s"
            + (", modes (luma / colour share): " + " + ".join(f"{m} {blend[m][0]:.2f} / {blend[m][1]:.2f}" for m in modes)
               if modes else "") + (gate_note or "") + band_note + spike_note + colour_note + round_note
            + (f", {int(nodata.sum())} no-data pixels (0.0) kept out of the stretch" if nodata is not None else ""))
    return out, stars, info


def _is_ai5net_ckpt(torch, path) -> bool:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = ck.get("ema") or ck.get("net") or ck.get("model_state") or ck.get("model") or ck if isinstance(ck, dict) else {}
    return isinstance(sd, dict) and any(str(k).split("module.")[-1].startswith("embed.") for k in sd)


def run_darkstar_engine(color_path, mono_path, ema, img, proc_path, use_gpu, progress=lambda i, n: None,
                        cancelled=lambda: False, spike_clean=False, grain=False):
    """Two AI4-layout Dark Star checkpoints through SASpro's own Dark Star code: remove_stars' preparation (NaN -> 0,
    / max when > 1, clip, 64 px reflect pad), darkstar_engine._darkstar_impl with these nets as its mono / colour
    models (its linear test and stretch, its Hybrid / Colour only / Mono per channel, tiling, unstretch), unpad,
    the max back; then the AI5 rule starless = min(starless, input). A bundle of our own is handed to the engine, so
    its model cache (the shipped models Dark Star uses) is never touched. An AI5Net colour checkpoint (PoC DS5 / DS6)
    runs alone as before (run_model). -> (result like img, star layer, info 'short | details').

    spike_clean (12-14): Dark Star removes a sharp diffraction spike, and a soft one in a noisy image, but a soft far
    spike that was DENOISED first stays as a faint straight line (Frank's NGC 660 L: 0.3 sky sigma after Denoise >
    Dark Star, 0.55 after Sharpen with the far-spike rule > Denoise > Dark Star). A tile cannot tell that line from
    a filament; the whole frame can, because the image WITH stars shows where every bright star's cross is.
    SHARPEN_SCRIPTS/ds_spike_clean.py takes out only a narrow line ON a known arm (+-3 px, under half at 6 - 9 px
    out) that beats the texture beside the arm and runs 80 px or more; the light goes to the star layer. Checked:
    NGC 660 L, the line 0.31 / 0.55 / 0.66 sigma -> 0; the Soul Ha crop (nebula everywhere), and its starless image
    shifted twelve ways against the stars, lose nothing. No cross found = no change (0 of 68 refractor frames)."""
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
    x, nodata = _fill_nodata(x)                           # 0.0 = no-data stays out of the engine's stretch
    mono_in = x.ndim == 2 or x.shape[2] == 1
    mono_net, mdesc = load_net("darkstar", mono_path, ema, torch, dev)
    color_net, cdesc = (None, "") if (mono_in or proc_path == "mono_per_channel") else \
        load_net("darkstar", color_path, ema, torch, dev)
    # 12-18: 1024 px tiles, as ai5_engine.darkstar_tile (a big star is no longer cut by a tile edge); 512 px for an
    # image that one 512 px tile already holds
    tile = CHUNK if max(h, w) + 2 * 64 + 2 * BORDER <= CHUNK else DS_TILE
    models = dse.DarkStarModels(device=dev, is_onnx=False, mono_model=mono_net, color_model=color_net,
                                torch=torch, chunk_size=tile)
    params = dse.DarkStarParams(use_gpu=bool(use_gpu), chunk_size=dse._cap_chunk_size_for_device(dev, tile),
                                overlap_frac=0.125, mode="unscreen", output_stars_only=False,
                                processing_path=proc_path, edge_padding=64, exact_unstretch=True,
                                color_evidence=True, half_size_look=True)     # as ai5_engine.run_darkstar_engine
    # exact_unstretch (12-22, the engine's default since then; named here because this path cannot do without
    # it): the starless image goes back through the curve that stretched it. The old un-stretch refitted that
    # curve to the starless median, which drops when a dense field loses its stars: the image came back brighter
    # and the rule starless <= input below left that as a lighter disc where each star was
    seen = {"n": 0}

    def pcb(done, total, stage):
        if cancelled():
            raise Cancelled()
        seen["n"] = int(total)
        progress(int(done), int(total))

    def ds_run(img_):                                   # Dark Star on img_, exactly as the normal pass runs it
        hh, ww = img_.shape[:2]
        out, _, _ = dse._darkstar_impl(_pad_reflect(img_, 64), models=models, params=params, progress_cb=pcb,
                                       status_cb=print)
        out = _crop_unpad(np.asarray(out, np.float32), 64, hh, ww)
        return out.reshape(img_.shape) if out.size == img_.size else (out[..., 0] if img_.ndim == 2 else out)

    try:
        S = ds_run(x)
    finally:
        models = mono_net = color_net = None            # (ds_run above still names them: not del)
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    clean_note = ""
    if spike_clean:                                     # in the engine's own 0 - 1 units, after the AI5 rule below
        import sys
        if not os.path.isfile(os.path.join(SHARPEN_SCRIPTS, "ds_spike_clean.py")):
            raise RuntimeError(f"ds_spike_clean.py not found in {SHARPEN_SCRIPTS}")
        if SHARPEN_SCRIPTS not in sys.path:
            sys.path.append(SHARPEN_SCRIPTS)
        import ds_spike_clean as dc
        S = np.minimum(S, x).astype(np.float32)
        S, _, notes = dc.clean(np.ascontiguousarray(x, np.float32), np.ascontiguousarray(S, np.float32))
        clean_note = "; spike leftovers: " + "; ".join(notes)
    grain_note = ""
    if grain:                                           # 12-16: the filled patches get the sky's grain (ai5_grain)
        from setiastro.saspro.cosmicclarity_engines import ai5_grain
        if cancelled():
            raise Cancelled()
        S = np.minimum(S, x).astype(np.float32)
        S, gnote = ai5_grain.fill_grain(np.ascontiguousarray(x, np.float32), np.ascontiguousarray(S, np.float32),
                                        cancelled=cancelled)
        if cancelled():
            raise Cancelled()
        grain_note = "; " + gnote
    if sc > 1.0:
        S, x = S * sc, x * sc
    S = np.minimum(S, x).astype(np.float32)                # the AI5 rule: the star layer is never below 0
    stars = np.clip(x - S, 0.0, None).astype(np.float32)
    if nodata is not None:                                   # no-data stays no-data
        S[nodata] = 0.0
        stars[nodata] = 0.0
    if a.ndim == 3 and a.shape[2] > 3:                       # (never seen: a 4th channel passes through)
        S = np.concatenate([S, a[..., 3:]], 2)
    way = {"hybrid_luma_color": "hybrid", "color_only": "colour only", "mono_per_channel": "mono per channel"}[proc_path]
    run = lambda d: d.split(",")[0].replace(".pt", "")
    if proc_path == "color_only" and not mono_in:       # colour only never uses the mono model on a colour image
        short = f"{way}: colour {run(cdesc)}"
    else:
        short = f"{way if not mono_in else 'mono image'}: mono {run(mdesc)}" + (f" + colour {run(cdesc)}" if cdesc else "")
    info = (f"{short} | mono {mdesc}" + (f"; colour {cdesc}" if cdesc else "") +
            f"; {dev.type.upper()}, {tile} px tiles, {seen['n']} tile passes, {time.time() - t0:.0f} s" + clean_note
            + grain_note
            + (f"; {int(nodata.sum())} no-data pixels (0.0) kept out of the stretch" if nodata is not None else ""))
    return S, stars, info


def run_dust(path, ema, img, opts, use_gpu, progress=lambda i, n: None, cancelled=lambda: False):
    """AI5 Dust and Donut Remover on the view's image, channel by channel, with the training scripts' own apply code
    (DUST_SCRIPTS/dust_apply_v2.py; predict: shrink to the working width, noise units, the net's map averaged over four
    flips and kept only where all four see the patch, and only where three working widths agree when asked, 0.0 = no data masked; correct: divide by the dust
    flat made from the map, or add the map back). opts: (strength, 'divide' | 'subtract', agree, working width[,
    second working width: 0 = none; the whole run again at that width, each pixel takes the stronger correction:
    the engine's ai5_dust.union_pick]).
    No stretch and no tiling: the net was trained on whole linear masters. The values are kept inside the input's own
    range (or 0 - 1), so a star under a donut cannot push the view into its HDR display.
    -> (result like img, the map as a 0 - 1 picture shaped like img: 0.5 = nothing found, +-3 sigma = 0 / 1, info)."""
    import sys
    from setiastro.saspro.runtime_torch import import_torch
    t0 = time.time()
    strength, mode, agree, width = opts[:4]
    also = int(opts[4]) if len(opts) > 4 and opts[4] else 0
    torch = import_torch(prefer_cuda=bool(use_gpu), prefer_xpu=False, prefer_dml=False, status_cb=print)
    if not os.path.isfile(os.path.join(DUST_SCRIPTS, "dust_apply_v2.py")):
        raise RuntimeError(f"dust_apply_v2.py not found in {DUST_SCRIPTS}")
    if DUST_SCRIPTS not in sys.path:
        sys.path.append(DUST_SCRIPTS)
    import cv2
    import dust_apply_v2 as da                          # one copy of the apply code: the training scripts' own
    # (v2, 12-13: a patch is kept only where the net's four flipped passes agree. Checked on d3: real donuts kept
    #  in full, inventions on clean masters and on the Horsehead's dark head dropped; it can only write less.)
    dev = torch.device("cuda" if use_gpu and torch.cuda.is_available() else "cpu")
    a = np.nan_to_num(np.asarray(img, np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    mono = a.ndim == 2 or a.shape[2] == 1
    chans = [a.reshape(a.shape[0], a.shape[1])] if mono else [a[..., c] for c in range(min(a.shape[2], 3))]
    lo, hi = min(0.0, float(a.min())), max(1.0, float(a.max()))
    linear = float(np.median(a - float(a.min()))) < 0.125
    net = da.load_net(path, bool(ema), dev)
    # a second working width only when it is another frame: an image no wider than the first is not shrunk at all
    also = also if also and also != int(width) and min(int(width), also) < a.shape[1] else 0
    n_w = 2 if also else 1
    # 12-13 (d4): the three sizes that have to agree are 2/3, 3/4 and the full working width ("sensitive"; the old
    # 1/2 width threw away the faint left mote of Frank's Andromeda, which d4 sees at 2/3 and up). On all 236
    # masters d4 with this rule marks 8 frames, all of them with real dust.
    kw = dict(agree=bool(agree), widths="sensitive")
    # 12-14 (d4): the map is made twice, from the frame as it is and from a copy with the stars knocked down (5 px grey
    # opening), each through its own flip / width agreement, and each pixel takes the stronger. With its stars in,
    # Frank's Andromeda hides the faint left mote from the net (missed in R, G and B; found in all three this way).
    # Scan of 236 masters: the same 8 real-dust frames, nothing new but one stacking-edge band (0.16 -> 0.62 sigma).
    if hasattr(da, "PRE_BOTH"):
        da.PRE_OPEN, da.PRE_BOTH = 5, True
    # 12-14: a bright patch (too much light) is kept only when it is a disc, the twin of a mote that moved between
    # flats and lights. Frank's raw IC405 subs ("fails epically"): d3 and d4 mark the rim of the vignetting as bright
    # crescents; dividing by them dug a dark bay into the frame. Shadows are never touched. See dust_apply_v2.
    if hasattr(da, "BRIGHT_GUARD"):
        da.BRIGHT_GUARD = True
    n_dropped = 0

    def at_width(width, k=0):
        """The whole run at one working width -> (results, maps, what it found, patches filled from the mean of the
        channels). k: which of the n_w widths this is, for the progress bar."""
        nonlocal n_dropped
        outs, maps, notes, shared = [], [], [], []
        preds = None
        if len(chans) == 3 and hasattr(da, "predict_shared"):
            # colour: each channel keeps its own map; a mote that the mean of the channels shows and a channel
            # missed is fitted to that channel's own pixels (dust_apply_v2.predict_shared)
            if cancelled():
                raise Cancelled()
            preds, _ = da.predict_shared(net, np.stack([np.ascontiguousarray(L, np.float32) for L in chans], 2),
                                         int(width), notes=shared, **kw)
        for c, L in enumerate(chans):
            if cancelled():
                raise Cancelled()
            L = np.ascontiguousarray(L, np.float32)
            p = preds[c] if preds is not None else da.predict(net, L, int(width), **kw)
            n_dropped = max(n_dropped, int(p.get("dropped", 0)))
            if strength != 1.0:
                p["D"] = (p["D"] * float(strength)).astype(np.float32)
            o, _ = da.correct(L, p, mode)
            outs.append(np.clip(o, lo, hi).astype(np.float32))
            m = np.clip(0.5 - p["D"] / (6.0 * p["sig"]), 0.0, 1.0).astype(np.float32)
            maps.append(np.clip(cv2.resize(m, (L.shape[1], L.shape[0]), interpolation=cv2.INTER_CUBIC), 0.0, 1.0))
            # what it found, in plain words (dust_apply.found's numbers): the dust flat's deepest and brightest spot
            ok = p["M"] > 5.0 * p["sig"]
            r = cv2.GaussianBlur(np.where(ok, p["D"] / np.maximum(p["M"], 1e-12), 0.0).astype(np.float32), (0, 0), 2.0)
            notes.append(f"deepest shadow {100 * max(float(r.max()), 0.0):.2f} %, brightest patch "
                         f"{100 * max(float(-r.min()), 0.0):.2f} %, "
                         f"{100 * float((np.abs(p['D']) > 0.3 * p['sig']).mean()):.1f} % of the frame touched")
            progress(k * len(chans) + c + 1, n_w * len(chans))
        return outs, maps, notes, shared

    notes2, wide_share = None, 0.0
    try:
        outs, maps, notes, shared = at_width(int(width))
        if also:
            from setiastro.saspro.cosmicclarity_engines.ai5_dust import union_pick   # one copy: the engine's
            outs2, maps2, notes2, shared2 = at_width(also, 1)
            shared = shared + shared2
            for c, L in enumerate(chans):
                outs[c], maps[c], f2 = union_pick(np.ascontiguousarray(L, np.float32), outs[c], outs2[c],
                                                  maps[c], maps2[c])
                wide_share = max(wide_share, f2)
            del outs2, maps2
    finally:
        net = None                                       # (not del: at_width closes over it)
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    if mono:
        out, dmap = outs[0].reshape(a.shape), maps[0].reshape(a.shape)
    else:
        out, dmap = np.stack(outs, -1), np.stack(maps, -1)
        if a.shape[2] > 3:                               # (never seen: a 4th channel passes through)
            out = np.concatenate([out, a[..., 3:]], 2)
    run = os.path.basename(os.path.dirname(path))
    def found_text(ns):
        return ns[0] if len(ns) == 1 else "; ".join(f"{n}: {t}" for n, t in zip("RGB", ns))

    found = found_text(notes)
    if notes2 is not None:
        found = (f"at {int(width)} px: {found} | at {also} px: {found_text(notes2)} | "
                 f"{100 * wide_share:.2f} % of the pixels took the {also} px correction")
    info = (f"{run}/{os.path.basename(path)}, {'EMA' if ema else 'raw'}, {mode}, strength {strength:g}, working width "
            f"{int(width)} px" + (f" and {also} px (each pixel takes the stronger correction)" if also else "")
            + (", three sizes agree" if agree else "") + f", {dev.type.upper()}, "
            f"{time.time() - t0:.0f} s. Found: {found}."
            + (f" Filled from the mean of the channels: {len(shared)} patch(es)." if shared else "")
            + (f" Left alone: {n_dropped} bright patch(es) that are not discs (vignetting on an uncalibrated frame?)."
               if n_dropped else "")
            + ("" if linear else " This image looks stretched: the net was trained on linear data."))
    return out.astype(np.float32), dmap.astype(np.float32), info


SR_GRAIN_CLASSES = 16


def _sr_noise_model(sm, valid=None):
    """One channel of the image that is enlarged [h, w] -> (levels, pixel sigma per level, r1, level where the grain
    starts to fade, level where it is none). The pixel scatter (robust, 2nd difference: blind to gradients) in 16
    brightness classes, so shot noise on bright nebula and the quieter highlights of a stretched image both come
    out as measured; the two brightest classes may not exceed 1.5 x the class below (stars are not noise).
    r1 = the sky noise's pixel-to-pixel correlation (a registered stack's noise is not white)."""
    import cv2
    sm = np.ascontiguousarray(sm, np.float32)
    nb = SR_GRAIN_CLASSES
    mad = lambda a: 1.4826 * float(np.median(np.abs(a - np.median(a)))) if a.size else 0.0
    lv = cv2.GaussianBlur(sm, (0, 0), 2.0, borderType=cv2.BORDER_REFLECT)
    d = sm - 0.25 * (np.roll(sm, 1, 0) + np.roll(sm, -1, 0) + np.roll(sm, 1, 1) + np.roll(sm, -1, 1))
    lvf, df = (lv.ravel(), d.ravel()) if valid is None else (lv[valid], d[valid])
    none = (np.zeros(nb, np.float32), np.zeros(nb, np.float32), 0.0, 1.0, 1.0)
    if lvf.size < 2000:
        return none
    step = max(1, lvf.size // 400000)
    lvf, df = lvf[::step], df[::step]
    edges = np.quantile(lvf, np.linspace(0, 1, nb + 1))
    idx = np.clip(np.searchsorted(edges, lvf, side="right") - 1, 0, nb - 1)
    levels = np.zeros(nb, np.float32)
    sd = np.full(nb, np.nan, np.float32)
    for b in range(nb):
        m = idx == b
        levels[b] = float(np.median(lvf[m])) if m.any() else 0.5 * (edges[b] + edges[b + 1])
        if int(m.sum()) >= 50:
            sd[b] = mad(df[m])
    ok = np.isfinite(sd)
    if not ok.any():
        return none
    sd = np.interp(np.arange(nb), np.nonzero(ok)[0], sd[ok]).astype(np.float32)
    sd[1:-1] = np.median(np.stack([sd[:-2], sd[1:-1], sd[2:]]), 0)          # one odd class does not count
    for b in (nb - 2, nb - 1):
        sd[b] = min(sd[b], 1.5 * sd[b - 1])
    order = np.argsort(levels, kind="stable")
    levels, sd = levels[order], sd[order]
    sky = lv < float(np.quantile(lvf, 0.5))
    if valid is not None:
        sky &= valid
    r = sm - cv2.GaussianBlur(sm, (0, 0), 3.0, borderType=cv2.BORDER_REFLECT)
    s0 = mad(r[sky])
    r1 = 0.0
    if s0 > 0:
        rc = np.clip(r, -3 * s0, 3 * s0)
        mh, mv = sky[:, 1:] & sky[:, :-1], sky[1:] & sky[:-1]
        if mh.any() and mv.any():
            c = 0.5 * (float((rc[:, 1:] * rc[:, :-1])[mh].mean()) + float((rc[1:] * rc[:-1])[mv].mean()))
            # + 0.03: the high-pass makes white noise read -0.03
            r1 = float(np.clip(c / max(float((rc[sky] ** 2).mean()), 1e-20) + 0.03, 0.0, 0.8))
    sd_sky = mad(d[sky])
    k = float(np.clip(s0 / sd_sky, 1.0 / 1.118, 3.0)) if sd_sky > 0 else 1.0 / 1.118   # pixel sigma per 2nd-diff scatter
    return levels, sd * k, r1, float(np.quantile(lvf, 0.995)), float(np.quantile(lvf, 0.9995))


def _sr_grain(out, small, scale, amount, valid=None, seed=5):
    """Grain for the enlarged image (Frank 12-14: "any way to get grain recovery? that is probably the hardest bit of
    all"). The fine grain of a natively sampled image is NOT in the small image, so no net can recover it (a net's
    best guess is the block's mean: s x s blocks of noise, what AI5 run s1 learned and AI4 half does). It can be
    ADDED: new random noise, only at the scales the enlargement left empty, as strong and as soft as the small
    image's own noise says a native image's would be. On the FINAL image, a channel at a time:
      * how strong, by brightness: _sr_noise_model; the brightest 0.5 % of pixels (star cores) fades to none
      * how soft: the new noise gets the small image's r1 at its own, finer scale
      * a pixel s x smaller: its noise is the small pixel's / k, k = what s x s binning leaves of such noise (1 / s
        if white)
      * only what the enlargement could not carry: the new noise less its own binned-then-enlarged copy.
    out [H s, W s, C], small [H, W, C] (same units), valid = HW mask of real pixels in small. amount 0 = nothing,
    1 = a native image's grain as estimated. Deterministic (seeded by the size and the scale). Measured on four of
    his masters binned 2x / 3x / 4x, amount 1: power in the three lower frequency bands 0.86-1.21 of the truth's
    (bicubic alone: 1.0 / 0.05-0.70 / 0.00-0.15); the top band 1.1-1.5 on those tests because binning had whitened
    the small image's noise - a real image hands on its own softness."""
    import cv2
    if not amount > 0:
        return out
    H, W = out.shape[:2]
    h, w = small.shape[:2]
    res = out.astype(np.float32, copy=True)
    rng = np.random.default_rng(seed + 1009 * int(scale) + 31 * H + W)
    for c in range(res.shape[2]):
        sm = np.ascontiguousarray(small[..., c], np.float32)
        levels, sig, r1, l0, l1 = _sr_noise_model(sm, valid)
        if not float(sig.max()) > 0:
            continue
        wn = rng.standard_normal((H, W), dtype=np.float32)
        if r1 > 0.05:                                                      # as soft as the image's own noise
            wn = cv2.GaussianBlur(wn, (0, 0), float(np.sqrt(-1.0 / (4.0 * np.log(r1)))), borderType=cv2.BORDER_REFLECT)
            wn /= float(wn.std()) + 1e-12
        binned = wn.reshape(h, scale, w, scale).mean((1, 3))
        kbin = float(binned.std()) + 1e-12                                 # what binning leaves of it (1 / s if white)
        wn -= cv2.resize(binned, (W, H), interpolation=cv2.INTER_CUBIC)
        wn /= kbin
        lvl = cv2.resize(cv2.GaussianBlur(sm, (0, 0), 2.0, borderType=cv2.BORDER_REFLECT), (W, H),
                         interpolation=cv2.INTER_LINEAR)
        sup = np.interp(lvl, levels, sig).astype(np.float32)
        if l1 > l0:
            sup *= np.clip((l1 - lvl) / (l1 - l0), 0.0, 1.0)               # star cores get none
        wn *= sup
        res[..., c] += float(amount) * wn
        del wn, sup, lvl
    return np.clip(res, 0.0, 1.0)


def run_superres(path, ema, img, scale, use_gpu, progress=lambda i, n: None, cancelled=lambda: False, grain=0.0):
    """AI5 Super Resolution (C:/ai5_runs/ai5_superres/scripts/train_sr.py; Frank 12-14: "round out the full suite",
    his AI4 recipe: bin, upscale, learn to undo what the upscale left). The image as the Sharpen engine stretches
    it (no-data filled, equal channel backgrounds on linear colour, each median -> 0.25), bicubic x scale
    (cv2.INTER_CUBIC = the trainer's degrade), then the net with the scale as its control; un-stretched the same
    way. ONE net for 2x / 3x / 4x and all three channels at once (AI4: a net per scale, a channel at a time).
    The engines' tiling on the enlarged image. 0.0 = no-data stays 0.0 (the mask enlarged by pixel copy).
    grain > 0: _sr_grain adds that share of a native image's fine grain (NEW random noise, not recovered).
    -> (result, scale x larger than img and shaped like it, None, info)."""
    import cv2
    from setiastro.saspro.runtime_torch import import_torch
    from setiastro.saspro.cosmicclarity_engines import sharpen_engine as se
    from setiastro.saspro.cosmicclarity_engines.darkstar_engine import (add_border, remove_border,
                                                                         split_image_into_chunks_with_overlap,
                                                                         SoftBlendAccum)
    scale = int(scale)
    if scale not in SR_SCALES:
        raise ValueError(f"scale must be one of {SR_SCALES}")
    t0 = time.time()
    torch = import_torch(prefer_cuda=bool(use_gpu), prefer_xpu=False, prefer_dml=False, status_cb=print)
    dev = torch.device("cuda" if use_gpu and torch.cuda.is_available() else "cpu")
    a = np.asarray(img, np.float32)
    mono = a.ndim == 2 or a.shape[2] == 1
    x = np.repeat(a.reshape(a.shape[0], a.shape[1], 1), 3, 2) if mono else np.ascontiguousarray(a[..., :3])
    x = np.clip(x, 0.0, 1.0)
    x, nodata = _fill_nodata(x)                         # 0.0 = no-data stays out of the stretch
    linear = float(np.median(x - float(np.min(x)))) < 0.08          # the Sharpen engine's test
    xs, eq = x, None
    if linear and not mono:
        xs, eq = _eq_backgrounds(x)
    if linear:
        s, mn, meds, used = se.stretch_image_unlinked_rgb(xs, 0.25)
    else:
        s = x
    s = np.ascontiguousarray(s, np.float32)
    H, W = s.shape[:2]
    up = cv2.resize(s, (W * scale, H * scale), interpolation=cv2.INTER_CUBIC)       # not clipped, as in training
    del s, xs
    net, desc = load_net("sharpen", path, ema, torch, dev)          # an AI5Net with three controls
    try:
        c = torch.zeros(1, len(SR_SCALES), dtype=torch.float32, device=dev)
        c[0, SR_SCALES.index(scale)] = 1.0
        b = add_border(up, SR_PAD)                      # on the s x s block grid and the net's 16 px grid
        del up
        chunks = split_image_into_chunks_with_overlap(b, CHUNK, SR_OVERLAP)
        blend = SoftBlendAccum(b.shape, chunk_size=CHUNK, overlap=SR_OVERLAP, border_size=BORDER)
        for k, (tile, i, j) in enumerate(chunks):
            if cancelled():
                raise Cancelled()
            tp, h, w = _pad16(tile)
            t = torch.from_numpy(np.ascontiguousarray(tp.transpose(2, 0, 1)))[None].to(dev)
            amp = torch.autocast("cuda", dtype=torch.bfloat16) if dev.type == "cuda" else contextlib.nullcontext()
            with torch.no_grad(), amp:
                y, _ = net(t, c)
            blend.add(y.float().clamp(0.0, 1.0)[0].permute(1, 2, 0).cpu().numpy()[:h, :w], i, j)
            progress(k + 1, len(chunks))
        out = remove_border(blend.finish(), SR_PAD)      # BORDER here = the tile-edge trim
        del blend, b
    finally:
        del net
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    if linear:
        out = se.unstretch_image_unlinked_rgb(out, meds, mn, False, used_meds=used, target_median=0.25)
    out = np.clip(out, 0.0, 1.0)
    if eq is not None:                                  # back to the image's own backgrounds, exactly
        out = np.clip(1.0 - (1.0 - out) / eq, 0.0, 1.0)
    out = out.astype(np.float32)
    if grain and float(grain) > 0:
        valid = None if nodata is None else ~nodata
        if mono:                                        # one grain for the three equal channels
            out = np.repeat(_sr_grain(out[..., :1], x[..., :1], scale, float(grain), valid), 3, 2)
        else:
            out = _sr_grain(out, x, scale, float(grain), valid)
    if nodata is not None:                              # no-data stays no-data
        out[np.repeat(np.repeat(nodata, scale, 0), scale, 1)] = 0.0
    if mono:
        out = out.mean(-1)
        if a.ndim == 3:
            out = out[..., None]
    info = (f"{desc}, {scale}x: {W} x {H} -> {W * scale} x {H * scale} px, "
            f"{'linear (CC stretch)' if linear else 'stretched'}"
            + (", channel backgrounds equalised for the net" if eq is not None else "")
            + (f", grain {float(grain):g} added (new random noise)" if grain and float(grain) > 0 else "")
            + f", {dev.type.upper()}, "
            f"{len(chunks)} tiles, {time.time() - t0:.0f} s"
            + (f", {int(nodata.sum())} no-data pixels (0.0) kept out of the stretch" if nodata is not None else ""))
    return out, None, info


PL_TILE, PL_OVERLAP = 768, 128           # AI5 Planetary Sharpening's tiles (pl_apply.py); TLC 256 as every AI5 net
PL_AUTO_MARGIN = 1.1                     # Auto tells the net a little more blur than it estimated: too much is capped
#                                          by training at what is there, too little leaves blur
PL_BLIND = (0.0, 1.0, 0.0)               # the controls of a pair the net was told nothing about


def _pl_window(n, over):
    w = np.ones(n, np.float32)
    if over > 0:
        r = 0.5 - 0.5 * np.cos(np.pi * (np.arange(over, dtype=np.float32) + 0.5) / over)
        w[:over], w[-over:] = r, r[::-1]
    return w


def _pl_blur_code(fwhm, div=4.0):
    return float(min(max(math.log2(max(float(fwhm), 1e-3)) / div, -0.25), 1.35))


def _pl_estimate_blur(torch, net, xp, dev, code_div, size=384, most=16):
    """The net's own estimate of the blur size (FWHM px) of the padded, gain-scaled image: its second head on a
    spread of tiles run blind, every pixel weighted by the certainty the head gives it. -> px."""
    Hp, Wp = xp.shape[:2]
    th, tw = min(size, Hp) // 16 * 16, min(size, Wp) // 16 * 16
    ny, nx = max(1, min(4, Hp // th)), max(1, min(4, Wp // tw))
    ys = [int(round(v)) for v in np.linspace(0, Hp - th, ny)]
    xs = [int(round(v)) for v in np.linspace(0, Wp - tw, nx)]
    top = max(float(np.percentile(xp, 99.9)), 1e-6)
    cand = [(float(xp[y:y + th, x:x + tw].std()), y, x) for y in ys for x in xs
            if float(xp[y:y + th, x:x + tw].mean()) > 0.02 * top]
    cand = sorted(cand, reverse=True)[:most] or [(0.0, ys[0], xs[0])]
    ctrl = torch.tensor([PL_BLIND], device=dev)
    num = den = 0.0
    for _, y, x in cand:
        t = torch.from_numpy(np.ascontiguousarray(xp[y:y + th, x:x + tw].transpose(2, 0, 1)))[None].to(dev)
        amp = torch.autocast("cuda", dtype=torch.bfloat16) if dev.type == "cuda" else contextlib.nullcontext()
        with torch.no_grad(), amp:
            _, st = net(t, ctrl)
        st = st.float()
        mu, w = st[0, 0], torch.exp(-st[0, 1].clamp(-9.0, 3.0))
        num += float((mu * w).sum())
        den += float(w.sum())
    return 2.0 ** (code_div * num / max(den, 1e-9))


def run_planetary(path, ema, img, blur, amount, use_gpu, progress=lambda i, n: None, cancelled=lambda: False):
    """AI5 Planetary Sharpening (C:/ai5_runs/ai5_planetary/scripts/pl_apply.py run(), the same steps; Frank 12-15:
    "we need to start working on planetary sharpening fo cc5"). Its own net: Sharpen's network trained on the Sun,
    the Moon and planets under blur of many kinds, no stars.
      * no stretch. The level is only scaled, and only when the stack's 99.9th percentile is outside 0.2 - 1.0
        (a gain, never an offset: g * 0 = 0, the sky stays black); the result is scaled back.
      * 768 px tiles, 128 px overlap, cosine feather, TLC 256; a mono image goes in as three equal channels.
      * blur: "auto" = the net's second head estimates the blur size (FWHM px, one number for the whole image,
        x 1.1); a number = told that many px; "blind" = told nothing. A checkpoint without the blur control
        (p1 - p3) always runs blind. Trained with "remove this much blur, never more than there is", so a size
        that is too large is safe.
      * amount: how much of that blur the net is told to take out (ai5_planetary._pl_amount); a blind run blends.
    -> (result like img in 0 - 1, None, info)."""
    import torch
    t0 = time.time()
    dev = torch.device("cuda" if use_gpu and torch.cuda.is_available() else "cpu")
    net, desc = load_net("sharpen", path, ema, torch, dev)
    ck = torch.load(path, map_location="cpu", weights_only=False)    # Frank's own training file: its control scheme
    ck = ck if isinstance(ck, dict) else {}
    has_ctrl = bool(ck.get("blur_ctrl"))
    code_div, ctrl_gain = float(ck.get("code_div", 4.0)), float(ck.get("ctrl_gain", 1.0))
    del ck
    a = np.asarray(img, np.float32)
    mono = a.ndim == 2 or (a.ndim == 3 and a.shape[2] == 1)
    x3 = (np.repeat(a.reshape(a.shape[0], a.shape[1], 1), 3, axis=2) if mono
          else np.ascontiguousarray(a[..., :3]))
    top = float(np.percentile(x3, 99.9))
    gain = 1.0 if 0.2 <= top <= 1.0 else 0.7 / max(top, 1e-9)
    H, W = x3.shape[:2]
    pad = PL_OVERLAP // 2
    ph, pw = (-(H + 2 * pad)) % 16, (-(W + 2 * pad)) % 16
    xp = np.pad(x3 * np.float32(gain), ((pad, pad + ph), (pad, pad + pw), (0, 0)),
                mode="reflect" if min(H, W) > pad + 16 else "edge")
    Hp, Wp = xp.shape[:2]
    th, tw = min(PL_TILE, Hp), min(PL_TILE, Wp)
    ys = sorted(set(list(range(0, max(Hp - th, 0), max(th - PL_OVERLAP, 16))) + [Hp - th]))
    xs = sorted(set(list(range(0, max(Wp - tw, 0), max(tw - PL_OVERLAP, 16))) + [Wp - tw]))
    w2 = (_pl_window(th, min(PL_OVERLAP, th // 4))[:, None] * _pl_window(tw, min(PL_OVERLAP, tw // 4))[None, :])[..., None]
    ctrl, used = torch.tensor([PL_BLIND], device=dev), "blind (told nothing)"
    mix = float(amount)
    if has_ctrl and blur != "blind":
        from setiastro.saspro.cosmicclarity_engines.ai5_planetary import _pl_amount
        if blur is None or blur == "auto":
            est = _pl_estimate_blur(torch, net, xp, dev, code_div)
            told = est * PL_AUTO_MARGIN
            used = f"blur Auto: estimated {est:.2f} px, told {told:.2f} px"
        else:
            told = float(blur)
            used = f"blur told {told:.2f} px"
        share, mix = _pl_amount(amount)
        if share != 1.0:
            told *= share
            used += f" (x {share:.2f} for the amount: {told:.2f} px)"
        ctrl = torch.tensor([[ctrl_gain, 1.0, ctrl_gain * _pl_blur_code(told, code_div)]], device=dev)
    elif not has_ctrl:
        used = "blind (this checkpoint has no blur control)"
    acc = np.zeros((Hp, Wp, 3), np.float32)
    wsum = np.zeros((Hp, Wp, 1), np.float32)
    n, k = len(ys) * len(xs), 0
    try:
        for y in ys:
            for x0 in xs:
                if cancelled():
                    raise Cancelled()
                t = torch.from_numpy(np.ascontiguousarray(xp[y:y + th, x0:x0 + tw].transpose(2, 0, 1)))[None].to(dev)
                amp = torch.autocast("cuda", dtype=torch.bfloat16) if dev.type == "cuda" else contextlib.nullcontext()
                with torch.no_grad(), amp:
                    o, _ = net(t, ctrl)
                acc[y:y + th, x0:x0 + tw] += o.float()[0].permute(1, 2, 0).cpu().numpy() * w2
                wsum[y:y + th, x0:x0 + tw] += w2
                k += 1
                progress(k, n)
    finally:
        del net
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    out = np.clip((acc / np.maximum(wsum, 1e-6))[pad:pad + H, pad:pad + W] / np.float32(gain), 0.0, None)
    if mix != 1.0:
        out = x3 + np.float32(mix) * (out - x3)
    out = np.clip(out.mean(-1) if mono else out, 0.0, 1.0).astype(np.float32)
    out = np.ascontiguousarray(out.reshape(a.shape) if mono else out)
    info = (f"{desc}, {used}, amount {float(amount):g}"
            + (f", level x{gain:.3g} for the net" if gain != 1.0 else "")
            + f", no stretch, {dev.type.upper()}, {n} tile{'' if n == 1 else 's'} of {min(th, tw)} px, {time.time() - t0:.0f} s")
    return out, None, info


class _Worker(QThread):
    progress = pyqtSignal(int, int)
    done = pyqtSignal(object, object, str)
    failed = pyqtSignal(str)
    step = pyqtSignal(str)                               # what the run is doing while the bar stands still

    def __init__(self, kind, path, ema, img, ctrl, use_gpu, pre=None, engine=None, blend=None, dust=None, gate=None,
                 dn=None, spike=False, colour=False, light=False, sr=None, grain=0.0, pl=None, rnd=False,
                 bright=False):
        super().__init__(None)                           # Qt lifetime rule: workers have no parent
        self.args = (kind, path, ema, img, ctrl, use_gpu)
        self.pre = pre
        self.blend = blend                               # Denoise mode nets: {mode: (luminance, colour weight)}
        self.gate = gate                                 # Denoise: the Low frequency mode's SNR limit (x noise) or None
        self.dn = dn or (DN_KEEP_ABOVE, False, False)    # Denoise: (no change above px, Normal as trained, Banding)
        self.engine = engine                             # Dark Star: (mono ckpt, processing path, spike clean-up, grain)
        self.dust = dust                                 # Dust: (strength, divide | subtract, agree, working width,
        #                                                          second working width or 0)
        self.spike = bool(spike)                         # Sharpen: the far-spike rule after the net
        self.colour = bool(colour)                       # Sharpen: the star colour rule after that
        self.light = bool(light)                         # Sharpen: ... which then also holds each star's light
        self.rnd = bool(rnd)                             # Sharpen: three-pointed stars made round after Correct
        self.bright = bool(bright)                       # Sharpen: the bright-star pass (TEST), see bright_weight
        self.sr = sr                                     # Super Resolution: the scale (2, 3 or 4)
        self.grain = float(grain)                        # Super Resolution: share of a native image's grain to add
        self.pl = pl                                     # Planetary: (auto | blind | blur px, amount)
        self._cancel = False

    def cancel(self):
        self._cancel = True

    def run(self):
        try:
            prog, canc = (lambda i, n: self.progress.emit(i, n)), (lambda: self._cancel)
            if self.pl is not None:
                kind, path, ema, img, ctrl, use_gpu = self.args
                out, stars, info = run_planetary(path, ema, img, self.pl[0], self.pl[1], use_gpu,
                                                 progress=prog, cancelled=canc)
            elif self.sr is not None:
                kind, path, ema, img, ctrl, use_gpu = self.args
                out, stars, info = run_superres(path, ema, img, self.sr, use_gpu, progress=prog, cancelled=canc,
                                                grain=self.grain)
            elif self.dust is not None:
                kind, path, ema, img, ctrl, use_gpu = self.args
                out, stars, info = run_dust(path, ema, img, self.dust, use_gpu, progress=prog, cancelled=canc)
            elif self.engine is not None:
                kind, path, ema, img, ctrl, use_gpu = self.args
                out, stars, info = run_darkstar_engine(path, self.engine[0], ema, img, self.engine[1], use_gpu,
                                                       progress=prog, cancelled=canc,
                                                       spike_clean=bool(self.engine[2]),
                                                       grain=bool(self.engine[3]))
            else:
                kw = dict(progress=prog, cancelled=canc, pre=self.pre,
                          blend=self.blend, gate=self.gate, keep_above=self.dn[0],
                          normal_trained=self.dn[1], banding=self.dn[2], spike_rule=self.spike,
                          star_colour=self.colour, star_light=self.light,
                          status=lambda t: self.step.emit(t), round_stars=self.rnd,
                          round_final=(self.rnd and self.pre is None
                                       and self.args[0] == "sharpen"
                                       and tuple(self.args[4][:3]) == (0.0, 0.0, 1.0)))
                out, stars, info = run_model(*self.args, **kw)
                if self.bright and self.args[0] == "sharpen":
                    w = bright_weight(self.args[3])
                    if w is None:
                        info += " | bright-star pass: not run (no pixel near white, or not a linear image)"
                    else:
                        kw["status"] = lambda t: self.step.emit("bright-star pass: " + t)
                        self.step.emit("bright-star pass")
                        dark = run_model(*self.args, sky=BRIGHT_SKY, **kw)[0]
                        out = bright_merge(out, dark, w)
                        info += (f" | bright-star pass (sky at {BRIGHT_SKY:g}): "
                                 f"{100.0 * float((w > 0.5).mean()):.2f} % of the pixels from it")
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
            self.cb_pre.toggled.connect(self._pre_toggled)
            self._pre_toggled(self.cb_pre.isChecked())
            # 12-14: Frank, "the diffraction spikes ... like wobble". See run_model's spike_rule.
            self.cb_spike = QCheckBox("Far diffraction spikes: where a spike is too faint to sharpen, keep it as "
                                      "it was given (linear images; no spikes found = no change)")
            self.cb_spike.setChecked(st.value("ai5debug/sharpen_spike_rule", True, type=bool))
            form.addRow("", self.cb_spike)
            # 12-14: Frank's RGB_Combined at 1 / 1 / 1, peach stars with white cores and magenta halos. See
            # run_model's star_colour (cosmicclarity_engines/ai5_star_colour.py).
            self.cb_colour = QCheckBox("Star colour: each star keeps the colour it was given "
                                       "(colour images; mono is not touched)")
            self.cb_colour.setChecked(st.value("ai5debug/sharpen_star_colour", True, type=bool))
            form.addRow("", self.cb_colour)
            # 12-14: Frank, "we can try a version that conserves star light ... only on faint stars". See
            # run_model's star_light. Off by default until he has judged the lower cores.
            self.cb_light = QCheckBox("Star light: a star gains no more light than it lost "
                                      "(linear images, mono or colour; stars near clipping are left alone)")
            self.cb_light.setChecked(st.value("ai5debug/sharpen_star_light", False, type=bool))
            form.addRow("", self.cb_light)
            # 12-17: Frank, "yes wire the round stars step in". See run_model's round_stars.
            self.cb_round = QCheckBox("Round stars: after Correct, three-pointed stars (a phone lens) are made round "
                                      "(decided for the whole image; an ordinary image is not changed)")
            self.cb_round.setChecked(st.value("ai5debug/sharpen_round_stars", True, type=bool))
            form.addRow("", self.cb_round)
            # 12-17: a TEST option, not in the engine. See bright_weight.
            self.cb_bright = QCheckBox("Bright-star pass (TEST, doubles the run time): bright and saturated stars "
                                       "come from a second run at a much darker stretch (linear images)")
            self.cb_bright.setChecked(st.value("ai5debug/sharpen_bright_pass", False, type=bool))
            form.addRow("", self.cb_bright)
        elif kind == "denoise":
            # Frank 2026-12-12: "Normal is just normal without any frequency stuff. then if you want to enable
            # frequency based denoising normal goes to 0 and we do the frequency based slider. walking would be yet
            # a 3rd option where the others are all 0. that is how the net was trained". Three options, one at a
            # time, each a trained mode of n6 (dn_generator.sample_modes), never a mix of each other:
            #   Normal         the plain denoiser (trained noisy -> clean): a luminance and a colour amount
            #   Frequency      fine = the High frequency mode, coarse = the Low frequency mode; Normal is not used
            #   Walking noise  the walking-noise denoiser (it removes normal noise too): the same two amounts
            # Inside the net Normal is NAMED by the controls 1 1 1 1 and Walking by that with walking 1 (High 1 0 1 0,
            # Low 0 1 0 1): names only, no slider here reaches them.
            self.cmb_mode = QComboBox()
            for lab, key, tip in (
                    ("Normal", "normal", f"Removes the noise finer than {DN_NORMAL_SCALE:g} px and leaves everything "
                                         "coarser alone (the net's High frequency mode at that scale: no tile "
                                         "bands). The box below gives the Normal mode as trained."),
                    ("Banding", "banding", "Banding only: the net finds it, and only what runs along whole rows and "
                                           "whole columns of the frame is removed. The noise is left as it is "
                                           "(run Normal for that)."),
                    ("Frequency (fine / coarse)", "freq", "Fine = the High frequency mode (removes the fine grain), "
                                                          "coarse = the Low frequency mode (removes the large, "
                                                          "blotchy noise). Normal is not used."),
                    ("Walking noise", "walking", "The walking-noise denoiser (trained on Frank's walking pairs -> "
                                                 "clean; it removes normal noise too).")):
                self.cmb_mode.addItem(lab, key)
                self.cmb_mode.setItemData(self.cmb_mode.count() - 1, tip, Qt.ItemDataRole.ToolTipRole)
            self.cmb_mode.setCurrentIndex(max(self.cmb_mode.findData(st.value("ai5debug/denoise_mode", "normal",
                                                                              type=str)), 0))
            form.addRow("Mode:", self.cmb_mode)
            self.sp_lum, self.sp_col = QDoubleSpinBox(), QDoubleSpinBox()
            for sb, key, lab, tip in ((self.sp_lum, "lum", "Luminance amount:",
                                       "How much of the luminance noise the denoiser found is removed (1 = all, 0 = none)."),
                                      (self.sp_col, "col", "Colour amount:",
                                       "How much of the colour noise the denoiser found is removed (1 = all, 0 = none).\n"
                                       "Nothing to do on a mono image.")):
                sb.setRange(0.0, 1.0)
                sb.setSingleStep(0.05)
                sb.setDecimals(2)
                sb.setValue(st.value(f"ai5debug/denoise_{key}", 1.0, type=float))
                sb.setToolTip(tip)
                form.addRow(lab, sb)
            self.cb_old = QCheckBox("Older net (n1 - n4): give these sliders to the net itself")
            self.cb_old.setToolTip("n1 - n4 were trained with the four sliders and walking as real controls.\n"
                                   "Leave it off for n5 and later (trained modes).")
            self.cb_old.setChecked(st.value("ai5debug/denoise_oldnet", False, type=bool))
            for key, lab, lo, hi, dflt, tip in (
                    ("lum_fine", "Luma fine:", 0.0, 1.0, 1.0, "Share taken of the luminance the High frequency mode removes."),
                    ("lum_coarse", "Luma coarse:", 0.0, 1.0, 1.0, "Share taken of the luminance the Low frequency mode removes."),
                    ("col_fine", "Colour fine:", 0.0, 1.0, 1.0, "Share taken of the colour the High frequency mode removes."),
                    ("col_coarse", "Colour coarse:", 0.0, 1.0, 1.0, "Share taken of the colour the Low frequency mode removes."),
                    ("scale", "Fine / coarse scale (px):", DN_SCALE_LO, DN_SCALE_HI, DN_SCALE_DEFAULT,
                     "Where fine ends and coarse begins."),
                    ("walking", "Walking noise:", 0.0, 1.0, 0.0, "Older nets only: their walking control.")):
                sb = QDoubleSpinBox()
                sb.setRange(lo, hi)
                sb.setSingleStep(0.5 if key == "scale" else 0.05)
                sb.setDecimals(1 if key == "scale" else 2)
                sb.setValue(st.value(f"ai5debug/denoise_{key}", dflt, type=float))
                sb.setToolTip(tip)
                if key == "walking":                    # under the check box that brings it in
                    form.addRow("", self.cb_old)
                form.addRow(lab, sb)
                self.sp.append(sb)
            # Frank 2026-12-13: the Low frequency (coarse) denoise only where the signal is weak (_dn_snr_gate)
            self.sp_snr = QDoubleSpinBox()
            self.sp_snr.setRange(0.0, 50.0)
            self.sp_snr.setSingleStep(0.5)
            self.sp_snr.setDecimals(1)
            self.sp_snr.setSpecialValueText("Off (everywhere)")
            self.sp_snr.setValue(st.value("ai5debug/denoise_snr", 3.0, type=float))
            self.sp_snr.setToolTip("The coarse (Low frequency) denoise works only where the signal is weak: where the\n"
                                   "smoothed, star-free image stands less than this many times the sky's own blotchiness\n"
                                   "above the fitted sky. It fades out by twice that. Higher = more of the frame.\n"
                                   "Nebula, galaxies and the surroundings of bright stars are left alone. The fine\n"
                                   "sliders are not affected. 0 = off: coarse denoise everywhere, as before.")
            form.addRow("Coarse only below SNR:", self.sp_snr)
            self.cb_gate = QCheckBox("Also open the low-SNR mask as a new view (white = coarse denoise applied)")
            self.cb_gate.setChecked(st.value("ai5debug/denoise_gate_view", False, type=bool))
            form.addRow("", self.cb_gate)
            # Frank 2026-12-13, tile bands at a strong stretch: see DN_NORMAL_SCALE and DN_KEEP_ABOVE
            self.sp_keep = QDoubleSpinBox()
            self.sp_keep.setRange(0.0, 256.0)
            self.sp_keep.setSingleStep(8.0)
            self.sp_keep.setDecimals(0)
            self.sp_keep.setSpecialValueText("Off")
            self.sp_keep.setValue(st.value("ai5debug/denoise_keep_above", DN_KEEP_ABOVE, type=float))
            self.sp_keep.setToolTip("Nothing the denoiser does may change the image above this size: the brightness of\n"
                                    "areas wider than this stays exactly as it came in, so tiles cannot shift against\n"
                                    "each other. The coarse (Low frequency) part is exempt: large blotches are its job.\n"
                                    "0 = off.")
            form.addRow("No change above (px):", self.sp_keep)
            self.cb_trained = QCheckBox("Normal as the net was trained (removes banding and large-scale noise; "
                                        "shows tile bands)")
            self.cb_trained.setToolTip(f"Off: Normal removes the noise finer than {DN_NORMAL_SCALE:g} px and leaves "
                                       "everything coarser alone\n(the net's High frequency mode; no tile bands). "
                                       "On: the Normal mode as trained, for comparison.")
            self.cb_trained.setChecked(st.value("ai5debug/denoise_normal_trained", False, type=bool))
            form.addRow("", self.cb_trained)
            self._dn_form = form
            self.cmb_mode.currentIndexChanged.connect(self._dn_mode_changed)
            self.cb_old.toggled.connect(self._dn_mode_changed)
            self._dn_mode_changed()
        elif kind == "dust":
            # The net writes a map of the light the dust took; these rows only say how that map is used.
            self.sp_strength = QDoubleSpinBox()
            self.sp_strength.setRange(0.0, 2.0)
            self.sp_strength.setSingleStep(0.05)
            self.sp_strength.setDecimals(2)
            self.sp_strength.setValue(st.value("ai5debug/dust_strength", 1.0, type=float))
            self.sp_strength.setToolTip("How much of what the net found is corrected: 1 = all of it.")
            form.addRow("Strength:", self.sp_strength)
            self.cmb_dust = QComboBox()
            self.cmb_dust.addItem("Divide (as a flat would)", "divide")
            self.cmb_dust.addItem("Subtract (add the missing light back)", "subtract")
            self.cmb_dust.setCurrentIndex(max(self.cmb_dust.findData(st.value("ai5debug/dust_mode", "divide", type=str)), 0))
            self.cmb_dust.setToolTip("Divide: the image is divided by a dust flat made from the map, so stars and nebula\n"
                                     "under a mote are lifted by the same share as the sky (what a real flat does).\n"
                                     "Subtract: the missing light is added back as a smooth amount.")
            form.addRow("Correction:", self.cmb_dust)
            self.sp_width = QDoubleSpinBox()
            self.sp_width.setRange(640, 3072)
            self.sp_width.setSingleStep(128)
            self.sp_width.setDecimals(0)
            self.sp_width.setValue(st.value("ai5debug/dust_width", float(DUST_WIDTH), type=float))
            self.sp_width.setToolTip("The image is shrunk to this width for the net (trained on frames 640 - 1536 px wide;\n"
                                     f"its checks ran at {DUST_WIDTH}). Larger: small sharp motes are seen better, very\n"
                                     "large donuts worse.")
            form.addRow("Working width (px):", self.sp_width)
            self.cb_agree = QCheckBox("Keep only what three working sizes agree on (slower, far fewer false patches)")
            self.cb_agree.setToolTip("The map is made at this width, 3/4 of it and 2/3 of it, and kept only where all three\n"
                                     "see the same thing. Real donuts agree; patches the net invents change with the size.")
            self.cb_agree.setChecked(st.value("ai5debug/dust_agree", True, type=bool))
            form.addRow("", self.cb_agree)
            self.cb_union = QCheckBox(f"Two working widths: this one and {DUST_WIDTH_WIDE} px (about twice as slow)")
            self.cb_union.setToolTip("The whole run is made a second time at the wider working width, and each pixel takes\n"
                                     "the stronger of the two corrections. Small sharp motes show at the normal width,\n"
                                     "large faint rings at the wide one, and no single width shows both.\n"
                                     "It can only add corrections: a false patch of either width comes in too.")
            self.cb_union.setChecked(st.value("ai5debug/dust_union", False, type=bool))
            form.addRow("", self.cb_union)
            self.cb_map = QCheckBox("Also open the dust map as a new view (mid grey = nothing found)")
            self.cb_map.setToolTip("Dark = a dust shadow, bright = light the dust added (a moved mote the flat\n"
                                   "over-corrected). Drawn at +-3 sigma of the frame's noise.")
            self.cb_map.setChecked(st.value("ai5debug/dust_map", True, type=bool))
            form.addRow("", self.cb_map)
            lin = QLabel("Run it on the linear image, before any stretch: the net was trained on linear masters.")
            lin.setWordWrap(True)
            form.addRow("", lin)
        elif kind == "planetary":
            # Its own net (C:/ai5_runs/ai5_planetary, p4 on): it is told a blur size, or estimates one itself.
            self.cmb_pl = QComboBox()
            for lab, key in (("Auto (the net estimates the blur)", "auto"), ("Told (the size below)", "told"),
                             ("Blind (told nothing)", "blind")):
                self.cmb_pl.addItem(lab, key)
            self.cmb_pl.setCurrentIndex(max(self.cmb_pl.findData(
                st.value("ai5debug/planetary_blur_mode", "auto", type=str)), 0))
            self.cmb_pl.setToolTip("Auto: the net's second output estimates the blur size, one number for the whole\n"
                                   "image, and is told 1.1x that. Told: the size below. Blind: no size at all.")
            form.addRow("Blur size:", self.cmb_pl)
            self.sp_pl_px = QDoubleSpinBox()
            self.sp_pl_px.setRange(0.5, 40.0)
            self.sp_pl_px.setSingleStep(0.5)
            self.sp_pl_px.setDecimals(1)
            self.sp_pl_px.setSuffix(" px")
            self.sp_pl_px.setValue(st.value("ai5debug/planetary_blur_px", 4.0, type=float))
            self.sp_pl_px.setToolTip("The blur to remove, as a FWHM in pixels. Trained with \"remove this much blur,\n"
                                     "never more than there is\": a size that is too large is capped, one that is\n"
                                     "too small leaves blur. So it works as a strength control.")
            form.addRow("Blur (FWHM):", self.sp_pl_px)
            self.cmb_pl.currentIndexChanged.connect(
                lambda *_: self.sp_pl_px.setEnabled(self.cmb_pl.currentData() == "told"))
            self.sp_pl_px.setEnabled(self.cmb_pl.currentData() == "told")
            self.sp_pl_amount = QDoubleSpinBox()
            self.sp_pl_amount.setRange(0.0, 1.0)
            self.sp_pl_amount.setSingleStep(0.05)
            self.sp_pl_amount.setDecimals(2)
            self.sp_pl_amount.setValue(st.value("ai5debug/planetary_amount", 1.0, type=float))
            self.sp_pl_amount.setToolTip("How much of the blur the net takes out (told blur only: blind blends).")
            form.addRow("Amount:", self.sp_pl_amount)
            pln = QLabel("For the Sun, the Moon and planets. Run it on the stack itself, before wavelets or any "
                         "other sharpening. There is no stretch: the level is only scaled, so a black sky stays "
                         "black. Look at solar results with the off-limb lifted as well.")
            pln.setWordWrap(True)
            form.addRow("", pln)
        elif kind == "superres":
            self.cmb_sr = QComboBox()
            for s_ in SR_SCALES:
                self.cmb_sr.addItem(f"{s_}x", s_)
            self.cmb_sr.setCurrentIndex(max(self.cmb_sr.findData(st.value("ai5debug/superres_scale", 2, type=int)), 0))
            self.cmb_sr.setToolTip("One net for all three scales. The image is enlarged with a bicubic first; the net\n"
                                   "then takes out what the bicubic left (softness, ringing, stair-steps).")
            form.addRow("Scale:", self.cmb_sr)
            self.sp_grain = QDoubleSpinBox()
            self.sp_grain.setRange(0.0, 1.5)
            self.sp_grain.setSingleStep(0.25)
            self.sp_grain.setDecimals(2)
            self.sp_grain.setValue(st.value("ai5debug/superres_grain", 0.0, type=float))
            self.sp_grain.setToolTip("An enlarged image has no fine grain: it is not in the small image, so nothing can\n"
                                     "recover it. This ADDS it: new random noise, only at the fine scales the\n"
                                     "enlargement left empty, as strong and as soft as the image's own noise.\n"
                                     "0 = none (nothing invented). 1 = what an image taken at that sampling would show.\n"
                                     "None is added on star cores. The same image and scale always get the same grain.")
            form.addRow("Grain:", self.sp_grain)
            srn = QLabel("The result is a larger image, as one undoable step. Grain adds new random fine noise "
                         "(0 = none, 1 = as much as an image taken at that size would have); it is not "
                         "recovered detail. For AI4 on the same image: Cosmic Clarity, mode Super Resolution. "
                         "Large frames at 4x need a lot of memory.")
            srn.setWordWrap(True)
            form.addRow("", srn)
        else:
            self.cb_stars = QCheckBox("Also open the star layer (input - starless) as a new view")
            self.cb_stars.setChecked(st.value("ai5debug/darkstar_stars", True, type=bool))
            form.addRow("", self.cb_stars)
            # 12-14: a soft far spike that was denoised first is left as a faint line. See run_darkstar_engine.
            self.cb_dsclean = QCheckBox("Diffraction spike leftovers: take out the faint straight line a far spike "
                                        "can leave after Denoise (no such line found = no change)")
            self.cb_dsclean.setChecked(st.value("ai5debug/darkstar_spike_clean", True, type=bool))
            form.addRow("", self.cb_dsclean)
            # 12-16: Frank approved (LBN 796 mottle). On by default. cosmicclarity_engines/ai5_grain.py
            self.cb_dsgrain = QCheckBox("Sky grain: give the smooth patches where stars were taken out the sky's own "
                                        "grain and level (nothing filled = no change)")
            self.cb_dsgrain.setChecked(st.value("ai5debug/darkstar_grain", True, type=bool))
            form.addRow("", self.cb_dsgrain)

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
        b_lic = QPushButton("AI5 licence…")
        b_lic.setToolTip("The window a member sees: enter the licence key, download the released AI5 models.\n"
                         "This dialog still runs the checkpoint files named above, not the released models.")
        b_lic.clicked.connect(self._licence)
        btns.addWidget(b_lic)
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
    def _licence(self):
        from setiastro.saspro.ai5_license_dialog import open_ai5_licence_dialog
        open_ai5_licence_dialog(self)

    def _browse(self, ed):
        start = os.path.dirname(ed.text()) or {"sharpen": SHARPEN_RUNS, "denoise": DENOISE_RUNS,
                                               "dust": DUST_RUNS, "superres": SUPERRES_RUNS,
                                               "planetary": PLANETARY_RUNS}.get(self.kind, DARKSTAR_RUNS)
        fn, _ = QFileDialog.getOpenFileName(self, "AI5 checkpoint", start, "Checkpoints (*.pt *.pth);;All files (*)")
        if fn:
            ed.setText(fn)

    def _dn_mode_changed(self, *_):
        """Denoise: Normal and Walking noise have the luminance / colour amounts, Frequency the fine / coarse sliders;
        rows the option does not use are hidden."""
        freq = self.cmb_mode.currentData() == "freq"
        band = self.cmb_mode.currentData() == "banding"     # Banding: no amounts, nothing else to set
        new = freq and not self.cb_old.isChecked()          # the SNR limit acts on a trained Low frequency mode
        rows = ([(self.sp_lum, not (freq or band)), (self.sp_col, not (freq or band)), (self.cb_old, freq),
                 (self.sp[5], freq and self.cb_old.isChecked()), (self.sp_snr, new), (self.cb_gate, new),
                 (self.sp_keep, not (freq and self.cb_old.isChecked()) and not band),
                 (self.cb_trained, self.cmb_mode.currentData() == "normal")]
                + [(self.sp[k], freq) for k in range(5)])
        hide = getattr(self._dn_form, "setRowVisible", None)     # Qt 6.4 on; older: greyed out instead
        for w, on in rows:
            w.setEnabled(on)
            if hide is not None:
                hide(w, on)
        if hide is not None and self.isVisible():                 # the window follows the rows that are left
            self.layout().activate()
            self.resize(self.width(), self.sizeHint().height())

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
        pre = blend = gate = dn = None
        if self.kind == "sharpen":
            for key, v in zip(("star", "neb", "corr"), ctrl):
                st.setValue(f"ai5debug/sharpen_{key}", v)
            st.setValue("ai5debug/sharpen_pre_on", self.cb_pre.isChecked())
            st.setValue("ai5debug/sharpen_spike_rule", self.cb_spike.isChecked())
            st.setValue("ai5debug/sharpen_star_colour", self.cb_colour.isChecked())
            st.setValue("ai5debug/sharpen_star_light", self.cb_light.isChecked())
            st.setValue("ai5debug/sharpen_round_stars", self.cb_round.isChecked())
            st.setValue("ai5debug/sharpen_bright_pass", self.cb_bright.isChecked())
            if self.cb_pre.isChecked():
                pre = self.ed_pre.text().strip().strip('"')
                if not os.path.isfile(pre):
                    QMessageBox.warning(self, TITLES[self.kind], f"Correct checkpoint not found:\n{pre}")
                    return
                st.setValue("ai5debug/sharpen_pre_ckpt", pre)
                ctrl = (ctrl[0], ctrl[1], 0.0)
        elif self.kind == "denoise":
            mode = self.cmb_mode.currentData()
            lum, col = round(self.sp_lum.value(), 4), round(self.sp_col.value(), 4)
            old = self.cb_old.isChecked()
            # the net's banding input (its 7th control) has no slider: the mode nets always remove banding in Normal /
            # Walking and were given that input at random (dn_generator.sample_modes; n6 30k: 0 against 1 moves the
            # result by ~6 % of what the mode removes, with no meaning). Always 0.
            ctrl = ctrl + (0.0,)
            for key, v in zip(("mode", "lum", "col", "lum_fine", "lum_coarse", "col_fine", "col_coarse", "scale",
                               "walking"), (mode, lum, col) + ctrl):
                st.setValue(f"ai5debug/denoise_{key}", v)
            st.setValue("ai5debug/denoise_oldnet", old)
            dn = (float(self.sp_keep.value()), mode == "normal" and self.cb_trained.isChecked(), False)
            st.setValue("ai5debug/denoise_keep_above", dn[0])
            st.setValue("ai5debug/denoise_normal_trained", self.cb_trained.isChecked())
            if mode == "banding":                       # the trained Normal mode finds it; whole lines only are taken
                blend = {"normal": (1.0, 1.0)}
                dn = (0.0, True, True)
                ctrl = _DN_MODES["normal"][:4] + (ctrl[4], 0.0, 0.0)
                self._dn_name = "AI5 Denoise debug Banding (whole lines)"
            elif mode != "freq":                        # Normal or Walking noise: that trained mode x the two amounts
                if max(lum, col) <= 0:
                    QMessageBox.information(self, TITLES[self.kind],
                                            "The luminance and colour amounts are both 0: nothing to remove.")
                    return
                blend = {mode: (lum, col)}
                ctrl = _DN_MODES[mode][:4] + (ctrl[4], _DN_MODES[mode][4], 0.0)
                self._dn_name = ("AI5 Denoise debug " + self.cmb_mode.currentText() + f", L {lum:g} C {col:g}"
                                 + (" (as trained)" if dn[1] else ""))
            elif old:                                   # n1 - n4: the sliders are the net's own controls
                self._dn_name = "AI5 Denoise debug L {0:g}/{1:g} C {2:g}/{3:g} at {4:g} px, walk {5:g}".format(*ctrl)
            else:                                       # fine = the High frequency mode, coarse = the Low frequency mode
                blend = _dn_freq_weights(ctrl[0], ctrl[1], ctrl[2], ctrl[3])
                if not blend:
                    QMessageBox.information(self, TITLES[self.kind], "All four amounts are 0: nothing to remove.")
                    return
                ctrl = ctrl[:5] + (0.0, 0.0)
                self._dn_name = "AI5 Denoise debug Frequency, L {0:g}/{1:g} C {2:g}/{3:g} at {4:g} px".format(*ctrl)
                snr = round(self.sp_snr.value(), 2)
                st.setValue("ai5debug/denoise_snr", snr)
                st.setValue("ai5debug/denoise_gate_view", self.cb_gate.isChecked())
                if snr > 0 and "low" in blend:
                    gate = snr
                    self._dn_name += f", coarse below SNR {snr:g}"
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
            st.setValue("ai5debug/darkstar_spike_clean", self.cb_dsclean.isChecked())
            st.setValue("ai5debug/darkstar_grain", self.cb_dsgrain.isChecked())
            engine = (mono, self.cmb_path.currentData(), self.cb_dsclean.isChecked(), self.cb_dsgrain.isChecked())
        dust = None
        if self.kind == "dust":
            dust = (round(self.sp_strength.value(), 4), self.cmb_dust.currentData(), self.cb_agree.isChecked(),
                    int(self.sp_width.value()), DUST_WIDTH_WIDE if self.cb_union.isChecked() else 0)
            for key, v in zip(("strength", "mode", "agree", "width"), dust):
                st.setValue(f"ai5debug/dust_{key}", v)
            st.setValue("ai5debug/dust_union", self.cb_union.isChecked())
            st.setValue("ai5debug/dust_map", self.cb_map.isChecked())
            if dust[0] <= 0:
                QMessageBox.information(self, TITLES[self.kind], "Strength is 0: nothing to correct.")
                return
            self._dust_name = ("AI5 Dust Remover debug (" + os.path.basename(os.path.dirname(path)) + "/"
                               + os.path.splitext(os.path.basename(path))[0] + ", " + dust[1]
                               + (", 3 sizes" if dust[2] else "") + (f", x{dust[0]:g}" if dust[0] != 1.0 else "") + ")")
        sr, sr_grain = None, 0.0
        if self.kind == "superres":
            sr = int(self.cmb_sr.currentData())
            st.setValue("ai5debug/superres_scale", sr)
            sr_grain = float(self.sp_grain.value())
            st.setValue("ai5debug/superres_grain", sr_grain)
            self._sr_name = (f"AI5 Super Resolution debug {sr}x (" + os.path.basename(os.path.dirname(path)) + "/"
                             + os.path.splitext(os.path.basename(path))[0]
                             + (f", grain {sr_grain:g}" if sr_grain > 0 else "") + ")")
        pl = None
        if self.kind == "planetary":
            mode = self.cmb_pl.currentData()
            pl = (round(self.sp_pl_px.value(), 2) if mode == "told" else mode, round(self.sp_pl_amount.value(), 4))
            st.setValue("ai5debug/planetary_blur_mode", mode)
            st.setValue("ai5debug/planetary_blur_px", float(self.sp_pl_px.value()))
            st.setValue("ai5debug/planetary_amount", pl[1])
            if pl[1] <= 0:
                QMessageBox.information(self, TITLES[self.kind], "Amount is 0: nothing to sharpen.")
                return
            self._pl_name = ("AI5 Planetary Sharpening debug (" + os.path.basename(os.path.dirname(path)) + "/"
                             + os.path.splitext(os.path.basename(path))[0] + ", blur "
                             + (f"{pl[0]:g} px" if mode == "told" else mode)
                             + (f", amount {pl[1]:g}" if pl[1] != 1.0 else "") + ")")
        self._doc = doc
        self._ctrl = ctrl
        self._pre = pre
        w = _Worker(self.kind, path, self.cb_ema.isChecked(), doc.image, ctrl, self.cmb_dev.currentIndex() == 0, pre,
                    engine, blend, dust, gate, dn,
                    spike=(self.kind == "sharpen" and self.cb_spike.isChecked()),
                    colour=(self.kind == "sharpen" and self.cb_colour.isChecked()),
                    light=(self.kind == "sharpen" and self.cb_light.isChecked()), sr=sr, grain=sr_grain, pl=pl,
                    rnd=(self.kind == "sharpen" and self.cb_round.isChecked()),
                    bright=(self.kind == "sharpen" and self.cb_bright.isChecked()))
        w.progress.connect(self._on_progress)
        w.done.connect(self._on_done)
        w.failed.connect(self._on_failed)
        w.step.connect(self._on_step)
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
        self.lbl_status.setText(f"{'Channel' if self.kind == 'dust' else 'Tile'} {i} / {n}")

    def _on_step(self, text):                            # after the last tile: say what is running (Frank 12-16)
        if self._closed:
            return
        self.bar.setRange(0, 0)                          # a busy bar: these steps have no count
        self.lbl_status.setText(text[:1].upper() + text[1:] + " ...")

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
            name += "{0:g}/{1:g}/{2:g}".format(*self._ctrl)
            name += f" ({step})" if step else ""
        elif self.kind == "denoise":
            name = self._dn_name + (f" ({step})" if step else "")
        elif self.kind == "dust":
            name = self._dust_name
        elif self.kind == "superres":
            name = self._sr_name
        elif self.kind == "planetary":
            name = self._pl_name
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
        # the second picture: Dark Star's star layer, the Dust Remover's map, or Denoise's low-SNR mask
        extra = {"dust": ("cb_map", "dustmap"), "denoise": ("cb_gate", "lowSNR_mask")}.get(self.kind, ("cb_stars", "stars"))
        cb_extra = getattr(self, extra[0], None)
        if stars is not None and cb_extra is not None and cb_extra.isChecked():
            dm = self._docman()
            try:
                base = os.path.splitext(str(doc.display_name() if callable(getattr(doc, "display_name", None))
                                            else getattr(doc, "display_name", "image") or "image"))[0]
            except Exception:
                base = "image"
            if dm is not None:
                dm.open_array(stars, metadata={"bit_depth": "32-bit floating point",
                                               "is_mono": stars.ndim == 2 or stars.shape[-1] == 1},
                              title=f"{base}_AI5_{extra[1]}")
        self.lbl_status.setText(f"Done: {info}")
        print(f"[ai5debug] {name}: {info}")

    def closeEvent(self, ev):
        self._closed = True
        if self._worker is not None:            # it finishes on its own (kept in _LIVE); its result is dropped
            self._worker.cancel()
        super().closeEvent(ev)
