# src/setiastro/saspro/cosmicclarity_engines/ai5_engine.py
# SetiAstro Suite Pro -- Cosmic Clarity 5 (AI5): the networks and how they are run.
#
# Copyright (c) 2026 Franklin Marek / SetiAstro
"""
Cosmic Clarity 5. One copy of the run code for the tools (Cosmic Clarity, Remove Stars) and for the --ai5debug
dialogs, which is where every rule below was measured and judged on real masters.

  sharpen_ai5(img, ...)     Correct (aberrations) then Sharpen: two AI5Nets in one stretch. Sharpen takes the star
                            amount and the nonstellar amount as inputs. After it, the far-spike rule (ai5_spikes).
  denoise_ai5(img, ...)     One AI5Net at width 64 with trained modes. Four options, one at a time: Normal (the
                            noise finer than DN_NORMAL_SCALE), Banding (whole rows and columns only), Frequency
                            (fine = the High frequency mode, coarse = the Low frequency mode, the coarse part only
                            where the signal is weak) and Walking noise.
  darkstar_ai5(img, ...)    A mono and a colour model through darkstar_engine's own code (Hybrid: the mono model on
                            the luminance, the colour model for the colour), starless = min(starless, input), then
                            the spike-leftover clean-up (ai5_spikes).
  dust_ai5(img, ...)        The Dust and Donut Remover (ai5_dust).
  superres_ai5(img, ...)    Super Resolution (ai5_superres): bicubic 2x / 3x / 4x, then one AI5Net with the scale
                            as its control; grain can be added. The result is a larger image.

The models are the released, licensed files (ai5_license): named "ai5:<file>" here and unlocked in memory. A plain
path is a training checkpoint, which only the --ai5debug dialogs pass.

Shared by Sharpen, Denoise and Dark Star: each engine's own linear test, stretch and unstretch (sharpen_engine,
denoise_engine, darkstar_engine), so AI4 and AI5 differ only by the network; 0.0 = no-data is kept out of the
stretch (NODATA_FILL); on colour, equal channel backgrounds for the net (EQ_BG_KINDS). Mono runs as R = G = B and
comes back mono.

run_stage(stage, img, preset) runs one of them from a Cosmic Clarity preset's keys (the dialog's, a shortcut's or a
script's), after checking that the licence and the models it needs are on this computer.

Devices: CUDA; on a Windows computer without it, the released nets' ONNX twins on ONNX Runtime with DirectML
(ai5_onnx: AMD and Intel cards, as AI4 does there; the Dust net stays on the CPU); on an Apple Silicon Mac
Apple's GPU (MPS, from 2.3.0.post2: _backend_guard.ai5_device, with a first-tile check against the CPU and a
rerun on the CPU if MPS fails); else the CPU. Intel's PyTorch backend (XPU) is not used.
numpy at import; torch, OpenCV, the engines (and, for Dark Star, remove_stars' two padding helpers) only when
something runs.
"""

from __future__ import annotations

import contextlib
import math
import os
import threading
import time

import numpy as np

from setiastro.saspro.cosmicclarity_engines._backend_guard import (EngineCancelled, ai5_device, full_error_text, mps_empty_cache,
                                                                    mps_fallback, mps_verify)
from setiastro.saspro.cosmicclarity_engines.ai5_dust import DUST_MODEL, DUST_WIDTH, DUST_WIDTH_WIDE, run_dust
from setiastro.saspro.cosmicclarity_engines.ai5_superres import SR_MODEL, SR_SCALES, run_superres
from setiastro.saspro.cosmicclarity_engines.ai5_planetary import PL_MODEL, run_planetary
from setiastro.saspro.cosmicclarity_engines._gpu_thread import gpu_thread_entry
from setiastro.saspro.runtime_torch import np_to_torch, torch_to_np

Cancelled = EngineCancelled            # raised when the cancelled() callback says so

# AI5 Denoise, the Normal option's own network (model set 5.5.0). Frank 2026-12-20, on his NGC 2170 stack: "our
# normal is taking out tons of low frequency detail. we need normal to behave like AI4 normal". The stand-in used
# until then (the main net's High frequency mode at DN_NORMAL_SCALE) was trained on tiles carrying blotches up to
# 30 px and takes 5 - 20 px dark lanes for them. This net is trained plain noisy -> clean and nothing else ('plain'
# labels; no banding, every target keeps what its input has above 16 px), and is a second Denoise file (Frank: "its
# own second file is fine, ship it that way. yeah we tried folding too much into normal"). The main net keeps
# Walking, Frequency and Banding. See denoise_normal_model.
DN_NORMAL_MODEL = "deep_denoise_normal_AI5.pth"

# AI5 Lite Denoise: a width-32 network (the two above are width 64) taught by the Normal network, for slower
# computers: about twice as fast on a CPU, and a tile takes about a third of the memory. Frank 2026-12-28, on the
# candidate's sheets: "ai5 lite denoise looks perfect ... we disable banding/freq/walking if they select LITE. it
# is just "normal" denoising for LITE". So it is a third Denoise file with the Normal option only, used when the
# caller asks for it and the file is on this computer (denoise_lite_model); a run without it is the standard Normal.
DN_LITE_MODEL = "deep_denoise_lite_AI5.pth"

# AI5 Lite Correct and Lite Sharpen: nets with a half-resolution trunk (stem 2, width 48: the picture goes in as 12
# channels at half size, see _ai5_layout), taught by the released Correct (c52) and Sharpen (s20), for slower
# computers: the net alone takes under half the time on a CPU. Frank 2026-12-29: "yes we need the option for correct
# and sharpen obviously". Each is one more file, used when the caller asks for it and the file is on this computer
# (lite_model); a run without it is the standard net. Lite Sharpen keeps s20's stars and about four fifths of its
# nebula detail. Lite Correct is the weaker of the two: against c52 a bright star keeps about 8 % less of its light
# inside 3 px, and strongly elongated corner stars are rounded less.
CORRECT_LITE_MODEL = "deep_correct_lite_AI5.pth"
SHARPEN_LITE_MODEL = "deep_sharpen_lite_AI5.pth"

# The released models (ai5_license's manifest names)
AI5_MODELS = {"sharpen": "deep_sharpen_AI5.pth", "correct": "deep_correct_AI5.pth",
              "denoise": "deep_denoise_AI5.pth", "darkstar_color": "darkstar_color_AI5.pth",
              "darkstar_mono": "darkstar_mono_AI5.pth", "dust": DUST_MODEL, "superres": SR_MODEL,
              "planetary": PL_MODEL, "denoise_normal": DN_NORMAL_MODEL, "denoise_lite": DN_LITE_MODEL,
              "correct_lite": CORRECT_LITE_MODEL, "sharpen_lite": SHARPEN_LITE_MODEL,
              "satellite": "satellite_AI5.pth"}        # ai5_satellite.SAT_MODEL: its own engine, behind satellite_engine


def released(kind: str) -> str:
    """The name run_model / run_darkstar_engine / run_dust take for a released model."""
    return "ai5:" + AI5_MODELS[kind]


def _cpu_channels_last(torch, dev) -> bool:
    """A net that runs on the CPU: lay its weights out N H W C ('channels last')? The convolution library PyTorch
    uses on x86 processors (oneDNN) then skips its own re-layout at every layer. Measured 2026-12-28 on one 512 px
    tile, 8 threads: Correct / Sharpen / Super-Resolution / Planetary 1.5 -> 0.9 s, both Denoise nets 4.5 -> 2.6 s,
    Dark Star 1.8 -> 1.2 s. The tiles need no change: the net alone decides it (a tile laid out either way gives the
    same values at the same speed). The values equal the plain layout's to float rounding (largest difference 4e-07
    of full scale), not bit for bit. Only where it was measured: an x86 processor with that library, never a GPU.
    SASPRO_AI5_CPU_LAYOUT=0 keeps the plain layout."""
    try:
        if getattr(dev, "type", None) != "cpu" or os.environ.get("SASPRO_AI5_CPU_LAYOUT", "1").strip() == "0":
            return False
        import platform
        return (platform.machine().lower() in ("amd64", "x86_64", "x86", "i386", "i686")
                and bool(torch.backends.mkldnn.is_available()))
    except Exception:
        return False


def _amp(torch, dev):
    """bfloat16 autocast on a CUDA device that has it, else full precision."""
    if dev.type == "cuda":
        try:
            if torch.cuda.is_bf16_supported():
                return torch.autocast("cuda", dtype=torch.bfloat16)
        except Exception:
            pass
    return contextlib.nullcontext()


DN_SCALE_LO, DN_SCALE_HI, DN_SCALE_DEFAULT = 1.5, 32.0, 6.0   # px; dn_generator's scale control (log 1.5 - 32)
CHUNK, OVERLAP, BORDER, TLC = 512, 64, 5, 256
LINEAR_BELOW = {"sharpen": 0.08, "denoise": 0.05}      # an image whose median lies less than this above its minimum is linear
# AI5 Denoise has its own tiling, whatever CHUNK becomes: full-size tiles at steps of half a tile, blended with
# weights that fall to 0 at a tile's edges over half the tile, so the image is built from tile centres (_dn_starts,
# _dn_window, _DnBlend); an image that fits one tile is one pass. Frank 2026-12-12, n6 at the engines' tiling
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
DN_CPU_NEED_GB = 10.0       # free memory for 2048 px CPU tiles: one takes 6.5 GB (measured), a 1024 px one 2.2


def _dn_cpu_tile() -> int:
    """Denoise's tile on the CPU: 2048 px where the memory is free for it, else the GPU's 1024 px. One 2048 px
    tile of the width-64 net takes 6.5 GB; on a 16 GB laptop that went to the swap file. Same time per megapixel."""
    try:
        import psutil
        return DN_TILE_CPU if psutil.virtual_memory().available >= DN_CPU_NEED_GB * 2 ** 30 else DN_TILE_GPU
    except Exception:
        return DN_TILE_GPU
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


def _ai5net_class(torch, n_ctrl=3):
    """AI5 Sharpen's network (ai5_model.py of the training scripts), same parameter names.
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


def _ai5_layout(sd):
    """An AI5 net's layout as its checkpoint has it -> the keyword arguments of the net class. The released nets:
    width 32 (Denoise 64), blocks (2, 4, 6, 8) / 4 / (2, 2, 2, 2), stem 1. A Lite net may be narrower, have other
    block counts, and start at half resolution (stem 2: its first layer takes 12 channels)."""
    def blocks(prefix):
        n = {}
        for k in sd:
            if k.startswith(prefix):
                i, j = k[len(prefix):].split(".")[:2]
                n[int(i)] = max(n.get(int(i), 0), int(j) + 1)
        return tuple(n[i] for i in sorted(n))

    kw = {}
    if "intro.weight" in sd:
        kw["width"] = int(sd["intro.weight"].shape[0])
        stem = int(round(math.sqrt(int(sd["intro.weight"].shape[1]) / 3.0)))
        if stem > 1:
            kw["stem"] = stem
    enc, dec = blocks("encoders."), blocks("decoders.")
    mid = max((int(k.split(".")[1]) + 1 for k in sd if k.startswith("middle.")), default=0)
    if enc and dec and mid:
        kw.update(enc_blk_nums=enc, dec_blk_nums=dec, middle_blk_num=mid)
    if 16 % (int(kw.get("stem", 1)) * 2 ** len(enc or (0,) * 4)):
        raise ValueError("this AI5 net needs tiles in multiples of %d px; the engine pads them to 16"
                         % (int(kw.get("stem", 1)) * 2 ** len(enc)))
    return kw


def load_net(kind, path, ema, torch, dev):
    """path: "ai5:<released model name>" or the path of a training checkpoint. -> (net on dev with TLC 256,
    description)."""
    from setiastro.saspro.cosmicclarity_engines._tlc import set_tlc
    from setiastro.saspro.cosmicclarity_engines.darkstar_engine import (_build_darkstar_nafnet_model,
                                                                         _extract_state_dict, _strip_common_prefixes)
    released = str(path).startswith("ai5:")              # a released model: unlocked in memory (ai5_license)
    if released:
        from setiastro.saspro import ai5_license
        ck = ai5_license.load_checkpoint(str(path)[4:], torch)
    else:
        ck = torch.load(path, map_location="cpu", weights_only=False)    # a training file of one's own (--ai5debug)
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
    if _cpu_channels_last(torch, dev):                  # an x86 processor: the same values, about 1.6x the speed
        net = net.to(memory_format=torch.channels_last)
    net.ds_head = head
    # AI5 Denoise: which mode labels the net was trained with (train_dn.py writes it; None = n6 and earlier)
    net.dn_scheme = ck.get("scheme") if isinstance(ck, dict) else None
    # AI5 Planetary Sharpening: its control scheme (blur control, code divisor, control gain; ai5_planetary)
    net.pl_meta = ({k: ck[k] for k in ("blur_ctrl", "code_div", "ctrl_gain") if k in ck}
                   if isinstance(ck, dict) else {})
    step = None
    if isinstance(ck, dict):
        step = ck.get("step") or (ck.get("ai5_darkstar") or {}).get("step") or (ck.get("poc") or {}).get("iter")
    # the run folder too (c2, s1, DS6_a ...): every run names its files step*.pt / last.pt
    if released:
        tag = (ck.get("ai5") or {}) if isinstance(ck, dict) else {}
        label = f"AI5 {tag.get('kind', kind)} {tag.get('release', '')}".strip()
    else:
        label = f"{os.path.basename(os.path.dirname(path))}/{os.path.basename(path)}"
    return net, (label + (f", step {step}" if step is not None else "") + f", {which}"
                 + (f", AI5 head '{head}'" if head else "")
                 + (f", half-resolution trunk (stem {stem})" if stem > 1 else "")
                 + (", one switch per mode" if (kind == "denoise" and net.dn_scheme == "plain") else ""))


def _onnx_run(path, use_gpu, dev) -> bool:
    """Will load_net_for hand out the ONNX twin of this model? Asked before the net is loaded (Denoise's tile)."""
    if not (use_gpu and dev.type == "cpu" and str(path).startswith("ai5:")):
        return False
    from setiastro.saspro.cosmicclarity_engines import ai5_onnx
    return ai5_onnx.usable(str(path)[4:])


def load_net_for(kind, path, ema, torch, dev, use_gpu, need_tile=None, prefer_tile=None):
    """load_net for a run. With CUDA, with Use GPU off, or for a training checkpoint: load_net itself. Else, when
    the released model's ONNX twin is on this computer (a Windows computer without an NVIDIA card, ai5_onnx): the
    twin on ONNX Runtime with DirectML, called like the PyTorch net. need_tile: the largest tile the run passes.
    prefer_tile: the model's second twin for that bigger tile, where this computer has it (ai5_onnx.load).
    If the twin cannot be used the PyTorch net runs on the CPU and the reason is printed."""
    if _onnx_run(path, use_gpu, dev):
        from setiastro.saspro.cosmicclarity_engines import ai5_onnx
        try:
            return ai5_onnx.load(str(path)[4:], torch, need_tile, prefer_tile=prefer_tile)
        except Exception as e:
            print(f"Cosmic Clarity 5: the ONNX model for {str(path)[4:]} could not be used "
                  f"({type(e).__name__}: {e}). Running on the CPU.")
    return load_net(kind, path, ema, torch, dev)


def _ran_on(nets, dev) -> str:
    """What the nets of a run ran on, for its info line: CUDA, CPU, DIRECTML, ..."""
    from setiastro.saspro.cosmicclarity_engines.ai5_onnx import backend_label
    return " / ".join(dict.fromkeys(backend_label(n, dev) for n in nets if n is not None)) or dev.type.upper()


# ----------------------------------------------------------------------------- inference
def _pad16(t):
    h, w = t.shape[:2]
    ph, pw = (-h) % 16, (-w) % 16
    if not (ph or pw):
        return t, h, w
    mode = "reflect" if min(h, w) > max(ph, pw) else "edge"
    return np.pad(t, ((0, ph), (0, pw), (0, 0)), mode=mode), h, w


def _onnx_tile(net):
    """The fixed tile size of an ONNX twin (ai5_onnx.OrtNet), or None for a PyTorch net."""
    from setiastro.saspro.cosmicclarity_engines.ai5_onnx import OrtNet
    return int(net.tile) if isinstance(net, OrtNet) else None


def _onnx_window(b, i, j, th, tw, T):
    """An ONNX twin takes T x T tiles only. For a short tile at the image's far edge (th x tw at row i, column j of
    the bordered image b): the full T px window of b that ends where the tile ends, and where the tile sits in it
    -> (window, row, column). The tile's result is cut from the window's, so the short tile is computed with real
    image around it, as the image's near edges are (and as AI5 Denoise's own tiling does: "a short tile is all
    edge"). Padding a 64 px strip up to 512 px by reflection instead gave star and sky values far from any other
    tile's (measured 2026-12-14). An axis in which the whole image is shorter than T keeps the whole axis; the net
    pads that by reflection."""
    H, W = b.shape[:2]
    i0 = max(0, min(i, H - T)) if th < T else i
    j0 = max(0, min(j, W - T)) if tw < T else j
    return b[i0:i0 + T, j0:j0 + T], i - i0, j - j0


# Sharpen and Correct tiles on an NVIDIA card, as CUDA graphs. Frank 2026-12-27: Sharpen runs the card at "about half
# the wattage" of Denoise or Dark Star. One 512 px Sharpen tile is several thousand small kernels, and the one Python
# thread that launches them is the limit, not the card (12-15: ~35 us a launch on Windows; more feeder threads only
# queue behind the GIL, and several tiles per call changed the pixels). A CUDA graph is that same one-tile forward
# recorded once and launched as ONE call: the same kernels on the same shapes, so the same values (36 tiles of his
# IC 2169 master: 66 ms a tile against 144 ms, every value equal). One graph per padded tile shape, only for a shape
# that enough tiles share to pay for the recording, and kept only when its replay gives, value for value, what the
# plain call gives on that shape's first tile. Everything else (another device, an ONNX twin, a torch without CUDA
# graphs, a refusal, a difference) takes the plain loop of run_model, as before. SASPRO_AI5_TILE_GRAPH=0 turns it off.
GRAPH_MIN_TILES = 12


class _TileGraphs:
    """run(padded tile) -> (image H W C, star layer H W or None) exactly as the plain call makes them, or None when
    this tile is to take the plain call."""

    def __init__(self, torch, dev, net, c, chunks, want_head):
        self.torch, self.dev, self.net, self.c, self.want_head = torch, dev, net, c, bool(want_head)
        self.g, self.count, self.used = {}, {}, 0
        for tile, _, _ in chunks:
            h, w = tile.shape[:2]
            key = (h + (-h) % 16, w + (-w) % 16)        # as _pad16
            self.count[key] = self.count.get(key, 0) + 1

    def _record(self, tp):
        torch, dev, net, c = self.torch, self.dev, self.net, self.c
        t = np_to_torch(tp.transpose(2, 0, 1), torch=torch)[None].to(dev)
        with torch.no_grad(), _amp(torch, dev):         # the plain call on this tile: what the replay must equal
            y, st = net(t, c)
            ref_y = y.float().clamp(0.0, 1.0)[0].permute(1, 2, 0).contiguous()
            ref_h = st.float().amax(1)[0]
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            with torch.no_grad(), _amp(torch, dev):
                y, st = net(t, c)
                oy = y.float().clamp(0.0, 1.0)[0].permute(1, 2, 0).contiguous()
                oh = st.float().amax(1)[0]
        g.replay()
        if not (torch.equal(oy, ref_y) and torch.equal(oh, ref_h)):
            raise ValueError("its replay differs from the plain call")
        return g, t, oy, oh

    def run(self, tp):
        key = tp.shape[:2]
        if self.count.get(key, 0) < GRAPH_MIN_TILES:
            return None
        fresh = key not in self.g
        if fresh:
            try:
                self.g[key] = self._record(tp)
            except Exception as e:
                self.g[key] = None
                print(f"Cosmic Clarity 5: no tile graph for {key[0]} x {key[1]} px tiles "
                      f"({full_error_text(e)}); they run one call at a time.")
        got = self.g[key]
        if got is None:
            return None
        g, t, oy, oh = got
        try:
            if not fresh:                               # (the recording left this tile's own result in oy / oh)
                t.copy_(np_to_torch(tp.transpose(2, 0, 1), torch=self.torch)[None])
                g.replay()
            out = torch_to_np(oy), (torch_to_np(oh) if self.want_head else None)
        except Exception:
            self.g[key] = None
            return None
        self.used += 1
        return out

    def close(self):
        self.g.clear()
        self.net = self.c = None


def _tile_graphs(torch, dev, net, c, pkind, ort_T, chunks, want_head):
    """The _TileGraphs of one pass over the tiles, or None where it does not apply."""
    try:
        if (pkind != "sharpen" or c is None or ort_T or dev.type != "cuda"
                or os.environ.get("SASPRO_AI5_TILE_GRAPH", "1").strip() == "0"
                or not getattr(torch.version, "cuda", None)             # an NVIDIA build (ROCm is 'cuda' too)
                or not (hasattr(torch.cuda, "CUDAGraph") and hasattr(torch.cuda, "graph"))):
            return None
        tg = _TileGraphs(torch, dev, net, c, chunks, want_head)
        return tg if max(tg.count.values(), default=0) >= GRAPH_MIN_TILES else None
    except Exception:
        return None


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


def _dn_scheme(net, path):
    """The mode labels an AI5 Denoise net was trained with: its checkpoint's note (load_net), or the same note in
    its ONNX twin (ai5_onnx.OrtNet). Where neither is there, the Normal net and the Lite net are known by their
    released names."""
    scheme = getattr(net, "dn_scheme", None)
    if scheme is None and str(path) in ("ai5:" + DN_NORMAL_MODEL, "ai5:" + DN_LITE_MODEL):
        scheme = "plain"
    return scheme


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
    del big                                             # (a whole frame: gone before the next one is made)
    small = cv2.GaussianBlur(small, (0, 0), float(sigma) / f)
    big = cv2.resize(small, (W, H), interpolation=cv2.INTER_CUBIC)
    return big[p:p + h, p:p + w].reshape(d.shape)       # a view: the caller only reads it


def _dn_mix(x, outs, weights, gate=None, keep_above=0.0, consume=False):
    """x = the network's input, outs = {mode: its result on x} (HWC, the network's own stretch), weights =
    {mode: (luminance share, colour share)}. out = x + sum over the modes of [wL x luminance(result - x) + wC x colour(result - x)]
    (Frank 2026-12-12: "L vs color we dont need to train on actually. if we are removing l or color we just run the
    denoiser on that specific part and blend them back."). One mode at 1 / 1 returns its result itself.
    gate (HW, 0 - 1, _dn_snr_gate): the share of the LOW frequency mode's removal taken at each pixel; other modes are
    not touched by it.
    keep_above (px, 0 = off; DN_KEEP_ABOVE): what any mode but Low frequency did at that size and above is undone
    (its change loses the part blurred by that sigma), so a tile cannot shift in brightness against its neighbours.
    consume: the results in outs are worked on in place and taken out of it, instead of being copied (large frames)."""
    from setiastro.saspro.cosmicclarity_engines._fastops import for_rows
    keep = float(keep_above or 0.0)
    if len(weights) == 1:
        name, (wl, wc) = next(iter(weights.items()))
        if (abs(wl - 1.0) < 1e-6 and abs(wc - 1.0) < 1e-6 and (gate is None or name != "low")
                and (keep <= 0 or name == "low")):
            return outs[name]
    # In bands of rows: whole-frame temporaries here were the peak of the run on a mosaic. The first mode's buffer
    # becomes the result (x + its change), the others are added to it.
    k = np.array(_DN_LUMA, np.float32)
    rows = x.shape[0]
    out = None
    for name, (wl, wc) in weights.items():
        o = outs.pop(name) if consume else outs[name]
        d = o if consume else np.empty(x.shape, np.float32)
        for_rows(lambda sl: np.subtract(o[sl], x[sl], out=d[sl]), rows)
        if keep > 0 and name != "low":
            blur = _dn_lowpass(d, keep)
            for_rows(lambda sl: np.subtract(d[sl], blur[sl], out=d[sl]), rows)
            del blur
        g = gate if name == "low" else None
        total = out                                     # None: this is the first mode
        # Not in the bands: a matrix product is BLAS, and several at once from our own threads is what drew lines
        # across the background and hung on some Macs.
        brightness = d @ k

        def band(sl):
            b = d[sl]
            luma = brightness[sl][..., None]
            b = float(wl) * luma + float(wc) * (b - luma)
            if g is not None:
                b = b * g[sl][..., None]
            if total is None:
                np.add(x[sl], b, out=d[sl])
            else:
                total[sl] += b
        for_rows(band, rows)
        if out is None:
            out = d
        o = d = total = brightness = None               # (not held while the next mode is mixed)
    for_rows(lambda sl: np.clip(out[sl], 0.0, 1.0, out=out[sl]), rows)
    return out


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


def _dn_tiles(img, t, rows=None, cols=None):
    """AI5 Denoise tiling: [(tile view, row, column)] of img (HWC) for t px tiles, see DN_TILE_GPU.
    rows, cols: where the tiles start, when img is a block of a larger frame (ai5_blocks)."""
    return [(img[i:i + t, j:j + t], i, j) for i in (rows or _dn_starts(img.shape[0], t))
            for j in (cols or _dn_starts(img.shape[1], t))]


class _DnBlend:
    """AI5 Denoise tiling: the tiles' results blended into one image of shape (H, W, C), each added as soon as it is
    there. Keeping them all until the end took 2.7 GB for a 61 MP colour image (half-overlapped tiles hold every
    pixel four times), 4.4 GB with the blend itself; now 1.0 GB, bit for bit the same values."""

    def __init__(self, shape):
        self.H, self.W = shape[:2]
        self.acc = np.zeros((self.H, self.W, shape[2]), np.float32)
        self.wt = np.zeros((self.H, self.W, 1), np.float32)

    def add(self, y, i, j):
        th, tw = y.shape[:2]
        w2 = (_dn_window(th, i == 0, i + th >= self.H)[:, None]
              * _dn_window(tw, j == 0, j + tw >= self.W)[None, :])[..., None]
        self.acc[i:i + th, j:j + tw] += y * w2
        self.wt[i:i + th, j:j + tw] += w2

    def result(self):
        """The blended image. Once: it is the sum's own memory."""
        return np.divide(self.acc, self.wt, out=self.acc)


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


def _eq_backgrounds(x, k=None):
    """x HWC in 0..1 -> (x with equal channel medians, k per channel or None when they already are).
    k: the factors of the frame x was cut from, used instead of its own."""
    from setiastro.saspro.cosmicclarity_engines._fastops import channel_medians, for_rows
    if k is None:
        med = channel_medians(x).astype(np.float64)
        ref = float(med.max())
        if not (ref < 0.5 and ref - float(med.min()) > 1e-6):
            return x, None
        k = ((1.0 - ref) / (1.0 - med)).astype(np.float32)
    y = np.empty(x.shape, np.float32)

    def band(sl):
        y[sl] = 1.0 - (1.0 - x[sl]) * k
    for_rows(band, x.shape[0])
    return y, k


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


def _run_frame(kind, path, ema, img, ctrl, use_gpu, progress=lambda i, n: None, cancelled=lambda: False, pre=None,
              blend=None, gate=None, keep_above=DN_KEEP_ABOVE, normal_trained=False, banding=False, equalize=None,
              spike_rule=False, star_colour=False, star_light=False, status=None, round_stars=False,
              round_final=False, bright_cores=False, frame=None, given_only=False):
    """run_model's run of an image in one piece.
    given_only: stop after the Correct network; the result is the image Sharpen would be given.
    frame: the numbers of the frame img was cut from (ai5_blocks.Frame), for a block of a very large image.

    img: the view's image (HW, HW1 or HWC float). -> (result like img, star layer or None, info).
    status: called as status(key, done, total) when the run starts a step, so a progress window can say what the
    run is doing (Frank 12-15: after the last Sharpen tile of a 62-megapixel colour frame the bar stood full for
    50 s while the star rules ran). Keys: prepare; correct / sharpen / denoise / darkstar = a pass over the tiles
    (done, total = which pass of how many); stitch; mix; unstretch; spikes; star_colour / star_light (done, total
    = blocks, when the frame is worked in blocks); banding; round; finish. It changes no pixel.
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
    given (ai5_spikes.guard). The nonstellar control thins a 2 - 5 sigma spike to a 3 px crest that
    follows the noise (Frank 12-13: the spikes "wobble"); a tile cannot tell that line from a filament, the whole
    frame can (bright stars, a cross of opposite arms at the same angles). No cross found = nothing changes.
    star_colour (Sharpen, colour images): each star keeps the colour the Sharpen pass was given; the net decides only
    how much light each pixel gains or loses (ai5_star_colour.keep_colour, with the net's own star layer as the
    mask). On a faint linear image the channels of one star leave the net with very different gains (Frank 12-14:
    peach stars came out with white cores and magenta halos). Nothing outside the star layer changes.
    star_light (Sharpen, LINEAR images, mono or colour; includes the star colour rule on colour): a star may not
    gain more light than it lost; the net's gains are only ever cut, never raised, and a star near clipping going
    in is left to the net (keep_colour's light=True; Frank 12-14: "a version that conserves star light ... only on
    faint stars"). Without it the light inside 14 px of a star grows 20 - 35 % on a faint linear frame, and on a
    frame whose sky is near zero (a cropped narrowband master) it nearly doubles: measured 2026-12-29 with the
    released nets, light after / before 1.84 - 1.88 for stars of peak 0.03 - 0.3, 24 stars pushed to white; with
    the rule 1.00 - 1.05 and none at white; a frame with an ordinary sky (M106 L) reads 1.01 - 1.05 either way.
    run_model's own default stays off; the app's Sharpen turns it on (sharpen_ai5, run_stage).
    round_stars (Sharpen after a Correct pass): ai5_round on what Sharpen is about to be given. Where neighbouring
    stars share one three-pointed shape (a phone lens; a crowded field shares none and is left alone, 12-19) the
    single stars in step with it are made round; the Sharpen pass then runs on that
    image as a run of its own would (its own stretch), and at the end the pits beside those stars are lifted
    (ai5_round.hole_floor against the image as it came in). Any other frame: nothing changes, bit for bit.
    round_final (a single pass = Correct only): the same rounding on the finished result.
    bright_cores (Correct and Sharpen passes, linear images): stars whose bright core the stretch had flattened and the net
    returned with holes or hot pixels are run again in small windows at a darker stretch (ai5_cores). An image
    without such a star is not changed, bit for bit. run_model's own default is off; sharpen_ai5 turns it on."""
    def say(key, done=None, total=None):                # what the run is doing now, for a progress window
        if status is not None:
            try:
                status(key, done, total)
            except Exception:
                pass

    def step(key, done=None, total=None):               # ... at a point where the run can also be stopped
        if cancelled():
            raise Cancelled("Cancelled.")
        say(key, done, total)

    say("prepare")
    from setiastro.saspro.runtime_torch import import_torch
    from setiastro.saspro.cosmicclarity_engines import sharpen_engine as se
    from setiastro.saspro.cosmicclarity_engines import darkstar_engine as ds
    from setiastro.saspro.cosmicclarity_engines import denoise_engine as de
    from setiastro.saspro.cosmicclarity_engines.darkstar_engine import (add_border, remove_border,
                                                                         split_image_into_chunks_with_overlap,
                                                                         SoftBlendAccum)
    from setiastro.saspro.cosmicclarity_engines._fastops import clip01, for_rows, median_above_min
    t0 = time.time()
    torch = import_torch(prefer_cuda=bool(use_gpu), prefer_xpu=False, prefer_dml=False, status_cb=print)
    dev = ai5_device(torch, use_gpu)                    # CUDA, Apple's GPU (MPS) or the CPU
    a = np.asarray(img, np.float32)
    mono = a.ndim == 2 or a.shape[2] == 1
    x = np.repeat(a.reshape(a.shape[0], a.shape[1], 1), 3, 2) if mono else np.ascontiguousarray(a[..., :3])
    x = clip01(x)                                       # both engines clip their input first (x may be img itself)
    # 0.0 = no-data stays out of the stretch (NODATA_FILL)
    x, nodata = _fill_nodata(x) if frame is None else frame.fill_nodata(x)

    # Each engine's own linear test, stretch and unstretch, so AI4 and AI5 differ only by the network.
    # Sharpen: sharpen_engine (median - min < 0.08, one global min); Dark Star: darkstar_engine (< 0.125,
    # per-channel min). Was the exact inverse + min, unclipped: stretched 1.0 came back as 1 + min (> 1), and
    # the view treats max > 1 as HDR and rescales the whole display (Frank 2026-12-08, hiddengalaxy max 1.051).
    linear = median_above_min(x) < LINEAR_BELOW.get(kind, 0.125) if frame is None else frame.linear
    xs, eq = x, None                                    # xs = what the engine stretches; x stays the image itself
    if frame is not None:
        if linear and frame.k is not None:
            xs, eq = _eq_backgrounds(x, frame.k)
    elif linear and not mono and (kind in EQ_BG_KINDS if equalize is None else equalize):
        xs, eq = _eq_backgrounds(x)
    if linear:
        if kind == "sharpen":
            s, mn, meds, used = se.stretch_image_unlinked_rgb(xs, 0.25, given=frame.stretch if frame is not None else None)
        elif kind == "denoise":                         # denoise_rgb01: < 0.05, one global min
            s, mn, meds = de.stretch_image_unlinked(xs, 0.25, given=(frame.stretch[0], frame.stretch[2])
                                                    if frame is not None else None)
        else:
            s, mn, meds = ds.stretch_image_unlinked_rgb(xs, 0.25)
    else:
        s = x
    s = np.ascontiguousarray(s, np.float32)
    xs = xs if (kind == "sharpen" and bright_cores and linear) else None    # large frames: every whole-frame copy goes as soon as it is used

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
    if dn:                                              # the ONNX twin is exported for the GPU tile
        chunk = DN_TILE_GPU if (dev.type in ("cuda", "mps") or _onnx_run(path, use_gpu, dev)) else _dn_cpu_tile()
        at = (frame.rows, frame.cols) if frame is not None else (None, None)
        n_tiles = len(_dn_tiles(s, chunk, *at))
    else:
        n_tiles = len(split_image_into_chunks_with_overlap(add_border(s, BORDER), chunk, OVERLAP))
    descs = []
    s_last_in = s                                       # what the last pass is given (after Correct, when it runs)
    want_light = bool(star_light) and kind == "sharpen" and linear and not modes    # star light: linear images only
    want_heads = kind == "sharpen" and not modes and ((bool(star_colour) and not mono) or want_light)
    star_heads = []                                     # per pass: the net's star layer, stitched like the image
    core_note = ""
    ran = []                                            # per pass: what its net ran on
    given_cache = []

    def own_units(g):                                   # Sharpen: from the net's stretch to the image's, over g itself
        if linear:
            g = se.unstretch_image_unlinked_rgb(g, meds, mn, False, used_meds=used, target_median=0.25, inplace=True)

        def band(sl):
            np.clip(g[sl], 0.0, 1.0, out=g[sl])
            if eq is not None:                          # back to the image's own backgrounds, exactly
                np.clip(1.0 - (1.0 - g[sl]) / eq, 0.0, 1.0, out=g[sl])
        for_rows(band, g.shape[0])
        return g

    def sharpen_given():                                # what the Sharpen pass was given, in the image's own units
        if not given_cache:
            g = x                                       # no Correct pass: Sharpen was given the image itself
            if len(passes) > 1:                         # after Correct: its result, brought back like the output
                g = own_units(np.array(s_last_in, np.float32))
            given_cache.append(np.ascontiguousarray(g, np.float32))
        return given_cache[0]

    spike_pre = []                                      # the far-spike rule's reading of that picture, made ahead

    def given_early():                                  # an error here is raised again where the rules ask
        try:
            g = sharpen_given()
        except Exception:
            return
        # (12-27) What the far-spike rule reads from the given picture alone (stars, arm angles, each star's arms
        # laid flat) took 15 s of the wait after the last tile on a 47 MP frame, on one core. It is read here, while
        # the GPU runs the pass; guard_any gives the same values with or without it.
        if spike_rule and kind == "sharpen":
            try:
                from setiastro.saspro.cosmicclarity_engines import ai5_spikes as sg_
                spike_pre.append(sg_.measure_ahead(g, linear=linear, cancelled=cancelled,
                                                   frame=frame.spikes if frame is not None else None))
            except Exception:
                pass

    def given_windows(wins):                            # the same, for a few equal windows of a large frame only
        g = np.concatenate([np.array(s_last_in[y0:y1, x0:x1], np.float32) for (y0, y1, x0, x1) in wins], 0)
        if linear:
            g = se.unstretch_image_unlinked_rgb(g, meds, mn, False, used_meds=used, target_median=0.25)
        g = np.clip(g, 0.0, 1.0)
        if eq is not None:
            g = np.clip(1.0 - (1.0 - g) / eq, 0.0, 1.0)
        hh = wins[0][1] - wins[0][0]
        return [np.ascontiguousarray(g[q * hh:(q + 1) * hh], np.float32) for q in range(len(wins))]

    round_note = ""
    top_px = s_keep = None
    round_k, round_x = 0, None                          # stars rounded; the image as it was before the Correct pass

    # The two star rules need what Sharpen was given. After a Correct pass that is a whole-frame unstretch (5.6 s
    # of the wait after the last tile on a 62-megapixel frame, Frank 12-15): it is worked out on the CPU while
    # the GPU runs the Sharpen pass.
    given_job = None
    gate_map = gate_note = None
    if modes and gate and "low" in blend:               # read from the input alone: made while nothing else is held
        gate_map, share, gsig = _dn_snr_gate(s_in, float(gate))
        gate_note = (f", Low frequency only where the signal is below {float(gate):g} x the sky's blotchiness "
                     f"({100 * share:.0f} % of the frame; blotchiness {gsig:.2f} x the fine noise)")
    for p, (pkind, ppath, pctrl) in enumerate(passes):
        if p == len(passes) - 1 and not modes:
            s_last_in = s
            if given_only:
                return sharpen_given(), None, ""
            if round_stars and kind == "sharpen" and len(passes) > 1:       # see ai5_round
                from setiastro.saspro.cosmicclarity_engines import ai5_round as ar
                step("round")
                wins = ar.gate_windows(s.shape)
                gw = [sharpen_given()] if len(wins) == 1 else given_windows(wins)
                fire, r_med, r_n = ar.gate([w[..., 0] for w in gw] if mono else gw)
                del gw
                if fire:
                    g = sharpen_given()
                    r, round_k, _, _ = ar.round_stars(g[..., 0] if mono else g, cancelled=cancelled)
                    if cancelled():
                        raise Cancelled("Cancelled.")
                    if round_k:                         # from here the run is a Sharpen run on the rounded image
                        round_x = x
                        x = np.ascontiguousarray(np.clip(np.repeat(r[..., None], 3, 2) if mono else r, 0.0, 1.0),
                                                 np.float32)
                        linear = median_above_min(x) < 0.08
                        xs, eq = x, None
                        if linear and not mono and (kind in EQ_BG_KINDS if equalize is None else equalize):
                            xs, eq = _eq_backgrounds(x)
                        if linear:
                            s, mn, meds, used = se.stretch_image_unlinked_rgb(xs, 0.25)
                        else:
                            s = x
                        s = np.ascontiguousarray(s, np.float32)
                        xs = xs if (bright_cores and linear) else None
                        s_last_in = s
                        given_cache[:] = [x]            # ... and that image is what Sharpen was given
                        want_light = bool(star_light) and linear
                        want_heads = (bool(star_colour) and not mono) or want_light
                    del r, g
                round_note = ", round-stars step: " + ar.note(round_k, r_n, r_med)
            if kind == "sharpen" and len(passes) > 1:
                top_px = (x[..., 0].copy() if mono else x.max(2)) if want_heads else None
                x = None                                # from here only the image Sharpen is given is read
            if kind == "sharpen" and (spike_rule or (want_heads and len(passes) > 1)):
                given_job = threading.Thread(target=given_early, name="ai5-given", daemon=True)
                given_job.start()
        step("correct" if (p == 0 and len(passes) > 1 and not modes) else pkind, p + 1, len(passes))
        net, desc = load_net_for(pkind, ppath, ema, torch, dev, use_gpu, chunk)
        descs.append(desc)
        head = getattr(net, "ds_head", None)
        ort_T = _onnx_tile(net)                         # an ONNX twin: one tile size only, see _onnx_window
        graphs = None
        if modes:                                       # the labels this net was trained with (n6 / 'plain')
            pctrl = _dn_mode_ctrl(modes[p], ctrl, _dn_scheme(net, ppath), normal_trained)
        try:
            if pkind in ("sharpen", "denoise"):
                c = torch.tensor([list(pctrl)], dtype=torch.float32, device=dev)
            else:                                       # Dark Star: AI5Net at controls 0 / 0 / 0, AI4 layout none
                c = torch.zeros(1, 3, dtype=torch.float32, device=dev) if head else None
            # exactly as the engines: a 5 px median border (the stitch gives tile edges zero weight, so without
            # it the image's first row and column come out black), their split, their stitch
            if dn:                                      # Denoise: large half-overlapped tiles, no border needed
                b = s_in if modes else s
                chunks = _dn_tiles(b, chunk, *at)
            else:
                b = add_border(s_in if modes else s, BORDER) if frame is None else frame.bordered(s, BORDER)
                if kind == "sharpen":                   # the bordered copy holds the same pixels: keep one of them
                    s_last_in = remove_border(b, BORDER) if p == len(passes) - 1 else None
                    s_keep = remove_border(b, BORDER) if (bright_cores and linear) else None
                    s = s_in = None
                chunks = split_image_into_chunks_with_overlap(b, chunk, OVERLAP)
            s_given = s_keep if kind == "sharpen" and not modes else s                                 # what this pass is given (s becomes its result)
            want_heads_now = bool(want_heads and pkind == "sharpen")
            n_chunks = len(chunks)
            graphs = _tile_graphs(torch, dev, net, c, pkind, ort_T, chunks, want_heads_now)
            if dn:
                dn_sum = _DnBlend(b.shape)
                tile_accum = head_blend = None
            else:
                dn_sum = None
                tile_accum = SoftBlendAccum(b.shape, chunk_size=chunk, overlap=OVERLAP, border_size=BORDER)
                head_blend = (SoftBlendAccum(b.shape[:2], chunk_size=chunk, overlap=OVERLAP, border_size=BORDER,
                                             weights_from=tile_accum) if want_heads_now else None)
            for k, (tile, i, j) in enumerate(chunks):
                if cancelled():
                    raise Cancelled("Cancelled.")
                th, tw = tile.shape[:2]
                src, oy, ox = _onnx_window(b, i, j, th, tw, ort_T) if ort_T else (tile, 0, 0)
                tp, h, w = _pad16(src)
                gy = graphs.run(tp) if graphs is not None else None     # an NVIDIA card: see _TileGraphs
                head_tile = None
                if gy is not None:                      # the plain call's own values, in one launch
                    y = gy[0][:h, :w][oy:oy + th, ox:ox + tw]
                    if want_heads_now:
                        head_tile = gy[1][:h, :w][oy:oy + th, ox:ox + tw]
                else:
                    t = np_to_torch(tp.transpose(2, 0, 1), torch=torch)[None].to(dev)     # DLPack: see runtime_torch
                    amp = _amp(torch, dev)
                    if k == 0 and dev.type == "mps":    # once per model and session: this tile's corner on the CPU too
                        tv = t[..., :256, :256]
                        mps_verify(torch, net, (tv,) if c is None else (tv, c), (pkind, str(ppath)))
                    with torch.no_grad(), amp:
                        if c is None:
                            y = net(t)                  # AI4-layout Dark Star
                        else:
                            y, st = net(t, c)
                            if want_heads_now:          # the star layer, for the star colour rule
                                head_tile = torch_to_np(st.float().amax(1)[0])[:h, :w][oy:oy + th, ox:ox + tw]
                            if head == "star":          # DS5: starless = input - star head
                                y = t.float() - st.float()
                    # laid out as H, W, C on the device, not after the copy: on the CPU that re-layout wakes torch's
                    # thread pool at every tile and its threads then spin (measured on CUDA, 512 px Sharpen tiles:
                    # 12.7 cores busy and 165 ms a tile, against 1.0 core and 148 ms; the same values)
                    y = torch_to_np(y.float().clamp(0.0, 1.0)[0].permute(1, 2, 0).contiguous())[:h, :w][
                        oy:oy + th, ox:ox + tw]
                if not np.isfinite(y).all():
                    raise RuntimeError("Cosmic Clarity 5: this device returned values that are not finite. "
                                       "Run it again with Use GPU set to No.")
                if pkind == "darkstar" and head != "out":
                    y = np.minimum(y, tile)             # the AI5 rule: the star layer is never below 0
                if dn:
                    dn_sum.add(y, i, j)
                else:
                    tile_accum.add(y, i, j)
                    if head_blend is not None:
                        head_blend.add(head_tile, i, j)
                progress(p * n_tiles + k + 1, len(passes) * n_tiles)
            b = chunks = tile = src = tp = t = y = head_tile = None     # (the tiles are views: they hold all of b)
            step("stitch")
            if dn:
                s = dn_sum.result()
                del dn_sum
            else:
                s = remove_border(tile_accum.finish(), BORDER)      # (leaves the weights as head_blend needs them)
                if head_blend is not None:
                    star_heads.append(remove_border(head_blend.finish(), BORDER))
                del tile_accum, head_blend
            if modes:
                mode_out[modes[p]] = s
            elif bright_cores and linear and pkind == "sharpen":
                from setiastro.saspro.cosmicclarity_engines import ai5_cores as co

                def run_windows(ws, net=net):           # several windows a call: nothing here is compared by value
                    t = np_to_torch(np.stack(ws).transpose(0, 3, 1, 2).copy(), torch=torch).to(dev)
                    with torch.no_grad(), _amp(torch, dev):
                        y, _ = net(t, c.expand(len(ws), -1) if len(ws) > 1 else c)
                    y = torch_to_np(y.float().clamp(0.0, 1.0).permute(0, 2, 3, 1).contiguous())
                    if not np.isfinite(y).all():
                        raise RuntimeError("Cosmic Clarity 5: this device returned values that are not finite. "
                                           "Run it again with Use GPU set to No.")
                    return list(y)
                step("round")
                s, said = co.mend(s_given, s, lambda q: xs[..., q] - mn, meds, used, run_windows, tile=ort_T,
                                  batch=8 if dev.type == "cuda" else 1, mono=mono, cancelled=cancelled,
                                  sharpen=tuple(pctrl[:2]) != (0.0, 0.0),      # 0 / 0 / 1 = the Correct net
                                  dark=frame.dark if frame is not None else None, at=frame.at if frame is not None else None)
                s_keep = None
                del run_windows, s_given                # (it holds the net)
                if said:
                    core_note += ", " + said + (" (Correct)" if tuple(pctrl[:2]) == (0.0, 0.0) else " (Sharpen)")
                if cancelled():
                    raise Cancelled("Cancelled.")
        finally:
            ran.append(_ran_on((net,), dev) + (" (tile graphs)" if (graphs is not None and graphs.used) else ""))
            if graphs is not None:
                graphs.close()
            del net
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            mps_empty_cache(torch, dev)
    out, s = s, None
    if modes:                                           # in the network's own stretch, before the unstretch
        step("mix")
        out = None                                      # (the last mode's result: mode_out has it)
        out = _dn_mix(s_in, mode_out, blend, gate_map, keep_above, consume=True)
        mode_out.clear()
        if "normal" in blend:
            gate_note = (gate_note or "") + (", Normal as trained" if normal_trained else
                                             f", Normal = fine noise up to {DN_NORMAL_SCALE:g} px")
        if keep_above and any(m != "low" for m in blend):
            gate_note = (gate_note or "") + f", no change above {float(keep_above):g} px"
    desc = descs[-1] + (f"; after Correct {descs[0]}" if (len(descs) > 1 and not modes) else "")

    bright_note = ""
    if linear and kind == "denoise":                    # every mode, Lite too: where the stretch has flattened a
        out, kept = de.keep_bright(s_in, out, meds, 0.25, inplace=True)     # bright pixel the net's change fades
                                                        # out (BRIGHT_Q_LO)
        if kept:
            bright_note = f", bright pixels kept as given ({100 * kept:.2f} % of the frame)"
    if kind != "sharpen":                               # the network's input has been read for the last time
        s_in = s_last_in = None
    if linear:                                          # the engine's unstretch: the exact inverse, + min, clip
        step("unstretch")
        if kind == "sharpen":
            pass                                        # own_units, below
        elif kind == "denoise":
            out = de.unstretch_image_unlinked(out, meds, mn, 0.25, inplace=True)
        else:
            out = ds.unstretch_image_unlinked_rgb(out, meds, mn, inplace=True)
    if kind == "sharpen":
        out = own_units(out)                            # over the stitched picture itself
    else:
        def finish_band(sl):
            np.clip(out[sl], 0.0, 1.0, out=out[sl])
            if eq is not None:                          # back to the image's own backgrounds, exactly
                np.clip(1.0 - (1.0 - out[sl]) / eq, 0.0, 1.0, out=out[sl])
        for_rows(finish_band, out.shape[0])
    if given_job is not None:
        given_job.join()
    if given_cache:
        s_last_in = None

    spike_note = ""
    if spike_rule and kind == "sharpen":                # in the image's own units, where a spike's SNR is what it is
        from setiastro.saspro.cosmicclarity_engines import ai5_spikes as sg
        step("spikes")
        out = np.ascontiguousarray(out, np.float32)
        out, _, notes = sg.guard_any(sharpen_given(), out, linear=linear,
                                     pre=(spike_pre[0] if spike_pre else None))
        spike_pre.clear()
        spike_note = ", far-spike rule: " + "; ".join(notes)
    colour_note = ""
    if want_heads and star_heads:                       # after the far-spike rule: what that put back is 'unchanged'
        from setiastro.saspro.cosmicclarity_engines import ai5_star_colour as sc
        rule = "star_light" if mono else "star_colour"
        step(rule)
        out = np.ascontiguousarray(out, np.float32)
        out, note = sc.keep_colour(sharpen_given(), out, star_heads[-1],
                                   star_heads[-2] if len(star_heads) > 1 else None, cancelled,
                                   light=want_light, mono=mono, progress=lambda d, t: say(rule, d, t),
                                   top=top_px if top_px is not None else (x[..., 0] if mono else x.max(2)),
                                   cells=frame.cells if frame is not None else None)
        if cancelled():
            raise Cancelled("Cancelled.")
        colour_note = (", star light rule: " if mono else ", star colour rule: ") + note
    star_heads.clear()
    given_cache.clear()
    if star_light and kind == "sharpen" and not modes and not linear:
        colour_note += ", star light rule: not applied (the image is not linear)"
    if round_k and round_x is not None:                 # ai5_round: the pits Sharpen dug beside the rounded stars
        from setiastro.saspro.cosmicclarity_engines import ai5_round as ar
        step("round")
        out = np.ascontiguousarray(out, np.float32)
        if mono:
            o1, lifted, _ = ar.hole_floor(round_x[..., 0], out[..., 0])
            out = np.repeat(o1[..., None], 3, 2)
        else:
            out, lifted, _ = ar.hole_floor(round_x, out)
        round_note = ", round-stars step: " + ar.note(round_k, r_n, r_med, lifted)
    elif round_final and kind == "sharpen" and len(passes) == 1 and not modes:
        from setiastro.saspro.cosmicclarity_engines import ai5_round as ar
        step("round")
        out = np.ascontiguousarray(out, np.float32)
        o1, round_k, r_n, r_med = ar.round_auto(out[..., 0] if mono else out, cancelled)
        if cancelled():
            raise Cancelled("Cancelled.")
        lifted = None
        if round_k:
            o1, lifted, _ = ar.hole_floor(x[..., 0] if mono else x, o1)
            out = np.repeat(o1[..., None], 3, 2) if mono else o1
        round_note = ", round-stars step: " + ar.note(round_k, r_n, r_med, lifted).replace(" before Sharpen", "")
    band_note = ""
    if banding and kind == "denoise":                   # in the image's own units: a band is one number per line there
        step("banding")
        out, band_note = _dn_banding(x, out)
    if kind == "darkstar" and head != "out":            # DS6 (head 'out'): the starless image as the net made it
        out = np.minimum(out, x)
    say("finish")
    out = out.astype(np.float32, copy=kind == "darkstar")    # (the others' is their own array already)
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
            + (", channel backgrounds equalised for the net" if eq is not None else "")
            + f", {' / '.join(dict.fromkeys(ran))}, "
            f"{n_chunks} tiles" + (f" of {chunk} px at half-tile steps" if dn and n_chunks > 1 else "")
            + f", {time.time() - t0:.0f} s"
            + (", modes (luma / colour share): " + " + ".join(f"{m} {blend[m][0]:.2f} / {blend[m][1]:.2f}" for m in modes)
               if modes else "") + (gate_note or "") + bright_note + band_note + core_note + spike_note + colour_note
              + round_note
            + (f", {int(nodata.sum())} no-data pixels (0.0) kept out of the stretch" if nodata is not None else ""))
    return out, stars, info


@mps_fallback
def run_model(kind, path, ema, img, ctrl, use_gpu, progress=lambda i, n: None, cancelled=lambda: False, **kw):
    """One Cosmic Clarity 5 run: _run_frame's arguments (the options after `cancelled` by name) and result.
    An image that does not fit in the free memory that way is worked in large blocks (ai5_blocks), where the options
    allow it; a run that is refused memory on the way is started again like that. Every other run is _run_frame's."""
    from setiastro.saspro.cosmicclarity_engines import ai5_blocks as bl
    shape = np.shape(img)
    # Banding reads whole lines and Low frequency the whole sky: those stay in one piece
    can = kind in bl.COPIES and not kw.get("banding") and not (kw.get("gate") and "low" in (kw.get("blend") or {}))
    if not (can and bl.wanted(kind, shape)):
        try:
            return _run_frame(kind, path, ema, img, ctrl, use_gpu, progress, cancelled, **kw)
        except Exception as e:
            if not bl.is_memory_error(e):
                raise
            if not can or shape[0] * shape[1] < bl.MIN_PIXELS:
                raise bl.NotEnoughMemory(bl.message(shape)) from None
        print("Cosmic Clarity 5: not enough free memory to work this image in one piece. Starting again in blocks.")
        import gc
        gc.collect()
    try:
        return _run_blocks(kind, path, ema, np.asarray(img, np.float32), ctrl, use_gpu, progress, cancelled, kw)
    except MemoryError as e:
        if isinstance(e, bl.NotEnoughMemory):
            raise
        raise bl.NotEnoughMemory(bl.message(shape)) from None


def _run_blocks(kind, path, ema, a, ctrl, use_gpu, progress, cancelled, kw):
    """run_model for an image that does not fit in the free memory."""
    from setiastro.saspro.cosmicclarity_engines import ai5_blocks as bl
    from setiastro.saspro.runtime_torch import import_torch
    status, kw = kw.get("status"), dict(kw)
    if status is not None:
        status("prepare", None, None)
    free = bl.free_memory()                             # before the first network is loaded: bl.RESERVE stands for it
    dev = ai5_device(import_torch(prefer_cuda=bool(use_gpu), prefer_xpu=False, prefer_dml=False, status_cb=print), use_gpu)
    eq = kw.get("equalize")
    frame = bl.measure(kind, a, kind in EQ_BG_KINDS if eq is None else bool(eq), kind == "sharpen" and bool(kw.get("spike_rule")),
                       LINEAR_BELOW[kind], NODATA_FILL)
    step, starts, tile = CHUNK - OVERLAP, None, CHUNK
    if kind == "denoise":
        tile = DN_TILE_GPU if (dev.type in ("cuda", "mps") or _onnx_run(path, use_gpu, dev)) else _dn_cpu_tile()
        starts = (_dn_starts(a.shape[0], tile), _dn_starts(a.shape[1], tile))
    # the rounding for phone lenses is one decision for the whole frame, after the Correct net: not made here
    rounding = bool(kw.pop("round_stars", False)) | bool(kw.pop("round_final", False))

    if kind == "sharpen" and kw.get("pre") and frame.spikes is not None and frame.spikes["arms"]:
        quiet = dict(kw, spike_rule=False, star_colour=False, star_light=False, given_only=True)
        room = 0.95 * (8 * 2 ** 30 if free is None else free) - bl.RESERVE - a.nbytes
        bl.spikes_after_correct(a, frame, lambda p, fr: _run_frame(
            kind, path, ema, p, ctrl, use_gpu, lambda i, n: None, cancelled, frame=fr, **quiet)[0],
            step, room / (bl.BLOCK_COPIES[kind] * 12), cancelled)

    def one(part, fr, prog):
        out, _, info = _run_frame(kind, path, ema, part, ctrl, use_gpu, prog, cancelled, frame=fr, **kw)
        return out, info
    out, info, note = bl.run(kind, a, one, frame, step, starts, tile, progress, status, free, cancelled)
    return out, None, str(info) + " (star counts: the first block's)" * (kind == "sharpen") + note + ("; the round-stars step is left out in blocks" if rounding else "")


def _is_ai5net_ckpt(torch, path) -> bool:
    if str(path).startswith("ai5:"):                    # the released Dark Star models are the engine's layout
        return False
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = ck.get("ema") or ck.get("net") or ck.get("model_state") or ck.get("model") or ck if isinstance(ck, dict) else {}
    return isinstance(sd, dict) and any(str(k).split("module.")[-1].startswith("embed.") for k in sd)


DS_TILE = 1024                        # AI5 Dark Star's tile: see darkstar_tile


def darkstar_tile(h, w, nets=()):
    """The tile size AI5 Dark Star runs an h x w image at (ai5_debug_dialog.run_darkstar_engine has the same rule).

    1024 px since 12-18 (Frank: "what if we just run inference on tiles twice as big as the default?"). A star
    wider than a 512 px tile's 448 px step is cut by a tile edge wherever it sits, and a tile that sees a big star
    cut by its own edge keeps the star's glow; the tile centred on a big star (darkstar_engine._redo_big_stars)
    could not hold a star of 200 px and more whole either. Measured with the SHIPPED nets (5.3.0), Hybrid, light
    left in the star's inner 60 px over the sky around it: the two giants of a drizzled Pleiades frame 0.0281 ->
    0.0004 and 0.0233 -> 0.0024, the LBN 796 giant 0.0621 -> 0.0004 (its colour net still keeps that star: a
    faint ring is left, which needs new nets). M32, M31's core, M106, the Iris and 80 ordinary stars a frame come
    out as before (under 0.2 sky sigma of difference away from the big stars). The nets' channel attention is a
    256 px window (TLC), so the inside of a tile does not depend on the tile's size. The pixels per batch are the
    same (darkstar_engine._batch_for_tile), and so is the time: 25 - 28 s against 21 - 28 s for 9 - 16 MP on a
    3070 Ti, the 5 s more where 16 big stars each run a 1024 px tile of their own.

    512 px stays for an image that one 512 px tile already holds (with the 64 px pad and the border), and for an
    ONNX twin exported for 512 px tiles (a twin serves one tile size; the 1024 px twins are the download set
    ai5_onnx.ONNX_WIDE_SET, which run_darkstar_engine asks for first)."""
    if max(int(h), int(w)) + 2 * 64 + 2 * BORDER <= CHUNK:
        return CHUNK
    tile = DS_TILE
    for net in nets:
        t = _onnx_tile(net) if net is not None else None
        if t:
            tile = min(tile, int(t))
    return tile


@mps_fallback
def run_darkstar_engine(color_path, mono_path, ema, img, proc_path, use_gpu, progress=lambda i, n: None,
                        cancelled=lambda: False, spike_clean=False, status=None, grain=False):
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
    ai5_spikes.clean_darkstar takes out only a narrow line ON a known arm (+-3 px, under half at 6 - 9 px
    out) that beats the texture beside the arm and runs 80 px or more; the light goes to the star layer. Checked:
    NGC 660 L, the line 0.31 / 0.55 / 0.66 sigma -> 0; the Soul Ha crop (nebula everywhere), and its starless image
    shifted twelve ways against the stars, lose nothing. No cross found = no change (0 of 68 refractor frames).
    status: run_model's (what the run is doing, for a progress window). Dark Star's keys: prepare; load; darkstar (done,
    total = which channel of 3, Mono per channel only) / darkstar_luma / darkstar_color = the passes over the
    tiles, as darkstar_engine names them; stitch; spike_clean; finish."""
    def say(key, done=None, total=None):                # what the run is doing now (see ai5_engine.run_model)
        if status is not None:
            try:
                status(key, done, total)
            except Exception:
                pass

    say("prepare")
    from setiastro.saspro.runtime_torch import import_torch
    from setiastro.saspro.cosmicclarity_engines import darkstar_engine as dse
    from setiastro.saspro.remove_stars import _crop_unpad, _pad_reflect
    from setiastro.saspro.cosmicclarity_engines._fastops import clip01
    t0 = time.time()
    torch = import_torch(prefer_cuda=bool(use_gpu), prefer_xpu=False, prefer_dml=False, status_cb=print)
    if proc_path != "mono_per_channel" and _is_ai5net_ckpt(torch, color_path):
        return run_model("darkstar", color_path, ema, img, (0.0, 0.0, 0.0), use_gpu, progress, cancelled,
                         status=status)
    dev = ai5_device(torch, use_gpu)                    # CUDA, Apple's GPU (MPS) or the CPU
    a = np.asarray(img, np.float32)
    x = a
    lo, hi = (float(a.min()), float(a.max())) if a.size else (0.0, 0.0)
    if not (math.isfinite(lo) and math.isfinite(hi)):    # (a NaN or an inf anywhere shows in one of the two)
        x = np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)
    if x.ndim == 3 and x.shape[2] > 3:
        x = x[..., :3]
    h, w = x.shape[:2]
    sc = float(np.max(x)) if x.size else 1.0             # remove_stars: / max when > 1, clip, pad 64
    if sc > 1.0:
        x = x / sc
    x = clip01(x)                                         # (x may be img itself: read only)
    x, nodata = _fill_nodata(x)                           # 0.0 = no-data stays out of the engine's stretch
    mono_in = x.ndim == 2 or x.shape[2] == 1
    say("load")
    wide = DS_TILE if darkstar_tile(h, w) > CHUNK else None    # an ONNX run: the 1024 px twins, where they are here
    mono_net, mdesc = load_net_for("darkstar", mono_path, ema, torch, dev, use_gpu, CHUNK, wide)
    color_net, cdesc = (None, "") if (mono_in or proc_path == "mono_per_channel") else \
        load_net_for("darkstar", color_path, ema, torch, dev, use_gpu, CHUNK, wide)
    tile = darkstar_tile(h, w, (mono_net, color_net))   # 1024 px; 512 for a small image or a 512 px ONNX twin
    if wide and tile < wide:                            # one twin is a 512 px file: both at 512 px (a 1024 px
        if (_onnx_tile(mono_net) or 0) > tile:          # twin would pad every 512 px tile up to its own size)
            mono_net, mdesc = load_net_for("darkstar", mono_path, ema, torch, dev, use_gpu, CHUNK)
        if color_net is not None and (_onnx_tile(color_net) or 0) > tile:
            color_net, cdesc = load_net_for("darkstar", color_path, ema, torch, dev, use_gpu, CHUNK)
    models = dse.DarkStarModels(device=dev, is_onnx=False, mono_model=mono_net, color_model=color_net,
                                torch=torch, chunk_size=tile)
    params = dse.DarkStarParams(use_gpu=bool(use_gpu), chunk_size=dse._cap_chunk_size_for_device(dev, tile),
                                overlap_frac=0.125, mode="unscreen", output_stars_only=False,
                                processing_path=proc_path, edge_padding=64, exact_unstretch=True,
                                color_evidence=True,     # Hybrid: colour net's colour only where a mono net saw a star
                                half_size_look=True)     # mono net alone: clipped big stars it left, seen at half size
    # exact_unstretch (12-22, the engine's default since then; named here because this path cannot do without
    # it): the starless image goes back through the curve that stretched it. The old un-stretch refitted that
    # curve to the starless median, which drops when a dense field loses its stars: the image came back brighter
    # and the rule starless <= input below left that as a lighter disc where each star was
    seen = {"n": 0, "stage": None}
    # darkstar_engine names each pass in its progress calls: (a word of the name, status key, channel of 3)
    pass_keys = (("stitching", "stitch", None), ("luminance", "darkstar_luma", None),
                 ("color model", "darkstar_color", None), ("(R)", "darkstar", 1), ("(G)", "darkstar", 2),
                 ("(B)", "darkstar", 3))

    def pcb(done, total, stage):
        if cancelled():
            raise Cancelled("Cancelled.")
        seen["n"] = int(total)
        if stage != seen["stage"] and not seen.get("quiet"):   # a new pass, or its stitch: say so
            seen["stage"] = stage
            key, part = next(((k, n) for word, k, n in pass_keys if word in str(stage)), ("darkstar", None))
            say(key, part, 3 if part else None)
        progress(int(done), int(total))

    used = {"tile": int(params.chunk_size)}

    def ds_run(img_):                                   # Dark Star on img_, exactly as the normal pass runs it
        hh, ww = img_.shape[:2]
        try:                                            # (the padded copy is not kept here: a whole frame)
            out, _, _ = dse._darkstar_impl(_pad_reflect(img_, 64), models=models, params=params, progress_cb=pcb, status_cb=print)
        except Cancelled:
            raise
        except Exception as e:                          # a 1024 px tile does not fit this card: the 512 px run
            if int(params.chunk_size) <= CHUNK or not dse._is_recoverable_batch_error(e):
                raise
            print(f"Cosmic Clarity 5: Dark Star's {int(params.chunk_size)} px tiles did not fit "
                  f"({type(e).__name__}); running {CHUNK} px tiles.")
            del e
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            mps_empty_cache(torch, dev)
            used["tile"] = CHUNK
            seen["stage"] = None
            out, _, _ = dse._darkstar_impl(_pad_reflect(img_, 64), models=models,
                                           params=dse._dc_replace(params, chunk_size=CHUNK),
                                           progress_cb=pcb, status_cb=print)
        out = _crop_unpad(np.asarray(out, np.float32), 64, hh, ww)
        return out.reshape(img_.shape) if out.size == img_.size else (out[..., 0] if img_.ndim == 2 else out)

    say("darkstar")                                     # the pass's own name comes with its first tiles
    try:
        S = ds_run(x)
    finally:
        ran = _ran_on((mono_net, color_net), dev)
        models = mono_net = color_net = None            # (ds_run above still names them: not del)
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        mps_empty_cache(torch, dev)
    clean_note = ""
    if spike_clean:                                     # in the engine's own 0 - 1 units, after the AI5 rule below
        from setiastro.saspro.cosmicclarity_engines import ai5_spikes
        if cancelled():
            raise Cancelled("Cancelled.")
        say("spike_clean")
        S = np.ascontiguousarray(np.minimum(S, x, out=S), np.float32)
        S, _, notes = ai5_spikes.clean_darkstar(np.ascontiguousarray(x, np.float32), S)
        clean_note = "; spike leftovers: " + "; ".join(notes)
    grain_note = ""
    if grain:                                           # 12-16: the filled patches get the sky's grain (ai5_grain)
        from setiastro.saspro.cosmicclarity_engines import ai5_grain
        if cancelled():
            raise Cancelled("Cancelled.")
        say("grain")
        S = np.ascontiguousarray(np.minimum(S, x, out=S), np.float32)
        S, gnote = ai5_grain.fill_grain(np.ascontiguousarray(x, np.float32), S, cancelled=cancelled)
        if cancelled():
            raise Cancelled("Cancelled.")
        grain_note = "; " + gnote
    say("finish")
    if sc > 1.0:
        S, x = S * sc, x * sc
    S = np.ascontiguousarray(np.minimum(S, x, out=S), np.float32)      # the AI5 rule: the star layer is never below 0
    stars = np.subtract(x, S, dtype=np.float32)
    np.clip(stars, 0.0, None, out=stars)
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
            f"; {ran}, {used['tile']} px tiles, {seen['n']} tile passes, {time.time() - t0:.0f} s"
            + clean_note + grain_note
            + (f"; {int(nodata.sum())} no-data pixels (0.0) kept out of the stretch" if nodata is not None else ""))
    return S, stars, info


# ----------------------------------------------------------------------------- the tools' entry points
_NO_PROGRESS = lambda i, n: None
_NOT_CANCELLED = lambda: False


def _std_or_lite(kind, lite):
    """The model a Correct / Sharpen run loads -> (its name for run_model, a note for the run's info line): the Lite
    net where it was asked for and is on this computer (lite_model), else the standard one."""
    own = lite_model(kind) if lite else None
    if own is not None:
        return own, f" | Lite {kind} model"
    return released(kind), (f" | the Lite {kind} model is not on this computer: the standard model ran"
                            if lite else "")


def sharpen_ai5(img, stellar_amount=0.5, nonstellar_amount=0.5, correct_mode="correct_sharpen", spike_rule=True,
                use_gpu=True, progress=_NO_PROGRESS, cancelled=_NOT_CANCELLED, star_colour=True, star_light=True,
                status=None, round_stars=True, correct_lite=False, sharpen_lite=False, bright_cores=True):
    """AI5 Sharpen with the released models. img: HW, HW1 or HWC float in 0..1.
    correct_mode: 'correct_sharpen' (the Correct net over the whole image, then Sharpen), 'sharpen_only', or
    'correct_only' (the Correct net alone; the amounts are not used). The spike rule, the star colour rule and
    the rounding run in every mode: in 'correct_only' they are measured against the image as it came in (Frank
    12-19: Correct Only must run "all the other goodies, rounding, diffraction spikes, etc."; until then it ran
    the net and the rounding only). star_light is not used there: holding a star's light to the image before
    Correct over-corrects (Correct moves light further than the star layer reaches, see ai5_star_colour).
    spike_rule: the faint far ends of diffraction spikes keep what Sharpen was given (no spikes found = no change).
    star_colour: on a colour image each star keeps the colour Sharpen was given (see run_model). On by default.
    star_light: on a linear image a star gains no more light than it lost (see run_model). On by default since
    2026-12-29 (SASPRO_AI5_STAR_LIGHT_DEFAULT_ON; Frank's yes after NH Astro's report that Sharpen multiplied star
    light on dark-sky linear masters). Not used by 'correct_only' and not on a stretched image.
    status: run_model's (what the run is doing, for a progress window).
    round_stars: after the Correct net, three-pointed stars (a phone lens) are made round (see run_model and
    ai5_round). Decided for the whole image; an ordinary image is not changed by it. On by default; not used by
    'sharpen_only'.
    bright_cores: linear images: bright stars that a pass returned with holes, hot pixels or a swollen white core
    are run again at a darker stretch (see run_model and ai5_cores). On by default.
    correct_lite / sharpen_lite: the Lite Correct / Lite Sharpen network in place of the standard one (each only
    where the mode runs that network). Everything after the network (the rules, the rounding) is the same. Where a
    Lite file is not on this computer the standard net runs, and info says so.
    -> (result like img, info)."""
    if correct_mode not in ("correct_sharpen", "sharpen_only", "correct_only"):
        raise ValueError(f"AI5 Sharpen: unknown correction mode {correct_mode!r}")
    if correct_mode == "correct_only":
        only = None if status is None else (lambda k, d=None, t=None: status("correct" if k == "sharpen" else k, d, t))
        c_model, c_note = _std_or_lite("correct", correct_lite)
        out, _, info = run_model("sharpen", c_model, True, img, (0.0, 0.0, 1.0), use_gpu,
                                 progress=progress, cancelled=cancelled, spike_rule=bool(spike_rule),
                                 star_colour=bool(star_colour), status=only, round_final=bool(round_stars),
                                 bright_cores=bool(bright_cores))
        return out, (str(info) + c_note if c_note else info)
    pre, c_note = _std_or_lite("correct", correct_lite) if correct_mode == "correct_sharpen" else (None, "")
    s_model, s_note = _std_or_lite("sharpen", sharpen_lite)
    ctrl = (round(float(stellar_amount), 4), round(float(nonstellar_amount), 4), 0.0)
    out, _, info = run_model("sharpen", s_model, True, img, ctrl, use_gpu, progress=progress,
                             cancelled=cancelled, pre=pre, spike_rule=bool(spike_rule),
                             star_colour=bool(star_colour), star_light=bool(star_light), status=status,
                             round_stars=bool(round_stars), bright_cores=bool(bright_cores))
    return out, (str(info) + c_note + s_note if (c_note or s_note) else info)


# 2026-12-29 (Frank: "normal dropdown should be just a single pass on the image as is, then we need to add a
# lum/color denoise option in the dropdown which is our current normal"): 'normal' = one amount for the whole image
# (the window gives luma and color the same value), 'lumcolor' = the same run with the two amounts apart. Both are
# ONE network pass: the amounts only weigh what that pass removed (_dn_mix), so neither costs more time.
DN_OPTIONS = ("normal", "lumcolor", "banding", "freq", "walking")


def denoise_plan(mode="normal", luma=1.0, color=1.0, fine_luma=1.0, coarse_luma=1.0, fine_color=1.0,
                 coarse_color=1.0, scale_px=DN_SCALE_DEFAULT, snr=3.0):
    """The four AI5 Denoise options as run_model's arguments -> dict(ctrl, blend, gate, keep_above, normal_trained,
    banding), or None when every amount is 0 (nothing to remove).
      normal    the noise finer than DN_NORMAL_SCALE px; luma / color = the share removed of each (the window's
                Normal option sends one amount as both)
      lumcolor  the same run; the name says that luma and color are two amounts (the window's Luminance / Color)
      banding   whole rows and whole columns only; no amounts
      freq      fine_* = the share taken of what the High frequency mode removes, coarse_* of the Low frequency
                mode's; scale_px = where fine ends and coarse begins; snr = the coarse part only where the signal is
                below that many times the sky's own blotchiness (0 = everywhere)
      walking   the walking-noise denoiser; luma / color as for normal"""
    if mode not in DN_OPTIONS:
        raise ValueError(f"AI5 Denoise: unknown option {mode!r}")
    if mode == "lumcolor":                              # the Normal run with its two amounts apart
        mode = "normal"
    luma, color = round(float(luma), 4), round(float(color), 4)
    scale_px = float(min(max(float(scale_px), DN_SCALE_LO), DN_SCALE_HI))
    gate = None
    keep_above, normal_trained, banding = float(DN_KEEP_ABOVE), False, False
    if mode == "banding":                               # the trained Normal mode finds it; whole lines only are taken
        blend = {"normal": (1.0, 1.0)}
        keep_above, normal_trained, banding = 0.0, True, True
        ctrl = _DN_MODES["normal"][:4] + (scale_px, 0.0, 0.0)
    elif mode != "freq":                                # Normal or Walking noise: that trained mode x the two amounts
        if max(luma, color) <= 0:
            return None
        blend = {mode: (luma, color)}
        ctrl = _DN_MODES[mode][:4] + (scale_px, _DN_MODES[mode][4], 0.0)
    else:                                               # fine = the High frequency mode, coarse = the Low frequency mode
        f = tuple(round(float(v), 4) for v in (fine_luma, coarse_luma, fine_color, coarse_color))
        blend = _dn_freq_weights(*f)
        if not blend:
            return None
        ctrl = f + (scale_px, 0.0, 0.0)
        snr = round(float(snr), 2)
        if snr > 0 and "low" in blend:
            gate = snr
    ctrl = ctrl[:4] + (_dn_scale_ctrl(ctrl[4]),) + ctrl[5:]
    return dict(ctrl=ctrl, blend=blend, gate=gate, keep_above=keep_above, normal_trained=normal_trained,
                banding=banding)


def denoise_normal_model():
    """"ai5:<name>" of the Normal option's own network when it is on this computer, else None: Normal is then the
    main Denoise net's High frequency mode at DN_NORMAL_SCALE, as with every model set before 5.5.0. On a computer
    that runs the ONNX twins the twin has to be here too (without it the run would fall to the CPU)."""
    try:
        from setiastro.saspro import ai5_license
        from setiastro.saspro.cosmicclarity_engines import ai5_onnx
        if not ai5_license.has_model(DN_NORMAL_MODEL):
            return None
        if "onnx" in ai5_license.wanted_sets() and not ai5_license.has_model(ai5_onnx.onnx_name(DN_NORMAL_MODEL)):
            return None
    except Exception:
        return None
    return released("denoise_normal")


def lite_model(kind):
    """"ai5:<name>" of the Lite network of 'denoise', 'correct' or 'sharpen' when it is on this computer, else None.
    As for denoise_normal_model, a computer that runs the ONNX twins needs the twin too (without it the Lite net
    would run on the processor there, slower than the standard twin on the card)."""
    name = AI5_MODELS[kind + "_lite"]
    try:
        from setiastro.saspro import ai5_license
        from setiastro.saspro.cosmicclarity_engines import ai5_onnx
        if not ai5_license.has_model(name):
            return None
        if "onnx" in ai5_license.wanted_sets() and not ai5_license.has_model(ai5_onnx.onnx_name(name)):
            return None
    except Exception:
        return None
    return released(kind + "_lite")


def denoise_lite_model():
    """lite_model("denoise"): the Lite Denoise network (DN_LITE_MODEL) when it is on this computer, else None."""
    return lite_model("denoise")


def denoise_ai5(img, mode="normal", luma=1.0, color=1.0, fine_luma=1.0, coarse_luma=1.0, fine_color=1.0,
                coarse_color=1.0, scale_px=DN_SCALE_DEFAULT, snr=3.0, use_gpu=True, progress=_NO_PROGRESS,
                cancelled=_NOT_CANCELLED, status=None, lite=False):
    """AI5 Denoise with the released models; the options are denoise_plan's. status: run_model's. Normal runs its
    own network as that network was trained, where it is installed (denoise_normal_model); no change above
    DN_KEEP_ABOVE px either way.
    lite: the Lite network (DN_LITE_MODEL), which has the Normal run only ('normal' and 'lumcolor'): any other
    option raises ValueError.
    Where the Lite file is not on this computer the run is the standard Normal, and info says so.
    -> (result like img, the low-SNR mask (HW) when the Frequency option used one, else None, info)."""
    if lite and mode not in ("normal", "lumcolor"):
        raise ValueError("AI5 Denoise: the Lite model has the Normal and Luminance / Color options only "
                         f"(asked for {mode!r}). Choose the standard model for Banding, Frequency and Walking Noise.")
    plan = denoise_plan(mode, luma, color, fine_luma, coarse_luma, fine_color, coarse_color, scale_px, snr)
    if plan is None:
        return np.asarray(img, np.float32), None, "AI5 Denoise: every amount is 0, nothing removed"
    model, trained = released("denoise"), plan["normal_trained"]
    note = ""
    if mode in ("normal", "lumcolor"):                  # its own network where this computer has it
        own = denoise_lite_model() if lite else None
        if lite and own is None:
            note = " | the Lite model is not on this computer: the standard model ran"
        if own is None:
            own = denoise_normal_model()
        if own is not None:
            model, trained = own, True
    out, mask, info = run_model("denoise", model, True, img, plan["ctrl"], use_gpu, progress=progress,
                                cancelled=cancelled, blend=plan["blend"], gate=plan["gate"],
                                keep_above=plan["keep_above"], normal_trained=trained,
                                banding=plan["banding"], status=status)
    return out, mask, str(info) + note


def darkstar_ai5(img, processing_path="hybrid_luma_color", spike_clean=True, use_gpu=True, progress=_NO_PROGRESS,
                 cancelled=_NOT_CANCELLED, status=None, grain=True):
    """AI5 Dark Star with the released mono and colour models. processing_path: 'hybrid_luma_color', 'color_only'
    or 'mono_per_channel' (darkstar_engine's own). grain: the filled patches get the sky's own grain (ai5_grain;
    on by default, Frank 12-16). -> (starless like img, star layer = input - starless, info)."""
    return run_darkstar_engine(released("darkstar_color"), released("darkstar_mono"), True, img,
                               str(processing_path), use_gpu, progress=progress, cancelled=cancelled,
                               spike_clean=bool(spike_clean), status=status, grain=bool(grain))


def dust_ai5(img, strength=1.0, correction="divide", agree=True, width=DUST_WIDTH, use_gpu=True,
             progress=_NO_PROGRESS, cancelled=_NOT_CANCELLED, status=None, two_widths=False):
    """AI5 Dust and Donut Remover with the released model, on a LINEAR image.
    correction: 'divide' (as a flat would) or 'subtract' (the missing light added back).
    two_widths (off by default, about twice the time): the run is made again at DUST_WIDTH_WIDE and each pixel
    takes the stronger of the two corrections (ai5_dust.union_pick): large faint rings that the normal width misses.
    -> (result like img, the dust map as a 0 - 1 picture like img (0.5 = nothing found), info)."""
    if correction not in ("divide", "subtract"):
        raise ValueError(f"AI5 Dust and Donut Remover: unknown correction {correction!r}")
    return run_dust(released("dust"), True, img,
                    (float(strength), str(correction), bool(agree), int(width), DUST_WIDTH_WIDE if two_widths else 0),
                    use_gpu, progress=progress, cancelled=cancelled, status=status)


def superres_ai5(img, scale=2, grain=0.0, use_gpu=True, progress=_NO_PROGRESS, cancelled=_NOT_CANCELLED,
                 status=None):
    """AI5 Super Resolution with the released model: the image enlarged `scale` x (2, 3 or 4).
    grain: 0 = none, 1 = a native image's fine grain as estimated from the image (NEW random noise, not recovered).
    -> (result, scale x larger than img and shaped like it, info)."""
    if int(scale) not in SR_SCALES:
        raise ValueError(f"AI5 Super Resolution: the scale must be one of {SR_SCALES}, not {scale!r}")
    out, _, info = run_superres(released("superres"), True, img, int(scale), use_gpu, progress=progress,
                                cancelled=cancelled, grain=min(max(float(grain), 0.0), 1.0), status=status)
    return out, info


def planetary_ai5(img, blur="auto", amount=1.0, use_gpu=True, progress=_NO_PROGRESS, cancelled=_NOT_CANCELLED,
                  status=None):
    """AI5 Planetary Sharpening with the released model, for stacks of the Sun, the Moon and the planets (no
    stretch, no stars). blur: "auto" (the net estimates the blur size), "blind", or a FWHM in px; amount 0 - 1.
    -> (result like img, info)."""
    if not (blur in ("auto", "blind") or (isinstance(blur, (int, float)) and float(blur) > 0)):
        raise ValueError(f"AI5 Planetary Sharpening: blur must be 'auto', 'blind' or a size in px, not {blur!r}")
    out, _, info = run_planetary(released("planetary"), True, img, blur, min(max(float(amount), 0.0), 1.0), use_gpu,
                                 progress=progress, cancelled=cancelled, status=status)
    return out, info


# ----------------------------------------------------------------------------- one stage from a preset
class AI5NotReady(RuntimeError):
    """No licence on this computer, or a model the run needs has not been downloaded. The text is for the user."""


STAGES = ("sharpen", "denoise", "darkstar", "dust", "superres", "planetary")


def needs(stage, preset=None) -> tuple:
    """The released model names one stage loads with this preset."""
    p = preset or {}
    if stage == "sharpen":
        kinds = {"correct_only": ("correct",), "sharpen_only": ("sharpen",)}.get(
            str(p.get("stellar_correct_mode", "correct_sharpen")), ("correct", "sharpen"))
    elif stage == "darkstar":
        kinds = ("darkstar_mono", "darkstar_color")
    elif stage in ("denoise", "dust", "superres", "planetary"):
        kinds = (stage,)
    else:
        raise ValueError(f"Cosmic Clarity 5: unknown stage {stage!r}")
    return tuple(AI5_MODELS[k] for k in kinds)


def ready(names=()) -> tuple:
    """(True, "") when the licence and the released models `names` are on this computer, else (False, why)."""
    from setiastro.saspro import ai5_license
    try:
        st = ai5_license.status()
    except Exception as e:
        return False, f"Cosmic Clarity 5 could not check its licence ({type(e).__name__}: {e})."
    if not st.get("licensed"):
        try:                              # no key reader in this install: say so, a new key would not help
            ai5_license._crypto()
        except Exception as e:
            return False, str(e)
        return False, ("Cosmic Clarity 5 is locked on this computer. In Cosmic Clarity choose AI Model: AI5 and "
                       "enter your licence key.")
    if not st.get("models_ready"):
        return False, ("The Cosmic Clarity 5 models are not downloaded yet. In Cosmic Clarity choose AI Model: AI5 "
                       "and open the licence window to download them.")
    have = set(st.get("models") or ())
    missing = [n for n in names if n not in have]
    if missing:
        return False, ("This needs a newer release of the Cosmic Clarity 5 models (" + ", ".join(missing) + "). "
                       "In Cosmic Clarity open the AI5 licence window and click Check for New Models.")
    return True, ""


# On the one long-lived GPU thread, as the AI4 engines' entry points (_gpu_thread): PyTorch keeps the card's set-up for
# a tile shape per THREAD, about 2.3 s a shape for these nets. The Cosmic Clarity window runs every Execute on a new
# worker thread, so every AI5 run paid it again (2026-12-27, a 9 MP Sharpen: 19.5 s on a new thread each time,
# 11.0 s from the second run on this thread; the same values). The caller still blocks until the result is back.
@gpu_thread_entry
def run_stage(stage, img, preset=None, use_gpu=True, progress=_NO_PROGRESS, cancelled=_NOT_CANCELLED, status=None):
    """One Cosmic Clarity stage with AI5, from the Cosmic Clarity preset's keys. The defaults are the dialog's.
      sharpen    stellar_amount 0.5, nonstellar_amount 0.5, stellar_correct_mode 'correct_sharpen', ai5_spike_rule True
                 (ai5_star_colour True: not in the dialog, a script can turn the star colour rule off;
                 ai5_star_light True: not in the dialog, a script can turn the star light rule off;
                 ai5_bright_cores True: not in the dialog, a script can turn the second run of uneven cores off;
                 ai5_correct_lite False, ai5_sharpen_lite False: the Lite Correct / Lite Sharpen model, where it is
                 on this computer)
      denoise    ai5_denoise_mode 'normal' | 'lumcolor' | 'banding' | 'freq' | 'walking'; denoise_luma 0.5,
                 denoise_color 0.5 (the window's Normal writes one amount to both; 'lumcolor' keeps them apart)
                 (Normal, Walking); ai5_dn_fine_luma / ai5_dn_coarse_luma / ai5_dn_fine_color / ai5_dn_coarse_color 1.0,
                 ai5_dn_scale 6.0 px, ai5_dn_snr 3.0 (Frequency); ai5_denoise_lite False (the Lite model: 'normal' only)
      darkstar   processing_path 'hybrid_luma_color'
      dust       dust_strength 1.0, dust_correction 'divide'
      superres   scale 2 (2, 3 or 4), ai5_sr_grain 0.0 (0 - 1)
      planetary  ai5_pl_blur 'auto' ('auto', 'blind' or a FWHM in px), ai5_pl_amount 1.0 (0 - 1)
    img: HW, HW1 or HWC float in 0..1 (mono as mono). -> (result like img, second picture or None, info); the second
    picture is Dark Star's star layer (input - starless) or the dust map. Super Resolution's result is `scale` x
    larger than img. Raises AI5NotReady when the licence or a
    model is missing, EngineCancelled when cancelled() says so.
    status: called as status(key, done, total) at each step of the run, so a progress window can say what the
    run is doing. Keys: run_model's for Sharpen and Denoise; Dark Star: prepare, load, darkstar / darkstar_luma /
    darkstar_color, stitch, spike_clean, finish; Super Resolution: prepare, enlarge, superres, stitch, unstretch,
    grain, finish; Dust: prepare, dust_find, dust_correct (done, total = channels), finish; Planetary: prepare,
    estimate, planetary, finish."""
    p = preset or {}
    ok, why = ready(needs(stage, p))
    if not ok:
        raise AI5NotReady(why)
    if stage == "sharpen":
        out, info = sharpen_ai5(img, float(p.get("stellar_amount", 0.5)), float(p.get("nonstellar_amount", 0.5)),
                                str(p.get("stellar_correct_mode", "correct_sharpen")),
                                bool(p.get("ai5_spike_rule", True)), use_gpu, progress, cancelled,
                                star_colour=bool(p.get("ai5_star_colour", True)),
                                star_light=bool(p.get("ai5_star_light", True)), status=status,
                                round_stars=bool(p.get("ai5_round_stars", True)),
                                correct_lite=bool(p.get("ai5_correct_lite", False)),
                                sharpen_lite=bool(p.get("ai5_sharpen_lite", False)),
                                bright_cores=bool(p.get("ai5_bright_cores", True)))
        return out, None, info
    if stage == "denoise":
        out, _, info = denoise_ai5(img, str(p.get("ai5_denoise_mode", "normal")), float(p.get("denoise_luma", 0.5)),
                                   float(p.get("denoise_color", 0.5)), float(p.get("ai5_dn_fine_luma", 1.0)),
                                   float(p.get("ai5_dn_coarse_luma", 1.0)), float(p.get("ai5_dn_fine_color", 1.0)),
                                   float(p.get("ai5_dn_coarse_color", 1.0)),
                                   float(p.get("ai5_dn_scale", DN_SCALE_DEFAULT)), float(p.get("ai5_dn_snr", 3.0)),
                                   use_gpu, progress, cancelled, status=status,
                                   lite=bool(p.get("ai5_denoise_lite", False)))
        return out, None, info
    if stage == "darkstar":
        return darkstar_ai5(img, str(p.get("processing_path", "hybrid_luma_color")), True, use_gpu, progress,
                            cancelled, status=status)
    if stage == "superres":
        out, info = superres_ai5(img, int(p.get("scale", 2)), float(p.get("ai5_sr_grain", 0.0)), use_gpu, progress,
                                 cancelled, status=status)
        return out, None, info
    if stage == "planetary":
        blur = p.get("ai5_pl_blur", "auto")
        blur = blur if blur in ("auto", "blind") else float(blur)
        out, info = planetary_ai5(img, blur, float(p.get("ai5_pl_amount", 1.0)), use_gpu, progress, cancelled,
                                  status=status)
        return out, None, info
    strength = float(p.get("dust_strength", 1.0))
    if strength <= 0:
        return np.asarray(img, np.float32), None, "AI5 Dust and Donut Remover: strength 0, nothing corrected"
    return dust_ai5(img, strength, str(p.get("dust_correction", "divide")), True, DUST_WIDTH, use_gpu, progress,
                    cancelled, status=status)
