# src/setiastro/saspro/cosmicclarity_engines/_tlc.py
# SetiAstro Suite Pro -- local channel attention (TLC) for the Cosmic Clarity
# NAFNets.
#
# Copyright (c) 2026 Franklin Marek / SetiAstro
"""
Every Cosmic Clarity / Dark Star NAFNet block has channel attention (SCA) that
scales its features by their mean over the whole input. The AI4 models were
trained on 256 px crops, so at inference each tile's output depends on that
tile's own statistics: moving the tile grid changes the result, and tiles
bigger than 256 see a mean their training never did. On real images that shows
as whole-tile blocks (a galaxy core, a dark-sky corner; Dark Star bit a square
out of the Crystal Ball at its 512 px tiles).

TLC (Test-time Local Converter; Chu et al., "Improving Image Restoration by
Revisiting Global Information Aggregation", ECCV 2022) replaces that mean with
a mean over a local window the size of the training crop: 256 px at full
resolution, halved at each U-Net level. Inference only, the weights are
unchanged. With tiles of 256 or less the window covers the whole tile and
nothing changes; the gain comes with bigger tiles. Measured 2026-12-04 on M94,
Crystal Ball and Horsehead (moving the tile grid by half a step): Dark Star at
its 512 px tiles 4-5x less change; Sharpen / Denoise at 1024 px tiles ~10x
fewer pixels moved by more than one 8-bit level than at the old 256 px tiles.
Frank checked Dark Star, Sharpen and Denoise on his own data.

Applied once, when a model is loaded: Dark Star (mono + colour), Sharpen
(stellar + non-stellar) and Denoise (mono + colour, every variant). Not to
Correct V2: with TLC at 1024 px tiles it went wrong on Frank's M82 while
Sharpen alone was fine, and it was the model most sensitive to the pooled
statistics in every probe, so it keeps the global mean on 256 px tiles
(sharpen_engine). Satellite was not tested (its detector always sees 256 px).
DirectML is skipped: its tiles are capped at 256 (TDR), where TLC does nothing.

The local mean is computed on a grid pooled by window/32 and upsampled
bilinearly, with SCA's 1x1 conv applied on that grid (a 1x1 conv commutes with
bilinear upsampling). Against the exact full-resolution box mean, through the
engines: mean 0.02 of an 8-bit level, p99.9 under 1, at about half the extra
cost (+26 % vs +44 % per forward on the width-64 denoise net).

torch is imported lazily: the engines resolve the runtime torch first.
"""
from __future__ import annotations

import types

TLC_WINDOW = 256         # px at full resolution: the AI4 models' training crop
_GRID_DIV = 32           # coarse grid = window / _GRID_DIV


def _coarse_local_mean(x, k: int):
    """k x k box mean of x (B, C, H, W) on a grid pooled by p = k / _GRID_DIV,
    in float32. The valid region is centred and replicate-padded to the pooled
    size, as the exact full-resolution version would be. Returns (B, C, H/p, W/p),
    or (B, C, 1, 1) when the window covers everything."""
    import torch.nn.functional as F
    h, w = int(x.shape[2]), int(x.shape[3])
    p = max(1, int(k) // _GRID_DIV)
    c = F.avg_pool2d(x, p, stride=p, ceil_mode=bool(h % p or w % p)).float()
    hc, wc = int(c.shape[2]), int(c.shape[3])
    kh = max(1, min(hc, round(min(h, k) / p)))
    kw = max(1, min(wc, round(min(w, k) / p)))
    m = c.mean(dim=(2, 3), keepdim=True)
    if kh >= hc and kw >= wc:
        return m
    s = F.pad((c - m).cumsum(2).cumsum(3), (1, 0, 1, 0))     # mean-subtracted: fp32 stays exact
    o = (s[:, :, kh:, kw:] - s[:, :, :-kh, kw:] - s[:, :, kh:, :-kw] + s[:, :, :-kh, :-kw]) / float(kh * kw)
    o = o + m
    oh, ow = int(o.shape[2]), int(o.shape[3])
    pt, pl = (hc - oh) // 2, (wc - ow) // 2
    return F.pad(o, (pl, wc - ow - pl, pt, hc - oh - pt), mode="replicate")


def _sca_forward(self, y):
    """Replacement forward for a block's sca = Sequential(GlobalAvgPool2d, Conv2d)."""
    k = int(getattr(self, "_tlc_window", 0) or 0)
    h, w = int(y.shape[2]), int(y.shape[3])
    if k <= 0 or (k >= h and k >= w):
        return self[1](self[0](y))                            # the shipped global mean
    import torch.nn.functional as F
    o = self[1](_coarse_local_mean(y, k).to(y.dtype))
    if o.shape[2] == 1 and o.shape[3] == 1:
        return o
    return F.interpolate(o, size=(h, w), mode="bilinear", align_corners=False).to(y.dtype)


def _is_sca(mod) -> bool:
    try:
        return len(mod) == 2 and type(mod[0]).__name__ == "GlobalAvgPool2d"
    except Exception:
        return False


def _device_type(net) -> str:
    try:
        return str(next(net.parameters()).device.type)
    except Exception:
        return ""


def set_tlc(net, window: int) -> int:
    """Set the TLC window (full-resolution px) on a NAFNet with encoders /
    middle / decoders. 0 restores the global mean. Blocks are patched only when a
    window is first set, so a model never given one runs the shipped code.
    DirectML is skipped (its tiles are capped at 256, where TLC changes nothing).
    Returns the number of SCA blocks set."""
    if net is None or not all(hasattr(net, a) for a in ("encoders", "middle", "decoders")):
        return 0
    window = int(window or 0)
    if window > 0 and _device_type(net) not in ("cuda", "mps", "cpu"):
        window = 0
    n = len(net.encoders)
    levels = ([(enc, 2 ** i) for i, enc in enumerate(net.encoders)] + [(net.middle, 2 ** n)]
              + [(dec, 2 ** (n - 1 - i)) for i, dec in enumerate(net.decoders)])
    count = 0
    for mod, f in levels:
        for m in mod.modules():
            sca = getattr(m, "sca", None)
            if sca is None or not _is_sca(sca):
                continue
            patched = "forward" in sca.__dict__
            if window <= 0 and not patched:
                continue
            sca._tlc_window = max(1, int(round(window / f))) if window > 0 else 0
            if not patched:
                sca.forward = types.MethodType(_sca_forward, sca)
            count += 1
    return count if window > 0 else 0


def apply_tlc(nets, window: int) -> int:
    """set_tlc on each model (None entries skipped). Returns the SCA blocks set."""
    return sum(set_tlc(net, window) for net in nets if net is not None)
