# src/setiastro/saspro/cosmicclarity_engines/ai5_dust.py
# SetiAstro Suite Pro -- Cosmic Clarity 5: the Dust and Donut Remover.
#
# Copyright (c) 2026 Franklin Marek / SetiAstro
"""
AI5 Dust and Donut Remover: a small U-Net reads the whole frame, shrunk to a working width and put in noise units,
and writes a smooth map of the light the dust took (or added, where a flat over-corrected a mote that had moved).
The full-size image is then divided by the dust flat made from that map (or has the map added back).

Meant for LINEAR, calibrated images. No stretch and no tiling; 0.0 = no-data stays 0.0 and is masked out.

The rules the map goes through (all measured on Frank's masters, 12-13 / 12-14):
  four flipped passes        a patch is kept only where all four see it (FLIP_AGREE)
  three working widths       ... and only where 2/3, 3/4 and the full working width agree (AGREE_SETS["sensitive"])
  stars knocked down         the map is made twice, from the frame as it is and from a copy after a 5 px grey
                             opening, and each pixel takes the stronger (PRE_OPEN, PRE_BOTH): a dense star field
                             hides faint motes from the net
  colour                     each channel keeps its own map; a mote the mean of the channels shows and a channel
                             missed is fitted to that channel's own pixels (predict_shared)
  bright patches             kept only when they are discs, the twin of a moved mote (BRIGHT_GUARD): the vignetting
                             rim of an uncalibrated sub is not dust. Shadows are never touched by this rule.
  a second working width     an OPTION, off by default: the whole thing again at DUST_WIDTH_WIDE and each pixel
                             takes the stronger of the two corrections (union_pick). Small sharp motes show at
                             1152, large faint rings at 2048, and no single width shows both.

  run_dust(model, ema, img, (strength, 'divide' | 'subtract', agree, working width[, second width]), use_gpu, ...)
      -> (result like img, the map as a 0 - 1 picture, info)

numpy and OpenCV at import; torch only when a net is built or run.
"""

from __future__ import annotations

import contextlib
import os
import time

import cv2
import numpy as np

from setiastro.saspro.cosmicclarity_engines._backend_guard import (EngineCancelled, ai5_device, mps_empty_cache,
                                                                    mps_fallback, mps_verify)
from setiastro.saspro.runtime_torch import np_to_torch, torch_to_np

DUST_MODEL = "dust_AI5.pth"                          # the released model (ai5_license)
DUST_WIDTH = 1152                                    # working width its checks ran at (trained on 640 - 1536 px frames)
DUST_WIDTH_WIDE = 2048                               # the optional second working width (run_dust, union_pick)
CFG = dict(width=16, enc=(1, 1, 2, 2, 4), mid=4, dec=(1, 1, 1, 1, 1))


# ----------------------------------------------------------------------------- the net
def _dustnet_class(torch):
    """DustNet: a small U-Net, NAF blocks with no channel attention (its global pooling would make the output depend
    on the frame size) and no control inputs. Six levels: at the 1/32 bottleneck a 3 x 3 kernel spans ~100 px, so a
    shadow a third of the frame wide is seen whole.
    In:  [B, 1, H, W]  asinh((L - median) / (3 sigma)) / 6
    Out: [B, 1, H, W]  asinh(D / (2 sigma)) / 4, D = the light the dust took (>= 0 for a dark mote)."""
    nn = torch.nn
    F = torch.nn.functional

    class LayerNorm2d(nn.Module):
        def __init__(self, c, eps=1e-6):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(c))
            self.bias = nn.Parameter(torch.zeros(c))
            self.eps = eps

        def forward(self, x):
            return F.layer_norm(x.permute(0, 2, 3, 1), (x.shape[1],), self.weight, self.bias, self.eps).permute(0, 3, 1, 2)

    class Block(nn.Module):
        def __init__(self, c):
            super().__init__()
            self.norm1 = LayerNorm2d(c)
            self.conv1 = nn.Conv2d(c, c * 2, 1)
            self.dw = nn.Conv2d(c * 2, c * 2, 3, padding=1, groups=c * 2)
            self.conv2 = nn.Conv2d(c, c, 1)
            self.norm2 = LayerNorm2d(c)
            self.ffn1 = nn.Conv2d(c, c * 2, 1)
            self.ffn2 = nn.Conv2d(c, c, 1)
            self.beta = nn.Parameter(torch.full((1, c, 1, 1), 0.1))
            self.gamma = nn.Parameter(torch.full((1, c, 1, 1), 0.1))

        def forward(self, x):
            a, b = self.dw(self.conv1(self.norm1(x))).chunk(2, 1)
            x = x + self.conv2(a * b) * self.beta
            a, b = self.ffn1(self.norm2(x)).chunk(2, 1)
            return x + self.ffn2(a * b) * self.gamma

    class DustNet(nn.Module):
        def __init__(self, width=16, enc=(1, 1, 2, 2, 4), mid=4, dec=(1, 1, 1, 1, 1)):
            super().__init__()
            self.intro = nn.Conv2d(1, width, 3, padding=1)
            self.encs, self.downs, self.ups, self.decs = nn.ModuleList(), nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
            c = width
            for n in enc:
                self.encs.append(nn.Sequential(*[Block(c) for _ in range(n)]))
                self.downs.append(nn.Conv2d(c, c * 2, 2, stride=2))
                c *= 2
            self.mid = nn.Sequential(*[Block(c) for _ in range(mid)])
            for n in dec:
                self.ups.append(nn.Sequential(nn.Conv2d(c, c * 2, 1), nn.PixelShuffle(2)))
                c //= 2
                self.decs.append(nn.Sequential(*[Block(c) for _ in range(n)]))
            self.ending = nn.Conv2d(width, 1, 3, padding=1)
            self.factor = 2 ** len(enc)

        def forward(self, x):
            H, W = x.shape[-2:]
            ph, pw = (-H) % self.factor, (-W) % self.factor
            if ph or pw:
                x = F.pad(x, (0, pw, 0, ph), mode="reflect")
            y = self.intro(x)
            skips = []
            for e, d in zip(self.encs, self.downs):
                y = e(y)
                skips.append(y)
                y = d(y)
            y = self.mid(y)
            for u, d in zip(self.ups, self.decs):
                y = d(u(y) + skips.pop())
            return self.ending(y)[..., :H, :W]

    return DustNet


def load_net(model, ema, torch, dev):
    """model: "ai5:<released model name>" (unlocked in memory through ai5_license) or the path of a training
    checkpoint. -> (net on dev in eval mode, description)."""
    if str(model).startswith("ai5:"):
        from setiastro.saspro import ai5_license
        ck = ai5_license.load_checkpoint(str(model)[4:], torch)
        tag = (ck.get("ai5") or {}) if isinstance(ck, dict) else {}
        desc = f"AI5 {tag.get('kind', 'dust')} {tag.get('release', '')} ({tag.get('run', '?')})".replace("  ", " ")
    else:
        ck = torch.load(model, map_location="cpu", weights_only=False)     # a training file of one's own
        desc = f"{os.path.basename(os.path.dirname(model))}/{os.path.basename(model)}, {'EMA' if (ema and 'ema' in ck) else 'raw'}"
    cfg = dict(CFG)
    if isinstance(ck.get("cfg"), dict):
        cfg.update({k: (tuple(v) if isinstance(v, (list, tuple)) else v) for k, v in ck["cfg"].items() if k in CFG})
    net = _dustnet_class(torch)(**cfg)
    net.load_state_dict(ck["ema"] if (ema and "ema" in ck) else ck["net"])
    return net.to(dev).eval(), desc


# ----------------------------------------------------------------------------- noise units (dust_generator.py)
def smooth_bg(L):
    """The frame's smooth star-free brightness: median 5, then a blur at 1/4 scale."""
    m = cv2.medianBlur(L, 5)
    h, w = L.shape
    s = cv2.resize(m, (max(8, w // 4), max(8, h // 4)), interpolation=cv2.INTER_AREA)
    s = cv2.GaussianBlur(s, (0, 0), 1.5)
    return np.maximum(cv2.resize(s, (w, h), interpolation=cv2.INTER_CUBIC), 0.0)


def frame_stats(L):
    """(median, sigma) of a frame over its real pixels: 0.0 is no-data (registration borders), and a frame that is
    half border would otherwise give a median of 0 and a noise of ~0 (f0017: sigma 1e-7, everything white)."""
    ok = L != 0
    if int(ok.sum()) < 1000:
        return float(np.median(L)), 1e-9
    r = (L - cv2.medianBlur(L, 5))[ok]
    return float(np.median(L[ok])), max(1.4826 * float(np.median(np.abs(r - np.median(r)))), 1e-9)


def encode_in(L, med, sig):
    return (np.arcsinh((L - med) / (3.0 * sig)) / 6.0).astype(np.float32)


def decode_map(o, sig):
    return 2.0 * sig * np.sinh(4.0 * o)


# ----------------------------------------------------------------------------- the map (dust_apply_v2.py)
FLIPS = ((), (3,), (2,), (2, 3))
SHIFTS = ((0, 0), (5, 11), (11, 3), (13, 9))    # a different start for each flip: the net's own grid averages out
AGREE_SETS = {"strict": (0.5, 0.75, 1.0), "sensitive": (2.0 / 3.0, 0.75, 1.0)}
AGREE_WIDTHS = AGREE_SETS["sensitive"]          # x the working width, for predict(agree=True); the last one = 1
AGREE = True                                    # the map from three working widths, kept only where they agree
FLIP_AGREE = True                               # each width's map only where its four flips agree (raw_map)
FLIP_FRAC = 0.5                                 # ... the weakest flip at least this x their mean
# What the NET looks at is the working-size frame after a grey opening of this many px (stars knocked down), with the
# frame's own noise sigma; the correction is still computed against, and applied to, the frame as it is. On Frank's
# Andromeda with its stars in, d4 misses the faint left mote as it is and sees it at every working width after a
# 5 px opening. 0 = off.
PRE_OPEN = 5
# With a value, only pixels more than that many sigma above the opened frame (stars) are pulled down to that level.
PRE_CLIP = 0.0
# The map is made twice, from the frame as it is and from the knocked-down frame, each through its own flip and width
# agreement, and each pixel takes the stronger of the two. The knocked-down frame finds motes under a dense star
# field; the frame as it is keeps what a starless frame shows.
PRE_BOTH = True


def shrink(L, ww):
    H, W = L.shape
    ww = int(min(ww, W))
    return cv2.resize(L, (ww, int(round(H * ww / W))), interpolation=cv2.INTER_AREA) if ww != W else L.copy()


def pre_open(Ls, med, sig=None, px=None):
    """-> (the frame the net is shown, its median). No-data (0.0) stays 0.0."""
    px = PRE_OPEN if px is None else int(px)
    if px < 3:
        return Ls, med
    q = cv2.morphologyEx(Ls, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (px, px)))
    if PRE_CLIP > 0 and sig:
        q = np.minimum(Ls, q + np.float32(PRE_CLIP * sig))
    q = np.where(Ls == 0, 0.0, q).astype(np.float32)
    v = q[q != 0]
    return np.ascontiguousarray(q), (float(np.median(v)) if v.size else med)


def _raw_map(torch, net, Ls, med, sig, flips=True, flip_agree=None):
    """The net's map (image units) for one working-size frame: four flips, each run from a different start offset
    (12-13: d2's maps carried the net's 8-16 px grid on real masters; the flips alone keep it in register).
    flip_agree (default FLIP_AGREE): the map is kept only where all four passes see the patch (the same sign as
    their mean, the weakest at least FLIP_FRAC x the mean; the weight blurred 4 px like agree_map's)."""
    flip_agree = FLIP_AGREE if flip_agree is None else flip_agree
    dev = next(net.parameters()).device
    x = np_to_torch(encode_in(Ls, med, sig), torch=torch)[None, None].to(dev)         # DLPack: see runtime_torch
    H, W = x.shape[-2:]
    acc = torch.zeros_like(x, dtype=torch.float32)
    if dev.type == "mps":                                # once per session: a corner of the frame on the CPU too
        mps_verify(torch, net, (x[..., :256, :256],), ("dust", "net"))
    each = []
    todo = list(zip(FLIPS, SHIFTS)) if flips else [((), (0, 0))]
    # the context is made for CUDA only: torch before 2.5 rejects torch.autocast("mps") even when disabled
    with (torch.autocast("cuda", dtype=torch.float16) if dev.type == "cuda" else contextlib.nullcontext()):
        for fl, (dy, dx) in todo:
            xp = torch.nn.functional.pad(x, (dx, 16 - dx, dy, 16 - dy), mode="reflect") if flips else x
            o = net(torch.flip(xp, fl) if fl else xp).float()
            o = torch.flip(o, fl) if fl else o
            o = o[..., dy:dy + H, dx:dx + W]
            acc += o
            if flip_agree:
                each.append(torch_to_np(o[0, 0].clamp(-1.6, 1.6)))
    o = torch_to_np((acc / len(todo))[0, 0].clamp(-1.6, 1.6))
    D = decode_map(o, sig).astype(np.float32)
    if flip_agree and len(each) > 1:
        weakest = (decode_map(np.stack(each), sig) * np.sign(D)[None]).min(axis=0)
        w = np.clip(weakest / np.maximum(FLIP_FRAC * np.abs(D), 1e-20), 0.0, 1.0).astype(np.float32)
        D = (D * cv2.GaussianBlur(w, (0, 0), 4.0)).astype(np.float32)
    return D


def raw_map(net, Ls, med, sig, flips=True, flip_agree=None):
    import torch                                    # already loaded: the net is a torch module
    with torch.no_grad():
        return _raw_map(torch, net, Ls, med, sig, flips, flip_agree)


def valid_mask(Ls, grow=12):
    """1 where the frame has data, 0 on no-data (0.0: registration borders) and a feathered rim beside it: the net
    reads the fall to black as a shadow (d2 wrote blobs into the corners of f0193 / f0194)."""
    ok = (Ls != 0).astype(np.uint8)
    if ok.all():
        return None
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1))
    er = cv2.erode(ok, k, borderType=cv2.BORDER_CONSTANT, borderValue=1)
    return cv2.GaussianBlur(er.astype(np.float32), (0, 0), grow / 2.0)


def agree_map(Ds, soft=4.0):
    """Maps of the same frame from several working widths -> their median, kept only where all of them see it (same
    sign, the weakest at least half the median). On d2: real donuts agree across widths (r 0.90), invented patches
    do not (r 0.1-0.5); this halves what is invented on clean frames for a few % less removed."""
    S = np.stack(Ds, 0)
    med = np.median(S, axis=0)
    weakest = (S * np.sign(med)[None]).min(axis=0)
    w = np.clip(weakest / np.maximum(0.5 * np.abs(med), 1e-20), 0.0, 1.0).astype(np.float32)
    return (med * cv2.GaussianBlur(w, (0, 0), soft)).astype(np.float32)


# A BRIGHT patch in the map (the net says: too much light here) is real only as the twin of a shadow: a mote that
# moved between the flats and the lights leaves a disc that the flat over-corrected. So it is a disc. On raw,
# uncalibrated subs (Frank's IC405, C8, 2x2) d3 AND d4 mark the rim of the vignetting as bright patches (crescents
# and their pieces, 1.6 - 9.9 % of the frame, solidity 0.67 - 0.92), and dividing by that dug a ragged dark bay into
# the frame. The twins of real moved motes on his masters are discs: solidity 0.98 - 0.99, 0.79 - 0.87 of their
# enclosing circle, 0.9 - 1.3 % of the frame. Shadows are never touched (two overlapping donuts are not a disc
# either, and they are real).
BRIGHT_GUARD = True
BRIGHT_SOLID, BRIGHT_ROUND, BRIGHT_AREA = 0.95, 0.50, 0.03


def bright_guard(D, sig):
    """Zero the map's negative part under every bright patch (above 0.3 sigma, at least 0.05 % of the frame) that is
    not a disc: area / convex hull < BRIGHT_SOLID, or under BRIGHT_ROUND of its enclosing circle, or larger than
    BRIGHT_AREA of the frame. -> (map, number of patches dropped). The positive part (shadows) is returned as it is."""
    h, w = D.shape
    n, lab, st, _ = cv2.connectedComponentsWithStats((-D > 0.3 * sig).astype(np.uint8), 8)
    kill, dropped = np.zeros((h, w), np.uint8), 0
    for i in range(1, n):
        ar = int(st[i, cv2.CC_STAT_AREA])
        if ar < 0.0005 * h * w:
            continue
        cm = (lab == i).astype(np.uint8)
        cs, _ = cv2.findContours(cm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cnt = max(cs, key=cv2.contourArea)
        filled = float(cv2.contourArea(cnt)); hull = float(cv2.contourArea(cv2.convexHull(cnt)))
        (_, _), rad = cv2.minEnclosingCircle(cnt)
        if (ar > BRIGHT_AREA * h * w or filled / (hull + 1e-9) < BRIGHT_SOLID
                or filled / (np.pi * rad * rad + 1e-9) < BRIGHT_ROUND):
            kill |= cm; dropped += 1
    if not dropped:
        return D, 0
    # the whole bright lobe, not only its part above 0.3 sigma: out to 15 px, where the map is negative; soft edge
    grow = (cv2.dilate(kill, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))) > 0) & (D < 0)
    soft = np.clip(cv2.GaussianBlur(grow.astype(np.float32), (0, 0), 3.0) * 1.5, 0.0, 1.0)
    soft = np.maximum(soft, kill.astype(np.float32))
    return np.where(D < 0, D * (1.0 - soft), D).astype(np.float32), dropped


def predict(net, L, width=1152, flips=True, agree=None, flip_agree=None, widths=None):
    """L: linear float32 H x W at full size -> dict(Ls, D, M, sig, med), all at the working size (D in image units).
    agree (default: the AGREE option, off): the map from three working widths, kept where they agree.
    flip_agree (default FLIP_AGREE): see raw_map. widths: "strict" / "sensitive" or the factors themselves
    (default AGREE_WIDTHS)."""
    agree = AGREE if agree is None else agree
    widths = AGREE_WIDTHS if widths is None else (AGREE_SETS[widths] if isinstance(widths, str) else tuple(widths))
    Ls = shrink(L, width)
    med, sig = frame_stats(Ls)
    hw = (Ls.shape[1], Ls.shape[0])
    small = [(Lf,) + tuple(frame_stats(Lf)) for Lf in
             (shrink(L, int(round(Ls.shape[1] * f))) for f in (widths[:-1] if agree else ()))]

    def one(px):                                    # the whole map (flips, widths) with one star knock-down setting
        Lq, mq = pre_open(Ls, med, sig, px)
        D1 = raw_map(net, Lq, mq, sig, flips, flip_agree)
        if agree:
            Ds = [D1]
            for Lf, mf, sf in small:
                Lfq, mfq = pre_open(Lf, mf, sf, px)
                Ds.append(cv2.resize(raw_map(net, Lfq, mfq, sf, flips, flip_agree), hw, interpolation=cv2.INTER_CUBIC))
            D1 = agree_map(Ds)
        return D1

    D = one(PRE_OPEN)
    if PRE_BOTH and PRE_OPEN >= 3:                  # ... and the frame as it is; each pixel takes the stronger map
        D0 = one(0)
        D = np.where(np.abs(D0) > np.abs(D), D0, D).astype(np.float32)
    m = valid_mask(Ls)
    if m is not None:
        D = (D * m).astype(np.float32)
    dropped = 0
    if BRIGHT_GUARD:
        D, dropped = bright_guard(D, sig)
    return dict(Ls=Ls, D=D, M=smooth_bg(Ls), sig=sig, med=med, dropped=dropped)


def luminance(a):
    """H x W x C -> the plain mean of the channels (0.0 = no data only where every channel has none)."""
    return np.ascontiguousarray(np.asarray(a, np.float32).mean(axis=2), np.float32)


def predict_shared(net, a, width=1152, flips=True, agree=None, flip_agree=None, widths=None, notes=None):
    """A colour image H x W x C -> (one prediction per channel, the luminance's prediction), 12-13 (d4).
    Every channel keeps ITS OWN map (as predict() gives it). The map of the mean of the channels is used only to
    find motes a channel missed: the mean has less noise than any channel (Frank's Andromeda: the left mote is
    -2.1 / -3.3 / -4.3 % in R / G / B; d4 sees it in G and B, not in R). For each patch of the luminance map that a
    channel's own map does not cover (under half of it), the patch's SHAPE is fitted to that channel's own pixels
    (least squares, with a plane for the sky under it, stars clipped): channel = plane - k x shape. The patch is
    written into the channel only when k is clearly there (3 standard errors, 0.15 <= k <= 1.5), with that k (at
    most 1.2). So a mote that only one filter has is NOT copied into the others (their k is 0 within the noise),
    and a shared mote gets each channel's own depth (the channels of a neutralised picture differ).
    notes: a list that gets one line per patch filled."""
    C = a.shape[2]
    ps = [predict(net, np.ascontiguousarray(a[..., c], np.float32), width, flips, agree, flip_agree, widths) for c in range(C)]
    pl = predict(net, luminance(a), width, flips, agree, flip_agree, widths)
    DL, sigL = pl["D"], pl["sig"]
    okl = pl["M"] > 5.0 * sigL
    frac = np.where(okl, DL / np.maximum(pl["M"], 1e-12), 0.0).astype(np.float32)
    lab_n, lab = cv2.connectedComponents((np.abs(DL) > 0.15 * sigL).astype(np.uint8), connectivity=8)
    hh, ww = DL.shape
    for k in range(1, lab_n):
        mk = lab == k
        area = int(mk.sum())
        if area < 30 or float(np.abs(DL[mk]).max()) < 0.3 * sigL or not okl[mk].all():
            continue
        req = float(np.sqrt(area / np.pi))
        yy, xx = np.nonzero(mk)
        pad = int(round(1.3 * req + 8))
        y0, y1, x0, x1 = max(0, yy.min() - pad), min(hh, yy.max() + pad + 1), max(0, xx.min() - pad), min(ww, xx.max() + pad + 1)
        sub = mk[y0:y1, x0:x1].astype(np.uint8)
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pad + 1, 2 * pad + 1))
        near = cv2.dilate(sub, ker) > 0
        other = (lab[y0:y1, x0:x1] > 0) & (lab[y0:y1, x0:x1] != k)        # another patch's pixels: not sky for this fit
        use = near & ~other
        gy, gx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        gy = (gy - gy.mean()) / max(pad, 1); gx = (gx - gx.mean()) / max(pad, 1)
        feather = cv2.GaussianBlur(cv2.dilate(sub, np.ones((5, 5), np.uint8)).astype(np.float32), (0, 0), 3.0)
        for c in range(C):
            p = ps[c]
            shape = (frac * p["M"])[y0:y1, x0:x1]                           # the shadow in this channel's units at k = 1
            own = float(np.abs(p["D"][mk]).sum() / max(float(np.abs((frac * p["M"])[mk]).sum()), 1e-20))
            if own >= 0.5:
                if notes is not None and os.environ.get("DUST_SHARED_DEBUG"):
                    notes.append(f"(own map kept) channel {c}: patch at x {100 * (xx.mean() / ww):.0f} %, y {100 * (yy.mean() / hh):.0f} %, "
                                 f"own map covered {100 * own:.0f} %, {area} px")
                continue
            v = p["Ls"][y0:y1, x0:x1]
            sel = use & (v != 0)
            kfit, se = 0.0, np.inf
            for _ in range(4):                                             # clip stars (and anything else that sticks out)
                if int(sel.sum()) < 60:
                    break
                A = np.stack([np.ones(int(sel.sum()), np.float32), gx[sel], gy[sel], -shape[sel]], 1).astype(np.float64)
                co, *_ = np.linalg.lstsq(A, v[sel].astype(np.float64), rcond=None)
                res = v - (co[0] + co[1] * gx + co[2] * gy - co[3] * shape)
                sd = 1.4826 * float(np.median(np.abs(res[sel] - np.median(res[sel])))) + 1e-20
                try:
                    cov = np.linalg.inv(A.T @ A)
                    kfit, se = float(co[3]), float(sd * np.sqrt(cov[3, 3]))
                except np.linalg.LinAlgError:
                    kfit, se = 0.0, np.inf
                    break
                keep = use & (v != 0) & (np.abs(res) < 3.0 * sd)
                if int(keep.sum()) == int(sel.sum()):
                    break
                sel = keep
            if not (kfit >= 3.0 * se and 0.15 <= kfit <= 1.5):
                if notes is not None and os.environ.get("DUST_SHARED_DEBUG"):
                    notes.append(f"(not filled) channel {c}: patch at x {100 * (xx.mean() / ww):.0f} %, y {100 * (yy.mean() / hh):.0f} %, "
                                 f"k {kfit:.2f} +- {se:.2f}, own map covered {100 * own:.0f} %, {area} px")
                continue
            ku = min(kfit, 1.2)
            D = p["D"].copy()
            D[y0:y1, x0:x1] = D[y0:y1, x0:x1] * (1.0 - feather) + ku * shape * feather
            p["D"] = D.astype(np.float32)
            if notes is not None:
                notes.append(f"channel {c}: patch at x {100 * (xx.mean() / ww):.0f} %, y {100 * (yy.mean() / hh):.0f} % filled "
                             f"from the mean of the channels, k {kfit:.2f} +- {se:.2f} (own map covered {100 * own:.0f} %)")
    for p in ps:
        m = valid_mask(p["Ls"])
        if m is not None:
            p["D"] = (p["D"] * m).astype(np.float32)
    return ps, pl


def correct(L, p, mode="divide"):
    """Full-size correction from a working-size prediction -> (corrected, dust flat or None). The dust flat is the
    thing to divide by (1 = clean)."""
    H, W = L.shape
    D, M, sig = p["D"], p["M"], p["sig"]
    if mode == "subtract":
        out = L + cv2.resize(D, (W, H), interpolation=cv2.INTER_CUBIC)
        out[L == 0] = 0
        return out.astype(np.float32), None
    ok = M > 5.0 * sig
    gain = np.clip(np.where(ok, 1.0 + D / np.maximum(M, 1e-12), 1.0), 0.5, 2.0).astype(np.float32)
    g = cv2.resize(gain, (W, H), interpolation=cv2.INTER_CUBIC)
    out = L * g
    if not ok.all():                       # no background to divide by there: add the light back instead
        out = out + cv2.resize(np.where(ok, 0.0, D).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
        out[L == 0] = 0
    return out.astype(np.float32), (1.0 / g).astype(np.float32)


def union_pick(L, o1, o2, m1=None, m2=None):
    """One channel corrected at two working widths -> each pixel takes the stronger correction, the larger
    |log(out / in)|; a pixel with no light (<= 0) keeps the first. 12-17, on full masters: 1152 px alone fixes the
    small dust of Frank's Monkey Head Ha master (7.4 sigma; 2048 px: 0.8) and misses the large faint rings of a
    user's LDN 1622 stack, 2048 px finds three of those rings; the union keeps both, and clean masters stay
    untouched (0.0 - 0.1 sigma). It can only add corrections, so a false patch of either width comes in too.
    -> (result, the map picked the same way or None, share of the pixels taken from the second)."""
    ok = L > 0
    den = np.maximum(L, 1e-12)
    l1 = np.where(ok, np.log(np.maximum(o1, 1e-12) / den), 0.0)
    l2 = np.where(ok, np.log(np.maximum(o2, 1e-12) / den), 0.0)
    pick2 = np.abs(l2) > np.abs(l1)
    out = np.where(pick2, o2, o1).astype(np.float32)
    m = None if m1 is None else np.where(pick2, m2, m1).astype(np.float32)
    return out, m, float(pick2.mean())


# ----------------------------------------------------------------------------- the whole run
@mps_fallback
def run_dust(path, ema, img, opts, use_gpu, progress=lambda i, n: None, cancelled=lambda: False, status=None):
    """AI5 Dust and Donut Remover on an image, channel by channel (predict: shrink to the working width, noise units,
    the net's map averaged over four flips and kept only where all four see the patch, and only where three working
    widths agree when asked, 0.0 = no data masked; correct: divide by the dust flat made from the map, or add the
    map back). path: "ai5:<released model>" or a training checkpoint. opts: (strength, 'divide' | 'subtract', agree,
    working width[, second working width: 0 = none; the whole run again at that width, union_pick]).
    No stretch and no tiling: the net was trained on whole linear masters. The values are kept inside the input's own
    range (or 0 - 1), so a star under a donut cannot push the view into its HDR display.
    status: called as status(key, done, total) when the run starts a step, so a progress window can say what it
    is doing: prepare, dust_find, dust_correct (done, total = which channel of how many), finish. It changes no pixel.
    -> (result like img, the map as a 0 - 1 picture shaped like img: 0.5 = nothing found, +-3 sigma = 0 / 1, info)."""
    def say(key, done=None, total=None):                # what the run is doing now (see ai5_engine.run_model)
        if status is not None:
            try:
                status(key, done, total)
            except Exception:
                pass

    say("prepare")
    from setiastro.saspro.runtime_torch import import_torch
    t0 = time.time()
    strength, mode, agree, width = opts[:4]
    also = int(opts[4]) if len(opts) > 4 and opts[4] else 0
    torch = import_torch(prefer_cuda=bool(use_gpu), prefer_xpu=False, prefer_dml=False, status_cb=print)
    dev = ai5_device(torch, use_gpu)                    # CUDA, Apple's GPU (MPS) or the CPU
    a = np.nan_to_num(np.asarray(img, np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    mono = a.ndim == 2 or a.shape[2] == 1
    chans = [a.reshape(a.shape[0], a.shape[1])] if mono else [a[..., c] for c in range(min(a.shape[2], 3))]
    lo, hi = min(0.0, float(a.min())), max(1.0, float(a.max()))
    linear = float(np.median(a - float(a.min()))) < 0.125
    net, desc = load_net(path, bool(ema), torch, dev)
    # a second working width only when it is another frame: an image no wider than the first is not shrunk at all
    also = also if also and also != int(width) and min(int(width), also) < a.shape[1] else 0
    n_w = 2 if also else 1
    # the three sizes that have to agree are 2/3, 3/4 and the full working width ("sensitive"; the old 1/2 width threw
    # away the faint left mote of Frank's Andromeda, which d4 sees at 2/3 and up). On all 236 masters d4 with this
    # rule marks 8 frames, all of them with real dust.
    kw = dict(agree=bool(agree), widths="sensitive")
    n_dropped = 0

    def at_width(width, k=0):
        """The whole run at one working width -> (results, maps, what it found, patches filled from the mean of the
        channels). k: which of the n_w widths this is, for the progress bar."""
        nonlocal n_dropped
        outs, maps, notes, shared = [], [], [], []
        preds = None
        if len(chans) == 3:
            # colour: each channel keeps its own map; a mote that the mean of the channels shows and a channel
            # missed is fitted to that channel's own pixels (predict_shared)
            if cancelled():
                raise EngineCancelled("Cancelled.")
            say("dust_find")
            preds, _ = predict_shared(net, np.stack([np.ascontiguousarray(L, np.float32) for L in chans], 2),
                                      int(width), notes=shared, **kw)
        for c, L in enumerate(chans):
            if cancelled():
                raise EngineCancelled("Cancelled.")
            L = np.ascontiguousarray(L, np.float32)
            if preds is None:
                say("dust_find", c + 1, len(chans))
            p = preds[c] if preds is not None else predict(net, L, int(width), **kw)
            say("dust_correct", c + 1, len(chans))
            n_dropped = max(n_dropped, int(p.get("dropped", 0)))
            if strength != 1.0:
                p["D"] = (p["D"] * float(strength)).astype(np.float32)
            o, _ = correct(L, p, mode)
            outs.append(np.clip(o, lo, hi).astype(np.float32))
            m = np.clip(0.5 - p["D"] / (6.0 * p["sig"]), 0.0, 1.0).astype(np.float32)
            maps.append(np.clip(cv2.resize(m, (L.shape[1], L.shape[0]), interpolation=cv2.INTER_CUBIC), 0.0, 1.0))
            # what it found, in plain words: the dust flat's deepest and brightest spot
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
        mps_empty_cache(torch, dev)
    say("finish")
    if mono:
        out, dmap = outs[0].reshape(a.shape), maps[0].reshape(a.shape)
    else:
        out, dmap = np.stack(outs, -1), np.stack(maps, -1)
        if a.shape[2] > 3:                               # (never seen: a 4th channel passes through)
            out = np.concatenate([out, a[..., 3:]], 2)
    def found_text(ns):
        return ns[0] if len(ns) == 1 else "; ".join(f"{n}: {t}" for n, t in zip("RGB", ns))

    found = found_text(notes)
    if notes2 is not None:
        found = (f"at {int(width)} px: {found} | at {also} px: {found_text(notes2)} | "
                 f"{100 * wide_share:.2f} % of the pixels took the {also} px correction")
    info = (f"{desc}, {mode}, strength {strength:g}, working width "
            f"{int(width)} px" + (f" and {also} px (each pixel takes the stronger correction)" if also else "")
            + (", three sizes agree" if agree else "") + f", {dev.type.upper()}, "
            f"{time.time() - t0:.0f} s. Found: {found}."
            + (f" Filled from the mean of the channels: {len(shared)} patch(es)." if shared else "")
            + (f" Left alone: {n_dropped} bright patch(es) that are not discs (vignetting on an uncalibrated frame?)."
               if n_dropped else "")
            + ("" if linear else " This image looks stretched: the net was trained on linear data."))
    return out.astype(np.float32), dmap.astype(np.float32), info
