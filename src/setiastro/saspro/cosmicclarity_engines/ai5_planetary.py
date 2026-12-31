# src/setiastro/saspro/cosmicclarity_engines/ai5_planetary.py
# SetiAstro Suite Pro -- Cosmic Clarity 5: Planetary Sharpening.
#
# Copyright (c) 2026 Franklin Marek / SetiAstro
"""
AI5 Planetary Sharpening: its own network (Sharpen's AI5Net, trained on the Sun, the Moon and the planets under blur
of many kinds, no stars) for stacks of the Sun, the Moon and the planets.

  * No stretch. The level is only scaled, and only when the stack's 99.9th percentile is outside 0.2 - 1.0 (a gain,
    never an offset: g * 0 = 0, the sky stays black); the result is scaled back.
  * 768 px tiles, 128 px overlap, cosine feather, TLC 256; a mono image goes in as three equal channels.
  * blur: "auto" = the net's second head estimates the blur size (FWHM px, one number for the whole image, x 1.1);
    a number = the net is told that many px; "blind" = told nothing. Trained with "remove this much blur, never more
    than there is", so a size that is too large is safe.
  * amount: how much of that blur the net is told to take out (_pl_amount), so a lower amount is a weaker
    deconvolution by the net itself. Until 2026-12-31 it was a blend of input and result, which leaves the blur's
    own glow around limbs and craters. Only a model without a blur control, or a blind run, still blends.

  run_planetary(model, ema, img, blur, amount, use_gpu, ...) -> (result like img in 0 - 1, None, info)

The same steps as the AI5 Debug window's run_planetary (ai5_debug_dialog), which is what Frank judges models with.

numpy at import; torch and the engines only when something runs.
"""

from __future__ import annotations

import math
import time

import numpy as np

from setiastro.saspro.cosmicclarity_engines._backend_guard import (EngineCancelled, ai5_device, mps_empty_cache,
                                                                    mps_fallback, mps_verify)
from setiastro.saspro.runtime_torch import np_to_torch, torch_to_np

PL_MODEL = "deep_planetary_AI5.pth"                  # the released model (ai5_license)
PL_TILE, PL_OVERLAP = 768, 128                       # the tiles it was judged with (pl_apply.py)
PL_AUTO_MARGIN = 1.1                                 # Auto tells the net a little more blur than it estimated: too
#                                                      much is capped by training at what is there, too little
#                                                      leaves blur
PL_BLIND = (0.0, 1.0, 0.0)                           # the controls of a pair the net was told nothing about
PL_EST_SIZE, PL_EST_MOST = 384, 16                   # the blur estimate's tiles: size, how many at most
PL_AMOUNT_LO, PL_AMOUNT_FADE = 0.4, 0.2              # see _pl_amount


def _pl_window(n, over):
    w = np.ones(n, np.float32)
    if over > 0:
        r = 0.5 - 0.5 * np.cos(np.pi * (np.arange(over, dtype=np.float32) + 0.5) / over)
        w[:over], w[-over:] = r, r[::-1]
    return w


def _pl_blur_code(fwhm, div=4.0):
    return float(min(max(math.log2(max(float(fwhm), 1e-3)) / div, -0.25), 1.35))


def _pl_amount(amount):
    """The Amount (0 - 1) -> (the share of the blur size the net is told, the weight of its result).
    The net was trained to take out a told part of the blur, down to a quarter of it. Measured on six real stacks of
    the Sun, the Moon and Saturn: told less than about 0.4 of the size it hardly sharpens and can soften a little, so
    the share runs from 0.4 to 1, which makes the detail grow evenly with the Amount. Below 0.2 the result also fades
    into the image, so 0 = the image unchanged. 1 = the full result."""
    a = min(max(float(amount), 0.0), 1.0)
    return (1.0 if a >= 1.0 else PL_AMOUNT_LO + (1.0 - PL_AMOUNT_LO) * a), min(1.0, a / PL_AMOUNT_FADE)


def _pl_meta(net):
    """The model's control scheme: (has a blur control, code divisor, control gain). A training checkpoint and a
    released model carry it (ai5_engine.load_net -> net.pl_meta); an ONNX twin in its metadata (ai5_onnx)."""
    m = getattr(net, "pl_meta", None) or {}
    return bool(m.get("blur_ctrl")), float(m.get("code_div", 4.0)), float(m.get("ctrl_gain", 1.0))


def _pl_estimate_blur(torch, net, xp, dev, code_div, amp_of, size=PL_EST_SIZE, most=PL_EST_MOST):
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
        t = np_to_torch(np.ascontiguousarray(xp[y:y + th, x:x + tw].transpose(2, 0, 1)), torch=torch)[None].to(dev)
        with torch.no_grad(), amp_of():
            _, st = net(t, ctrl)
        st = st.float()
        mu, w = st[0, 0], torch.exp(-st[0, 1].clamp(-9.0, 3.0))
        num += float((mu * w).sum())
        den += float(w.sum())
    return 2.0 ** (code_div * num / max(den, 1e-9))


@mps_fallback
def run_planetary(path, ema, img, blur, amount, use_gpu, progress=lambda i, n: None, cancelled=lambda: False,
                  status=None):
    """AI5 Planetary Sharpening on an image. path: "ai5:<released model>" or a training checkpoint.
    blur: "auto" | "blind" | a FWHM in px; amount: 0 - 1 (how much of the blur the net takes out; _pl_amount).
    status: called as status(key, done, total) when the run starts a step, so a progress window can say what it is
    doing: prepare, estimate (the blur size, Auto only), planetary (the tiles), finish. It changes no pixel.
    -> (result like img in 0 - 1, None, info)."""
    def say(key, done=None, total=None):                # what the run is doing now (see ai5_engine.run_model)
        if status is not None:
            try:
                status(key, done, total)
            except Exception:
                pass

    def step(key):                                      # ... at a point where the run can also be stopped
        if cancelled():
            raise EngineCancelled()
        say(key)

    say("prepare")
    from setiastro.saspro.runtime_torch import import_torch
    from setiastro.saspro.cosmicclarity_engines import ai5_engine as E          # here, not at import: it imports this module
    t0 = time.time()
    torch = import_torch(prefer_cuda=bool(use_gpu), prefer_xpu=False, prefer_dml=False, status_cb=print)
    dev = ai5_device(torch, use_gpu)                    # CUDA, Apple's GPU (MPS) or the CPU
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
    net, desc = E.load_net_for("sharpen", path, ema, torch, dev, use_gpu, max(th, tw))
    has_ctrl, code_div, ctrl_gain = _pl_meta(net)
    amp_of = lambda: E._amp(torch, dev)                 # noqa: E731  (bfloat16 on a CUDA card that has it)
    acc = np.zeros((Hp, Wp, 3), np.float32)
    wsum = np.zeros((Hp, Wp, 1), np.float32)
    n, k = len(ys) * len(xs), 0
    try:
        ctrl, used = torch.tensor([PL_BLIND], device=dev), "blind (told nothing)"
        mix = float(amount)                             # a blind run has no strength control: blend
        if has_ctrl and blur != "blind":
            if blur is None or blur == "auto":
                step("estimate")
                est = _pl_estimate_blur(torch, net, xp, dev, code_div, amp_of)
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
            used = "blind (this model has no blur control)"
        step("planetary")
        for y in ys:
            for x0 in xs:
                if cancelled():
                    raise EngineCancelled()
                t = np_to_torch(np.ascontiguousarray(xp[y:y + th, x0:x0 + tw].transpose(2, 0, 1)), torch=torch)[None].to(dev)
                if k == 0 and dev.type == "mps":        # once per session: this tile's corner on the CPU too
                    mps_verify(torch, net, (t[..., :256, :256], ctrl), ("planetary", str(path)))
                with torch.no_grad(), amp_of():
                    o, _ = net(t, ctrl)
                # H, W, C laid out on the device, not after the copy (ai5_engine's tile loop)
                acc[y:y + th, x0:x0 + tw] += torch_to_np(o.float()[0].permute(1, 2, 0).contiguous()) * w2
                wsum[y:y + th, x0:x0 + tw] += w2
                k += 1
                progress(k, n)
    finally:
        ran = E._ran_on((net,), dev)                   # after the run: DirectML may have given way to the CPU
        del net
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        mps_empty_cache(torch, dev)
    say("finish")
    out = np.clip((acc / np.maximum(wsum, 1e-6))[pad:pad + H, pad:pad + W] / np.float32(gain), 0.0, None)
    del acc, wsum
    if mix != 1.0:
        out = x3 + np.float32(mix) * (out - x3)
    out = np.clip(out.mean(-1) if mono else out, 0.0, 1.0).astype(np.float32)
    out = np.ascontiguousarray(out.reshape(a.shape) if mono else out)
    info = (f"{desc}, {used}, amount {float(amount):g}"
            + (f", level x{gain:.3g} for the net" if gain != 1.0 else "")
            + f", no stretch, {ran}, {n} tile{'' if n == 1 else 's'} of {min(th, tw)} px, {time.time() - t0:.0f} s")
    return out, None, info
