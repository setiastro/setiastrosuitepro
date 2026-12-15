# src/setiastro/saspro/cosmicclarity_engines/ai5_superres.py
# SetiAstro Suite Pro -- Cosmic Clarity 5: Super Resolution.
#
# Copyright (c) 2026 Franklin Marek / SetiAstro
"""
AI5 Super Resolution: the image is enlarged 2x, 3x or 4x with bicubic interpolation and one network then undoes
what the enlargement left (soft stars, the dark notch round bright ones, the block pattern). ONE net for the three
scales (the scale is its control input) and for all three channels at once; AI4 has a net per scale and runs a
channel at a time.

Trained as Frank trained AI4's (bin a master, enlarge it, learn the difference to the master), with noise-free
truth. So the net does NOT invent detail: it is at its best on undersampled data, where the stars are narrower than
the pixels can show. The fine grain of a natively sampled image is not in the small image either and no net can
recover it; it can be ADDED (grain > 0: new random noise at the scales the enlargement left empty, as strong and as
soft as the small image's own noise says a native image's would be).

  run_superres(model, ema, img, scale, use_gpu, ..., grain=0.0)
      -> (result, scale x larger than img and shaped like it, None, info)

The stretch, the no-data rule and the equal channel backgrounds are the Sharpen engine's (ai5_engine). 0.0 = no-data
stays 0.0 (the mask enlarged by pixel copy).

numpy at import; torch, OpenCV and the engines only when something runs.
"""

from __future__ import annotations

import time

import numpy as np

from setiastro.saspro.cosmicclarity_engines._backend_guard import (EngineCancelled, ai5_device, mps_empty_cache,
                                                                    mps_fallback, mps_verify)
from setiastro.saspro.runtime_torch import np_to_torch, torch_to_np

SR_MODEL = "deep_superres_AI5.pth"                   # the released model (ai5_license)
SR_SCALES = (2, 3, 4)                                # the one-hot order the net was trained with
# Super Resolution tiles must start on the enlarged image's own s x s pixel blocks AND on the net's 16 px grid: the
# net undoes the enlargement block by block, and a tile that starts off that grid (the engines' 5 px border, an odd
# shift) gets the pattern doubled instead of removed (Frank 12-14: "the stars in ai5 look much blockier than ai4";
# measured: steps across block edges / inside blocks on stars 0.50 with the 5 px border, 1.0-1.15 aligned, truth 1.00).
# 48 = 16 x 3 is a multiple of 2, 3, 4 and 16; the tile step 512 - 80 = 432 = 9 x 48 as well.
SR_PAD, SR_OVERLAP = 48, 80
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


@mps_fallback
def run_superres(path, ema, img, scale, use_gpu, progress=lambda i, n: None, cancelled=lambda: False, grain=0.0,
                 status=None):
    """AI5 Super Resolution on an image. path: "ai5:<released model>" or a training checkpoint. The image as the
    Sharpen engine stretches it (no-data filled, equal channel backgrounds on linear colour, each median -> 0.25), bicubic x scale
    (cv2.INTER_CUBIC = the trainer's degrade), then the net with the scale as its control; un-stretched the same
    way. ONE net for 2x / 3x / 4x and all three channels at once (AI4: a net per scale, a channel at a time).
    The engines' tiling on the enlarged image. 0.0 = no-data stays 0.0 (the mask enlarged by pixel copy).
    grain > 0: _sr_grain adds that share of a native image's fine grain (NEW random noise, not recovered).
    status: called as status(key, done, total) when the run starts a step, so a progress window can say what it
    is doing: prepare, enlarge, superres (the tiles), stitch, unstretch, grain, finish. It changes no pixel.
    -> (result, scale x larger than img and shaped like it, None, info)."""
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
    import cv2
    from setiastro.saspro.runtime_torch import import_torch
    from setiastro.saspro.cosmicclarity_engines import ai5_engine as E          # here, not at import: it imports this module
    from setiastro.saspro.cosmicclarity_engines import sharpen_engine as se
    from setiastro.saspro.cosmicclarity_engines.darkstar_engine import (add_border, remove_border,
                                                                         split_image_into_chunks_with_overlap,
                                                                         stitch_chunks_soft_blend)
    scale = int(scale)
    if scale not in SR_SCALES:
        raise ValueError(f"scale must be one of {SR_SCALES}")
    t0 = time.time()
    torch = import_torch(prefer_cuda=bool(use_gpu), prefer_xpu=False, prefer_dml=False, status_cb=print)
    dev = ai5_device(torch, use_gpu)                    # CUDA, Apple's GPU (MPS) or the CPU
    a = np.asarray(img, np.float32)
    mono = a.ndim == 2 or a.shape[2] == 1
    x = np.repeat(a.reshape(a.shape[0], a.shape[1], 1), 3, 2) if mono else np.ascontiguousarray(a[..., :3])
    x = np.clip(x, 0.0, 1.0)
    x, nodata = E._fill_nodata(x)                         # 0.0 = no-data stays out of the stretch
    linear = float(np.median(x - float(np.min(x)))) < 0.08          # the Sharpen engine's test
    xs, eq = x, None
    if linear and not mono:
        xs, eq = E._eq_backgrounds(x)
    if linear:
        s, mn, meds, used = se.stretch_image_unlinked_rgb(xs, 0.25)
    else:
        s = x
    s = np.ascontiguousarray(s, np.float32)
    H, W = s.shape[:2]
    step("enlarge")
    up = cv2.resize(s, (W * scale, H * scale), interpolation=cv2.INTER_CUBIC)       # not clipped, as in training
    del s, xs
    step("superres")
    net, desc = E.load_net_for("sharpen", path, ema, torch, dev, use_gpu, E.CHUNK)   # an AI5Net with three controls
    ran = E._ran_on((net,), dev)
    try:
        c = torch.zeros(1, len(SR_SCALES), dtype=torch.float32, device=dev)
        c[0, SR_SCALES.index(scale)] = 1.0
        b = add_border(up, SR_PAD)                      # on the s x s block grid and the net's 16 px grid
        del up
        chunks = split_image_into_chunks_with_overlap(b, E.CHUNK, SR_OVERLAP)
        outs = []
        ort_T = E._onnx_tile(net)                       # an ONNX twin: one tile size only, see E._onnx_window
        for k, (tile, i, j) in enumerate(chunks):
            if cancelled():
                raise EngineCancelled()
            th, tw = tile.shape[:2]
            src, oy, ox = E._onnx_window(b, i, j, th, tw, ort_T) if ort_T else (tile, 0, 0)
            tp, h, w = E._pad16(src)
            t = np_to_torch(tp.transpose(2, 0, 1), torch=torch)[None].to(dev)         # DLPack: see runtime_torch
            amp = E._amp(torch, dev)
            if k == 0 and dev.type == "mps":            # once per session: this tile's corner on the CPU too
                mps_verify(torch, net, (t[..., :256, :256], c), ("superres", str(path)))
            with torch.no_grad(), amp:
                y, _ = net(t, c)
            # H, W, C laid out on the device, not after the copy (ai5_engine's tile loop: on the CPU that
            # re-layout wakes torch's thread pool at every tile and its threads then spin; the same values)
            outs.append((torch_to_np(y.float().clamp(0.0, 1.0)[0].permute(1, 2, 0).contiguous())[:h, :w][oy:oy + th,
                                                                                                          ox:ox + tw],
                         i, j))
            progress(k + 1, len(chunks))
        step("stitch")
        out = remove_border(stitch_chunks_soft_blend(outs, b.shape, chunk_size=E.CHUNK, overlap=SR_OVERLAP,
                                                     border_size=E.BORDER), SR_PAD)    # here the tile-edge trim
        del outs, b
    finally:
        ran = E._ran_on((net,), dev)                   # after the run: DirectML may have given way to the CPU
        del net
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        mps_empty_cache(torch, dev)
    if linear:
        step("unstretch")
        out = se.unstretch_image_unlinked_rgb(out, meds, mn, False, used_meds=used, target_median=0.25)
    out = np.clip(out, 0.0, 1.0)
    if eq is not None:                                  # back to the image's own backgrounds, exactly
        out = np.clip(1.0 - (1.0 - out) / eq, 0.0, 1.0)
    out = out.astype(np.float32)
    if grain and float(grain) > 0:
        step("grain")
        valid = None if nodata is None else ~nodata
        if mono:                                        # one grain for the three equal channels
            out = np.repeat(_sr_grain(out[..., :1], x[..., :1], scale, float(grain), valid), 3, 2)
        else:
            out = _sr_grain(out, x, scale, float(grain), valid)
    say("finish")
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
            + f", {ran}, "
            f"{len(chunks)} tiles, {time.time() - t0:.0f} s"
            + (f", {int(nodata.sum())} no-data pixels (0.0) kept out of the stretch" if nodata is not None else ""))
    return out, None, info
