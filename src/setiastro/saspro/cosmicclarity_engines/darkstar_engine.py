from __future__ import annotations

from dataclasses import dataclass, replace as _dc_replace
from typing import Any, Callable, Optional

import os
from concurrent.futures import ThreadPoolExecutor
import numpy as np

from setiastro.saspro.cosmicclarity_engines._backend_guard import (
    DeviceLostError,
    EngineCancelled,
    safe_exception_str,
    forward_finite as _forward_finite,
    is_device_lost_error as _is_device_lost_error,
    is_backend_unusable_error as _is_backend_unusable_error,
    is_recoverable_batch_error as _is_recoverable_batch_error,
    iter_batch_sizes as _iter_batch_sizes,
    device_type as _device_type,
    dml_disabled as _dml_disabled,
    disable_dml as _disable_dml,
    cap_chunk_size_for_device as _cap_chunk_size_for_device,
    tick as _tick,
    evict_models as _evict_models,
)   

# Keep these imports because your runtime torch loader is still the right way
# to get CUDA / DirectML / MPS / CPU fallback behavior.
from setiastro.saspro.runtime_torch import _user_runtime_dir, _venv_paths, _check_cuda_in_venv
from setiastro.saspro.cosmicclarity_engines._fastops import (
    channel_medians, clip01, fill_batch, for_rows, median_above_min, pad_constant,
)
from setiastro.saspro.cosmicclarity_engines._stretch_guard import keeps_nodata
from setiastro.saspro.cosmicclarity_engines._gpu_thread import gpu_thread_entry
from setiastro.saspro.cosmicclarity_engines._tlc import apply_tlc, TLC_WINDOW
from setiastro.saspro.runtime_torch import np_to_torch, torch_to_np, mps_is_usable
from setiastro.saspro.resources import get_resources

ProgressCB = Callable[[int, int, str], None]  # (done, total, stage)


# -----------------------------------------------------------------------------
# Resolve model path
# -----------------------------------------------------------------------------

def _resolve_darkstar_model_paths() -> tuple[str, str, str, str]:
    """
    Resolve packaged Dark Star model paths from SAS resources.
    Returns:
        (mono_pth, mono_onnx, color_pth, color_onnx)
    """
    res = get_resources()
    mono_pth   = str(res.CC_DARKSTAR_MONO_PTH)
    mono_onnx  = str(res.CC_DARKSTAR_MONO_ONNX)
    color_pth  = str(res.CC_DARKSTAR_COLOR_PTH)
    color_onnx = str(res.CC_DARKSTAR_COLOR_ONNX)
    return mono_pth, mono_onnx, color_pth, color_onnx


# -----------------------------------------------------------------------------
# Torch import helper
# -----------------------------------------------------------------------------

def _get_torch(*, prefer_cuda: bool, prefer_dml: bool, status_cb=print):
    from setiastro.saspro.runtime_torch import import_torch
    return import_torch(
        prefer_cuda=prefer_cuda,
        prefer_xpu=False,
        prefer_dml=prefer_dml,
        status_cb=status_cb,
    )


def _nullcontext():
    from contextlib import nullcontext
    return nullcontext()


def _autocast_context(torch, device) -> Any:
    """
    Use autocast only where it is reasonably safe/useful.
    Keep your existing CUDA >= 8.0 behavior.
    """
    try:
        if hasattr(device, "type") and device.type == "cuda":
            major, minor = torch.cuda.get_device_capability()
            cap = float(f"{major}.{minor}")
            if cap >= 8.0:
                if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
                    return torch.amp.autocast(device_type="cuda")
                return torch.cuda.amp.autocast()

        elif hasattr(device, "type") and device.type == "mps":
            if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
                return torch.amp.autocast(device_type="mps")

    except Exception:
        pass

    return _nullcontext()


# -----------------------------------------------------------------------------
# NAFNet model
# -----------------------------------------------------------------------------

def _build_darkstar_nafnet_model(torch):
    import torch.nn as nn
    import torch.nn.functional as F

    class LayerNorm2d(nn.Module):
        def __init__(self, channels: int, eps: float = 1e-6):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(1, channels, 1, 1))
            self.bias = nn.Parameter(torch.zeros(1, channels, 1, 1))
            self.eps = eps

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            mean = x.mean(dim=1, keepdim=True)
            var = (x - mean).pow(2).mean(dim=1, keepdim=True)
            x = (x - mean) / torch.sqrt(var + self.eps)
            return x * self.weight + self.bias

    class SimpleGate(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x1, x2 = x.chunk(2, dim=1)
            return x1 * x2

    class GlobalAvgPool2d(nn.Module):
        """Drop-in for nn.AdaptiveAvgPool2d(1). Numerically identical, but avoids
        the adaptive-pool op, a long-standing torch-directml weak spot.
        Parameterless, so state_dict keys are unchanged (sca.1.weight/bias)."""
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x.mean(dim=(2, 3), keepdim=True)

    class NAFBlock(nn.Module):
        def __init__(self, channels: int):
            super().__init__()
            self.norm1 = LayerNorm2d(channels)

            self.conv1 = nn.Conv2d(channels, channels * 2, kernel_size=1, bias=True)
            self.dwconv = nn.Conv2d(
                channels * 2,
                channels * 2,
                kernel_size=3,
                stride=1,
                padding=1,
                groups=channels * 2,
                bias=True,
            )
            self.sg = SimpleGate()
            self.sca = nn.Sequential(
                GlobalAvgPool2d(),
                nn.Conv2d(channels, channels, kernel_size=1, bias=True),
            )
            self.conv2 = nn.Conv2d(channels, channels, kernel_size=1, bias=True)

            self.norm2 = LayerNorm2d(channels)
            self.ffn1 = nn.Conv2d(channels, channels * 2, kernel_size=1, bias=True)
            self.ffn2 = nn.Conv2d(channels, channels, kernel_size=1, bias=True)

            self.beta = nn.Parameter(torch.zeros(1, channels, 1, 1))
            self.gamma = nn.Parameter(torch.zeros(1, channels, 1, 1))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            y = self.norm1(x)
            y = self.conv1(y)
            y = self.dwconv(y)
            y = self.sg(y)
            y = y * self.sca(y)
            y = self.conv2(y)
            x = x + y * self.beta

            y = self.norm2(x)
            y = self.ffn1(y)
            y = self.sg(y)
            y = self.ffn2(y)
            x = x + y * self.gamma
            return x

    class DarkStarNAFNet(nn.Module):
        def __init__(
            self,
            in_ch: int = 3,
            out_ch: int = 3,
            width: int = 32,
            enc_blk_nums=(2, 4, 6, 8),
            dec_blk_nums=(2, 2, 2, 2),
            middle_blk_num: int = 4,
        ):
            super().__init__()

            self.in_ch = in_ch
            self.out_ch = out_ch
            self.width = width
            self.enc_blk_nums = tuple(enc_blk_nums)
            self.dec_blk_nums = tuple(dec_blk_nums)
            self.middle_blk_num = int(middle_blk_num)

            self.intro = nn.Conv2d(in_ch, width, kernel_size=3, padding=1, bias=True)
            self.ending = nn.Conv2d(width, out_ch, kernel_size=3, padding=1, bias=True)

            self.encoders = nn.ModuleList()
            self.downs = nn.ModuleList()
            self.decoders = nn.ModuleList()
            self.ups = nn.ModuleList()

            ch = width
            for num in enc_blk_nums:
                self.encoders.append(nn.Sequential(*[NAFBlock(ch) for _ in range(num)]))
                self.downs.append(nn.Conv2d(ch, ch * 2, kernel_size=2, stride=2, bias=True))
                ch *= 2

            self.middle = nn.Sequential(*[NAFBlock(ch) for _ in range(middle_blk_num)])

            for num in dec_blk_nums:
                self.ups.append(
                    nn.Sequential(
                        nn.Conv2d(ch, ch * 2, kernel_size=1, bias=True),
                        nn.PixelShuffle(2),
                    )
                )
                ch //= 2
                self.decoders.append(nn.Sequential(*[NAFBlock(ch) for _ in range(num)]))

            self.padder_size = 2 ** len(enc_blk_nums)

        def check_image_size(self, x: torch.Tensor):
            _, _, h, w = x.size()
            mod_pad_h = (self.padder_size - h % self.padder_size) % self.padder_size
            mod_pad_w = (self.padder_size - w % self.padder_size) % self.padder_size
            if mod_pad_h != 0 or mod_pad_w != 0:
                x = F.pad(x, (0, mod_pad_w, 0, mod_pad_h))
            return x, mod_pad_h, mod_pad_w

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            inp = x
            x, mod_pad_h, mod_pad_w = self.check_image_size(x)

            x = self.intro(x)

            encs = []
            for encoder, down in zip(self.encoders, self.downs):
                x = encoder(x)
                encs.append(x)
                x = down(x)

            x = self.middle(x)

            for decoder, up, enc_skip in zip(self.decoders, self.ups, encs[::-1]):
                x = up(x)
                x = x + enc_skip
                x = decoder(x)

            x = self.ending(x)

            if mod_pad_h != 0 or mod_pad_w != 0:
                x = x[:, :, :x.shape[2] - mod_pad_h if mod_pad_h > 0 else x.shape[2],
                          :x.shape[3] - mod_pad_w if mod_pad_w > 0 else x.shape[3]]

            if inp.shape[2:] == x.shape[2:]:
                x = x + inp

            return torch.clamp(x, 0.0, 1.0)

    return DarkStarNAFNet

def _extract_state_dict(ckpt):
    """
    Robustly find the actual state dict in a checkpoint.
    """
    if not isinstance(ckpt, dict):
        return ckpt

    preferred_keys = [
        "state_dict",
        "model_state_dict",
        "model_state",
        "model",
        "net",
        "network",
        "params",
        "params_ema",
    ]
    for k in preferred_keys:
        if k in ckpt and isinstance(ckpt[k], dict):
            return ckpt[k]

    # If it already looks like a raw state dict, use it.
    if ckpt and all(isinstance(k, str) for k in ckpt.keys()):
        return ckpt

    return ckpt


def _strip_common_prefixes(state_dict: dict):
    """
    Remove wrappers such as 'module.' or '_orig_mod.' if present.
    """
    if not isinstance(state_dict, dict):
        return state_dict

    prefixes = ("module.", "_orig_mod.")
    out = {}
    for k, v in state_dict.items():
        nk = k
        changed = True
        while changed:
            changed = False
            for p in prefixes:
                if nk.startswith(p):
                    nk = nk[len(p):]
                    changed = True
        out[nk] = v
    return out


# -----------------------------------------------------------------------------
# Stretch / unstretch / borders
# -----------------------------------------------------------------------------

def add_border(image: np.ndarray, border_size: int = 5) -> np.ndarray:
    if image.ndim == 2:
        med = float(np.median(image))
        return np.pad(
            image,
            ((border_size, border_size), (border_size, border_size)),
            mode="constant",
            constant_values=med,
        )
    if image.ndim == 3 and image.shape[2] == 3:
        # Same values as np.median(axis=(0, 1)) + a padded copy per channel +
        # np.stack, in a quarter of the time (_fastops).
        meds = channel_medians(image).astype(np.float32)
        return pad_constant(image, border_size, [float(m) for m in meds])
    raise ValueError("add_border expects 2D or HxWx3")


def remove_border(image: np.ndarray, border_size: int = 5) -> np.ndarray:
    if image.ndim == 2:
        return image[border_size:-border_size, border_size:-border_size]
    return image[border_size:-border_size, border_size:-border_size, :]


def stretch_image_mono(img: np.ndarray, target_median: float = 0.25):
    x = img.astype(np.float32, copy=True)
    orig_min = float(np.min(x))
    x = x - orig_min
    orig_med = float(np.median(x))

    if orig_med != 0:
        x = ((orig_med - 1.0) * target_median * x) / (
            orig_med * (target_median + x - 1.0) - target_median * x
        )

    x = np.clip(x, 0, 1)
    return x.astype(np.float32, copy=False), np.float32(orig_min), np.float32(orig_med)


def unstretch_image_mono(img: np.ndarray, orig_med, orig_min, exact: bool = True,
                         target_median: float = 0.25):
    # exact: invert the curve stretch_image_mono applied (its target median), not
    # one refitted to this image's own median. See DarkStarParams.exact_unstretch.
    x = img.astype(np.float32, copy=True)
    m_now = float(target_median) if exact else float(np.median(x))
    m0 = float(orig_med)

    if m_now != 0 and m0 != 0:
        x = ((m_now - 1.0) * m0 * x) / (m_now * (m0 + x - 1.0) - m0 * x)

    x = x + float(orig_min)
    return np.clip(x, 0, 1).astype(np.float32, copy=False)


def stretch_image_unlinked_rgb(img_rgb: np.ndarray, target_median: float = 0.25):
    # Over one copy, in bands of rows: no other whole-frame array is made.
    x = img_rgb.astype(np.float32, copy=True)
    orig_min = x.reshape(-1, 3).min(axis=0)
    x -= orig_min.reshape(1, 1, 3)
    orig_meds = channel_medians(x).astype(np.float32)

    def band(sl):
        b = x[sl]
        for c in range(3):
            m = float(orig_meds[c])
            if m != 0:
                b[..., c] = ((m - 1) * target_median * b[..., c]) / (
                    m * (target_median + b[..., c] - 1) - target_median * b[..., c]
                )
        np.clip(b, 0, 1, out=b)
    for_rows(band, x.shape[0])
    return x, orig_min.astype(np.float32), orig_meds.astype(np.float32)


def unstretch_image_unlinked_rgb(img_rgb: np.ndarray, orig_meds, orig_min, exact: bool = True,
                                 target_median: float = 0.25, inplace: bool = False):
    # inplace: over img_rgb itself (a float32 array the caller gives up), not a copy.
    x = img_rgb.astype(np.float32, copy=not inplace)
    # Each channel's median is read before that channel is rewritten and the
    # channels are independent, so taking all three up front changes nothing.
    # exact: invert the curve stretch_image_unlinked_rgb applied (its target
    # median) instead. See DarkStarParams.exact_unstretch.
    meds_now = (float(target_median),) * 3 if exact else channel_medians(x)

    def band(sl):
        b = x[sl]
        for c in range(3):
            m_now = float(meds_now[c])
            m0 = float(orig_meds[c])
            if m_now != 0 and m0 != 0:
                b[..., c] = ((m_now - 1) * m0 * b[..., c]) / (
                    m_now * (m0 + b[..., c] - 1) - m0 * b[..., c]
                )
        b += orig_min.reshape(1, 1, 3)
        np.clip(b, 0, 1, out=b)
    for_rows(band, x.shape[0])
    return x

# -----------------------------------------------------------------------------
# Luma helpers
# -----------------------------------------------------------------------------

_LUMA_REC709 = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)

def _compute_luminance_rec709(img_rgb: np.ndarray) -> np.ndarray:
    img_rgb = np.asarray(img_rgb, np.float32)
    out = np.empty(img_rgb.shape[:-1], np.float32)

    def band(sl):
        b = img_rgb[sl]
        np.clip(
            b[..., 0] * _LUMA_REC709[0]
            + b[..., 1] * _LUMA_REC709[1]
            + b[..., 2] * _LUMA_REC709[2],
            0.0,
            1.0,
            out=out[sl],
        )
    for_rows(band, img_rgb.shape[0])
    return out

def _recombine_luminance_linear_scale(
    target_rgb: np.ndarray,
    new_luma: np.ndarray,
    eps: float = 1e-6,
    inplace: bool = False,
) -> np.ndarray:
    """inplace: write over target_rgb (a float32 array the caller gives up)."""
    target_rgb = np.asarray(target_rgb, np.float32)
    new_luma = np.asarray(new_luma, np.float32)
    out = target_rgb if inplace else np.empty(target_rgb.shape, np.float32)

    Y = _compute_luminance_rec709(target_rgb)

    def band(sl):
        scale = new_luma[sl] / np.maximum(Y[sl], eps)
        np.clip(target_rgb[sl] * scale[..., None], 0.0, 1.0, out=out[sl])
    for_rows(band, target_rgb.shape[0])
    return out

# -----------------------------------------------------------------------------
# Chunking / stitching
# -----------------------------------------------------------------------------

def split_image_into_chunks_with_overlap(image: np.ndarray, chunk_size: int, overlap: int):
    H, W = image.shape[:2]
    step = max(1, chunk_size - overlap)
    out = []
    for i in range(0, H, step):
        for j in range(0, W, step):
            ei = min(i + chunk_size, H)
            ej = min(j + chunk_size, W)
            out.append((image[i:ei, j:ej], i, j))
    return out


def _chunk_count(h: int, w: int, chunk_size: int, overlap: int, border_size: int = 5) -> int:
    """len(split_image_into_chunks_with_overlap(add_border(img, border_size), ...))
    for an h x w image, without building either. Only the progress total needs
    it, and building it cost a full-frame pad and median per call."""
    step = max(1, chunk_size - overlap)
    return (len(range(0, h + 2 * border_size, step))
            * len(range(0, w + 2 * border_size, step)))


def _blend_weights(chunk_size: int, overlap: int):
    if overlap <= 0:
        return np.ones((chunk_size, chunk_size), dtype=np.float32)

    ramp = np.linspace(0, 1, overlap, dtype=np.float32)
    flat = np.ones(max(chunk_size - 2 * overlap, 1), dtype=np.float32)
    v = np.concatenate([ramp, flat, ramp[::-1]])
    w = np.outer(v, v).astype(np.float32)
    return w


def _edge_fade_1d(length: int, lo: bool, hi: bool, n: int) -> np.ndarray:
    """Tile weights along one axis for edge_fade: rising from ~0 at a kept edge that has a neighbour tile over the
    n pixels both tiles keep, flat 1 where the image itself ends."""
    w = np.ones(int(length), np.float32)
    k = (np.arange(int(length), dtype=np.float32) + 0.5) / float(max(1, n))
    if lo:
        w = np.minimum(w, k)
    if hi:
        w = np.minimum(w, k[::-1])
    return w


_STITCH_THREADS = 16        # stitch_chunks_soft_blend: at most this many bands of rows at once


class SoftBlendAccum:
    """Blend tiles into one image as they come out of the net, then drop each tile.

    Same crop, weights and tile order as stitch_chunks_soft_blend: a pixel's sum is
    built from its tiles in that order, so the values match. Peak memory is the two
    full-frame buffers (image + weights), not every overlapping tile at once.
    """

    def __init__(
        self,
        out_shape,
        *,
        chunk_size: int,
        overlap: int,
        border_size: int = 5,
        edge_fade: bool = False,
        weights_from: "SoftBlendAccum | None" = None,
    ):
        """weights_from: another accumulator with the same frame, tiling and settings that is given the same
        tiles; its weights are used (they are the same numbers) instead of a second copy of them."""
        if len(out_shape) == 2:
            H, W = out_shape
            C = 1
            self.is_mono = True
        else:
            H, W, C = out_shape
            self.is_mono = False
        self.H, self.W = int(H), int(W)
        self.chunk_size = int(chunk_size)
        self.overlap = int(overlap)
        self.border_size = int(border_size)
        self.edge_fade = bool(edge_fade)
        self.out = np.zeros((self.H, self.W, C), np.float32)
        self.own_weights = weights_from is None
        self.wsum = np.zeros((self.H, self.W, 1), np.float32) if self.own_weights else weights_from.wsum
        self.bw_full = _blend_weights(self.chunk_size, self.overlap)
        self.n_fade = max(1, int(self.overlap) - 2 * int(self.border_size))

    def add(self, tile, i, j):
        tile3 = tile[..., None] if tile.ndim == 2 else tile
        th, tw = tile3.shape[:2]
        H, W = self.H, self.W
        border_size = self.border_size

        top = 0 if i == 0 else min(border_size, th // 2)
        left = 0 if j == 0 else min(border_size, tw // 2)
        bottom = 0 if (i + th) >= H else min(border_size, th // 2)
        right = 0 if (j + tw) >= W else min(border_size, tw // 2)

        inner = tile3[top:th - bottom, left:tw - right, :]
        ih, iw = inner.shape[:2]
        rr0 = i + top
        cc0 = j + left

        if self.edge_fade:
            bw = (_edge_fade_1d(ih, i > 0, (i + th) < H, self.n_fade)[:, None]
                  * _edge_fade_1d(iw, j > 0, (j + tw) < W, self.n_fade)[None, :])[..., None]
        else:
            bw = self.bw_full[top:th - bottom, left:tw - right, None]

        self.out[rr0:rr0 + ih, cc0:cc0 + iw, :] += inner * bw
        if self.own_weights:
            self.wsum[rr0:rr0 + ih, cc0:cc0 + iw, :] += bw

    def finish(self):
        np.maximum(self.wsum, 1e-8, out=self.wsum)
        np.divide(self.out, self.wsum, out=self.out)
        self.wsum = None
        if self.is_mono:
            return self.out[..., 0]
        return self.out


def stitch_chunks_soft_blend(
    chunks,
    out_shape,
    *,
    chunk_size: int,
    overlap: int,
    border_size: int = 5,
    edge_fade: bool = False,
):
    """edge_fade (Dark Star, Frank 12-16 M45): the default weights ramp from 0 on a tile's outermost pixel, but the
    stitch drops border_size px at every inner edge, so the first kept pixel already carries 5/63 of the weight and
    the tile ends in an ~8 % step. Where neighbouring tiles agree (Sharpen, Denoise) that step is lost in the noise;
    where a Dark Star tile sees a big star cut by its own edge and leaves light, it shows as a straight-edged box.
    With edge_fade the weight falls to ~0 at the kept edge instead (the two tiles' weights still sum to 1 across the
    band both keep). Off by default, so the AI5 Sharpen / Denoise / Super Resolution stitches are unchanged."""
    if len(out_shape) == 2:
        H, W = out_shape
        C = 1
        is_mono = True
    else:
        H, W, C = out_shape
        is_mono = False

    out = np.zeros((H, W, C), np.float32)
    wsum = np.zeros((H, W, 1), np.float32)
    bw_full = _blend_weights(chunk_size, overlap)
    plan = []                                # per tile: what it lays, its weights, and where
    n_fade = max(1, int(overlap) - 2 * int(border_size))

    for tile, i, j in chunks:
        if tile.ndim == 2:
            tile3 = tile[..., None]
        else:
            tile3 = tile

        th, tw = tile3.shape[:2]

        top = 0 if i == 0 else min(border_size, th // 2)
        left = 0 if j == 0 else min(border_size, tw // 2)
        bottom = 0 if (i + th) >= H else min(border_size, th // 2)
        right = 0 if (j + tw) >= W else min(border_size, tw // 2)

        inner = tile3[top:th-bottom, left:tw-right, :]
        ih, iw = inner.shape[:2]

        rr0 = i + top
        cc0 = j + left
        rr1 = rr0 + ih
        cc1 = cc0 + iw

        # IMPORTANT: crop weights to match the same inner region. A view: the
        # .reshape(ih, iw, 1) this replaced copied the window for every tile.
        if edge_fade:
            bw = (_edge_fade_1d(ih, i > 0, (i + th) < H, n_fade)[:, None]
                  * _edge_fade_1d(iw, j > 0, (j + tw) < W, n_fade)[None, :])[..., None]
        else:
            bw = bw_full[top:th-bottom, left:tw-right, None]

        plan.append((inner, bw, rr0, rr1, cc0, cc1))

    # (2026-12-27, speed: the same values) A pixel's sum is built from its tiles in the tiles' own order, whatever
    # the other pixels do. So the image's rows are shared out over threads, and each thread lays every tile, in
    # that order, on its own band of rows, then divides its band. One thread took 2.3 s for a 47 MP colour frame.
    def lay(r0, r1):
        for inner, bw, rr0, rr1, cc0, cc1 in plan:
            a, b = max(rr0, r0), min(rr1, r1)
            if a < b:
                out[a:b, cc0:cc1, :] += inner[a - rr0:b - rr0] * bw[a - rr0:b - rr0]
                wsum[a:b, cc0:cc1, :] += bw[a - rr0:b - rr0]
        np.divide(out[r0:r1], np.maximum(wsum[r0:r1], 1e-8), out=out[r0:r1])

    n = min(_STITCH_THREADS, os.cpu_count() or 1, H // 256) if (len(plan) >= 4 and H * W >= 2_000_000) else 1
    if n <= 1:
        lay(0, H)
    else:
        cuts = [int(round(q * H / n)) for q in range(n + 1)]
        with ThreadPoolExecutor(n) as pool:
            list(pool.map(lambda q: lay(cuts[q], cuts[q + 1]), range(n)))

    if is_mono:
        return out[..., 0]
    return out


# -----------------------------------------------------------------------------
# Big bright stars get a tile of their own (Frank 12-16, M45 after Sharpen: "one tiling artifact").
# A tile that sees a big star cut by its own edge cannot tell it is a star and leaves its halo: with the
# brightest M45 star 6 px inside a tile's edge, that tile left a half-glow, which the stitch then cut off
# straight. After the normal tiles, each big star runs once more in a tile centred on it, and where that tile
# left LESS light inside the star's disc than the normal tiles did, its result replaces the stitched one inside a
# soft disc around the star. Only that way round: a centred tile can also fail (a huge round clipped star seen
# whole reads as a galaxy core; on a second M45 frame it kept stars the normal tiles had removed). Nothing changes
# away from the discs, nor where the normal tiles did better.
# -----------------------------------------------------------------------------
_BIG_STAR_LEVEL = 0.9       # a big star's core in the image the tiles see (stretched: sky 0.25)
_BIG_STAR_MIN_AREA = 150    # px at or above that level: a core of about 7 px radius
_BIG_STAR_MAX = 16          # the biggest ones only; each costs one more tile per pass
_BIG_STAR_FEATHER = 40      # px: the soft edge of a star's disc


def _big_stars(lum: np.ndarray, chunk_size: int) -> list[tuple[int, int, float]]:
    """(row, column, disc radius) of the biggest round bright cores, biggest first."""
    import cv2
    r_max = min(190, int(chunk_size) // 2 - _BIG_STAR_FEATHER - 8)
    if r_max < 32:
        return []
    core = (np.asarray(lum, np.float32) >= _BIG_STAR_LEVEL).astype(np.uint8)
    n, _lab, stats, cen = cv2.connectedComponentsWithStats(core, connectivity=8)
    if n <= 1:
        return []
    areas = stats[1:, cv2.CC_STAT_AREA]
    out = []
    for k in np.argsort(-areas):
        a = int(areas[k])
        if a < _BIG_STAR_MIN_AREA or len(out) >= _BIG_STAR_MAX:
            break
        bw, bh = int(stats[k + 1, cv2.CC_STAT_WIDTH]), int(stats[k + 1, cv2.CC_STAT_HEIGHT])
        if a < 0.6 * bw * bh or max(bw, bh) > 1.6 * min(bw, bh):
            continue                                    # not a round core (bright nebula, a pair of stars)
        cx, cy = cen[k + 1]
        r = float(np.clip(6.0 * np.sqrt(a / np.pi), 32.0, r_max))
        out.append((int(round(cy)), int(round(cx)), r))
    return out


def _redo_big_stars(starless: np.ndarray, src: np.ndarray, lum: np.ndarray, *, infer, chunk_size: int) -> np.ndarray:
    """src: the image the tiles saw (no border); starless: the stitched result, same shape. infer(list of tiles)
    -> list of results the same shapes. Writes into starless and returns it."""
    stars = _big_stars(lum, chunk_size)
    if not stars:
        return starless
    H, W = src.shape[:2]
    cs = int(chunk_size)
    tiles, where = [], []
    for cy, cx, r in stars:
        i0 = int(np.clip(cy - cs // 2, 0, max(0, H - cs)))
        j0 = int(np.clip(cx - cs // 2, 0, max(0, W - cs)))
        tiles.append(np.asarray(src[i0:i0 + cs, j0:j0 + cs], np.float32))
        where.append((i0, j0, cy, cx, r))
    preds = infer(tiles)
    out = starless
    for p, (i0, j0, cy, cx, r) in zip(preds, where):
        h, w = p.shape[:2]
        p = p.astype(np.float32)
        yy, xx = np.ogrid[i0:i0 + h, j0:j0 + w]
        rr = np.hypot(yy - cy, xx - cx)
        reg = out[i0:i0 + h, j0:j0 + w]
        disc = rr < r
        if float(p[disc].mean()) >= float(reg[disc].mean()):
            continue                                    # the normal tiles took more of this star: keep theirs
        m = np.clip((r + _BIG_STAR_FEATHER - rr) / _BIG_STAR_FEATHER, 0.0, 1.0)
        m = (0.5 - 0.5 * np.cos(np.pi * m)).astype(np.float32)
        if p.ndim == 3:
            m = m[..., None]
        out[i0:i0 + h, j0:j0 + w] = reg + (p - reg) * m
    return out


_CLIP_FLAT_MIN = 0.25       # a clipped core: this share of its half-peak area lies within a tenth of the peak
_CLIP_NEAR_MIN = 0.7        # ... and the peak stands this near the frame's top level
_CLIP_TOP_K = 16            # the frame's top level: the 16th largest of its row maxima (hot pixels cannot set it)


def _clipped_cores(src: np.ndarray, stars: list) -> list[bool]:
    """Which of _big_stars' discs hold a CLIPPED star core in src (the image as it was given to the stretch).
    _big_stars sees the stretched image, where every round core above 0.9 looks alike: a saturated star, a bright
    unclipped star, a galaxy core. In the image as given they differ: a clipped core is a plateau near the frame's
    top level, the others are peaks. Per channel, inside the connected region at half the core's peak or more:
    flat = px at 0.9 of the peak or more / px of that region. A Gaussian peak gives 0.15, a Moffat 0.13, a galaxy
    cusp far less; a plateau 0.3 and more. Measured 2026-12-26 on 12 frames: 96 saturated stars 0.34 - 0.78, the 6
    others (the cores of M51 and NGC 5195, unclipped stars) 0.09 - 0.15. A disc counts as clipped when one channel
    is flat and its peak stands near that channel's top level (a globular's or a nebula's flat core does not)."""
    import cv2
    a = np.asarray(src, np.float32)
    if a.ndim == 2:
        a = a[..., None]
    H, W, C = a.shape
    k = min(_CLIP_TOP_K, H)
    top = [float(np.partition(a[..., c].max(axis=1), -k)[-k]) for c in range(C)]
    out = []
    for cy, cx, r in stars:
        R = max(24, int(r / 2))
        i0, i1, j0, j1 = max(0, cy - R), min(H, cy + R + 1), max(0, cx - R), min(W, cx + R + 1)
        rc = int(r / 6.0) + 3                           # the core: _big_stars' r is 6 core radii
        a0, a1 = max(0, cy - rc - i0), min(i1 - i0, cy + rc + 1 - i0)
        b0, b1 = max(0, cx - rc - j0), min(j1 - j0, cx + rc + 1 - j0)
        hit = False
        for c in range(C):
            w = a[i0:i1, j0:j1, c]
            core = w[a0:a1, b0:b1]
            pk = float(core.max()) if core.size else 0.0
            if pk <= 0.0 or pk < _CLIP_NEAR_MIN * top[c]:
                continue
            py, px = np.unravel_index(int(core.argmax()), core.shape)
            _n, lab = cv2.connectedComponents((w >= 0.5 * pk).astype(np.uint8), connectivity=8)
            half = lab == lab[a0 + py, b0 + px]
            if int((w[half] >= 0.9 * pk).sum()) >= _CLIP_FLAT_MIN * int(half.sum()):
                hit = True
                break
        out.append(hit)
    return out


_HALF_LEFT_MIN = 0.25       # _half_size_look: a star still stands when this share of its core's own light is left
_HALF_TAKES_MIN = 0.5       # ... and the half-size look counts when it takes this share of what was left
_HALF_LO, _HALF_HI = 0.004, 0.02    # light it takes beyond the full-size look (stretched units): from none to all of it


def _half_size_look(starless: np.ndarray, src: np.ndarray, given: np.ndarray, *, infer, chunk_size: int) -> np.ndarray:
    """A second look, at HALF size, at the CLIPPED big stars the mono net left standing. For the passes where that net
    works alone: a mono image and Mono per channel (in Hybrid the colour net covers them: _hybrid_big_star_luma).
    src: the plane the tiles saw; given: the same plane as it was given to the stretch; starless: the result so far
    (after _redo_big_stars); infer as there.
    2026-12-31 (Frank's yes), after a user's linear SHO crop: the luminance net that keeps galaxy nuclei (set 5.8.0)
    also kept a big, round, clipped star with a soft halo and no spikes, 16 % of its light in SII and 5 % in OIII.
    Seen at half size the same net takes that star whole, and still keeps M51's nucleus (99 %).
    Only a star that still stands gets the look (measured in its core: a nebula knot beside a star that was taken is no
    reason, IC 2169), and the look counts only when it takes at least half of what was left, so a galaxy's clipped
    core that both looks keep stays as it was. Its result is used only where it leaves less light than the full-size
    one: it has half the resolution. A clipped star whose disc touches this one is in the look too, or the edge would
    cut through what is left of its glow (two of the Pleiades). No such star = unchanged, bit for bit."""
    import cv2
    stars = _big_stars(src, chunk_size)
    if stars:
        stars = [s for s, ok in zip(stars, _clipped_cores(given, stars)) if ok]
    if not stars:
        return starless
    H, W = src.shape[:2]
    side_h, side_w = min(2 * int(chunk_size), H) // 2 * 2, min(2 * int(chunk_size), W) // 2 * 2

    def left_in(reg, win, i0, j0, star):                # (core mask, distance, light left in the core, light it had)
        cy, cx, r = star
        yy, xx = np.ogrid[i0:i0 + side_h, j0:j0 + side_w]
        rr = np.hypot(yy - cy, xx - cx)
        core, around = rr <= r / 6.0, (rr > r) & (rr < r + _BIG_STAR_FEATHER)     # _big_stars' r is 6 core radii
        if not core.any() or not around.any():
            return core, rr, 0.0, 0.0
        sky = float(np.median(reg[around]))
        return core, rr, float(reg[core].mean()) - sky, float(win[core].mean()) - sky

    todo, tiles = [], []
    for star in stars:
        i0 = int(np.clip(star[0] - side_h // 2, 0, H - side_h))
        j0 = int(np.clip(star[1] - side_w // 2, 0, W - side_w))
        win = np.asarray(src[i0:i0 + side_h, j0:j0 + side_w], np.float32)
        _core, _rr, left, had = left_in(starless[i0:i0 + side_h, j0:j0 + side_w], win, i0, j0, star)
        if had <= 0.0 or left < _HALF_LEFT_MIN * had:
            continue                                    # the full-size look took this star
        tiles.append(cv2.resize(win, (side_w // 2, side_h // 2), interpolation=cv2.INTER_AREA))
        todo.append((i0, j0, win, star))
    if not tiles:
        return starless
    out = np.array(starless, dtype=np.float32, copy=True)
    for p, (i0, j0, win, star) in zip(infer(tiles), todo):
        p = cv2.resize(np.ascontiguousarray(p, np.float32), (side_w, side_h), interpolation=cv2.INTER_LINEAR)
        reg = out[i0:i0 + side_h, j0:j0 + side_w]
        disc = np.zeros((side_h, side_w), np.float32)
        for s2 in [star] + [s for s in stars if s is not star and
                            np.hypot(s[0] - star[0], s[1] - star[1]) < s[2] + star[2] + 2 * _BIG_STAR_FEATHER]:
            core, rr, left, _had = left_in(reg, win, i0, j0, s2)
            if left <= 0.0 or float(reg[core].mean()) - float(p[core].mean()) < _HALF_TAKES_MIN * left:
                if s2 is star:
                    break                               # it keeps this core too: a galaxy's, not a star's
                continue                                # a neighbour the full-size look did better
            m = np.clip((s2[2] + _BIG_STAR_FEATHER - rr) / _BIG_STAR_FEATHER, 0.0, 1.0)
            disc = np.maximum(disc, (0.5 - 0.5 * np.cos(np.pi * m)).astype(np.float32))
        if not disc.any():
            continue
        more = cv2.GaussianBlur(np.ascontiguousarray(reg), (0, 0), 2.0) - cv2.GaussianBlur(p, (0, 0), 1.0)
        w = np.clip((more - _HALF_LO) / (_HALF_HI - _HALF_LO), 0.0, 1.0).astype(np.float32)
        w = cv2.GaussianBlur(cv2.dilate(w, np.ones((5, 5), np.uint8)), (0, 0), 2.0)
        out[i0:i0 + side_h, j0:j0 + side_w] = reg + (p - reg) * (w * disc)
    return out


def _hybrid_big_star_luma(luma: np.ndarray, color: np.ndarray, lum_src: np.ndarray, src: np.ndarray,
                          chunk_size: int) -> np.ndarray:
    """Hybrid's luminance inside the discs of CLIPPED big stars (_big_stars on the luminance the tiles saw, then
    _clipped_cores on src, the image as given to the stretch): the darker of the luminance net's and the colour
    net's own, feathered as _redo_big_stars feathers; elsewhere the luminance net's, unchanged.
    2026-12-23, a user's M45 master: AI4's luminance net left the Pleiades' flat saturated cores whole
    (1.0) where the colour net took most of each star; the recombination scaled the colour net's chroma up to that
    luminance and clipped each channel at 1 on its own (0.92, 1, 1), the un-stretch sent 0.92 back to 0.01 and kept
    1.0 at 1.0, so the starless image kept the star in G and B only and the star layer was pure red (0.97, 0, 0).
    Colour only had them right.
    2026-12-26 (Frank: "forcing color only is the issue, we still need hybrid"): only where the core is clipped.
    _big_stars also finds galaxy cores, and the luminance net is the one that keeps them where the colour net takes
    them for stars; with every disc in the rule, half the light of NGC 5195's core went into the star layer. A
    disc that is not a clipped star is left to the luminance net, as before 12-23.
    A frame without clipped cores is unchanged, bit for bit (no disc)."""
    stars = _big_stars(lum_src, chunk_size)
    if stars:
        stars = [s for s, ok in zip(stars, _clipped_cores(src, stars)) if ok]
    if not stars:
        return luma
    L = np.asarray(luma, np.float32)
    L2 = L[..., 0] if L.ndim == 3 else L
    Yc = _compute_luminance_rec709(np.asarray(color, np.float32))
    H, W = L2.shape
    m = np.zeros((H, W), np.float32)
    for cy, cx, r in stars:
        R = int(r + _BIG_STAR_FEATHER) + 1
        i0, i1, j0, j1 = max(0, cy - R), min(H, cy + R + 1), max(0, cx - R), min(W, cx + R + 1)
        yy, xx = np.ogrid[i0:i1, j0:j1]
        w = np.clip((r + _BIG_STAR_FEATHER - np.hypot(yy - cy, xx - cx)) / _BIG_STAR_FEATHER, 0.0, 1.0)
        m[i0:i1, j0:j1] = np.maximum(m[i0:i1, j0:j1], (0.5 - 0.5 * np.cos(np.pi * w)).astype(np.float32))
    out = L2 + (np.minimum(L2, Yc) - L2) * m
    return out[..., None] if L.ndim == 3 else out


_EVIDENCE_LO, _EVIDENCE_HI = 1.5, 4.0    # _hybrid_color_source: light a mono net took, in units of the pixel grain
_EVIDENCE_GROW, _EVIDENCE_FEATHER = 6, 3.0   # ... and how far around it (px) the colour net still supplies the colour


def _hybrid_color_source(color: np.ndarray, stretched: np.ndarray, lum: np.ndarray, starless_lum: np.ndarray,
                         lum_eq: np.ndarray, starless_eq: np.ndarray) -> np.ndarray:
    """The image Hybrid takes its COLOUR from (all four in the stretch): the colour net's result where a mono net
    took light, the image itself everywhere else. Writes into color and returns it.
    2026-12-29 (Frank's yes), after a user's linear SHO crops: the colour net takes thin, sharp gas edges for stars.
    The recombination hides that in the luminance only, and Rec.709 luminance is 72 % G, which is Ha in an SHO
    image: a quarter of the SII at such an edge, and half of the OIII of a thin streak, went into the star layer.
    A mono net on one plane does not take them, so its result is the evidence that something is a star. Two planes,
    because one is not enough: the Rec.709 luminance (the pass Hybrid makes anyway) hardly sees a narrowband star
    that is faint in G, and such a star would keep its colour as a faint magenta or blue dot; the equal-weight
    luminance (mean of R, G, B; one more mono pass) sees it.
    Took light = more than 1.5 .. 4 times the plane's own pixel grain, a little smoothed; grown by 6 px and
    feathered, so the colour net still supplies the whole of a star's halo and of its hole. The luminance is not
    touched: it is the mono net's, as before."""
    import cv2

    def took(y, s):
        y = np.asarray(y, np.float32)
        s = np.asarray(s, np.float32)
        s = s[..., 0] if s.ndim == 3 else s
        h = y - cv2.GaussianBlur(y, (0, 0), 2.0)
        grain = 1.4826 * float(np.median(np.abs(h - np.median(h))))
        return (y - s) / max(grain, 1e-9)

    t = cv2.GaussianBlur(np.maximum(took(lum, starless_lum), took(lum_eq, starless_eq)), (0, 0), 1.0)
    w = np.clip((t - _EVIDENCE_LO) / (_EVIDENCE_HI - _EVIDENCE_LO), 0.0, 1.0).astype(np.float32)
    k = 2 * _EVIDENCE_GROW + 1
    w = cv2.dilate(w, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    w = np.clip(cv2.GaussianBlur(w, (0, 0), _EVIDENCE_FEATHER), 0.0, 1.0)
    del t

    def band(sl):
        wb = w[sl]
        for c in range(3):
            color[sl][..., c] = color[sl][..., c] * wb + stretched[sl][..., c] * (1.0 - wb)
    for_rows(band, color.shape[0])
    return color


def _hold_progress(progress_cb, done: int, total: int, stage: str):
    """The big-star tiles' progress: the count stays where the normal tiles left it (the total never had them),
    and a cancel still stops them."""
    if progress_cb is None:
        return None

    def cb(_done, _total, _stage=None):
        _tick(progress_cb, done, total, stage)
    return cb


# -----------------------------------------------------------------------------
# Model loading
# -----------------------------------------------------------------------------

@dataclass
class DarkStarModels:
    device: Any
    is_onnx: bool
    mono_model: Any | None = None
    color_model: Any | None = None
    torch: Any | None = None
    chunk_size: int = 512


_MODELS_CACHE: dict[tuple[str, str], DarkStarModels] = {}


def load_darkstar_models(*, use_gpu: bool, status_cb=print) -> DarkStarModels:
    """
    Runtime version:
      - mono_model: robust mono-trained-triplicated RGB NAFNet
      - color_model: RGB-trained color NAFNet (optional fallback if file missing)
      - torch backends only:
            CUDA
            MPS
            DirectML (torch-directml)
            CPU
      - no ONNX / ORT fallback
    """
    mono_path, mono_onnx_path, color_path, color_onnx_path = _resolve_darkstar_model_paths()

    if not os.path.exists(mono_path):
        raise FileNotFoundError(f"Dark Star mono model not found:\n{mono_path}")

    is_windows = os.name == "nt"

    torch = _get_torch(
        prefer_cuda=bool(use_gpu),
        prefer_dml=bool(use_gpu and is_windows),
        status_cb=status_cb,
    )

    def _load_one_model(dev, path: str, label: str):
        Net = _build_darkstar_nafnet_model(torch)
        net = Net(
            in_ch=3,
            out_ch=3,
            width=32,
            enc_blk_nums=(2, 4, 6, 8),
            dec_blk_nums=(2, 2, 2, 2),
            middle_blk_num=4,
        )

        ckpt = torch.load(path, map_location="cpu")
        sd = _extract_state_dict(ckpt)
        sd = _strip_common_prefixes(sd)
        net.load_state_dict(sd, strict=True)
        net = net.eval().to(dev)

        status_cb(f"Dark Star: loaded {label} model from {os.path.basename(path)}")
        return net

    def _build_and_load(dev, backend_id: str, backend_msg: str):
        key = ("darkstar_dual", backend_id)
        if key in _MODELS_CACHE:
            return _MODELS_CACHE[key]

        status_cb(backend_msg)

        mono_model = _load_one_model(dev, mono_path, "mono-triplicated")

        color_model = None
        if os.path.exists(color_path):
            try:
                color_model = _load_one_model(dev, color_path, "color")
            except Exception as e:
                status_cb(f"Dark Star: failed to load color model, will fall back to mono-per-channel. {e}")
                color_model = None
        else:
            status_cb("Dark Star: color model not found, color/hybrid modes will fall back to mono-per-channel.")

        m = DarkStarModels(
            device=dev,
            is_onnx=False,
            mono_model=mono_model,
            color_model=color_model,
            torch=torch,
            chunk_size=512,
        )
        # Local channel attention (TLC, see _tlc.py): trained on 256 px crops, run on
        # 512 px tiles. Without it each tile's output follows its own statistics
        # (square blocks, seams through bright cores).
        apply_tlc((mono_model, color_model), TLC_WINDOW)
        _MODELS_CACHE[key] = m
        return m

    # CUDA
    if use_gpu and hasattr(torch, "cuda") and torch.cuda.is_available():
        dev = torch.device("cuda")
        return _build_and_load(dev, "cuda", f"Dark Star: using CUDA ({torch.cuda.get_device_name(0)})")

    # MPS — Apple Silicon only. is_available() is True on Intel Macs with a
    # Metal-capable Radeon, but MPS faults on first use there ("Numpy is not
    # available"); the shared gate returns False on Intel so it falls to CPU.
    if use_gpu and mps_is_usable(torch):
        dev = torch.device("mps")
        return _build_and_load(dev, "mps", "Dark Star: using MPS")

    # DirectML torch
    if use_gpu and is_windows and not _dml_disabled():
        try:
            import torch_directml
            dev = torch_directml.device()
            _ = (torch.ones(1, device=dev) + 1).to("cpu").item()   # smoke test before loading weights
            return _build_and_load(dev, "torch_dml", "Dark Star: using DirectML (torch-directml)")
        except Exception as e:
            # The old bare `except Exception: pass` discarded every diagnostic
            # about why DirectML declined to come up.
            status_cb(f"Dark Star: torch-directml unavailable, falling back. {safe_exception_str(e)}")

    # CPU
    dev = torch.device("cpu")
    return _build_and_load(dev, "cpu", "Dark Star: using CPU")


# -----------------------------------------------------------------------------
# Batch Helpers
# -----------------------------------------------------------------------------
def _pad_tile_to_shape_rgb(tile: np.ndarray, out_h: int, out_w: int) -> tuple[np.ndarray, int, int]:
    tile = np.asarray(tile, np.float32)
    h, w = tile.shape[:2]
    pad_h = max(0, out_h - h)
    pad_w = max(0, out_w - w)

    if pad_h or pad_w:
        tile = np.pad(tile, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")

    return tile, h, w

def _batch_for_tile(bs: int, chunk_size: int) -> int:
    """A batch size chosen for tiles up to 512 px, cut above that to the same
    pixel count (a quarter at 1024). 1024 px tiles at the mono pass's batch 8
    peaked at 8.7 GiB: on Windows the driver then spills into shared memory
    instead of raising out-of-memory, so the smaller-batch retry never runs
    (49 s instead of 6 s for 2k x 2k Hybrid on an 8 GB card)."""
    cs = int(chunk_size)
    if cs <= 512:
        return int(bs)
    return max(1, int(bs) * 512 * 512 // (cs * cs))


def _darkstar_batch_size(models: DarkStarModels, params) -> int:
    """
    The old fixed 8 (or 2 in compatibility mode) was chosen for CUDA and applied
    everywhere. At the 512 default tile size that is an enormous single dispatch
    on DirectML, which runs fp32 with no autocast and is watchdogged by TDR.
    """
    dev = _device_type(models.device)
    cs = int(getattr(params, "chunk_size", 512))
    compat = bool(getattr(params, "compatibility_mode", False))

    if dev == "dml":
        return 1
    if dev == "mps":
        if compat:
            return 1
        return _batch_for_tile(4 if cs <= 256 else 2, cs)
    if dev == "cpu":
        return _batch_for_tile(2 if compat else 4, cs)
    return _batch_for_tile(2 if compat else 8, cs)


class _ChunkTiles:
    """Tiles of a split image, RGB as views. Built on demand: the mosaic is not copied tile by tile."""

    def __init__(self, chunks, *, mono: bool = False):
        self._chunks = chunks
        self._mono = bool(mono)

    def __len__(self):
        return len(self._chunks)

    def __getitem__(self, idx):
        tile = np.asarray(self._chunks[idx][0], np.float32)
        if self._mono or tile.ndim == 2:
            return np.stack([tile, tile, tile], axis=-1)
        return tile


def _infer_tiles_rgb_batched(
    tiles_rgb,
    *,
    model,
    models: DarkStarModels,
    padded_h: int,
    padded_w: int,
    batch_size: int,
    progress_cb: Optional[ProgressCB] = None,
    progress_start: int = 0,
    progress_total: int = 0,
    stage_name: str = "",
    on_pred=None,
    on_retry=None,
) -> tuple[list[np.ndarray], int]:
    torch = models.torch
    device = models.device
    n_tiles = len(tiles_rgb)

    last_err = None

    for bs in _iter_batch_sizes(batch_size):
        try:
            if on_retry is not None:
                on_retry()
            outs: list[np.ndarray] = []
            done = int(progress_start)

            for i in range(0, n_tiles, bs):
                batch_tiles = []
                orig_shapes = []
                for j in range(i, min(i + bs, n_tiles)):
                    padded, h, w = _pad_tile_to_shape_rgb(tiles_rgb[j], padded_h, padded_w)
                    batch_tiles.append(padded)
                    orig_shapes.append((h, w))
                n_real = len(batch_tiles)
                # Short last batch filled to bs: one input shape per run (fill_batch).
                batch_np = fill_batch(np.stack(batch_tiles, axis=0),
                                      bs, n_tiles)                      # NHWC
                batch_np = np.transpose(batch_np, (0, 3, 1, 2))         # NCHW
                batch_np = batch_np.astype(np.float32, copy=False)

                x = np_to_torch(batch_np, torch=torch)
                if hasattr(device, "type") and device.type == "cuda":
                    x = x.pin_memory().to(device=device, dtype=torch.float32, non_blocking=True)
                else:
                    x = x.to(device=device, dtype=torch.float32)

                y = _forward_finite(torch, model, x, _autocast_context(torch, device),
                                    label="Dark Star")
                y = torch_to_np(y[:n_real].detach())                    # NCHW, not the fill

                y = np.transpose(y, (0, 2, 3, 1))                       # NHWC

                for j, out in enumerate(y):
                    h, w = orig_shapes[j]
                    pred = out[:h, :w, :].astype(np.float32, copy=False)
                    if on_pred is not None:
                        on_pred(i + j, pred)
                    else:
                        outs.append(pred)

                done += n_real
                _tick(progress_cb, done, progress_total, stage_name)

            return outs, done

        except EngineCancelled:
            raise
        except Exception as e:
            last_err = e
            if _is_device_lost_error(e):
                # Never retry smaller — the D3D12 device is gone for the life
                # of the process and every further dispatch fails.
                raise DeviceLostError(safe_exception_str(e)) from e
            if bs == 1 or not _is_recoverable_batch_error(e):
                break
            print(f"[Dark Star] batched inference failed at batch_size={bs}, retrying smaller. {safe_exception_str(e)}")

    if last_err is not None and _is_device_lost_error(last_err):
        raise DeviceLostError(safe_exception_str(last_err)) from last_err
    raise last_err

# -----------------------------------------------------------------------------
# Inference helpers
# -----------------------------------------------------------------------------
def _infer_tile_rgb_with_model(models: DarkStarModels, tile_rgb: np.ndarray, model) -> np.ndarray:
    tile_rgb = np.asarray(tile_rgb, np.float32)
    h0, w0 = tile_rgb.shape[:2]

    torch = models.torch
    dev = models.device

    t = np_to_torch(tile_rgb.transpose(2, 0, 1)[None, ...], device=dev, torch=torch)

    with torch.no_grad(), _autocast_context(torch, dev):
        y = torch_to_np(model(t)[0].detach().float())

    y = np.transpose(y, (1, 2, 0))
    return y[:h0, :w0, :].astype(np.float32, copy=False)

def _clip01_inplace(a: np.ndarray) -> None:
    for_rows(lambda sl: np.clip(a[sl], 0.0, 1.0, out=a[sl]), a.shape[0])


def _run_rgb_chunked_with_model(
    img_rgb: np.ndarray,
    *,
    model,
    models: DarkStarModels,
    params,
    progress_cb: ProgressCB,
    progress_start: int,
    progress_total: int,
    stage_name: str,
    bordered: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, int]:
    """bordered: add_border(img_rgb, 5) where the caller has it already."""
    if bordered is None:
        bordered = add_border(img_rgb, border_size=5)

    chunk_size = int(params.chunk_size)
    overlap = int(round(float(params.overlap_frac) * chunk_size))
    chunks = split_image_into_chunks_with_overlap(bordered, chunk_size=chunk_size, overlap=overlap)

    infer_bs = _darkstar_batch_size(models, params)
    accum = None

    def _reset_accum():
        nonlocal accum
        accum = SoftBlendAccum(
            bordered.shape, chunk_size=chunk_size, overlap=overlap,
            border_size=5, edge_fade=True)

    def _blend_pred(idx, pred):
        _, i, j = chunks[idx]
        accum.add(pred, i, j)

    _, done = _infer_tiles_rgb_batched(
        tiles_rgb=_ChunkTiles(chunks),
        model=model,
        models=models,
        padded_h=chunk_size,
        padded_w=chunk_size,
        batch_size=infer_bs,
        progress_cb=progress_cb,
        progress_start=progress_start,
        progress_total=progress_total,
        stage_name=stage_name,
        on_pred=_blend_pred,
        on_retry=_reset_accum,
    )

    _tick(progress_cb, done, progress_total, f"{stage_name} — stitching")
    starless = remove_border(accum.finish(), border_size=5)     # over the stitch's own buffer from here on
    accum = None
    _clip01_inplace(starless)

    def _infer_big(tiles):                              # big stars: a tile of their own (see _redo_big_stars)
        preds, _ = _infer_tiles_rgb_batched(
            tiles_rgb=tiles, model=model, models=models, padded_h=chunk_size, padded_w=chunk_size,
            batch_size=infer_bs, progress_cb=_hold_progress(progress_cb, done, progress_total, stage_name),
            progress_start=done, progress_total=progress_total, stage_name=stage_name)
        return preds

    src = np.asarray(img_rgb, np.float32)
    starless = _redo_big_stars(starless, src, _compute_luminance_rec709(src), infer=_infer_big,
                               chunk_size=chunk_size)
    _clip01_inplace(starless)
    return starless, done

def _compute_stars_only(original: np.ndarray, starless: np.ndarray, mode: str) -> np.ndarray:
    if mode == "additive":
        return np.clip(original - starless, 0.0, 1.0).astype(np.float32, copy=False)

    denom = np.maximum(1.0 - starless, 1e-6)
    return np.clip((original - starless) / denom, 0.0, 1.0).astype(np.float32, copy=False)

def _run_channel_chunked(
    ch: np.ndarray,
    *,
    models: DarkStarModels,
    params,
    progress_cb: ProgressCB,
    progress_start: int,
    progress_total: int,
    stage_name: str,
    given: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, int]:
    """
    Run a single mono channel through the mono-trained-triplicated Dark Star model:
      mono tile -> triplicate to RGB -> infer in batches -> collapse back to mono
    given: the channel before the stretch, from the callers where this net works alone (for _half_size_look).
    """
    ch = np.asarray(ch, np.float32)
    bordered = add_border(ch, border_size=5)

    chunk_size = int(params.chunk_size)
    overlap = int(round(float(params.overlap_frac) * chunk_size))

    chunks = split_image_into_chunks_with_overlap(
        bordered,
        chunk_size=chunk_size,
        overlap=overlap,
    )

    if bool(getattr(params, "compatibility_mode", False)):
        infer_bs = 2
    else:
        infer_bs = 8
    infer_bs = _batch_for_tile(infer_bs, chunk_size)

    accum = None

    def _reset_accum():
        nonlocal accum
        accum = SoftBlendAccum(
            bordered.shape, chunk_size=chunk_size, overlap=overlap,
            border_size=5, edge_fade=True)

    def _blend_pred(idx, pred_rgb):
        _, i, j = chunks[idx]
        accum.add(pred_rgb[..., 0], i, j)

    _, done = _infer_tiles_rgb_batched(
        tiles_rgb=_ChunkTiles(chunks, mono=True),
        model=models.mono_model,
        models=models,
        padded_h=chunk_size,
        padded_w=chunk_size,
        batch_size=infer_bs,
        progress_cb=progress_cb,
        progress_start=progress_start,
        progress_total=progress_total,
        stage_name=stage_name,
        on_pred=_blend_pred,
        on_retry=_reset_accum,
    )

    if callable(progress_cb):
        try:
            progress_cb(done, progress_total, f"{stage_name} — stitching")
        except Exception:
            pass

    starless = remove_border(accum.finish(), border_size=5)     # over the stitch's own buffer from here on
    accum = None
    _clip01_inplace(starless)

    def _infer_big(tiles):                              # big stars: a tile of their own (see _redo_big_stars)
        preds, _ = _infer_tiles_rgb_batched(
            tiles_rgb=[np.stack([t, t, t], axis=-1) for t in tiles], model=models.mono_model, models=models,
            padded_h=chunk_size, padded_w=chunk_size, batch_size=infer_bs,
            progress_cb=_hold_progress(progress_cb, done, progress_total, stage_name),
            progress_start=done, progress_total=progress_total, stage_name=stage_name)
        return [p[..., 0] for p in preds]

    starless = _redo_big_stars(starless, ch, ch, infer=_infer_big, chunk_size=chunk_size)
    if given is not None and bool(getattr(params, "half_size_look", False)):
        starless = _half_size_look(starless, ch, given, infer=_infer_big, chunk_size=chunk_size)
    _clip01_inplace(starless)
    return starless, done

# -----------------------------------------------------------------------------
# Public API
# -----------------------------------------------------------------------------

@dataclass
class DarkStarParams:
    use_gpu: bool = True
    chunk_size: int = 512
    overlap_frac: float = 0.125
    mode: str = "unscreen"              # "unscreen" or "additive"
    output_stars_only: bool = False
    processing_path: str = "hybrid_luma_color"  # "mono_per_channel" | "hybrid_luma_color" | "color_only"
    edge_padding: int = 64              # reflect-pad full image before processing
    compatibility_mode: bool = False    # smaller inference batches for weaker GPUs
    # Un-stretch with the curve that stretched (the exact inverse). False = the
    # old way, kept for comparison: a curve refitted to the starless image's own
    # median, which assumes that taking the stars out leaves the median where it
    # was. In a dense field it drops (0.25 -> 0.175 on an S30 Pro Milky Way
    # mosaic), so the whole starless image came back brighter than the sky it
    # was made from; with AI5's rule starless <= input that showed as one
    # lighter grey disc per star. On for AI4 and AI5 since 2026-12-22.
    exact_unstretch: bool = True
    # Hybrid only: the colour net supplies the colour only where a mono net took
    # light (_hybrid_color_source; one more mono pass). On for AI5; AI4's nets
    # were not tried with it, so AI4 runs as before.
    color_evidence: bool = False
    # Mono images and Mono per channel: a clipped big star that the mono net left
    # standing gets a second look at half size (_half_size_look). On for AI5 only.
    half_size_look: bool = False

def warm_up(image_hw, *, params: DarkStarParams, mono_input: bool = False,
            should_stop=lambda: False) -> int:
    """
    Load the models and build the fp16 kernels a Dark Star run on an image
    this size will use, so the run itself finds them ready. Run it on the GPU
    thread (warmup.py does): kernels built on any other thread are not reused.
    Mirrors darkstar_starremoval_rgb01 (tile cap) and _darkstar_impl (which
    nets each processing path runs, their batch sizes, filled last batch).
    Returns the number of input shapes warmed.
    """
    models = load_darkstar_models(use_gpu=bool(params.use_gpu), status_cb=lambda s: None)
    if models.is_onnx or _device_type(models.device) != "cuda":
        return 0                      # the per-shape compile is cuDNN's
    torch, dev = models.torch, models.device
    eff = _dc_replace(params, chunk_size=_cap_chunk_size_for_device(dev, int(params.chunk_size)))
    chunk = int(eff.chunk_size)
    overlap = int(round(float(eff.overlap_frac) * chunk))
    total = _chunk_count(int(image_hw[0]), int(image_hw[1]), chunk, overlap)

    mono_bs = _batch_for_tile(2 if bool(getattr(eff, "compatibility_mode", False)) else 8, chunk)   # _run_channel_chunked
    path = str(getattr(eff, "processing_path", "hybrid_luma_color")).strip().lower()
    if mono_input or models.color_model is None or path == "mono_per_channel":
        nets = [(models.mono_model, mono_bs)]
    elif path == "color_only":
        nets = [(models.color_model, _darkstar_batch_size(models, eff))]
    else:
        nets = [(models.mono_model, mono_bs), (models.color_model, _darkstar_batch_size(models, eff))]
    done = 0
    for net, bs in nets:
        if net is None or should_stop():
            continue
        B = bs if total > bs else total
        x = torch.zeros((B, 3, chunk, chunk), device=dev, dtype=torch.float32)
        with torch.no_grad(), _autocast_context(torch, dev):
            net(x)
        torch.cuda.synchronize()
        done += 1
    return done


@gpu_thread_entry        # one thread for all runs: its compiled fp16 kernels persist (_gpu_thread)
@keeps_nodata      # 0.0 = no-data stays out of the stretch (_stretch_guard)
def darkstar_starremoval_rgb01(
    img_rgb01: np.ndarray,
    *,
    params: DarkStarParams,
    progress_cb: Optional[ProgressCB] = None,
    status_cb=print,
) -> tuple[np.ndarray, Optional[np.ndarray], bool]:
    """
    Public entry point. Owns backend selection, the tile-size cap and the
    device-loss / CPU-fallback policy; _darkstar_impl does the actual work
    against whichever bundle it is handed.
    """
    models = load_darkstar_models(use_gpu=params.use_gpu, status_cb=status_cb)

    eff = _dc_replace(
        params,
        chunk_size=_cap_chunk_size_for_device(models.device, int(params.chunk_size)),
    )
    if eff.chunk_size != params.chunk_size:
        status_cb(
            f"Dark Star: tile size reduced {params.chunk_size} -> {eff.chunk_size} "
            f"on backend={_device_type(models.device)} to stay inside the TDR window."
        )

    try:
        return _darkstar_impl(
            img_rgb01, models=models, params=eff,
            progress_cb=progress_cb, status_cb=status_cb,
        )

    except EngineCancelled:
        raise

    except Exception as e:
        try:
            dev = _device_type(models.device) if models is not None else "unknown"
        except Exception:
            dev = "unknown"

        hard = _is_device_lost_error(e)        # adapter gone — poison DirectML
        soft = _is_backend_unusable_error(e)   # backend can't run it — fall back only

        if params.use_gpu and dev != "cpu" and (hard or soft):
            status_cb(f"Dark Star: GPU path failed on backend={dev}: {safe_exception_str(e)}")

            if hard and dev == "dml":
                #sasprocess-wide. Denoise and sharpen must stop handing out
                # DirectML for the rest of this session too.
                _disable_dml("Adapter was removed or hung during star removal.", status_cb=status_cb)

            if hard:
                _evict_models(_MODELS_CACHE, models, tag="Dark Star", status_cb=status_cb)
                models = None

            status_cb("Dark Star: retrying on CPU.")
            cpu_models = load_darkstar_models(use_gpu=False, status_cb=status_cb)
            cpu_params = _dc_replace(
                params,
                chunk_size=_cap_chunk_size_for_device(cpu_models.device, int(params.chunk_size)),
            )
            return _darkstar_impl(
                img_rgb01, models=cpu_models, params=cpu_params,
                progress_cb=progress_cb, status_cb=status_cb,
            )

        raise


def _darkstar_impl(
    img_rgb01: np.ndarray,
    *,
    models: DarkStarModels,
    params: DarkStarParams,
    progress_cb: Optional[ProgressCB] = None,
    status_cb=print,
) -> tuple[np.ndarray, Optional[np.ndarray], bool]:
    """
    Input : float32 image in [0..1], shape HxW, HxWx1, or HxWx3
    Output: (starless_rgb01, stars_only_rgb01 or None, was_mono)

    Correct testing behavior for the current Dark Star checkpoint:
      - the checkpoint is a 3-channel NAFNet
      - mono data was trained by triplicating the same mono plane into RGB
      - mono images: run once by triplicating mono -> RGB -> infer -> collapse back to mono
      - color images: split R/G/B, and for each channel:
            mono channel -> triplicate to RGB -> infer -> collapse back to mono
    """
    if progress_cb is None:
        progress_cb = lambda done, total, stage: None

    img = np.asarray(img_rgb01, np.float32)
    was_mono = (img.ndim == 2) or (img.ndim == 3 and img.shape[2] == 1)

    # -------------------------------------------------------------------------
    # Case 1: pure 2D mono
    # -------------------------------------------------------------------------
    if img.ndim == 2:
        mono = np.clip(img, 0.0, 1.0).astype(np.float32, copy=False)

        stretch_needed = float(np.median(mono - float(np.min(mono)))) < 0.125
        if stretch_needed:
            stretched, orig_min, orig_med = stretch_image_mono(mono)
        else:
            stretched, orig_min, orig_med = mono, None, None

        # total chunk count for one mono pass
        chunk_size = int(params.chunk_size)
        overlap = int(round(float(params.overlap_frac) * chunk_size))
        total = _chunk_count(stretched.shape[0], stretched.shape[1], chunk_size, overlap)

        # _run_channel_chunked is expected to take a 2D channel, triplicate it
        # to RGB internally for the RGB-trained NAFNet, then collapse back to mono.
        starless, _done = _run_channel_chunked(
            stretched,
            models=models,
            params=params,
            progress_cb=progress_cb,
            progress_start=0,
            progress_total=total,
            stage_name="Dark Star removal",
            given=mono,
        )

        if stretch_needed:
            starless = unstretch_image_mono(starless, orig_med, orig_min,
                                            exact=bool(getattr(params, "exact_unstretch", True)))

        starless = np.clip(starless, 0.0, 1.0).astype(np.float32, copy=False)

        stars_only = None
        if params.output_stars_only:
            if params.mode == "additive":
                stars_only = np.clip(mono - starless, 0.0, 1.0).astype(np.float32, copy=False)
            else:
                denom = np.maximum(1.0 - starless, 1e-6)
                stars_only = np.clip((mono - starless) / denom, 0.0, 1.0).astype(np.float32, copy=False)

            stars_only = stars_only[..., None]

        return starless[..., None], stars_only, True

    # -------------------------------------------------------------------------
    # Case 2: HxWx1 mono
    # -------------------------------------------------------------------------
    if img.ndim == 3 and img.shape[2] == 1:
        mono = np.clip(img[..., 0], 0.0, 1.0).astype(np.float32, copy=False)

        stretch_needed = float(np.median(mono - float(np.min(mono)))) < 0.125
        if stretch_needed:
            stretched, orig_min, orig_med = stretch_image_mono(mono)
        else:
            stretched, orig_min, orig_med = mono, None, None

        chunk_size = int(params.chunk_size)
        overlap = int(round(float(params.overlap_frac) * chunk_size))
        total = _chunk_count(stretched.shape[0], stretched.shape[1], chunk_size, overlap)

        starless, _done = _run_channel_chunked(
            stretched,
            models=models,
            params=params,
            progress_cb=progress_cb,
            progress_start=0,
            progress_total=total,
            stage_name="Dark Star removal",
            given=mono,
        )

        if stretch_needed:
            starless = unstretch_image_mono(starless, orig_med, orig_min,
                                            exact=bool(getattr(params, "exact_unstretch", True)))

        starless = np.clip(starless, 0.0, 1.0).astype(np.float32, copy=False)

        stars_only = None
        if params.output_stars_only:
            if params.mode == "additive":
                stars_only = np.clip(mono - starless, 0.0, 1.0).astype(np.float32, copy=False)
            else:
                denom = np.maximum(1.0 - starless, 1e-6)
                stars_only = np.clip((mono - starless) / denom, 0.0, 1.0).astype(np.float32, copy=False)

            stars_only = stars_only[..., None]

        return starless[..., None], stars_only, True

    # -------------------------------------------------------------------------
    # Case 3: HxWx3 color
    # -------------------------------------------------------------------------
    img3 = clip01(img)                                  # (img itself when it is in range: read only)

    stretch_needed = median_above_min(img3) < 0.125
    if stretch_needed:
        stretched, orig_min, orig_meds = stretch_image_unlinked_rgb(img3)
    else:
        stretched, orig_min, orig_meds = img3, None, None

    chunk_size = int(params.chunk_size)
    overlap = int(round(float(params.overlap_frac) * chunk_size))

    path = str(getattr(params, "processing_path", "hybrid_luma_color")).strip().lower()
    if path not in ("mono_per_channel", "hybrid_luma_color", "color_only"):
        path = "hybrid_luma_color"

    if path in ("color_only", "hybrid_luma_color") and models.color_model is None:
        status_cb("Dark Star: color model unavailable, falling back to mono_per_channel")
        path = "mono_per_channel"

    # ------------------------------------------------------------------
    # mono_per_channel
    # ------------------------------------------------------------------
    if path == "mono_per_channel":
        n_chunks = _chunk_count(stretched.shape[0], stretched.shape[1], chunk_size, overlap)
        total = n_chunks * 3

        out = np.zeros_like(stretched, dtype=np.float32)
        done = 0
        channel_names = ["R", "G", "B"]

        for c in range(3):
            out[..., c], done = _run_channel_chunked(
                stretched[..., c],
                models=models,
                params=params,
                progress_cb=progress_cb,
                progress_start=done,
                progress_total=total,
                stage_name=f"Dark Star removal ({channel_names[c]})",
                given=img3[..., c],
            )

        starless = out

    # ------------------------------------------------------------------
    # color_only
    # ------------------------------------------------------------------
    elif path == "color_only":
        total = _chunk_count(stretched.shape[0], stretched.shape[1], chunk_size, overlap)

        bordered = add_border(stretched, border_size=5)
        stretched = remove_border(bordered, border_size=5)      # the same pixels: one copy of them is kept
        starless, _done = _run_rgb_chunked_with_model(
            stretched,
            bordered=bordered,
            model=models.color_model,
            models=models,
            params=params,
            progress_cb=progress_cb,
            progress_start=0,
            progress_total=total,
            stage_name="Dark Star color model",
        )

    # ------------------------------------------------------------------
    # hybrid_luma_color
    # ------------------------------------------------------------------
    else:
        n_chunks_rgb = _chunk_count(stretched.shape[0], stretched.shape[1], chunk_size, overlap)
        n_chunks_l = n_chunks_rgb              # the luminance plane has the same size
        evidence = bool(getattr(params, "color_evidence", False))
        total = n_chunks_l * (2 if evidence else 1) + n_chunks_rgb

        bordered = add_border(stretched, border_size=5)
        stretched = remove_border(bordered, border_size=5)      # the same pixels: one copy of them is kept

        # robust mono luminance
        lum = _compute_luminance_rec709(stretched)
        starless_lum, done = _run_channel_chunked(
            lum,
            models=models,
            params=params,
            progress_cb=progress_cb,
            progress_start=0,
            progress_total=total,
            stage_name="Dark Star luminance",
        )

        # the same net on the equal-weight luminance: only evidence of where stars are
        if evidence:
            lum_eq = np.ascontiguousarray(stretched.mean(axis=2, dtype=np.float32))
            starless_eq, done = _run_channel_chunked(
                lum_eq,
                models=models,
                params=params,
                progress_cb=progress_cb,
                progress_start=done,
                progress_total=total,
                stage_name="Dark Star luminance (equal weights)",
            )

        # color model RGB
        starless_color, done = _run_rgb_chunked_with_model(
            stretched,
            bordered=bordered,
            model=models.color_model,
            models=models,
            params=params,
            progress_cb=progress_cb,
            progress_start=done,
            progress_total=total,
            stage_name="Dark Star color model",
        )

        # recombine robust mono luminance into color-model chroma; in a CLIPPED big star's disc the luminance
        # net may leave the star whole where the colour net took it (_hybrid_big_star_luma)
        starless_lum = _hybrid_big_star_luma(starless_lum, starless_color, lum, img3, chunk_size)
        if evidence:
            starless_color = _hybrid_color_source(starless_color, stretched, lum, starless_lum, lum_eq, starless_eq)
            lum_eq = starless_eq = None
        starless = _recombine_luminance_linear_scale(starless_color, starless_lum, inplace=True)
        starless_color = starless_lum = lum = None

    stretched = bordered = None
    if stretch_needed:
        starless = unstretch_image_unlinked_rgb(starless, orig_meds, orig_min,
                                                exact=bool(getattr(params, "exact_unstretch", True)), inplace=True)

    _clip01_inplace(starless)
    starless = np.ascontiguousarray(starless)           # (without the stitch's border)

    stars_only = None
    if params.output_stars_only:
        stars_only = _compute_stars_only(img3, starless, params.mode)

    return starless, stars_only, False