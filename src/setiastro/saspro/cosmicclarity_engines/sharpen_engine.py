# src/setiastro/saspro/cosmicclarity_engines/sharpen_engine.py
from __future__ import annotations

from dataclasses import dataclass

from typing import Callable, Optional, Any
import os
import numpy as np
from setiastro.saspro.resources import get_resources
from setiastro.saspro.runtime_torch import _user_runtime_dir, _venv_paths, _check_cuda_in_venv
from setiastro.saspro.cosmicclarity_engines._fastops import channel_medians, fill_batch, for_rows, seam_safe_overlap
from setiastro.saspro.cosmicclarity_engines._stretch_guard import stretch_median, sample as _sample, keeps_nodata
from setiastro.saspro.cosmicclarity_engines._gpu_thread import gpu_thread_entry
from setiastro.saspro.runtime_torch import np_to_torch, torch_to_np, mps_is_usable
from setiastro.saspro.cosmicclarity_engines._backend_guard import (
    DeviceLostError,
    EngineCancelled,
    safe_exception_str as _safe_exception_str,
    is_device_lost_error as _is_device_lost_error,
    is_backend_unusable_error as _is_backend_unusable_error,
    is_recoverable_batch_error as _is_recoverable_batch_error,
    iter_batch_sizes as _iter_batch_sizes,
    device_type as _device_type,
    dml_disabled as _dml_disabled,
    disable_dml as _disable_dml,
    prefer_ort_dml as _prefer_ort_dml,
    cap_chunk_size_for_device as _cap_chunk_size_for_device,
    tick as _tick,
    evict_models as _evict_models,
)
from setiastro.saspro.cosmicclarity_engines._tlc import apply_tlc as _apply_tlc, TLC_WINDOW as _TLC_WINDOW
import math

# Optional deps used by auto-PSF
try:
    import sep
except Exception:
    sep = None


_NSCOND_NAFNET = dict(
    width=32,
    enc_blk_nums=(2, 4, 6, 8),
    dec_blk_nums=(2, 2, 2, 2),
    middle_blk_num=4,
)

_SCOND_NAFNET = dict(
    width=32,
    enc_blk_nums=(2, 4, 6, 8),
    dec_blk_nums=(2, 2, 2, 2),
    middle_blk_num=4,
)

# Aberration correction model — wider middle than sharpening (6 vs 4)
_CORRECT_NAFNET = dict(
    width=32,
    enc_blk_nums=(2, 4, 6, 8),
    dec_blk_nums=(2, 2, 2, 2),
    middle_blk_num=6,
)


ProgressCB = Callable[[int, int, str], bool]  # True=continue, False=cancel


# ---------------- Torch model defs (needed for .pth) ----------------
def _get_torch(*, prefer_cuda: bool, prefer_dml: bool, status_cb=print):
    from setiastro.saspro.runtime_torch import import_torch
    return import_torch(
        prefer_cuda=prefer_cuda,
        prefer_xpu=False,
        prefer_dml=prefer_dml,
        status_cb=status_cb,
    )

def _get_ort(status_cb=print):
    try:
        import onnxruntime as ort
        return ort
    except ImportError as e:
        try:
            status_cb(f"CosmicClarity Sharpen: onnxruntime not installed ({e})")
        except Exception:
            pass
        return None
    except Exception as e:
        # Catches load errors like missing libcudart — ORT is installed but broken
        try:
            status_cb(f"CosmicClarity Sharpen: onnxruntime failed to load ({type(e).__name__}: {e}) — falling back to torch backend.")
        except Exception:
            pass
        return None

def _nullcontext():
    from contextlib import nullcontext
    return nullcontext()


def _autocast_context(torch, device) -> Any:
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


def _to_3ch(image: np.ndarray) -> tuple[np.ndarray, bool]:
    """Return (img3, was_mono). img3 is HxWx3 float32."""
    if image.ndim == 2:
        img3 = np.stack([image, image, image], axis=-1)
        return img3, True
    if image.ndim == 3 and image.shape[2] == 1:
        img = image[..., 0]
        img3 = np.stack([img, img, img], axis=-1)
        return img3, True
    return image, False


def extract_luminance_rgb(image_rgb: np.ndarray):
    image_rgb = np.asarray(image_rgb, dtype=np.float32)
    if image_rgb.shape[-1] != 3:
        raise ValueError("extract_luminance_rgb expects HxWx3")
    M = np.array([[0.299, 0.587, 0.114],
                  [-0.168736, -0.331264, 0.5],
                  [0.5, -0.418688, -0.081312]], dtype=np.float32)
    ycbcr = image_rgb @ M.T
    y = ycbcr[..., 0]
    cb = ycbcr[..., 1] + 0.5
    cr = ycbcr[..., 2] + 0.5
    return y, cb, cr


def ycbcr_to_rgb(y: np.ndarray, cb: np.ndarray, cr: np.ndarray) -> np.ndarray:
    y = np.asarray(y, np.float32)
    cb = np.asarray(cb, np.float32) - 0.5
    cr = np.asarray(cr, np.float32) - 0.5
    ycbcr = np.stack([y, cb, cr], axis=-1)
    M = np.array([[1.0, 0.0, 1.402],
                  [1.0, -0.344136, -0.714136],
                  [1.0, 1.772, 0.0]], dtype=np.float32)
    rgb = ycbcr @ M.T
    return np.clip(rgb, 0.0, 1.0)


def merge_luminance(y: np.ndarray, cb: np.ndarray, cr: np.ndarray) -> np.ndarray:
    return ycbcr_to_rgb(np.clip(y, 0, 1), np.clip(cb, 0, 1), np.clip(cr, 0, 1))


# ---------------- Chunking & stitching ----------------

def split_image_into_chunks_with_overlap(image2d: np.ndarray, chunk_size: int, overlap: int):
    H, W = image2d.shape
    step = chunk_size - overlap
    out = []
    for i in range(0, H, step):
        for j in range(0, W, step):
            ei = min(i + chunk_size, H)
            ej = min(j + chunk_size, W)
            if ei <= i or ej <= j:
                continue
            chunk = image2d[i:ei, j:ej]
            is_edge = (i == 0) or (j == 0) or (i + chunk_size >= H) or (j + chunk_size >= W)
            out.append((chunk, i, j, is_edge))
    return out


def stitch_chunks_ignore_border(chunks, image_shape, border_size: int = 16):
    H, W = image_shape
    stitched = np.zeros((H, W), dtype=np.float32)
    weights  = np.zeros((H, W), dtype=np.float32)

    for chunk, i, j, _is_edge in chunks:
        h, w = chunk.shape
        if h <= 0 or w <= 0:
            continue

        bh = min(border_size, h // 2)
        bw = min(border_size, w // 2)

        y0 = i + bh;  y1 = i + h - bh
        x0 = j + bw;  x1 = j + w - bw

        if y1 <= y0 or x1 <= x0:
            continue

        inner = chunk[bh:h-bh, bw:w-bw]

        yy0 = max(0, y0);  yy1 = min(H, y1)
        xx0 = max(0, x0);  xx1 = min(W, x1)

        if yy1 <= yy0 or xx1 <= xx0:
            continue

        sy0 = yy0 - y0;  sy1 = sy0 + (yy1 - yy0)
        sx0 = xx0 - x0;  sx1 = sx0 + (xx1 - xx0)

        src = inner[sy0:sy1, sx0:sx1]
        stitched[yy0:yy1, xx0:xx1] += src
        weights[yy0:yy1,  xx0:xx1] += 1.0

    stitched /= np.maximum(weights, 1.0)
    return stitched


def add_border(image: np.ndarray, border_size: int = 16) -> np.ndarray:
    med = float(np.median(image))
    if image.ndim == 2:
        return np.pad(image, ((border_size, border_size), (border_size, border_size)),
                      mode="constant", constant_values=med)
    return np.pad(image, ((border_size, border_size), (border_size, border_size), (0, 0)),
                  mode="constant", constant_values=med)


def remove_border(image: np.ndarray, border_size: int = 16) -> np.ndarray:
    if image.ndim == 2:
        return image[border_size:-border_size, border_size:-border_size]
    return image[border_size:-border_size, border_size:-border_size, :]


def blend_images(before: np.ndarray, after: np.ndarray, amount: float) -> np.ndarray:
    a = float(np.clip(amount, 0.0, 1.0))
    return (1.0 - a) * before + a * after


# ---------------- Stretch / unstretch ----------------

def stretch_image_unlinked_rgb(image_rgb: np.ndarray, target_median: float = 0.25, given=None):
    """
    given: (orig_min, orig_meds, used_meds) of the frame image_rgb was cut from, used instead of its own.
    Returns (stretched, orig_min, orig_meds, used_meds). used_meds are the
    medians each channel was stretched by: the true median, or a higher one
    where stretch_median bounded the stretch (a full-disc image, which the
    plain stretch would drive against 1.0).
    """
    x = image_rgb.astype(np.float32, copy=True)
    if given is not None:
        orig_min, orig_meds, used_meds = float(given[0]), list(given[1]), list(given[2])
        x -= orig_min
    else:
        orig_min = float(np.min(x))
        x -= orig_min
        orig_meds = [float(m) for m in channel_medians(x[..., :3])]
        used_meds = list(orig_meds)
        for c in range(3):
            m = orig_meds[c]
            if m != 0:
                used_meds[c] = stretch_median(x[..., c], m, target_median)

    def _band(s):                       # per pixel, in place: no full-frame temporaries
        xb = x[s]
        for c in range(3):
            m = used_meds[c]
            if orig_meds[c] != 0:
                v = xb[..., c]
                xb[..., c] = ((m - 1) * target_median * v) / (
                    m * (target_median + v - 1) - target_median * v
                )
        np.clip(xb, 0, 1, out=xb)

    for_rows(_band, x.shape[0])
    return x, orig_min, orig_meds, used_meds


def unstretch_image_unlinked_rgb(image_rgb: np.ndarray, orig_meds, orig_min: float, was_mono: bool,
                                 used_meds=None, target_median: float = 0.25, exact: bool = True,
                                 inplace: bool = False):
    """
    inplace: write the result over image_rgb (float32) instead of a copy.

    The exact inverse of stretch_image_unlinked_rgb: each channel goes back
    through the curve it was stretched by (used_meds -> target_median).

    exact=False is the old way, kept for comparison only. A channel stretched by
    its own median had its CURRENT median mapped back to that median: a curve
    refitted to the result, which assumes the nets leave the median where it
    was. Tightening the stars of a dense field lowers it (0.25 -> 0.223 on an
    S30 Pro Milky Way mosaic), so those channels came back brighter than the
    nets made them (on that mosaic: sky +0.3 sigma, the light of the brightest
    stars +5 %), while a channel whose stretch stretch_median had bounded
    (used_meds above orig_meds) already took the exact inverse: the channels of
    one image could go back by different rules. Exact for every channel since
    2026-12-22. The bounded case is unchanged (with the refit a full-disc Moon
    came out 50 % brighter, or 80 % darker after aberration correction:
    measured 2026-11-30).
    """
    x = image_rgb.astype(np.float32, copy=not inplace)
    # Read before each channel is rewritten; the channels are independent.
    meds_now = None if exact else channel_medians(x[..., :3])
    t = float(target_median)

    def _band(s):                       # per pixel, in place: no full-frame temporaries
        xb = x[s]
        for c in range(3):
            v = xb[..., c]
            m0 = float(orig_meds[c])
            mu = m0 if used_meds is None else float(used_meds[c])
            if mu > m0 or (exact and mu != 0):
                xb[..., c] = ((t - 1) * mu * v) / (
                    t * (mu + v - 1) - mu * v
                )
            elif not exact:
                m_now = float(meds_now[c])
                if m_now != 0 and m0 != 0:
                    xb[..., c] = ((m_now - 1) * m0 * v) / (
                        m_now * (m0 + v - 1) - m0 * v
                    )
        xb += float(orig_min)
        np.clip(xb, 0, 1, out=xb)

    for_rows(_band, x.shape[0])
    if was_mono:
        x = np.mean(x, axis=2, keepdims=True)
    return x


# ---------------- Auto PSF ----------------

def measure_psf_radius(chunk2d: np.ndarray, default_radius: float = 3.0) -> float:
    if sep is None:
        return default_radius
    try:
        data = chunk2d.astype(np.float32, copy=False)
        bkg = sep.Background(data)
        sub = data - bkg.back()
        rms = bkg.rms()
        if rms.size == 0:
            return default_radius
        objs = sep.extract(sub, 1.5, err=rms)
        radii = []
        for o in objs:
            if o["npix"] < 5:
                continue
            sigma = float(np.sqrt(o["a"] * o["b"]))
            fwhm = sigma * 2.0 * np.sqrt(2.0 * np.log(2.0))
            radii.append(fwhm * 0.5)
        return float(np.median(radii)) if radii else default_radius
    except Exception:
        return default_radius


# _is_device_lost_error, _is_backend_unusable_error, _is_recoverable_batch_error
# and _iter_batch_sizes now live in _backend_guard so that a device loss in any
# Cosmic Clarity engine is visible to all of them. See the import block above.
#
# Note the old _is_recoverable_batch_error listed "887a0005" / "device removed" /
# "device lost" as recoverable — meaning a lost adapter caused the batch loop to
# halve and RE-DISPATCH onto a dead device, three separate times per run.


# ---------------- Model bundle ----------------

@dataclass
class SharpenModels:
    device: Any
    is_onnx: bool
    stellar: Any
    ns1: Any
    ns2: Any
    ns4: Any
    ns8: Any
    ns_cond: Any | None = None
    stellar_cond: bool = False
    correct: Any | None = None
    correct_v2: Any | None = None   # ADD THIS
    torch: Any | None = None


def _pad2d_to_multiple(x: np.ndarray, mult: int = 16, mode: str = "reflect") -> tuple[np.ndarray, int, int]:
    h, w = x.shape
    ph = (mult - (h % mult)) % mult
    pw = (mult - (w % mult)) % mult
    if ph == 0 and pw == 0:
        return x, h, w
    xp = np.pad(x, ((0, ph), (0, pw)), mode=mode)
    return xp, h, w


_MODELS_CACHE: dict[tuple[str, str], SharpenModels] = {}


def load_sharpen_models(use_gpu: bool, status_cb=print) -> SharpenModels:
    backend_tag = "cc_sharpen_ai4"
    is_windows = (os.name == "nt")

    torch = _get_torch(
        prefer_cuda=bool(use_gpu),
        prefer_dml=bool(use_gpu) and (os.name == "nt"),
        status_cb=status_cb,
    )

    ort = _get_ort(status_cb=status_cb)

    # No _check_cuda_in_venv() here. It started a second Python process and
    # imported torch in it on EVERY run (4-5 s on an RTX 3070 Ti), cached
    # models or not, and nothing read its answer: the backend is picked below
    # from the in-process torch.cuda.is_available().

    if use_gpu:
        try:
            cuda_ok = bool(getattr(torch, "cuda", None) and torch.cuda.is_available())
        except Exception:
            cuda_ok = False

        if cuda_ok:
            cache_key = (backend_tag, "cuda")
            if cache_key in _MODELS_CACHE:
                return _MODELS_CACHE[cache_key]
            device = torch.device("cuda")
            models = _load_torch_models(torch, device)
            _MODELS_CACHE[cache_key] = models
            return models


    if use_gpu:
        try:
            # is_available() is True on Intel Macs with a Metal-capable Radeon,
            # but MPS faults on first use there ("Numpy is not available"). The
            # shared gate is Apple-Silicon-only, so Intel falls through to CPU.
            mps_ok = mps_is_usable(torch)
        except Exception:
            mps_ok = False

        if mps_ok:
            cache_key = (backend_tag, "mps")
            if cache_key in _MODELS_CACHE:
                return _MODELS_CACHE[cache_key]
            device = torch.device("mps")
            models = _load_torch_models(torch, device)
            _MODELS_CACHE[cache_key] = models
            return models


    if use_gpu and is_windows and not _dml_disabled() and not _prefer_ort_dml():
        try:
            from setiastro.saspro.runtime_torch import directml_probe_ok
            if not directml_probe_ok(status_cb):
                raise RuntimeError("torch-directml unavailable (subprocess probe failed)")
            import torch_directml
            cache_key = (backend_tag, "dml_torch")
            if cache_key in _MODELS_CACHE:
                return _MODELS_CACHE[cache_key]
            dml = torch_directml.device()
            _ = (torch.ones(1, device=dml) + 1).to("cpu").item()
            models = _load_torch_models(torch, dml)
            _MODELS_CACHE[cache_key] = models
            return models
        except Exception as e:
            # The old bare `except Exception: pass` here threw away every
            # diagnostic about why DirectML declined to come up.
            try:
                status_cb(f"CosmicClarity Sharpen: torch-directml unavailable, falling back. {_safe_exception_str(e)}")
            except Exception:
                pass


    # Also gated on _dml_disabled(): if the adapter just hung under
    # torch-directml it will hang again under ORT on the same workload. Drop the
    # `and not _dml_disabled()` if you'd rather try ORT before CPU.
    if use_gpu and ort is not None and not _dml_disabled():
        try:
            prov = ort.get_available_providers()
        except Exception:
            prov = []
        if "DmlExecutionProvider" in prov:
            cache_key = (backend_tag, "dml_ort")
            if cache_key in _MODELS_CACHE:
                return _MODELS_CACHE[cache_key]
            models = _load_onnx_models(ort)
            _MODELS_CACHE[cache_key] = models
            return models


    cache_key = (backend_tag, "cpu")
    if cache_key in _MODELS_CACHE:
        return _MODELS_CACHE[cache_key]
    device = torch.device("cpu")
    models = _load_torch_models(torch, device)
    _MODELS_CACHE[cache_key] = models
    return models


def _load_onnx_models(ort) -> SharpenModels:
    prov = ["DmlExecutionProvider", "CPUExecutionProvider"]
    R = get_resources()

    def s(path: str):
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        so.inter_op_num_threads = 1
        return ort.InferenceSession(path, sess_options=so, providers=prov)

    stellar  = s(R.CC_STELLAR_NAF_ONNX)
    img_name, psf_name, out_name = _ort_pick_io_names(stellar)
    if psf_name is not None:
        raise RuntimeError("Stellar ONNX unexpectedly has a PSF input.")
    ns_cond = s(R.CC_NS_COND_NAF_ONNX)

    # Correction model — no ONNX export yet, leave as None for ONNX path
    return SharpenModels(
        device="DirectML",
        is_onnx=True,
        stellar=stellar,
        ns1=None, ns2=None, ns4=None, ns8=None,
        ns_cond=ns_cond,
        stellar_cond=False,
        correct=None,
        torch=None,
    )


def _ort_pick_io_names(session) -> tuple[str, Optional[str], str]:
    ins = session.get_inputs()
    out = session.get_outputs()[0].name
    img_name = None
    psf_name = None
    for i in ins:
        shp  = i.shape
        rank = len(shp) if shp is not None else 0
        if rank == 4:
            img_name = i.name
        elif rank in (1, 2):
            psf_name = i.name
    if img_name is None:
        img_name = ins[0].name
    if len(ins) == 1:
        psf_name = None
    elif psf_name is None:
        psf_name = ins[1].name
    return img_name, psf_name, out


def _load_torch_models(torch, device) -> SharpenModels:
    import torch.nn as nn

    # ---- Shared block definitions ----
    class LayerNorm2d(nn.Module):
        def __init__(self, channels, eps=1e-6):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(1, channels, 1, 1))
            self.bias   = nn.Parameter(torch.zeros(1, channels, 1, 1))
            self.eps = eps
        def forward(self, x):
            mean = x.mean(dim=1, keepdim=True)
            var  = (x - mean).pow(2).mean(dim=1, keepdim=True)
            x = (x - mean) / torch.sqrt(var + self.eps)
            return x * self.weight + self.bias

    class SimpleGate(nn.Module):
        def forward(self, x):
            x1, x2 = x.chunk(2, dim=1)
            return x1 * x2

    class GlobalAvgPool2d(nn.Module):
        """Drop-in for nn.AdaptiveAvgPool2d(1). Numerically identical, but avoids
        the adaptive-pool op, a long-standing torch-directml weak spot.
        Parameterless, so state_dict keys are unchanged (sca.1.weight / sca.1.bias)."""
        def forward(self, x):
            return x.mean(dim=(2, 3), keepdim=True)

    class NAFBlock(nn.Module):
        def __init__(self, channels):
            super().__init__()
            self.norm1  = LayerNorm2d(channels)
            self.conv1  = nn.Conv2d(channels, channels * 2, 1, bias=True)
            self.dwconv = nn.Conv2d(channels * 2, channels * 2, 3, padding=1, groups=channels * 2, bias=True)
            self.sg     = SimpleGate()
            self.sca    = nn.Sequential(GlobalAvgPool2d(), nn.Conv2d(channels, channels, 1, bias=True))
            self.conv2  = nn.Conv2d(channels, channels, 1, bias=True)
            self.norm2  = LayerNorm2d(channels)
            self.ffn1   = nn.Conv2d(channels, channels * 2, 1, bias=True)
            self.ffn2   = nn.Conv2d(channels, channels, 1, bias=True)
            self.beta   = nn.Parameter(torch.zeros(1, channels, 1, 1))
            self.gamma  = nn.Parameter(torch.zeros(1, channels, 1, 1))

        def forward(self, x):
            y = self.norm1(x); y = self.conv1(y); y = self.dwconv(y)
            y = self.sg(y);    y = y * self.sca(y); y = self.conv2(y)
            x = x + y * self.beta
            y = self.norm2(x); y = self.ffn1(y); y = self.sg(y); y = self.ffn2(y)
            x = x + y * self.gamma
            return x

    # ---- Sharpening model (unchanged) ----
    class NAFNetSharpen(nn.Module):
        def __init__(self, in_ch=3, out_ch=3, width=32,
                     enc_blk_nums=(2,4,6,8), dec_blk_nums=(2,2,2,2),
                     middle_blk_num=4, residual_out=True, clamp_out=False):
            super().__init__()
            self.intro    = nn.Conv2d(in_ch, width, 3, padding=1, bias=True)
            self.encoders = nn.ModuleList()
            self.downs    = nn.ModuleList()
            self.decoders = nn.ModuleList()
            self.ups      = nn.ModuleList()
            ch = width
            for n in enc_blk_nums:
                self.encoders.append(nn.Sequential(*[NAFBlock(ch) for _ in range(n)]))
                self.downs.append(nn.Conv2d(ch, ch * 2, 2, stride=2, bias=True))
                ch *= 2
            self.middle = nn.Sequential(*[NAFBlock(ch) for _ in range(middle_blk_num)])
            for n in dec_blk_nums:
                self.ups.append(nn.Sequential(nn.Conv2d(ch, ch * 2, 1, bias=True), nn.PixelShuffle(2)))
                ch //= 2
                self.decoders.append(nn.Sequential(*[NAFBlock(ch) for _ in range(n)]))
            self.ending       = nn.Conv2d(width, out_ch, 3, padding=1, bias=True)
            self.residual_out = bool(residual_out)
            self.clamp_out    = bool(clamp_out)

        def forward_delta(self, x):
            x = self.intro(x); skips = []
            for enc, down in zip(self.encoders, self.downs):
                x = enc(x); skips.append(x); x = down(x)
            x = self.middle(x)
            for up, dec in zip(self.ups, self.decoders):
                x = up(x)
                sk = skips.pop()
                if x.shape != sk.shape:
                    x = x[:, :, :sk.shape[2], :sk.shape[3]]
                x = x + sk
                x = dec(x)
            return self.ending(x)

        def forward(self, x):
            delta = self.forward_delta(x)
            if self.residual_out:
                if x.shape != delta.shape:
                    x = x[:, :, :delta.shape[2], :delta.shape[3]]
                y = x + delta
            else:
                y = delta
            if self.clamp_out:
                y = y.clamp(0.0, 1.0)
            return y

    class NAFNetSharpenPSF(NAFNetSharpen):
        def __init__(self, **kw):
            super().__init__(in_ch=4, out_ch=3, **kw)
        def forward(self, x_rgb, psf_t):
            b, _, h, w = x_rgb.shape
            psf_map = psf_t.view(b, 1, 1, 1).expand(b, 1, h, w)
            x4 = torch.cat([x_rgb, psf_map], dim=1)
            delta = self.forward_delta(x4)
            if self.residual_out:
                res = x_rgb
                if res.shape != delta.shape:
                    res = res[:, :, :delta.shape[2], :delta.shape[3]]
                y = res + delta
            else:
                y = delta
            if self.clamp_out:
                y = y.clamp(0.0, 1.0)
            return y
    # ---- Aberration correction model ----
    # Identical U-Net family but middle_blk_num=6 and trained for PSF correction.
    # Loaded from deep_correct_stellar_AI4.deploy.pth (or .pth).
    class NAFNetCorrect(nn.Module):
        """
        Stellar aberration correction model.
        Residual output: corrected = input + delta.
        middle_blk_num=6 — extra capacity for cross-channel PSF reasoning.
        Accepts RGB input; also handles mono (triplicated channel) transparently.
        """
        def __init__(self, in_ch=3, out_ch=3, width=32,
                     enc_blk_nums=(2,4,6,8), dec_blk_nums=(2,2,2,2),
                     middle_blk_num=6, residual_out=True):
            super().__init__()
            self.intro    = nn.Conv2d(in_ch, width, 3, padding=1, bias=True)
            self.encoders = nn.ModuleList()
            self.downs    = nn.ModuleList()
            self.decoders = nn.ModuleList()
            self.ups      = nn.ModuleList()
            ch = width
            for n in enc_blk_nums:
                self.encoders.append(nn.Sequential(*[NAFBlock(ch) for _ in range(n)]))
                self.downs.append(nn.Conv2d(ch, ch * 2, 2, stride=2, bias=True))
                ch *= 2
            self.middle = nn.Sequential(*[NAFBlock(ch) for _ in range(middle_blk_num)])
            for n in dec_blk_nums:
                self.ups.append(nn.Sequential(nn.Conv2d(ch, ch * 2, 1, bias=True), nn.PixelShuffle(2)))
                ch //= 2
                self.decoders.append(nn.Sequential(*[NAFBlock(ch) for _ in range(n)]))
            self.ending       = nn.Conv2d(width, out_ch, 3, padding=1, bias=True)
            self.residual_out = bool(residual_out)

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            x0 = x; y = self.intro(x); skips = []
            for enc, down in zip(self.encoders, self.downs):
                y = enc(y); skips.append(y); y = down(y)
            y = self.middle(y)
            for up, dec in zip(self.ups, self.decoders):
                y = up(y)
                sk = skips.pop()
                if y.shape != sk.shape:
                    y = y[:, :, :sk.shape[2], :sk.shape[3]]
                y = y + sk
                y = dec(y)
            delta = self.ending(y)
            if self.residual_out:
                if x0.shape != delta.shape:
                    x0 = x0[:, :, :delta.shape[2], :delta.shape[3]]
                return x0 + delta
            return delta

    R = get_resources()

    def m_naf_rgb(path: str, cfg: dict):
        net = NAFNetSharpen(**cfg, residual_out=True, clamp_out=False)
        sd  = torch.load(path, map_location="cpu", weights_only=False)
        net.load_state_dict(sd)
        net.eval()
        return net.to(device)

    def m_naf_psf(path: str, cfg: dict):
        net = NAFNetSharpenPSF(**cfg, residual_out=True, clamp_out=False)
        sd  = torch.load(path, map_location="cpu", weights_only=False)
        net.load_state_dict(sd)
        net.eval()
        return net.to(device)

    def m_naf_correct(path: str, cfg: dict):
        net = NAFNetCorrect(**cfg, residual_out=True)
        # deploy checkpoint wraps weights under "model_state_dict"
        raw = torch.load(path, map_location="cpu", weights_only=False)
        sd  = raw.get("model_state_dict", raw)
        net.load_state_dict(sd)
        net.eval()
        return net.to(device)

    # Stellar sharpening model
    stellar_path = getattr(R, "CC_S_PTH", None)
    if not stellar_path or not os.path.exists(stellar_path):
        raise RuntimeError("Sharpen: CC_S_PTH (stellar NAFNet) not found.")
    stellar = m_naf_rgb(stellar_path, _SCOND_NAFNET)

    # Non-stellar PSF-aware model
    ns_path = getattr(R, "CC_NS_PTH", None)
    if not ns_path or not os.path.exists(ns_path):
        raise RuntimeError("Sharpen: CC_NS_PTH (nonstellar PSF NAFNet) not found.")
    ns_cond = m_naf_psf(ns_path, _NSCOND_NAFNET)

    # Aberration correction model (optional — graceful degradation if absent)
    correct = None
    correct_path = getattr(R, "CC_C_PTH", None)
    if correct_path and os.path.exists(correct_path):
        try:
            correct = m_naf_correct(correct_path, _CORRECT_NAFNET)
        except Exception as e:
            correct = None
    # V2 aberration correction model
    correct_v2 = None
    correct_v2_path = getattr(R, "CC_C2_PTH", None)
    if correct_v2_path and os.path.exists(correct_v2_path):
        try:
            correct_v2 = m_naf_correct(correct_v2_path, _CORRECT_NAFNET)
        except Exception as e:
            correct_v2 = None
    # Local channel attention (TLC, see _tlc.py) on the sharpening nets only; the
    # correction nets keep the global mean on 256 px tiles (_correct_tiling).
    _apply_tlc((stellar, ns_cond), _TLC_WINDOW)
    return SharpenModels(
        device=device,
        is_onnx=False,
        stellar=stellar,
        ns1=None, ns2=None, ns4=None, ns8=None,
        ns_cond=ns_cond,
        stellar_cond=False,
        correct=correct,
        correct_v2=correct_v2,   # ADD THIS
        torch=torch,
    )

# ---------------- Inference helpers ----------------

# Correct V2 runs without TLC (_tlc.py), so it keeps the tile size its global
# channel-attention mean was trained on: bigger tiles flipped whole tiles, and
# Correct + Sharpen at 1024 px tiles went wrong on Frank's M82 (2026-12-04).
_CORRECT_MAX_CHUNK = 256


def _correct_tiling(chunk_size: int, overlap: int) -> tuple[int, int]:
    """Tile size and overlap for the correction pass: at most 256 px, the overlap
    keeping its share of the tile (1024 / 256 -> 256 / 64)."""
    chunk_size, overlap = int(chunk_size), int(overlap)
    if chunk_size <= _CORRECT_MAX_CHUNK:
        return chunk_size, overlap
    return _CORRECT_MAX_CHUNK, int(round(overlap * _CORRECT_MAX_CHUNK / chunk_size))


def _chunk_coords_with_overlap(H: int, W: int, chunk_size: int, overlap: int):
    step = chunk_size - overlap
    out = []
    for i in range(0, H, step):
        for j in range(0, W, step):
            ei = min(i + chunk_size, H)
            ej = min(j + chunk_size, W)
            if ei <= i or ej <= j:
                continue
            is_edge = (i == 0) or (j == 0) or (ei >= H) or (ej >= W)
            out.append((i, j, ei, ej, is_edge))
    return out


def _recommended_batch_size(
    models: SharpenModels,
    chunk_size: int,
    *,
    psf: bool = False,
    execution_mode: str = "auto",
    batch_size_override: int = 0,
) -> int:
    if batch_size_override and batch_size_override > 0:
        return int(batch_size_override)
    if execution_mode == "compatibility":
        return 1
    if models.is_onnx:
        return 1
    dev = _device_type(models.device)
    # The stellar and non-stellar passes share one batch size. Under fp16
    # autocast cuDNN compiles kernels for each new input shape, ~3.5 s apiece
    # on an RTX 3070 Ti and again every session; the two nets share their conv
    # shapes, so a common batch halves those compiles. The non-stellar sizes
    # were kept: per-tile time is the same at 12 and 16 (12 ms, measured) and
    # 12 needs 250 MB less VRAM.
    if dev == "cuda":
        if chunk_size <= 256:  return 12
        if chunk_size <= 384:  return 6
        if chunk_size <= 512:  return 3
        return 2
    if dev == "mps":
        if chunk_size <= 256:  return 3
        return 2
    if dev == "dml":
        # Explicit, not incidental. DirectML has no autocast (fp32 only) and is
        # watchdogged by TDR; one oversized dispatch loses the device for good.
        # Batch is already floored at 1 here, so the real lever on this engine is
        # chunk_size — see _cap_chunk_size_for_device in _sharpen_plane.
        return 1
    return 1


def _batch_target_hw(orig_shapes) -> tuple[int, int]:
    """(H, W) a batch is padded to: its largest tile, rounded up to a multiple
    of 16 so the U-Net's stride-2 stages stay aligned. Shared by the inference
    loops and _planned_batch_shapes, so a warm-up builds exactly their shapes."""
    target_h = max(int(sh[0]) for sh in orig_shapes)
    target_w = max(int(sh[1]) for sh in orig_shapes)
    return ((target_h + 15) // 16) * 16, ((target_w + 15) // 16) * 16


def _planned_batch_shapes(tile_shapes, batch_size: int) -> set:
    """The (B, H, W) inputs _infer_chunks_batched / _infer_chunks_psf_batched
    feed the net for these tiles: each batch padded by _batch_target_hw, and a
    short last batch filled to batch_size (fill_batch) when there is more than
    one batch."""
    n = len(tile_shapes)
    bs = max(1, int(batch_size))
    out = set()
    for s in range(0, n, bs):
        batch = tile_shapes[s:s + bs]
        out.add(((bs if n > bs else len(batch)),) + _batch_target_hw(batch))
    return out


def warm_up(image_hw, *, use_gpu: bool = True, mode: str = "Both", chunk_size: int = 256,
            overlap: int = 64, execution_mode: str = "auto", batch_size_override: int = 0,
            stellar_correct_mode: str = "sharpen_only", correct_model_version: str = "V2 (latest)",
            should_stop=lambda: False) -> int:
    """
    Load the models and build the fp16 kernels a sharpen run on an image this
    size will use, so the run itself finds them ready. Run it on the GPU
    thread (warmup.py does): kernels built on any other thread are not reused.
    Mirrors sharpen_image_array (16 px border) and _sharpen_plane (tile grid,
    batch size). Returns the number of input shapes warmed.
    """
    models = load_sharpen_models(use_gpu=bool(use_gpu), status_cb=lambda s: None)
    if models.is_onnx or _device_type(models.device) != "cuda":
        return 0                      # the per-shape compile is cuDNN's
    torch, dev = models.torch, models.device

    if execution_mode == "compatibility":
        chunk_size = min(int(chunk_size), 256)
    chunk = _cap_chunk_size_for_device(dev, max(64, min(1024, int(chunk_size))))
    overlap = seam_safe_overlap(chunk, overlap)
    H, W = int(image_hw[0]) + 32, int(image_hw[1]) + 32
    tiles = [(ei - i, ej - j) for (i, j, ei, ej, _) in _chunk_coords_with_overlap(H, W, chunk, overlap)]

    # (net, takes a PSF input, built from one plane expanded to 3 channels, chunk, tiles)
    nets = []
    scm = str(stellar_correct_mode).lower()
    if scm in ("correct_only", "correct_sharpen"):    # _correct_rgb_image's pre-pass
        ver = str(correct_model_version).lower()
        corr = (models.correct_v2 if ("v2" in ver and models.correct_v2 is not None)
                else (models.correct if models.correct is not None else models.correct_v2))
        if corr is not None:
            c_chunk, c_ov = _correct_tiling(chunk, overlap)
            c_ov = seam_safe_overlap(c_chunk, c_ov)
            c_tiles = [(ei - i, ej - j) for (i, j, ei, ej, _) in _chunk_coords_with_overlap(H, W, c_chunk, c_ov)]
            nets.append((corr, False, False, c_chunk, c_tiles))
    if scm != "correct_only":
        if mode in ("Stellar Only", "Both"):
            nets.append((models.stellar, False, True, chunk, tiles))
        if mode in ("Non-Stellar Only", "Both") and models.ns_cond is not None:
            nets.append((models.ns_cond, True, True, chunk, tiles))
    done = 0
    for net, psf, expanded, net_chunk, net_tiles in nets:
        bs = _recommended_batch_size(models, net_chunk, psf=psf, execution_mode=execution_mode,
                                     batch_size_override=batch_size_override)
        for B, h, w in sorted(_planned_batch_shapes(net_tiles, bs)):
            if should_stop():
                return done
            # Built the way the loops build theirs: the mono loops expand one
            # (B,1,H,W) plane to 3 channels, the correction loop passes RGB.
            if expanded:
                x = torch.zeros((B, 1, h, w), device=dev, dtype=torch.float32).expand(-1, 3, -1, -1)
            else:
                x = torch.zeros((B, 3, h, w), device=dev, dtype=torch.float32)
            with torch.no_grad(), _autocast_context(torch, dev):
                if psf:
                    net(x, torch.full((B, 1), 0.5, device=dev, dtype=torch.float32))
                else:
                    net(x)
            torch.cuda.synchronize()
            done += 1
    return done


def _encode_psf_log2_0_1(psf: float, psf_min: float = 1.0, psf_max: float = 8.0) -> float:
    t = (math.log2(psf) - math.log2(psf_min)) / (math.log2(psf_max) - math.log2(psf_min))
    return float(np.clip(t, 0.0, 1.0))

def _infer_chunks_batched_rgb(
    models: SharpenModels,
    model: Any,
    chunks_hwc: list[np.ndarray],  # each is HxWx3 float32
    batch_size: int,
    *,
    progress_cb: Optional[Callable[[int, int], bool]] = None,
    progress_done_start: int = 0,
    progress_total: int = 0,
) -> list[np.ndarray]:
    """Like _infer_chunks_batched but input/output are HxWx3 (RGB) not HxW (mono)."""
    if not chunks_hwc:
        return []

    if progress_total <= 0:
        progress_total = len(chunks_hwc)

    torch = models.torch
    dev   = models.device
    last_err = None

    for bs in _iter_batch_sizes(batch_size):
        try:
            outputs: list[np.ndarray] = [None] * len(chunks_hwc)

            done = 0
            for s in range(0, len(chunks_hwc), bs):
                batch = chunks_hwc[s:s + bs]

                orig_shapes = [(c.shape[0], c.shape[1]) for c in batch]
                target_h, target_w = _batch_target_hw(orig_shapes)

                # Build (B, 3, H, W) tensor
                padded = []
                for ch in batch:
                    c = np.asarray(ch, np.float32)
                    ph = target_h - c.shape[0]
                    pw = target_w - c.shape[1]
                    if ph > 0 or pw > 0:
                        c = np.pad(c, ((0, ph), (0, pw), (0, 0)), mode="reflect")
                    padded.append(np.ascontiguousarray(np.transpose(c, (2, 0, 1))))  # HWC->CHW

                arr = fill_batch(np.stack(padded, axis=0),
                                 bs, len(chunks_hwc))        # (B, 3, H, W)
                t = np_to_torch(arr, device=dev, dtype=torch.float32, torch=torch)

                with torch.no_grad(), _autocast_context(torch, dev):
                    y = model(t)                          # (B, 3, H, W)
                    y = torch_to_np(y[:len(batch)].detach().float())   # not the fill

                for bi in range(len(batch)):
                    oh, ow = orig_shapes[bi]
                    tile_out = np.transpose(
                        y[bi, :, :oh, :ow], (1, 2, 0)
                    ).astype(np.float32, copy=False)
                    if not np.isfinite(tile_out).all():
                        # Re-run this tile in full float32 without autocast
                        single = np.ascontiguousarray(
                            np.transpose(chunks_hwc[s + bi], (2, 0, 1))[np.newaxis]
                        )
                        t_single = np_to_torch(single, device=dev, dtype=torch.float32, torch=torch)
                        with torch.no_grad():
                            y_single = torch_to_np(model(t_single).detach().float())
                        tile_out = np.transpose(
                            y_single[0, :, :oh, :ow], (1, 2, 0)
                        ).astype(np.float32, copy=False)
                        if not np.isfinite(tile_out).all():
                            tile_out = chunks_hwc[s + bi][:oh, :ow].astype(np.float32, copy=False)
                    outputs[s + bi] = tile_out

                done += len(batch)
                _tick(progress_cb, progress_done_start + done, progress_total)

            return outputs

        except EngineCancelled:
            raise
        except Exception as e:
            last_err = e
            if _is_device_lost_error(e):
                # Do NOT shrink the batch — that would re-dispatch onto a device
                # that no longer exists.
                raise DeviceLostError(_safe_exception_str(e)) from e
            if bs == 1 or not _is_recoverable_batch_error(e):
                break

    if last_err is not None and _is_device_lost_error(last_err):
        raise DeviceLostError(_safe_exception_str(last_err)) from last_err
    raise last_err

def _infer_chunk_psf(models: SharpenModels, model: Any, chunk2d: np.ndarray, psf01: float) -> np.ndarray:
    torch = models.torch
    dev   = models.device
    chunk2d = np.asarray(chunk2d, np.float32)
    t = np_to_torch(np.ascontiguousarray(chunk2d), device=dev, dtype=torch.float32, torch=torch).unsqueeze(0).unsqueeze(0)
    t_rgb = t.expand(-1, 3, -1, -1)
    psf_t = torch.tensor([[float(psf01)]], dtype=torch.float32, device=dev)
    with torch.no_grad(), _autocast_context(torch, dev):
        y = model(t_rgb, psf_t)
        y = torch_to_np(y[:, 0].detach().float())[0]
    return y.astype(np.float32, copy=False)


def _infer_chunk_psf_onnx(models: SharpenModels, session: Any, chunk2d: np.ndarray, psf01: float) -> np.ndarray:
    inp = np.asarray(chunk2d, np.float32)[np.newaxis, np.newaxis, :, :]
    inp = np.tile(inp, (1, 3, 1, 1))
    name_img, name_psf, name_out = _ort_pick_io_names(session)
    if name_psf is None:
        raise RuntimeError("PSF-conditional ONNX model expected 2 inputs, but only 1 found.")
    psf = np.array([[float(psf01)]], dtype=np.float32)
    out = session.run([name_out], {name_img: inp, name_psf: psf})[0]
    if out.ndim == 4:   y = out[0, 0]
    elif out.ndim == 3: y = out[0]; y = y[0] if y.shape[0] in (1, 3) else y
    else: raise RuntimeError(f"Unexpected ONNX output shape: {out.shape}")
    return y.astype(np.float32, copy=False)


def _infer_chunks_batched(
    models: SharpenModels,
    model: Any,
    chunks2d: list[np.ndarray],
    batch_size: int,
    *,
    progress_cb: Optional[Callable[[int, int], bool]] = None,
    progress_done_start: int = 0,
    progress_total: int = 0,
) -> list[np.ndarray]:
    if not chunks2d:
        return []

    if progress_total <= 0:
        progress_total = len(chunks2d)

    if models.is_onnx:
        outputs = []
        for idx, ch in enumerate(chunks2d, start=1):
            outputs.append(_infer_chunk(models, model, ch))
            _tick(progress_cb, progress_done_start + idx, progress_total)
        return outputs

    torch = models.torch
    dev = models.device
    last_err = None

    for bs in _iter_batch_sizes(batch_size):
        try:
            outputs: list[np.ndarray] = [None] * len(chunks2d)  # type: ignore

            done = 0
            for s in range(0, len(chunks2d), bs):
                batch = chunks2d[s:s + bs]

                orig_shapes = [(np.asarray(ch, np.float32).shape) for ch in batch]
                target_h, target_w = _batch_target_hw(orig_shapes)

                padded = []
                for ch in batch:
                    c = np.asarray(ch, np.float32)
                    ph = target_h - c.shape[0]
                    pw = target_w - c.shape[1]
                    if ph > 0 or pw > 0:
                        c = np.pad(c, ((0, ph), (0, pw)), mode="reflect")
                    padded.append(np.ascontiguousarray(c))

                arr = fill_batch(np.stack(padded, axis=0)[:, None, :, :],
                                 bs, len(chunks2d))      # (B,1,H,W)
                t = np_to_torch(arr, device=dev, dtype=torch.float32, torch=torch)
                t_rgb = t.expand(-1, 3, -1, -1)

                with torch.no_grad(), _autocast_context(torch, dev):
                    y = model(t_rgb)
                    y = torch_to_np(y[:len(batch), 0].detach().float())   # not the fill

                for bi, out_ch in enumerate(y):
                    oh, ow = orig_shapes[bi]
                    tile_out = out_ch[:oh, :ow].astype(np.float32, copy=False)
                    if not np.isfinite(tile_out).all():
                        # Re-run this tile in full float32 without autocast
                        c = np.asarray(chunks2d[s + bi], np.float32)
                        t_single = np_to_torch(
                            np.ascontiguousarray(c)[np.newaxis, np.newaxis],
                            device=dev, dtype=torch.float32, torch=torch,
                        )
                        t_rgb = t_single.expand(-1, 3, -1, -1)
                        with torch.no_grad():
                            y_single = model(t_rgb)
                            y_single = torch_to_np(y_single[:, 0].detach().float())[0]
                        tile_out = y_single[:oh, :ow].astype(np.float32, copy=False)
                        if not np.isfinite(tile_out).all():
                            tile_out = chunks2d[s + bi][:oh, :ow].astype(np.float32, copy=False)
                    outputs[s + bi] = tile_out

                done += len(batch)
                _tick(progress_cb, progress_done_start + done, progress_total)

            return outputs

        except EngineCancelled:
            raise
        except Exception as e:
            last_err = e
            if bs == 1 or not _is_recoverable_batch_error(e):
                break

    raise last_err


def _infer_chunks_psf_batched(
    models: SharpenModels,
    model: Any,
    chunks2d: list[np.ndarray],
    psf01_list: list[float],
    batch_size: int,
    *,
    progress_cb: Optional[Callable[[int, int], bool]] = None,
    progress_done_start: int = 0,
    progress_total: int = 0,
) -> list[np.ndarray]:
    if not chunks2d:
        return []

    if progress_total <= 0:
        progress_total = len(chunks2d)

    if models.is_onnx:
        outputs = []
        for idx, (ch, psf01) in enumerate(zip(chunks2d, psf01_list), start=1):
            outputs.append(_infer_chunk_psf_onnx(models, model, ch, psf01))
            _tick(progress_cb, progress_done_start + idx, progress_total)
        return outputs

    torch = models.torch
    dev = models.device
    last_err = None

    for bs in _iter_batch_sizes(batch_size):
        try:
            outputs: list[np.ndarray] = [None] * len(chunks2d)  # type: ignore

            done = 0
            for s in range(0, len(chunks2d), bs):
                batch       = chunks2d[s:s + bs]
                psf_batch   = psf01_list[s:s + bs]

                orig_shapes = [(np.asarray(ch, np.float32).shape) for ch in batch]
                target_h, target_w = _batch_target_hw(orig_shapes)

                padded = []
                for ch in batch:
                    c = np.asarray(ch, np.float32)
                    ph = target_h - c.shape[0]
                    pw = target_w - c.shape[1]
                    if ph > 0 or pw > 0:
                        c = np.pad(c, ((0, ph), (0, pw)), mode="reflect")
                    padded.append(np.ascontiguousarray(c))

                arr = fill_batch(np.stack(padded, axis=0)[:, None, :, :],
                                 bs, len(chunks2d))      # (B,1,H,W)
                psf_arr = fill_batch(np.array([[p] for p in psf_batch], dtype=np.float32),
                                     bs, len(chunks2d))  # (B,1)

                t     = np_to_torch(arr, device=dev, dtype=torch.float32, torch=torch)
                t_rgb = t.expand(-1, 3, -1, -1)
                psf_t = np_to_torch(psf_arr, device=dev, dtype=torch.float32, torch=torch)

                with torch.no_grad(), _autocast_context(torch, dev):
                    y = model(t_rgb, psf_t)
                    y = torch_to_np(y[:len(batch), 0].detach().float())   # not the fill

                for bi, out_ch in enumerate(y):
                    oh, ow = orig_shapes[bi]
                    outputs[s + bi] = out_ch[:oh, :ow].astype(np.float32, copy=False)

                done += len(batch)
                _tick(progress_cb, progress_done_start + done, progress_total)

            return outputs

        except EngineCancelled:
            raise
        except Exception as e:
            last_err = e
            if bs == 1 or not _is_recoverable_batch_error(e):
                break

    raise last_err


def _infer_chunk(models: SharpenModels, model: Any, chunk2d: np.ndarray) -> np.ndarray:
    """Returns 2D float32 (same shape as input chunk)."""
    chunk2d = np.asarray(chunk2d, np.float32)

    if models.is_onnx:
        inp = chunk2d[np.newaxis, np.newaxis, :, :].astype(np.float32)
        inp = np.repeat(inp, 3, axis=1)
        name_img, name_psf, name_out = _ort_pick_io_names(model)
        feeds = {name_img: inp}
        if name_psf is not None:
            feeds[name_psf] = np.array([[0.5]], dtype=np.float32)
        out = model.run([name_out], feeds)[0]
        if out.ndim == 4:   y = out[0, 0]
        elif out.ndim == 3: y = out[0]; y = y[0] if y.shape[0] in (1, 3) else y
        else: raise RuntimeError(f"Unexpected ONNX output shape: {out.shape}")
        return y.astype(np.float32, copy=False)

    torch = models.torch
    dev   = models.device
    t     = np_to_torch(np.ascontiguousarray(chunk2d), device=dev, dtype=torch.float32, torch=torch).unsqueeze(0).unsqueeze(0)
    t_rgb = t.expand(-1, 3, -1, -1)

    with torch.no_grad(), _autocast_context(torch, dev):
        y = model(t_rgb)
        y = torch_to_np(y[:, 0].detach().float())[0]

    return y.astype(np.float32, copy=False)


# ────────────────────────────────────────────────────────────────────────────
# Aberration correction — RGB tiled inference
#
# Operates on a full HxWx3 float32 image using Hanning-weighted blending.
# For mono images (triplicated channels) the correction is purely geometric
# so the output is meaningful and consistent.
# ────────────────────────────────────────────────────────────────────────────

# Correct V1 and V2 replace a tile whose level (the mean of its channels) is
# under about 0.072 in the pass's normalized space with a flat background near
# 0.29, stars and all. Synthetic 256 px tiles at 0.0-0.070 came out at
# 0.28-0.30, noisy or not; from 0.075 up they moved by 0.001 at most
# (2026-12-05). One curve for the whole image (below) leaves the darkest parts
# of a frame under that line: the dark nebula in Frank's Ha came out as whole
# bright tiles (33 of 300). The per-tile normalization used before 2026-11-30
# put every tile's median near 0.12, so it never got there.
_CORRECT_DARK_FLOOR = 0.10
# Larger than any level change the nets make on their own (<= 0.002 on a
# deep-sky tile) and smaller than the flattening (0.18 or more).
_CORRECT_TILE_JUMP = 0.03


def _dark_area_lift(norm: np.ndarray, floor: float, block: int = 32) -> Optional[np.ndarray]:
    """Additive (H, W) lift that puts every dark area of `norm` (the correction
    pass's normalized HxWx3 input) at `floor` or above, or None when nothing is
    below it. Built from 32 px block medians of the channel mean, grown by two
    blocks and smoothed: flat inside a dark area, easing out over about 100 px.
    One field for the whole image, so overlapping tiles still see the same
    pixels, and taking it off after stitching is exact."""
    import cv2
    H, W = norm.shape[:2]
    step = 4
    n = block // step
    lvl = norm[::step, ::step, :3].mean(axis=2)
    hb, wb = -(-lvl.shape[0] // n), -(-lvl.shape[1] // n)
    lvl = np.pad(lvl, ((0, hb * n - lvl.shape[0]), (0, wb * n - lvl.shape[1])), mode="edge")
    med = np.median(lvl.reshape(hb, n, wb, n), axis=(1, 3)).astype(np.float32)
    need = np.maximum(np.float32(floor) - med, np.float32(0))
    if not np.any(need > 0):
        return None
    need = cv2.dilate(need, np.ones((5, 5), np.uint8))
    need = cv2.GaussianBlur(need, (0, 0), 2.0)
    lift = cv2.resize(need, (wb * block, hb * block), interpolation=cv2.INTER_LINEAR)
    return np.ascontiguousarray(lift[:H, :W])


def _tile_level(t: np.ndarray, border: int = 16) -> float:
    """Median of the channel mean over a tile's interior, every 4th pixel."""
    h, w = t.shape[:2]
    b = min(border, h // 4, w // 4)
    return float(np.median(t[b:h - b:4, b:w - b:4, :3].mean(axis=2)))


def _correct_rgb_image(
    models: SharpenModels,
    image_rgb: np.ndarray,
    chunk_size: int = 256,
    overlap: int = 64,
    execution_mode: str = "auto",
    batch_size_override: int = 0,
    correct_model: Any = None,
    conservative_compression: bool = False,   # ADD THIS
    progress_cb: Optional[Callable[[int, int], bool]] = None,
    progress_done_start: int = 0,
    progress_total: int = 0,
    status_cb: Optional[Callable[[str], Any]] = None,
) -> np.ndarray:
    active_model = correct_model if correct_model is not None else models.correct
    if active_model is None:
        return image_rgb
    H, W = image_rgb.shape[:2]
    chunk_size = max(64, min(1024, int(chunk_size)))
    chunk_size = _cap_chunk_size_for_device(models.device, chunk_size)
    chunk_size, overlap = _correct_tiling(chunk_size, overlap)
    overlap    = seam_safe_overlap(chunk_size, overlap)    # after the re-tiling, which shrinks it
    WHITE_COMPRESS = 0.75 if conservative_compression else 0.95

    coords = _chunk_coords_with_overlap(H, W, chunk_size, overlap)
    total  = len(coords)

    if progress_total <= 0:
        progress_total = total

    batch_size = _recommended_batch_size(
        models, chunk_size,
        psf=False,
        execution_mode=execution_mode,
        batch_size_override=batch_size_override,
    )

    # One normalization for the whole image, undone exactly after stitching.
    #
    # It used to be done per tile: each tile's median went to 0.1, and after
    # the model each tile's output median was mapped back to that tile's input
    # median. Every tile then had its own curve, and on a full-disc Moon or
    # planet the tiles showed (wyrlyn, 2026-11-30). A tile of black sky (median
    # 0) was stretched without limit and never mapped back, which turned Saturn
    # into a white blob on grey tiles. A tile whose output passed 1.0 was
    # divided by its own peak, which dimmed it against its neighbours around a
    # bright core.
    #
    # The forward map is the same as before for an ordinary tile: median to
    # 0.1 (capped at 0.5), pedestal, white compression. Now there is one median
    # for the whole image, bounded by stretch_median so a disc is not pushed
    # into the top of the range. The flux-preserving overflow above 1.0 clips.
    # The tiles are crops of one normalized image, so their curves agree.
    #
    # Measured 2026-11-30 on IC 1805, a Dwarf M31 master and a crop of the M31
    # core: the net moves a deep-sky tile's median by at most 0.0008 here, so
    # nothing per tile is needed to undo it. Full-disc images, where it lifts
    # a black sky a lot, do not get this pass (sharpen_image_array).
    TARGET_MED = 0.10
    PEDESTAL = 0.05
    norm = np.clip(image_rgb[..., :3], 0.0, 1.0).astype(np.float32, copy=False)
    med = float(np.median(_sample(norm)))
    m = float(np.clip(stretch_median(norm, med, TARGET_MED), 0.01, 0.50))
    k = np.float32((1.0 - m) / (9.0 * m))     # k v / ((k-1) v + 1) takes m to 0.1

    den = norm * (k - 1)                      # in place from here: no full-size temporaries
    den += 1
    norm *= k
    norm /= den
    del den
    norm += PEDESTAL
    norm /= 1.0 + PEDESTAL
    black = float(np.min(norm))
    norm -= black
    norm *= WHITE_COMPRESS
    norm += black

    # Dark areas go up to _CORRECT_DARK_FLOOR for the net and come back down
    # after stitching. Frames without dark areas are not touched.
    lift = _dark_area_lift(norm, _CORRECT_DARK_FLOOR)
    if lift is not None:
        norm += lift[..., None]

    chunks_hwc = [norm[i:ei, j:ej, :] for (i, j, ei, ej, _) in coords]

    inferred = _infer_chunks_batched_rgb(
        models, active_model, chunks_hwc, batch_size=batch_size,
        progress_cb=(lambda done, tot: progress_cb(progress_done_start + done, progress_total))
                    if progress_cb is not None else None,
        progress_done_start=0,
        progress_total=total,
    )

    # A tile the net still flattened keeps its input: an uncorrected tile
    # beats a bright block.
    kept = 0
    for n, (tile_in, tile_out) in enumerate(zip(chunks_hwc, inferred)):
        if _tile_level(tile_out) - _tile_level(tile_in) > _CORRECT_TILE_JUMP:
            inferred[n] = np.array(tile_in, dtype=np.float32)
            kept += 1
    if kept and status_cb is not None:
        try:
            status_cb(f"Aberration correction: {kept} of {total} tiles came out flattened and were left uncorrected.")
        except Exception:
            pass
    del chunks_hwc, norm

    # Stitch each channel separately using the existing stitcher
    out = np.empty((H, W, 3), dtype=np.float32)
    for c in range(3):
        out_chunks = []
        for (i, j, ei, ej, is_edge), tile_hwc in zip(coords, inferred):
            out_chunks.append((tile_hwc[..., c], i, j, is_edge))
        out[..., c] = stitch_chunks_ignore_border(out_chunks, (H, W), border_size=16)
    if lift is not None:
        out -= lift[..., None]
        del lift

    # Exact inverse: white compression, pedestal, then the median curve.
    out -= black
    out /= WHITE_COMPRESS
    out += black
    out *= 1.0 + PEDESTAL
    out -= PEDESTAL
    np.clip(out, 0.0, 1.0, out=out)
    den = out * (1 - k)
    den += k
    out /= den
    del den
    np.clip(out, 0.0, 1.0, out=out)
    return out


# ---------------- Main API ----------------
@dataclass
class SharpenParams:
    mode: str
    stellar_amount: float
    nonstellar_amount: float
    nonstellar_strength: float
    sharpen_channels_separately: bool
    auto_detect_psf: bool
    use_gpu: bool
    chunk_size: int = 256
    overlap: int = 64
    temp_stretch: bool = False
    target_median: float = 0.25
    execution_mode: str = "auto"
    batch_size_override: int = 0
    stellar_correct_mode: str = "sharpen_only"
    correct_model_version: str = "V2 (latest)"   # ADD THIS
    correct_conservative: bool = False    


@keeps_nodata      # 0.0 = no-data stays out of the stretch (_stretch_guard)
def sharpen_image_array(image: np.ndarray,
                        params: SharpenParams,
                        progress_cb: Optional[ProgressCB] = None,
                        status_cb=print) -> tuple[np.ndarray, bool]:

    def _call_progress(cb, done: int, total: int, stage: str) -> bool:
        try:
            return bool(cb(int(done), int(total), str(stage)))
        except TypeError:
            try:
                return bool(cb(int(done), int(total)))
            except Exception:
                return True
        except Exception:
            return True

    if progress_cb is None:
        def progress_cb(done, total, stage):
            return True
    else:
        _user_cb = progress_cb
        def progress_cb(done, total, stage):
            return _call_progress(_user_cb, done, total, stage)

    img = np.asarray(image)
    if img.dtype != np.float32:
        img = img.astype(np.float32, copy=False)

    img3, was_mono = _to_3ch(img)
    img3 = np.clip(img3, 0.0, 1.0)

    stellar_correct_mode = str(getattr(params, "stellar_correct_mode", "sharpen_only")).lower()

    if getattr(params, "execution_mode", "auto") == "compatibility":
        params.batch_size_override = 1
        params.chunk_size = min(int(params.chunk_size), 256)

    def _run_with(models: SharpenModels) -> tuple[np.ndarray, bool]:
        bordered = add_border(img3, border_size=16)

        def _pick_correct_model(models: SharpenModels) -> Any:
            ver = str(getattr(params, "correct_model_version", "V2 (latest)")).lower()

            if not models.is_onnx:
                if "v2" in ver and models.correct_v2 is not None:
                    return models.correct_v2
                if models.correct is not None:
                    return models.correct
                return models.correct_v2

            # ONNX path — no .onnx correction model exists, load .pth via CPU torch
            R = get_resources()
            if "v2" in ver:
                path = getattr(R, "CC_C2_PTH", None)
                if not path or not os.path.exists(str(path)):
                    path = getattr(R, "CC_C_PTH", None)
            else:
                path = getattr(R, "CC_C_PTH", None)
                if not path or not os.path.exists(str(path)):
                    path = getattr(R, "CC_C2_PTH", None)

            if not path or not os.path.exists(str(path)):
                return None

            try:
                import torch as _torch

                class _CorrectLoader:
                    """Minimal torch wrapper just for loading the correction .pth on CPU."""
                    pass

                cpu = _torch.device("cpu")
                # Reuse m_naf_correct from _load_torch_models scope isn't accessible here,
                # so inline the load directly
                import torch.nn as _nn

                # NAFNetCorrect is defined inside _load_torch_models so we need torch models
                # loaded — but we can call _load_torch_models with CPU and just grab correct
                tmp = _load_torch_models(_torch, cpu)
                chosen = None
                if "v2" in ver and tmp.correct_v2 is not None:
                    chosen = tmp.correct_v2
                elif tmp.correct is not None:
                    chosen = tmp.correct
                else:
                    chosen = tmp.correct_v2

                try:
                    status_cb("Correction model loaded via CPU torch (ONNX backend fallback).")
                except Exception:
                    pass
                return chosen
            except Exception as e:
                try:
                    status_cb(f"Correction model CPU fallback failed: {_safe_exception_str(e)}")
                except Exception:
                    pass
                return None

        if bool(getattr(params, "temp_stretch", False)):
            stretch_needed = True
        else:
            med_metric = float(np.median(bordered - np.min(bordered)))
            stretch_needed = (med_metric < 0.08)

        if stretch_needed:
            tm = float(np.clip(getattr(params, "target_median", 0.25), 0.01, 0.50))
            stretched, orig_min, orig_meds, used_meds = stretch_image_unlinked_rgb(bordered, target_median=tm)
        else:
            stretched, orig_min, orig_meds, used_meds = bordered, None, None, None

        # A full-disc Moon, Sun or planet: the median is the dark sky around a
        # subject far brighter than it (the test stretch_median applies). The
        # aberration-correction net fixes star shapes and has none to fix there,
        # and it lifts a flat black sky: inside the pass a full-disc Moon's sky
        # went from 0.05 to 0.28, and Saturn's sky came out grey (2026-11-30).
        skip_correct = False
        if stellar_correct_mode in ("correct_only", "correct_sharpen"):
            x0 = _sample(bordered)
            x0 = x0 - np.min(x0)
            med0 = float(np.median(x0))
            skip_correct = stretch_median(x0, med0, 0.25) > med0
            if skip_correct:
                try:
                    status_cb("Aberration correction skipped: a bright disc on dark sky has no stars to correct.")
                except Exception:
                    pass

        # ── correct_only: correction pass then early return, no sharpening ───
        if stellar_correct_mode == "correct_only":
            chosen_correct = None if skip_correct else _pick_correct_model(models)
            if chosen_correct is not None:
                try:
                    progress_cb(0, 1, "Aberration correction")
                    stretched = _correct_rgb_image(
                        models, stretched,
                        chunk_size=int(params.chunk_size),
                        overlap=int(params.overlap),
                        execution_mode=getattr(params, "execution_mode", "auto"),
                        batch_size_override=getattr(params, "batch_size_override", 0),
                        correct_model=chosen_correct,
                        conservative_compression=bool(getattr(params, "correct_conservative", False)),
                        progress_cb=lambda d, t: progress_cb(d, t, "Aberration correction"),
                        status_cb=status_cb,
                    )
                except Exception as e:
                    try:
                        status_cb(f"Aberration correction failed ({_safe_exception_str(e)}); returning original.")
                    except Exception:
                        pass
            elif not skip_correct:
                try:
                    status_cb("Aberration correction model not installed — skipping. Install via Settings → AI Models.")
                except Exception:
                    pass

            if stretch_needed:
                out = unstretch_image_unlinked_rgb(stretched, orig_meds, orig_min, was_mono,
                                                   used_meds=used_meds, target_median=tm)
            else:
                out = stretched
            out = remove_border(out, border_size=16)
            if was_mono and out.ndim == 3 and out.shape[2] == 3:
                out = np.mean(out, axis=2, keepdims=True).astype(np.float32, copy=False)
            return np.clip(out, 0.0, 1.0), was_mono

        # ── correct_sharpen: correction pre-pass then fall through to sharpen ─
        if stellar_correct_mode == "correct_sharpen" and not skip_correct:
            chosen_correct = _pick_correct_model(models)
            if chosen_correct is not None:
                try:
                    progress_cb(0, 1, "Aberration correction")
                    stretched = _correct_rgb_image(
                        models, stretched,
                        chunk_size=int(params.chunk_size),
                        overlap=int(params.overlap),
                        execution_mode=getattr(params, "execution_mode", "auto"),
                        batch_size_override=getattr(params, "batch_size_override", 0),
                        correct_model=chosen_correct,
                        conservative_compression=bool(getattr(params, "correct_conservative", False)),
                        progress_cb=lambda d, t: progress_cb(d, t, "Aberration correction"),
                        status_cb=status_cb,
                    )
                except Exception as e:
                    try:
                        status_cb(f"Aberration correction failed ({_safe_exception_str(e)}); continuing without correction.")
                    except Exception:
                        pass
            else:
                try:
                    status_cb("Aberration correction model not installed — skipping pre-pass. Install via Settings → AI Models.")
                except Exception:
                    pass

        # ── sharpen_only or correct_sharpen fall-through: run sharpening ─────
        if params.sharpen_channels_separately and (not was_mono):
            out = np.empty_like(stretched)
            for c, label in enumerate(("R", "G", "B")):
                progress_cb(0, 1, f"Sharpening {label} channel")
                plane_in  = np.clip(stretched[..., c], 0.0, 1.0)
                plane_out = _sharpen_plane(models, plane_in, params, progress_cb)
                out[..., c] = np.clip(plane_out, 0.0, 1.0)
            sharpened = out
        else:
            y, cb_ch, cr = extract_luminance_rgb(stretched)
            y2 = _sharpen_plane(models, y, params, progress_cb)
            sharpened = merge_luminance(y2, cb_ch, cr)

        if stretch_needed:
            sharpened = unstretch_image_unlinked_rgb(sharpened, orig_meds, orig_min, was_mono,
                                                     used_meds=used_meds, target_median=tm)

        sharpened = remove_border(sharpened, border_size=16)

        if was_mono and sharpened.ndim == 3 and sharpened.shape[2] == 3:
            sharpened = np.mean(sharpened, axis=2, keepdims=True).astype(np.float32, copy=False)

        return np.clip(sharpened, 0.0, 1.0), was_mono

    models = None
    try:
        progress_cb(0, 1, "Loading models")
        models = load_sharpen_models(use_gpu=params.use_gpu, status_cb=status_cb)
        out, was_mono = _run_with(models)
        return out, was_mono

    except EngineCancelled:
        raise

    except Exception as e:
        try:
            dev = _device_type(models.device) if models is not None else "unknown"
        except Exception:
            dev = "unknown"

        hard = _is_device_lost_error(e)
        soft = _is_backend_unusable_error(e)

        if params.use_gpu and dev != "cpu" and (hard or soft):
            try:
                status_cb(f"CosmicClarity Sharpen: GPU path failed on backend={dev}: {_safe_exception_str(e)}")
            except Exception:
                pass

            if hard and dev == "dml":
                #sasprocess-wide: denoise, sharpen and every other CC engine must
                # stop handing out DirectML for the rest of this session.
                _disable_dml("Adapter was removed or hung during sharpening.", status_cb=status_cb)

            if hard:
                _evict_models(_MODELS_CACHE, models, tag="CC Sharpen", status_cb=status_cb)
                models = None

            try:
                status_cb("CosmicClarity Sharpen: retrying on CPU.")
            except Exception:
                pass
            cpu_models = load_sharpen_models(use_gpu=False, status_cb=status_cb)
            out, was_mono = _run_with(cpu_models)
            return out, was_mono

        raise


def _sharpen_plane(models: SharpenModels,
                   plane: np.ndarray,
                   params: SharpenParams,
                   progress_cb: ProgressCB) -> np.ndarray:
    plane = np.asarray(plane, np.float32)

    chunk_size = int(getattr(params, "chunk_size", 256))
    overlap    = int(getattr(params, "overlap", 64))
    chunk_size = max(64, min(1024, chunk_size))
    chunk_size = _cap_chunk_size_for_device(models.device, chunk_size)
    overlap    = seam_safe_overlap(chunk_size, overlap)

    H, W   = plane.shape
    coords = _chunk_coords_with_overlap(H, W, chunk_size, overlap)
    total  = len(coords)

    if params.mode == "Both":
        total_progress_units = max(1, total * 2)
    else:
        total_progress_units = max(1, total)

    try:
        progress_cb(0, total_progress_units, f"Sharpen start ({total} chunks)")
    except Exception:
        pass

    psf_ref_plane = plane.copy() if params.mode == "Both" else plane

    # ── Stage 1: stellar ────────────────────────────────────────────────────
    if params.mode in ("Stellar Only", "Both"):
        stellar_chunks = [plane[i:ei, j:ej] for (i, j, ei, ej, _) in coords]
        batch_size = _recommended_batch_size(
            models, chunk_size, psf=False,
            execution_mode=getattr(params, "execution_mode", "auto"),
            batch_size_override=getattr(params, "batch_size_override", 0),
        )
        stellar_out = _infer_chunks_batched(
            models, models.stellar, stellar_chunks, batch_size=batch_size,
            progress_cb=lambda done, tot: progress_cb(done, total_progress_units, "Stellar sharpening"),
            progress_done_start=0, progress_total=total,
        )
        out_chunks = []
        for (i, j, ei, ej, is_edge), y in zip(coords, stellar_out):
            chunk   = plane[i:ei, j:ej]
            blended = blend_images(chunk, y, params.stellar_amount)
            out_chunks.append((blended, i, j, is_edge))
        plane = stitch_chunks_ignore_border(out_chunks, plane.shape, border_size=16)

        if params.mode == "Stellar Only":
            try:
                progress_cb(total_progress_units, total_progress_units, "Stellar sharpening")
            except Exception:
                pass
            return plane

    # ── Stage 2: non-stellar ─────────────────────────────────────────────────
    if params.mode in ("Non-Stellar Only", "Both"):
        if models.ns_cond is None:
            raise RuntimeError("Non-stellar sharpen: ns_cond model is required but not loaded.")

        ns_chunks   = [plane[i:ei, j:ej] for (i, j, ei, ej, _) in coords]
        psf01_list  = []
        for (i, j, ei, ej, _), chunk in zip(coords, ns_chunks):
            if params.auto_detect_psf:
                ref = psf_ref_plane[i:ei, j:ej]
                h, w = chunk.shape
                if ref.shape != chunk.shape:
                    ref = ref[:h, :w]
                r = float(np.clip(measure_psf_radius(ref, default_radius=3.0), 1.0, 8.0))
            else:
                r = float(np.clip(params.nonstellar_strength, 1.0, 8.0))
            psf01_list.append(_encode_psf_log2_0_1(r, 1.0, 8.0))

        batch_size   = _recommended_batch_size(
            models, chunk_size, psf=True,
            execution_mode=getattr(params, "execution_mode", "auto"),
            batch_size_override=getattr(params, "batch_size_override", 0),
        )
        start_offset = total if params.mode == "Both" else 0

        ns_out = _infer_chunks_psf_batched(
            models, models.ns_cond, ns_chunks, psf01_list, batch_size=batch_size,
            progress_cb=lambda done, tot: progress_cb(done, total_progress_units, "Non-stellar sharpening"),
            progress_done_start=start_offset, progress_total=total,
        )
        out_chunks = []
        for (i, j, ei, ej, is_edge), y in zip(coords, ns_out):
            chunk   = plane[i:ei, j:ej]
            blended = blend_images(chunk, y, params.nonstellar_amount)
            out_chunks.append((blended, i, j, is_edge))
        plane = stitch_chunks_ignore_border(out_chunks, plane.shape, border_size=16)

    try:
        progress_cb(total_progress_units, total_progress_units, "Sharpen complete")
    except Exception:
        pass

    return plane


@gpu_thread_entry        # one thread for all runs: its compiled fp16 kernels persist (_gpu_thread)
def sharpen_rgb01(
    image_rgb01: np.ndarray,
    *,
    sharpening_mode: str = "Both",
    stellar_amount: float = 0.5,
    nonstellar_amount: float = 0.5,
    nonstellar_strength: float = 3.0,
    auto_detect_psf: bool = True,
    separate_channels: bool = False,
    use_gpu: bool = True,
    chunk_size: int = 256,
    overlap: int = 64,
    temp_stretch: bool = False,
    target_median: float = 0.25,
    execution_mode: str = "auto",
    batch_size_override: int = 0,
    stellar_correct_mode: str = "sharpen_only",
    correct_model_version: str = "V2 (latest)",
    correct_conservative: bool = False,
    progress_cb: Optional[Callable[[int, int], bool]] = None,
    status_cb=print,
) -> np.ndarray:
    if progress_cb is None:
        def _prog(done, total, stage):
            return True
    else:
        def _prog(done, total, stage):
            try:
                return bool(progress_cb(int(done), int(total)))
            except Exception:
                return True

    params = SharpenParams(
        mode=str(sharpening_mode),
        stellar_amount=float(stellar_amount),
        nonstellar_amount=float(nonstellar_amount),
        nonstellar_strength=float(nonstellar_strength),
        sharpen_channels_separately=bool(separate_channels),
        auto_detect_psf=bool(auto_detect_psf),
        use_gpu=bool(use_gpu),
        chunk_size=int(chunk_size),
        overlap=int(overlap),
        temp_stretch=bool(temp_stretch),
        target_median=float(target_median),
        execution_mode=str(execution_mode),
        batch_size_override=int(batch_size_override),
        stellar_correct_mode=str(stellar_correct_mode),
        correct_model_version=str(correct_model_version),
        correct_conservative=bool(correct_conservative),
    )

    out, _was_mono = sharpen_image_array(
        image_rgb01,
        params=params,
        progress_cb=_prog,
        status_cb=status_cb,
    )
    return np.asarray(out, dtype=np.float32)


def clear_sharpen_models_cache(*, aggressive: bool = False, status_cb=print) -> None:
    global _MODELS_CACHE
    try:
        n = len(_MODELS_CACHE)
        _MODELS_CACHE.clear()
        status_cb(f"[CC Sharpen] Cleared model cache entries: {n}")
    except Exception as e:
        try:
            status_cb(f"[CC Sharpen] Cache clear failed: {type(e).__name__}: {e}")
        except Exception:
            pass

    if not aggressive:
        return

    try:
        import gc
        gc.collect()
    except Exception:
        pass

    try:
        from setiastro.saspro.runtime_torch import import_torch
        torch = import_torch(prefer_cuda=True, prefer_xpu=False, prefer_dml=True, status_cb=lambda s: None)
        try:
            if getattr(torch, "cuda", None) and torch.cuda.is_available():
                torch.cuda.empty_cache()
                if hasattr(torch.cuda, "ipc_collect"):
                    torch.cuda.ipc_collect()
                status_cb("[CC Sharpen] torch.cuda.empty_cache() called")
        except Exception:
            pass
        try:
            if hasattr(torch, "backends") and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                if hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
                    torch.mps.empty_cache()
                    status_cb("[CC Sharpen] torch.mps.empty_cache() called")
        except Exception:
            pass
    except Exception:
        pass