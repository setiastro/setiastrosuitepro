#saspro/mfdeconvsport.py
from __future__ import annotations
import os, sys
import math
import re
import numpy as np
import tempfile
import uuid
import atexit
from astropy.io import fits
from PyQt6.QtCore import QObject, pyqtSignal
from setiastro.saspro.psf_utils import compute_psf_kernel_for_image
from PyQt6.QtWidgets import QApplication
from PyQt6.QtCore import QThread
from threadpoolctl import threadpool_limits
from concurrent.futures import ThreadPoolExecutor, as_completed, ProcessPoolExecutor
_USE_PROCESS_POOL_FOR_ASSETS = not getattr(sys, "frozen", False)
import numpy.fft as _fft
import contextlib

@contextlib.contextmanager
def _limit_blas_threads(limits=1, status_cb=None, _retries=1):
    """
    Defensive wrapper around threadpoolctl.threadpool_limits.

    On Windows, threadpool_limits enumerates loaded DLLs via EnumProcessModulesEx
    + GetModuleFileNameExW. If a module is unloaded between the snapshot and the
    name lookup (a TOCTOU race that AV/EDR hooks and concurrent CUDA/DirectML DLL
    loading make likely on some machines), threadpoolctl raises
    OSError("GetModuleFileNameEx failed"). The thread cap is only an
    oversubscription guard, so degrade to unthrottled instead of aborting.
    """
    cm = None
    for attempt in range(_retries + 1):
        try:
            cm = threadpool_limits(limits=limits)
            cm.__enter__()
            break
        except Exception as e:
            cm = None
            if attempt >= _retries and status_cb:
                try:
                    status_cb(f"threadpoolctl unavailable ({e}); running without BLAS thread cap")
                except Exception:
                    pass
    try:
        yield
    finally:
        if cm is not None:
            try:
                cm.__exit__(None, None, None)
            except Exception:
                pass
from setiastro.saspro.mfdeconv_earlystop import EarlyStopper

import gc
try:
    import sep
except Exception:
    sep = None
from setiastro.saspro.free_torch_memory import _free_torch_memory
torch = None        # filled by runtime loader if available
TORCH_OK = False
NO_GRAD = contextlib.nullcontext  # fallback

_SCRATCH_MMAPS = []
# Per-run scratch folder, shared with the Normal engine (see the note there).
from setiastro.saspro.mfdeconv import _new_run_scratch_dir, _release_run_scratch_dir
_XISF_READERS = []
try:
    # e.g. your legacy module
    from setiastro.saspro.legacy import xisf as _legacy_xisf
    if hasattr(_legacy_xisf, "read"):
        _XISF_READERS.append(lambda p: _legacy_xisf.read(p))
    elif hasattr(_legacy_xisf, "open"):
        _XISF_READERS.append(lambda p: _legacy_xisf.open(p)[0])
except Exception:
    pass
try:
    # sometimes projects expose a generic load_image
    from setiastro.saspro.legacy.image_manager import load_image as _generic_load_image  # adjust if needed
    _XISF_READERS.append(lambda p: _generic_load_image(p)[0])
except Exception:
    pass

# at top of file with the other imports
from concurrent.futures import ThreadPoolExecutor, as_completed
from queue import SimpleQueue
from setiastro.saspro.memory_utils import LRUDict

# ── XISF decode cache → memmap on disk ─────────────────────────────────
import tempfile
import threading
import uuid
import atexit
_XISF_CACHE = LRUDict(50)
_XISF_LOCK  = threading.Lock()
_XISF_TMPFILES = []

from collections import OrderedDict

# ─────────────────────────────────────────────────────────────────────────────
# Unified image I/O for MFDeconv (FITS + XISF)
# ─────────────────────────────────────────────────────────────────────────────

from pathlib import Path


from collections import OrderedDict

_VAR_DTYPE = np.float32 

def _mm_create(shape, dtype, scratch_dir=None, tag="scratch"):
    """Create a disk-backed memmap array, zero-initialized."""
    scratch_dir = scratch_dir or tempfile.gettempdir()
    fn = os.path.join(scratch_dir, f"mfdeconv_{tag}_{uuid.uuid4().hex}.mmap")
    mm = np.memmap(fn, mode="w+", dtype=dtype, shape=tuple(map(int, shape)))
    mm[...] = 0
    mm.flush()
    _SCRATCH_MMAPS.append(fn)
    return mm

def _maybe_memmap(shape, dtype=np.float32, *,
                  force_mm=False, threshold_mb=512, scratch_dir=None, tag="scratch"):
    """Return either np.zeros(...) or a zeroed memmap based on size/flags."""
    nbytes = int(np.prod(shape)) * np.dtype(dtype).itemsize
    if force_mm or (nbytes >= threshold_mb * 1024 * 1024):
        return _mm_create(shape, dtype, scratch_dir, tag)
    return np.zeros(shape, dtype=dtype)

def _cleanup_scratch_mm():
    for fn in _SCRATCH_MMAPS[:]:
        try: os.remove(fn)
        except Exception as e:
            import logging
            logging.debug(f"Exception suppressed: {type(e).__name__}: {e}")
    _SCRATCH_MMAPS.clear()

atexit.register(_cleanup_scratch_mm)

# ── CHW LRU (float32) built on top of FITS memmap & XISF memmap ────────────────
class _FrameCHWLRU:
    def __init__(self, capacity=8):
        self.cap = int(max(1, capacity))
        self.od = OrderedDict()

    def clear(self):
        self.od.clear()

    def get(self, path, Ht, Wt, color_mode):
        key = (path, Ht, Wt, str(color_mode).lower())
        hit = self.od.get(key)
        if hit is not None:
            self.od.move_to_end(key)
            return hit

        # Load backing array cheaply (memmap for FITS, cached memmap for XISF)
        ext = os.path.splitext(path)[1].lower()
        if ext == ".xisf":
            a = _xisf_cached_array(path)  # float32, HW/HWC/CHW
        else:
            # FITS path: use astropy memmap (no data copy)
            with fits.open(path, memmap=True, ignore_missing_simple=True) as hdul:
                arr = None
                for h in hdul:
                    if getattr(h, "data", None) is not None:
                        arr = h.data
                        break
                if arr is None:
                    raise ValueError(f"No image data in {path}")
                a = np.asarray(arr)
                # dtype normalize once; keep float32
                if a.dtype.kind in "ui":
                    a = a.astype(np.float32) / (float(np.iinfo(a.dtype).max) or 1.0)
                else:
                    a = a.astype(np.float32, copy=False)

        # Center-crop to (Ht, Wt) and convert to CHW
        a = np.asarray(a)  # float32
        a = _center_crop(a, Ht, Wt)

        # Respect color_mode: “luma” → 1×H×W, “PerChannel” → 3×H×W if RGB present
        cm = str(color_mode).lower()
        if cm == "luma":
            a_chw = _as_chw(_to_luma_local(a)).astype(np.float32, copy=False)
        else:
            a_chw = _as_chw(a).astype(np.float32, copy=False)
            if a_chw.shape[0] == 1 and cm != "luma":
                # still OK (mono data)
                pass

        # LRU insert
        self.od[key] = a_chw
        if len(self.od) > self.cap:
            self.od.popitem(last=False)
        return a_chw

_FRAME_LRU = _FrameCHWLRU(capacity=8)  # tune if you like

def _clear_all_caches():
    try: _clear_xisf_cache()
    except Exception as e:
        import logging
        logging.debug(f"Exception suppressed: {type(e).__name__}: {e}")
    try: _FRAME_LRU.clear()
    except Exception as e:
        import logging
        logging.debug(f"Exception suppressed: {type(e).__name__}: {e}")

def _as_chw(np_img: np.ndarray) -> np.ndarray:
    x = np.asarray(np_img, dtype=np.float32, order="C")
    if x.size == 0:
        raise RuntimeError(f"Empty image array after load; raw shape={np_img.shape}")
    if x.ndim == 2:
        return x[None, ...]  # 1,H,W
    if x.ndim == 3 and x.shape[0] in (1, 3):
        if x.shape[0] == 0:
            raise RuntimeError(f"Zero channels in CHW array; shape={x.shape}")
        return x
    if x.ndim == 3 and x.shape[-1] in (1, 3):
        if x.shape[-1] == 0:
            raise RuntimeError(f"Zero channels in HWC array; shape={x.shape}")
        return np.moveaxis(x, -1, 0)
    # last resort: treat first dim as channels, but reject zero
    if x.shape[0] == 0:
        raise RuntimeError(f"Zero channels in array; shape={x.shape}")
    return x

def _normalize_to_float32(a: np.ndarray) -> np.ndarray:
    if a.dtype.kind in "ui":
        return (a.astype(np.float32) / (float(np.iinfo(a.dtype).max) or 1.0))
    if a.dtype == np.float32:
        return a
    return a.astype(np.float32, copy=False)

def _xisf_cached_array(path: str) -> np.memmap:
    """
    Decode an XISF image exactly once and back it by a read-only float32 memmap.
    Returns a memmap that can be sliced cheaply for tiles.
    """
    with _XISF_LOCK:
        hit = _XISF_CACHE.get(path)
        if hit is not None:
            fn, shape = hit
            return np.memmap(fn, dtype=np.float32, mode="r", shape=shape)

        # Decode once
        arr, _ = _load_image_array(path)  # your existing loader
        if arr is None:
            raise ValueError(f"XISF loader returned None for {path}")
        arr = np.asarray(arr)
        arrf = _normalize_to_float32(arr)

        # Create a temp file-backed memmap
        tmpdir = tempfile.gettempdir()
        fn = os.path.join(tmpdir, f"xisf_cache_{uuid.uuid4().hex}.mmap")
        mm = np.memmap(fn, dtype=np.float32, mode="w+", shape=arrf.shape)
        mm[...] = arrf[...]
        mm.flush()
        del mm  # close writer handle; re-open below as read-only

        _XISF_CACHE[path] = (fn, arrf.shape)
        _XISF_TMPFILES.append(fn)
        return np.memmap(fn, dtype=np.float32, mode="r", shape=arrf.shape)

def _clear_xisf_cache():
    with _XISF_LOCK:
        for fn in _XISF_TMPFILES:
            try: os.remove(fn)
            except Exception as e:
                import logging
                logging.debug(f"Exception suppressed: {type(e).__name__}: {e}")
        _XISF_CACHE.clear()
        _XISF_TMPFILES.clear()

atexit.register(_clear_xisf_cache)


def _is_xisf(path: str) -> bool:
    return os.path.splitext(path)[1].lower() == ".xisf"

def _read_xisf_numpy(path: str) -> np.ndarray:
    if not _XISF_READERS:
        raise RuntimeError(
            "No XISF readers registered. Ensure one of "
            "legacy.xisf.read/open or *.image_io.load_image is importable."
        )
    last_err = None
    for fn in _XISF_READERS:
        try:
            arr = fn(path)
            if isinstance(arr, tuple):
                arr = arr[0]
            return np.asarray(arr)
        except Exception as e:
            last_err = e
    raise RuntimeError(f"All XISF readers failed for {path}: {last_err}")

def _fits_open_data(path: str):
    # ignore_missing_simple=True lets us open headers missing SIMPLE
    with fits.open(path, memmap=True, ignore_missing_simple=True) as hdul:
        hdu = hdul[0]
        if hdu.data is None:
            # find first image HDU if primary is header-only
            for h in hdul[1:]:
                if getattr(h, "data", None) is not None:
                    hdu = h
                    break
        data = np.asanyarray(hdu.data)
        hdr  = hdu.header
        return data, hdr

def _load_image_array(path: str) -> tuple[np.ndarray, "fits.Header | None"]:
    """
    Return (numpy array, fits.Header or None). Color-last if 3D.
    dtype left as-is; callers cast to float32. Array is C-contig & writeable.
    """
    if _is_xisf(path):
        arr = _read_xisf_numpy(path)
        hdr = None
    else:
        arr, hdr = _fits_open_data(path)

    a = np.asarray(arr)
    # Move color axis to last if 3D with a leading channel axis
    if a.ndim == 3 and a.shape[0] in (1, 3) and a.shape[-1] not in (1, 3):
        a = np.moveaxis(a, 0, -1)
    # Ensure contiguous, writeable float32 decisions happen later; here we just ensure writeable
    if (not a.flags.c_contiguous) or (not a.flags.writeable):
        a = np.array(a, copy=True)
    return a, hdr

def _probe_hw(path: str) -> tuple[int, int, int | None]:
    """
    Returns (H, W, C_or_None) without changing data. Moves color to last if needed.
    """
    a, _ = _load_image_array(path)
    if a.ndim == 2:
        return a.shape[0], a.shape[1], None
    if a.ndim == 3:
        h, w, c = a.shape
        # treat mono-3D as (H,W,1)
        if c not in (1, 3) and a.shape[0] in (1, 3):
            a = np.moveaxis(a, 0, -1)
            h, w, c = a.shape
        return h, w, c if c in (1, 3) else None
    raise ValueError(f"Unsupported ndim={a.ndim} for {path}")

def _common_hw_from_paths(paths: list[str]) -> tuple[int, int]:
    Hs, Ws = [], []
    for p in paths:
        h, w, _ = _probe_hw(p)
        h = int(h); w = int(w)
        if h > 0 and w > 0:
            Hs.append(h); Ws.append(w)

    if not Hs:
        raise ValueError("Could not determine any valid frame sizes.")
    Ht = min(Hs); Wt = min(Ws)
    if Ht < 8 or Wt < 8:
        raise ValueError(f"Intersection too small: {Ht}x{Wt}")
    return Ht, Wt


def _to_chw_float32(img: np.ndarray, color_mode: str) -> np.ndarray:
    """
    Convert to CHW float32:
      - mono → (1,H,W)
      - RGB → (3,H,W) if 'PerChannel'; (1,H,W) if 'luma'
    """
    x = np.asarray(img)
    if x.ndim == 2:
        y = x.astype(np.float32, copy=False)[None, ...]  # (1,H,W)
        return y
    if x.ndim == 3:
        # color-last (H,W,C) expected
        if x.shape[-1] == 1:
            return x[..., 0].astype(np.float32, copy=False)[None, ...]
        if x.shape[-1] == 3:
            if str(color_mode).lower() in ("perchannel", "per_channel", "perchannelrgb"):
                r, g, b = x[..., 0], x[..., 1], x[..., 2]
                return np.stack([r.astype(np.float32, copy=False),
                                 g.astype(np.float32, copy=False),
                                 b.astype(np.float32, copy=False)], axis=0)
            # luma
            r, g, b = x[..., 0].astype(np.float32, copy=False), x[..., 1].astype(np.float32, copy=False), x[..., 2].astype(np.float32, copy=False)
            L = 0.2126*r + 0.7152*g + 0.0722*b
            return L[None, ...]
        # rare mono-3D
        if x.shape[0] in (1, 3) and x.shape[-1] not in (1, 3):
            x = np.moveaxis(x, 0, -1)
            return _to_chw_float32(x, color_mode)
    raise ValueError(f"Unsupported image shape {x.shape}")

def _center_crop_hw(img: np.ndarray, Ht: int, Wt: int) -> np.ndarray:
    """
    Center-crop OR center-pad img (H,W,...) to exactly (Ht,Wt) on the first
    two axes. See _center_crop for why padding (not just cropping) is
    required: a source frame smaller than the common (Ht,Wt) grid in either
    axis must be padded, not silently left at its smaller size.
    """
    h, w = img.shape[:2]
    if h == Ht and w == Wt:
        return img

    y0 = max(0, (h - Ht) // 2)
    x0 = max(0, (w - Wt) // 2)
    y1 = y0 + min(h, Ht)
    x1 = x0 + min(w, Wt)
    cropped = img[y0:y1, x0:x1, ...]

    ch, cw = cropped.shape[:2]
    if ch == Ht and cw == Wt:
        return cropped.copy()

    out = np.zeros((Ht, Wt) + img.shape[2:], dtype=img.dtype)
    oy = (Ht - ch) // 2
    ox = (Wt - cw) // 2
    out[oy:oy+ch, ox:ox+cw, ...] = cropped
    return out

def _stack_loader_memmap(paths: list[str], Ht: int, Wt: int, color_mode: str):
    """
    Drop-in replacement of the old FITS-only helper.
    Returns (ys, hdrs):
      ys   : list of CHW float32 arrays cropped to (Ht,Wt)
      hdrs : list of fits.Header or None (XISF)
    """
    ys, hdrs = [], []
    for p in paths:
        arr, hdr = _load_image_array(p)
        arr = _center_crop_hw(arr, Ht, Wt)
        # normalize integer data to [0,1] like the rest of your code
        if arr.dtype.kind in "ui":
            mx = np.float32(np.iinfo(arr.dtype).max)
            arr = arr.astype(np.float32, copy=False) / (mx if mx > 0 else 1.0)
        elif arr.dtype.kind == "f":
            arr = arr.astype(np.float32, copy=False)
        else:
            arr = arr.astype(np.float32, copy=False)

        y = _to_chw_float32(arr, color_mode)
        if (not y.flags.c_contiguous) or (not y.flags.writeable):
            y = np.ascontiguousarray(y.astype(np.float32, copy=True))
        ys.append(y)
        hdrs.append(hdr if isinstance(hdr, fits.Header) else None)
    return ys, hdrs

def _safe_primary_header(path: str) -> fits.Header:
    if _is_xisf(path):
        # best-effort synthetic header
        h = fits.Header()
        h["SIMPLE"]  = (True, "created by MFDeconv")
        h["BITPIX"]  = -32
        h["NAXIS"]   = 2
        return h
    try:
        return fits.getheader(path, ext=0, ignore_missing_simple=True)
    except Exception:
        return fits.Header()

def _compute_frame_assets(i, arr, hdr, *, make_masks, make_varmaps,
                          star_mask_cfg, varmap_cfg, status_sink=lambda s: None,
                          per_channel=False):
    """
    Worker function: compute PSF and optional star mask / varmap for one frame.
    Returns (index, psf, mask_or_None, var_or_None, log_lines)
    """
    logs = []
    def log(s): logs.append(s)

    def _plane_psf(plane, planes=None):
        # planes: per-channel PSFs, cut from the stars detected on `plane` (luma)
        # --- PSF sizing by FWHM ---
        f_hdr = _estimate_fwhm_from_header(hdr)
        f_img = _estimate_fwhm_from_image(plane)
        f_whm = f_hdr if (np.isfinite(f_hdr)) else f_img
        if not np.isfinite(f_whm) or f_whm <= 0:
            f_whm = 2.5
        k_auto = _auto_ksize_from_fwhm(f_whm)

        # --- Star-derived PSF with retries (dynamic det_sigma ladder) ---
        psf = None

        # Your existing ksize ladder
        k_ladder = [k_auto, max(k_auto - 4, 11), 21, 17, 15, 13, 11]

        # New: start high to avoid detecting 10k stars; step down only if needed
        sigma_ladder = [50.0, 25.0, 12.0, 6.0]

        tried = set()
        for det_sigma in sigma_ladder:
            for k_try in k_ladder:
                if (det_sigma, k_try) in tried:
                    continue
                tried.add((det_sigma, k_try))
                try:
                    out = compute_psf_kernel_for_image(plane, ksize=k_try, det_sigma=det_sigma, max_stars=80,
                                                       planes=planes)
                    psf_try = out[0] if (isinstance(out, tuple) and len(out) >= 1) else out
                    if psf_try is not None:
                        psf = psf_try
                        break
                except Exception:
                    psf = None
            if psf is not None:
                break

        if psf is None:
            psf = _gaussian_psf(f_whm, ksize=k_auto)
            if planes is not None:
                psf = np.stack([psf] * len(planes), axis=0)

        return _per_channel_kernel(
            psf, lambda q: _soften_psf(_normalize_psf(q.astype(np.float32, copy=False)), sigma_px=0.25))

    # PerChannel RGB: one PSF per channel. Red's PSF (and star mask) used to stand
    # in for all three, though the channels differ: on real NGC 660 R/G/B frames
    # green's stars are 22 % wider than red's, so green came out barely sharpened
    # (FWHM -16 % against -26 % for red) and kept a bright halo.
    if per_channel and arr.ndim == 3 and arr.shape[0] == 3:
        psf = _plane_psf(_to_luma_local(arr), planes=[arr[c] for c in range(3)])
    else:
        psf = _plane_psf(_to_luma_local(arr) if arr.ndim == 3 else arr)

    mask = None
    var  = None

    if make_masks or make_varmaps:
        # one background per frame (reused by both)
        luma = _to_luma_local(arr)
        vmc = (varmap_cfg or {})
        sky_map, rms_map, err_scalar = _sep_background_precompute(
            luma, bw=int(vmc.get("bw", 64)), bh=int(vmc.get("bh", 64))
        )

        if make_masks:
            smc = star_mask_cfg or {}
            mask = _star_mask_from_precomputed(
                luma, sky_map, err_scalar,
                thresh_sigma = smc.get("thresh_sigma", THRESHOLD_SIGMA),
                max_objs     = smc.get("max_objs", STAR_MASK_MAXOBJS),
                grow_px      = smc.get("grow_px", GROW_PX),
                ellipse_scale= smc.get("ellipse_scale", ELLIPSE_SCALE),
                soft_sigma   = smc.get("soft_sigma", SOFT_SIGMA),
                max_radius_px= smc.get("max_radius_px", MAX_STAR_RADIUS),
                keep_floor   = smc.get("keep_floor", KEEP_FLOOR),
                max_side     = smc.get("max_side", STAR_MASK_MAXSIDE),
                status_cb    = log,
            )

        if make_varmaps:
            vmc = varmap_cfg or {}
            var = _variance_map_from_precomputed(
                luma, sky_map, rms_map, hdr,
                smooth_sigma = vmc.get("smooth_sigma", 1.0),
                floor        = vmc.get("floor", 1e-8),
                status_cb    = log,
            )

    # small per-frame summary
    if psf.ndim == 3:
        fw = "/".join(f"{_psf_fwhm_px(psf[c]):.2f}" for c in range(psf.shape[0]))
        logs.insert(0, f"MFDeconv: PSF{i}: ksize={psf.shape[-1]} | FWHM≈{fw}px (R/G/B)")
    else:
        fwhm_est = _psf_fwhm_px(psf)
        logs.insert(0, f"MFDeconv: PSF{i}: ksize={psf.shape[0]} | FWHM≈{fwhm_est:.2f}px")

    return i, psf, mask, var, logs

def _compute_one_worker(args):
    """
    Process-safe worker wrapper.
    Args tuple: (i, path, make_masks, make_varmaps, star_mask_cfg, varmap_cfg, Ht, Wt, color_mode)
    Returns: (i, psf, mask, var_or_None, var_path_or_None, logs)
    """
    (i, path, make_masks, make_varmaps, star_mask_cfg, varmap_cfg, Ht, Wt, color_mode) = (
        args if len(args) == 9 else (*args, None, None, None)
    )[:9]

    try:
        hdr = _safe_primary_header(path)
    except Exception:
        hdr = fits.Header()

    ext = os.path.splitext(path)[1].lower()
    if ext == ".xisf":
        arr_all, _ = _load_image_array(path)
        arr_all = np.asarray(arr_all)
    else:
        with fits.open(path, memmap=True, ignore_missing_simple=True) as hdul:
            arr_all = np.asarray(hdul[0].data)

    # PerChannel RGB keeps all three planes (per-channel PSFs). Otherwise one
    # luma plane: an RGB CHW frame used to give its RED plane here (arr_all[0]),
    # so the process-pool path measured the luma PSF and mask on red alone.
    if arr_all.ndim == 3 and arr_all.shape[-1] == 3 and arr_all.shape[0] != 3:
        arr_all = np.moveaxis(arr_all, -1, 0)                   # HWC -> CHW
    per_channel = bool(str(color_mode).lower() != "luma"
                       and arr_all.ndim == 3 and arr_all.shape[0] == 3)
    if per_channel:
        planes = [np.asarray(arr_all[c], dtype=np.float32) for c in range(3)]
    elif arr_all.ndim == 3:
        planes = [_to_luma_local(arr_all).astype(np.float32, copy=False)]
    else:
        planes = [np.asarray(arr_all, dtype=np.float32)]

    def _fit_hw(a2d):
        H, W = a2d.shape
        y0 = max(0, (H - Ht) // 2)
        x0 = max(0, (W - Wt) // 2)
        y1 = min(H, y0 + Ht)
        x1 = min(W, x0 + Wt)
        a2d = np.ascontiguousarray(a2d[y0:y1, x0:x1], dtype=np.float32)
        if a2d.shape != (Ht, Wt):
            out = np.zeros((Ht, Wt), dtype=np.float32)
            oy = (Ht - a2d.shape[0]) // 2
            ox = (Wt - a2d.shape[1]) // 2
            out[oy:oy+a2d.shape[0], ox:ox+a2d.shape[1]] = a2d
            a2d = out
        return a2d

    planes = [_fit_hw(p) for p in planes]
    arr_in = np.stack(planes, 0) if per_channel else planes[0]

    # _compute_frame_assets returns 5 values, not 6
    i2, psf, mask, var, logs = _compute_frame_assets(
        i, arr_in, hdr,
        make_masks=bool(make_masks),
        make_varmaps=bool(make_varmaps),
        star_mask_cfg=star_mask_cfg,
        varmap_cfg=varmap_cfg,
        per_channel=per_channel,
    )

    var_path = None

    if isinstance(var, np.memmap):
        try:
            var.flush()
        except Exception:
            pass
        var = None

    return i2, psf, mask, var, var_path, logs

def _normalize_assets_result(res):
    """
    Accept worker results in legacy and new shapes and normalize to:
      (i, psf, mask, var_or_None, var_path_or_None, logs_list)
    Supported inputs:
      - (i, psf, mask, var, logs)
      - (i, psf, mask, var, var_path, logs)
      - (i, psf, mask, var, var_mm, var_path, logs)  # legacy where both returned
    """
    if not isinstance(res, (tuple, list)) or len(res) < 5:
        raise ValueError(f"Unexpected assets result: {type(res)} len={len(res) if hasattr(res,'__len__') else 'na'}")

    i = res[0]
    psf = res[1]
    mask = res[2]
    logs = res[-1]

    middle = res[3:-1]  # everything between mask and logs
    var = None
    var_path = None

    # Try to recover var (np.ndarray/np.memmap) and a path (str)
    for x in middle:
        if var is None and hasattr(x, "shape"):  # ndarray/memmap/torch?
            var = x
        if var_path is None and isinstance(x, str):
            var_path = x

    # Back-compat for 5-tuple
    if len(res) == 5:
        var = middle[0] if middle else None
        var_path = None

    return i, psf, mask, var, var_path, logs


def _build_psf_and_assets(
    paths,                      # list[str]
    make_masks=False,
    make_varmaps=False,
    status_cb=lambda s: None,
    save_dir: str | None = None,
    star_mask_cfg: dict | None = None,
    varmap_cfg: dict | None = None,
    max_workers: int | None = None,
    star_mask_ref_path: str | None = None,   # build one mask from this frame if provided
    # NEW (passed from multiframe_deconv so we don’t re-probe/convert):
    Ht: int | None = None,
    Wt: int | None = None,
    color_mode: str = "luma",
):
    """
    Parallel PSF + (optional) star mask + variance map per frame.

    Changes:
      • Variance maps are written to disk as memmaps (Option B) and **paths** are returned.
      • If a single reference star mask is requested, it is built once and reused.
      • Returns: (psfs, masks, vars_, var_paths) — vars_ contains None for varmaps.
      • RAM bounded: frees per-frame temporaries, drains logs, trims frame cache.
    """

    # Local helpers expected from your module scope:
    # _FRAME_LRU, _common_hw_from_paths, _safe_primary_header, fits, _gaussian_psf, etc.

    if save_dir:
        os.makedirs(save_dir, exist_ok=True)

    n = len(paths)

    # Resolve target intersection size if caller didn't pass it
    if Ht is None or Wt is None:
        Ht, Wt = _common_hw_from_paths(paths)

    # Conservative default worker count to cap concurrent RAM
    if max_workers is None:
        try:
            hw = os.cpu_count() or 4
        except Exception:
            hw = 4
        # half the cores, max 4 (keeps sky/rms/luma concurrency modest)
        max_workers = max(1, min(4, hw // 2))

    # Decide executor: for any XISF, prefer threads so the memmap/cache is shared
    any_xisf = any(os.path.splitext(p)[1].lower() == ".xisf" for p in paths)
    use_proc_pool = (not any_xisf) and _USE_PROCESS_POOL_FOR_ASSETS
    Executor = ProcessPoolExecutor if use_proc_pool else ThreadPoolExecutor
    pool_kind = "process" if use_proc_pool else "thread"
    status_cb(f"MFDeconv: measuring PSFs/masks/varmaps with {max_workers} {pool_kind}s…")

    # ---- helper: pad-or-crop a 2D array to (Ht,Wt), centered ----
    def _center_pad_or_crop_2d(a2d: np.ndarray, Ht: int, Wt: int, fill: float = 1.0) -> np.ndarray:
        a2d = np.asarray(a2d, dtype=np.float32)
        H, W = int(a2d.shape[0]), int(a2d.shape[1])
        # crop first if bigger
        y0 = max(0, (H - Ht) // 2); x0 = max(0, (W - Wt) // 2)
        y1 = min(H, y0 + Ht);       x1 = min(W, x0 + Wt)
        cropped = a2d[y0:y1, x0:x1]
        ch, cw = cropped.shape
        if ch == Ht and cw == Wt:
            return np.ascontiguousarray(cropped, dtype=np.float32)
        # pad if smaller
        out = np.full((Ht, Wt), float(fill), dtype=np.float32)
        oy = (Ht - ch) // 2; ox = (Wt - cw) // 2
        out[oy:oy+ch, ox:ox+cw] = cropped
        return out

    # ---- optional: build one mask from the reference frame and reuse ----
    base_ref_mask = None
    if make_masks and star_mask_ref_path:
        try:
            status_cb(f"Star mask: using reference frame for all masks → {os.path.basename(star_mask_ref_path)}")
            ref_chw = _FRAME_LRU.get(star_mask_ref_path, Ht, Wt, "luma")  # (1,H,W) or (H,W)
            L = ref_chw[0] if (ref_chw.ndim == 3) else ref_chw           # 2D float32

            vmc = (varmap_cfg or {})
            sky_map, rms_map, err_scalar = _sep_background_precompute(
                L, bw=int(vmc.get("bw", 64)), bh=int(vmc.get("bh", 64))
            )
            smc = (star_mask_cfg or {})
            base_ref_mask = _star_mask_from_precomputed(
                L, sky_map, err_scalar,
                thresh_sigma = smc.get("thresh_sigma", THRESHOLD_SIGMA),
                max_objs     = smc.get("max_objs", STAR_MASK_MAXOBJS),
                grow_px      = smc.get("grow_px", GROW_PX),
                ellipse_scale= smc.get("ellipse_scale", ELLIPSE_SCALE),
                soft_sigma   = smc.get("soft_sigma", SOFT_SIGMA),
                max_radius_px= smc.get("max_radius_px", MAX_STAR_RADIUS),
                keep_floor   = smc.get("keep_floor", KEEP_FLOOR),
                max_side     = smc.get("max_side", STAR_MASK_MAXSIDE),
                status_cb    = status_cb,
            )
            # keep mask compact
            if base_ref_mask is not None and base_ref_mask.dtype != np.uint8:
                base_ref_mask = (base_ref_mask > 0.5).astype(np.uint8, copy=False)
            # free temps
            del L, sky_map, rms_map
            gc.collect()
        except Exception as e:
            status_cb(f"⚠️ Star mask (reference) failed: {e}. Falling back to per-frame masks.")
            base_ref_mask = None

    # for GUI safety, queue logs from workers and flush in the main thread
    from queue import SimpleQueue
    log_queue: SimpleQueue = SimpleQueue()

    def enqueue_logs(lines):
        for s in lines:
            log_queue.put(s)

    psfs       = [None] * n
    masks      = ([None] * n) if make_masks else None
    vars_      = ([None] * n) if make_varmaps else None  # Option B: keep None placeholders
    var_paths  = ([None] * n) if make_varmaps else None  # on-disk paths for varmaps
    make_masks_in_worker = bool(make_masks and (base_ref_mask is None))

    # --- worker thunk (thread mode hits shared cache; process mode has its own worker fn) ---
    def _compute_one(i: int, path: str):
        with _limit_blas_threads(1):
            img_chw = _FRAME_LRU.get(path, Ht, Wt, color_mode)  # (C,H,W) float32
            arr2d = img_chw[0] if (img_chw.ndim == 3) else img_chw  # (H,W) float32
            try:
                hdr = _safe_primary_header(path)
            except Exception:
                hdr = fits.Header()
            pc = bool(str(color_mode).lower() != "luma" and img_chw.ndim == 3 and img_chw.shape[0] == 3)
            return _compute_frame_assets(
                i, (img_chw if pc else arr2d), hdr,
                make_masks=bool(make_masks_in_worker),
                make_varmaps=bool(make_varmaps),
                star_mask_cfg=star_mask_cfg,
                varmap_cfg=varmap_cfg,
                per_channel=pc,
            )

    # Optional: tighten the frame cache during this phase if your LRU supports it
    try:
        _FRAME_LRU.set_limits(max_items=max(4, max_workers + 2))
    except Exception:
        pass

    # --- submit jobs ---
    with Executor(max_workers=max_workers) as ex:
        futs = []
        for i, p in enumerate(paths, start=1):
            status_cb(f"MFDeconv: measuring PSF {i}/{n} …")
            if use_proc_pool:
                futs.append(ex.submit(
                    _compute_one_worker,
                    (i, p, bool(make_masks_in_worker), bool(make_varmaps), star_mask_cfg, varmap_cfg, Ht, Wt, color_mode)
                ))
            else:
                futs.append(ex.submit(_compute_one, i, p))

        done_cnt = 0
        for fut in as_completed(futs):
            res = fut.result()
            i, psf, m, v, vpath, logs = _normalize_assets_result(res)

            idx = i - 1
            psfs[idx] = psf
            if masks is not None:
                masks[idx] = m
            if vars_ is not None:
                vars_[idx] = v
            if var_paths is not None:
                var_paths[idx] = vpath

            enqueue_logs(logs)

            try:
                _FRAME_LRU.drop(paths[idx])
            except Exception:
                pass

            done_cnt += 1
            while not log_queue.empty():
                try:
                    status_cb(log_queue.get_nowait())
                except Exception:
                    break

            if (done_cnt % 8) == 0:
                gc.collect()

    # If we built a single reference mask, apply it to every frame (center pad/crop)
    if base_ref_mask is not None and masks is not None:
        for idx in range(n):
            masks[idx] = _center_pad_or_crop_2d(base_ref_mask, int(Ht), int(Wt), fill=1.0)

    # final flush of any remaining logs
    while not log_queue.empty():
        try:
            status_cb(log_queue.get_nowait())
        except Exception:
            break

    # save PSFs if requested
    if save_dir:
        for i, k in enumerate(psfs, start=1):
            if k is not None:
                fits.PrimaryHDU(k.astype(np.float32, copy=False)).writeto(
                    os.path.join(save_dir, f"psf_{i:03d}.fit"), overwrite=True
                )

    return psfs, masks, vars_, var_paths
_ALLOWED = re.compile(r"[^A-Za-z0-9_-]+")

# known FITS-style multi-extensions (rightmost-first match)
_KNOWN_EXTS = [
    ".fits.fz", ".fit.fz", ".fits.gz", ".fit.gz",
    ".fz", ".gz",
    ".fits", ".fit"
]

def _sanitize_token(s: str) -> str:
    s = _ALLOWED.sub("_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    return s

def _split_known_exts(p: Path) -> tuple[str, str]:
    """
    Return (name_body, full_ext) where full_ext is a REAL extension block
    (e.g. '.fits.fz'). Any junk like '.0s (1310x880)_MFDeconv' stays in body.
    """
    name = p.name
    for ext in _KNOWN_EXTS:
        if name.lower().endswith(ext):
            body = name[:-len(ext)]
            return body, ext
    # fallback: single suffix
    return p.stem, "".join(p.suffixes)

_SIZE_RE = re.compile(r"\(?\s*(\d{2,5})x(\d{2,5})\s*\)?", re.IGNORECASE)
_EXP_RE  = re.compile(r"(?<![A-Za-z0-9])(\d+(?:\.\d+)?)\s*s\b", re.IGNORECASE)
_RX_RE   = re.compile(r"(?<![A-Za-z0-9])(\d+)x\b", re.IGNORECASE)

def _extract_size(body: str) -> str | None:
    m = _SIZE_RE.search(body)
    return f"{m.group(1)}x{m.group(2)}" if m else None

def _extract_exposure_secs(body: str) -> str | None:
    m = _EXP_RE.search(body)
    if not m:
        return None
    secs = int(round(float(m.group(1))))
    return f"{secs}s"

def _strip_metadata_from_base(body: str) -> str:
    s = body

    # normalize common separators first
    s = s.replace(" - ", "_")

    # remove known trailing marker '_MFDeconv'
    s = re.sub(r"(?i)[\s_]+MFDeconv$", "", s)

    # remove parenthetical copy counters e.g. '(1)'
    s = re.sub(r"\(\s*\d+\s*\)$", "", s)

    # remove size (with or without parens) anywhere
    s = _SIZE_RE.sub("", s)

    # remove exposures like '0s', '0.5s', ' 45 s' (even if preceded by a dot)
    s = _EXP_RE.sub("", s)

    # remove any _#x tokens
    s = _RX_RE.sub("", s)

    # collapse whitespace/underscores and sanitize
    s = re.sub(r"[\s]+", "_", s)
    s = _sanitize_token(s)
    return s or "output"

def _canonical_out_name_prefix(base: str, r: int, size: str | None,
                               exposure_secs: str | None, tag: str = "MFDeconv") -> str:
    parts = [_sanitize_token(tag), _sanitize_token(base)]
    if size:
        parts.append(_sanitize_token(size))
    if exposure_secs:
        parts.append(_sanitize_token(exposure_secs))
    if int(max(1, r)) > 1:
        parts.append(f"{int(r)}x")
    return "_".join(parts)

def _sr_out_path(out_path: str, r: int) -> Path:
    """
    Build: MFDeconv_<base>[_<HxW>][_<secs>s][_2x], preserving REAL extensions.
    """
    p = Path(out_path)
    body, real_ext = _split_known_exts(p)

    # harvest metadata from the whole body (not Path.stem)
    size   = _extract_size(body)
    ex_sec = _extract_exposure_secs(body)

    # clean base
    base = _strip_metadata_from_base(body)

    new_stem = _canonical_out_name_prefix(base, r=int(max(1, r)), size=size, exposure_secs=ex_sec, tag="MFDeconv")
    return p.with_name(f"{new_stem}{real_ext}")

def _nonclobber_path(path: str) -> str:
    """
    Version collisions as '_v2', '_v3', ... (no spaces/parentheses).
    """
    p = Path(path)
    if not p.exists():
        return str(p)

    # keep the true extension(s)
    body, real_ext = _split_known_exts(p)

    # if already has _vN, bump it
    m = re.search(r"(.*)_v(\d+)$", body)
    if m:
        base = m.group(1); n = int(m.group(2)) + 1
    else:
        base = body; n = 2

    while True:
        candidate = p.with_name(f"{base}_v{n}{real_ext}")
        if not candidate.exists():
            return str(candidate)
        n += 1

def _iter_folder(basefile: str) -> str:
    d, fname = os.path.split(basefile)
    root, ext = os.path.splitext(fname)
    tgt = os.path.join(d, f"{root}.iters")
    if not os.path.exists(tgt):
        try:
            os.makedirs(tgt, exist_ok=True)
        except Exception:
            # last resort: suffix (n)
            n = 1
            while True:
                cand = os.path.join(d, f"{root}.iters ({n})")
                try:
                    os.makedirs(cand, exist_ok=True)
                    return cand
                except Exception:
                    n += 1
    return tgt

def _save_iter_image(arr, hdr_base, folder, tag, color_mode):
    """
    arr: numpy array (H,W) or (C,H,W) float32
    tag: 'seed' or 'iter_###'
    """
    if arr.ndim == 3 and arr.shape[0] not in (1, 3) and arr.shape[-1] in (1, 3):
        arr = np.moveaxis(arr, -1, 0)
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]

    hdr = fits.Header(hdr_base) if isinstance(hdr_base, fits.Header) else fits.Header()
    hdr['MF_PART'] = (str(tag), 'MFDeconv intermediate (seed/iter)')
    hdr['MF_COLOR'] = (str(color_mode), 'Color mode used')
    path = os.path.join(folder, f"{tag}.fit")
    # overwrite allowed inside the dedicated folder
    fits.PrimaryHDU(data=arr.astype(np.float32, copy=False), header=hdr).writeto(path, overwrite=True)
    return path


def _process_gui_events_safely():
    app = QApplication.instance()
    if app and QThread.currentThread() is app.thread():
        app.processEvents()

EPS = 1e-6

# -----------------------------
# Helpers: image prep / shapes
# -----------------------------

# new: lightweight loader that yields one frame at a time

def _to_luma_local(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float32)
    if a.ndim == 2:
        return a
    if a.ndim == 3:
        # mono fast paths
        if a.shape[-1] == 1:         # HWC mono
            return a[..., 0].astype(np.float32, copy=False)
        if a.shape[0] == 1:          # CHW mono
            return a[0].astype(np.float32, copy=False)
        # RGB
        if a.shape[-1] == 3:         # HWC RGB
            r, g, b = a[..., 0], a[..., 1], a[..., 2]
            return (0.2126*r + 0.7152*g + 0.0722*b).astype(np.float32, copy=False)
        if a.shape[0] == 3:          # CHW RGB
            r, g, b = a[0], a[1], a[2]
            return (0.2126*r + 0.7152*g + 0.0722*b).astype(np.float32, copy=False)
    # fallback: average last axis
    return a.mean(axis=-1).astype(np.float32, copy=False)

def _normalize_layout_single(a, color_mode):
    """
    Coerce to:
      - 'luma'       -> (H, W)
      - 'perchannel' -> (C, H, W); mono stays (1,H,W), RGB → (3,H,W)
    Accepts (H,W), (H,W,3), or (3,H,W).
    """
    a = np.asarray(a, dtype=np.float32)

    if color_mode == "luma":
        return _to_luma_local(a)  # returns (H,W)

    # perchannel
    if a.ndim == 2:
        return a[None, ...]                     # (1,H,W)  ← keep mono as 1 channel
    if a.ndim == 3 and a.shape[-1] == 3:
        return np.moveaxis(a, -1, 0)            # (3,H,W)
    if a.ndim == 3 and a.shape[0] in (1, 3):
        return a                                 # already (1,H,W) or (3,H,W)
    # fallback: average any weird shape into luma 1×H×W
    l = _to_luma_local(a)
    return l[None, ...]


def _normalize_layout_batch(arrs, color_mode):
    return [_normalize_layout_single(a, color_mode) for a in arrs]

def _common_hw(data_list):
    """Return minimal (H,W) across items; items are (H,W) or (C,H,W)."""
    Hs, Ws = [], []
    for a in data_list:
        if a.ndim == 2:
            H, W = a.shape
        else:
            _, H, W = a.shape
        Hs.append(H); Ws.append(W)
    return int(min(Hs)), int(min(Ws))

def _center_crop(arr, Ht, Wt):
    """
    Center-crop OR center-pad arr (H,W) or (C,H,W) to exactly (Ht,Wt).

    Previously this only cropped — if a source frame was SMALLER than the
    common (Ht,Wt) grid in either dimension (e.g. an aligned/derotated frame
    that ended up (3670,3670) when the common grid is (3670,5496)), slicing
    with [:Ht, :Wt] silently returned the smaller source size unchanged,
    producing a mismatched (3670,3670) array that later failed to broadcast
    against (3670,5496) arrays mid-solve. Now each axis is cropped if larger
    than target and zero-padded (centered) if smaller, so the result is
    ALWAYS exactly (Ht,Wt) or (C,Ht,Wt).
    """
    arr = np.asarray(arr)

    if arr.ndim == 2:
        H, W = arr.shape
        if H == Ht and W == Wt:
            return arr

        y0 = max(0, (H - Ht) // 2)
        x0 = max(0, (W - Wt) // 2)
        y1 = y0 + min(H, Ht)
        x1 = x0 + min(W, Wt)
        cropped = arr[y0:y1, x0:x1]

        ch, cw = cropped.shape
        if ch == Ht and cw == Wt:
            return cropped

        out = np.zeros((Ht, Wt), dtype=arr.dtype)
        oy = (Ht - ch) // 2
        ox = (Wt - cw) // 2
        out[oy:oy+ch, ox:ox+cw] = cropped
        return out

    else:
        C, H, W = arr.shape
        if H == Ht and W == Wt:
            return arr

        y0 = max(0, (H - Ht) // 2)
        x0 = max(0, (W - Wt) // 2)
        y1 = y0 + min(H, Ht)
        x1 = x0 + min(W, Wt)
        cropped = arr[:, y0:y1, x0:x1]

        _, ch, cw = cropped.shape
        if ch == Ht and cw == Wt:
            return cropped

        out = np.zeros((C, Ht, Wt), dtype=arr.dtype)
        oy = (Ht - ch) // 2
        ox = (Wt - cw) // 2
        out[:, oy:oy+ch, ox:ox+cw] = cropped
        return out

def _data_validity(a):
    """Bool validity for one frame, per sample: False where a sample is 0.0 (SASpro's
    no-data, e.g. registration borders, which can differ between channels) or non-finite;
    None if all valid. (H,W) when every channel has the same holes (mono, luma and most
    colour frames), else (C,H,W). Must be taken before _sanitize_numeric, which also turns
    NaN and negative noise into 0."""
    arr = np.asarray(a)
    bad = (arr == 0) | ~np.isfinite(arr)
    if not bad.any():
        return None
    if bad.ndim == 3 and (bad.shape[0] == 1 or not (bad != bad[:1]).any()):
        bad = bad[0]
    return ~bad

def _sanitize_numeric(a):
    """Replace NaN/Inf, clip negatives, make contiguous float32."""
    a = np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)
    a = np.clip(a, 0.0, None).astype(np.float32, copy=False)
    return np.ascontiguousarray(a)

# -----------------------------
# PSF utilities
# -----------------------------

def _gaussian_psf(fwhm_px: float, ksize: int) -> np.ndarray:
    sigma = max(fwhm_px, 1.0) / 2.3548
    r = (ksize - 1) / 2
    y, x = np.mgrid[-r:r+1, -r:r+1]
    g = np.exp(-(x*x + y*y) / (2*sigma*sigma))
    g /= (np.sum(g) + EPS)
    return g.astype(np.float32, copy=False)

def _estimate_fwhm_from_header(hdr) -> float:
    for key in ("FWHM", "FWHM_PIX", "PSF_FWHM"):
        if key in hdr:
            try:
                val = float(hdr[key])
                if np.isfinite(val) and val > 0:
                    return val
            except Exception:
                pass
    return float("nan")

def _estimate_fwhm_from_image(arr) -> float:
    if sep is None:
        return float("nan")
    try:
        img = _contig(_to_luma_local(arr))
        bkg = sep.Background(img)
        data = _contig(img - bkg.back())
        try:
            err = bkg.globalrms
        except Exception:
            err = float(np.median(bkg.rms()))

        sep.set_extract_pixstack(5_000_000)
        sep.set_sub_object_limit(4096)

        sources = None
        for thresh in [6.0, 15.0, 30.0, 50.0]:
            try:
                sources = sep.extract(data, thresh, err=err)
                break
            except Exception as e:
                msg = str(e).lower()
                if "pixel buffer" in msg or "deblending" in msg or "sub-object" in msg:
                    continue
                return float("nan")  # unexpected error

        if sources is None or len(sources) == 0:
            return float("nan")

        a = np.asarray(sources["a"], dtype=np.float32)
        b = np.asarray(sources["b"], dtype=np.float32)
        ab = (a + b) * 0.5
        sigma = float(np.median(ab[np.isfinite(ab) & (ab > 0)]))
        if not np.isfinite(sigma) or sigma <= 0:
            return float("nan")
        return 2.3548 * sigma
    except Exception:
        return float("nan")

def _auto_ksize_from_fwhm(fwhm_px: float, kmin: int = 11, kmax: int = 51) -> int:
    """
    Choose odd kernel size to cover about ±4σ.
    """
    sigma = max(fwhm_px, 1.0) / 2.3548
    r = int(math.ceil(4.0 * sigma))
    k = 2 * r + 1
    k = max(kmin, min(k, kmax))
    if (k % 2) == 0:
        k += 1
    return k

def _flip_kernel(psf):
    # PyTorch dislikes negative strides; make it contiguous.
    return np.flip(np.flip(psf, -1), -2).copy()

def _conv_same_np(img, psf):
    # img: (H,W) or (C,H,W) numpy
    import numpy.fft as fft
    def fftconv2(a, k):
        H, W = a.shape[-2:]
        kh, kw = k.shape
        pad_h, pad_w = H + kh - 1, W + kw - 1
        A = fft.rfftn(a, s=(pad_h, pad_w), axes=(-2, -1))
        K = fft.rfftn(k, s=(pad_h, pad_w), axes=(-2, -1))
        Y = A * K
        y = fft.irfftn(Y, s=(pad_h, pad_w), axes=(-2, -1))
        sh, sw = (kh - 1)//2, (kw - 1)//2
        return y[..., sh:sh+H, sw:sw+W]
    if img.ndim == 2:
        return fftconv2(img[None], psf)[0]
    else:
        return np.stack([fftconv2(img[c:c+1], psf)[0] for c in range(img.shape[0])], axis=0)

def _normalize_psf(psf):
    psf = np.maximum(psf, 0.0).astype(np.float32, copy=False)
    s = float(psf.sum())
    if not np.isfinite(s) or s <= EPS:
        return psf
    return (psf / s).astype(np.float32, copy=False)

def _soften_psf(psf, sigma_px=0.25):
    # optional tiny Gaussian soften to reduce ringing; sigma<=0 disables
    if sigma_px <= 0:
        return psf
    r = int(max(1, round(3 * sigma_px)))
    y, x = np.mgrid[-r:r+1, -r:r+1]
    g = np.exp(-(x*x + y*y) / (2 * sigma_px * sigma_px)).astype(np.float32)
    g /= g.sum() + EPS
    return _conv_same_np(psf[None], g)[0]

def _psf_fwhm_px(psf: np.ndarray) -> float:
    """Approximate FWHM (pixels) from second moments of a normalized kernel."""
    psf = np.maximum(psf, 0).astype(np.float32, copy=False)
    s = float(psf.sum())
    if s <= EPS:
        return float("nan")
    k = psf.shape[0]
    y, x = np.mgrid[:k, :k].astype(np.float32)
    cy = float((psf * y).sum() / s)
    cx = float((psf * x).sum() / s)
    var_y = float((psf * (y - cy) ** 2).sum() / s)
    var_x = float((psf * (x - cx) ** 2).sum() / s)
    sigma = math.sqrt(max(0.0, 0.5 * (var_x + var_y)))
    return 2.3548 * sigma  # FWHM≈2.355σ

STAR_MASK_MAXSIDE   = 2048
STAR_MASK_MAXOBJS   = 2000       # cap number of objects
VARMAP_SAMPLE_STRIDE = 8         # (kept for compat; currently unused internally)
THRESHOLD_SIGMA     = 2.0
KEEP_FLOOR          = 0.20
GROW_PX             = 8
MAX_STAR_RADIUS     = 16
SOFT_SIGMA          = 2.0
ELLIPSE_SCALE       = 1.2

def _sep_background_precompute(img_2d: np.ndarray, bw: int = 64, bh: int = 64):
    """
    One-time SEP background build; returns (sky_map, rms_map, err_scalar).

    Guarantees:
      - Always returns a 3-tuple (sky, rms, err)
      - sky/rms are float32 and same shape as img_2d
      - Robust to sep missing, sep errors, NaNs/Infs, and tiny frames
    """
    a = np.asarray(img_2d, dtype=np.float32)
    if a.ndim != 2:
        # be strict; callers expect 2D
        raise ValueError(f"_sep_background_precompute expects 2D, got shape={a.shape}")

    H, W = int(a.shape[0]), int(a.shape[1])
    if H == 0 or W == 0:
        # should never happen, but don't return empty tuple
        sky = np.zeros((H, W), dtype=np.float32)
        rms = np.ones((H, W), dtype=np.float32)
        return sky, rms, 1.0

    # --- robust fallback builder (works for any input) ---
    def _fallback():
        # Use finite-only stats if possible
        finite = np.isfinite(a)
        if finite.any():
            vals = a[finite]
            med = float(np.median(vals))
            mad = float(np.median(np.abs(vals - med))) + 1e-6
        else:
            med = 0.0
            mad = 1.0
        sky = np.full((H, W), med, dtype=np.float32)
        rms = np.full((H, W), 1.4826 * mad, dtype=np.float32)
        err = float(np.median(rms))
        return sky, rms, err

    # If sep isn't available, always fallback
    if sep is None:
        return _fallback()

    # SEP is present: sanitize input and clamp tile sizes
    # sep can choke on NaNs/Infs
    if not np.isfinite(a).all():
        # replace non-finite with median of finite values (or 0)
        finite = np.isfinite(a)
        fill = float(np.median(a[finite])) if finite.any() else 0.0
        a = np.where(finite, a, fill).astype(np.float32, copy=False)

    a = np.ascontiguousarray(a, dtype=np.float32)

    # Clamp bw/bh to image size; SEP doesn't like bw/bh > dims
    bw = int(max(8, min(int(bw), W)))
    bh = int(max(8, min(int(bh), H)))

    try:
        b = sep.Background(a, bw=bw, bh=bh, fw=3, fh=3)

        sky = np.asarray(b.back(), dtype=np.float32)
        rms = np.asarray(b.rms(), dtype=np.float32)

        # Ensure shape sanity (SEP should match, but be paranoid)
        if sky.shape != a.shape or rms.shape != a.shape:
            return _fallback()

        # globalrms sometimes isn't available depending on SEP build
        err = float(getattr(b, "globalrms", np.nan))
        if not np.isfinite(err) or err <= 0:
            # robust scalar: median rms
            err = float(np.median(rms)) if rms.size else 1.0

        return sky, rms, err

    except Exception:
        # If SEP blows up for any reason, degrade gracefully
        return _fallback()


def _star_mask_from_precomputed(
    img_2d: np.ndarray,
    sky_map: np.ndarray,
    err_scalar: float,
    *,
    thresh_sigma: float,
    max_objs: int,
    grow_px: int,
    ellipse_scale: float,
    soft_sigma: float,
    max_radius_px: int,
    keep_floor: float,
    max_side: int,
    status_cb=lambda s: None,
    light_prof=None,
    light_floor: float = 0.0,
) -> np.ndarray:
    """
    Build a KEEP weight map using a *downscaled detection / full-res draw* path.
    **Never writes to img_2d**; all drawing happens in a fresh `mask_u8`.

    light_prof / light_floor: each star's disk also reaches out to where its light
    (its flux x light_prof, a per-pixel radial profile per unit flux) is still at or
    above light_floor; that radius is not capped by max_radius_px.
    """
    # Optional OpenCV fast path
    try:
        import cv2 as _cv2
        _HAS_CV2 = True
    except Exception:
        _HAS_CV2 = False
        _cv2 = None  # type: ignore

    H, W = map(int, img_2d.shape)

    # Residual for detection (contiguous, separate buffer)
    data_sub = np.ascontiguousarray((img_2d - sky_map).astype(np.float32))

    # Downscale *detection only* to speed up, never the draw step
    det = data_sub
    scale = 1.0
    if max_side and max(H, W) > int(max_side):
        scale = float(max(H, W)) / float(max_side)
        if _HAS_CV2:
            det = _cv2.resize(
                det,
                (max(1, int(round(W / scale))), max(1, int(round(H / scale)))),
                interpolation=_cv2.INTER_AREA
            )
        else:
            s = int(max(1, round(scale)))
            det = det[:(H // s) * s, :(W // s) * s].reshape(H // s, s, W // s, s).mean(axis=(1, 3))
            scale = float(s)

    # Set generous limits before any extraction — adaptive threshold does the rest
    sep.set_extract_pixstack(5_000_000)
    sep.set_sub_object_limit(4096)

    thresholds = [thresh_sigma, thresh_sigma*2, thresh_sigma*4,
                  thresh_sigma*8, thresh_sigma*16]
    objs = None; used = float("nan"); raw = 0
    for t in thresholds:
        try:
            cand = sep.extract(det, thresh=float(t), err=float(err_scalar))
        except Exception as e:
            msg = str(e).lower()
            if "pixel buffer" in msg or "deblending" in msg or "sub-object" in msg:
                status_cb(f"Star mask: dense field, stepping threshold to next level (was {t:.1f}σ)")
                continue
            raise  # unexpected — don't swallow it
        n = 0 if cand is None else len(cand)
        if n == 0:          continue
        if n > max_objs*12: continue
        objs, raw, used = cand, n, float(t)
        break

    if objs is None or len(objs) == 0:
        try:
            cand = sep.extract(det, thresh=thresholds[-1], err=float(err_scalar), minarea=9)
        except Exception:
            cand = None
        if cand is None or len(cand) == 0:
            status_cb("Star mask: no sources found (mask disabled for this frame).")
            return np.ones((H, W), dtype=np.float32, order="C")
        objs, raw, used = cand, len(cand), float(thresholds[-1])

    # Brightest max_objs
    if "flux" in objs.dtype.names:
        idx = np.argsort(objs["flux"])[-int(max_objs):]
        objs = objs[idx]
    else:
        objs = objs[:int(max_objs)]
    kept = len(objs)

    # ---- draw back on full-res into a brand-new buffer ----
    mask_u8 = np.zeros((H, W), dtype=np.uint8, order="C")
    s_back = float(scale)
    MR = int(max(1, max_radius_px))
    G  = int(max(0, grow_px))
    ES = float(max(0.1, ellipse_scale))
    lp = None
    if light_prof is not None and light_floor > 0 and "flux" in objs.dtype.names:
        lp = np.asarray(light_prof, dtype=np.float64)

    def _light_r(o):
        # the profile only falls, so the count of radii at/above the floor is the reach
        f = float(o["flux"]) * s_back * s_back      # detection ran on an area-averaged copy
        return int(np.count_nonzero(f * lp >= light_floor)) if f > 0 else 0

    drawn = 0
    if _HAS_CV2:
        for o in objs:
            x = int(round(float(o["x"]) * s_back))
            y = int(round(float(o["y"]) * s_back))
            if not (0 <= x < W and 0 <= y < H):
                continue
            a = float(o["a"]) * s_back
            b = float(o["b"]) * s_back
            r = int(math.ceil(ES * max(a, b)))
            r = min(max(r, 0) + G, MR)
            if lp is not None:
                r = max(r, _light_r(o))
            if r <= 0:
                continue
            _cv2.circle(mask_u8, (x, y), r, 1, thickness=-1, lineType=_cv2.LINE_8)
            drawn += 1
    else:
        for o in objs:
            x = int(round(float(o["x"]) * s_back))
            y = int(round(float(o["y"]) * s_back))
            if not (0 <= x < W and 0 <= y < H):
                continue
            a = float(o["a"]) * s_back
            b = float(o["b"]) * s_back
            r = int(math.ceil(ES * max(a, b)))
            r = min(max(r, 0) + G, MR)
            if lp is not None:
                r = max(r, _light_r(o))
            if r <= 0:
                continue
            y0 = max(0, y - r); y1 = min(H, y + r + 1)
            x0 = max(0, x - r); x1 = min(W, x + r + 1)
            yy, xx = np.ogrid[y0:y1, x0:x1]
            disk = (yy - y)*(yy - y) + (xx - x)*(xx - x) <= r*r
            mask_u8[y0:y1, x0:x1][disk] = 1
            drawn += 1

    # Feather + convert to keep weights
    m = mask_u8.astype(np.float32, copy=False)
    if soft_sigma > 0:
        try:
            if _HAS_CV2:
                k = int(max(1, int(round(3*soft_sigma)))*2 + 1)
                m = _cv2.GaussianBlur(m, (k, k), float(soft_sigma),
                                      borderType=_cv2.BORDER_REFLECT)
            else:
                from scipy.ndimage import gaussian_filter
                m = gaussian_filter(m, sigma=float(soft_sigma), mode="reflect")
        except Exception:
            pass
        np.clip(m, 0.0, 1.0, out=m)

    keep = 1.0 - m
    kf = float(max(0.0, min(0.99, keep_floor)))
    keep = kf + (1.0 - kf) * keep
    np.clip(keep, 0.0, 1.0, out=keep)

    status_cb(f"Star mask: thresh={used:.3g} | detected={raw} | kept={kept} | drawn={drawn} | keep_floor={keep_floor}")
    return np.ascontiguousarray(keep, dtype=np.float32)


def _ensure_scratch_dir(scratch_dir: str | None) -> str:
    """Ensure a writable scratch directory exists; default to system temp."""
    if scratch_dir is None or not isinstance(scratch_dir, str) or not scratch_dir.strip():
        scratch_dir = tempfile.gettempdir()
    os.makedirs(scratch_dir, exist_ok=True)
    return scratch_dir

def _mm_unique_path(scratch_dir: str, tag: str, ext: str = ".mm") -> str:
    """Return a unique file path (closed fd) for a memmap file."""
    fd, path = tempfile.mkstemp(prefix=f"sas_{tag}_", suffix=ext, dir=scratch_dir)
    try:
        os.close(fd)
    except Exception:
        pass
    return path

def _variance_map_from_precomputed(
    img_2d: np.ndarray,
    sky_map: np.ndarray,
    rms_map: np.ndarray,
    hdr,
    *,
    smooth_sigma: float,
    floor: float,
    status_cb=lambda s: None
) -> np.ndarray:
    img = np.clip(np.asarray(img_2d, dtype=np.float32), 0.0, None)
    var_bg_dn2 = np.maximum(rms_map, 1e-6) ** 2
    obj_dn = np.clip(img - sky_map, 0.0, None)

    gain = None
    for k in ("EGAIN", "GAIN", "GAIN1", "GAIN2"):
        if k in hdr:
            try:
                g = float(hdr[k]);  gain = g if (np.isfinite(g) and g > 0) else None
                if gain is not None: break
            except Exception as e:
                import logging
                logging.debug(f"Exception suppressed: {type(e).__name__}: {e}")

    # Shot-noise coefficient from the frame itself (sky variance / sky level),
    # never 1/gain: the frames here are normalized to [0,1] while the header gain
    # is per ADU, so 1/gain made the shot term ~65000x too big. Every upward noise
    # spike then got a tiny weight and every downward one a huge one, and the
    # solve came out low: sky -6 %, star flux -20..30 % on real IC 410 Ha frames.
    # (`gain` is still read above, for nothing but this note.)
    sky_med  = float(np.median(sky_map))
    varbg_med= float(np.median(var_bg_dn2))
    a_shot = (varbg_med / sky_med) if sky_med > 1e-6 else 0.0
    a_shot = float(np.clip(a_shot, 0.0, 10.0))

    v = var_bg_dn2 + a_shot * obj_dn
    if smooth_sigma > 0:
        try:
            import cv2 as _cv2
            k = int(max(1, int(round(3*smooth_sigma)))*2 + 1)
            v = _cv2.GaussianBlur(v, (k,k), float(smooth_sigma), borderType=_cv2.BORDER_REFLECT)
        except Exception:
            try:
                from scipy.ndimage import gaussian_filter
                v = gaussian_filter(v, sigma=float(smooth_sigma), mode="reflect")
            except Exception:
                pass

    np.clip(v, float(floor), None, out=v)
    try:
        rms_med = float(np.median(np.sqrt(var_bg_dn2)))
        status_cb(f"Variance map: sky_med={float(np.median(sky_map)):.3g} DN | rms_med={rms_med:.3g} DN | smooth_sigma={smooth_sigma} | floor={floor}")
    except Exception:
        pass
    return v.astype(np.float32, copy=False)


def _variance_map_from_precomputed_memmap(
    luma: np.ndarray,
    sky_map: np.ndarray,
    rms_map: np.ndarray,
    hdr,
    *,
    smooth_sigma: float = 1.0,
    floor: float = 1e-8,
    tile_hw: tuple[int, int] = (512, 512),
    scratch_dir: str | None = None,
    tag: str = "varmap",
    status_cb=lambda s: None,
    progress_cb=lambda f, m="": None,
) -> str:
    """
    Compute a per-pixel variance map exactly like _variance_map_from_precomputed,
    but stream to a disk-backed memmap file (RAM bounded). Returns the file path.
    """
    luma    = np.asarray(luma, dtype=np.float32)
    sky_map = np.asarray(sky_map, dtype=np.float32)
    rms_map = np.asarray(rms_map, dtype=np.float32)

    H, W = int(luma.shape[0]), int(luma.shape[1])
    th, tw = int(tile_hw[0]), int(tile_hw[1])

    scratch_dir = _ensure_scratch_dir(scratch_dir)
    var_path = _mm_unique_path(scratch_dir, tag, ext=".mm")

    # create writeable memmap
    var_mm = np.memmap(var_path, mode="w+", dtype=np.float32, shape=(H, W))

    tiles = [(y, min(y + th, H), x, min(x + tw, W)) for y in range(0, H, th) for x in range(0, W, tw)]
    total = len(tiles)

    for ti, (y0, y1, x0, x1) in enumerate(tiles, start=1):
        # compute tile using the existing exact routine
        v_tile = _variance_map_from_precomputed(
            luma[y0:y1, x0:x1],
            sky_map[y0:y1, x0:x1],
            rms_map[y0:y1, x0:x1],
            hdr,
            smooth_sigma=smooth_sigma,
            floor=floor,
            status_cb=lambda _s: None
        )
        var_mm[y0:y1, x0:x1] = v_tile

        # free tile buffer promptly to avoid resident growth
        del v_tile

        # periodic flush + progress
        if (ti & 7) == 0 or ti == total:
            try: var_mm.flush()
            except Exception as e:
                import logging
                logging.debug(f"Exception suppressed: {type(e).__name__}: {e}")
        try:
            progress_cb(ti / float(total), f"varmap tiles {ti}/{total}")
        except Exception:
            pass

    try: var_mm.flush()
    except Exception as e:
        import logging
        logging.debug(f"Exception suppressed: {type(e).__name__}: {e}")
    # drop the handle (Option B)
    del var_mm

    status_cb(f"Variance map written (memmap): {var_path} ({H}x{W})")
    return var_path



# -----------------------------
# Robust weighting (Huber)
# -----------------------------

_HUBER_PER_PIXEL = True     # Huber threshold = |delta| x per-pixel sigma when a variance map exists
_PAPER_STOP = True          # stop when successive clipped updates stop changing (paper App. C)
_PAPER_STOP_TOL = 1e-4      # mean |u_k / u_(k-1) - 1| over pixels with data; paper: 1e-4..1e-6
_MODEL_VARIANCE = True      # variance shot term from the seed model, not each frame's own pixels
_FAST_PREP = True           # PSFs + star mask from the GPU median seed, no per-frame detection
_HALO_PSF = True            # PSF = each frame's core + the halo measured on the seed (FFT path)
_HALO_RMAX = 60             # px out to which the seed halo is measured
_HALO_EE = 0.9995           # kernel radius: where the halo (with its power-law tail) holds this share
_HALO_FRACTION_FAR = 0.75   # share of the outer halo (beyond 2-3 FWHM): 0.5 left a plateau, 1.0 undershot
_HALO_FRACTION = 0.5        # share of the halo beyond the core that is deconvolved (1.0 rings)
_CONV_MODE = "auto"         # torch convolutions: "auto" (time both once), "fft" or "direct"
_HUBER_STAR_ABS = 0.8       # |Huber delta| inside star footprints when the user's is larger (nebula keeps theirs)
_REGION_STOP = True         # stars, shadows and highlights each stop on their own (mfdeconv_prep.RegionStop)
_STAR_ITERS = 3             # iterations the star footprints get, then they keep that state
_SHADOW_TOL = 3e-4          # stop for the low-SNR nebula (more iterations there only add mottle)
_HIGHLIGHT_TOL = 3e-5       # stop for the high-SNR nebula
_HIGHLIGHT_SNR = 10.0       # seed signal-to-noise where shadows turn into highlights (soft, /2 .. x2)
_FREEZE_GROW_PX = None      # the stars stop region's grow; None = the star mask's own Dilate (grow_px)
_FREEZE_LIGHT_SIGMA = 1.0   # ...and out to where each star's own light falls below this x seed noise; 0 = off
_HIDE_FROZEN_STARS = True   # once the stars stop, the data under their region drops out of the update
_REJECTION_SINGLE_PASS = True   # 0 < strength < 1: one solve, rejected samples at weight 1 - strength
_FAST_SKY = True            # model-variance sky noise from NumPy cells (False: SEP, one frame at a time)


def _stack_kernels(kernels) -> np.ndarray:
    """Per-channel kernels as one (C,k,k) array, each centred in the largest size."""
    k = max(int(x.shape[-1]) for x in kernels) | 1
    out = np.zeros((len(kernels), k, k), dtype=np.float32)
    for c, x in enumerate(kernels):
        kh, kw = x.shape[-2:]
        oy, ox = (k - kh) // 2, (k - kw) // 2
        out[c, oy:oy + kh, ox:ox + kw] = x
    return out


def _per_channel_kernel(K, fn):
    """Apply fn (2-D kernel -> 2-D kernel) to a kernel or to each channel of a (C,k,k) stack."""
    K = np.asarray(K)
    if K.ndim == 3:
        return _stack_kernels([fn(K[c]) for c in range(K.shape[0])])
    return fn(K)


def _psf_tensor(K):
    """(1,1,k,k) for one kernel, (C,1,k,k) for per-channel kernels."""
    t = _to_t(_contig(K))
    return t[None, None] if t.ndim == 2 else t[:, None]


def _estimate_scalar_variance_t(r):
    # r: tensor on device
    med = torch.median(r)
    mad = torch.median(torch.abs(r - med)) + 1e-6
    return (1.4826 * mad) ** 2

def _estimate_scalar_variance(a):
    med = np.median(a)
    mad = np.median(np.abs(a - med)) + 1e-6
    return float((1.4826 * mad) ** 2)

def _weight_map(y, pred, huber_delta, var_map=None, mask=None, delta_scale=None):
    """
    W = [psi(r)/r] * 1/(var + eps) * mask, psi=Huber
    If huber_delta<0, delta = (-huber_delta) * RMS(residual) via MAD.
    y,pred: (H,W) or (C,H,W). var_map is 2D, mask (H,W) or (C,H,W); broadcast if needed.

    Supports both NumPy arrays and torch tensors.
    """
    is_torch = ("torch" in globals()) and (torch is not None) and torch.is_tensor(y)

    if is_torch:
        r = y - pred

        # auto delta
        delta_map = None
        if huber_delta < 0 and _HUBER_PER_PIXEL and var_map is not None:
            # Per-pixel threshold, |delta| x that pixel's sigma (Sukurdeep et al. 2025,
            # Eq. 13-17: the residual is scaled by sigma_i before the Huber test). One
            # frame-wide RMS made a bright star's core, noisy only because it is
            # bright, look like an outlier: the cores were down-weighted and the solve
            # lost ~12 % of star flux on real IC 410 Ha frames.
            sd = torch.sqrt(torch.clamp(var_map, min=1e-12))
            if sd.ndim == 2 and r.ndim == 3:
                sd = sd.unsqueeze(0)
            # delta_scale: a per-pixel |delta| (the user's on the nebula, smaller near stars)
            delta_map = ((-huber_delta) if delta_scale is None else delta_scale) * sd
            delta = 0.0
        elif huber_delta < 0:
            med = torch.median(r)
            mad = torch.median(torch.abs(r - med)) + 1e-6
            rms = 1.4826 * mad
            delta = float((-huber_delta) * torch.clamp(rms, min=1e-6).item())
        else:
            delta = float(huber_delta)

        absr = torch.abs(r)

        if delta_map is not None:
            psi_over_r = torch.where(absr <= delta_map, torch.ones_like(r, dtype=r.dtype),
                                     delta_map / (absr + EPS))
        elif delta > 0.0:
            delta_t = torch.tensor(delta, dtype=r.dtype, device=r.device)
            psi_over_r = torch.where(
                absr <= delta_t,
                torch.ones_like(r, dtype=r.dtype),
                delta_t / (absr + EPS)
            )
        else:
            psi_over_r = torch.ones_like(r, dtype=r.dtype)

        if var_map is None:
            # scalar variance estimate from residual
            medv = torch.median(r)
            madv = torch.median(torch.abs(r - medv)) + 1e-6
            rmsv = 1.4826 * madv
            v = torch.clamp(rmsv * rmsv, min=1e-8)
            v = torch.full_like(r, v)
        else:
            v = var_map
            if v.ndim == 2 and r.ndim == 3:
                v = v.unsqueeze(0).expand_as(r)
            v = torch.clamp(v, min=1e-8)

        w = psi_over_r / (v + EPS)

        if mask is not None:
            m = mask if mask.ndim == w.ndim else (mask.unsqueeze(0) if w.ndim == 3 else mask)
            w = w * m

        return torch.nan_to_num(w, nan=0.0, posinf=0.0, neginf=0.0)

    # ---------------- NumPy path ----------------
    r = y - pred

    delta_map = None
    if huber_delta < 0 and _HUBER_PER_PIXEL and var_map is not None:
        # per-pixel threshold, see the torch branch
        sd = np.sqrt(np.maximum(var_map, 1e-12)).astype(np.float32, copy=False)
        if sd.ndim == 2 and r.ndim == 3:
            sd = sd[None, ...]
        delta_map = ((-huber_delta) if delta_scale is None else delta_scale) * sd
        delta = 0.0
    elif huber_delta < 0:
        med = np.median(r)
        mad = np.median(np.abs(r - med)) + 1e-6
        rms = 1.4826 * mad
        delta = (-huber_delta) * max(rms, 1e-6)
    else:
        delta = huber_delta

    absr = np.abs(r)
    if delta_map is not None:
        psi_over_r = np.where(absr <= delta_map, 1.0, delta_map / (absr + EPS)).astype(np.float32, copy=False)
    elif float(delta) > 0:
        psi_over_r = np.where(absr <= delta, 1.0, delta / (absr + EPS)).astype(np.float32, copy=False)
    else:
        psi_over_r = np.ones_like(r, dtype=np.float32)

    if var_map is None:
        v = _estimate_scalar_variance(r)
    else:
        v = var_map
        if v.ndim == 2 and r.ndim == 3:
            v = v[None, ...]
        v = np.clip(v, 1e-8, None).astype(np.float32, copy=False)

    w = psi_over_r / (v + EPS)

    if mask is not None:
        m = mask if mask.ndim == w.ndim else (mask[None, ...] if w.ndim == 3 else mask)
        w = w * m

    return np.nan_to_num(w, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)

# -----------------------------
# Torch / conv
# -----------------------------

def _fftshape_same(H, W, kh, kw):
    return H + kh - 1, W + kw - 1

# ---------- Torch FFT helpers (FIXED: carry padH/padW) ----------
def _precompute_torch_psf_ffts(psfs, flip_psf, H, W, device, dtype):
    tfft = torch.fft
    psf_fft, psfT_fft = [], []
    for k, kT in zip(psfs, flip_psf):
        kh, kw = k.shape
        padH, padW = _fftshape_same(H, W, kh, kw)

        # shift the small kernels to the origin, then FFT into padded size
        k_small  = torch.as_tensor(np.ascontiguousarray(k),  device=device, dtype=dtype)
        kT_small = torch.as_tensor(np.ascontiguousarray(kT), device=device, dtype=dtype)

        Kf  = tfft.rfftn(k_small,  s=(padH, padW))
        KTf = tfft.rfftn(kT_small, s=(padH, padW))

        psf_fft.append((Kf,  padH, padW, kh, kw))
        psfT_fft.append((KTf, padH, padW, kh, kw))
    return psf_fft, psfT_fft



# ---------- NumPy FFT helpers ----------
def _precompute_np_psf_ffts(psfs, flip_psf, H, W):
    import numpy.fft as fft
    meta, Kfs, KTfs = [], [], []
    for k, kT in zip(psfs, flip_psf):
        kh, kw = k.shape[-2:]                     # (k,k) or per-channel (C,k,k)
        fftH, fftW = _fftshape_same(H, W, kh, kw)
        Kfs.append( fft.rfftn(k,  s=(fftH, fftW), axes=(-2, -1)) )
        KTfs.append(fft.rfftn(kT, s=(fftH, fftW), axes=(-2, -1)) )
        meta.append((kh, kw, fftH, fftW))
    return Kfs, KTfs, meta

def _fft_conv_same_np(a, Kf, kh, kw, fftH, fftW, out):
    """'Same' convolution with the kernel whose rfft (size fftH x fftW) is Kf.

    Edges are reflect-padded, as in _conv_same_torch. Zero padding made the
    prediction too dim at the borders, so CPU runs pumped the outer ~10 px up
    (outermost column 2.2x too bright) and that still-moving edge held the stop
    criterion up (18 iterations instead of 12). The padded plane is exactly
    fftH x fftW, so the circular transform leaves the valid region wrap-free.
    """
    import numpy.fft as fft
    pt, pl = kh // 2, kw // 2
    pad = ((pt, kh - pt - 1), (pl, kw - pl - 1))
    # valid region starts at k-1 for odd AND even kernels, which is where torch's
    # reflect-pad + correlate puts it (SR kernels are r*k, even for r = 2)
    sh, sw = kh - 1, kw - 1
    planes = a[None] if a.ndim == 2 else a
    H, W = planes.shape[-2:]
    acc = []
    for c in range(planes.shape[0]):
        ap = np.pad(planes[c], pad, mode="reflect")
        Kc = Kf[c] if getattr(Kf, "ndim", 2) == 3 else Kf          # per-channel kernels
        y = fft.irfftn(fft.rfftn(ap, s=(fftH, fftW)) * Kc, s=(fftH, fftW))
        acc.append(y[sh:sh + H, sw:sw + W])
    out[...] = acc[0] if a.ndim == 2 else np.stack(acc, 0)
    return out



def _torch_device():
    if TORCH_OK and (torch is not None):
        if hasattr(torch, "cuda") and torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        # DirectML: we passed dml_device from outer scope; keep a module-global
        if globals().get("dml_ok", False) and globals().get("dml_device", None) is not None:
            return globals()["dml_device"]
    return torch.device("cpu")

def _to_t(x: np.ndarray):
    if not (TORCH_OK and (torch is not None)):
        raise RuntimeError("Torch path requested but torch is unavailable")
    device = _torch_device()
    t = torch.from_numpy(x)
    # DirectML wants explicit .to(device)
    return t.to(device, non_blocking=True) if str(device) != "cpu" else t

def _contig(x):
    return np.ascontiguousarray(x, dtype=np.float32)

def _conv_same_torch(img_t, psf_t):
    """
    img_t: torch tensor on DEVICE, (H,W) or (C,H,W)
    psf_t: torch tensor on DEVICE, (1,1,kh,kw)  (single kernel)
    Pads with 'reflect' to avoid zero-padding ringing.
    """
    kh, kw = psf_t.shape[-2:]
    pad = (kw // 2, kw - kw // 2 - 1,  # left, right
           kh // 2, kh - kh // 2 - 1)  # top, bottom

    if img_t.ndim == 2:
        x = img_t[None, None]
        x = torch.nn.functional.pad(x, pad, mode="reflect")
        with torch.backends.cudnn.flags(enabled=True, benchmark=False, deterministic=True):
            y = torch.nn.functional.conv2d(x, psf_t, padding=0)
        return y[0, 0]
    else:
        C = img_t.shape[0]
        x = img_t[None]
        x = torch.nn.functional.pad(x, pad, mode="reflect")
        # per-channel kernels arrive as (C,1,k,k); a single one is shared
        w = psf_t if psf_t.shape[0] == C else psf_t.repeat(C, 1, 1, 1)
        with torch.backends.cudnn.flags(enabled=True, benchmark=False, deterministic=True):
            y = torch.nn.functional.conv2d(x, w, padding=0, groups=C)
        return y[0]

def _safe_inference_context():
    """
    Return a valid, working no-grad context:
      - prefer torch.inference_mode() if it exists *and* can be entered,
      - otherwise fall back to torch.no_grad(),
      - if torch is unavailable, return NO_GRAD.
    """
    if not (TORCH_OK and (torch is not None)):
        return NO_GRAD

    # DirectML cannot run inference tensors ("Cannot set version_counter for
    # inference tensor" on the first conv), though entering the context works.
    try:
        if _torch_device().type == "privateuseone":
            return torch.no_grad
    except Exception:
        pass
    cm = getattr(torch, "inference_mode", None)
    if cm is None:
        return torch.no_grad

    #sasprobe inference_mode once; if it explodes on this build, fall back.
    try:
        with cm():
            pass
        return cm
    except Exception:
        return torch.no_grad

class _Bits:
    """A (H,W) or (C,H,W) bool map packed eight to a byte along W (np.packbits): 1/8 of a bool map,
    1/32 of a float32 one. The no-data and rejection maps of 83 frames of 47 MP take
    0.5 GB each this way, against 3.9 GB as bool and 15.6 GB as float32."""
    __slots__ = ("p", "shape")

    def __init__(self, b):
        b = np.asarray(b, dtype=bool)
        self.shape = tuple(int(s) for s in b.shape)
        self.p = np.packbits(b, axis=-1)

    def np(self, step=1):
        """bool (H,W) or (C,H,W), or every step-th row and column of it."""
        p = self.p if step == 1 else self.p[..., ::step, :]
        u = np.unpackbits(p, axis=-1, count=self.shape[-1])
        if step != 1:
            u = u[..., ::step]
        return u.view(bool)

    def t(self, like):
        """1.0 / 0.0 on like's device in like's dtype; unpacked there on CUDA / CPU."""
        dev = like.device
        if dev.type in ("cuda", "cpu"):
            p = torch.as_tensor(self.p, device=dev)
            sh = torch.arange(7, -1, -1, dtype=torch.uint8, device=dev)
            u = torch.bitwise_and(torch.bitwise_right_shift(p.unsqueeze(-1), sh), 1)
            return u.reshape(*p.shape[:-1], -1)[..., :self.shape[-1]].to(like.dtype)
        return torch.as_tensor(self.np().view(np.uint8), device=dev).to(like.dtype)


def _bits_sub(b, step):
    """Every step-th row and column of a bool map or _Bits, as bool."""
    return b.np(step) if isinstance(b, _Bits) else np.asarray(b)[..., ::step, ::step]


class _FrameMask:
    """One frame's data weights kept in parts: the star mask (one float map shared by every
    frame), the no-data validity and the rejection map (packed bits, per frame). They are
    combined per frame where used (on the GPU in the torch loop). Built as full float maps
    they took ~75 s per solve pass on 83 frames and 83 x 187 MB of copies."""
    __slots__ = ("star", "valid", "rej", "rej_w")

    def __init__(self, star=None, valid=None, rej=None, rej_w=0.0):
        # rej_w: weight a rejected sample keeps (0 = left out; soft single-pass rejection)
        self.star, self.valid, self.rej, self.rej_w = star, valid, rej, float(rej_w)

    def empty(self):
        return self.star is None and self.valid is None and self.rej is None


def _frame_mask_np(fm):
    if fm is None or not isinstance(fm, _FrameMask):
        return fm
    if fm.empty():
        return None
    m = None if fm.star is None else np.asarray(fm.star, dtype=np.float32)
    for b, w0 in ((fm.valid, 0.0), (fm.rej, fm.rej_w)):
        if b is not None:
            f = (b.np() if isinstance(b, _Bits) else np.asarray(b)).astype(np.float32)
            if w0 != 0.0:
                f = w0 + (1.0 - w0) * f
            m = f if m is None else m * f
    return m


def _frame_mask_t(fm, like, cache):
    """Torch version. The star mask is uploaded once while frames share it (the fast prep's
    one mask); per-frame masks (the per-frame fallback) replace it, so at most one is
    held on the device. The bit maps are unpacked on the device per frame."""
    if fm is None or not isinstance(fm, _FrameMask):
        return None if fm is None else torch.as_tensor(fm, dtype=like.dtype, device=like.device)
    if fm.empty():
        return None
    m = None
    if fm.star is not None:
        if cache.get("star_src") is not fm.star:
            cache["star"] = None
            cache["star"] = like.new_tensor(np.asarray(fm.star, dtype=np.float32))
            cache["star_src"] = fm.star
        m = cache["star"]
    for b, w0 in ((fm.valid, 0.0), (fm.rej, fm.rej_w)):
        if b is not None:
            if isinstance(b, _Bits):
                bt = b.t(like)
            else:
                bt = torch.as_tensor(np.ascontiguousarray(b).view(np.uint8), device=like.device).to(like.dtype)
            if w0 != 0.0:
                bt = w0 + (1.0 - w0) * bt
            m = bt if m is None else m * bt
    return m


def _ensure_bool_masks(masks, hws):
    """Rejection maps per frame as _Bits (True = use the sample), fitted to each frame's (H,W)."""
    out = []
    for hw, m in zip(hws, masks):
        hw = tuple(int(v) for v in hw)
        if m is None:
            out.append(None)
            continue
        if isinstance(m, _Bits):
            if m.shape == hw:
                out.append(m)
                continue
            mm = m.np()
        else:
            mm = np.asarray(m)
            if mm.ndim == 3:
                mm = mm[0]
        if mm.shape != hw:
            mm = _center_crop(mm, hw[0], hw[1])
        out.append(_Bits(mm > 0))
    return out


def _fft_good_size(n: int) -> int:
    """Smallest m >= n with no prime factor above 7. cuFFT is fast there; on the raw
    padded sizes it measured 17-64 ms per 47 MP convolution and seconds for 3 channels."""
    m = int(n)
    while True:
        k = m
        for p in (2, 3, 5, 7):
            while k % p == 0:
                k //= p
        if k == 1:
            return m
        m += 1


_CONV_CHOICE = {}


class _ConvOps:
    """Forward (convolution with each frame's PSF) and adjoint (correlation with it) for
    the torch solver, by direct convolution (_conv_same_torch) or by FFT (cuFFT, no
    cuDNN), the same reflect-padded 'same' operator either way (they agree to float
    rounding).

    Direct cost grows with the kernel area (19 px: ~50 ms, 41 px: 130 ms per 47 MP
    frame); the FFT path costs the same for any size, which is what a kernel holding a
    star's whole halo (70-110 px) needs. Per frame: one kernel transform (the adjoint
    uses its conjugate), one inverse for the prediction, two forward/inverse pairs for
    the adjoint; the image transform is made once per iteration. "auto" times one
    frame's work both ways on the real image size and keeps the faster (once per shape,
    _CONV_CHOICE); a device without FFT support (some DirectML builds) stays on direct.
    """

    def __init__(self, psfs, psf_t, psfT_t, shape_hw, dtype, device, mode="auto", status_cb=lambda s: None):
        self.psfs, self.psf_t, self.psfT_t = psfs, psf_t, psfT_t
        self.H, self.W = int(shape_hw[0]), int(shape_hw[1])
        self.dtype, self.device = dtype, device
        self.fft = False
        self._xf = None
        self._kf = (None, None)
        kh, kw = (int(v) for v in psfs[0].shape[-2:])
        self.kh, self.kw = kh, kw
        if str(mode).lower() == "direct" or any(tuple(k.shape[-2:]) != (kh, kw) for k in psfs):
            return
        self.Nh = _fft_good_size(self.H + kh - 1)
        self.Nw = _fft_good_size(self.W + kw - 1)
        key = (self.H, self.W, kh, kw, int(psfs[0].shape[0]) if np.ndim(psfs[0]) == 3 else 1, str(device), str(mode))
        if key in _CONV_CHOICE:                  # e.g. a second solve pass: same answer
            self.fft = _CONV_CHOICE[key]
            return
        try:
            self.fft = self._choose(str(mode).lower(), status_cb)
        except Exception as e:
            self.fft = False
            status_cb(f"MFDeconv: FFT convolution unavailable here ({type(e).__name__}); using direct")
        _CONV_CHOICE[key] = self.fft

    def _pad(self, t):
        kh, kw = self.kh, self.kw
        return torch.nn.functional.pad(t[None], (kw // 2, kw - kw // 2 - 1, kh // 2, kh - kh // 2 - 1),
                                       mode="reflect")[0]

    def _kernel(self, fidx):
        if self._kf[0] != fidx:
            k = torch.as_tensor(np.ascontiguousarray(self.psfs[fidx]), dtype=self.dtype, device=self.device)
            self._kf = (fidx, torch.fft.rfft2(k, s=(self.Nh, self.Nw)))
        return self._kf[1]

    def begin(self, x):
        """Once per iteration, before the frame loop: the transform every frame shares."""
        if self.fft:
            t = x if x.ndim == 3 else x[None]
            self._xf = torch.fft.rfft2(self._pad(t), s=(self.Nh, self.Nw))
            self._kf = (None, None)

    def forward(self, x, fidx):
        if not self.fft:
            return _conv_same_torch(x, self.psf_t[fidx])
        y = torch.fft.irfft2(self._xf * self._kernel(fidx), s=(self.Nh, self.Nw))
        y = y[..., self.kh - 1:self.kh - 1 + self.H, self.kw - 1:self.kw - 1 + self.W]
        return y if x.ndim == 3 else y[0]

    def adjoint(self, a, fidx):
        if not self.fft:
            return _conv_same_torch(a, self.psfT_t[fidx])
        t = a if a.ndim == 3 else a[None]
        A = torch.fft.rfft2(self._pad(t), s=(self.Nh, self.Nw))
        c = torch.fft.irfft2(A * torch.conj(self._kernel(fidx)), s=(self.Nh, self.Nw))[..., :self.H, :self.W]
        return c if a.ndim == 3 else c[0]

    def _choose(self, mode, status_cb):
        import time as _time
        C = int(self.psfs[0].shape[0]) if np.ndim(self.psfs[0]) == 3 else 1
        x = torch.rand((C, self.H, self.W), dtype=self.dtype, device=self.device)

        def frame(use_fft):
            self.fft = use_fft
            self.begin(x)
            self._kf = (None, None)
            p = self.forward(x, 0)
            self.adjoint(p, 0)
            self.adjoint(p, 0)

        def sync():
            if self.device.type == "cuda":
                torch.cuda.synchronize()
        frame(True); sync()                   # also proves the device can do it
        if mode == "fft":
            return True
        times = {}
        t0 = _time.perf_counter()
        frame(True); sync()
        times[True] = _time.perf_counter() - t0
        # Direct cost is proportional to the output pixels, so it is timed on a quarter of
        # the frame and scaled. Timing it on the full frame twice cost ~20 s per run for
        # 314 px SR kernels (~10 s a frame); a warm-up already far slower than FFT decides.
        h = min(self.H, max(self.H // 4, 4 * self.kh))
        xs = x[:, :h].contiguous()

        def strip():
            p = _conv_same_torch(xs, self.psf_t[0])
            _conv_same_torch(p, self.psfT_t[0])
            _conv_same_torch(p, self.psfT_t[0])

        t0 = _time.perf_counter()
        strip(); sync()
        times[False] = (_time.perf_counter() - t0) * self.H / h
        if times[False] < 3.0 * times[True]:  # close: time it again, warmed up
            t0 = _time.perf_counter()
            strip(); sync()
            times[False] = (_time.perf_counter() - t0) * self.H / h
        pick = times[True] < times[False]
        status_cb(f"MFDeconv: {self.kh}x{self.kw} kernels: FFT {1000 * times[True]:.0f} ms vs direct "
                  f"{1000 * times[False]:.0f} ms per frame -> {'FFT' if pick else 'direct'}")
        return pick


def _ensure_mask_list(masks, data):
    # 1s where valid, 0s where invalid (soft edges allowed)
    if masks is None:
        return [np.ones_like(a if a.ndim==2 else a[0], dtype=np.float32) for a in data]
    out = []
    memo = {}                                # one mask shared by every frame: prepared once
    for a, m in zip(data, masks):
        base = a if a.ndim==2 else a[0]      # mask is 2D; shared across channels
        if m is None:
            out.append(np.ones_like(base, dtype=np.float32))
        elif id(m) in memo and memo[id(m)].shape == base.shape:
            out.append(memo[id(m)])
        else:
            mm = np.asarray(m, dtype=np.float32)
            if mm.ndim == 3:   # tolerate (1,H,W) or (C,H,W)
                mm = mm[0]
            if mm.shape != base.shape:
                # center crop to match (common intersection already applied)
                Ht, Wt = base.shape
                mm = _center_crop(mm, Ht, Wt)
            # keep as float weights in [0,1] (do not threshold!)
            memo[id(m)] = np.clip(mm.astype(np.float32, copy=False), 0.0, 1.0)
            out.append(memo[id(m)])
    return out

def _ensure_var_list(variances, data):
    # If None, we’ll estimate a robust scalar per frame on-the-fly.
    if variances is None:
        return [None]*len(data)
    out = []
    for a, v in zip(data, variances):
        if v is None:
            out.append(None)
        else:
            vv = np.asarray(v, dtype=np.float32)
            if vv.ndim == 3:
                vv = vv[0]
            base = a if a.ndim==2 else a[0]
            if vv.shape != base.shape:
                Ht, Wt = base.shape
                vv = _center_crop(vv, Ht, Wt)
            # clip tiny/negatives
            vv = np.clip(vv, 1e-8, None).astype(np.float32, copy=False)
            out.append(vv)
    return out

# ---- SR operators (downsample / upsample-sum) ----
def _downsample_avg(img, r: int):
    """Average-pool over non-overlapping r×r blocks. Works for (H,W) or (C,H,W)."""
    if r <= 1:
        return img
    a = np.asarray(img, dtype=np.float32)
    if a.ndim == 2:
        H, W = a.shape
        Hs, Ws = (H // r) * r, (W // r) * r
        a = a[:Hs, :Ws].reshape(Hs//r, r, Ws//r, r).mean(axis=(1,3))
        return a
    else:
        C, H, W = a.shape
        Hs, Ws = (H // r) * r, (W // r) * r
        a = a[:, :Hs, :Ws].reshape(C, Hs//r, r, Ws//r, r).mean(axis=(2,4))
        return a

def _upsample_sum(img, r: int, target_hw: tuple[int,int] | None = None):
    """Adjoint of average-pooling: replicate-sum each pixel into an r×r block.
       For (H,W) or (C,H,W). If target_hw given, center-crop/pad to that size.
    """
    if r <= 1:
        return img
    a = np.asarray(img, dtype=np.float32)
    if a.ndim == 2:
        H, W = a.shape
        out = np.kron(a, np.ones((r, r), dtype=np.float32))
    else:
        C, H, W = a.shape
        out = np.stack([np.kron(a[c], np.ones((r, r), dtype=np.float32)) for c in range(C)], axis=0)
    if target_hw is not None:
        Ht, Wt = target_hw
        out = _center_crop(out, Ht, Wt)
    return out

def _gaussian2d(ksize: int, sigma: float) -> np.ndarray:
    r = (ksize - 1) // 2
    y, x = np.mgrid[-r:r+1, -r:r+1].astype(np.float32)
    g = np.exp(-(x*x + y*y)/(2.0*sigma*sigma)).astype(np.float32)
    g /= g.sum() + EPS
    return g

def _conv2_same_np(a: np.ndarray, k: np.ndarray) -> np.ndarray:
    # lightweight wrap for 2D conv on (H,W) or (C,H,W) with same-size output
    return _conv_same_np(a if a.ndim==3 else a[None], k)[0] if a.ndim==2 else _conv_same_np(a, k)

def _solve_super_psf_from_native(f_native: np.ndarray, r: int, sigma: float = 1.1,
                                 iters: int = 500, lr: float = 0.1) -> np.ndarray:
    """Super-res PSF for any kernel size. A halo kernel (70-160 px) solved whole took
    ~18 s per frame; only its core needs the solve (below), the smooth halo is lifted by
    the same sum-preserving replicate + tent interpolation, and the two are cross-faded."""
    f = np.asarray(f_native, dtype=np.float64)
    K = int(f.shape[0])
    CORE = 41
    if K <= CORE + 8:
        return _solve_super_psf_core(f_native, r, sigma=sigma, iters=iters, lr=lr)
    r = int(r)
    c, h0 = K // 2, CORE // 2
    f = np.clip(f, 0.0, None); f /= max(float(f.sum()), 1e-12)
    core = f[c - h0:c + h0 + 1, c - h0:c + h0 + 1]
    s_core = float(core.sum())
    h_core = _solve_super_psf_core(core, r, sigma=sigma, iters=iters, lr=lr).astype(np.float64) * s_core
    t1 = np.concatenate([np.arange(1, r + 1), np.arange(r - 1, 0, -1)]).astype(np.float64)
    t = np.outer(t1, t1); t /= t.sum()
    big = _conv_same_np(np.kron(f, np.ones((r, r))) / (r * r), t)          # smooth lift, sum kept
    Kr, Cr = K * r, CORE * r
    o = (Kr - Cr) // 2
    yy, xx = np.mgrid[0:Cr, 0:Cr] - (Cr - 1) / 2.0
    w = np.clip(((Cr / 2.0) - np.hypot(yy, xx)) / (2.0 * r), 0.0, 1.0)  # 1 inside, fades over the last 2 native px
    big[o:o + Cr, o:o + Cr] = w * h_core + (1.0 - w) * big[o:o + Cr, o:o + Cr]
    return _normalize_psf(np.clip(big, 0.0, None).astype(np.float32))


def _solve_super_psf_core(f_native: np.ndarray, r: int, sigma: float = 1.1,
                          iters: int = 500, lr: float = 0.1) -> np.ndarray:
    """
    Super-res PSF h, (r*k)x(r*k) for a k x k native PSF f, with f = sum_pool(h) * g_sigma.
    Returns h normalised to sum 1.

    D is SUM pooling. The solve forward model is y = mean_pool(h * x) with x in
    native per-pixel units, so a native point of flux F is F * r^2 in one
    super-res pixel and images as F * sum_pool(h): f = sum_pool(h) * g. With mean
    pooling the fit could reach only 1/r^2 of f's amplitude and squeezed h into
    the narrowest core it could, and SR runs barely deconvolved (FWHM -23 % against
    -32 % at r = 1, star flux 0.72, on real IC 410 Ha frames).

    sum_pool cannot see how flux sits inside each r x r block, so h is solved as
    h = U(q): q native, U = replicate + tent (linear-interpolation smooth), by
    Richardson-Lucy on q. The old gradient fits left that sub-pixel structure to
    chance: Adam (GPU, lr 0.1 against pixel values ~1e-3) and plain gradient descent
    (CPU, which kept part of the zero-insertion comb) gave different kernels, and
    the same SR run came out at star flux 0.88 on CUDA and 0.98 on CPU. Pure NumPy
    now, so every device gets the same kernel. `lr` is kept for callers, unused.
    """
    f = np.clip(np.asarray(f_native, dtype=np.float64), 0.0, None)
    k = int(f.shape[0]); assert f.shape[0] == f.shape[1]
    f /= max(float(f.sum()), 1e-12)
    r = int(r)
    g = _gaussian2d(k, max(sigma, 1e-3)).astype(np.float64)          # native pre-blur (paper 4.2)
    t1 = np.concatenate([np.arange(1, r + 1), np.arange(r - 1, 0, -1)]).astype(np.float64)
    t = np.outer(t1, t1); t /= t.sum()                               # replicate + tent = linear interp
    blk = np.ones((r, r))

    def U(q):                       # native -> super, smooth, sum-preserving
        return _conv_same_np(np.kron(q, blk) / (r * r), t)

    def pool(e):                    # sum pooling
        return e.reshape(k, r, k, r).sum(axis=(1, 3))

    def A(q):
        return _conv_same_np(pool(U(q)), g)

    def At(e):                      # g and t are symmetric: their adjoints are themselves
        return pool(_conv_same_np(np.kron(_conv_same_np(e, g), blk), t)) / (r * r)

    norm = np.maximum(At(np.ones_like(f)), 1e-12)
    q = f + 1e-6 * f.max()                                           # positive everywhere
    q /= q.sum()
    for _ in range(max(10, int(iters))):
        q = q * At(f / np.maximum(A(q), 1e-12)) / norm
        q /= max(float(q.sum()), 1e-12)
    return _normalize_psf(U(q).astype(np.float32))


def _downsample_avg_t(x, r: int):
    """
    Average-pool over non-overlapping r×r blocks.
    Works for (H,W) or (C,H,W). Crops to multiples of r.
    """
    if r <= 1:
        return x
    if x.ndim == 2:
        H, W = x.shape
        Hr, Wr = (H // r) * r, (W // r) * r
        if Hr == 0 or Wr == 0:
            return x  # nothing to pool
        x2 = x[:Hr, :Wr]
        return x2.view(Hr // r, r, Wr // r, r).mean(dim=(1, 3))
    else:
        C, H, W = x.shape
        Hr, Wr = (H // r) * r, (W // r) * r
        if Hr == 0 or Wr == 0:
            return x
        x2 = x[:, :Hr, :Wr]
        return x2.view(C, Hr // r, r, Wr // r, r).mean(dim=(2, 4))

def _upsample_sum_t(x, r: int):
    if r <= 1:
        return x
    if x.ndim == 2:
        return x.repeat_interleave(r, dim=0).repeat_interleave(r, dim=1)
    else:
        return x.repeat_interleave(r, dim=-2).repeat_interleave(r, dim=-1)

def _sep_bg_rms(frames):
    """Return a robust background RMS using SEP's background model on the first frame."""
    if sep is None or not frames:
        return None
    try:
        y0 = frames[0] if frames[0].ndim == 2 else frames[0][0]  # use luma/first channel
        a = np.ascontiguousarray(y0, dtype=np.float32)
        b = sep.Background(a, bw=64, bh=64, fw=3, fh=3)
        try:
            rms_val = float(b.globalrms)
        except Exception:
            # some SEP builds don’t expose globalrms; fall back to the map’s median
            rms_val = float(np.median(np.asarray(b.rms(), dtype=np.float32)))
        return rms_val
    except Exception:
        return None

# =========================
# Memory/streaming helpers
# =========================

def _approx_bytes(arr_like_shape, dtype=np.float32):
    """Rough byte estimator for a given shape/dtype."""
    return int(np.prod(arr_like_shape)) * np.dtype(dtype).itemsize



def _read_shape_fast(path) -> tuple[int,int,int]:
    if _is_xisf(path):
        a, _ = _load_image_array(path)
        if a is None:
            raise ValueError(f"No data in {path}")
        a = np.asarray(a)
    else:
        with fits.open(path, memmap=True, ignore_missing_simple=True) as hdul:
            a = hdul[0].data
            if a is None:
                raise ValueError(f"No data in {path}")

    # common logic for both XISF and FITS
    if a.ndim == 2:
        H, W = a.shape
        return (1, int(H), int(W))
    if a.ndim == 3:
        if a.shape[-1] in (1, 3):      # HWC
            C = int(a.shape[-1]); H = int(a.shape[0]); W = int(a.shape[1])
            return (1 if C == 1 else 3, H, W)
        if a.shape[0] in (1, 3):       # CHW
            return (int(a.shape[0]), int(a.shape[1]), int(a.shape[2]))
    s = tuple(map(int, a.shape))
    H, W = s[-2], s[-1]
    return (1, H, W)

def _read_tile_fits_any(path: str, y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
    """FITS/XISF-aware tile read: returns spatial tile; supports 2D, HWC, and CHW."""
    ext = os.path.splitext(path)[1].lower()

    if ext == ".xisf":
        a, _ = _load_image_array(path)  # helper returns array-like + hdr/metadata
        if a is None:
            raise ValueError(f"XISF loader returned None for {path}")
        a = np.asarray(a)
        if a.ndim == 2:  # HW
            return np.array(a[y0:y1, x0:x1], copy=True)
        elif a.ndim == 3:
            if a.shape[-1] in (1, 3):            # HWC
                out = a[y0:y1, x0:x1, :]
                if out.shape[-1] == 1:
                    out = out[..., 0]
                return np.array(out, copy=True)
            elif a.shape[0] in (1, 3):           # CHW
                out = a[:, y0:y1, x0:x1]
                if out.shape[0] == 1:
                    out = out[0]
                return np.array(out, copy=True)
            else:
                raise ValueError(f"Unsupported XISF 3D shape {a.shape} in {path}")
        else:
            raise ValueError(f"Unsupported XISF ndim {a.ndim} in {path}")

    # FITS
    with fits.open(path, memmap=True, ignore_missing_simple=True) as hdul:
        a = None
        for h in hdul:
            if getattr(h, "data", None) is not None:
                a = h.data
                break
        if a is None:
            raise ValueError(f"No image data in {path}")

        a = np.asarray(a)

        if a.ndim == 2:                           # HW
            return np.array(a[y0:y1, x0:x1], copy=True)

        if a.ndim == 3:
            if a.shape[0] in (1, 3):              # CHW (planes, rows, cols)
                out = a[:, y0:y1, x0:x1]
                if out.shape[0] == 1: out = out[0]
                return np.array(out, copy=True)
            if a.shape[-1] in (1, 3):             # HWC
                out = a[y0:y1, x0:x1, :]
                if out.shape[-1] == 1: out = out[..., 0]
                return np.array(out, copy=True)

        # Fallback: assume last two axes are spatial (…, H, W)
        try:
            out = a[(..., slice(y0, y1), slice(x0, x1))]
            return np.array(out, copy=True)
        except Exception:
            raise ValueError(f"Unsupported FITS data shape {a.shape} in {path}")

def _select_io_workers(n_frames: int,
                       user_io_workers: int | None,
                       tile_hw: tuple[int,int] = (256,256),
                       disk_bound: bool = True) -> int:
    """Heuristic picker for I/O threadpool size."""
    try:
        cpu = os.cpu_count() or 4
    except Exception:
        cpu = 4

    if user_io_workers is not None:
        # Respect caller, but clamp to sane bounds
        return max(1, min(cpu, int(user_io_workers)))

    # Default: don’t oversubscribe CPU; don’t exceed frame count
    base = min(cpu, 8, int(n_frames))

    # If we’re disk-bound (memmaps/tiling) or tiles are small, cap lower to reduce thrash
    th, tw = tile_hw
    if disk_bound or (th * tw <= 256 * 256):
        base = min(base, 4)

    return max(1, base)


def _seed_median_streaming(
    paths,
    Ht,
    Wt,
    *,
    color_mode="luma",
    tile_hw=(256, 256),
    status_cb=lambda s: None,
    progress_cb=lambda f, m="": None,
    io_workers: int = 4,
    scratch_dir: str | None = None,
    tile_loader=None,              # NEW
):
    import time
    import gc
    from concurrent.futures import ThreadPoolExecutor, as_completed
    scratch_dir = _ensure_scratch_dir(scratch_dir)
    th, tw = int(tile_hw[0]), int(tile_hw[1])

    # Prefer channel hint from tile_loader (so we don't reopen original files)
    if str(color_mode).lower() == "luma":
        want_c = 1
    else:
        want_c = getattr(tile_loader, "want_c", None)
        if not want_c:
            want_c = _infer_channels_from_tile(paths[0], Ht, Wt)

    seed = (np.zeros((Ht, Wt), np.float32)
            if want_c == 1 else np.zeros((want_c, Ht, Wt), np.float32))

    tiles = [(y, min(y + th, Ht), x, min(x + tw, Wt))
             for y in range(0, Ht, th)
             for x in range(0, Wt, tw)]
    total    = len(tiles)
    n_frames = len(paths)

    io_workers_eff = _select_io_workers(n_frames, io_workers, tile_hw=tile_hw, disk_bound=True)

    def _tile_msg(ti, tn): return f"median tiles {ti}/{tn}"
    done = 0

    def _read_slab_for_channel(y0, y1, x0, x1, csel=None):
        h, w = (y1 - y0), (x1 - x0)
        # use fp16 slabs to halve peak RAM; we cast to f32 only for the median op
        slab = np.empty((n_frames, h, w), np.float16)

        def _load_one(i):
            if tile_loader is not None:
                t = tile_loader(i, y0, y1, x0, x1, csel=csel)
            else:
                t = _read_tile_fits_any(paths[i], y0, y1, x0, x1)
                # luma/channel selection only for file reads
                if want_c == 1:
                    if t.ndim != 2:
                        t = _to_luma_local(t)
                else:
                    if t.ndim == 2:
                        pass
                    elif t.ndim == 3 and t.shape[-1] == 3:
                        t = t[..., int(csel)]
                    elif t.ndim == 3 and t.shape[0] == 3:
                        t = t[int(csel)]
                    else:
                        t = _to_luma_local(t)

            # normalize to [0,1] if integer; store as fp16
            if t.dtype.kind in "ui":
                t = (t.astype(np.float32) / (float(np.iinfo(t.dtype).max) or 1.0)).astype(np.float16)
            else:
                t = t.astype(np.float16, copy=False)
            return i, np.ascontiguousarray(t, dtype=np.float16)

        done_local = 0
        with ThreadPoolExecutor(max_workers=min(io_workers_eff, n_frames)) as ex:
            futures = [ex.submit(_load_one, i) for i in range(n_frames)]
            for fut in as_completed(futures):
                i, t2d = fut.result()
                if t2d.shape != (h, w):
                    raise RuntimeError(
                        f"Tile read mismatch at frame {i}: got {t2d.shape}, expected {(h, w)} "
                        f"tile={(y0,y1,x0,x1)}"
                    )
                slab[i] = t2d
                done_local += 1
                if (done_local & 7) == 0 or done_local == n_frames:
                    tile_base = done / total
                    tile_span = 1.0 / total
                    inner     = done_local / n_frames
                    progress_cb(tile_base + 0.8 * tile_span * inner, _tile_msg(done + 1, total))
        return slab

    for (y0, y1, x0, x1) in tiles:
        h, w = (y1 - y0), (x1 - x0)
        t0 = time.perf_counter()

        if want_c == 1:
            slab = _read_slab_for_channel(y0, y1, x0, x1)
            t1 = time.perf_counter()
            med_np = np.median(slab.astype(np.float32, copy=False), axis=0).astype(np.float32, copy=False)
            t2 = time.perf_counter()
            seed[y0:y1, x0:x1] = med_np
            status_cb(f"seed tile {y0}:{y1},{x0}:{x1} I/O={t1-t0:.3f}s  median=CPU={t2-t1:.3f}s")
        else:
            for c in range(int(want_c)):
                slab = _read_slab_for_channel(y0, y1, x0, x1, csel=c)
                med_np = np.median(slab.astype(np.float32, copy=False), axis=0).astype(np.float32, copy=False)
                seed[c, y0:y1, x0:x1] = med_np

        # free tile buffers aggressively
        del slab
        try: del med_np
        except Exception as e:
            import logging
            logging.debug(f"Exception suppressed: {type(e).__name__}: {e}")

        done += 1
        if (done & 1) == 0:
            gc.collect()  # encourage RSS to drop
        progress_cb(done / total, _tile_msg(done, total))
        if (done & 3) == 0:
            _process_gui_events_safely()

    status_cb(f"Median seed (CPU): want_c={want_c}, seed_shape={seed.shape}")
    return seed

def _seed_bootstrap_streaming(paths, Ht, Wt, color_mode,
                              bootstrap_frames: int = 20,
                              clip_sigma: float = 5.0,
                              status_cb=lambda s: None,
                              progress_cb=None):
    """
    Seed = average first B frames, estimate global MAD threshold, masked-mean on B,
    then stream the remaining frames with σ-clipped Welford μ–σ updates.

    Returns float32, CHW for per-channel mode, or CHW(1,...) for luma (your caller later squeezes if needed).
    """
    def p(frac, msg):
        if progress_cb:
            progress_cb(float(max(0.0, min(1.0, frac))), msg)

    n = len(paths)
    B = int(max(1, min(int(bootstrap_frames), n)))
    status_cb(f"Seed: bootstrap={B}, clip_sigma={clip_sigma}")

    # ---------- pass 1: running mean over the first B frames (Welford μ only) ----------
    cnt = None
    mu  = None
    for i, pth in enumerate(paths[:B], 1):
        ys, _ = _stack_loader_memmap([pth], Ht, Wt, color_mode)
        x = ys[0].astype(np.float32, copy=False)
        if mu is None:
            mu  = x.copy()
            cnt = np.ones_like(x, dtype=np.float32)
        else:
            delta = x - mu
            cnt  += 1.0
            mu   += delta / cnt
        if (i == B) or (i % 4) == 0:
            p(0.20 * (i / float(B)), f"bootstrap mean {i}/{B}")

    # ---------- pass 2: estimate a *global* MAD around μ using strided samples ----------
    stride = 4 if max(Ht, Wt) > 1500 else 2
    # CHW or HW → build a slice that keeps C and strides H,W
    samp_slices = (slice(None) if mu.ndim == 3 else slice(None),
                   slice(None, None, stride),
                   slice(None, None, stride)) if mu.ndim == 3 else \
                  (slice(None, None, stride), slice(None, None, stride))

    mad_samples = []
    for i, pth in enumerate(paths[:B], 1):
        ys, _ = _stack_loader_memmap([pth], Ht, Wt, color_mode)
        x = ys[0].astype(np.float32, copy=False)
        d = np.abs(x - mu)
        mad_samples.append(d[samp_slices].ravel())
        if (i == B) or (i % 8) == 0:
            p(0.35 + 0.10 * (i / float(B)), f"bootstrap MAD {i}/{B}")

    # robust MAD estimate (scalar) → 4·MAD clip band
    mad_est = float(np.median(np.concatenate(mad_samples).astype(np.float32)))
    thr = 4.0 * max(mad_est, 1e-6)

    # ---------- pass 3: masked mean over first B frames using the global threshold ----------
    sum_acc = np.zeros_like(mu, dtype=np.float32)
    cnt_acc = np.zeros_like(mu, dtype=np.float32)
    for i, pth in enumerate(paths[:B], 1):
        ys, _ = _stack_loader_memmap([pth], Ht, Wt, color_mode)
        x = ys[0].astype(np.float32, copy=False)
        m = (np.abs(x - mu) <= thr).astype(np.float32, copy=False)
        sum_acc += x * m
        cnt_acc += m
        if (i == B) or (i % 4) == 0:
            p(0.48 + 0.12 * (i / float(B)), f"masked mean {i}/{B}")

    seed = mu.copy()
    np.divide(sum_acc, np.maximum(cnt_acc, 1.0), out=seed, where=(cnt_acc > 0.5))

    # ---------- pass 4: μ–σ streaming on the remaining frames (σ-clipped Welford) ----------
    M2  = np.zeros_like(seed, dtype=np.float32)     # sum of squared diffs
    cnt = np.full_like(seed, float(B), dtype=np.float32)
    mu  = seed.astype(np.float32, copy=False)

    remain = n - B
    k = float(clip_sigma)
    for j, pth in enumerate(paths[B:], 1):
        ys, _ = _stack_loader_memmap([pth], Ht, Wt, color_mode)
        x = ys[0].astype(np.float32, copy=False)

        var   = M2 / np.maximum(cnt - 1.0, 1.0)
        sigma = np.sqrt(np.maximum(var, 1e-12, dtype=np.float32))

        acc   = (np.abs(x - mu) <= (k * sigma)).astype(np.float32, copy=False)  # {0,1} mask
        n_new = cnt + acc
        delta = x - mu
        mu_n  = mu + (acc * delta) / np.maximum(n_new, 1.0)
        M2    = M2 + acc * delta * (x - mu_n)

        mu, cnt = mu_n, n_new

        if (j == remain) or (j % 8) == 0:
            p(0.60 + 0.40 * (j / float(max(1, remain))), f"μ–σ refine {j}/{remain}")

    return np.clip(mu, 0.0, None).astype(np.float32, copy=False)




def _seed_median_full_from_data(data_list):
    """
    data_list: list of np.ndarray each shaped either (H,W) or (C,H,W),
               already cropped/sanitized to the same size by the caller.
    Returns:   (H,W) or (C,H,W) median image in float32.
    """
    if not data_list:
        raise ValueError("Empty stack for median seed")

    a0 = data_list[0]
    if a0.ndim == 2:
        # (N, H, W) -> (H, W)
        cube = np.stack([np.asarray(a, dtype=np.float32, order="C") for a in data_list], axis=0)
        med = np.median(cube, axis=0).astype(np.float32, copy=False)
        return np.ascontiguousarray(med)
    else:
        # (N, C, H, W) -> (C, H, W)
        cube = np.stack([np.asarray(a, dtype=np.float32, order="C") for a in data_list], axis=0)
        med = np.median(cube, axis=0).astype(np.float32, copy=False)
        return np.ascontiguousarray(med)

def _infer_channels_from_tile(path: str, Ht: int, Wt: int) -> int:
    """
    Decide output channel count for median seeding in PerChannel mode.
    Returns 3 if the source is RGB, else 1.
    """
    C, _, _ = _read_shape_fast(path)  # (C,H,W) with C in {1,3}
    return 3 if C == 3 else 1


def _build_seed_running_mu_sigma_from_paths(paths, Ht, Wt, color_mode,
                                            *, bootstrap_frames=20, clip_sigma=5.0,
                                            status_cb=lambda s: None, progress_cb=lambda f,m='': None):
    K = max(1, min(int(bootstrap_frames), len(paths)))
    def _load_chw(i):
        ys, _ = _stack_loader_memmap([paths[i]], Ht, Wt, color_mode)
        return _as_chw(ys[0]).astype(np.float32, copy=False)
    x0 = _load_chw(0).copy()
    mean = x0; m2 = np.zeros_like(mean); count = 1
    for i in range(1, K):
        x = _load_chw(i); count += 1
        d = x - mean; mean += d/count; m2 += d*(x-mean)
        progress_cb(i/K*0.5, "μ-σ bootstrap")
    var = m2 / max(1, count-1); sigma = np.sqrt(np.clip(var, 1e-12, None)).astype(np.float32)
    lo = mean - float(clip_sigma)*sigma; hi = mean + float(clip_sigma)*sigma
    acc = np.zeros_like(mean); n=0
    for i in range(len(paths)):
        x = _load_chw(i); x = np.clip(x, lo, hi, out=x)
        acc += x; n += 1; progress_cb(0.5 + 0.5*(i+1)/len(paths), "clipped mean")
    seed = (acc/max(1,n)).astype(np.float32)
    return seed[0] if (seed.ndim==3 and seed.shape[0]==1) else seed

def _flush_memmaps(*arrs):
    for a in arrs:
        try:
            mm = a[0] if (isinstance(a, tuple) and isinstance(a[0], np.memmap)) else a
            if isinstance(mm, np.memmap):
                mm.flush()
        except Exception:
            pass

def _mm_create(shape, dtype=np.float32, scratch_dir=None, tag="mm"):
    root = scratch_dir or tempfile.gettempdir()
    os.makedirs(root, exist_ok=True)
    fd, path = tempfile.mkstemp(prefix=f"{tag}_", suffix=".dat", dir=root)
    os.close(fd)
    mm = np.memmap(path, mode="w+", dtype=dtype, shape=tuple(shape))
    return mm, path

def _mm_flush(*arrs):
    for a in arrs:
        try:
            if isinstance(a, np.memmap):
                a.flush()
        except Exception:
            pass

def _gauss_tile(a, sigma):
    """
    Small helper: Gaussian blur a tile (2D float32), reflect borders.
    Prefers OpenCV; falls back to SciPy; otherwise no-op.
    """
    if sigma <= 0:
        return a
    k = int(max(1, int(round(3*sigma))) * 2 + 1)
    try:
        import cv2
        return cv2.GaussianBlur(a, (k, k), float(sigma), borderType=cv2.BORDER_REFLECT)
    except Exception:
        try:
            from scipy.ndimage import gaussian_filter
            return gaussian_filter(a, sigma=float(sigma), mode="reflect")
        except Exception:
            return a

# 1) add a tiny helper near _prepare_frame_stack_memmap
def _make_memmap_tile_loader(frame_infos, max_open=32):
    """
    Returns tile_loader(i, y0,y1,x0,x1, csel=None) that slices from each frame's memmap.
    Keeps a tiny LRU cache of opened memmaps (handles only; not image-sized arrays).
    """
    opened = OrderedDict()

    def _open_mm(i):
        fi = frame_infos[i]
        mm = np.memmap(fi["path"], mode="r", dtype=fi["dtype"], shape=fi["shape"])
        opened[i] = mm
        # evict least-recently used beyond max_open
        while len(opened) > int(max_open):
            _, old = opened.popitem(last=False)
            try: del old
            except Exception as e:
                import logging
                logging.debug(f"Exception suppressed: {type(e).__name__}: {e}")
        return mm

    def tile_loader(i, y0, y1, x0, x1, csel=None):
        # reuse or open on demand
        mm = opened.get(i)
        if mm is None:
            mm = _open_mm(i)
        else:
            # bump LRU
            opened.move_to_end(i, last=True)

        a = mm   # (H,W) or (C,H,W)
        if a.ndim == 2:
            t = a[y0:y1, x0:x1]
        else:
            # (C,H,W); pick channel or default to first (luma-equivalent)
            cc = 0 if csel is None else int(csel)
            t = a[cc, y0:y1, x0:x1]
        # return a copy so median slab is independent/contiguous
        return np.array(t, copy=True)

    # advertise channel count so the seeder doesn't reopen original files
    shp = frame_infos[0]["shape"]
    tile_loader.want_c = (shp[0] if (len(shp) == 3) else 1)

    def _close():
        # drop handles
        while opened:
            _, mm = opened.popitem(last=False)
            try: del mm
            except Exception as e:
                import logging
                logging.debug(f"Exception suppressed: {type(e).__name__}: {e}")
    tile_loader.close = _close

    return tile_loader


def _prepare_frame_stack_memmap(
    paths: list[str],
    Ht: int,
    Wt: int,
    color_mode: str = "luma",
    *,
    scratch_dir: str | None = None,
    dtype: np.dtype | str = np.float32,
    tile_hw: tuple[int,int] = (512, 512),
    status_cb=lambda s: None,
):
    """
    Create one disk-backed memmap per input frame, already cropped to (Ht,Wt)
    and normalized to float32 (or requested dtype). Returns:
      frame_infos: list[dict(path, shape, dtype)]
      hdrs:        list[fits.Header]
    Each memmap stores (H,W) or (C,H,W) in row-major order.
    """
    scratch_dir = _ensure_scratch_dir(scratch_dir)

    # normalize dtype
    if isinstance(dtype, str):
        _d = dtype.lower().strip()
        out_dtype = np.float16 if _d in ("float16","fp16","half") else np.float32
    else:
        out_dtype = np.dtype(dtype)

    th, tw = int(tile_hw[0]), int(tile_hw[1])
    infos, hdrs = [], []

    status_cb(f"Preparing {len(paths)} frame memmaps → {scratch_dir}")
    for idx, p in enumerate(paths, start=1):
        try:
            hdr = _safe_primary_header(p)
        except Exception:
            hdr = fits.Header()
        hdrs.append(hdr)

        mode = str(color_mode).lower().strip()
        if mode == "luma":
            shape = (Ht, Wt)            # 2D
            C_out = 1
        else:
            # Per-channel path: keep CHW even if mono → (1,H,W) or (3,H,W)
            C0, _, _ = _read_shape_fast(p)
            C_out = 3 if C0 == 3 else 1
            shape = (C_out, Ht, Wt)     # 3D

        mm_path = _mm_unique_path(scratch_dir, tag=f"frame_{idx:04d}", ext=".mm")
        mm = np.memmap(mm_path, mode="w+", dtype=out_dtype, shape=shape)
        mm_is_3d = (mm.ndim == 3)

        tiles = [(y, min(y + th, Ht), x, min(x + tw, Wt))
                 for y in range(0, Ht, th) for x in range(0, Wt, tw)]

        for (y0, y1, x0, x1) in tiles:
            # 1) read source tile
            t = _read_tile_fits_any(p, y0, y1, x0, x1)

            # 2) normalize to float32 in [0,1] if integer input
            if t.dtype.kind in "ui":
                t = t.astype(np.float32) / (float(np.iinfo(t.dtype).max) or 1.0)
            else:
                t = t.astype(np.float32, copy=False)

            # 3) layout to match memmap
            if not mm_is_3d:
                # target is 2D (Ht,Wt) — luma tile must be 2D
                if t.ndim == 3:
                    t = _to_luma_local(t)
                elif t.ndim != 2:
                    t = _to_luma_local(t)
                if out_dtype != np.float32:
                    t = t.astype(out_dtype, copy=False)
                mm[y0:y1, x0:x1] = t
            else:
                # target is 3D (C,H,W)
                if C_out == 3:
                    # ensure CHW
                    if t.ndim == 2:
                        # replicate luma across 3 channels
                        t = np.stack([t, t, t], axis=0)  # CHW
                    elif t.ndim == 3 and t.shape[-1] == 3:   # HWC → CHW
                        t = np.moveaxis(t, -1, 0)
                    elif t.ndim == 3 and t.shape[0] == 3:    # already CHW
                        pass
                    else:
                        t = _to_luma_local(t)
                        t = np.stack([t, t, t], axis=0)
                    if out_dtype != np.float32:
                        t = t.astype(out_dtype, copy=False)
                    mm[:, y0:y1, x0:x1] = t
                else:
                    # C_out == 1: store single channel at mm[0, ...]
                    if t.ndim == 3:
                        t = _to_luma_local(t)
                    # t must be 2D here
                    if out_dtype != np.float32:
                        t = t.astype(out_dtype, copy=False)
                    mm[0, y0:y1, x0:x1] = t

        try: mm.flush()
        except Exception as e:
            import logging
            logging.debug(f"Exception suppressed: {type(e).__name__}: {e}")
        del mm

        infos.append({"path": mm_path, "shape": tuple(shape), "dtype": out_dtype})

        if (idx % 8) == 0 or idx == len(paths):
            status_cb(f"Frame memmaps: {idx}/{len(paths)} ready")
            gc.collect()

    return infos, hdrs


# -----------------------------
# Streaming frames, seed-based prep, model variance
# -----------------------------
class _FrameStack:
    """The run's frames, prepared once (cropped, laid out, sanitized) into one raw float32
    file each and read back as needed, so only a frame or two is ever in RAM. Item access
    gives a read-only memmap, for row bands, star patches and strided samples (the
    mapping goes when the caller drops it); read(i) gives the whole frame as an ordinary
    array by a plain file read, which leaves nothing mapped."""

    def __init__(self, files):
        self._files = list(files)            # [(path, shape)]

    def __len__(self):
        return len(self._files)

    def __iter__(self):
        for i in range(len(self._files)):
            yield self[i]

    def __getitem__(self, i):
        path, shape = self._files[i]
        return np.memmap(path, mode="r", dtype=np.float32, shape=shape)

    def shape(self, i):
        return self._files[i][1]

    def read(self, i):
        path, shape = self._files[i]
        a = np.empty(shape, dtype=np.float32)
        mv = memoryview(a).cast("B")
        got = 0
        with open(path, "rb", buffering=0) as f:
            while got < len(mv):
                k = f.readinto(mv[got:])
                if not k:
                    raise IOError(f"MFDeconv: short read on {path} ({got} of {len(mv)} bytes)")
                got += k
        return a


def _prepare_frames_to_disk(paths, Ht, Wt, color_mode, frames_dir, status_cb=lambda s: None, workers=None):
    """Each frame loaded once, as the in-memory path did it (centre crop to the common
    size, integer scaling, layout), its no-data validity taken, then sanitized and written
    to its own raw float32 file. Returns (_FrameStack, validity per frame as _Bits or None,
    per-channel maximum per frame (n, C) for the PSF clipped-core test).

    The engine held every frame in RAM twice over (the loaded list and the laid-out copy),
    2 x 15.6 GB for 83 mono 47 MP frames; here a few frames are in flight and the solve
    reads them back one at a time."""
    os.makedirs(frames_dir, exist_ok=True)
    luma = str(color_mode).lower() == "luma"
    n = len(paths)

    def one(i):
        ys, _h = _stack_loader_memmap([paths[i]], Ht, Wt, color_mode)
        a = _normalize_layout_single(ys[0], color_mode)
        del ys
        if not luma:
            a = _as_chw(a)
        v = _data_validity(a)
        a = _sanitize_numeric(a)
        planes = a[None] if a.ndim == 2 else a
        fmax = planes.reshape(planes.shape[0], -1).max(axis=1).astype(np.float32)
        fn = os.path.join(frames_dir, f"frame_{i:05d}.f32")
        a.tofile(fn)
        return fn, tuple(int(s) for s in a.shape), (None if v is None else _Bits(v)), fmax

    if workers is None:
        workers = max(1, min(4, os.cpu_count() or 4))
    files, valid, fmax = [None] * n, [None] * n, [None] * n
    status_cb(f"MFDeconv: writing {n} prepared frames to {frames_dir}")
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for i, (fn, shp, v, fm) in enumerate(ex.map(one, range(n))):
            files[i], valid[i], fmax[i] = (fn, shp), v, fm
            if (i + 1) % 8 == 0 or i + 1 == n:
                status_cb(f"MFDeconv: frames on disk {i + 1}/{n}")
                _process_gui_events_safely()
    if not luma:
        Cs = {shp[0] for _, shp in files}
        if len(Cs) != 1:
            raise ValueError(f"Inconsistent channel counts in PerChannel mode: {Cs}")
    return _FrameStack(files), valid, np.stack(fmax, 0)


def _seed_kernel_size(fwhm_px: float) -> int:
    """PSF kernel size for the seed-built PSFs: about 2 x the half-max FWHM (odd, 11..51).

    That is the size the per-frame estimator really used: it aimed at +-4 sigma but its
    FWHM read about half the true width (13..21 px kernels for ~9.5 px IC 410 stars).
    On those frames 19 px gave star flux 1.00, no ring and -31 % FWHM; +-4 sigma (35 px)
    also collapses the halo and rang (-0.83 sigma), 25 px -0.52 sigma.
    """
    k = int(np.ceil(2.0 * max(float(fwhm_px), 1.0)))
    k += 1 - (k % 2)
    return int(min(51, max(11, k)))


def _psfs_and_mask_from_seed(seed_native, data, frame_max, *, per_channel, make_mask,
                             star_mask_cfg=None, varmap_cfg=None, status_cb=lambda s: None):
    """Per-frame PSFs and ONE star mask from the median seed (see mfdeconv_prep).

    The frames are registered, so stars are found once on the low-noise seed and each
    frame only has its patches there read (from its memmap). Each kernel is the frame's
    own core joined to the halo measured once on the seed. The star mask is drawn from
    the seed, its threshold in the seed's own per-pixel noise, and shared by every frame.
    Returns (psfs, masks, freeze_keep: the stars' stop region) or (None, None, None) when the seed has no usable star (the caller
    falls back to per-frame detection).
    """
    from setiastro.saspro.mfdeconv_prep import (seed_star_catalog, seed_psf_fwhm, frame_psfs,
                                                seed_halo_profile, assemble_halo_kernel)
    n = len(data)
    L = np.ascontiguousarray(_to_luma_local(seed_native), dtype=np.float32)
    cat = seed_star_catalog(L, max_stars=80, status_cb=status_cb)
    if cat is None:
        return None, None, None
    # One kernel size for every frame (one convolution shape on the GPU), from the
    # seed's own PSF: the seed carries the registration blur too, so it is no
    # narrower than a typical frame.
    fwhm = seed_psf_fwhm(L, cat, _auto_ksize_from_fwhm(cat["fwhm"] * 3.0, kmax=61))
    cat = dict(cat, fwhm=fwhm)
    k = _seed_kernel_size(fwhm)
    status_cb(f"MFDeconv: seed PSF FWHM≈{fwhm:.2f}px → kernel {k}×{k} for all frames")

    def _shape(i):
        return data.shape(i) if isinstance(data, _FrameStack) else np.shape(data[i])

    def _fallback(i):
        g = _gaussian_psf(cat["fwhm"], ksize=k)
        s = _shape(i)
        return np.stack([g] * 3, 0) if (per_channel and len(s) == 3 and s[0] == 3) else g

    # The halo: measured once on the seed, joined to each frame's own core. The kernel
    # then holds (nearly) all of a star's light, so none is left behind as a halo shelf.
    halo = seed_halo_profile(L, cat, r_max=_HALO_RMAX, ee_keep=_HALO_EE, status_cb=status_cb) if _HALO_PSF else None
    cut_kw = None
    if halo is not None:
        # cores take their sky from beyond the halo, so they meet it at the same level
        cut_kw = {"bg_radii": (halo["R"] + 8, halo["R"] + 20), "radial_wings": False}
    raw, used = frame_psfs(n, lambda i: data[i], cat, k, per_channel=per_channel, clip_levels=frame_max,
                           max_stars=80, fallback=_fallback, status_cb=status_cb, cut_kw=cut_kw)
    if halo is not None:
        r_b = max(3, k // 2 - 2)

        def _one(p):
            return assemble_halo_kernel(p, halo, r_b, fraction=_HALO_FRACTION,
                                        fraction_far=_HALO_FRACTION_FAR, r_far=(2.0 * fwhm, 3.0 * fwhm))
        with ThreadPoolExecutor(max_workers=max(1, min(8, os.cpu_count() or 4))) as _ex:
            raw = list(_ex.map(_one, raw))
    psfs = []
    for i, p in enumerate(raw, start=1):
        p = _per_channel_kernel(p, lambda q: _soften_psf(_normalize_psf(q.astype(np.float32, copy=False)), sigma_px=0.25))
        psfs.append(p)
        if p.ndim == 3:
            fw = "/".join(f"{_psf_fwhm_px(p[c]):.2f}" for c in range(p.shape[0]))
            status_cb(f"MFDeconv: PSF{i}: ksize={p.shape[-1]} | FWHM≈{fw}px (R/G/B) | stars={used[i - 1]}")
        else:
            status_cb(f"MFDeconv: PSF{i}: ksize={p.shape[0]} | FWHM≈{_psf_fwhm_px(p):.2f}px | stars={used[i - 1]}")
    masks = None
    freeze_keep = None
    if make_mask or _REGION_STOP:
        vmc = varmap_cfg or {}
        smc = star_mask_cfg or {}
        sky_map, _rms, err_seed = _sep_background_precompute(L, bw=int(vmc.get("bw", 64)), bh=int(vmc.get("bh", 64)))
        # thresh_sigma in units of the SEED's own per-pixel noise (neighbour differences:
        # nebula structure barely moves them). One frame's noise is ~7x the seed's on 83
        # frames, and the detection runs on a 4x-shrunk copy: "4 sigma" was ~100 sigma of
        # what was searched, so only bright stars were masked and the ordinary ones rang
        # (IC 410: -1.2 sigma at r ~ 10 px on 23 of 25; masking them too: -0.35, 3 of 25).
        err = None
        try:
            dx = (L[::2, 1::2][:, :L.shape[1] // 2 - 1] - L[::2, 0::2][:, :L.shape[1] // 2 - 1]).ravel()
            dx = dx[np.isfinite(dx) & (dx != 0.0)]
            err = 1.4826 * float(np.median(np.abs(dx - np.median(dx)))) / np.sqrt(2.0)
        except Exception:
            err = None
        if not err or not np.isfinite(err) or err <= 0:
            err = float(err_seed)
    if make_mask:
        mask = _star_mask_from_precomputed(
            L, sky_map, err,
            thresh_sigma = smc.get("thresh_sigma", THRESHOLD_SIGMA),
            max_objs     = smc.get("max_objs", STAR_MASK_MAXOBJS),
            grow_px      = smc.get("grow_px", GROW_PX),
            ellipse_scale= smc.get("ellipse_scale", ELLIPSE_SCALE),
            soft_sigma   = smc.get("soft_sigma", SOFT_SIGMA),
            max_radius_px= smc.get("max_radius_px", MAX_STAR_RADIUS),
            keep_floor   = smc.get("keep_floor", KEEP_FLOOR),
            max_side     = smc.get("max_side", STAR_MASK_MAXSIDE),
            status_cb    = status_cb,
        )
        status_cb("MFDeconv: one star mask from the seed, shared by all frames")
        masks = [mask] * n
    if _REGION_STOP:
        # The STARS stop region (mfdeconv_prep.RegionStop): the star mask's detections and
        # Dilate, drawn hard (keep floor 0), also when the weighting mask is off. The dark
        # ring forms in the nebula 6-16 px around ordinary stars whenever that ring keeps
        # iterating, so the region must cover it. IC 410 Ha, Frank's field, 27 stars
        # ringing below -0.5 sigma / nebula detail: no grow 22 (x1.70), 10 px 8 (x1.54),
        # 16 px 4 (x1.52), 25 px 3 (x1.47); the old stop 23 (x1.67). Dilate is the knob.
        # Bright stars: the disk above stops ~25 px out whatever the star, but a bright
        # star's light reaches much further, and the nebula iterating just past the edge
        # dug a moat 2-8 sigma deep (IC 410, Frank's v10). So each star's region also
        # reaches to where its own light (flux x the seed's halo profile) falls below
        # _FREEZE_LIGHT_SIGMA x the seed's pixel noise: ~45 px for his brightest, ~20 px
        # for an ordinary star (under the Dilate disk, so those are unchanged).
        lprof = None
        if _FREEZE_LIGHT_SIGMA:
            try:
                hp = halo if halo is not None else seed_halo_profile(L, cat, r_max=_HALO_RMAX, ee_keep=_HALO_EE)
                lprof = None if hp is None else hp["prof"]
            except Exception:
                lprof = None
        try:
            freeze_keep = _star_mask_from_precomputed(
                L, sky_map, err,
                thresh_sigma = smc.get("thresh_sigma", THRESHOLD_SIGMA),
                max_objs     = smc.get("max_objs", STAR_MASK_MAXOBJS),
                grow_px      = smc.get("grow_px", GROW_PX) if _FREEZE_GROW_PX is None else _FREEZE_GROW_PX,
                ellipse_scale= smc.get("ellipse_scale", ELLIPSE_SCALE),
                soft_sigma   = smc.get("soft_sigma", SOFT_SIGMA),
                max_radius_px= smc.get("max_radius_px", MAX_STAR_RADIUS),
                keep_floor   = 0.0,
                max_side     = smc.get("max_side", STAR_MASK_MAXSIDE),
                status_cb    = lambda s: None,
                light_prof   = lprof,
                light_floor  = float(_FREEZE_LIGHT_SIGMA or 0.0) * float(err),
            )
        except Exception as e:
            status_cb(f"MFDeconv: star stop region skipped ({e})")
            freeze_keep = None
    return psfs, masks, freeze_keep


def _model_variance_setup(data, model, varmap_cfg=None, status_cb=lambda s: None):
    """Per-pixel variance with the shot term taken from a low-noise model of the scene.

    v_t = bg_t + a_t * max(model - sky_model, 0), per channel, where bg_t is frame t's own
    sky-noise map (rms^2) and a_t = sky variance / sky level. Built from each frame's own
    pixels, a bright noise spike raised its own variance and lost weight, a dark one
    gained it, and the solve came out low (IC 410 Ha: star flux 0.94 of the mean stack,
    0.97 with this). Memory: one object map shared by every frame, plus a quarter-
    resolution sky-noise map and one number per frame and channel; each frame's full map
    is formed on the fly in the loop. The sky noise is read from every 4th row and
    column of each frame (its memmap), one frame per thread.
    """
    vmc = varmap_cfg or {}
    bw, bh = int(vmc.get("bw", 64)), int(vmc.get("bh", 64))
    smooth = float(vmc.get("smooth_sigma", 1.0))
    floor = float(vmc.get("floor", 1e-8))
    m = np.asarray(model, dtype=np.float32)
    planes = m if m.ndim == 3 else m[None]
    C, H, W = planes.shape
    obj = np.empty((C, H, W), dtype=np.float32)
    for c in range(C):
        sky_m, _rms, _err = _sep_background_precompute(np.ascontiguousarray(planes[c]), bw=bw, bh=bh)
        o = np.clip(planes[c] - sky_m, 0.0, None).astype(np.float32)
        if smooth > 0:
            try:
                import cv2 as _cv2
                kk = int(max(1, int(round(3 * smooth))) * 2 + 1)
                o = _cv2.GaussianBlur(o, (kk, kk), smooth, borderType=_cv2.BORDER_REFLECT)
            except Exception:
                pass
        obj[c] = o
    S = 4                                                 # strided: same per-pixel noise, 16x less work
    from setiastro.saspro.mfdeconv_prep import cell_sky_rms
    cell = max(16, bw // S)

    def _frame(i):
        f3 = np.asarray(data[i], dtype=np.float32)
        f3 = f3 if f3.ndim == 3 else f3[None]
        maps, aa = [], np.zeros(C, dtype=np.float32)
        for c in range(C):
            sub = np.ascontiguousarray(f3[min(c, f3.shape[0] - 1), ::S, ::S])
            if _FAST_SKY:
                rms_map, rms, sky = cell_sky_rms(sub, cell)
            else:                                         # SEP (sigma-clipped mesh), as before
                nod = ~(np.isfinite(sub) & (sub != 0.0))
                bk = sep.Background(np.where(nod, 0.0, sub).astype(np.float32), mask=nod, bw=cell, bh=cell)
                rms_map = np.maximum(np.asarray(bk.rms(), dtype=np.float32), 1e-6)
                rms, sky = max(float(bk.globalrms), 1e-6), float(bk.globalback)
            maps.append(rms_map ** 2)
            aa[c] = float(np.clip(rms * rms / sky, 0.0, 10.0)) if sky > 1e-6 else 0.0
        return np.stack(maps, 0), aa

    with ThreadPoolExecutor(max_workers=max(1, min(8, os.cpu_count() or 4))) as ex:
        res = list(ex.map(_frame, range(len(data))))
    bg = [m_ for m_, _ in res]
    a = np.stack([aa for _, aa in res], 0).astype(np.float32)
    status_cb(f"MFDeconv: variance from the seed model: shot coefficient median {np.median(a):.3g}, "
              f"sky rms median {np.sqrt(np.median([np.median(b_) for b_ in bg])):.3g}")
    return {"obj": obj, "bg": bg, "a": a, "hw": (H, W), "floor": floor, "two_d": np.ndim(data[0]) == 2}


def _model_variance_bg_np(mv, fidx):
    """Frame fidx's sky-noise map at full resolution, (C,H,W)."""
    import cv2 as _cv2
    H, W = mv["hw"]
    bg = mv["bg"][fidx]
    return np.stack([_cv2.resize(bg[c], (W, H), interpolation=_cv2.INTER_LINEAR) for c in range(bg.shape[0])], 0)


def _model_variance_np(mv, fidx):
    """Frame fidx's variance map, (H,W) for 2-D frames, else (C,H,W)."""
    v = _model_variance_bg_np(mv, fidx) + mv["a"][fidx][:, None, None] * mv["obj"]
    np.maximum(v, mv["floor"], out=v)
    return v[0] if mv["two_d"] else v


def _model_variance_t(mv, fidx, like, cache):
    """Torch version of _model_variance_np; the object map is uploaded once."""
    import torch.nn.functional as _F
    if "obj" not in cache:
        cache["obj"] = like.new_tensor(mv["obj"])
    H, W = mv["hw"]
    bg = like.new_tensor(mv["bg"][fidx])[None]
    try:
        up = _F.interpolate(bg, size=(H, W), mode="bilinear", align_corners=False)[0]
    except Exception:
        up = like.new_tensor(_model_variance_bg_np(mv, fidx))
    aa = like.new_tensor(mv["a"][fidx])
    v = (up + aa[:, None, None] * cache["obj"]).clamp(min=mv["floor"])
    return v[0] if mv["two_d"] else v


def multiframe_deconv_normal_rebuild(paths, out_path, *args, scratch_dir=None, **kwargs):
    """Normal (cuDNN-free) multi-frame deconvolution; see _multiframe_deconv_normal_rebuild.

    The frames are written once to a folder of their own (inside `scratch_dir`, the
    worker's run folder, when given; else a fresh run folder) and streamed from there.
    The folder goes when the run ends, or at the next run / exit if Windows still has a
    file in it mapped."""
    if scratch_dir:
        os.makedirs(scratch_dir, exist_ok=True)
        frames_dir = tempfile.mkdtemp(prefix="mfd_frames_", dir=scratch_dir)
    else:
        frames_dir = _new_run_scratch_dir()
    try:
        return _multiframe_deconv_normal_rebuild(paths, out_path, *args, scratch_dir=frames_dir, **kwargs)
    finally:
        _release_run_scratch_dir(frames_dir)


# -----------------------------
# Core
# -----------------------------
def _multiframe_deconv_normal_rebuild(
    paths,
    out_path,
    iters=20,
    kappa=2.0,
    color_mode="luma",
    seed_mode: str = "robust",
    seed_image=None,
    huber_delta=0.0,
    masks=None,
    variances=None,
    rho="huber",
    status_cb=lambda s: None,
    min_iters: int = 3,
    use_star_masks: bool = False,
    use_variance_maps: bool = False,
    star_mask_cfg: dict | None = None,
    varmap_cfg: dict | None = None,
    save_intermediate: bool = False,
    save_every: int = 1,
    rejection_strength: float = 1.0,
    # SR options
    super_res_factor: int = 1,
    sr_sigma: float = 1.1,
    sr_psf_opt_iters: int = 250,
    sr_psf_opt_lr: float = 0.1,
    # normal-mode memory knobs retained
    force_cpu: bool = False,
    star_mask_ref_path: str | None = None,
    low_mem: bool = False,
    scratch_dir: str | None = None,
    # >>> where to stop (None = the module defaults)
    star_iters: int | None = None,
    shadow_tol: float | None = None,
    highlight_tol: float | None = None,
):
    """
    NORMAL rebuild:
      - Uses SPORT solver logic for masks / weighting / rejection behavior
      - Keeps NORMAL seed creation:
          * tiled median seed
          * streaming robust seed
      - Keeps light low-memory cleanup hooks
      - Streams the frames: each is prepared once (as sport lays them out) into its own
        file in scratch_dir and read back per use, so RAM holds a frame or two, not all
    """

    # ----------------------------
    # sanitize / clamp
    # ----------------------------
    max_iters = max(1, int(iters))
    star_iters = _STAR_ITERS if star_iters is None else max(0, int(star_iters))
    shadow_tol = _SHADOW_TOL if shadow_tol is None else max(1e-8, float(shadow_tol))
    highlight_tol = _HIGHLIGHT_TOL if highlight_tol is None else max(1e-8, float(highlight_tol))
    min_iters = max(1, int(min_iters))
    if min_iters > max_iters:
        min_iters = max_iters

    rejection_strength = float(max(0.0, min(1.0, rejection_strength)))

    def _emit_pct(pct: float, msg: str | None = None):
        pct = float(max(0.0, min(1.0, pct)))
        status_cb(f"__PROGRESS__ {pct:.4f}" + (f" {msg}" if msg else ""))

    status_cb(f"MFDeconv[NORMAL-REBUILD]: loading {len(paths)} aligned frames…")
    _emit_pct(0.02, "loading")

    # Use unified probe to pick a common crop without loading full images
    Ht, Wt = _common_hw_from_paths(paths)
    _emit_pct(0.05, "preparing")

    # Optional XISF warmup retained from normal
    if any(os.path.splitext(p)[1].lower() == ".xisf" for p in paths):
        status_cb("MFDeconv[NORMAL-REBUILD]: priming XISF cache…")
        for i, p in enumerate(paths, 1):
            try:
                _ = _xisf_cached_array(p)
            except Exception as e:
                status_cb(f"XISF cache failed for {p}: {e}")
            if (i & 7) == 0 or i == len(paths):
                _process_gui_events_safely()

    # Every frame once, cropped to (Ht,Wt) and laid out as before, into its own file;
    # the solve reads them back one at a time (_FrameStack).
    data, nodata_valid, frame_max = _prepare_frames_to_disk(
        paths, Ht, Wt, color_mode, scratch_dir or tempfile.mkdtemp(prefix="mfd_frames_"), status_cb)
    data_2d = len(data.shape(0)) == 2

    relax = 0.7
    use_torch = False
    # dml_ok / dml_device are read by the device picker through globals(); as
    # plain locals it never saw them, so DirectML was never used.
    global torch, TORCH_OK, dml_ok, dml_device

    # ----------------------------
    # torch import / backend detect
    # ----------------------------
    torch = None
    TORCH_OK = False
    cuda_ok = mps_ok = dml_ok = False
    dml_device = None

    try:
        from setiastro.saspro.runtime_torch import import_torch
        torch = import_torch(prefer_cuda=True, status_cb=status_cb)
        TORCH_OK = True

        try:
            cuda_ok = hasattr(torch, "cuda") and torch.cuda.is_available()
        except Exception:
            cuda_ok = False
        try:
            mps_ok = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        except Exception:
            mps_ok = False
        try:
            import torch_directml
            dml_device = torch_directml.device()
            _ = (torch.ones(1, device=dml_device) + 1).item()
            dml_ok = True
        except Exception:
            dml_ok = False

        if cuda_ok:
            status_cb(f"PyTorch CUDA available: True | device={torch.cuda.get_device_name(0)}")
        elif mps_ok:
            status_cb("PyTorch MPS (Apple) available: True")
        elif dml_ok:
            status_cb("PyTorch DirectML (Windows) available: True")
        else:
            status_cb("PyTorch present, using CPU backend.")

        status_cb(
            f"PyTorch {getattr(torch, '__version__', '?')} backend: "
            + ("CUDA" if cuda_ok else "MPS" if mps_ok else "DirectML" if dml_ok else "CPU")
        )
    except Exception as e:
        TORCH_OK = False
        status_cb(f"PyTorch not available → CPU path. ({e})")

    if force_cpu:
        status_cb("⚠️ CPU-only debug mode: disabling PyTorch path.")
        TORCH_OK = False

    use_torch = bool(TORCH_OK)

    if use_torch:
        try:
            torch.backends.cudnn.benchmark = False
            if hasattr(torch.backends, "cudnn"):
                torch.backends.cudnn.allow_tf32 = False
            if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
                torch.backends.cuda.matmul.allow_tf32 = False
            if hasattr(torch, "set_float32_matmul_precision"):
                torch.set_float32_matmul_precision("highest")
        except Exception:
            pass

        try:
            c_tf32 = getattr(torch.backends.cudnn, "allow_tf32", None)
            m_tf32 = getattr(getattr(torch.backends.cuda, "matmul", object()), "allow_tf32", None)
            status_cb(
                f"Precision: cudnn.allow_tf32={c_tf32} | "
                f"matmul.allow_tf32={m_tf32} | "
                f"benchmark={torch.backends.cudnn.benchmark}"
            )
        except Exception:
            pass

    _process_gui_events_safely()
    status_cb(f"MFDeconv[NORMAL-REBUILD]: rejection_strength={rejection_strength:.3f}")

    # ----------------------------
    # PSFs + optional assets
    # ----------------------------
    # The fast path builds the PSFs and the star mask from the median seed further down
    # (stars found once, each frame only read at those positions); the per-frame
    # detection path stays for runs that need per-frame variance maps, and for a seed
    # without a usable star.
    r = int(max(1, super_res_factor))
    need_frame_varmaps = bool(use_variance_maps) and not (_MODEL_VARIANCE and variances is None)
    fast_prep = bool(_FAST_PREP) and not need_frame_varmaps
    psfs = masks_auto = vars_auto = freeze_keep = None

    def _per_frame_assets(make_varmaps):
        p, m, v, _vp = _build_psf_and_assets(
            paths,
            make_masks=bool(use_star_masks),
            make_varmaps=make_varmaps,
            status_cb=status_cb,
            save_dir=None,
            star_mask_cfg=star_mask_cfg,
            varmap_cfg=varmap_cfg,
            star_mask_ref_path=star_mask_ref_path,
            Ht=Ht, Wt=Wt, color_mode=color_mode,
        )
        gc.collect()
        return p, m, v

    def _lift_psfs(psfs):
        # SR: lift the PSFs to super-res if requested
        if r <= 1:
            return psfs
        status_cb(f"MFDeconv: Super-resolution r={r} with σ={sr_sigma} — solving SR PSFs…")
        _process_gui_events_safely()
        sr_psfs = []
        for i, k_native in enumerate(psfs, start=1):
            h = _per_channel_kernel(k_native, lambda k2: _solve_super_psf_from_native(
                k2,
                r=r,
                sigma=float(sr_sigma),
                iters=int(sr_psf_opt_iters),
                lr=float(sr_psf_opt_lr),
            ))
            sr_psfs.append(h)
            status_cb(f"  SR-PSF{i}: native {k_native.shape[-1]} → {h.shape[-1]} (sum={h.sum():.6f})")
        return sr_psfs

    if not fast_prep:
        psfs, masks_auto, vars_auto = _per_frame_assets(need_frame_varmaps)
        psfs = _lift_psfs(psfs)
        _emit_pct(0.20, "PSF Ready")

    _emit_pct(0.25, "Calculating Seed Image...")

    # ----------------------------
    # seed creation
    # ----------------------------
    def _seed_progress(frac, msg=""):
        _emit_pct(0.25 + 0.05 * float(frac), f"seed: {msg}" if msg else "seed")

    seed_mode_s = str(seed_mode).lower().strip()
    if seed_mode_s not in ("integrated", "robust", "median"):
        seed_mode_s = "robust"

    if seed_mode_s == "integrated":
        if seed_image is None:
            raise ValueError("seed_mode='integrated' requested but no seed_image was provided.")
        status_cb("MFDeconv: Using integrated prepass seed image…")
        seed_native = np.asarray(seed_image, dtype=np.float32)

        if str(color_mode).lower() == "luma":
            if seed_native.ndim == 3:
                if seed_native.shape[0] == 1:
                    seed_native = seed_native[0]
                elif seed_native.shape[-1] == 1:
                    seed_native = seed_native[..., 0]
                elif seed_native.shape[0] == 3:
                    seed_native = np.mean(seed_native, axis=0, dtype=np.float32)
                elif seed_native.shape[-1] == 3:
                    seed_native = np.mean(seed_native, axis=-1, dtype=np.float32)
        else:
            if seed_native.ndim == 2:
                seed_native = seed_native[None, ...]
            elif (
                seed_native.ndim == 3
                and seed_native.shape[0] not in (1, 3)
                and seed_native.shape[-1] in (1, 3)
            ):
                seed_native = np.moveaxis(seed_native, -1, 0)

        if seed_native.shape[-2:] != (Ht, Wt):
            seed_native = _center_crop(seed_native, Ht, Wt)

        seed_native = _sanitize_numeric(seed_native)

    elif seed_mode_s == "median":
        status_cb("MFDeconv: Building median seed…")
        # Row bands from each frame's file, reduced on the GPU through torch_rejection
        # (lower median, 0.0 = no-data ignored; the same result on the CPU).
        from setiastro.saspro.mfdeconv_prep import median_seed
        C0 = 1 if data_2d else int(data.shape(0)[0])

        def _band(i, y0, y1):
            mm = data[i]
            return mm[None, y0:y1] if mm.ndim == 2 else mm[:, y0:y1]

        seed_cube, _fmax = median_seed(
            _band, len(data), C0, Ht, Wt,
            torch=(torch if use_torch else None), device=(_torch_device() if use_torch else None),
            status_cb=status_cb, progress_cb=_seed_progress)
        seed_native = seed_cube[0] if data_2d else seed_cube

    else:
        status_cb("MFDeconv: Building robust seed (live μ-σ stacking)…")
        seed_native = _seed_bootstrap_streaming(
            paths, Ht, Wt, color_mode,
            bootstrap_frames=20, clip_sigma=5,
            status_cb=status_cb, progress_cb=_seed_progress
        )

    if psfs is None:
        psfs, masks_auto, freeze_keep = _psfs_and_mask_from_seed(
            seed_native, data, frame_max, per_channel=(str(color_mode).lower() != "luma"),
            make_mask=bool(use_star_masks), star_mask_cfg=star_mask_cfg, varmap_cfg=varmap_cfg,
            status_cb=status_cb)
        if psfs is None:                       # no usable star on the seed: per-frame path
            psfs, masks_auto, vars_auto = _per_frame_assets(False)
        psfs = _lift_psfs(psfs)
        _emit_pct(0.30, "PSF Ready")

    flip_psf = [_flip_kernel(k) for k in psfs]

    # The shadow/highlight split for the stop regions, from the seed (mfdeconv_prep).
    hl_map = None
    if _PAPER_STOP and _REGION_STOP:
        try:
            from setiastro.saspro.mfdeconv_prep import highlight_weight
            hl_map = highlight_weight(seed_native, snr_split=_HIGHLIGHT_SNR)
        except Exception as e:
            status_cb(f"MFDeconv: shadow/highlight split skipped ({e}); the nebula stops as one region")
            hl_map = None

    # --- SR/native seed ---
    if r > 1:
        # The forward model is y = mean_pool(h * x), so x is in native per-pixel
        # units: replicate the seed. Dividing it by r^2 made the first prediction
        # 1/r^2 of the data, every pixel then sat at the kappa clamp until the
        # level caught up (28 iterations at kappa 1.05 for r = 2), and runs ended
        # with the image at 0.29 of its true level.
        if seed_native.ndim == 2:
            x_seed = _upsample_sum(seed_native, r, target_hw=(Ht * r, Wt * r))
        else:
            C, Hn, Wn = seed_native.shape
            x_seed = np.stack(
                [_upsample_sum(seed_native[c], r, target_hw=(Hn * r, Wn * r)) for c in range(C)],
                axis=0
            )
    else:
        x_seed = seed_native

    if str(color_mode).lower() != "luma" and x_seed.ndim == 2:
        x_seed = x_seed[None, ...]

    # ----------------------------
    # masks / vars aligned to native grid exactly like sport
    # ----------------------------
    auto_masks = masks_auto if use_star_masks else None
    auto_vars = vars_auto if use_variance_maps else None
    star_mask_list_base = _ensure_mask_list(auto_masks, data) if auto_masks is not None else None
    rej_mask_list_base = (_ensure_bool_masks(masks, [data.shape(i)[-2:] for i in range(len(data))])
                          if masks is not None else None)
    var_list_base = _ensure_var_list(variances if variances is not None else auto_vars, data)

    # Variance with the shot term from the seed model: one shared object map + each
    # frame's quarter-res sky noise map, formed per frame on the fly in the loop.
    mvar = None
    if use_variance_maps and _MODEL_VARIANCE and variances is None:
        mvar = _model_variance_setup(data, seed_native, varmap_cfg, status_cb)
    mvar_t = {}

    def _fit_var_ndim(v):
        # 2-D (luma) frames: keep the map's rank in step
        if v is not None and v.ndim == 3 and v.shape[0] == 1 and data_2d:
            return v[0]
        return v

    def _frame_var_np(fidx):
        if mvar is None:
            return var_list_base[fidx]
        return _fit_var_ndim(_model_variance_np(mvar, fidx))

    def _frame_var_t(fidx, vt_np, like):
        if mvar is None:
            return None if vt_np is None else torch.as_tensor(vt_np, dtype=like.dtype, device=like.device)
        return _fit_var_ndim(_model_variance_t(mvar, fidx, like, mvar_t))

    def _prep_star_mask_for_mf(m):
        if m is None:
            return None
        mm = np.asarray(m, dtype=np.float32)
        if mm.ndim == 3:
            mm = mm[0]
        return np.clip(mm, 0.0, 1.0).astype(np.float32, copy=False)

    if star_mask_list_base is not None:
        _sm_memo = {}                 # one mask shared by every frame is prepared once
        star_mask_list_base = [_sm_memo[id(m)] if id(m) in _sm_memo else _sm_memo.setdefault(id(m), _prep_star_mask_for_mf(m))
                               for m in star_mask_list_base]

    # Spatial Huber limit. A larger |delta| sharpens the nebula a lot (x1.65 -> x1.90
    # band-pass detail at -2 vs -0.8 on IC 410) but brings the dark ring back around
    # stars (-0.5 sigma). The star mask knows where the stars are: keep the user's delta
    # on the nebula and cap it at _HUBER_STAR_ABS inside the star footprints.
    star_fp = None                    # 0 on the nebula .. 1 on star footprints (soft edges)
    if star_mask_list_base is not None and star_mask_list_base[0] is not None:
        _kf = float((star_mask_cfg or {}).get("keep_floor", KEEP_FLOOR))
        _keep = np.asarray(star_mask_list_base[0], dtype=np.float32)
        star_fp = np.clip((1.0 - _keep) / max(1.0 - _kf, 1e-6), 0.0, 1.0).astype(np.float32)
    huber_dmap = None
    if (star_fp is not None and huber_delta < 0
            and _HUBER_PER_PIXEL and abs(float(huber_delta)) > _HUBER_STAR_ABS):
        huber_dmap = (abs(float(huber_delta)) + (_HUBER_STAR_ABS - abs(float(huber_delta))) * star_fp).astype(np.float32)
        status_cb(f"MFDeconv: Huber |delta| {abs(float(huber_delta)):.2f} on the nebula, {_HUBER_STAR_ABS:.2f} "
                  f"near stars ({100 * float((star_fp > 0.01).mean()):.1f}% of the image)")

    # Where to stop: the stars after star_iters, the nebula's shadows and highlights each at
    # their own tolerance (mfdeconv_prep.RegionStop; the same as mfdeconvsport).
    freeze_fp = star_fp               # the stars stop region: 0 nebula .. 1 star
    if freeze_keep is not None:
        freeze_fp = np.clip(1.0 - np.asarray(freeze_keep, dtype=np.float32), 0.0, 1.0)

    def _region_stop_for(x_like):
        """The stop regions on x's grid (SR: each native pixel repeated r x r), as x's kind."""
        if not (_PAPER_STOP and _REGION_STOP):
            return None
        from setiastro.saspro.mfdeconv_prep import RegionStop

        def grid(m):
            if m is None:
                return None
            mm = m if r <= 1 else np.repeat(np.repeat(m, r, axis=-2), r, axis=-1)
            mm = mm[..., :x_like.shape[-2], :x_like.shape[-1]]
            if tuple(mm.shape[-2:]) != tuple(x_like.shape[-2:]):
                return None
            mm = np.ascontiguousarray(mm, dtype=np.float32)
            if isinstance(x_like, np.ndarray):
                return mm
            return torch.as_tensor(mm, dtype=x_like.dtype, device=x_like.device)

        rs = RegionStop(grid(freeze_fp), grid(hl_map), star_iters=star_iters, shadow_tol=shadow_tol,
                        highlight_tol=highlight_tol, min_iters=min_iters)
        status_cb(rs.describe())
        return rs

    def _star_hide_for(rs, x_like):
        """Data weight 1 - star region (native grid), used once the stars have stopped.

        Each pixel's step averages data / model over every data pixel within the kernel's
        reach (~54 px on IC 410). Frozen stars keep their pixels but, unhidden, their data
        still drove the nebula around them, compared against a star stopped half-way: the
        nebula just past the region went dark (Frank's v11, bright stars, also at 2 star
        iterations). Hidden, the nebula learns only from the nebula.
        """
        if rs is None or freeze_fp is None or not _HIDE_FROZEN_STARS:
            return None
        h = np.ascontiguousarray(1.0 - freeze_fp, dtype=np.float32)
        if isinstance(x_like, np.ndarray):
            return h
        return torch.as_tensor(h, dtype=x_like.dtype, device=x_like.device)

    def _build_effective_mask_list(rejection_mode: str):
        """
        rejection_mode:
            'none' -> ignore stacking-suite rejection map
            'full' -> use the rejection map (validity: 1 = use the sample)
            'soft' -> rejected samples keep weight 1 - rejection_strength
        Returns one _FrameMask per frame (parts, combined where used) and logs one
        summary line, from a sample, instead of a full-frame statistics pass per frame.
        """
        if rejection_mode not in ("none", "full", "soft"):
            raise ValueError(f"Unknown rejection_mode: {rejection_mode}")
        rej_w = (1.0 - float(rejection_strength)) if rejection_mode == "soft" else 0.0
        out = []
        for i in range(len(data)):
            sm = None if star_mask_list_base is None else star_mask_list_base[i]
            rm = None if (rejection_mode == "none" or rej_mask_list_base is None) else rej_mask_list_base[i]
            out.append(_FrameMask(sm, nodata_valid[i], rm, rej_w))
        try:
            ws = []
            for fm in out:
                p = []
                if fm.star is not None:
                    p.append(np.asarray(fm.star, dtype=np.float32)[::8, ::8])
                if fm.valid is not None:
                    p.append(_bits_sub(fm.valid, 8).astype(np.float32))
                if fm.rej is not None:
                    p.append(fm.rej_w + (1.0 - fm.rej_w) * _bits_sub(fm.rej, 8).astype(np.float32))
                w8 = 1.0                      # validity may be per channel: broadcast
                for q in p:
                    w8 = w8 * q
                ws.append(float(np.mean(w8)))
            ws = np.asarray(ws)
            status_cb(f"MFDeconv masks ({rejection_mode}): {len(out)} frames, mean weight "
                      f"{ws.min():.3f}..{ws.max():.3f} (median {np.median(ws):.3f})")
        except Exception:
            pass
        return out

    _solve_cache = {}
    n_frames = len(data)

    def _run_solver_core(mask_list, run_label: str, save_intermediate_this_run: bool):
        iter_dir = None
        hdr0_seed = None

        x = np.array(x_seed, dtype=np.float32, copy=True)

        if save_intermediate_this_run:
            iter_dir = _iter_folder(out_path)
            if rejection_strength not in (0.0, 1.0):
                iter_dir = iter_dir + f"_{run_label}"
            os.makedirs(iter_dir, exist_ok=True)
            status_cb(f"MFDeconv: Intermediate outputs ({run_label}) → {iter_dir}")
            try:
                hdr0_seed = _safe_primary_header(paths[0])
            except Exception:
                hdr0_seed = fits.Header()
            _save_iter_image(x, hdr0_seed, iter_dir, "seed", color_mode)

        if "bg" not in _solve_cache:          # the same for every solve pass
            status_cb(f"MFDeconv: Calculating Backgrounds and MADs… ({run_label})")
            _process_gui_events_safely()
            _y0 = data.read(0)                # SEP refuses the read-only memmap
            _solve_cache["bg"] = _sep_bg_rms([_y0]) or (
                float(np.median(np.abs(_y0 - np.median(_y0)))) * 1.4826
            )
            del _y0
        bg_est = _solve_cache["bg"]
        status_cb(f"MFDeconv: color_mode={color_mode}, huber_delta={huber_delta} (bg RMS~{bg_est:.3g}) [{run_label}]")
        _process_gui_events_safely()

        status_cb(f"Computing FFTs and Allocating Scratch… ({run_label})")
        _process_gui_events_safely()

        per_frame_logging = (r > 1)
        rstop = hide = None
        reader = None

        if use_torch:
            x_t = _to_t(_contig(x))
            num = torch.zeros_like(x_t)
            den = torch.zeros_like(x_t)

            # conv2d correlates: the forward operator gets the flipped PSF
            # (a true convolution with the PSF), the adjoint the PSF itself.
            psf_t = [_psf_tensor(kT) for kT in flip_psf]
            psfT_t = [_psf_tensor(k) for k in psfs]
            conv = _ConvOps(psfs, psf_t, psfT_t, x_t.shape[-2:], x_t.dtype, x_t.device,
                            mode=_CONV_MODE, status_cb=status_cb)
            dmap = None if huber_dmap is None else torch.as_tensor(huber_dmap, dtype=x_t.dtype, device=x_t.device)
            mask_cache = {}
            rstop = _region_stop_for(x_t)
            hide = _star_hide_for(rstop, x_t)
            # frames come off disk one at a time; the next one is read while this one runs
            reader = ThreadPoolExecutor(max_workers=1)
        else:
            x_t = x
            dmap = huber_dmap
            rstop = _region_stop_for(x_t)
            hide = _star_hide_for(rstop, x_t)
            # Kernel transforms are made per frame in the loop: all at once they held
            # ~0.8 GB of complex128 per 47 MP frame (66 GB for 83 frames).
            np_meta = []
            for k in psfs:
                kh, kw = k.shape[-2:]
                fftH, fftW = _fftshape_same(x_t.shape[-2], x_t.shape[-1], kh, kw)
                np_meta.append((kh, kw, fftH, fftW))
            pred_super = np.empty_like(x_t)
            tmp_out = np.empty_like(x_t)
            num = np.zeros_like(x_t)
            den = np.zeros_like(x_t)

        status_cb(f"Starting First Multiplicative Iteration… ({run_label})")
        _process_gui_events_safely()

        cm = _safe_inference_context() if use_torch else NO_GRAD
        rho_is_l2 = (str(rho).lower() == "l2")
        local_delta = 0.0 if rho_is_l2 else huber_delta
        used_iters_local = 0
        early_stopped_local = False

        auto_delta_cache = None
        if use_torch and (huber_delta < 0) and (not rho_is_l2):
            auto_delta_cache = [None] * n_frames

        u_prev = None          # previous clipped update, for the paper's stopping rule
        early = EarlyStopper(
            tol_upd_floor=2e-4,
            tol_rel_floor=5e-4,
            early_frac=0.40,
            ema_alpha=0.5,
            patience=2,
            min_iters=min_iters,
            status_cb=status_cb
        )

        nxt = None
        with cm():
            for it in range(1, max_iters + 1):
                if use_torch:
                    num.zero_()
                    den.zero_()
                    conv.begin(x_t)
                    if nxt is None:
                        nxt = reader.submit(data.read, 0)

                    for fidx in range(n_frames):
                        y_np = nxt.result()
                        nxt = reader.submit(data.read, (fidx + 1) % n_frames)
                        yt = torch.as_tensor(y_np, dtype=x_t.dtype, device=x_t.device)
                        del y_np
                        mt = _frame_mask_t(mask_list[fidx], x_t, mask_cache)
                        vt = _frame_var_t(fidx, var_list_base[fidx], x_t)

                        if r > 1:
                            pred_low = _downsample_avg_t(conv.forward(x_t, fidx), r)

                            # Per-pixel Huber needs the signed delta, not a cached scalar.
                            if auto_delta_cache is not None and not (_HUBER_PER_PIXEL and vt is not None):
                                if (auto_delta_cache[fidx] is None) or (it % 5 == 1):
                                    rnat = yt - pred_low
                                    med = torch.median(rnat)
                                    mad = torch.median(torch.abs(rnat - med)) + 1e-6
                                    rms = 1.4826 * mad
                                    auto_delta_cache[fidx] = float((-huber_delta) * torch.clamp(rms, min=1e-6).item())
                                    del rnat
                                wmap_low = _weight_map(yt, pred_low, auto_delta_cache[fidx], var_map=vt, mask=mt)
                            else:
                                wmap_low = _weight_map(yt, pred_low, local_delta, var_map=vt, mask=mt, delta_scale=dmap)

                            if hide is not None and rstop.frozen["stars"]:
                                wmap_low = wmap_low * hide
                            num += conv.adjoint(_upsample_sum_t(wmap_low * yt, r), fidx)
                            den += conv.adjoint(_upsample_sum_t(wmap_low * pred_low, r), fidx)
                            del pred_low, wmap_low

                            if per_frame_logging and ((fidx & 7) == 0):
                                status_cb(f"Iter {it}/{max_iters} — frame {fidx+1}/{n_frames} ({run_label}, SR spatial)")
                        else:
                            pred = conv.forward(x_t, fidx)
                            wmap = _weight_map(yt, pred, local_delta, var_map=vt, mask=mt, delta_scale=dmap)
                            if hide is not None and rstop.frozen["stars"]:
                                wmap = wmap * hide
                            num += conv.adjoint(wmap * yt, fidx)
                            den += conv.adjoint(wmap * pred, fidx)
                            del pred, wmap

                        del yt, mt, vt
                        # no empty_cache() per frame: it hands every buffer back to the
                        # driver and the next frame re-allocates them (~35 ms a frame on
                        # 47 MP); the caching allocator reuses them as they are.

                    ratio = num / (den + EPS)
                    neutral = (den.abs() < 1e-12) & (num.abs() < 1e-12)
                    ratio = torch.where(neutral, torch.ones_like(ratio), ratio)
                    upd = torch.clamp(ratio, 1.0 / kappa, kappa)
                    del ratio
                    _fz = None if rstop is None else rstop.freeze_map()
                    if _fz is not None:
                        # stopped regions keep their state: u -> 1 there (soft edges)
                        upd = (upd - 1.0) * (1.0 - _fz) + 1.0
                        if rstop.changed and u_prev is not None:
                            # measure like with like where a region has just stopped
                            u_prev = (u_prev - 1.0) * (1.0 - _fz) + 1.0
                    x_next = torch.clamp(x_t * upd, min=0.0)

                    upd_med = torch.median(torch.abs(upd - 1))
                    rel_change = (
                        torch.median(torch.abs(x_next - x_t)) /
                        (torch.median(torch.abs(x_t)) + 1e-8)
                    )

                    try:
                        um = float(upd_med.detach().cpu().item())
                    except Exception:
                        um = float(upd_med)

                    try:
                        rc = float(rel_change.detach().cpu().item())
                    except Exception:
                        rc = float(rel_change)

                    # Sukurdeep et al. 2025, App. C: mean |u_k/u_k-1 - 1| over pixels with data.
                    if _PAPER_STOP:
                        stop_now = False
                        du = None
                        if u_prev is not None:
                            # A pixel held at the kappa clamp repeats its update, so
                            # u_k/u_k-1 = 1 though it still moves by kappa each step:
                            # count it at |u - 1|. Without this an r = 2 run at kappa
                            # 1.05 (every pixel clamped) "converged" at iteration 3.
                            du = torch.abs(upd / u_prev - 1.0)
                            clamped = (upd >= kappa * (1.0 - 1e-6)) | (upd <= (1.0 / kappa) * (1.0 + 1e-6))
                            du = torch.where(clamped, torch.maximum(du, torch.abs(upd - 1.0)), du)
                            del clamped
                        if rstop is not None:
                            crits, msgs, stop_now = rstop.step(it, du, None if du is None else ~neutral)
                            if du is not None:
                                status_cb(rstop.line(it, max_iters, crits))
                            for _m in msgs:
                                status_cb(f"MFDeconv iter {it}: {_m}")
                        elif du is not None:
                            eff = ~neutral
                            crit = float(du[eff].mean().detach().cpu().item()) if bool(eff.any()) else 0.0
                            status_cb(f"MFDeconv iter {it}/{max_iters}: mean|u_k/u_k-1 - 1| = {crit:.3e} (stop below {_PAPER_STOP_TOL:.0e})")
                            stop_now = (it >= min_iters) and (crit < _PAPER_STOP_TOL)
                        del du
                        u_prev = upd          # upd is rebuilt each iteration, never modified in place
                    else:
                        stop_now = early.step(it, max_iters, um, rc)

                    if stop_now:
                        x_t = x_next
                        used_iters_local = it
                        early_stopped_local = True
                        _process_gui_events_safely()
                        break

                    x_t = (1.0 - relax) * x_t + relax * x_next

                else:
                    num.fill(0.0)
                    den.fill(0.0)

                    for fidx, (psf_k, psf_kT, (kh, kw, fftH, fftW)) in enumerate(zip(psfs, flip_psf, np_meta)):
                        Kf = _fft.rfftn(psf_k, s=(fftH, fftW), axes=(-2, -1))
                        KTf = _fft.rfftn(psf_kT, s=(fftH, fftW), axes=(-2, -1))
                        y_nat = data.read(fidx)
                        m2d = _frame_mask_np(mask_list[fidx])
                        v2d = _frame_var_np(fidx)
                        _fft_conv_same_np(x_t, Kf, kh, kw, fftH, fftW, pred_super)
                        if r > 1:
                            pred_low = _downsample_avg(pred_super, r)
                            wmap_low = _weight_map(y_nat, pred_low, local_delta, var_map=v2d, mask=m2d, delta_scale=dmap)
                            if hide is not None and rstop.frozen["stars"]:
                                wmap_low = wmap_low * hide
                            up_y = _upsample_sum(wmap_low * y_nat, r, target_hw=pred_super.shape[-2:])
                            up_pred = _upsample_sum(wmap_low * pred_low, r, target_hw=pred_super.shape[-2:])
                            del pred_low, wmap_low
                        else:
                            wmap = _weight_map(y_nat, pred_super, local_delta, var_map=v2d, mask=m2d, delta_scale=dmap)
                            if hide is not None and rstop.frozen["stars"]:
                                wmap = wmap * hide
                            up_y, up_pred = (wmap * y_nat), (wmap * pred_super)
                            del wmap
                        _fft_conv_same_np(up_y, KTf, kh, kw, fftH, fftW, tmp_out)
                        num += tmp_out
                        _fft_conv_same_np(up_pred, KTf, kh, kw, fftH, fftW, tmp_out)
                        den += tmp_out
                        del Kf, KTf, y_nat, m2d, v2d, up_y, up_pred

                    ratio = num / (den + EPS)
                    neutral = (np.abs(den) < 1e-12) & (np.abs(num) < 1e-12)
                    ratio[neutral] = 1.0
                    upd = np.clip(ratio, 1.0 / kappa, kappa)
                    _fz = None if rstop is None else rstop.freeze_map()
                    if _fz is not None:
                        # stopped regions keep their state: u -> 1 there (soft edges)
                        upd = (upd - 1.0) * (1.0 - _fz) + 1.0
                        if rstop.changed and u_prev is not None:
                            # measure like with like where a region has just stopped
                            u_prev = (u_prev - 1.0) * (1.0 - _fz) + 1.0
                    x_next = np.clip(x_t * upd, 0.0, None)

                    upd_med = np.median(np.abs(upd - 1.0))
                    rel_change = (np.median(np.abs(x_next - x_t)) /
                                  (np.median(np.abs(x_t)) + 1e-8))
                    um = float(upd_med)
                    rc = float(rel_change)

                    if _PAPER_STOP:
                        stop_now = False
                        du = None
                        if u_prev is not None:
                            # clamped pixels count at |u - 1| (see the torch branch)
                            du = np.abs(upd / u_prev - 1.0)
                            clamped = (upd >= kappa * (1.0 - 1e-6)) | (upd <= (1.0 / kappa) * (1.0 + 1e-6))
                            du[clamped] = np.maximum(du[clamped], np.abs(upd[clamped] - 1.0))
                            del clamped
                        if rstop is not None:
                            crits, msgs, stop_now = rstop.step(it, du, None if du is None else ~neutral)
                            if du is not None:
                                status_cb(rstop.line(it, max_iters, crits))
                            for _m in msgs:
                                status_cb(f"MFDeconv iter {it}: {_m}")
                        elif du is not None:
                            eff = ~neutral
                            crit = float(np.mean(du[eff])) if bool(eff.any()) else 0.0
                            status_cb(f"MFDeconv iter {it}/{max_iters}: mean|u_k/u_k-1 - 1| = {crit:.3e} (stop below {_PAPER_STOP_TOL:.0e})")
                            stop_now = (it >= min_iters) and (crit < _PAPER_STOP_TOL)
                        del du
                        u_prev = upd
                    else:
                        stop_now = early.step(it, max_iters, um, rc)

                    if stop_now:
                        x_t = x_next
                        used_iters_local = it
                        early_stopped_local = True
                        _process_gui_events_safely()
                        break

                    x_t = (1.0 - relax) * x_t + relax * x_next

                if low_mem:
                    try:
                        import gc as _gc
                        _gc.collect()
                    except Exception:
                        pass

                if save_intermediate_this_run and (it % int(max(1, save_every)) == 0):
                    try:
                        x_np = x_t.detach().cpu().numpy().astype(np.float32) if use_torch else x_t.astype(np.float32)
                        _save_iter_image(x_np, hdr0_seed, iter_dir, f"iter_{it:03d}", color_mode)
                    except Exception as _e:
                        status_cb(f"Intermediate save failed at iter {it}: {_e}")

                frac = 0.30 + 0.65 * (it / float(max_iters))
                _emit_pct(frac, f"Iteration {it}/{max_iters} [{run_label}]")
                _process_gui_events_safely()

        if reader is not None:
            reader.shutdown(wait=True)
            nxt = None

        if not early_stopped_local:
            used_iters_local = max_iters

        x_final_local = x_t.detach().cpu().numpy().astype(np.float32) if use_torch else x_t.astype(np.float32)

        if x_final_local.ndim == 3:
            if x_final_local.shape[0] not in (1, 3) and x_final_local.shape[-1] in (1, 3):
                x_final_local = np.moveaxis(x_final_local, -1, 0)
            if x_final_local.shape[0] == 1:
                x_final_local = x_final_local[0]

        try:
            if use_torch:
                num = den = conv = dmap = rstop = hide = u_prev = x_t = None
                psf_t = psfT_t = None
                mask_cache.clear()
                _free_torch_memory()
        except Exception:
            pass

        return x_final_local, used_iters_local, early_stopped_local

    # ----------------------------
    # endpoint strategy exactly like sport
    # ----------------------------
    # Without rejection maps every endpoint is the same solve: run it once.
    if rejection_strength <= 0.0 or rej_mask_list_base is None:
        status_cb("MFDeconv: running NO-REJECTION solve.")
        mask_list_none = _build_effective_mask_list("none")
        x_final, used_iters, early_stopped = _run_solver_core(
            mask_list_none,
            run_label="no_rejection",
            save_intermediate_this_run=save_intermediate,
        )

    elif rejection_strength >= 1.0:
        status_cb("MFDeconv: running FULL-REJECTION solve.")
        mask_list_full = _build_effective_mask_list("full")
        x_final, used_iters, early_stopped = _run_solver_core(
            mask_list_full,
            run_label="full_rejection",
            save_intermediate_this_run=save_intermediate,
        )

    elif _REJECTION_SINGLE_PASS:
        # One solve with rejected samples at weight (1 - strength) instead of two full
        # solves (none / full) blended at strength: half the deconvolution time, and the
        # same image (IC 410 Ha, 83 frames, real ESD maps: 0.02 sigma at the 99.9th pct).
        status_cb(f"MFDeconv: running soft rejection solve (rejected samples at weight {1.0 - rejection_strength:.2f}).")
        mask_list_soft = _build_effective_mask_list("soft")
        x_final, used_iters, early_stopped = _run_solver_core(
            mask_list_soft,
            run_label="soft_rejection",
            save_intermediate_this_run=save_intermediate,
        )

    else:
        status_cb("MFDeconv: running blended rejection solve (two endpoint passes).")

        mask_list_none = _build_effective_mask_list("none")
        x0, used_iters0, early_stopped0 = _run_solver_core(
            mask_list_none,
            run_label="no_rejection",
            save_intermediate_this_run=save_intermediate,
        )

        mask_list_full = _build_effective_mask_list("full")
        x1, used_iters1, early_stopped1 = _run_solver_core(
            mask_list_full,
            run_label="full_rejection",
            save_intermediate_this_run=save_intermediate,
        )

        x_final = (
            x0.astype(np.float32, copy=False) * (1.0 - rejection_strength)
            + x1.astype(np.float32, copy=False) * rejection_strength
        ).astype(np.float32, copy=False)

        used_iters = max(int(used_iters0), int(used_iters1))
        early_stopped = bool(early_stopped0 and early_stopped1)

        status_cb(
            f"MFDeconv: blended final result using rejection_strength={rejection_strength:.3f} "
            f"(no_rejection * {1.0 - rejection_strength:.3f} + full_rejection * {rejection_strength:.3f})"
        )

    # ----------------------------
    # save result
    # ----------------------------
    _emit_pct(0.97, "saving")

    try:
        hdr0 = _safe_primary_header(paths[0])
    except Exception:
        hdr0 = fits.Header()

    hdr0['MFDECONV'] = (True, 'Seti Astro multi-frame deconvolution')
    hdr0['MF_COLOR'] = (str(color_mode), 'Color mode used')
    hdr0['MF_RHO'] = (str(rho), 'Loss: huber|l2')
    hdr0['MF_HDEL'] = (float(huber_delta), 'Huber delta (>0 abs, <0 autoxRMS)')
    hdr0['MF_MASK'] = (bool(use_star_masks), 'Used auto star masks')
    hdr0['MF_VAR'] = (bool(use_variance_maps), 'Used auto variance maps')
    hdr0['MF_RSTR'] = (float(rejection_strength), 'Rejection-map blend strength')

    hdr0['MF_SR'] = (int(r), 'Super-resolution factor (1 := native)')
    if r > 1:
        hdr0['MF_SRSIG'] = (float(sr_sigma), 'Gaussian sigma for SR PSF fit (pixels at native)')
        hdr0['MF_SRIT'] = (int(sr_psf_opt_iters), 'SR-PSF solver iters')

    hdr0['MF_ITMAX'] = (int(max_iters), 'Requested max iterations')
    hdr0['MF_ITERS'] = (int(used_iters), 'Actual iterations run')
    hdr0['MF_ESTOP'] = (bool(early_stopped), 'Early stop triggered')

    if isinstance(x_final, np.ndarray):
        if x_final.ndim == 2:
            hdr0['MF_SHAPE'] = (f"{x_final.shape[0]}x{x_final.shape[1]}", 'Saved as 2D image (HxW)')
        elif x_final.ndim == 3:
            C, H, W = x_final.shape
            hdr0['MF_SHAPE'] = (f"{C}x{H}x{W}", 'Saved as 3D cube (CxHxW)')

    save_path = _sr_out_path(out_path, super_res_factor)
    safe_out_path = _nonclobber_path(str(save_path))
    if safe_out_path != str(save_path):
        status_cb(f"Output exists — saving as: {safe_out_path}")

    fits.PrimaryHDU(data=x_final, header=hdr0).writeto(safe_out_path, overwrite=False)

    status_cb(f"✅ MFDeconv saved: {safe_out_path}  (iters used: {used_iters}{', early stop' if early_stopped else ''})")
    _emit_pct(1.00, "done")
    _process_gui_events_safely()

    try:
        _clear_all_caches()
    except Exception:
        pass

    return safe_out_path
# -----------------------------
# Worker
# -----------------------------
class MultiFrameDeconvWorkercuDNN(QObject):
    progress = pyqtSignal(str)
    finished = pyqtSignal(bool, str, str)  # success, message, out_path

    def __init__(self, parent, aligned_paths, output_path, iters, kappa, color_mode,
                 huber_delta, min_iters, use_star_masks=False, use_variance_maps=False, rho="huber",
                 star_mask_cfg: dict | None = None, varmap_cfg: dict | None = None,
                 save_intermediate: bool = False,
                 seed_mode: str = "robust",
                 seed_image=None,
                 rejection_map=None,
                 rejection_group_maps=None,
                 prepass_payload=None,
                 reference_header=None,
                 rejection_strength: float = 1.0,
                 super_res_factor: int = 1,
                 sr_sigma: float = 1.1,
                 sr_psf_opt_iters: int = 250,
                 sr_psf_opt_lr: float = 0.1,
                 star_mask_ref_path: str | None = None,
                 star_iters: int | None = None,
                 shadow_tol: float | None = None,
                 highlight_tol: float | None = None):

        super().__init__(parent)
        self.star_iters, self.shadow_tol, self.highlight_tol = star_iters, shadow_tol, highlight_tol
        self.aligned_paths = aligned_paths
        self.output_path = output_path
        self.iters = iters
        self.kappa = kappa
        self.color_mode = color_mode
        self.huber_delta = huber_delta
        self.min_iters = min_iters
        self.star_mask_cfg = star_mask_cfg or {}
        self.varmap_cfg = varmap_cfg or {}
        self.use_star_masks = use_star_masks
        self.use_variance_maps = use_variance_maps
        self.rho = rho
        self.save_intermediate = save_intermediate
        self.super_res_factor = int(super_res_factor)
        self.sr_sigma = float(sr_sigma)
        self.sr_psf_opt_iters = int(sr_psf_opt_iters)
        self.sr_psf_opt_lr = float(sr_psf_opt_lr)
        self.star_mask_ref_path = star_mask_ref_path
        self.seed_mode = seed_mode
        self.seed_image = None if seed_image is None else np.asarray(seed_image, dtype=np.float32, copy=True)

        self.rejection_map = rejection_map
        self.rejection_group_maps = rejection_group_maps or {}
        self.prepass_payload = prepass_payload or {}
        self.reference_header = reference_header
        self.rejection_strength = float(rejection_strength)

    def _log(self, s):
        self.progress.emit(s)

    def _get_rejection_payload(self):
        return {
            "rejection_map": self.rejection_map,
            "rejection_group_maps": self.rejection_group_maps,
            "prepass_payload": self.prepass_payload,
            "reference_header": self.reference_header,
        }

    def _frame_key_candidates(self, path: str):
        import os
        p = str(path)
        base = os.path.basename(p)
        stem, _ = os.path.splitext(base)
        return [p, os.path.normpath(p), base, stem]

    def _rejection_entry_for_path(self, path: str):
        import os

        rej = self.rejection_map
        if rej is None or not isinstance(rej, dict):
            return None

        cands = self._frame_key_candidates(path)

        for k in cands:
            if k in rej:
                return rej[k]

        try:
            norm_map = {os.path.normpath(str(k)): v for k, v in rej.items()}
            for k in cands:
                nk = os.path.normpath(str(k))
                if nk in norm_map:
                    return norm_map[nk]
        except Exception:
            pass

        try:
            for ck in cands:
                sck = str(ck)
                for rk, rv in rej.items():
                    srk = str(rk)
                    if srk == sck or srk.endswith(sck):
                        return rv
        except Exception:
            pass

        return None

    def _entry_to_valid_mask(self, entry, path: str):
        import numpy as np
        import os

        if entry is None:
            self._log(f"MFDeconv mask build: no entry for {os.path.basename(path)}")
            return None

        try:
            shp = tuple(_read_shape_fast(path))
        except Exception as e:
            self._log(f"MFDeconv mask build: shape read failed for {os.path.basename(path)}: {e}")
            return None

        if len(shp) == 2:
            H, W = int(shp[0]), int(shp[1])
        elif len(shp) == 3:
            if shp[0] in (1, 3, 4):
                _, H, W = int(shp[0]), int(shp[1]), int(shp[2])
            else:
                H, W, _ = int(shp[0]), int(shp[1]), int(shp[2])
        else:
            self._log(f"MFDeconv mask build: unsupported shape {shp} for {os.path.basename(path)}")
            return None

        valid = np.ones((H, W), dtype=bool)      # packed to bits by the caller

        if not isinstance(entry, (list, tuple)) or len(entry) == 0:
            self._log(f"MFDeconv mask build: empty entry for {os.path.basename(path)}")
            return valid

        first = entry[0]

        if isinstance(first, (list, tuple)) and len(first) == 2:
            rej_count = 0
            for it in entry:
                try:
                    x, y = int(it[0]), int(it[1])
                except Exception:
                    continue
                if 0 <= y < H and 0 <= x < W:
                    if valid[y, x] != 0.0:
                        valid[y, x] = 0.0
                        rej_count += 1

            self._log(
                f"MFDeconv XY mask: {os.path.basename(path)} "
                f"points={len(entry)} rejected_px={rej_count}"
            )
            return valid

        if isinstance(first, (list, tuple)) and len(first) == 3:
            total_rej = 0

            for it in entry:
                try:
                    x0, y0, m = int(it[0]), int(it[1]), it[2]
                except Exception:
                    continue

                if m is None:
                    continue

                mm = np.asarray(m)
                if mm.ndim != 2:
                    mm = np.squeeze(mm)
                    if mm.ndim != 2:
                        continue

                th, tw = mm.shape
                if th <= 0 or tw <= 0:
                    continue

                mm_rej = (mm != 0)

                xs0 = max(0, x0)
                ys0 = max(0, y0)
                xs1 = min(W, x0 + tw)
                ys1 = min(H, y0 + th)

                if xs1 <= xs0 or ys1 <= ys0:
                    continue

                mx0 = xs0 - x0
                my0 = ys0 - y0
                mx1 = mx0 + (xs1 - xs0)
                my1 = my0 + (ys1 - ys0)

                tile_rej = mm_rej[my0:my1, mx0:mx1]
                if tile_rej.size == 0:
                    continue

                    # noqa: never reached in original logic? keep structure simple

                region = valid[ys0:ys1, xs0:xs1]
                total_rej += int(np.count_nonzero(tile_rej & (region > 0.0)))
                region[tile_rej] = 0.0

            self._log(
                f"MFDeconv tile mask: {os.path.basename(path)} "
                f"tiles={len(entry)} rejected_px={total_rej}"
            )
            return valid

        self._log(f"MFDeconv mask build: unknown entry format for {os.path.basename(path)}")
        return None

    def _build_rejection_masks_for_paths(self):
        import numpy as np
        import os

        masks = []
        found_any = False
        total_rejected = 0

        if self.rejection_map is None:
            self._log("MFDeconv rejection masks: no rejection_map payload")
            return None

        for p in self.aligned_paths:
            entry = self._rejection_entry_for_path(p)
            m = self._entry_to_valid_mask(entry, p)

            if m is not None:
                found_any = True
                rej_px = int(np.count_nonzero(m == 0.0))
                total_rejected += rej_px
                self._log(
                    f"MFDeconv rejection mask: {os.path.basename(p)} "
                    f"rejected_px={rej_px} shape={m.shape}"
                )
                m = _Bits(m)           # 1/32 of a float map: 83 x 47 MP = 0.5 GB, not 15.6 GB
            else:
                self._log(
                    f"MFDeconv rejection mask: {os.path.basename(p)} "
                    f"no usable per-frame rejection entry"
                )

            masks.append(m)

        if not found_any:
            self._log("MFDeconv rejection masks: none built")
            return None

        self._log(f"MFDeconv rejection masks: built {len(masks)} mask(s), total_rejected_px={total_rejected}")
        return masks

    def run(self):
        run_dir = None
        try:
            run_dir = _new_run_scratch_dir()
            rej_masks = self._build_rejection_masks_for_paths()

            try:
                self.progress.emit(
                    "MFDeconv prepass payload: "
                    f"rejection_map={'yes' if self.rejection_map is not None else 'no'}, "
                    f"group_maps={'yes' if bool(self.rejection_group_maps) else 'no'}, "
                    f"usable_masks={'yes' if rej_masks is not None else 'no'}"
                )
            except Exception:
                pass

            self._log(f"MFDeconv rejection strength={self.rejection_strength:.3f}")

            out = multiframe_deconv_normal_rebuild(
                self.aligned_paths,
                self.output_path,
                iters=self.iters,
                kappa=self.kappa,
                color_mode=self.color_mode,
                seed_mode=self.seed_mode,
                seed_image=self.seed_image,
                huber_delta=self.huber_delta,
                masks=rej_masks,
                use_star_masks=self.use_star_masks,
                use_variance_maps=self.use_variance_maps,
                rho=self.rho,
                min_iters=self.min_iters,
                status_cb=self._log,
                star_mask_cfg=self.star_mask_cfg,
                varmap_cfg=self.varmap_cfg,
                save_intermediate=self.save_intermediate,
                rejection_strength=self.rejection_strength,
                super_res_factor=self.super_res_factor,
                sr_sigma=self.sr_sigma,
                sr_psf_opt_iters=self.sr_psf_opt_iters,
                sr_psf_opt_lr=self.sr_psf_opt_lr,
                star_mask_ref_path=self.star_mask_ref_path,
                scratch_dir=run_dir,
                star_iters=self.star_iters,
                shadow_tol=self.shadow_tol,
                highlight_tol=self.highlight_tol,
            )
            self.finished.emit(True, "MF deconvolution complete.", out)
            _process_gui_events_safely()
        except Exception as e:
            self.finished.emit(False, f"MF deconvolution failed: {e}", "")
        finally:
            # After the except has run, so nothing still holds the engine's
            # memmaps and Windows lets the files go.
            _release_run_scratch_dir(run_dir)
