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
    """(H,W) float32 validity for one frame: 0 where every channel is 0.0 (SASpro's
    no-data, e.g. registration borders) or any channel is non-finite; None if all valid.
    Must be taken before _sanitize_numeric, which also turns NaN and negative noise into 0."""
    arr = np.asarray(a)
    if arr.ndim == 3:
        bad = np.all(arr == 0, axis=0) | ~np.all(np.isfinite(arr), axis=0)
    else:
        bad = (arr == 0) | ~np.isfinite(arr)
    if not bad.any():
        return None
    return (~bad).astype(np.float32)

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
    status_cb=lambda s: None
) -> np.ndarray:
    """
    Build a KEEP weight map using a *downscaled detection / full-res draw* path.
    **Never writes to img_2d**; all drawing happens in a fresh `mask_u8`.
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

def _weight_map(y, pred, huber_delta, var_map=None, mask=None):
    """
    W = [psi(r)/r] * 1/(var + eps) * mask, psi=Huber
    If huber_delta<0, delta = (-huber_delta) * RMS(residual) via MAD.
    y,pred: (H,W) or (C,H,W). var_map/mask are 2D; broadcast if needed.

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
            delta_map = (-huber_delta) * sd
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
        delta_map = (-huber_delta) * sd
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

def _ensure_mask_list(masks, data):
    # 1s where valid, 0s where invalid (soft edges allowed)
    if masks is None:
        return [np.ones_like(a if a.ndim==2 else a[0], dtype=np.float32) for a in data]
    out = []
    for a, m in zip(data, masks):
        base = a if a.ndim==2 else a[0]      # mask is 2D; shared across channels
        if m is None:
            out.append(np.ones_like(base, dtype=np.float32))
        else:
            mm = np.asarray(m, dtype=np.float32)
            if mm.ndim == 3:   # tolerate (1,H,W) or (C,H,W)
                mm = mm[0]
            if mm.shape != base.shape:
                # center crop to match (common intersection already applied)
                Ht, Wt = base.shape
                mm = _center_crop(mm, Ht, Wt)
            # keep as float weights in [0,1] (do not threshold!)
            out.append(np.clip(mm.astype(np.float32, copy=False), 0.0, 1.0))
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
# Core
# -----------------------------
def multiframe_deconv_normal_rebuild(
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
):
    """
    NORMAL rebuild:
      - Uses SPORT solver logic for masks / weighting / rejection behavior
      - Keeps NORMAL seed creation:
          * tiled median seed
          * streaming robust seed
      - Keeps light low-memory cleanup hooks
      - Solves against the same normalized in-memory `data` list used by sport
    """

    # ----------------------------
    # sanitize / clamp
    # ----------------------------
    max_iters = max(1, int(iters))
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

    # Stream actual pixels cropped to (Ht,Wt), float32 CHW/2D + headers
    ys_raw, hdrs = _stack_loader_memmap(paths, Ht, Wt, color_mode)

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
    psfs, masks_auto, vars_auto, var_paths_auto = _build_psf_and_assets(
        paths,
        make_masks=bool(use_star_masks),
        # With the model variance the per-frame maps are built after the seed.
        make_varmaps=bool(use_variance_maps) and not (_MODEL_VARIANCE and variances is None),
        status_cb=status_cb,
        save_dir=None,
        star_mask_cfg=star_mask_cfg,
        varmap_cfg=varmap_cfg,
        star_mask_ref_path=star_mask_ref_path,
        Ht=Ht, Wt=Wt, color_mode=color_mode,
    )

    try:
        import gc as _gc
        _gc.collect()
    except Exception:
        pass

    # ----------------------------
    # SR lift of PSFs if requested
    # ----------------------------
    r = int(max(1, super_res_factor))
    if r > 1:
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
        psfs = sr_psfs

    flip_psf = [_flip_kernel(k) for k in psfs]
    _emit_pct(0.20, "PSF Ready")

    # ----------------------------
    # normalize frame layout EXACTLY like sport
    # ----------------------------
    data = _normalize_layout_batch(ys_raw, color_mode)  # list of (H,W) or (C,H,W)
    if str(color_mode).lower() != "luma":
        data = [_as_chw(a) for a in data]
        Cs = {a.shape[0] for a in data}
        if len(Cs) != 1:
            raise ValueError(f"Inconsistent channel counts in PerChannel mode: {Cs}")
    _emit_pct(0.25, "Calculating Seed Image...")

    # Center-crop all to common intersection
    Ht, Wt = _common_hw(data)
    if any(((a.shape[-2] != Ht) or (a.shape[-1] != Wt)) for a in data):
        status_cb(f"MFDeconv: Standardizing shapes → crop to {Ht}×{Wt}")
        data = [_center_crop(a, Ht, Wt) for a in data]

    # 0.0 is no-data in SASpro (registration borders): zero weight in every solve.
    # Taken before the hygiene below, which also turns NaN and negatives into 0.
    nodata_valid = [_data_validity(a) for a in data]

    # Numeric hygiene
    data = [_sanitize_numeric(a) for a in data]

    # ----------------------------
    # seed creation (NORMAL retained)
    # ----------------------------
    def _seed_progress(frac, msg):
        _emit_pct(0.25 + 0.15 * float(frac), f"seed: {msg}")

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
        status_cb("MFDeconv: Building median seed (tiled, streaming)…")

        frame_infos = None
        tile_loader = None
        try:
            frame_infos, _seed_hdrs = _prepare_frame_stack_memmap(
                paths,
                Ht,
                Wt,
                color_mode=color_mode,
                scratch_dir=scratch_dir,   # the worker's per-run folder
                dtype=np.float32,
                tile_hw=(512, 512) if not low_mem else (256, 256),
                status_cb=status_cb,
            )

            tile_loader = _make_memmap_tile_loader(
                frame_infos,
                max_open=8 if low_mem else 16
            )

            seed_native = _seed_median_streaming(
                paths,
                Ht,
                Wt,
                color_mode=color_mode,
                tile_hw=(256, 256),
                status_cb=status_cb,
                progress_cb=_seed_progress,
                io_workers=2 if low_mem else 4,
                tile_loader=tile_loader,
            )
        finally:
            try:
                if tile_loader is not None and hasattr(tile_loader, "close"):
                    tile_loader.close()
            except Exception:
                pass
    else:
        status_cb("MFDeconv: Building robust seed (live μ-σ stacking)…")
        seed_native = _seed_bootstrap_streaming(
            paths, Ht, Wt, color_mode,
            bootstrap_frames=20, clip_sigma=5,
            status_cb=status_cb, progress_cb=_seed_progress
        )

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
    rej_mask_list_base = _ensure_mask_list(masks, data) if masks is not None else None
    var_list_base = _ensure_var_list(variances if variances is not None else auto_vars, data)

    # Variance with the shot term from the seed model (see mfdeconvsport's
    # _model_variance_setup): one shared object map + each frame's quarter-res sky
    # noise map, formed per frame on the fly at the consumption sites below.
    mvar = None
    if use_variance_maps and _MODEL_VARIANCE and variances is None:
        from setiastro.saspro.mfdeconvsport import (
            _model_variance_setup, _model_variance_np, _model_variance_t)
        mvar = _model_variance_setup(data, seed_native, varmap_cfg, status_cb)
    mvar_t = {}

    def _fit_var_ndim(v, fidx):
        # data[fidx] may be squeezed to 2-D in the solver; keep the map's rank in step
        if v is not None and v.ndim == 3 and v.shape[0] == 1 and np.ndim(data[fidx]) == 2:
            return v[0]
        return v

    def _frame_var_np(fidx):
        if mvar is None:
            return var_list_base[fidx]
        return _fit_var_ndim(_model_variance_np(mvar, fidx), fidx)

    def _frame_var_t(fidx, vt_np, like):
        if mvar is None:
            return None if vt_np is None else torch.as_tensor(vt_np, dtype=like.dtype, device=like.device)
        return _fit_var_ndim(_model_variance_t(mvar, fidx, like, mvar_t), fidx)

    def _prep_star_mask_for_mf(m):
        if m is None:
            return None
        mm = np.asarray(m, dtype=np.float32)
        if mm.ndim == 3:
            mm = mm[0]
        return np.clip(mm, 0.0, 1.0).astype(np.float32, copy=False)

    if star_mask_list_base is not None:
        star_mask_list_base = [_prep_star_mask_for_mf(m) for m in star_mask_list_base]

    def _build_effective_mask_list(rejection_mode: str):
        if rejection_mode not in ("none", "full"):
            raise ValueError(f"Unknown rejection_mode: {rejection_mode}")

        if rej_mask_list_base is not None:
            rej_mask_list = []
            for m in rej_mask_list_base:
                if m is None:
                    rej_mask_list.append(None)
                    continue
                mm = np.asarray(m, dtype=np.float32)
                if mm.ndim == 3:
                    mm = mm[0]

                if rejection_mode == "none":
                    mm = np.ones_like(mm, dtype=np.float32)
                else:
                    # The worker's masks are VALIDITY masks (1 = valid, 0 = rejected or
                    # no data, see _entry_to_valid_mask) and _weight_map multiplies
                    # them into the weights, so they are used as they come. They were
                    # flipped here to 1 = rejected, which made the full solve fit ONLY
                    # the rejected samples: on real frames a rejected 20-sigma trail came
                    # back at full strength (8x a plain mean), and everywhere else the
                    # weight was 0, so x stayed at the seed and a 0.5 blend halved the
                    # deconvolution.
                    mm = np.where(mm > 0.0, 1.0, 0.0).astype(np.float32, copy=False)

                rej_mask_list.append(mm.astype(np.float32, copy=False))
        else:
            rej_mask_list = None

        star_mask_list = star_mask_list_base

        if rej_mask_list is None and star_mask_list is None:
            mask_list = _ensure_mask_list(None, data)
        elif rej_mask_list is None:
            mask_list = star_mask_list
        elif star_mask_list is None:
            mask_list = rej_mask_list
        else:
            mask_list = []
            for rm, sm in zip(rej_mask_list, star_mask_list):
                if rm is None and sm is None:
                    mask_list.append(None)
                elif rm is None:
                    mask_list.append(sm)
                elif sm is None:
                    mask_list.append(rm)
                else:
                    mask_list.append(
                        np.clip(rm * sm, 0.0, 1.0).astype(np.float32, copy=False)
                    )

        if mask_list is not None:
            cleaned = []
            for i, m in enumerate(mask_list):
                if m is None:
                    cleaned.append(None)
                    continue

                mm = np.asarray(m, dtype=np.float32)
                if mm.ndim == 3:
                    mm = mm[0]
                mm = np.clip(mm, 0.0, 1.0).astype(np.float32, copy=False)
                cleaned.append(mm)

                try:
                    fully_weighted_px = int(np.count_nonzero(mm >= 0.999))
                    partially_suppressed_px = int(np.count_nonzero((mm > 0.001) & (mm < 0.999)))
                    fully_suppressed_px = int(np.count_nonzero(mm <= 0.001))
                    mean_weight = float(np.mean(mm))
                    status_cb(
                        f"MFDeconv mask[{i+1}/{len(mask_list)}] ({rejection_mode}): "
                        f"full={fully_weighted_px} "
                        f"partial={partially_suppressed_px} "
                        f"zero={fully_suppressed_px} "
                        f"mean_w={mean_weight:.4f}"
                    )
                except Exception:
                    pass

            mask_list = cleaned

        if any(v is not None for v in nodata_valid):
            if mask_list is None:
                mask_list = list(nodata_valid)
            else:
                mask_list = [m if v is None else (v if m is None else m * v)
                             for m, v in zip(mask_list, nodata_valid)]

        return mask_list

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

        status_cb(f"MFDeconv: Calculating Backgrounds and MADs… ({run_label})")
        _process_gui_events_safely()
        bg_est = _sep_bg_rms(data) or (
            np.median([np.median(np.abs(y - np.median(y))) for y in (data if isinstance(data, list) else [data])]) * 1.4826
        )
        status_cb(f"MFDeconv: color_mode={color_mode}, huber_delta={huber_delta} (bg RMS~{bg_est:.3g}) [{run_label}]")
        _process_gui_events_safely()

        status_cb(f"Computing FFTs and Allocating Scratch… ({run_label})")
        _process_gui_events_safely()

        per_frame_logging = (r > 1)

        if use_torch:
            x_t = _to_t(_contig(x))
            num = torch.zeros_like(x_t)
            den = torch.zeros_like(x_t)

            # conv2d correlates: the forward operator gets the flipped PSF
            # (a true convolution with the PSF), the adjoint the PSF itself.
            psf_t = [_psf_tensor(kT) for kT in flip_psf]
            psfT_t = [_psf_tensor(k) for k in psfs]
        else:
            x_t = x
            if r > 1:
                if x_t.ndim == 2:
                    Hs, Ws = x_t.shape
                else:
                    _, Hs, Ws = x_t.shape
                Kfs, KTfs, meta = _precompute_np_psf_ffts(psfs, flip_psf, Hs, Ws)
                pred_super = np.empty_like(x_t)
                tmp_out = np.empty_like(x_t)
            else:
                Kfs, KTfs, meta = _precompute_np_psf_ffts(psfs, flip_psf, x_t.shape[-2], x_t.shape[-1])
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
            auto_delta_cache = [None] * len(paths)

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

        x_ndim = 2 if (np.ndim(x) == 2) else 3
        for i, a in enumerate(data):
            if a.ndim != x_ndim:
                if x_ndim == 2 and a.ndim == 3 and a.shape[0] == 1:
                    data[i] = a[0]
                elif x_ndim == 2 and a.ndim == 3 and a.shape[-1] == 1:
                    data[i] = a[..., 0]

        with cm():
            for it in range(1, max_iters + 1):
                if use_torch:
                    num.zero_()
                    den.zero_()

                    if r > 1:
                        for fidx, (wk, wkT) in enumerate(zip(psf_t, psfT_t)):
                            yt_np = data[fidx]
                            mt_np = mask_list[fidx]
                            vt_np = var_list_base[fidx]

                            yt = torch.as_tensor(yt_np, dtype=x_t.dtype, device=x_t.device)
                            mt = None if mt_np is None else torch.as_tensor(mt_np, dtype=x_t.dtype, device=x_t.device)
                            vt = _frame_var_t(fidx, vt_np, x_t)

                            pred_super = _conv_same_torch(x_t, wk)
                            pred_low = _downsample_avg_t(pred_super, r)

                            # Per-pixel Huber needs the signed delta, not a cached scalar.
                            if auto_delta_cache is not None and not (_HUBER_PER_PIXEL and vt is not None):
                                if (auto_delta_cache[fidx] is None) or (it % 5 == 1):
                                    rnat = yt - pred_low
                                    med = torch.median(rnat)
                                    mad = torch.median(torch.abs(rnat - med)) + 1e-6
                                    rms = 1.4826 * mad
                                    auto_delta_cache[fidx] = float((-huber_delta) * torch.clamp(rms, min=1e-6).item())
                                wmap_low = _weight_map(yt, pred_low, auto_delta_cache[fidx], var_map=vt, mask=mt)
                            else:
                                wmap_low = _weight_map(yt, pred_low, local_delta, var_map=vt, mask=mt)

                            up_y = _upsample_sum_t(wmap_low * yt, r)
                            up_pred = _upsample_sum_t(wmap_low * pred_low, r)

                            num += _conv_same_torch(up_y, wkT)
                            den += _conv_same_torch(up_pred, wkT)

                            del yt, mt, vt, pred_super, pred_low, wmap_low, up_y, up_pred

                            if low_mem and cuda_ok:
                                try:
                                    torch.cuda.empty_cache()
                                except Exception:
                                    pass

                            if per_frame_logging and ((fidx & 7) == 0):
                                status_cb(f"Iter {it}/{max_iters} — frame {fidx+1}/{len(paths)} ({run_label}, SR spatial)")

                    else:
                        for fidx, (wk, wkT) in enumerate(zip(psf_t, psfT_t)):
                            yt_np = data[fidx]
                            mt_np = mask_list[fidx]
                            vt_np = var_list_base[fidx]

                            yt = torch.as_tensor(yt_np, dtype=x_t.dtype, device=x_t.device)
                            mt = None if mt_np is None else torch.as_tensor(mt_np, dtype=x_t.dtype, device=x_t.device)
                            vt = _frame_var_t(fidx, vt_np, x_t)

                            pred = _conv_same_torch(x_t, wk)
                            wmap = _weight_map(yt, pred, local_delta, var_map=vt, mask=mt)
                            up_y, up_pred = (wmap * yt), (wmap * pred)
                            num += _conv_same_torch(up_y, wkT)
                            den += _conv_same_torch(up_pred, wkT)

                            del yt, mt, vt, pred, wmap, up_y, up_pred

                            if low_mem and cuda_ok:
                                try:
                                    torch.cuda.empty_cache()
                                except Exception:
                                    pass

                    ratio = num / (den + EPS)
                    neutral = (den.abs() < 1e-12) & (num.abs() < 1e-12)
                    ratio = torch.where(neutral, torch.ones_like(ratio), ratio)
                    upd = torch.clamp(ratio, 1.0 / kappa, kappa)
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

                    if _PAPER_STOP:
                        # Sukurdeep et al. 2025, App. C: mean |u_k/u_k-1 - 1| over pixels with data.
                        stop_now = False
                        if u_prev is not None:
                            eff = ~neutral
                            # A pixel held at the kappa clamp repeats its update, so
                            # u_k/u_k-1 = 1 though it still moves by kappa each step:
                            # count it at |u - 1|. Without this an r = 2 run at kappa
                            # 1.05 (every pixel clamped) "converged" at iteration 3.
                            du = torch.abs(upd / u_prev - 1.0)
                            clamped = (upd >= kappa * (1.0 - 1e-6)) | (upd <= (1.0 / kappa) * (1.0 + 1e-6))
                            du = torch.where(clamped, torch.maximum(du, torch.abs(upd - 1.0)), du)
                            crit = float(du[eff].mean().detach().cpu().item()) if bool(eff.any()) else 0.0
                            del du, clamped
                            status_cb(f"MFDeconv iter {it}/{max_iters}: mean|u_k/u_k-1 - 1| = {crit:.3e} (stop below {_PAPER_STOP_TOL:.0e})")
                            stop_now = (it >= min_iters) and (crit < _PAPER_STOP_TOL)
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

                    if r > 1:
                        for fidx, ((Kf, KTf, (kh, kw, fftH, fftW)), m2d, y_nat) in enumerate(zip(
                            zip(Kfs, KTfs, meta), mask_list, data
                        )):
                            v2d = _frame_var_np(fidx)
                            _fft_conv_same_np(x_t, Kf, kh, kw, fftH, fftW, pred_super)
                            pred_low = _downsample_avg(pred_super, r)
                            wmap_low = _weight_map(y_nat, pred_low, local_delta, var_map=v2d, mask=m2d)
                            up_y = _upsample_sum(wmap_low * y_nat, r, target_hw=pred_super.shape[-2:])
                            up_pred = _upsample_sum(wmap_low * pred_low, r, target_hw=pred_super.shape[-2:])
                            _fft_conv_same_np(up_y, KTf, kh, kw, fftH, fftW, tmp_out)
                            num += tmp_out
                            _fft_conv_same_np(up_pred, KTf, kh, kw, fftH, fftW, tmp_out)
                            den += tmp_out
                    else:
                        for fidx, ((Kf, KTf, (kh, kw, fftH, fftW)), m2d, y_nat) in enumerate(zip(
                            zip(Kfs, KTfs, meta), mask_list, data
                        )):
                            v2d = _frame_var_np(fidx)
                            _fft_conv_same_np(x_t, Kf, kh, kw, fftH, fftW, pred_super)
                            pred = pred_super
                            wmap = _weight_map(y_nat, pred, local_delta, var_map=v2d, mask=m2d)
                            up_y, up_pred = (wmap * y_nat), (wmap * pred)
                            _fft_conv_same_np(up_y, KTf, kh, kw, fftH, fftW, tmp_out)
                            num += tmp_out
                            _fft_conv_same_np(up_pred, KTf, kh, kw, fftH, fftW, tmp_out)
                            den += tmp_out

                    ratio = num / (den + EPS)
                    neutral = (np.abs(den) < 1e-12) & (np.abs(num) < 1e-12)
                    ratio[neutral] = 1.0
                    upd = np.clip(ratio, 1.0 / kappa, kappa)
                    x_next = np.clip(x_t * upd, 0.0, None)

                    upd_med = np.median(np.abs(upd - 1.0))
                    rel_change = (np.median(np.abs(x_next - x_t)) /
                                  (np.median(np.abs(x_t)) + 1e-8))
                    um = float(upd_med)
                    rc = float(rel_change)

                    if _PAPER_STOP:
                        stop_now = False
                        if u_prev is not None:
                            eff = ~neutral
                            # clamped pixels count at |u - 1| (see the torch branch)
                            ue, du = upd[eff], np.abs(upd[eff] / u_prev[eff] - 1.0)
                            clamped = (ue >= kappa * (1.0 - 1e-6)) | (ue <= (1.0 / kappa) * (1.0 + 1e-6))
                            du[clamped] = np.maximum(du[clamped], np.abs(ue[clamped] - 1.0))
                            crit = float(np.mean(du)) if du.size else 0.0
                            del ue, du, clamped
                            status_cb(f"MFDeconv iter {it}/{max_iters}: mean|u_k/u_k-1 - 1| = {crit:.3e} (stop below {_PAPER_STOP_TOL:.0e})")
                            stop_now = (it >= min_iters) and (crit < _PAPER_STOP_TOL)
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

                frac = 0.25 + 0.70 * (it / float(max_iters))
                _emit_pct(frac, f"Iteration {it}/{max_iters} [{run_label}]")
                _process_gui_events_safely()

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
                try:
                    del num, den
                except Exception:
                    pass
                try:
                    del psf_t, psfT_t
                except Exception:
                    pass
                _free_torch_memory()
        except Exception:
            pass

        return x_final_local, used_iters_local, early_stopped_local

    # ----------------------------
    # endpoint strategy exactly like sport
    # ----------------------------
    if rejection_strength <= 0.0:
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
                 star_mask_ref_path: str | None = None):

        super().__init__(parent)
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

        valid = np.ones((H, W), dtype=np.float32)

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
            )
            self.finished.emit(True, "MF deconvolution complete.", out)
            _process_gui_events_safely()
        except Exception as e:
            self.finished.emit(False, f"MF deconvolution failed: {e}", "")
        finally:
            # After the except has run, so nothing still holds the engine's
            # memmaps and Windows lets the files go.
            _release_run_scratch_dir(run_dir)
