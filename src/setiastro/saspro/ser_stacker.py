# src/setiastro/saspro/ser_stacker.py
from __future__ import annotations
import functools
import os
import pickle
import shutil
import tempfile
import threading

from concurrent.futures import ThreadPoolExecutor, as_completed

from dataclasses import dataclass
from typing import Optional, Tuple, List, Dict, Any

import numpy as np

import cv2


def _restores_cv2_threads(fn):
    """Put OpenCV's thread count back when an entry point returns.

    stack_ser / analyze_ser / realign_ser / export_aligned_ser pin cv2 to one
    thread for their frame pools (one frame per worker; cv2's own threads on
    top would oversubscribe). cv2.setNumThreads is process-wide, so without
    this one planetary run -- and, before, merely importing this module --
    left every other tool single-threaded for the rest of the session.
    """
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            prev = cv2.getNumThreads() if cv2 is not None else None
        except Exception:
            prev = None
        try:
            return fn(*args, **kwargs)
        finally:
            if prev is not None:
                try:
                    cv2.setNumThreads(prev)
                except Exception:
                    pass
    return wrapper

from setiastro.saspro.imageops.serloader import SERReader
from setiastro.saspro.ser_stack_config import SERStackConfig
from setiastro.saspro.ser_tracking import PlanetaryTracker, SurfaceTracker, _to_mono01
from setiastro.saspro.imageops.serloader import open_planetary_source, PlanetaryFrameSource
from setiastro.saspro.derotate import derotate_stack_lonshift, _build_lonlat_grids
# === SASpro flat calibration wiring (v1) ===
from setiastro.saspro.ser_calibration import load_flat_for_run as _load_flat_for_run


_BAYER_TO_CV2 = {
    "RGGB": cv2.COLOR_BayerRG2RGB,
    "BGGR": cv2.COLOR_BayerBG2RGB,
    "GRBG": cv2.COLOR_BayerGR2RGB,
    "GBRG": cv2.COLOR_BayerGB2RGB,
}

def _conform_to_ref_shape(img: np.ndarray, ref_shape: tuple) -> np.ndarray:
    """
    Pad (reflect) or crop a frame to match ref_shape (H, W) or (H, W, C).
    Preference is padding so no data is discarded.
    """
    ref_h, ref_w = int(ref_shape[0]), int(ref_shape[1])
    h, w = img.shape[0], img.shape[1]

    if h == ref_h and w == ref_w:
        return img

    # Pad if smaller, crop if larger — per axis independently
    # Step 1: pad
    pad_h = max(0, ref_h - h)
    pad_w = max(0, ref_w - w)

    if pad_h > 0 or pad_w > 0:
        if img.ndim == 2:
            img = np.pad(img, ((0, pad_h), (0, pad_w)), mode="reflect")
        else:
            img = np.pad(img, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")

    # Step 2: crop if still oversized
    if img.shape[0] > ref_h or img.shape[1] > ref_w:
        img = img[:ref_h, :ref_w] if img.ndim == 2 else img[:ref_h, :ref_w, :]

    return img.astype(img.dtype, copy=False)

def _cfg_bayer_pattern(cfg) -> str | None:
    # cfg.bayer_pattern might be missing in older saved projects; be defensive
    return getattr(cfg, "bayer_pattern", None)

def _rotate_about(img: np.ndarray, cx: float, cy: float, ang_deg: float) -> np.ndarray:
    if abs(float(ang_deg)) < 1e-8:
        return img
    H, W = img.shape[:2]
    M = cv2.getRotationMatrix2D((float(cx), float(cy)), float(ang_deg), 1.0)
    interp = cv2.INTER_LINEAR
    return cv2.warpAffine(
        img, M, (W, H),
        flags=interp,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0
    )

def _rotate_about_rgb(img: np.ndarray, cx: float, cy: float, ang_deg: float) -> np.ndarray:
    if img.ndim == 2:
        return _rotate_about(img, cx, cy, ang_deg)
    # warpAffine works per-channel if you pass 3-ch, OpenCV is fine with that
    return _rotate_about(img, cx, cy, ang_deg)


def _get_frame(src, idx: int, *, roi, debayer: bool, to_float01: bool, force_rgb: bool, bayer_pattern: str | None):
    """
    Drop-in wrapper:
    - passes cfg.bayer_pattern down to sources that support it
    - stays compatible with sources whose get_frame() doesn't accept bayer_pattern yet
    """
    try:
        return src.get_frame(
            int(idx),
            roi=roi,
            debayer=debayer,
            to_float01=to_float01,
            force_rgb=force_rgb,
            bayer_pattern=bayer_pattern,
        )
    except TypeError:
        # Back-compat: older PlanetaryFrameSource implementations
        return src.get_frame(
            int(idx),
            roi=roi,
            debayer=debayer,
            to_float01=to_float01,
            force_rgb=force_rgb,
        )


# ---------------------------------------------------------------------------
class _CalibratedSource:
    """
    Wraps a PlanetaryFrameSource so every frame returned by get_frame() is
    already flat-corrected (frame / flat, clipped to [0,1]).

    The flat is prepared ONCE at full sensor size by load_flat_for_run();
    per-call ROI cropping happens here via view-slicing (no copy).  The
    wrapper delegates every other attribute to the inner source so callers
    that reach for .meta, .close, cache handles, etc. keep working.
    """
    __slots__ = ("_inner", "_flat")

    def __init__(self, inner, flat):
        self._inner = inner
        self._flat = flat  # np.ndarray or None

    @property
    def meta(self):
        return self._inner.meta

    def get_frame(self, idx, *, roi=None, debayer=True, to_float01=True,
                  force_rgb=False, bayer_pattern=None):
        try:
            img = self._inner.get_frame(
                int(idx), roi=roi, debayer=debayer, to_float01=to_float01,
                force_rgb=force_rgb, bayer_pattern=bayer_pattern,
            )
        except TypeError:
            img = self._inner.get_frame(
                int(idx), roi=roi, debayer=debayer, to_float01=to_float01,
                force_rgb=force_rgb,
            )
        if self._flat is None:
            return img
        # Inline the divide (avoids the setiastro.ser_calibration import
        # cost per frame; apply_flat semantics duplicated here on purpose).
        import numpy as _np
        f = _np.asarray(img, dtype=_np.float32)
        if roi is not None:
            x, y, w, h = int(roi[0]), int(roi[1]), int(roi[2]), int(roi[3])
            fl = self._flat[y:y + h, x:x + w]
        else:
            fl = self._flat
        if f.ndim == 3 and fl.ndim == 2:
            fl = fl[..., None]
        if fl.shape[:2] != f.shape[:2]:
            # Fall through to no-op rather than corrupt a frame; the caller
            # will still get a valid image and the run continues.
            return f
        out = f / fl
        _np.clip(out, 0.0, 1.0, out=out)
        return out

    def close(self):
        try:
            self._inner.close()
        except Exception:
            pass

    def __getattr__(self, name):
        # Delegate anything not overridden (cache handles, private helpers)
        return getattr(self._inner, name)
# ---------------------------------------------------------------------------

@dataclass
class AnalyzeResult:
    frames_total: int
    roi_used: Optional[Tuple[int, int, int, int]]
    track_mode: str
    quality: np.ndarray
    dx: np.ndarray
    dy: np.ndarray
    conf: np.ndarray
    order: np.ndarray
    ref_mode: str
    ref_count: int
    ref_image: np.ndarray
    ap_centers: Optional[np.ndarray] = None
    ap_size: int = 64
    ap_multiscale: bool = False
    coarse_conf: Optional[np.ndarray] = None
    ang: Optional[np.ndarray] = None
    ang_conf: Optional[np.ndarray] = None
    ref_cx: float = 0.0
    ref_cy: float = 0.0
    planet_derotate: bool = False
    surface_anchor_rot_cx: Optional[float] = None
    surface_anchor_rot_cy: Optional[float] = None
    # Per-frame per-channel dispersion offsets (shape n×3, columns R/G/B).
    # disp_dx[i, c] = extra dx to apply to channel c of frame i so it
    # aligns to the G-channel centroid.  G column is always 0.
    disp_dx: Optional[np.ndarray] = None   # (n, 3) float32
    disp_dy: Optional[np.ndarray] = None   # (n, 3) float32
    # Full-sensor normalised flat (per-channel mean=1.0). When present,
    # every _ensure_source() call that receives it returns frames
    # already divided by the flat.
    flat: Optional[np.ndarray] = None
    # Per-frame bool: True where alignment failed (surface: the anchor was
    # not found).  Such frames are never stacked or exported.
    align_failed: Optional[np.ndarray] = None

@dataclass
class FrameEval:
    idx: int
    score: float
    dx: float
    dy: float
    conf: float

def _print_surface_debug(
    *,
    dx: np.ndarray,
    dy: np.ndarray,
    conf: np.ndarray,
    coarse_conf: np.ndarray | None,
    floor: float = 0.05,
    prefix: str = "[SER][Surface]"
) -> None:
    try:
        dx = np.asarray(dx, dtype=np.float32)
        dy = np.asarray(dy, dtype=np.float32)
        conf = np.asarray(conf, dtype=np.float32)

        dx_min = float(np.min(dx)) if dx.size else 0.0
        dx_max = float(np.max(dx)) if dx.size else 0.0
        dy_min = float(np.min(dy)) if dy.size else 0.0
        dy_max = float(np.max(dy)) if dy.size else 0.0

        conf_mean = float(np.mean(conf)) if conf.size else 0.0
        conf_min = float(np.min(conf)) if conf.size else 0.0

        msg = (
            f"{prefix} dx[min,max]=({dx_min:.2f},{dx_max:.2f})  "
            f"dy[min,max]=({dy_min:.2f},{dy_max:.2f})  "
            f"conf[mean,min]=({conf_mean:.3f},{conf_min:.3f})"
        )

        if coarse_conf is not None:
            cc = np.asarray(coarse_conf, dtype=np.float32)
            cc_mean = float(np.mean(cc)) if cc.size else 0.0
            cc_min = float(np.min(cc)) if cc.size else 0.0
            cc_bad = float(np.mean(cc < 0.2)) if cc.size else 0.0
            msg += f"  coarse_conf[mean,min]=({cc_mean:.3f},{cc_min:.3f})  frac<0.2={cc_bad:.2%}"

        if conf_mean <= floor + 1e-6:
            msg += f"  ⚠ conf.mean near floor ({floor}); alignment likely failing"
        print(msg)
    except Exception as e:
        print(f"{prefix} debug print failed: {e}")


def _clamp_roi_in_bounds(roi: Tuple[int, int, int, int], w: int, h: int) -> Tuple[int, int, int, int]:
    x, y, rw, rh = [int(v) for v in roi]
    x = max(0, min(w - 1, x))
    y = max(0, min(h - 1, y))
    rw = max(1, min(w - x, rw))
    rh = max(1, min(h - y, rh))
    return x, y, rw, rh

def _grad_img(m: np.ndarray) -> np.ndarray:
    """Simple, robust edge image for SSD refine."""
    m = m.astype(np.float32, copy=False)
    if cv2 is None:
        # fallback: finite differences
        gx = np.zeros_like(m); gx[:, 1:] = m[:, 1:] - m[:, :-1]
        gy = np.zeros_like(m); gy[1:, :] = m[1:, :] - m[:-1, :]
        g = np.abs(gx) + np.abs(gy)
        g -= float(g.mean())
        s = float(g.std()) + 1e-6
        return g / s

    gx = cv2.Sobel(m, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(m, cv2.CV_32F, 0, 1, ksize=3)
    g = cv2.magnitude(gx, gy)
    g -= float(g.mean())
    s = float(g.std()) + 1e-6
    return (g / s).astype(np.float32, copy=False)

def _ssd_prepare_ref(ref_m: np.ndarray, crop: float = 0.80):
    """
    Precompute reference gradient + crop window once.

    Returns:
      rg   : full reference gradient image (float32)
      rgc  : cropped view of rg
      sl   : (y0,y1,x0,x1) crop slices
    """
    ref_m = ref_m.astype(np.float32, copy=False)
    rg = _grad_img(ref_m)  # compute ONCE

    H, W = rg.shape[:2]
    cfx = max(8, int(W * (1.0 - float(crop)) * 0.5))
    cfy = max(8, int(H * (1.0 - float(crop)) * 0.5))
    x0, x1 = cfx, W - cfx
    y0, y1 = cfy, H - cfy

    rgc = rg[y0:y1, x0:x1]  # view
    return rg, rgc, (y0, y1, x0, x1)

def _subpixel_quadratic_1d(vm: float, v0: float, vp: float) -> float:
    """
    Given SSD at (-1,0,+1): (vm, v0, vp), return vertex offset in [-0.5,0.5]-ish.
    Works for minimizing SSD.
    """
    denom = (vm - 2.0 * v0 + vp)
    if abs(denom) < 1e-12:
        return 0.0
    # vertex of parabola fit through -1,0,+1
    t = 0.5 * (vm - vp) / denom
    return float(np.clip(t, -0.75, 0.75))


def _ssd_confidence_prepared(
    rgc: np.ndarray,
    cgc0: np.ndarray,
    dx_i: int,
    dy_i: int,
) -> float:
    """
    Compute SSD between rgc and cgc0 shifted by (dx_i,dy_i) using slicing overlap.
    Returns SSD (lower is better).

    NOTE: This is integer-only and extremely fast (no warps).
    """
    H, W = rgc.shape[:2]

    # Overlap slices for rgc and shifted cgc0
    x0r = max(0, dx_i)
    x1r = min(W, W + dx_i)
    y0r = max(0, dy_i)
    y1r = min(H, H + dy_i)

    x0c = max(0, -dx_i)
    x1c = min(W, W - dx_i)
    y0c = max(0, -dy_i)
    y1c = min(H, H - dy_i)

    rr = rgc[y0r:y1r, x0r:x1r]
    cc = cgc0[y0c:y1c, x0c:x1c]

    d = rr - cc
    return float(np.mean(d * d))


def _ssd_confidence(
    ref_m: np.ndarray,
    cur_m: np.ndarray,
    dx: float,
    dy: float,
    *,
    crop: float = 0.80,
) -> float:
    """
    Original API: confidence from gradient SSD, higher=better (0..1).

    Optimized:
      - computes ref grad once per call (still OK if used standalone)
      - uses one warp for (dx,dy)
      - no extra work beyond necessary

    For iterative search, use _refine_shift_ssd() which avoids redoing work.
    """
    ref_m = ref_m.astype(np.float32, copy=False)
    cur_m = cur_m.astype(np.float32, copy=False)

    # shift current by the proposed shift
    cur_s = _shift_image(cur_m, float(dx), float(dy))

    rg, rgc, sl = _ssd_prepare_ref(ref_m, crop=crop)
    y0, y1, x0, x1 = sl

    cg = _grad_img(cur_s)
    cgc = cg[y0:y1, x0:x1]

    d = rgc - cgc
    ssd = float(np.mean(d * d))

    scale = 0.002
    conf = float(np.exp(-ssd / max(1e-12, scale)))
    return float(np.clip(conf, 0.0, 1.0))


def _refine_shift_ssd(
    ref_m: np.ndarray,
    cur_m: np.ndarray,
    dx0: float,
    dy0: float,
    *,
    radius: int = 10,
    crop: float = 0.80,
    bruteforce: bool = False,
    max_steps: int | None = None,
    prepared=None,
) -> tuple[float, float, float]:
    """
    Returns (dx_refine, dy_refine, conf) where you ADD refine to (dx0,dy0).

    ``prepared`` is _ssd_prepare_ref(ref_m, crop) made once by a caller that
    refines many frames against the same reference (the same numbers, made
    once per pass instead of once per frame).

    CPU-optimized:
      - precompute ref gradient crop once
      - apply (dx0,dy0) shift ONCE
      - compute gradient ONCE for shifted cur
      - evaluate integer candidates via slicing overlap SSD (no warps)

    If bruteforce=True, does full window scan in [-r,r]^2 (fast).
    Otherwise does 8-neighbor hill-climb over integer offsets (very fast).

    Optional subpixel polish:
      - after choosing best integer (best_dx,best_dy), do a tiny separable quadratic
        fit along x and y using SSD at +/-1 around the best integer.
      - does NOT require any new gradients/warps (just 4 extra SSD evals).
    """
    r = int(max(0, radius))
    if r == 0:
        # nothing to do; just compute confidence at dx0/dy0
        c = _ssd_confidence(ref_m, cur_m, dx0, dy0, crop=crop)
        return 0.0, 0.0, float(c)

    # Prepare ref grad crop ONCE
    if prepared is not None:
        _, rgc, sl = prepared
    else:
        _, rgc, sl = _ssd_prepare_ref(ref_m, crop=crop)
    y0, y1, x0, x1 = sl

    # Shift cur by the current estimate ONCE, then gradient ONCE
    cur_m = cur_m.astype(np.float32, copy=False)
    cur0 = _shift_image(cur_m, float(dx0), float(dy0))
    cg0 = _grad_img(cur0)
    cgc0 = cg0[y0:y1, x0:x1]

    # Helper: parabola vertex for minimizing SSD, using (-1,0,+1) samples
    def _quad_min_offset(vm: float, v0: float, vp: float) -> float:
        denom = (vm - 2.0 * v0 + vp)
        if abs(denom) < 1e-12:
            return 0.0
        t = 0.5 * (vm - vp) / denom
        return float(np.clip(t, -0.75, 0.75))

    if bruteforce:
        # NOTE: your bruteforce path currently includes a subpixel step already.
        # If you want to keep using that exact implementation, just call it:
        dxr, dyr, conf = _refine_shift_ssd_bruteforce(ref_m, cur_m, dx0, dy0, radius=r, crop=crop)
        return float(dxr), float(dyr), float(conf)

    # Hill-climb in integer space minimizing SSD
    if max_steps is None:
        max_steps = max(1, min(r, 6))  # small cap helps speed; tune if you want

    best_dx = 0
    best_dy = 0
    best_ssd = _ssd_confidence_prepared(rgc, cgc0, 0, 0)

    neigh = ((-1,0),(1,0),(0,-1),(0,1),(-1,-1),(-1,1),(1,-1),(1,1))

    for _ in range(int(max_steps)):
        improved = False
        for sx, sy in neigh:
            cand_dx = best_dx + sx
            cand_dy = best_dy + sy
            if abs(cand_dx) > r or abs(cand_dy) > r:
                continue

            ssd = _ssd_confidence_prepared(rgc, cgc0, cand_dx, cand_dy)
            if ssd < best_ssd:
                best_ssd = ssd
                best_dx = cand_dx
                best_dy = cand_dy
                improved = True

        if not improved:
            break

    # ---- subpixel quadratic polish around best integer (cheap) ----
    # Uses SSD at +/-1 around best integer in X and Y (separable).
    dx_sub = 0.0
    dy_sub = 0.0
    if r >= 1:
        # X samples at (best_dx-1, best_dy), (best_dx, best_dy), (best_dx+1, best_dy)
        if abs(best_dx - 1) <= r:
            s_xm = _ssd_confidence_prepared(rgc, cgc0, best_dx - 1, best_dy)
        else:
            s_xm = best_ssd
        s_x0 = best_ssd
        if abs(best_dx + 1) <= r:
            s_xp = _ssd_confidence_prepared(rgc, cgc0, best_dx + 1, best_dy)
        else:
            s_xp = best_ssd
        dx_sub = _quad_min_offset(s_xm, s_x0, s_xp)

        # Y samples at (best_dx, best_dy-1), (best_dx, best_dy), (best_dx, best_dy+1)
        if abs(best_dy - 1) <= r:
            s_ym = _ssd_confidence_prepared(rgc, cgc0, best_dx, best_dy - 1)
        else:
            s_ym = best_ssd
        s_y0 = best_ssd
        if abs(best_dy + 1) <= r:
            s_yp = _ssd_confidence_prepared(rgc, cgc0, best_dx, best_dy + 1)
        else:
            s_yp = best_ssd
        dy_sub = _quad_min_offset(s_ym, s_y0, s_yp)

    best_dx_f = float(best_dx) + float(dx_sub)
    best_dy_f = float(best_dy) + float(dy_sub)

    # Confidence: keep based on best *integer* SSD (no subpixel warp needed)
    scale = 0.002
    conf = float(np.exp(-best_ssd / max(1e-12, scale)))
    conf = float(np.clip(conf, 0.0, 1.0))

    return float(best_dx_f), float(best_dy_f), float(conf)



def _refine_shift_ssd_bruteforce(
    ref_m: np.ndarray,
    cur_m: np.ndarray,
    dx0: float,
    dy0: float,
    *,
    radius: int = 2,
    crop: float = 0.80,
) -> tuple[float, float, float]:
    """
    Full brute-force scan in [-radius,+radius]^2, but optimized:
      - shift by (dx0,dy0) ONCE
      - compute gradients ONCE
      - evaluate candidates via slicing overlap SSD (no warps)
      - keep your separable quadratic subpixel fit
    """
    ref_m = ref_m.astype(np.float32, copy=False)
    cur_m = cur_m.astype(np.float32, copy=False)

    r = int(max(0, radius))
    if r == 0:
        c = _ssd_confidence(ref_m, cur_m, dx0, dy0, crop=crop)
        return 0.0, 0.0, float(c)

    # Apply current estimate once
    cur0 = _shift_image(cur_m, float(dx0), float(dy0))

    # Gradients once
    rg = _grad_img(ref_m)
    cg0 = _grad_img(cur0)

    H, W = rg.shape[:2]
    cfx = max(8, int(W * (1.0 - float(crop)) * 0.5))
    cfy = max(8, int(H * (1.0 - float(crop)) * 0.5))
    x0, x1 = cfx, W - cfx
    y0, y1 = cfy, H - cfy

    rgc = rg[y0:y1, x0:x1]
    cgc0 = cg0[y0:y1, x0:x1]

    # brute-force integer search
    best = (0, 0)
    best_ssd = float("inf")
    ssds: dict[tuple[int, int], float] = {}

    for j in range(-r, r + 1):
        for i in range(-r, r + 1):
            ssd = _ssd_confidence_prepared(rgc, cgc0, i, j)
            ssds[(i, j)] = ssd
            if ssd < best_ssd:
                best_ssd = ssd
                best = (i, j)

    bx, by = best

    # Subpixel quadratic fit (separable) if neighbors exist
    def _quad_peak(vm, v0, vp):
        denom = (vm - 2.0 * v0 + vp)
        if abs(denom) < 1e-12:
            return 0.0
        return 0.5 * (vm - vp) / denom

    dx_sub = 0.0
    dy_sub = 0.0
    if (bx - 1, by) in ssds and (bx + 1, by) in ssds:
        dx_sub = _quad_peak(ssds[(bx - 1, by)], ssds[(bx, by)], ssds[(bx + 1, by)])
    if (bx, by - 1) in ssds and (bx, by + 1) in ssds:
        dy_sub = _quad_peak(ssds[(bx, by - 1)], ssds[(bx, by)], ssds[(bx, by + 1)])

    dxr = float(bx + np.clip(dx_sub, -0.75, 0.75))
    dyr = float(by + np.clip(dy_sub, -0.75, 0.75))

    # Confidence: use your “sharpness” idea (median neighbor vs best)
    neigh = [v for (k, v) in ssds.items() if k != (bx, by)]
    neigh_med = float(np.median(np.asarray(neigh, np.float32))) if neigh else best_ssd
    sharp = max(0.0, neigh_med - best_ssd)
    conf = float(np.clip(sharp / max(1e-6, neigh_med), 0.0, 1.0))

    return dxr, dyr, conf

def _bandpass(m: np.ndarray) -> np.ndarray:
    """Illumination-robust image for tracking (float32)."""
    m = m.astype(np.float32, copy=False)

    # remove large-scale illumination (terminator gradient)
    lo = cv2.GaussianBlur(m, (0, 0), 6.0)
    hi = cv2.GaussianBlur(m, (0, 0), 1.2)
    bp = hi - lo

    # normalize
    bp -= float(bp.mean())
    s = float(bp.std()) + 1e-6
    bp = bp / s

    # window to reduce FFT edge artifacts
    hann_y = np.hanning(bp.shape[0]).astype(np.float32)
    hann_x = np.hanning(bp.shape[1]).astype(np.float32)
    bp *= (hann_y[:, None] * hann_x[None, :])

    return bp

def _reject_ap_outliers(ap_dx: np.ndarray, ap_dy: np.ndarray, ap_cf: np.ndarray, *, z: float = 3.5) -> np.ndarray:
    """
    Return a boolean mask of APs to keep based on MAD distance from median.
    """
    dx = np.asarray(ap_dx, np.float32)
    dy = np.asarray(ap_dy, np.float32)
    cf = np.asarray(ap_cf, np.float32)

    good = cf > 0.15
    if not np.any(good):
        return good

    dxg = dx[good]
    dyg = dy[good]

    mx = float(np.median(dxg))
    my = float(np.median(dyg))

    rx = np.abs(dxg - mx)
    ry = np.abs(dyg - my)

    madx = float(np.median(rx)) + 1e-6
    mady = float(np.median(ry)) + 1e-6

    zx = rx / madx
    zy = ry / mady

    keep_g = (zx < z) & (zy < z)
    keep = np.zeros_like(good)
    keep_idx = np.where(good)[0]
    keep[keep_idx] = keep_g
    return keep


# ---------------------------------------------------------------------------
# Surface tracking: anchor template, whole-area search, one path per capture
# ---------------------------------------------------------------------------

_SURF_TRACK_K = 4             # candidate matches kept per frame
_SURF_TRACK_JUMP_COST = 0.15  # path cost of a big move between frames, in NCC units
_SURF_TRACK_COARSE_DIM = 480  # long side of the level the whole-area search runs at
_SURF_REFINE_GUARD_PX = 3.0   # polish moves up to this are never treated as outliers


def _surface_guard_refine(dx, dy, base_dx, base_dy, valid=None) -> int:
    """
    Undo the AP/SSD polish on frames where it moved an OUTLYING distance from
    the anchor track: that is the polish settling in a wrong SSD minimum.

    Outlier is judged against this capture's own polish moves (seeing makes
    the whole-field consensus differ from the anchor by a few pixels on some
    data, e.g. H-alpha): beyond max(_SURF_REFINE_GUARD_PX, median + 5 MAD-sigma).
    In place; returns how many frames were reverted.
    """
    mv = np.hypot(np.asarray(dx, np.float64) - base_dx, np.asarray(dy, np.float64) - base_dy)
    sel = np.ones(mv.shape, dtype=bool) if valid is None else np.asarray(valid, dtype=bool)
    if not np.any(sel):
        return 0
    v = mv[sel]
    med = float(np.median(v))
    sig = 1.4826 * float(np.median(np.abs(v - med)))
    bad = sel & (mv > max(_SURF_REFINE_GUARD_PX, med + 5.0 * sig))
    dx[bad] = base_dx[bad]
    dy[bad] = base_dy[bad]
    return int(np.count_nonzero(bad))


def _surface_template_rect(W: int, H: int, anchor_xywh, *, max_frac: float = 0.6) -> tuple[int, int, int, int]:
    """
    Template rectangle (x, y, w, h) in tracking-area pixels.

    The user's anchor when there is one, else the central half of the area.
    Each side is held between a floor (tiny anchors are ambiguous on lunar
    terrain) and max_frac of the area, so the search always has room to find
    the anchor again after the scene drifts or jumps.
    """
    if anchor_xywh is not None:
        ax, ay, aw, ah = [float(v) for v in anchor_xywh]
    else:
        aw, ah = W * 0.5, H * 0.5
        ax, ay = (W - aw) * 0.5, (H - ah) * 0.5
    cx = ax + aw * 0.5
    cy = ay + ah * 0.5
    floor = max(32.0, 0.12 * min(W, H))
    tw = int(round(min(max(aw, floor), W * max_frac)))
    th = int(round(min(max(ah, floor), H * max_frac)))
    tw = max(8, min(tw, W))
    th = max(8, min(th, H))
    x = int(round(cx - tw * 0.5))
    y = int(round(cy - th * 0.5))
    x = max(0, min(W - tw, x))
    y = max(0, min(H - th, y))
    return x, y, tw, th


def _surface_track_prep(m: np.ndarray, down: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Band-passed (coarse, fine) images for surface tracking.

    coarse is at 1/down resolution, fine at full resolution.  Both have the
    large-scale light (terminator, vignetting, transparency) removed, so the
    match follows surface detail rather than brightness.  The fine image
    borrows the coarse low-pass, upsampled, instead of a huge full-size blur.
    """
    m = m.astype(np.float32, copy=False)
    H, W = m.shape[:2]
    if down > 1:
        c = cv2.resize(m, (max(2, W // down), max(2, H // down)), interpolation=cv2.INTER_AREA)
    else:
        c = m
    lo_c = cv2.GaussianBlur(c, (0, 0), 8.0)
    coarse = cv2.GaussianBlur(c, (0, 0), 1.0) - lo_c
    if down > 1:
        lo_f = cv2.resize(lo_c, (W, H), interpolation=cv2.INTER_LINEAR)
        fine = cv2.GaussianBlur(m, (0, 0), 1.0) - lo_f
    else:
        fine = coarse
    return coarse, fine


def _ncc_subpixel(R: np.ndarray, x: int, y: int) -> tuple[float, float]:
    """Parabola vertex around an NCC maximum at integer (x, y), per axis."""
    sx = sy = 0.0
    if 0 < x < R.shape[1] - 1:
        a, b, c = float(R[y, x - 1]), float(R[y, x]), float(R[y, x + 1])
        d = a - 2.0 * b + c
        if d < -1e-12:
            sx = float(np.clip(0.5 * (a - c) / d, -0.5, 0.5))
    if 0 < y < R.shape[0] - 1:
        a, b, c = float(R[y - 1, x]), float(R[y, x]), float(R[y + 1, x])
        d = a - 2.0 * b + c
        if d < -1e-12:
            sy = float(np.clip(0.5 * (a - c) / d, -0.5, 0.5))
    return sx, sy


def _ncc_top_peaks(R: np.ndarray, k: int, nms: int) -> list[tuple[int, int, float]]:
    """The k best NCC maxima, each at least nms pixels from the ones before."""
    work = R.copy()
    out: list[tuple[int, int, float]] = []
    for _ in range(int(k)):
        _, mv, _, ml = cv2.minMaxLoc(work)
        if not np.isfinite(mv) or mv < -1.0:
            break
        x, y = int(ml[0]), int(ml[1])
        out.append((x, y, float(mv)))
        work[max(0, y - nms): y + nms + 1, max(0, x - nms): x + nms + 1] = -2.0
    return out


def _surface_choose_path(
    pos: np.ndarray, score: np.ndarray, valid: np.ndarray, *, jump_cost: float, d0: float,
) -> np.ndarray:
    """
    Pick one candidate per frame so the whole capture forms the cheapest path.

    A candidate costs (1 - NCC); moving between consecutive frames costs
    jump_cost * min(1, distance / d0).  A one-frame excursion to a lookalike
    pays the move twice (out and back), so it must out-score the true match by
    2*jump_cost; a real jump, where the only strong match is somewhere new,
    pays once and is followed at once.  Frames with no candidate are skipped
    (choice -1) and the path continues across them.
    """
    n, K = score.shape
    choice = np.full((n,), -1, dtype=np.int32)
    frames = np.flatnonzero(valid.any(axis=1))
    if frames.size == 0:
        return choice
    unary = np.where(valid, 1.0 - score.astype(np.float64), np.inf)
    back = np.zeros((frames.size, K), dtype=np.int32)
    cost = unary[frames[0]].copy()
    for t in range(1, frames.size):
        i, j = frames[t], frames[t - 1]
        d = np.hypot(pos[i, :, None, 0] - pos[j, None, :, 0],
                     pos[i, :, None, 1] - pos[j, None, :, 1])          # (K_now, K_prev)
        total = cost[None, :] + jump_cost * np.minimum(1.0, d / d0)
        back[t] = np.argmin(total, axis=1)
        cost = unary[i] + total[np.arange(K), back[t]]
    k = int(np.argmin(cost))
    for t in range(frames.size - 1, -1, -1):
        choice[frames[t]] = k
        k = int(back[t, k])
    return choice


def _job_surface_coarse(ctx, chunk: np.ndarray):
    """Surface coarse tracking: the K best anchor matches in each frame."""
    c = _job_ctx(ctx)
    K = c["K"]
    down = c["down"]
    W, H, tw, th = c["W"], c["H"], c["tw"], c["th"]
    off_x, off_y, margin = c["off_x"], c["off_y"], c["margin"]
    tmpl_c, tmpl_f, nms = c["tmpl_c"], c["tmpl_f"], c["nms"]
    pos = np.zeros((chunk.size, K, 2), dtype=np.float32)
    score = np.full((chunk.size, K), -1.0, dtype=np.float32)
    valid = np.zeros((chunk.size, K), dtype=bool)
    src, owns = _ensure_source(c["source"], cache_items=0, flat=c["flat"])
    try:
        for j, i in enumerate(chunk.tolist()):
            img = _get_frame(src, int(i), roi=c["roi_track"], debayer=c["debayer"], to_float01=True,
                             force_rgb=bool(c["to_rgb"]), bayer_pattern=c["bpat"])
            img = _conform_to_ref_shape(img, c["shape0"])
            m = _to_mono01(img).astype(np.float32, copy=False)
            cimg, fimg = _surface_track_prep(m, down)
            R = cv2.matchTemplate(cimg, tmpl_c, cv2.TM_CCOEFF_NORMED)
            R = np.nan_to_num(R, nan=-1.0, posinf=-1.0, neginf=-1.0)
            for k, (px, py, v) in enumerate(_ncc_top_peaks(R, K, nms)):
                if down == 1:
                    sx, sy = _ncc_subpixel(R, px, py)
                    pos[j, k] = (px + sx, py + sy)
                    score[j, k] = v
                    valid[j, k] = True
                    continue
                X, Y = px * down + off_x, py * down + off_y
                x0, y0 = max(0, X - margin), max(0, Y - margin)
                x1, y1 = min(W, X + margin + tw), min(H, Y + margin + th)
                win = fimg[y0:y1, x0:x1]
                if win.shape[0] < th or win.shape[1] < tw:
                    continue
                Rf = cv2.matchTemplate(win, tmpl_f, cv2.TM_CCOEFF_NORMED)
                Rf = np.nan_to_num(Rf, nan=-1.0, posinf=-1.0, neginf=-1.0)
                _, vf, _, lf = cv2.minMaxLoc(Rf)
                sx, sy = _ncc_subpixel(Rf, int(lf[0]), int(lf[1]))
                pos[j, k] = (x0 + lf[0] + sx, y0 + lf[1] + sy)
                score[j, k] = float(vf)
                valid[j, k] = True
    finally:
        if owns:
            try:
                src.close()
            except Exception:
                pass
    return chunk, pos, score, valid


def _coarse_surface_anchor_track(
    source_obj,
    *,
    n: int,
    roi_track,
    roi_used,
    anchor,
    debayer: bool,
    to_rgb: bool,
    bayer_pattern: Optional[str] = None,
    progress_cb=None,
    workers: int | None = None,
    flat=None,
    log_cb=None,
    pool=None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Surface coarse tracking that survives jumps.

    The anchor region of frame 0 is the template.  Every frame is searched
    over the WHOLE tracking area (at a reduced level for big frames), never
    only a window around the previous position, so a jump of any size inside
    the frame is found.  The best few matches per frame are refined to
    sub-pixel at full resolution, and _surface_choose_path picks one per
    frame for the capture as a whole.

    Returns (dx, dy, conf, ok).  dx/dy shift each frame onto frame 0; conf is
    the full-resolution NCC of the chosen match; ok is False where the anchor
    was not found (no match at all, or one far weaker than this capture's
    typical match).  Frames that are not ok carry the last good shift and
    must not be stacked.
    """
    dx = np.zeros((n,), dtype=np.float32)
    dy = np.zeros((n,), dtype=np.float32)
    conf = np.zeros((n,), dtype=np.float32)
    ok = np.zeros((n,), dtype=bool)

    src0, owns0 = _ensure_source(source_obj, cache_items=2, flat=flat)
    try:
        img0 = _get_frame(src0, 0, roi=roi_track, debayer=debayer, to_float01=True,
                          force_rgb=bool(to_rgb), bayer_pattern=bayer_pattern)
    finally:
        if owns0:
            try:
                src0.close()
            except Exception:
                pass
    shape0 = img0.shape
    m0 = _to_mono01(img0).astype(np.float32, copy=False)
    H, W = m0.shape[:2]

    # Anchor is in ROI space; the tracking area is the ROI plus a margin.
    anchor_t = None
    if anchor is not None:
        try:
            ax, ay, aw, ah = [int(v) for v in anchor]
            ox = oy = 0
            if roi_used is not None and roi_track is not None:
                ox = int(roi_used[0]) - int(roi_track[0])
                oy = int(roi_used[1]) - int(roi_track[1])
            anchor_t = (ax + ox, ay + oy, aw, ah)
        except Exception:
            anchor_t = None
    tx, ty, tw, th = _surface_template_rect(W, H, anchor_t)

    down = int(np.ceil(max(W, H) / float(_SURF_TRACK_COARSE_DIM)))
    down = max(1, min(down, min(tw, th) // 24))
    c0, f0 = _surface_track_prep(m0, down)
    txc, tyc = tx // down, ty // down
    twc = max(8, min(tw // down, c0.shape[1] - txc))
    thc = max(8, min(th // down, c0.shape[0] - tyc))
    tmpl_c = c0[tyc:tyc + thc, txc:txc + twc].copy()
    tmpl_f = f0[ty:ty + th, tx:tx + tw].copy()
    off_x, off_y = tx - txc * down, ty - tyc * down
    nms = max(2, min(twc, thc) // 4)
    margin = down + 2
    K = _SURF_TRACK_K

    if log_cb:
        src_txt = "anchor" if anchor_t is not None else "centre (no anchor)"
        log_cb(f"Surface tracking: template {tw}x{th} at ({tx},{ty}) from the {src_txt}; "
               f"whole-area search over {W}x{H}" + (f" at 1/{down} scale" if down > 1 else ""))

    pos = np.zeros((n, K, 2), dtype=np.float32)
    score = np.full((n, K), -1.0, dtype=np.float32)
    valid = np.zeros((n, K), dtype=bool)

    if pool is None:
        if workers is None:
            workers = max(1, min(os.cpu_count() or 4, 16))
        pool = _FramePool(threads=int(max(1, workers)), use_procs=False)
    workers = int(max(1, pool.workers))
    chunks = [c for c in np.array_split(np.arange(n, dtype=np.int32), max(1, min(n, workers * 4))) if c.size]
    ctx = {"source": source_obj, "flat": flat, "roi_track": roi_track, "debayer": debayer,
           "to_rgb": bool(to_rgb), "bpat": bayer_pattern, "shape0": tuple(shape0),
           "down": int(down), "tmpl_c": tmpl_c, "tmpl_f": tmpl_f, "off_x": int(off_x),
           "off_y": int(off_y), "nms": int(nms), "margin": int(margin), "K": int(K),
           "W": int(W), "H": int(H), "tw": int(tw), "th": int(th)}
    if progress_cb:
        progress_cb(0, n, "Surface: tracking anchor…")
    done = 0

    def _done(res):
        nonlocal done
        ii, p_, s_, v_ = res
        pos[ii] = p_
        score[ii] = s_
        valid[ii] = v_
        done += int(ii.size)
        if progress_cb:
            progress_cb(done, n, "Surface: tracking anchor…")

    pool.run(_job_surface_coarse, ctx, chunks, _done)

    choice = _surface_choose_path(pos, score, valid, jump_cost=_SURF_TRACK_JUMP_COST,
                                  d0=max(8.0, 0.05 * max(W, H)))
    has = choice >= 0
    rows = np.arange(n)
    pick = np.maximum(choice, 0)
    sel_pos = pos[rows, pick]
    sel_score = score[rows, pick]
    dx[has] = tx - sel_pos[has, 0]
    dy[has] = ty - sel_pos[has, 1]
    conf[has] = np.clip(sel_score[has], 0.0, 1.0)

    typical = float(np.median(conf[has])) if has.any() else 0.0
    ok = has & (conf >= max(0.2, 0.5 * typical))
    ok[0] = True   # frame 0 is the reference by definition
    last_x, last_y = 0.0, 0.0
    for i in range(n):
        if ok[i]:
            last_x, last_y = float(dx[i]), float(dy[i])
        else:
            dx[i], dy[i] = last_x, last_y

    if log_cb:
        n_bad = int(n - np.count_nonzero(ok))
        log_cb(f"Surface tracking: match NCC median {typical:.3f}; "
               f"anchor not found in {n_bad} of {n} frames"
               + (" (dropped from the stack)" if n_bad else ""))
    return dx, dy, conf, ok


def _shift_image(img01: np.ndarray, dx: float, dy: float, *, fill: Optional[float] = None) -> np.ndarray:
    """
    Shift image by (dx,dy) in pixel units. Positive dx shifts right, positive dy shifts down.
    Uses cv2.warpAffine if available; else nearest-ish roll (wrap) fallback.
    ``fill=None`` repeats the edge pixels into the uncovered border (what the
    alignment measurements want); a number fills it with that value instead.
    """
    if abs(dx) < 1e-6 and abs(dy) < 1e-6:
        return img01

    if cv2 is not None:
        h, w = img01.shape[:2]
        M = np.array([[1.0, 0.0, dx],
                      [0.0, 1.0, dy]], dtype=np.float32)
        if fill is None:
            return cv2.warpAffine(img01, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return cv2.warpAffine(img01, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                              borderValue=float(fill))
    # very rough fallback (wraps!)
    rx = int(round(dx))
    ry = int(round(dy))
    out = np.roll(img01, shift=ry, axis=0)
    out = np.roll(out, shift=rx, axis=1)
    return out


def _channel_centroid_shifts(
    img: np.ndarray,
    tracker,
    ref_cx: float,
    ref_cy: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute per-channel (R, G, B) centroid shifts relative to the G channel.
 
    Given a 3-channel float32 frame (already globally translated so the
    planet is roughly centred), find the centroid of each colour channel
    independently and return the additional (dx, dy) needed to align R and B
    to G.  The G entry is always (0, 0).
 
    Returns:
        ch_dx : float32 array shape (3,)  — dx for R, G, B
        ch_dy : float32 array shape (3,)  — dy for R, G, B
    """
    ch_dx = np.zeros(3, dtype=np.float32)
    ch_dy = np.zeros(3, dtype=np.float32)
 
    if img.ndim != 3 or img.shape[2] < 3:
        # mono frame — nothing to correct
        return ch_dx, ch_dy
 
    # Find G centroid first (index 1)
    g_chan = img[:, :, 1].astype(np.float32, copy=False)
    gcx, gcy, gcc = tracker.compute_center(g_chan)
    if gcc <= 0.0:
        # G centroid failed — fall back to image centre
        gcx = float(g_chan.shape[1] * 0.5)
        gcy = float(g_chan.shape[0] * 0.5)
 
    # For R (0) and B (2), find centroid and compute shift to align to G
    for c_idx in (0, 2):
        chan = img[:, :, c_idx].astype(np.float32, copy=False)
        ccx, ccy, ccc = tracker.compute_center(chan)
        if ccc <= 0.0:
            # centroid failed — no correction for this channel
            continue
        # shift needed: move this channel's centroid to where G is
        ch_dx[c_idx] = gcx - ccx
        ch_dy[c_idx] = gcy - ccy
 
    return ch_dx, ch_dy


def _downsample_mono01(img01: np.ndarray, max_dim: int = 512) -> np.ndarray:
    """
    Convert to mono and downsample for analysis/tracking. Returns float32 in [0,1].
    """
    m = _to_mono01(img01).astype(np.float32, copy=False)
    H, W = m.shape[:2]
    mx = int(max(1, max_dim))
    if max(H, W) <= mx:
        return m

    if cv2 is None:
        # crude fallback
        scale = mx / float(max(H, W))
        nh = max(2, int(round(H * scale)))
        nw = max(2, int(round(W * scale)))
        # nearest-ish
        ys = (np.linspace(0, H - 1, nh)).astype(np.int32)
        xs = (np.linspace(0, W - 1, nw)).astype(np.int32)
        return m[ys[:, None], xs[None, :]].astype(np.float32)

    scale = mx / float(max(H, W))
    nh = max(2, int(round(H * scale)))
    nw = max(2, int(round(W * scale)))
    return cv2.resize(m, (nw, nh), interpolation=cv2.INTER_AREA).astype(np.float32, copy=False)


def _phase_corr_shift(ref_m: np.ndarray, cur_m: np.ndarray) -> tuple[float, float, float]:
    """
    Returns (dx, dy, response) as cv2.phaseCorrelate gives them: how far cur's
    content MOVED relative to ref (cur = ref shifted right by dx gives +dx), so
    shifting cur by (-dx, -dy) aligns it. Unwindowed; for AP patches use
    _ap_patch_shift, which returns the aligning shift without the bias.
    """
    if cv2 is None:
        return 0.0, 0.0, 1.0

    # phaseCorrelate expects float32/float64
    ref = ref_m.astype(np.float32, copy=False)
    cur = cur_m.astype(np.float32, copy=False)
    (dx, dy), resp = cv2.phaseCorrelate(ref, cur)  # shift cur -> ref
    return float(dx), float(dy), float(resp)

def _estimate_rotation_fm(ref_m: np.ndarray, cur_m: np.ndarray, *, max_dim: int = 512) -> tuple[float, float]:
    """
    Estimate rotation (degrees) between ref and cur using a Fourier–Mellin style approach:
      - take FFT magnitude spectra
      - log-polar transform
      - phaseCorrelate to get x-shift => rotation

    Returns: (angle_deg, conf) where conf in [0..1].
    Positive angle means: rotate cur by +angle to better match ref (best-effort).
    """
    if cv2 is None:
        return 0.0, 0.0

    ref = _downsample_mono01(ref_m, max_dim=max_dim).astype(np.float32, copy=False)
    cur = _downsample_mono01(cur_m, max_dim=max_dim).astype(np.float32, copy=False)

    # windowing helps stability
    H, W = ref.shape[:2]
    wy = np.hanning(H).astype(np.float32)
    wx = np.hanning(W).astype(np.float32)
    win = (wy[:, None] * wx[None, :]).astype(np.float32, copy=False)
    refw = ref * win
    curw = cur * win

    # FFT magnitude spectra
    Fr = np.fft.fft2(refw)
    Fc = np.fft.fft2(curw)
    Mr = np.log1p(np.abs(np.fft.fftshift(Fr))).astype(np.float32, copy=False)
    Mc = np.log1p(np.abs(np.fft.fftshift(Fc))).astype(np.float32, copy=False)

    # highpass a bit (optional) to reduce DC dominance
    Mr -= float(np.median(Mr))
    Mc -= float(np.median(Mc))

    # log-polar transform
    cy = (H - 1) * 0.5
    cx = (W - 1) * 0.5
    rmax = min(cx, cy)
    if rmax <= 8:
        return 0.0, 0.0

    # width of log-polar image controls angular resolution
    lp_w = max(128, int(round(W)))
    lp_h = max(128, int(round(H)))

    Mr_lp = cv2.warpPolar(
        Mr, (lp_w, lp_h), (cx, cy), rmax,
        flags=cv2.WARP_POLAR_LOG | cv2.INTER_LINEAR
    )
    Mc_lp = cv2.warpPolar(
        Mc, (lp_w, lp_h), (cx, cy), rmax,
        flags=cv2.WARP_POLAR_LOG | cv2.INTER_LINEAR
    )

    # phase correlate in log-polar:
    # x shift corresponds to rotation
    (dx, dy), resp = cv2.phaseCorrelate(Mr_lp.astype(np.float32), Mc_lp.astype(np.float32))

    # dx pixels over lp_w corresponds to degrees
    ang = -360.0 * (float(dx) / float(lp_w))  # sign chosen so "rotate cur by ang" tends to align
    conf = float(np.clip(resp, 0.0, 1.0))
    # keep angle in a reasonable range
    if ang > 180.0:
        ang -= 360.0
    elif ang < -180.0:
        ang += 360.0

    return float(ang), float(conf)


def _pick_surface_anchor_xy(
    *,
    roi_used: Optional[Tuple[int, int, int, int]],
    surface_anchor,
    ref_img01: np.ndarray
) -> tuple[float, float]:
    """
    Return anchor (cx,cy) in ROI coords.
    surface_anchor may be:
      - None => ROI center
      - tuple/list (x,y) already in ROI coords
      - dict-like with keys x/y or cx/cy
    """
    H, W = ref_img01.shape[:2]
    cx = float(W * 0.5)
    cy = float(H * 0.5)

    if surface_anchor is None:
        return cx, cy

    try:
        if isinstance(surface_anchor, (tuple, list)) and len(surface_anchor) >= 2:
            return float(surface_anchor[0]), float(surface_anchor[1])
        if isinstance(surface_anchor, dict):
            if "cx" in surface_anchor and "cy" in surface_anchor:
                return float(surface_anchor["cx"]), float(surface_anchor["cy"])
            if "x" in surface_anchor and "y" in surface_anchor:
                return float(surface_anchor["x"]), float(surface_anchor["y"])
    except Exception:
        pass

    return cx, cy

def _find_best_rotation_ssd(
    ref_m: np.ndarray,
    cur_m: np.ndarray,
    dx: float,
    dy: float,
    *,
    cx: float,
    cy: float,
    max_deg: float = 5.0,
    step_deg: float = 0.5,
    crop: float = 0.80,
    hysteresis_deg: float = 5.0,
    frame_idx: int = -1,
    coarse_step_deg: float = 2.0,
    fine_window_deg: float = 3.0,
    log_cb=None,
    max_eval_size: int = 640,   # cap the working patch to this in each dimension
) -> tuple[float, float]:
    """
    Two-pass rotation search on a center-cropped patch at full resolution.
    Cropping to max_eval_size keeps warpAffine cost bounded without losing
    gradient detail — rotation is measured on real pixels, just fewer of them.
    """
    H, W = ref_m.shape[:2]

    # ---- Center crop both images to max_eval_size at full resolution ----
    # Crop is centered on (cx, cy) so the rotation center stays in the middle,
    # which is where rotation signal is most reliable anyway.
    if max(H, W) > max_eval_size:
        half = max_eval_size // 2
        # crop center, clamped to image bounds
        x0c = int(max(0, min(W - max_eval_size, int(round(cx)) - half)))
        y0c = int(max(0, min(H - max_eval_size, int(round(cy)) - half)))
        x1c = x0c + min(max_eval_size, W)
        y1c = y0c + min(max_eval_size, H)
        ref_work = ref_m[y0c:y1c, x0c:x1c].astype(np.float32, copy=False)
        cur_work = cur_m[y0c:y1c, x0c:x1c].astype(np.float32, copy=False)
        # rotation center in crop coords
        cx_work = float(cx) - x0c
        cy_work = float(cy) - y0c
        dx_work = float(dx)   # shift is still in full-frame pixels but
        dy_work = float(dy)   # warpAffine on the crop handles it correctly
    else:
        ref_work = ref_m.astype(np.float32, copy=False)
        cur_work = cur_m.astype(np.float32, copy=False)
        cx_work = float(cx)
        cy_work = float(cy)
        dx_work = float(dx)
        dy_work = float(dy)

    cur_shifted = _shift_image(cur_work, dx_work, dy_work)
    _, rgc, sl = _ssd_prepare_ref(ref_work, crop=crop)
    y0, y1, x0, x1 = sl

    hyst_steps = max(1, int(round(float(hysteresis_deg) / float(step_deg))))
    extended_max = float(max_deg) + hyst_steps * float(step_deg)

    # ------------------------------------------------------------------
    # Pass 1 — coarse scan
    # ------------------------------------------------------------------
    coarse_step = float(max(float(step_deg), float(coarse_step_deg)))
    coarse_angles = np.arange(-extended_max, extended_max + 1e-9, coarse_step)

    coarse_ssds: list[float] = []
    for ang in coarse_angles:
        rotated = _rotate_about(cur_shifted, cx_work, cy_work, float(ang))
        cg = _grad_img(rotated)
        cgc = cg[y0:y1, x0:x1]
        d = rgc - cgc
        coarse_ssds.append(float(np.mean(d * d)))

    coarse_arr = np.asarray(coarse_ssds, dtype=np.float32)
    coarse_best_idx = int(np.argmin(coarse_arr))
    coarse_best_ang = float(coarse_angles[coarse_best_idx])

    # ------------------------------------------------------------------
    # Pass 2 — fine scan around coarse minimum
    # ------------------------------------------------------------------
    fine_step = float(step_deg)
    fine_half = float(fine_window_deg) + hyst_steps * fine_step
    fine_lo = max(-extended_max, coarse_best_ang - fine_half)
    fine_hi = min(extended_max, coarse_best_ang + fine_half)

    angles = np.arange(fine_lo, fine_hi + 1e-9, fine_step)
    if len(angles) == 0:
        return 0.0, 0.0

    ssds: list[tuple[float, float]] = []
    for ang in angles:
        rotated = _rotate_about(cur_shifted, cx_work, cy_work, float(ang))
        cg = _grad_img(rotated)
        cgc = cg[y0:y1, x0:x1]
        d = rgc - cgc
        ssd = float(np.mean(d * d))
        ssds.append((float(ang), ssd))

    ssd_values = np.asarray([s for _, s in ssds], dtype=np.float32)
    angle_values = np.asarray([a for a, _ in ssds], dtype=np.float32)

    best_idx = int(np.argmin(ssd_values))
    best_ang = float(angle_values[best_idx])
    best_ssd = float(ssd_values[best_idx])

    # ------------------------------------------------------------------
    # Hysteresis check on fine pass
    # ------------------------------------------------------------------
    left_start = max(0, best_idx - hyst_steps)
    right_end = min(len(ssd_values) - 1, best_idx + hyst_steps)

    left_ok = True
    right_ok = True

    if best_idx > 0 and left_start < best_idx:
        left_ok = bool(np.all(ssd_values[left_start:best_idx] >= best_ssd))
    else:
        left_ok = False

    if best_idx < len(ssd_values) - 1 and right_end > best_idx:
        right_ok = bool(np.all(ssd_values[best_idx + 1:right_end + 1] >= best_ssd))
    else:
        right_ok = False

    left_edge_ssd = float(ssd_values[left_start]) if left_start < best_idx else best_ssd
    right_edge_ssd = float(ssd_values[right_end]) if right_end > best_idx else best_ssd
    ssd_range = float(np.max(ssd_values) - best_ssd)
    min_lift = max(1e-8, best_ssd * 0.002)

    hysteresis_confirmed = (
        left_ok and right_ok
        and (left_edge_ssd - best_ssd) >= min_lift
        and (right_edge_ssd - best_ssd) >= min_lift
    )

    if not hysteresis_confirmed:
        if log_cb is not None:
            log_cb(
                f"Frame {frame_idx:4d}  REJECTED  "
                f"best_ang={best_ang:+.3f}°  ssd_range={ssd_range:.6f}  "
                f"left_lift={left_edge_ssd - best_ssd:.6f}  right_lift={right_edge_ssd - best_ssd:.6f}"
            )
        return 0.0, 0.0

    # Subpixel quadratic polish
    ang_sub = 0.0
    if 0 < best_idx < len(ssd_values) - 1:
        vm = float(ssd_values[best_idx - 1])
        v0 = best_ssd
        vp = float(ssd_values[best_idx + 1])
        denom = vm - 2.0 * v0 + vp
        if abs(denom) > 1e-12:
            ang_sub = 0.5 * (vm - vp) / denom * fine_step
            ang_sub = float(np.clip(ang_sub, -fine_step * 0.75, fine_step * 0.75))

    best_ang_f = best_ang + ang_sub
    lift = min(left_edge_ssd - best_ssd, right_edge_ssd - best_ssd)
    conf = float(np.clip(lift / max(1e-6, best_ssd * 0.05), 0.0, 1.0))

    if log_cb is not None:
        log_cb(
            f"Frame {frame_idx:4d}  ang={best_ang_f:+7.3f}° "
            f"ssd_range={ssd_range:.6f}  "
        )

    return float(best_ang_f), float(conf)

def _ensure_source(source, cache_items: int = 10, *, flat=None) -> tuple[PlanetaryFrameSource, bool]:
    """
    Returns (src, owns_src)

    Accepts:
      - PlanetaryFrameSource-like object (duck typed: get_frame/meta/close)
      - path string
      - list/tuple of paths

    When ``flat`` is provided (numpy array), the returned source is
    wrapped in _CalibratedSource so every get_frame() call yields a
    flat-corrected frame.  The wrapper owns the same lifecycle as the
    inner source (owns_src flag applies to the wrapped object).
    """
    # Already an opened source-like object
    if source is not None and hasattr(source, "get_frame") and hasattr(source, "meta") and hasattr(source, "close"):
        # Don't double-wrap: if caller handed us a source that is already
        # a _CalibratedSource, honor its existing flat.
        if flat is not None and not isinstance(source, _CalibratedSource):
            return _CalibratedSource(source, flat), False
        return source, False

    # allow tuple -> list
    if isinstance(source, tuple):
        source = list(source)

    src = open_planetary_source(source, cache_items=cache_items)
    if flat is not None:
        src = _CalibratedSource(src, flat)
    return src, True


def _largest_rect_rows(L: np.ndarray, R: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    """
    The largest-area rectangle (x0, y0, x1, y1), end-exclusive, in which
    row y uses only columns L[y]..R[y]. None when no row has a column.
    """
    H = int(L.size)
    width = R - L + 1
    wmax = int(width.max()) if H else 0
    if wmax <= 0:
        return None
    best, best_area = None, 0
    for y0 in range(H):
        if (H - y0) * wmax <= best_area:
            break
        if width[y0] <= 0:
            continue
        Lm = np.maximum.accumulate(L[y0:])
        Rm = np.minimum.accumulate(R[y0:])
        area = np.clip(Rm - Lm + 1, 0, None) * np.arange(1, H - y0 + 1)
        j = int(np.argmax(area))
        if area[j] > best_area:
            best_area = int(area[j])
            best = (int(Lm[j]), int(y0), int(Rm[j]) + 1, int(y0 + j + 1))
    return best


def _max_of_lines(slope: np.ndarray, icpt: np.ndarray, n: int) -> np.ndarray:
    """max over i of slope[i] * y + icpt[i], for y = 0 .. n-1."""
    v0 = icpt
    v1 = slope * (n - 1) + icpt
    # A line under another at both ends is under it everywhere: only lines
    # on the (v0, v1) Pareto front can be the max anywhere.
    order = np.lexsort((-v1, -v0))
    best = np.maximum.accumulate(v1[order])
    keep = np.ones(order.size, bool)
    keep[1:] = v1[order][1:] > best[:-1]
    idx = order[keep]
    y = np.arange(n, dtype=np.float64)[None, :]
    out = np.full(n, -np.inf)
    step = max(1, 1_000_000 // max(1, n))
    for s in range(0, idx.size, step):
        j = idx[s:s + step]
        out = np.maximum(out, (slope[j, None] * y + icpt[j, None]).max(axis=0))
    return out


def _auto_crop_rect(
    H: int, W: int,
    gdx, gdy, ang_deg,
    rot_cx: float, rot_cy: float,
    *,
    disp_dx=None, disp_dy=None,
    margins=None,
) -> Optional[Tuple[int, int, int, int]]:
    """
    The largest axis-aligned rectangle (x0, y0, x1, y1), end-exclusive, of
    output pixels that every stacked frame covers with its own data.

    Frame k goes through the chain _warp_chunk applies: a shift by
    (gdx, gdy)[k], a rotation by ang_deg[k] about (rot_cx, rot_cy), for
    colour with dispersion correction a shift of each channel by
    (disp_dx, disp_dy)[k, c], then the local AP warp. Each step resamples
    (bilinear) the image the step before left and fills whatever falls
    outside the frame (edge pixels repeated by the shifts and the warp, 0 by
    the rotation); the stack would average that fill in. A pixel is clean
    when every pixel it is interpolated from was clean in the step before,
    so the clean area is whole pixels at every step: a pixel that is part
    fill after one step spoils its neighbour in the next. margins[k] =
    (left, right, top, bottom) is how far inward the local warp samples at
    each side. Returns None when the frames share no area.
    """
    eps = 1e-6
    gx = np.asarray(gdx, np.float64).ravel()
    gy = np.asarray(gdy, np.float64).ravel()
    th = np.asarray(ang_deg, np.float64).ravel()
    K = int(gx.size)
    if K == 0 or H < 1 or W < 1:
        return None
    th = np.where(np.abs(th) > 1e-6, th, 0.0)        # _warp_chunk skips tiny angles
    al = np.cos(np.deg2rad(th))
    be = np.sin(np.deg2rad(th))
    if np.any(al < 0.1):
        return None                                  # no field rotation turns this far
    # translation column of cv2.getRotationMatrix2D
    mx = (1.0 - al) * float(rot_cx) - be * float(rot_cy)
    my = be * float(rot_cx) + (1.0 - al) * float(rot_cy)
    if margins is None:
        m = np.zeros((K, 4))
    else:
        m = np.ceil(np.maximum(np.asarray(margins, np.float64).reshape(K, 4), 0.0) - eps)
    if disp_dx is not None and disp_dy is not None:
        ddx = np.asarray(disp_dx, np.float64).reshape(K, -1)
        ddy = np.asarray(disp_dy, np.float64).reshape(K, -1)
    else:
        ddx = np.zeros((K, 1))
        ddy = np.zeros((K, 1))
    C = int(ddx.shape[1])

    # Clean pixels after the global shift: x - g inside the frame.
    ax = np.maximum(0.0, np.ceil(gx - eps))
    bx = np.minimum(W - 1.0, np.floor(W - 1.0 + gx + eps))
    ay = np.maximum(0.0, np.ceil(gy - eps))
    by = np.minimum(H - 1.0, np.floor(H - 1.0 + gy + eps))

    # What the later steps read, as offsets from output pixel p: the local
    # warp reads p - left .. p + right (whole pixels), and a dispersion
    # shift by d reads -ceil(d) .. -floor(d) from there (one pixel when d is
    # whole). Per frame and channel, every channel must be clean.
    def _span(d):
        r = np.round(d)
        whole = np.abs(d - r) < eps
        return np.where(whole, r, np.floor(d)), np.where(whole, r, np.ceil(d))

    dlo_x, dhi_x = _span(ddx.ravel())
    dlo_y, dhi_y = _span(ddy.ravel())
    ml, mr, mt, mb = (np.repeat(m[:, j], C) for j in range(4))
    ox0, ox1 = -ml - dhi_x, mr - dlo_x
    oy0, oy1 = -mt - dhi_y, mb - dlo_y
    ax, bx, ay, by = (np.repeat(a, C) for a in (ax, bx, ay, by))
    rot = np.repeat(th != 0.0, C)
    flat = ~rot

    # Each step reads inside the frame, and without a rotation the box p + o
    # must lie in the clean area of the shift: rectangles, one for all frames.
    x_lo = max(float(np.max(ml)), float(np.max(-ox0)), float(np.max((ax - ox0)[flat], initial=0.0)))
    x_hi = min(float(np.min(W - 1.0 - mr)), float(np.min(W - 1.0 - ox1)),
               float(np.min((bx - ox1)[flat], initial=W - 1.0)))
    y_lo = max(float(np.max(mt)), float(np.max(-oy0)), float(np.max((ay - oy0)[flat], initial=0.0)))
    y_hi = min(float(np.min(H - 1.0 - mb)), float(np.min(H - 1.0 - oy1)),
               float(np.min((by - oy1)[flat], initial=H - 1.0)))
    ys1 = np.arange(H, dtype=np.float64)
    lo = np.full(H, max(0.0, x_lo))
    hi = np.full(H, min(W - 1.0, x_hi))
    lo[(ys1 < y_lo - eps) | (ys1 > y_hi + eps)] = np.inf

    # Rotated frames: the four corners q = p + o of the box must rotate back
    # into the shift's clean area, s = A^T (q - m) in [ax, bx] x [ay, by].
    # With e = m - o, at row y:
    #   sx = al*x - al*ex + be*ey - be*y   in [ax, bx]
    #   sy = be*x - be*ex - al*ey + al*y   in [ay, by]
    # Each bound on x is a straight line in y; lo / hi are the max / min of
    # those lines.
    if np.any(rot):
        r_ex, r_ey = [], []
        for cx_off in (ox0, ox1):
            for cy_off in (oy0, oy1):
                r_ex.append((np.repeat(mx, C) - cx_off)[rot])
                r_ey.append((np.repeat(my, C) - cy_off)[rot])
        ex = np.concatenate(r_ex)
        ey = np.concatenate(r_ey)
        a, b, sax, sbx, say, sby = (
            np.tile(v[rot], 4) for v in (np.repeat(al, C), np.repeat(be, C), ax, bx, ay, by))
        q_lo = (say + b * ex + a * ey) / b           # sy = ay, at y = 0
        q_hi = (sby + b * ex + a * ey) / b           # sy = by
        down = b > 0                                 # sy grows with x: ay gives the lower x
        lo = np.maximum(lo, _max_of_lines(
            np.concatenate([b / a, -a / b]),
            np.concatenate([(sax + a * ex - b * ey) / a, np.where(down, q_lo, q_hi)]), H))
        hi = np.minimum(hi, -_max_of_lines(
            np.concatenate([-b / a, a / b]),
            -np.concatenate([(sbx + a * ex - b * ey) / a, np.where(down, q_hi, q_lo)]), H))

    ok = np.isfinite(lo) & np.isfinite(hi)
    L = np.where(ok, np.ceil(lo - eps), 1.0).astype(np.int64)
    R = np.where(ok, np.floor(hi + eps), 0.0).astype(np.int64)
    return _largest_rect_rows(L, R)


def auto_crop_log_line(diag) -> str:
    """One log line for the auto-crop a stack_ser diag records ("" if off)."""
    if not isinstance(diag, dict):
        return ""
    box = diag.get("auto_crop")
    if box:
        return (f"Auto-crop: {box['full_w']}×{box['full_h']} → {box['w']}×{box['h']} "
                f"(from x={box['x']}, y={box['y']})")
    return str(diag.get("auto_crop_note") or "")


# ---------------------------------------------------------------------------
# Planetary derotation: undo the planet's own spin during the capture
# ---------------------------------------------------------------------------
# Saturn's outer A-ring radius over its equatorial radius. The disk auto-fit
# measures a ringed Saturn's rings; the globe is this much smaller.
_SATURN_RING_TO_GLOBE = 136775.0 / 60268.0


@dataclass
class DerotationPlan:
    """
    How each frame is turned back to one instant before it is stacked.

    ``cx, cy, r`` is the disk in the ALIGNED frame (ROI pixels, after the global
    shift). ``axis_pa_deg`` / ``axis_tilt`` follow the Set disk dialog's
    ellipse: its long axis lies along the equator (PA, clockwise from +x on
    screen), and its b/a is sin|sub-observer latitude| (0 = equator seen edge
    on). ``dlon_rad[i]`` is frame i's longitude turn back to the reference
    instant: a positive rate moves features along the ellipse's long axis
    toward +x at PA 0 (north up, east left, as Jupiter crosses the sky).
    """
    cx: float
    cy: float
    r: float
    axis_pa_deg: float
    axis_tilt: float
    dlon_rad: np.ndarray
    epoch_frame: int
    epoch_time: Optional[float]
    notes: list

    @property
    def pole_angle_rad(self) -> float:
        # derotate.py turns image coordinates by +angle into its axis-up frame;
        # the dialog draws its ellipse turned by +PA, so the two meet at -PA.
        return float(np.deg2rad(-float(self.axis_pa_deg)))

    @property
    def subobs_lat_rad(self) -> float:
        # The end of the axis that is UP at PA 0 leans toward the viewer
        # (derotate.py counts latitude downward, hence the minus).
        return -float(np.arcsin(np.clip(float(self.axis_tilt), 0.0, 1.0)))

    def precompute(self, h: int, w: int):
        return _build_lonlat_grids(int(h), int(w), self.cx, self.cy, self.r,
                                   self.pole_angle_rad, self.subobs_lat_rad)

    def apply(self, img: np.ndarray, i: int, precomp) -> np.ndarray:
        d = float(self.dlon_rad[int(i)])
        if abs(d) < 1e-9:
            return img
        return derotate_stack_lonshift(
            img, cx=self.cx, cy=self.cy, r=self.r, dlon_rad=d,
            pole_angle_rad=self.pole_angle_rad, subobs_lat_rad=self.subobs_lat_rad,
            precomp=precomp, keep_outside=True,
        )


def auto_derotation_disk(ref_img: np.ndarray, *, planet: str = ""):
    """
    Disk of the planet in a reference image, for derotation when the user has
    not set one: ``(cx, cy, r, axis_pa_deg, how)`` or None.

    The limb ellipse gives the centre and radius; its long axis is the equator
    on an oblate planet (Jupiter, Saturn), so the axis PA is taken from it only
    when the disk is measurably flattened. For Saturn the fit spans the rings,
    so the globe radius is the fitted one over the A-ring ratio.
    """
    try:
        from setiastro.saspro.planetprojection import _auto_fit_planet_ellipse
    except Exception:
        return None
    a = np.asarray(ref_img, dtype=np.float32)
    rgb = np.dstack([a, a, a]) if a.ndim == 2 else a[..., :3]
    try:
        fit = _auto_fit_planet_ellipse(rgb)
    except Exception:
        fit = None
    if fit is None:
        return None
    cx, cy, r, pa, ba = (float(v) for v in fit)
    how = "fitted to the reference"
    if "saturn" in str(planet).lower():
        r /= _SATURN_RING_TO_GLOBE
        how += ", globe = rings / %.2f" % _SATURN_RING_TO_GLOBE
        axis_pa = pa                        # the rings lie in the equator plane
    else:
        axis_pa = pa if ba < 0.97 else 0.0  # a round limb says nothing about the axis
    return cx, cy, r, axis_pa, how


def measure_spin_direction(
    src,
    analysis: AnalyzeResult,
    times: np.ndarray,
    *,
    rate_deg_per_min: float,
    cx: float,
    cy: float,
    r: float,
    user_pa: Optional[float] = None,
    roi=None,
    debayer: bool = True,
    to_rgb: bool = False,
    bayer_pattern: Optional[str] = None,
    per_group: int = 8,
):
    """
    Find the planet's spin axis and direction from the clip itself.

    The best frames of the first and of the last third of the capture are
    averaged (after the global alignment) into an early and a late image. The
    early image is derotated forward by the known rate over the time between
    them, for every candidate axis PA (0-360: the PA also carries the
    direction), and the PA whose result matches the late image best wins.
    With ``user_pa`` (Set disk) only PA and PA + 180 are tried: the axis is
    the user's, the direction is measured.

    Returns ``(pa_deg, ncc_without, ncc_with, drift_px)`` or None, where
    ``drift_px`` is the drift at the disk centre between the two images; the
    match scores are of fine detail on the inner disk.
    """
    if cv2 is None:
        return None
    n = int(analysis.frames_total)
    order = np.asarray(analysis.order, dtype=np.int64)
    failed = getattr(analysis, "align_failed", None)
    if failed is not None and np.asarray(failed).shape == (n,):
        order = order[~np.asarray(failed, dtype=bool)[order]]
    if order.size < 4:
        return None
    # The best frames of the first and last third of the capture: the time
    # spread is what makes the drift visible (the best frames overall can
    # all sit in one stretch of good seeing).
    lo, hi = np.quantile(times[order], [1.0 / 3.0, 2.0 / 3.0])
    early = [int(i) for i in order if times[i] <= lo][:per_group]
    late = [int(i) for i in order if times[i] >= hi][:per_group]
    if not early or not late:
        return None

    shape = analysis.ref_image.shape
    planet_c = (float(getattr(analysis, "ref_cx", cx)), float(getattr(analysis, "ref_cy", cy)))

    def _mean_of(frames):
        acc = None
        for i in frames:
            img = _get_frame(src, i, roi=roi, debayer=debayer, to_float01=True,
                             force_rgb=bool(to_rgb), bayer_pattern=bayer_pattern).astype(np.float32, copy=False)
            img = _conform_to_ref_shape(img, shape)
            img = _shift_image(img, float(analysis.dx[i]), float(analysis.dy[i]))
            ang = float(analysis.ang[i]) if getattr(analysis, "ang", None) is not None else 0.0
            if abs(ang) > 1e-6:
                img = _rotate_about(img, planet_c[0], planet_c[1], ang)
            m = _to_mono01(img).astype(np.float32, copy=False)
            acc = m.copy() if acc is None else acc + m
        return acc / float(len(frames)), float(np.mean(times[frames]))

    E, te = _mean_of(early)
    L, tl = _mean_of(late)
    rate = abs(float(rate_deg_per_min))
    dlon = float(np.deg2rad(rate * (te - tl) / 60.0))        # E forward to L's instant
    drift = abs(dlon) * float(r)

    # Work at a scale where the disk is ~120 px across its radius: plenty for
    # an axis, and the search stays quick on big ROIs.
    s = min(1.0, 120.0 / max(1.0, float(r)))
    if s < 1.0:
        E = cv2.resize(E, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        L = cv2.resize(L, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    scx, scy, sr = cx * s, cy * s, r * s
    h, w = E.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    core = ((xx - scx) ** 2 + (yy - scy) ** 2) < (0.85 * sr) ** 2
    if int(core.sum()) < 200:
        return None

    def _detail(m):
        return cv2.GaussianBlur(m, (0, 0), 0.8) - cv2.GaussianBlur(m, (0, 0), 4.0)

    dL = _detail(L)[core].astype(np.float64)
    dL -= dL.mean()
    nL = float(np.sqrt(np.sum(dL * dL))) + 1e-12

    def _ncc(img):
        d = _detail(img)[core].astype(np.float64)
        d -= d.mean()
        return float(np.sum(d * dL) / ((float(np.sqrt(np.sum(d * d))) + 1e-12) * nL))

    def _score(pa):
        plan = DerotationPlan(cx=scx, cy=scy, r=sr, axis_pa_deg=float(pa), axis_tilt=0.0,
                              dlon_rad=np.array([dlon]), epoch_frame=0, epoch_time=None, notes=[])
        return _ncc(plan.apply(E, 0, plan.precompute(h, w)))

    ncc0 = _ncc(E)
    if user_pa is not None:
        cands = [float(user_pa), float(user_pa) + 180.0]
        scores = [_score(p) for p in cands]
        k = int(np.argmax(scores))
        return cands[k] % 360.0, ncc0, scores[k], drift
    best_pa, best = 0.0, -2.0
    for step, span in ((15.0, None), (3.0, 15.0), (1.0, 3.0)):
        if span is None:
            grid = np.arange(0.0, 360.0, step)
        else:
            grid = np.arange(best_pa - span, best_pa + span + 1e-9, step)
        for pa in grid:
            sc = _score(pa)
            if sc > best:
                best, best_pa = sc, float(pa)
    return best_pa % 360.0, ncc0, best, drift


def plan_derotation(
    src,
    source_obj,
    analysis: AnalyzeResult,
    *,
    deg_per_min: float,
    center=None,
    radius: Optional[float] = None,
    axis_pa_deg: Optional[float] = None,
    axis_tilt: Optional[float] = None,
    center_planet: bool = False,
    fallback_fps: float = 0.0,
    planet: str = "",
    roi=None,
    debayer: bool = True,
    to_rgb: bool = False,
    bayer_pattern: Optional[str] = None,
) -> tuple[Optional[DerotationPlan], list]:
    """
    Build the DerotationPlan for one clip, reading frame times from ``src``
    (open). Returns ``(plan, notes)``; ``plan`` is None when derotation cannot
    or need not run, and ``notes`` says why (English log lines).

    ``center``/``radius``/``axis_*`` come from Set disk, in the REFERENCE
    image's coordinates; missing ones are fitted to the reference. With
    ``center_planet`` the stack puts the planet at the image centre, so the
    disk moves there too.

    The spin direction is measured from the clip (measure_spin_direction)
    whenever the features drift far enough to see: it sets the axis when Set
    disk did not, and always picks the direction (the rate's sign and the
    camera's orientation and mirroring all fold into it). Too little drift to
    measure means too little to matter; then the rate's own sign is used.
    """
    notes: list = []
    rate = float(deg_per_min or 0.0)
    if abs(rate) < 1e-12:
        return None, ["Derotation skipped: the rotation rate is 0. Pick the planet or enter a rate."]
    if str(getattr(analysis, "track_mode", "planetary")) != "planetary":
        return None, ["Derotation skipped: it works with Planetary tracking only."]

    from setiastro.saspro.planetary_metadata import frame_times
    times, how_t, absolute = frame_times(src, source_obj, fallback_fps=float(fallback_fps or 0.0))
    n = int(analysis.frames_total)
    if times is None or len(times) != n:
        return None, ["Derotation skipped: the clip has no frame times (no SER timestamps, no "
                      "video frame rate). Enter the capture frame rate under Planet rotation."]

    # The reference instant: the reference image is the best frame, or the
    # mean of the N best ("Best stack (N)").
    order = np.asarray(analysis.order, dtype=np.int64)
    n_ref = 1 if str(getattr(analysis, "ref_mode", "best_frame")) == "best_frame" else \
        max(1, int(getattr(analysis, "ref_count", 1) or 1))
    ref_frames = order[:min(n_ref, order.size)]
    t_ref = float(np.mean(times[ref_frames]))
    epoch_frame = int(ref_frames[int(np.argmin(np.abs(times[ref_frames] - t_ref)))])

    ref_img = np.asarray(analysis.ref_image)
    H, W = ref_img.shape[:2]
    how_d = "set by hand"
    user_pa = axis_pa_deg
    auto = None
    if center is None or radius is None or axis_pa_deg is None:
        auto = auto_derotation_disk(ref_img, planet=planet)
    if center is None:
        if auto is not None:
            cx, cy = auto[0], auto[1]
        elif float(getattr(analysis, "ref_cx", 0.0)) > 0.0:
            cx, cy = float(analysis.ref_cx), float(analysis.ref_cy)
        else:
            cx, cy = W * 0.5, H * 0.5
    else:
        cx, cy = float(center[0]), float(center[1])
    if radius is None:
        r = auto[2] if auto is not None else 0.45 * min(H, W)
        how_d = auto[4] if auto is not None else "a guess: no disk found in the reference; use Set disk…"
    else:
        r = float(radius)
    if axis_pa_deg is None:
        axis_pa_deg = auto[3] if auto is not None else 0.0
    tilt = 0.0 if axis_tilt is None else float(np.clip(float(axis_tilt), 0.0, 1.0))

    if center_planet and float(getattr(analysis, "ref_cx", 0.0)) > 0.0:
        cx += W * 0.5 - float(analysis.ref_cx)
        cy += H * 0.5 - float(analysis.ref_cy)
    r = max(4.0, float(r))

    notes.append(f"Derotation: {rate:+.5f}°/min, frame times from {how_t}; reference instant "
                 f"near frame {epoch_frame}.")

    # Which way do the features drift? Measured from the clip when it can be.
    meas = None
    try:
        meas = measure_spin_direction(src, analysis, times, rate_deg_per_min=rate, cx=cx, cy=cy, r=r,
                                      user_pa=user_pa, roi=roi, debayer=debayer, to_rgb=to_rgb,
                                      bayer_pattern=bayer_pattern)
    except Exception as e:
        notes.append(f"Spin direction not measured: {e}")
    if meas is not None and meas[3] >= 1.0 and meas[2] - meas[1] > 0.005:
        pa_m, ncc0, ncc1, drift = meas
        if user_pa is not None:
            axis_pa_deg = pa_m
            notes.append(f"Spin direction measured from the clip (axis as set by hand): match of the "
                         f"early and late frames {ncc0:.3f} -> {ncc1:.3f} over {drift:.1f} px of drift.")
        else:
            axis_pa_deg = pa_m
            how_d += "; axis measured from the clip"
            notes.append(f"Spin axis and direction measured from the clip: features drift toward PA "
                         f"{pa_m:.0f}°; match of the early and late frames {ncc0:.3f} -> {ncc1:.3f} over "
                         f"{drift:.1f} px of drift.")
            if drift < 6.0:
                # synthetic sphere: ~12° off at 3 px of drift, tens of degrees
                # with seeing; 1-8° from 8 px (2026-12-06)
                notes.append(f"With only {drift:.1f} px of drift the measured axis is rough. If you know "
                             f"the planet's axis, Set Disk… sets it by hand.")
        rate = abs(rate)
    elif meas is not None and meas[3] < 1.0:
        notes.append(f"Spin direction: {meas[3]:.1f} px of drift between the early and late frames, "
                     f"too little to measure (and to matter); using the axis below and the rate's sign.")
    elif meas is not None:
        notes.append(f"Spin direction: derotating did not improve the match of the early and late "
                     f"frames ({meas[1]:.3f} -> {meas[2]:.3f}); using the axis below and the rate's "
                     f"sign. Check the rate, or set the disk by hand.")
    else:
        notes.append("Spin direction not measured (too few good frames); using the axis below and "
                     "the rate's sign.")

    dlon = np.deg2rad(rate * (times - t_ref) / 60.0).astype(np.float64)
    plan = DerotationPlan(cx=float(cx), cy=float(cy), r=r,
                          axis_pa_deg=float(axis_pa_deg), axis_tilt=tilt, dlon_rad=dlon,
                          epoch_frame=epoch_frame, epoch_time=(t_ref if absolute else None),
                          notes=notes)
    notes.append(f"Derotation disk: centre ({cx:.1f}, {cy:.1f}), radius {r:.1f} px ({how_d}); "
                 f"axis PA {float(axis_pa_deg):.1f}°, tilt b/a {tilt:.2f}.")
    return plan, notes


def derotated_reference_mono(source_obj, analysis: AnalyzeResult, plan: Optional[DerotationPlan],
                             precomp, *, roi=None, debayer: bool = True, to_rgb: bool = False,
                             bayer_pattern: Optional[str] = None, planet_c=None) -> Optional[np.ndarray]:
    """
    A Best-N reference averaged again with each of its frames turned to the
    reference instant first (mono, for the local AP measurements); None for a
    one-frame reference or without a plan.

    The N best frames can lie anywhere in the capture, and Jupiter turns 0.6°
    of longitude a minute: frames three minutes apart differ by several px at
    the disk centre, which blurs the plain mean the frames are then warped to.
    Each frame gets the stack's own steps up to derotation: its measured
    shift, its field rotation about the planet, then the turn. The frames are
    plan_derotation's own reference frames, so their mean time is its instant.
    """
    if plan is None or str(getattr(analysis, "ref_mode", "")) != "best_stack":
        return None
    n_ref = int(getattr(analysis, "ref_count", 1) or 1)
    if n_ref <= 1 or analysis.dx is None or analysis.dy is None:
        return None
    frames = np.asarray(analysis.order, dtype=np.int64)[:n_ref].tolist()
    shape = analysis.ref_image.shape
    if planet_c is None:
        planet_c = (float(getattr(analysis, "ref_cx", shape[1] * 0.5)),
                    float(getattr(analysis, "ref_cy", shape[0] * 0.5)))
    ang = getattr(analysis, "ang", None)
    src, owns = _ensure_source(source_obj, cache_items=0, flat=getattr(analysis, "flat", None))
    acc = None
    try:
        for i in frames:
            img = _get_frame(src, int(i), roi=roi, debayer=debayer, to_float01=True,
                             force_rgb=bool(to_rgb), bayer_pattern=bayer_pattern).astype(np.float32, copy=False)
            img = _conform_to_ref_shape(img, shape)
            img = _shift_image(img, float(analysis.dx[int(i)]), float(analysis.dy[int(i)]))
            a = float(ang[int(i)]) if ang is not None else 0.0
            if abs(a) > 1e-6:
                img = _rotate_about(img, float(planet_c[0]), float(planet_c[1]), a)
            img = plan.apply(img, int(i), precomp)
            m = _to_mono01(img).astype(np.float32, copy=False)
            acc = m.copy() if acc is None else acc + m
    finally:
        if owns:
            try:
                src.close()
            except Exception:
                pass
    return None if acc is None else (acc / float(len(frames))).astype(np.float32, copy=False)


def derotation_kwargs(cfg) -> dict:
    """stack_ser / export_aligned_ser keyword arguments for a SERStackConfig's
    planet-rotation settings (the dialog and Batch Stack share this)."""
    return dict(
        derotate=bool(getattr(cfg, "derotate_enabled", False)),
        derotate_deg_per_min=float(getattr(cfg, "derotate_deg_per_min", 0.0) or 0.0),
        derotate_center=getattr(cfg, "derotate_center", None),
        derotate_radius=getattr(cfg, "derotate_radius", None),
        derotate_axis_pa_deg=getattr(cfg, "derotate_axis_pa_deg", None),
        derotate_axis_tilt=getattr(cfg, "derotate_axis_tilt", None),
        derotate_fps=float(getattr(cfg, "derotate_fps", 0.0) or 0.0),
        derotate_planet=str(getattr(cfg, "derotate_planet", "") or ""),
    )


@_restores_cv2_threads
def stack_ser(
    source: str | list[str] | PlanetaryFrameSource,
    *,
    roi=None,
    debayer: bool = True,
    keep_percent: float = 20.0,
    track_mode: str = "planetary",
    surface_anchor=None,
    to_rgb: bool = False,
    bayer_pattern: Optional[str] = None,
    analysis: AnalyzeResult | None = None,
    max_dim: int = 512,
    progress_cb=None,
    cache_items: int = 10,
    workers: int | None = None,
    chunk_size: int | None = None,
    drizzle_scale: float = 1.0,
    drizzle_pixfrac: float = 0.80,
    drizzle_kernel: str = "gaussian",
    drizzle_sigma: float = 0.0,
    keep_mask=None,
    planet_cx: float | None = None,
    planet_cy: float | None = None,
    center_planet: bool = False,
    auto_crop: bool = False,
    derotate: bool = False,
    derotate_deg_per_min: float = 0.0,
    derotate_center=None,
    derotate_radius: float | None = None,
    derotate_axis_pa_deg: float | None = None,
    derotate_axis_tilt: float | None = None,
    derotate_fps: float = 0.0,
    derotate_planet: str = "",
) -> tuple[np.ndarray, dict]:
    """
    Stack the kept frames of an analysed clip.

    Planet rotation (``derotate=True``, Planetary tracking): every frame is
    turned back to the reference image's instant on a sphere before the local
    AP warp; see plan_derotation for the disk and the frame times. The plan's
    log lines come back in ``diag["derotation_notes"]``.
    """
    pools: list = []
    try:
        return _stack_ser_impl(
            source,
            roi=roi,
            debayer=debayer,
            keep_percent=keep_percent,
            track_mode=track_mode,
            surface_anchor=surface_anchor,
            to_rgb=to_rgb,
            bayer_pattern=bayer_pattern,
            analysis=analysis,
            max_dim=max_dim,
            progress_cb=progress_cb,
            cache_items=cache_items,
            workers=workers,
            chunk_size=chunk_size,
            drizzle_scale=drizzle_scale,
            drizzle_pixfrac=drizzle_pixfrac,
            drizzle_kernel=drizzle_kernel,
            drizzle_sigma=drizzle_sigma,
            keep_mask=keep_mask,
            planet_cx=planet_cx,
            planet_cy=planet_cy,
            center_planet=center_planet,
            auto_crop=auto_crop,
            derotate=derotate,
            derotate_deg_per_min=derotate_deg_per_min,
            derotate_center=derotate_center,
            derotate_radius=derotate_radius,
            derotate_axis_pa_deg=derotate_axis_pa_deg,
            derotate_axis_tilt=derotate_axis_tilt,
            derotate_fps=derotate_fps,
            derotate_planet=derotate_planet,
            _pools=pools)
    finally:
        _close_pools(pools)


def _stack_ser_impl(
    source: str | list[str] | PlanetaryFrameSource,
    *,
    roi=None,
    debayer: bool = True,
    keep_percent: float = 20.0,
    track_mode: str = "planetary",
    surface_anchor=None,
    to_rgb: bool = False,
    bayer_pattern: Optional[str] = None,
    analysis: AnalyzeResult | None = None,
    max_dim: int = 512,
    progress_cb=None,
    cache_items: int = 10,
    workers: int | None = None,
    chunk_size: int | None = None,
    drizzle_scale: float = 1.0,
    drizzle_pixfrac: float = 0.80,
    drizzle_kernel: str = "gaussian",
    drizzle_sigma: float = 0.0,
    keep_mask=None,
    planet_cx: float | None = None,
    planet_cy: float | None = None,
    center_planet: bool = False,
    auto_crop: bool = False,
    derotate: bool = False,
    derotate_deg_per_min: float = 0.0,
    derotate_center=None,
    derotate_radius: float | None = None,
    derotate_axis_pa_deg: float | None = None,
    derotate_axis_tilt: float | None = None,
    derotate_fps: float = 0.0,
    derotate_planet: str = "",
    _pools: list,
) -> tuple[np.ndarray, dict]:
    source_obj = source

    # ---- Worker count ----
    if workers is None:
        cpu = os.cpu_count() or 4
        workers = max(1, min(cpu, 48))

    if cv2 is not None:
        try:
            cv2.setNumThreads(1)
        except Exception:
            pass

    # ---- Validate analysis ----
    if analysis is None or analysis.ref_image is None or analysis.ap_centers is None:
        raise ValueError("stack_ser expects analysis with ref_image + ap_centers (run Analyze first).")

    if getattr(analysis, "ang", None) is None:
        analysis.ang = np.zeros((int(analysis.frames_total),), dtype=np.float32)

    ref_img = analysis.ref_image.astype(np.float32, copy=False)
    flat = getattr(analysis, "flat", None)

    if planet_cx is None:
        planet_cx = float(getattr(analysis, "ref_cx", ref_img.shape[1] * 0.5))
    if planet_cy is None:
        planet_cy = float(getattr(analysis, "ref_cy", ref_img.shape[0] * 0.5))

    drizzle_scale = float(drizzle_scale)
    drizzle_on = drizzle_scale > 1.0001
    drizzle_pixfrac = float(drizzle_pixfrac)
    # Always gaussian — only kernel that avoids grid artifacts
    drizzle_kernel = "gaussian"
    drizzle_sigma = float(drizzle_sigma)

    # ---- Open once to get meta + first frame shape ----
    src0, owns0 = _ensure_source(source_obj, cache_items=cache_items, flat=flat)
    try:
        n = int(src0.meta.frames)
        keep_percent = max(0.1, min(100.0, float(keep_percent)))
        k = max(1, int(round(n * (keep_percent / 100.0))))

        order = np.asarray(analysis.order, np.int32)
        keep_idx = order[:k].astype(np.int32, copy=False)

        if keep_mask is not None:
            km = np.asarray(keep_mask, dtype=bool)
            if km.ndim != 1 or km.shape[0] != n:
                raise ValueError(f"keep_mask must be 1D bool of length {n}, got shape {km.shape}")
            keep_idx = keep_idx[km[keep_idx]]
            if keep_idx.size == 0:
                raise ValueError("keep_mask rejected all frames in the Keep% set.")
        _failed = getattr(analysis, "align_failed", None)
        if _failed is not None and np.asarray(_failed).shape == (n,):
            keep_idx = keep_idx[~np.asarray(_failed, dtype=bool)[keep_idx]]
            if keep_idx.size == 0:
                raise ValueError("Alignment failed on every frame in the Keep% set.")
        # ── Quality weights ───────────────────────────────────────────────
        # analysis.quality already has the half-pedestal subtraction applied
        # in analyze_ser, so we use it directly as weights.
        # Build a per-frame-index lookup so _warp_chunk can pass the weight
        # back without any shared state.
        _q_all = analysis.quality.astype(np.float32, copy=False)
        _weight_for: dict[int, float] = {
            int(idx): max(float(_q_all[int(idx)]), 1e-6)
            for idx in keep_idx
        }

        ref_img = analysis.ref_image.astype(np.float32, copy=False)
        ref_m = _to_mono01(ref_img).astype(np.float32, copy=False)
        ap_centers_all = np.asarray(analysis.ap_centers, np.int32)
        ap_size = int(getattr(analysis, "ap_size", 64) or 64)
        use_multiscale = bool(getattr(analysis, "ap_multiscale", False))
        first = _get_frame(
            src0, int(keep_idx[0]),
            roi=roi, debayer=debayer, to_float01=True,
            force_rgb=bool(to_rgb),
            bayer_pattern=bayer_pattern
        )
        acc_shape = first.shape

        # Planet rotation: the plan reads the frame times while the source is open.
        derot_plan: Optional[DerotationPlan] = None
        derot_notes: list = []
        if derotate:
            try:
                derot_plan, derot_notes = plan_derotation(
                    src0, source_obj, analysis,
                    deg_per_min=derotate_deg_per_min,
                    center=derotate_center, radius=derotate_radius,
                    axis_pa_deg=derotate_axis_pa_deg, axis_tilt=derotate_axis_tilt,
                    center_planet=center_planet, fallback_fps=derotate_fps,
                    planet=derotate_planet,
                    roi=roi, debayer=debayer, to_rgb=bool(to_rgb), bayer_pattern=bayer_pattern,
                )
            except Exception as e:
                derot_plan, derot_notes = None, [f"Derotation skipped: {e}"]
            if derot_plan is not None:
                turn = np.rad2deg(np.abs(derot_plan.dlon_rad[keep_idx]))
                derot_notes.append(
                    f"Derotation over the {int(keep_idx.size)} kept frames: up to {float(turn.max()):.2f}° "
                    f"of longitude, {float(turn.max()) * np.pi / 180.0 * derot_plan.r:.1f} px at the "
                    f"disk centre.")

        # Capture metadata (times, observer, target) for the result's header
        # and WinJUPOS name, read while the source is open. Derotation turns
        # every frame to the reference instant, so that is the stack's epoch.
        try:
            from setiastro.saspro.planetary_metadata import collect_observation
            observation = collect_observation(
                src0, source_obj, keep_idx,
                weights=_weight_for,
                epoch_frame=(derot_plan.epoch_frame if derot_plan is not None else None),
                epoch_time=(derot_plan.epoch_time if derot_plan is not None else None),
            )
        except Exception as e:
            observation = {"notes": [f"Capture metadata unavailable: {e}"]}
    finally:
        if owns0:
            try:
                src0.close()
            except Exception:
                pass

    total_ct = int(len(keep_idx))

    # ---- Worker processes for the warp (see _FramePool) ----
    _sH, _sW = int(acc_shape[0]), int(acc_shape[1])
    _sC = int(acc_shape[2]) if len(acc_shape) == 3 else 1
    _per_worker = _sH * _sW * _sC * 4 * 16
    if drizzle_on:
        _per_worker += 2 * int(round(_sH * drizzle_scale)) * int(round(_sW * drizzle_scale)) * _sC * 4
    pool = _FramePool(source_obj, threads=workers, frames=total_ct, frame_px=_sH * _sW,
                      per_worker_bytes=_per_worker)
    _pools.append(pool)
    workers = pool.workers

    # ---- Chunking ----
    idx_list = keep_idx.tolist()
    if chunk_size is None:
        # About two runs per worker, so every worker has work even when few
        # frames are kept (a floor of 8 frames per run left most of the pool
        # idle below ~150 kept frames). At most 2 x workers runs, which also
        # bounds how many drizzle canvases come back.
        chunk_size = max(1, int(np.ceil(len(idx_list) / float(workers * 2))))
    chunks: list[list[int]] = [idx_list[i:i + chunk_size] for i in range(0, len(idx_list), chunk_size)]

    if progress_cb:
        progress_cb(0, total_ct, "Stack")

    # ---- Drizzle setup ----
    if drizzle_on:
        from setiastro.saspro.legacy.numba_utils import (
            finalize_drizzle_2d,
            finalize_drizzle_3d,
        )

        kernel_code = 2  # always gaussian

        if drizzle_sigma <= 1e-9:
            drizzle_sigma_eff = max(1e-3, float(drizzle_pixfrac) * 0.5)
        else:
            drizzle_sigma_eff = float(drizzle_sigma)

        H, W = int(acc_shape[0]), int(acc_shape[1])
        outH = int(round(H * drizzle_scale))
        outW = int(round(W * drizzle_scale))

        # The stack's drizzle buffers: each job deposits into its own, added in here in order
        if len(acc_shape) == 2:
            dbuf_total = np.zeros((outH, outW), dtype=np.float32)
            cbuf_total = np.zeros((outH, outW), dtype=np.float32)
        else:
            dbuf_total = np.zeros((outH, outW, acc_shape[2]), dtype=np.float32)
            cbuf_total = np.zeros((outH, outW, acc_shape[2]), dtype=np.float32)

        # Scratch tile side for the deposit kernel (each job allocates one and
        # reuses it for every frame). Gaussian r = ceil(3 * sigma_out),
        # sigma_out = sigma_eff * drizzle_scale
        _sigma_out_est = max(drizzle_sigma_eff * drizzle_scale, 1e-6)
        _r_est = int(np.ceil(3.0 * _sigma_out_est)) + 2  # +2 safety margin
        _tile_side = max(16, 2 * _r_est + 1)
    # Surface rotation center for field rotation correction
    _surface_rot_cx: float | None = None
    _surface_rot_cy: float | None = None
    sa = getattr(analysis, "surface_anchor_rot_cx", None)
    if sa is not None:
        _surface_rot_cx = float(sa)
        _surface_rot_cy = float(getattr(analysis, "surface_anchor_rot_cy", ref_img.shape[0] * 0.5))

    # ---- Auto-crop: the area every kept frame covers ----
    # Each frame's shift, rotation and dispersion are known up front, which
    # gives a first rectangle. The local AP warp moves the edges a little
    # more; _warp_chunk measures that per frame along this rectangle's sides
    # (_crop_edges), and the final rectangle allows for it.
    _crop_H, _crop_W = int(ref_img.shape[0]), int(ref_img.shape[1])
    _crop_edges: dict[int, tuple[float, float, float, float]] = {}
    _crop_pre = None
    if auto_crop:
        if track_mode == "planetary":
            _crop_rc = (float(planet_cx), float(planet_cy))
        elif _surface_rot_cx is not None:
            _crop_rc = (float(_surface_rot_cx), float(_surface_rot_cy))
        else:
            _crop_rc = (_crop_W * 0.5, _crop_H * 0.5)
        _kk = keep_idx.astype(np.int64)
        _crop_g = (
            np.zeros(_kk.size) if analysis.dx is None else np.asarray(analysis.dx, np.float64)[_kk],
            np.zeros(_kk.size) if analysis.dy is None else np.asarray(analysis.dy, np.float64)[_kk],
            np.asarray(analysis.ang, np.float64)[_kk],
        )
        _dd = getattr(analysis, "disp_dx", None)
        _de = getattr(analysis, "disp_dy", None)
        if _dd is not None and _de is not None and len(acc_shape) == 3 and acc_shape[2] >= 3:
            _crop_disp = (np.asarray(_dd, np.float64)[_kk], np.asarray(_de, np.float64)[_kk])
        else:
            _crop_disp = (None, None)
        _crop_pre = _auto_crop_rect(_crop_H, _crop_W, *_crop_g, *_crop_rc,
                                    disp_dx=_crop_disp[0], disp_dy=_crop_disp[1])

    # Derotation's longitude/latitude grids depend only on the frame size: once.
    derot_pre = derot_plan.precompute(ref_img.shape[0], ref_img.shape[1]) if derot_plan is not None else None

    # A Best-N reference is the mean of frames from different instants: turn
    # them to the reference instant too before the frames are warped to it.
    if derot_plan is not None:
        try:
            ref_rot = derotated_reference_mono(
                source_obj, analysis, derot_plan, derot_pre, roi=roi, debayer=debayer,
                to_rgb=bool(to_rgb), bayer_pattern=bayer_pattern, planet_c=(planet_cx, planet_cy))
            if ref_rot is not None:
                ref_m = ref_rot
                derot_notes.append(f"Reference: its {int(analysis.ref_count)} best frames averaged again, "
                                   f"each turned to the reference instant first.")
        except Exception as e:
            derot_notes.append(f"Reference not re-averaged with derotation: {e}")

    # ---- Warp + add, in worker processes or threads (_job_warp_stack) ----
    # Drizzle: the global shift is applied in whole pixels only and its
    # sub-pixel part (frac) goes into the drop position, so each frame's real
    # sampling phase is kept instead of being interpolated away. The local AP
    # field then corrects only what is left beyond that frac. Without drizzle
    # the full shift is resampled and frac is unused.
    # Each run of frames is added into its own partial sums. Without drizzle
    # the parts are added here in a fixed order, so a stack is the same run to
    # run. A drizzle part is the whole output canvas (hundreds of MB for big
    # frames at 2-3x), so each is added as it arrives instead of being held.
    stack_ctx = {
        "source": source_obj, "flat": flat, "roi": roi, "debayer": debayer,
        "to_rgb": bool(to_rgb), "bpat": bayer_pattern, "ref_shape": tuple(ref_img.shape),
        "gdx": analysis.dx, "gdy": analysis.dy, "ang": analysis.ang,
        "drizzle_on": drizzle_on, "track_mode": track_mode,
        "planet_cx": planet_cx, "planet_cy": planet_cy,
        "surf_rot_cx": _surface_rot_cx, "surf_rot_cy": _surface_rot_cy,
        "derot_plan": derot_plan, "_derot_pre": derot_pre,
        "disp_dx": getattr(analysis, "disp_dx", None), "disp_dy": getattr(analysis, "disp_dy", None),
        "ap_centers": ap_centers_all, "ref_m": ref_m, "use_multiscale": use_multiscale,
        "ap_size": ap_size, "max_dim": max_dim, "crop_pre": _crop_pre,
        "weights": _weight_for, "acc_shape": tuple(acc_shape),
    }
    if drizzle_on:
        stack_ctx.update(
            drizzle_shape=tuple(dbuf_total.shape), tile_side=int(_tile_side),
            drizzle_scale=drizzle_scale, drizzle_pixfrac=drizzle_pixfrac,
            kernel_code=kernel_code, drizzle_sigma_eff=drizzle_sigma_eff)
        total_a, total_b = dbuf_total, cbuf_total
        stack_phase = "Drizzle"
    else:
        total_a = np.zeros(acc_shape, dtype=np.float32)
        total_b = np.zeros(tuple(acc_shape[:2]), dtype=np.float32)
        stack_phase = "Warp"

    tasks = [(k, c) for k, c in enumerate(chunk for chunk in chunks if chunk)]
    pending: dict = {}
    next_k = 0
    done_frames = 0

    def _stack_done(res):
        nonlocal next_k, done_frames
        k, part_a, part_b, edges = res
        _crop_edges.update(edges)
        if drizzle_on:
            np.add(total_a, part_a, out=total_a)
            np.add(total_b, part_b, out=total_b)
            del part_a, part_b
        else:
            pending[int(k)] = (part_a, part_b)
        while next_k in pending:
            pa_, pb_ = pending.pop(next_k)
            np.add(total_a, pa_, out=total_a)
            np.add(total_b, pb_, out=total_b)
            next_k += 1
        done_frames += len(tasks[int(k)][1])
        if progress_cb:
            progress_cb(done_frames, total_ct, stack_phase)

    if progress_cb and drizzle_on:
        progress_cb(0, total_ct, stack_phase)
    pool.run(_job_warp_stack, stack_ctx, tasks, _stack_done)

    if drizzle_on:
        if len(acc_shape) == 2:
            out = np.zeros((outH, outW), dtype=np.float32)
            finalize_drizzle_2d(dbuf_total, cbuf_total, out)
        else:
            out = np.zeros((outH, outW, acc_shape[2]), dtype=np.float32)
            finalize_drizzle_3d(dbuf_total, cbuf_total, out)

        out = np.clip(out, 0.0, 1.0).astype(np.float32, copy=False)

    else:
        # Each pixel is divided by the weight of the frames that cover it
        # (_Coverage); a pixel no frame covers stays 0.0, black.
        acc_total, wpix_total = total_a, total_b
        den = wpix_total if len(acc_shape) == 2 else wpix_total[..., None]
        out = np.divide(acc_total, den, out=np.zeros_like(acc_total), where=den > 1e-12)
        out = np.clip(out, 0.0, 1.0).astype(np.float32, copy=False)

    # ---- Auto-crop ----
    auto_crop_box = None
    auto_crop_note = ""
    if auto_crop:
        rect = None
        if _crop_pre is not None:
            _edges = np.array([_crop_edges.get(int(i), (0.0, 0.0, 0.0, 0.0)) for i in keep_idx],
                              dtype=np.float64)
            rect = _auto_crop_rect(_crop_H, _crop_W, *_crop_g, *_crop_rc,
                                   disp_dx=_crop_disp[0], disp_dy=_crop_disp[1], margins=_edges)
        if rect is not None and drizzle_on:
            # Input column x drops at (x + t) * scale, |t| <= the sub-pixel
            # part of its shift, and the drop reaches r output pixels: keep
            # only output pixels no fill-border column reaches.
            t = 0.5
            r = int(np.ceil(3.0 * max(drizzle_sigma_eff * drizzle_scale, 1e-6)))
            s = float(drizzle_scale)
            x0, y0, x1, y1 = rect
            rect = (
                0 if x0 == 0 else int(np.floor((x0 - 1 + t) * s + r)) + 1,
                0 if y0 == 0 else int(np.floor((y0 - 1 + t) * s + r)) + 1,
                outW if x1 == _crop_W else min(outW, int(np.floor((x1 - t) * s - r))),
                outH if y1 == _crop_H else min(outH, int(np.floor((y1 - t) * s - r))),
            )
        full_h, full_w = int(out.shape[0]), int(out.shape[1])
        if rect is None or rect[2] - rect[0] < 16 or rect[3] - rect[1] < 16:
            auto_crop_note = "Auto-crop skipped: the kept frames have too little area in common."
        else:
            x0, y0, x1, y1 = (int(v) for v in rect)
            out = np.ascontiguousarray(out[y0:y1, x0:x1])
            auto_crop_box = {"x": x0, "y": y0, "w": x1 - x0, "h": y1 - y0,
                             "full_w": full_w, "full_h": full_h}

    diag = {
        "frames_total": int(n),
        "frames_kept": int(len(keep_idx)),
        "roi_used": roi,
        "track_mode": track_mode,
        "local_warp": True,  # always on
        "use_multiscale": use_multiscale,
        "workers": int(workers),
        "chunk_size": int(chunk_size),
        "drizzle_scale": float(drizzle_scale),
        "drizzle_pixfrac": float(drizzle_pixfrac),
        "drizzle_kernel": str(drizzle_kernel),
        "drizzle_sigma": float(drizzle_sigma),
        "observation": observation,
        "auto_crop": auto_crop_box,
        "auto_crop_note": auto_crop_note,
        "derotated": derot_plan is not None,
        "derotation_notes": list(derot_notes),
    }
    return out, diag

def _warp_frame(c: dict, src, i: int, derot_pre, _crop_edges: dict):
    """One kept frame, aligned to the reference for the stack.

    Returns (warped, frac_dx, frac_dy, valid). With Auto-crop on, the local
    warp's inward reach along the first crop rectangle goes into _crop_edges.
    """
    roi = c["roi"]
    debayer = c["debayer"]
    to_rgb = c["to_rgb"]
    bayer_pattern = c["bpat"]
    ref_shape = c["ref_shape"]
    drizzle_on = c["drizzle_on"]
    track_mode = c["track_mode"]
    planet_cx = c["planet_cx"]
    planet_cy = c["planet_cy"]
    _surface_rot_cx = c["surf_rot_cx"]
    _surface_rot_cy = c["surf_rot_cy"]
    derot_plan = c["derot_plan"]
    ap_centers_all = c["ap_centers"]
    ref_m = c["ref_m"]
    use_multiscale = c["use_multiscale"]
    ap_size = c["ap_size"]
    max_dim = c["max_dim"]
    _crop_pre = c["crop_pre"]

    img = _get_frame(
        src, int(i), roi=roi, debayer=debayer,
        to_float01=True, force_rgb=bool(to_rgb),
        bayer_pattern=bayer_pattern
    ).astype(np.float32, copy=False)
    img = _conform_to_ref_shape(img, ref_shape)
    cov = _Coverage(img.shape[0], img.shape[1])

    gdx = float(c["gdx"][int(i)]) if c["gdx"] is not None else 0.0
    gdy = float(c["gdy"][int(i)]) if c["gdy"] is not None else 0.0

    # Global translation first (whole pixels when drizzling: see stack_ser)
    if drizzle_on:
        idx_ = float(round(gdx))
        idy_ = float(round(gdy))
        frac_dx = gdx - idx_
        frac_dy = gdy - idy_
        warped_g = _shift_image(img, idx_, idy_)
        cov.shift(idx_, idy_)
    else:
        frac_dx = frac_dy = 0.0
        warped_g = _shift_image(img, gdx, gdy)
        cov.shift(gdx, gdy)
    # Field rotation correction (about centroid for planetary,
    # surface anchor center for surface)
    ang_i = float(c["ang"][int(i)]) if c["ang"] is not None else 0.0

    if abs(ang_i) > 1e-6:
        if track_mode == "planetary":
            rot_cx = float(planet_cx)
            rot_cy = float(planet_cy)
        else:
            rot_cx = float(ref_shape[1] * 0.5)
            rot_cy = float(ref_shape[0] * 0.5)
            # try to use surface anchor center
            if _surface_rot_cx is not None:
                rot_cx = _surface_rot_cx
                rot_cy = _surface_rot_cy
        warped_g = _rotate_about(warped_g, rot_cx, rot_cy, ang_i)
        cov.rotate(rot_cx, rot_cy, ang_i)
    # Planet rotation: turn the frame back to the reference instant
    # (before the local warp, which then sees only seeing). When
    # drizzling the frame is still frac off; at most 0.5 px of
    # centre error moves the turn by ~dlon * 0.5 px: nothing.
    if derot_plan is not None:
        warped_g = derot_plan.apply(warped_g, int(i), derot_pre)
        cov.derotate(derot_plan, int(i), derot_pre)

    # ── Atmospheric dispersion correction ─────────────────────
    # Apply per-channel (R/G/B) prismatic shift so all channels
    # are aligned to the G-channel centroid before the local warp.
    _disp_dx = c["disp_dx"]
    _disp_dy = c["disp_dy"]
    if (_disp_dx is not None
            and warped_g.ndim == 3
            and warped_g.shape[2] >= 3):
        cdx = _disp_dx[int(i)]   # shape (3,)
        cdy = _disp_dy[int(i)]
        # Only correct R and B; G is the reference (shift = 0)
        corrected = warped_g.copy()
        for c_idx in (0, 2):
            if abs(cdx[c_idx]) > 1e-6 or abs(cdy[c_idx]) > 1e-6:
                corrected[:, :, c_idx] = _shift_image(
                    warped_g[:, :, c_idx],
                    float(cdx[c_idx]),
                    float(cdy[c_idx]),
                )
        warped_g = corrected
        cov.disperse(cdx, cdy)

    # ---- Local AP warp — always, for both planetary and surface ----
    # After global translation (and derotation if planetary), compute
    # per-AP residual shifts and build a dense displacement field.
    # This corrects differential seeing across the disc/surface.
    if cv2 is not None and ap_centers_all is not None and len(ap_centers_all) > 0:
        cur_m_g = _to_mono01(warped_g).astype(np.float32, copy=False)
        if drizzle_on and (frac_dx or frac_dy):
            # Measure the local residuals on a copy moved by the frac
            # (measuring only): the field must hold seeing alone, the
            # drop position adds the frac.
            cur_m_g = _shift_image(cur_m_g, frac_dx, frac_dy)

        if use_multiscale:
            # Compute per-AP shifts at multiple scales and combine
            s2, s1, s05 = _scaled_ap_sizes(ap_size)

            def _per_ap_one_scale(s_ap: int):
                rdx, rdy, resp = _ap_phase_shifts_per_ap(
                    ref_m, cur_m_g,
                    ap_centers=ap_centers_all,
                    ap_size=s_ap,
                    max_dim=max_dim,
                )
                return rdx, rdy, np.clip(resp.astype(np.float32, copy=False), 0.0, 1.0)

            rdx2, rdy2, cf2 = _per_ap_one_scale(s2)
            rdx1, rdy1, cf1 = _per_ap_one_scale(s1)
            rdx0, rdy0, cf0 = _per_ap_one_scale(s05)

            # Weighted combination per AP
            w2 = np.maximum(cf2, 1e-3) * 1.25
            w1 = np.maximum(cf1, 1e-3) * 1.00
            w0 = np.maximum(cf0, 1e-3) * 0.85
            wsum = w2 + w1 + w0

            ap_rdx = (w2 * rdx2 + w1 * rdx1 + w0 * rdx0) / wsum
            ap_rdy = (w2 * rdy2 + w1 * rdy1 + w0 * rdy0) / wsum
            ap_cf  = np.clip((w2 * cf2 + w1 * cf1 + w0 * cf0) / wsum, 0.0, 1.0)
        else:
            ap_rdx, ap_rdy, ap_resp = _ap_phase_shifts_per_ap(
                ref_m, cur_m_g,
                ap_centers=ap_centers_all,
                ap_size=ap_size,
                max_dim=max_dim,
            )
            ap_cf = np.clip(ap_resp.astype(np.float32, copy=False), 0.0, 1.0)

        keep = _reject_ap_outliers(ap_rdx, ap_rdy, ap_cf, z=3.5)
        if np.any(keep):
            dx_field, dy_field = _dense_field_from_ap_shifts(
                warped_g.shape[0], warped_g.shape[1],
                ap_centers_all[keep], ap_rdx[keep], ap_rdy[keep], ap_cf[keep],
                grid=32, power=2.0, conf_floor=0.15,
                radius=float(ap_size) * 3.0,
            )
            maps = _dense_field_maps(dx_field, dy_field)
            warped = _warp_by_dense_field(warped_g, dx_field, dy_field, maps=maps)
            cov.remap(*maps)
            if _crop_pre is not None:
                # How far inward each side samples (left, right, top, bottom)
                ex0, ey0, ex1, ey1 = _crop_pre
                _crop_edges[int(i)] = (
                    max(0.0, float(dx_field[ey0:ey1, ex0].max())),
                    max(0.0, -float(dx_field[ey0:ey1, ex1 - 1].min())),
                    max(0.0, float(dy_field[ey0, ex0:ex1].max())),
                    max(0.0, -float(dy_field[ey1 - 1, ex0:ex1].min())),
                )
        else:
            warped = warped_g
    else:
        warped = warped_g

    valid = cov.valid()
    if track_mode == "off":
        nz = _nonzero_mask(img)
        if nz is not None:
            valid = nz if valid is None else (valid & nz)
    return warped, float(frac_dx), float(frac_dy), valid


def _job_warp_stack(ctx, task):
    """Stack job: warps a run of kept frames and adds them into partial sums.

    task = (k, frame indices). Returns (k, sums, crop edges) where sums is
    (acc, wpix) without drizzle and (drizzle, coverage) with it. Without
    drizzle the caller adds the parts in k order, so a stack is the same run
    to run; drizzle parts are added as they arrive (see _stack_ser_impl).
    """
    k, chunk = task
    c = _job_ctx(ctx)
    derot_pre = c.get("_derot_pre")
    if derot_pre is None and c["derot_plan"] is not None:
        derot_pre = c["derot_plan"].precompute(int(c["ref_shape"][0]), int(c["ref_shape"][1]))
        c["_derot_pre"] = derot_pre
    weights = c["weights"]
    edges: dict = {}
    if c["drizzle_on"]:
        from setiastro.saspro.legacy.numba_utils import (
            drizzle_deposit_kernel_mono_fast,
            drizzle_deposit_kernel_color_fast,
        )
        dshape = tuple(c["drizzle_shape"])
        sum_a = np.zeros(dshape, dtype=np.float32)
        sum_b = np.zeros(dshape, dtype=np.float32)
        scratch = np.zeros((c["tile_side"], c["tile_side"]), dtype=np.float32)
    else:
        sum_a = np.zeros(tuple(c["acc_shape"]), dtype=np.float32)
        sum_b = np.zeros(tuple(c["acc_shape"][:2]), dtype=np.float32)

    src, owns = _ensure_source(c["source"], cache_items=0, flat=c["flat"])
    try:
        for i in chunk:
            warped, frac_dx, frac_dy, valid = _warp_frame(c, src, int(i), derot_pre, edges)
            if c["drizzle_on"]:
                w = weights.get(int(i), 1.0)
                if valid is not None:
                    # 0.0 = no data: the deposit skips it, so the
                    # uncovered edge gets no drops and stays black
                    warped = np.where(valid if warped.ndim == 2 else valid[..., None],
                                      warped, np.float32(0.0))

                T_frame = np.zeros((2, 3), dtype=np.float32)
                T_frame[0, 0] = 1.0
                T_frame[1, 1] = 1.0
                T_frame[0, 2] = frac_dx
                T_frame[1, 2] = frac_dy

                if warped.ndim == 2:
                    drizzle_deposit_kernel_mono_fast(
                        warped, T_frame, sum_a, sum_b,
                        drizzle_factor=c["drizzle_scale"],
                        drop_shrink=c["drizzle_pixfrac"],
                        frame_weight=w,
                        kernel_code=c["kernel_code"],
                        gaussian_sigma_or_radius=c["drizzle_sigma_eff"],
                        scratch=scratch,
                    )
                else:
                    drizzle_deposit_kernel_color_fast(
                        warped, T_frame, sum_a, sum_b,
                        drizzle_factor=c["drizzle_scale"],
                        drop_shrink=c["drizzle_pixfrac"],
                        frame_weight=w,
                        kernel_code=c["kernel_code"],
                        gaussian_sigma_or_radius=c["drizzle_sigma_eff"],
                        scratch=scratch,
                    )
            else:
                # Quality-weighted sum; each pixel is later divided by the
                # weight of the frames that cover it (_Coverage).
                w = float(weights.get(int(i), 1.0))
                if valid is None:
                    sum_a += warped * w
                    sum_b += w
                else:
                    wv = valid.astype(np.float32) * np.float32(w)
                    sum_a += warped * (wv if warped.ndim == 2 else wv[..., None])
                    sum_b += wv
    finally:
        if owns:
            try:
                src.close()
            except Exception:
                pass
    return k, sum_a, sum_b, edges


def _build_reference(
    src: PlanetaryFrameSource,
    *,
    order: np.ndarray,
    roi,
    debayer: bool,
    to_rgb: bool,
    ref_mode: str,
    ref_count: int,
    bayer_pattern=None,
    align=None,
) -> np.ndarray:
    """
    ref_mode:
      - "best_frame": return best single frame
      - "best_stack": return mean of best ref_count frames, each first aligned
        to the best one by ``align(frame, best) -> frame`` when given
        (Planetary tracking). Without it they are averaged as they are, which
        only suits a clip that is already aligned (Tracking Off); until
        2026-12-06 a planetary Best-N reference was such an unaligned mean.
    """
    best_idx = int(order[0])
    f0 = _get_frame(src, best_idx, roi=roi, debayer=debayer, to_float01=True, force_rgb=bool(to_rgb), bayer_pattern=bayer_pattern)
    if ref_mode != "best_stack" or ref_count <= 1:
        return f0.astype(np.float32, copy=False)

    k = int(max(2, min(ref_count, len(order))))
    acc = np.zeros_like(f0, dtype=np.float32)
    for j in range(k):
        idx = int(order[j])
        fr = _get_frame(src, idx, roi=roi, debayer=debayer, to_float01=True, force_rgb=bool(to_rgb), bayer_pattern=bayer_pattern)
        fr = _conform_to_ref_shape(fr, f0.shape)
        if align is not None and j > 0:
            fr = align(fr, f0)
        acc += fr.astype(np.float32, copy=False)
    ref = acc / float(k)
    return np.clip(ref, 0.0, 1.0).astype(np.float32, copy=False)


def _load_flat_from_cfg(cfg, source_obj, *, debayer, to_rgb, bayer_pattern,
                        log_cb=None, progress_cb=None):
    """
    Returns a normalised flat (np.ndarray) if cfg has flat calibration
    enabled AND a valid flat_path, else None.

    Reads the following optional attrs off cfg (all via getattr so old cfgs
    still work):
        flat_enabled : bool
        flat_path    : str
        flat_stack_method : "median" | "mean"  (SER video flats only)
    """
    if not bool(getattr(cfg, "flat_enabled", False)):
        return None
    flat_path = getattr(cfg, "flat_path", None)
    if not flat_path:
        return None

    #sasprobe the source at full frame so the flat matches what get_frame
    # (roi=None) will return in this run.  flat=None here on purpose — we're
    # loading the flat, not applying one.
    src_p, owns_p = _ensure_source(source_obj, cache_items=1, flat=None)
    try:
        first = _get_frame(
            src_p, 0, roi=None, debayer=bool(debayer),
            to_float01=True, force_rgb=bool(to_rgb),
            bayer_pattern=bayer_pattern,
        )
        frame_shape = tuple(first.shape)
    finally:
        if owns_p:
            try:
                src_p.close()
            except Exception:
                pass

    method = str(getattr(cfg, "flat_stack_method", "median")).lower() or "median"

    if log_cb:
        log_cb(f"Flat: loading {os.path.basename(str(flat_path))} "
               f"(method={method}, target={frame_shape})")
    return _load_flat_for_run(
        str(flat_path),
        frame_shape=frame_shape,
        debayer=bool(debayer),
        force_rgb=bool(to_rgb),
        bayer_pattern=bayer_pattern,
        ser_stack_method=method,
        progress_cb=progress_cb,
        log_cb=log_cb,
    )


def _cfg_get_source(cfg) -> Any:
    """
    Back-compat: prefer cfg.source (new), else cfg.ser_path (old).
    cfg.source may be:
      - path string (ser/avi/mp4/etc)
      - list of image paths
      - PlanetaryFrameSource
    """
    src = getattr(cfg, "source", None)
    if src is not None and src != "":
        return src
    return getattr(cfg, "ser_path", None)


def _quality_score(m: np.ndarray) -> float:
    """
    Quality metric for a single downsampled mono frame (float32, 0..1).
 
    Two components, both computed only over pixels with signal > 0.05
    (excludes black background around the planetary disc / empty sky):
 
    1. Sharpness  — variance of the Laplacian within the signal mask.
                    Variance punishes frames where sharpness is spatially
                    inconsistent (e.g. half the disc in focus, half not),
                    unlike mean-abs which can be fooled by a few bright edges.
 
    2. Feature richness — fraction of signal-mask pixels whose gradient
                    magnitude exceeds a threshold (75th percentile of the
                    in-mask gradient).  Rewards frames that have lots of
                    visible fine structure, not just a sharp limb edge.
 
    Final score = 0.70 * sharpness_norm + 0.30 * richness
 
    Both components are individually normalised to [0, 1] via a soft
    log-scale so extreme outliers don't dominate.  The raw score is
    returned un-clamped so the caller can decide on normalisation across
    the frame set (scores are comparable within a single clip).
    """
    m = np.asarray(m, dtype=np.float32)
 
    # ── Signal mask: exclude background and hot pixels ───────────────────
    SIGNAL_FLOOR = 0.05
    mask = m > SIGNAL_FLOOR          # bool (H, W)
    n_sig = int(np.count_nonzero(mask))
 
    if n_sig < 16 or cv2 is None:
        # Fallback: simple finite-difference gradient mean (cv2 unavailable
        # or frame is essentially empty)
        gx = float(np.abs(m[:, 1:] - m[:, :-1]).mean())
        gy = float(np.abs(m[1:, :] - m[:-1, :]).mean())
        return float(gx + gy)
 
    # ── Laplacian (ksize=5 is slightly more noise-resistant than 3) ──────
    lap = cv2.Laplacian(m, cv2.CV_32F, ksize=5)
 
    lap_sig = lap[mask]              # values inside the signal region only
 
    # Variance of Laplacian — the primary sharpness measure.
    # A perfectly sharp frame has high, consistent edge responses → high var.
    # A blurry frame has small, uniform Laplacian → low var.
    # A noisy-but-soft frame has moderate random values → moderate var.
    sharpness = float(np.var(lap_sig))
 
    # ── Gradient magnitude for feature richness ──────────────────────────
    gx = cv2.Sobel(m, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(m, cv2.CV_32F, 0, 1, ksize=3)
    gmag = cv2.magnitude(gx, gy)    # (H, W)
 
    gmag_sig = gmag[mask]
 
    # Richness = fraction of signal pixels with gradient above the 75th
    # percentile of the in-mask gradient distribution.
    # This rewards frames with lots of fine structure uniformly spread
    # across the disc, not just a sharp limb or a single bright feature.
    p75 = float(np.percentile(gmag_sig, 75))
    if p75 < 1e-9:
        richness = 0.0
    else:
        richness = float(np.mean(gmag_sig > p75))
        # Note: by definition this is always ~0.25 for a uniform dist,
        # but real data varies because the threshold is absolute within the
        # mask — frames with more fine detail will have more pixels above
        # the 75th percentile of *their own* distribution... actually we
        # want a fixed threshold, not percentile-within-frame.
        # Use mean gradient magnitude as a more discriminating richness:
        richness = float(np.mean(gmag_sig)) / max(1e-9, float(gmag_sig.max()))
 
    # ── Combine ──────────────────────────────────────────────────────────
    # Sharpness is on an arbitrary scale (variance of Laplacian of a
    # float32 image).  Apply log1p so the metric doesn't compress the
    # distribution at the top end when one exceptional frame is much
    # sharper than the rest.
    sharpness_log = float(np.log1p(sharpness * 1e4))   # scale factor keeps
                                                         # typical values in
                                                         # a comfortable range
 
    # richness is already in [0, 1]
    q = 0.70 * sharpness_log + 0.30 * richness

    return float(q)


# ---------------------------------------------------------------------------
# Frame pool: the per-frame passes on worker processes
# ---------------------------------------------------------------------------
# Every per-frame pass (quality, the shift passes, the stack's warp) is short
# numpy / OpenCV calls glued together by Python, and the glue holds the GIL.
# Measured on a 36-thread PC (2026-12-16): a thread pool used about 3.5 cores
# whatever its size, and got slower past 4 threads. Worker processes each have
# their own GIL. The jobs are module functions so a spawned child can run
# them, and the thread fallback runs the same functions, so both give the same
# numbers.

# Below this much work (frames x megapixels) starting the workers (~1 s for
# 36) costs more than it saves, and threads do the pass.
_POOL_MIN_WORK_MPX = 40.0
# Context arrays at least this big reach the workers as memory-mapped .npy
# files (one copy in the OS cache) instead of one pickled copy per worker.
_POOL_MMAP_BYTES = 16 << 20
# A worker process's own footprint: Python, numpy, OpenCV.
_POOL_WORKER_BASE_BYTES = 200 << 20

_JOB_CTX_CACHE: dict = {}


class _NpyRef:
    __slots__ = ("path",)

    def __init__(self, path: str):
        self.path = path


def _pool_child_init():
    """Runs once in each worker process."""
    # Drizzle's deposit kernels are serial; no numba pool inside a pool.
    os.environ["NUMBA_NUM_THREADS"] = "1"
    try:
        cv2.setNumThreads(1)
    except Exception:
        pass


def _job_ctx(ctx):
    """A job's context: the dict itself (threads), or a saved one (workers).

    A worker loads each pass's context once and keeps only the latest.
    """
    if isinstance(ctx, dict):
        return ctx
    got = _JOB_CTX_CACHE.get(ctx)
    if got is None:
        with open(ctx, "rb") as f:
            got = pickle.load(f)
        for k, v in list(got.items()):
            if isinstance(v, _NpyRef):
                got[k] = np.asarray(np.load(v.path, mmap_mode="r"))
        _JOB_CTX_CACHE.clear()
        _JOB_CTX_CACHE[ctx] = got
    return got


def _path_like_source(source) -> bool:
    """A source a worker can open itself: a path, or a list of paths."""
    if isinstance(source, (str, os.PathLike)):
        return True
    if isinstance(source, (list, tuple)) and source:
        return all(isinstance(p, (str, os.PathLike)) for p in source)
    return False


def _frame_channels(meta, to_rgb: bool) -> int:
    name = str(getattr(meta, "color_name", "") or "").upper()
    return 1 if (name in ("", "MONO") and not to_rgb) else 3


class _FramePool:
    """Runs a pass's frame jobs on worker processes when that pays, else on threads.

    One pool serves every pass of a run (Analyze: quality, then the shifts),
    so the workers start once. ``run(job, ctx, tasks, on_result)`` calls
    ``job(ctx, task)`` for every task and ``on_result`` with each result, in
    the calling thread, as they finish. Context keys starting with "_" stay
    in this process (thread path only); a worker rebuilds what it needs.
    """

    def __init__(self, source=None, *, threads: int, frames: int = 0, frame_px: int = 0,
                 per_worker_bytes: int = 0, log_cb=None, use_procs: bool = True):
        self.threads = max(1, int(threads))
        self.procs = 0
        self._ex = None
        self._dir = None
        self._seq = 0
        self._log = log_cb
        if use_procs and self._procs_pay(source, frames, frame_px):
            self.procs = self._size(per_worker_bytes)

    @property
    def workers(self) -> int:
        return self.procs or self.threads

    def _say(self, msg: str):
        if self._log is not None:
            try:
                self._log(msg)
            except Exception:
                pass
        else:
            print(f"[Planetary] {msg}")

    def _procs_pay(self, source, frames: int, frame_px: int) -> bool:
        if not _path_like_source(source):
            return False
        if (os.cpu_count() or 1) < 4:
            return False
        if float(frames) * float(frame_px) / 1e6 < _POOL_MIN_WORK_MPX:
            return False
        try:
            from setiastro.saspro.worker_env import check_process_pools, process_pools_ok
            check_process_pools(log_fn=self._say)
            return bool(process_pools_ok())
        except Exception:
            return True  # no preflight available: try, and fall back in run()

    @staticmethod
    def _size(per_worker_bytes: int) -> int:
        # One process per physical core: a second process on a core's other
        # hardware thread made the passes slower (18 cores / 36 threads:
        # 4.8 s with 18 processes, 5.5 s with 24, 6.8 s with 36).
        procs = os.cpu_count() or 4
        try:
            import psutil
            procs = psutil.cpu_count(logical=False) or procs
        except Exception:
            pass
        procs = max(1, min(procs, 48))
        try:
            import psutil
            avail = int(psutil.virtual_memory().available)
            need = _POOL_WORKER_BASE_BYTES + max(0, int(per_worker_bytes))
            procs = min(procs, int(avail * 0.6) // max(1, need))
        except Exception:
            pass
        return procs if procs >= 2 else 0

    def _executor(self):
        if self._ex is None:
            import multiprocessing as _mp
            from concurrent.futures import ProcessPoolExecutor
            self._ex = ProcessPoolExecutor(
                max_workers=self.procs, mp_context=_mp.get_context("spawn"),  # Qt-safe everywhere
                initializer=_pool_child_init)
        return self._ex

    def _save(self, ctx: dict) -> str:
        if self._dir is None:
            self._dir = tempfile.mkdtemp(prefix="saspro_planetary_")
        self._seq += 1
        base = os.path.join(self._dir, f"ctx{self._seq}")
        out = {}
        for k, v in ctx.items():
            if k.startswith("_"):
                continue
            if isinstance(v, np.ndarray) and v.nbytes >= _POOL_MMAP_BYTES:
                p = f"{base}_{k}.npy"
                np.save(p, v)
                out[k] = _NpyRef(p)
            else:
                out[k] = v
        path = base + ".pkl"
        with open(path, "wb") as f:
            pickle.dump(out, f, protocol=pickle.HIGHEST_PROTOCOL)
        return path

    def run(self, job, ctx: dict, tasks, on_result) -> None:
        tasks = list(tasks)
        if not tasks:
            return
        todo = list(range(len(tasks)))
        if self.procs:
            from concurrent.futures.process import BrokenProcessPool
            try:
                ref = self._save(ctx)
                ex = self._executor()
                futs = {ex.submit(job, ref, tasks[j]): j for j in todo}
            except Exception as e:
                self._say(f"Worker processes unavailable ({type(e).__name__}: {e}); using threads.")
                self.procs = 0
            else:
                done = set()
                try:
                    for fut in as_completed(futs):
                        res = fut.result()
                        done.add(futs[fut])
                        on_result(res)
                    return
                except BrokenProcessPool as e:
                    # A worker died (out of memory, killed). Its tasks run
                    # again on threads; the finished ones are kept.
                    self._say(f"A worker process stopped ({e}); finishing on threads.")
                    self.procs = 0
                    try:
                        self._ex.shutdown(wait=False, cancel_futures=True)
                    except Exception:
                        pass
                    self._ex = None
                    todo = [j for j in todo if j not in done]
        with ThreadPoolExecutor(max_workers=self.threads) as ex:
            futs = [ex.submit(job, ctx, tasks[j]) for j in todo]
            for fut in as_completed(futs):
                on_result(fut.result())

    def close(self) -> None:
        if self._ex is not None:
            try:
                self._ex.shutdown(wait=True, cancel_futures=True)
            except Exception:
                pass
            self._ex = None
        if self._dir is not None:
            shutil.rmtree(self._dir, ignore_errors=True)
            self._dir = None
        _JOB_CTX_CACHE.clear()


def _close_pools(pools: list) -> None:
    for p in pools:
        try:
            p.close()
        except Exception:
            pass


def _ctx_ssd_ref(c: dict, key: str):
    """The SSD polish's reference gradient, made once per pass (not per frame)."""
    got = c.get("_ssd_ref")
    if got is None:
        got = _ssd_prepare_ref(c[key], crop=0.80)
        c["_ssd_ref"] = got
    return got


def _job_quality(ctx, chunk: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    c = _job_ctx(ctx)
    out_i: list[int] = []
    out_q: list[float] = []
    src, owns = _ensure_source(c["source"], cache_items=0, flat=c["flat"])
    try:
        for i in chunk.tolist():
            img = _get_frame(src, int(i), roi=c["roi"], debayer=c["debayer"],
                             to_float01=True, force_rgb=bool(c["to_rgb"]), bayer_pattern=c["bpat"])
            m = _downsample_mono01(img, max_dim=c["max_dim"])
            q = _quality_score(m)
            out_i.append(int(i))
            out_q.append(q)
    finally:
        if owns:
            try:
                src.close()
            except Exception:
                pass
    return np.asarray(out_i, np.int32), np.asarray(out_q, np.float32)


def _ap_residual_shift(ref_m, cur_m_g, *, ap_centers, ap_size, max_dim, use_multiscale):
    """AP-level residual shift and its confidence (surface passes)."""
    if use_multiscale:
        s2, s1, s05 = _scaled_ap_sizes(ap_size)

        def _one_scale(s_ap: int):
            rdx, rdy, resp = _ap_phase_shifts_per_ap(
                ref_m, cur_m_g, ap_centers=ap_centers,
                ap_size=s_ap, max_dim=max_dim)
            cf = np.clip(resp.astype(np.float32, copy=False), 0.0, 1.0)
            keep = _reject_ap_outliers(rdx, rdy, cf, z=3.5)
            if not np.any(keep):
                return 0.0, 0.0, 0.25
            return (float(np.median(rdx[keep])),
                    float(np.median(rdy[keep])),
                    float(np.median(cf[keep])))

        dx2, dy2, cf2 = _one_scale(s2)
        dx1, dy1, cf1 = _one_scale(s1)
        dx0, dy0, cf0 = _one_scale(s05)
        w2 = max(1e-3, float(cf2)) * 1.25
        w1 = max(1e-3, float(cf1)) * 1.00
        w0 = max(1e-3, float(cf0)) * 0.85
        wsum = w2 + w1 + w0
        dx_res = (w2 * dx2 + w1 * dx1 + w0 * dx0) / wsum
        dy_res = (w2 * dy2 + w1 * dy1 + w0 * dy0) / wsum
        cf_ap = float(np.clip((w2 * cf2 + w1 * cf1 + w0 * cf0) / wsum, 0.0, 1.0))
    else:
        rdx, rdy, resp = _ap_phase_shifts_per_ap(
            ref_m, cur_m_g, ap_centers=ap_centers,
            ap_size=ap_size, max_dim=max_dim)
        cf = np.clip(resp.astype(np.float32, copy=False), 0.0, 1.0)
        keep = _reject_ap_outliers(rdx, rdy, cf, z=3.5)
        if np.any(keep):
            dx_res = float(np.median(rdx[keep]))
            dy_res = float(np.median(rdy[keep]))
            cf_ap = float(np.median(cf[keep]))
        else:
            dx_res, dy_res, cf_ap = 0.0, 0.0, 0.25
    return dx_res, dy_res, cf_ap


def _job_shift_surface(ctx, chunk: np.ndarray):
    """Surface shift pass (Analyze and Re-align): AP residual + SSD polish on
    top of the coarse drift, and the field rotation when asked for."""
    c = _job_ctx(ctx)
    ref_m = c["ref_m"]
    ssd_ref = _ctx_ssd_ref(c, "ref_m")
    coarse_conf = c["coarse_conf"]
    logs: Optional[list] = [] if c["log"] else None
    log_fn = logs.append if logs is not None else None
    out_i: list[int] = []
    out_dx: list[float] = []
    out_dy: list[float] = []
    out_cf: list[float] = []
    out_ang: list[float] = []
    out_acf: list[float] = []

    src, owns = _ensure_source(c["source"], cache_items=0, flat=c["flat"])
    try:
        for i in chunk.tolist():
            img = _get_frame(src, int(i), roi=c["roi"], debayer=c["debayer"],
                             to_float01=True, force_rgb=bool(c["to_rgb"]), bayer_pattern=c["bpat"])
            img = _conform_to_ref_shape(img, c["ref_shape"])
            cur_m = _to_mono01(img).astype(np.float32, copy=False)

            coarse_dx = float(c["coarse_dx"][int(i)])
            coarse_dy = float(c["coarse_dy"][int(i)])
            cc_i = float(coarse_conf[int(i)]) if coarse_conf is not None else 0.5

            cur_m_g = _shift_image(cur_m, coarse_dx, coarse_dy)
            dx_res, dy_res, cf_ap = _ap_residual_shift(
                ref_m, cur_m_g, ap_centers=c["ap_centers"], ap_size=c["ap_size"],
                max_dim=c["max_dim"], use_multiscale=c["use_multiscale"])

            dx_i = float(coarse_dx + dx_res)
            dy_i = float(coarse_dy + dy_res)

            dxr, dyr, c_ssd = _refine_shift_ssd(
                ref_m, cur_m, dx_i, dy_i, radius=5, crop=0.80,
                bruteforce=c["bruteforce"], prepared=ssd_ref)
            dx_i += float(dxr)
            dy_i += float(dyr)

            cf_i = float(np.clip(0.60 * cc_i + 0.40 * float(cf_ap), 0.0, 1.0))
            cf_i = float(np.clip(0.85 * cf_i + 0.15 * float(c_ssd), 0.05, 1.0))

            # Field rotation — always runs when checkbox checked, no conf gate
            ang_i = 0.0
            ang_cf_i = 0.0
            if c["correct_rot"]:
                ang_i, ang_cf_i = _find_best_rotation_ssd(
                    ref_m, cur_m, dx_i, dy_i,
                    cx=c["rot_cx"], cy=c["rot_cy"],
                    max_deg=c["rot_max"], step_deg=c["rot_step"], crop=0.80,
                    frame_idx=int(i),
                    log_cb=log_fn,)

            out_i.append(int(i))
            out_dx.append(dx_i)
            out_dy.append(dy_i)
            out_cf.append(cf_i)
            out_ang.append(ang_i)
            out_acf.append(ang_cf_i)
    finally:
        if owns:
            try:
                src.close()
            except Exception:
                pass

    return (np.asarray(out_i, np.int32), np.asarray(out_dx, np.float32),
            np.asarray(out_dy, np.float32), np.asarray(out_cf, np.float32),
            np.asarray(out_ang, np.float32), np.asarray(out_acf, np.float32), logs or [])


def _job_shift_planetary(ctx, chunk: np.ndarray):
    """Planetary shift pass (Analyze): centroid, SSD polish, dispersion and
    the field rotation when asked for."""
    c = _job_ctx(ctx)
    tracker = PlanetaryTracker(smooth_sigma=c["smooth_sigma"], simple_thresh=c["simple_thresh"])
    ref_m_full = c["ref_m"]
    ssd_ref = _ctx_ssd_ref(c, "ref_m")
    ref_center = c["ref_center"]
    ref_cx, ref_cy = float(ref_center[0]), float(ref_center[1])
    logs: Optional[list] = [] if c["log"] else None
    log_fn = logs.append if logs is not None else None
    out_i = []
    out_dx = []
    out_dy = []
    out_cf = []
    out_ang = []
    out_acf = []
    out_cdx: list[np.ndarray] = []
    out_cdy: list[np.ndarray] = []

    src, owns = _ensure_source(c["source"], cache_items=0, flat=c["flat"])
    try:
        for i in chunk.tolist():
            img = _get_frame(src, int(i), roi=c["roi"], debayer=c["debayer"],
                             to_float01=True, force_rgb=bool(c["to_rgb"]), bayer_pattern=c["bpat"])
            img = _conform_to_ref_shape(img, c["ref_shape"])

            dx_i, dy_i, cf_i = tracker.shift_to_ref(img, ref_center)
            ang_i = 0.0
            ang_cf_i = 0.0

            # Always compute cur_m — needed for both SSD refine and rotation search
            cur_m = _to_mono01(img).astype(np.float32, copy=False)

            # SSD polish on every frame. The tracker's cf is the
            # FRACTION of the ROI above the threshold, not a confidence:
            # gating the polish on cf >= 0.25 (until 2026-12-06)
            # skipped it whenever the planet filled less than a quarter
            # of the ROI, which on a full frame is nearly always.
            dxr, dyr, c_ssd = _refine_shift_ssd(
                ref_m_full, cur_m, dx_i, dy_i, radius=5, crop=0.80,
                bruteforce=c["bruteforce"], prepared=ssd_ref)
            dx_i += dxr
            dy_i += dyr
            cf_i = float(np.clip(0.85 * float(cf_i) + 0.15 * c_ssd, 0.05, 1.0))

            # ── Atmospheric dispersion correction ─────────────────
            # Split into R/G/B, find each channel's centroid relative
            # to G, store the per-channel shift for use in the warp.
            cdx_i = np.zeros(3, dtype=np.float32)
            cdy_i = np.zeros(3, dtype=np.float32)
            if c["correct_disp"] and img.ndim == 3 and img.shape[2] >= 3:
                # Apply global shift first so centroid is on-disc
                img_shifted = _shift_image(img, float(dx_i), float(dy_i))
                cdx_i, cdy_i = _channel_centroid_shifts(img_shifted, tracker, ref_cx, ref_cy)

            # Field rotation — gated only on the checkbox, NOT on centroid confidence.
            # Has its own internal hysteresis quality gate.
            if c["correct_rot"]:
                ang_i, ang_cf_i = _find_best_rotation_ssd(
                    ref_m_full, cur_m, dx_i, dy_i,
                    cx=ref_cx, cy=ref_cy,
                    max_deg=c["rot_max"], step_deg=c["rot_step"], crop=0.80,
                    frame_idx=int(i),
                    log_cb=log_fn,)

            out_i.append(int(i))
            out_dx.append(float(dx_i))
            out_dy.append(float(dy_i))
            out_cf.append(float(cf_i))
            out_ang.append(float(ang_i))
            out_acf.append(float(ang_cf_i))
            out_cdx.append(cdx_i)
            out_cdy.append(cdy_i)
    finally:
        if owns:
            try:
                src.close()
            except Exception:
                pass

    return (np.asarray(out_i, np.int32),
            np.asarray(out_dx, np.float32),
            np.asarray(out_dy, np.float32),
            np.asarray(out_cf, np.float32),
            np.asarray(out_ang, np.float32),
            np.asarray(out_acf, np.float32),
            np.stack(out_cdx, axis=0).astype(np.float32),   # (chunk, 3)
            np.stack(out_cdy, axis=0).astype(np.float32),
            logs or [])


def _job_realign_planetary(ctx, chunk: np.ndarray):
    """Planetary Re-align: the SSD polish again from the stored shifts."""
    c = _job_ctx(ctx)
    ref_m_full = c["ref_m"]
    ssd_ref = _ctx_ssd_ref(c, "ref_m")
    out_i: list[int] = []
    out_dx: list[float] = []
    out_dy: list[float] = []
    out_cf: list[float] = []

    src, owns = _ensure_source(c["source"], cache_items=0, flat=c["flat"])
    try:
        for i in chunk.tolist():
            img = _get_frame(src, int(i), roi=c["roi"], debayer=c["debayer"],
                             to_float01=True, force_rgb=bool(c["to_rgb"]), bayer_pattern=c["bpat"])
            img = _conform_to_ref_shape(img, c["ref_shape"])
            cur_m = _to_mono01(img).astype(np.float32, copy=False)

            # Warm-start from the centroid shifts already in analysis
            dx_i = float(c["prev_dx"][int(i)])
            dy_i = float(c["prev_dy"][int(i)])

            # Re-run SSD refine from the existing warm start
            dxr, dyr, c_ssd = _refine_shift_ssd(
                ref_m_full, cur_m, dx_i, dy_i,
                radius=5, crop=0.80, bruteforce=c["bruteforce"], prepared=ssd_ref)
            dx_i += float(dxr)
            dy_i += float(dyr)
            cf_i = float(np.clip(c_ssd, 0.05, 1.0))

            out_i.append(int(i))
            out_dx.append(dx_i)
            out_dy.append(dy_i)
            out_cf.append(cf_i)
    finally:
        if owns:
            try:
                src.close()
            except Exception:
                pass

    return (np.asarray(out_i, np.int32),
            np.asarray(out_dx, np.float32),
            np.asarray(out_dy, np.float32),
            np.asarray(out_cf, np.float32))


@_restores_cv2_threads
def analyze_ser(
    cfg: SERStackConfig,
    *,
    debayer: bool = True,
    to_rgb: bool = False,
    smooth_sigma: float = 1.5,
    thresh_pct: float = 92.0,
    ref_mode: str = "best_stack",
    bayer_pattern: Optional[str] = None,
    ref_count: int = 10,
    max_dim: int = 512,
    progress_cb=None,
    workers: Optional[int] = None,
    log_cb=None, 
) -> AnalyzeResult:
    pools: list = []
    try:
        return _analyze_ser_impl(
            cfg, debayer=debayer, to_rgb=to_rgb, smooth_sigma=smooth_sigma,
            thresh_pct=thresh_pct, ref_mode=ref_mode, bayer_pattern=bayer_pattern,
            ref_count=ref_count, max_dim=max_dim, progress_cb=progress_cb,
            workers=workers, log_cb=log_cb, _pools=pools)
    finally:
        _close_pools(pools)


def _analyze_ser_impl(
    cfg: SERStackConfig,
    *,
    debayer: bool,
    to_rgb: bool,
    smooth_sigma: float,
    thresh_pct: float,
    ref_mode: str,
    bayer_pattern: Optional[str],
    ref_count: int,
    max_dim: int,
    progress_cb,
    workers: Optional[int],
    log_cb,
    _pools: list,
) -> AnalyzeResult:

    source_obj = _cfg_get_source(cfg)
    bpat = bayer_pattern or _cfg_bayer_pattern(cfg)

    if not source_obj:
        raise ValueError("SERStackConfig.source/ser_path is empty")

    # === SASpro flat hotfix v1: pre-initialize flat ===
    flat = None  # populated below by _load_flat_from_cfg; declared here
                 # so the metadata probe and early-return paths never hit
                 # an UnboundLocalError on flat=flat.

    src0, owns0 = _ensure_source(source_obj, cache_items=2, flat=flat)
    try:
        meta = src0.meta
        base_roi = cfg.roi
        if base_roi is not None:
            base_roi = _clamp_roi_in_bounds(base_roi, meta.width, meta.height)
        n = int(meta.frames)
        if n <= 0:
            raise ValueError("Source contains no frames")
        src_w = int(meta.width)
        src_h = int(meta.height)
    finally:
        if owns0:
            try:
                src0.close()
            except Exception:
                pass

    # ---- Flat-field calibration (optional; noop if cfg.flat_enabled is False)
    try:
        flat = _load_flat_from_cfg(
            cfg, source_obj,
            debayer=debayer, to_rgb=to_rgb, bayer_pattern=bpat,
            log_cb=log_cb, progress_cb=progress_cb,
        )
    except Exception as _flat_err:
        if log_cb:
            log_cb(f"Flat: FAILED to load — proceeding uncalibrated ({_flat_err})")
        flat = None

    if workers is None:
        cpu = os.cpu_count() or 4
        workers = max(1, min(cpu, 48))

    if cv2 is not None:
        try:
            cv2.setNumThreads(1)
        except Exception:
            pass

    # The per-frame passes run on worker processes when the clip is big
    # enough to pay for starting them (see _FramePool).
    _px = (int(base_roi[2]) * int(base_roi[3])) if base_roi is not None else (src_w * src_h)
    pool = _FramePool(source_obj, threads=workers, frames=n, frame_px=_px,
                      per_worker_bytes=_px * _frame_channels(meta, to_rgb) * 4 * 12,
                      log_cb=log_cb)
    _pools.append(pool)
    workers = pool.workers

    def _surface_tracking_roi() -> Optional[Tuple[int, int, int, int]]:
        if base_roi is None:
            return None
        margin = int(getattr(cfg, "surface_track_margin", 256))
        x, y, w, h = [int(v) for v in base_roi]
        x0 = max(0, x - margin)
        y0 = max(0, y - margin)
        x1 = min(src_w, x + w + margin)
        y1 = min(src_h, y + h + margin)
        return _clamp_roi_in_bounds((x0, y0, x1 - x0, y1 - y0), src_w, src_h)

    roi_track = _surface_tracking_roi() if cfg.track_mode == "surface" else base_roi
    roi_used = base_roi

    # ---- Pass 1: quality ----
    quality = np.zeros((n,), dtype=np.float32)
    idxs = np.arange(n, dtype=np.int32)
    n_chunks = max(5, int(workers) * int(getattr(cfg, "progress_chunk_factor", 5)))
    n_chunks = max(1, min(int(n), n_chunks))
    chunks = np.array_split(idxs, n_chunks)

    if progress_cb:
        progress_cb(0, n, "Quality")

    qctx = {"source": source_obj, "flat": flat, "roi": roi_used, "debayer": debayer,
            "to_rgb": bool(to_rgb), "bpat": bpat, "max_dim": max_dim}
    done_ct = 0

    def _q_done(res):
        nonlocal done_ct
        ii, qq = res
        quality[ii] = qq
        done_ct += int(ii.size)
        if progress_cb:
            progress_cb(done_ct, n, "Quality")

    pool.run(_job_quality, qctx, [c for c in chunks if c.size > 0], _q_done)

    # ── Half-pedestal subtraction ─────────────────────────────────────
    # Subtract half the minimum score from all frames.
    # This removes the DC offset / pedestal that the log1p scaling
    # introduces, broadening the relative spread so that score
    # differences are more proportionally meaningful.
    # The adjusted scores are stored back into quality so the graph,
    # keep% ordering, and weighted stacking all see the same values.
    _q_min = float(quality.min())
    quality -= _q_min * 0.5
    quality  = np.maximum(quality, 0.0).astype(np.float32)


    order = np.argsort(-quality).astype(np.int32, copy=False)

    # ---- Build reference ----
    ref_count = int(max(1, min(int(ref_count), n)))
    ref_mode = "best_stack" if ref_mode == "best_stack" else "best_frame"

    # Planetary: the tracker that aligns the frames also aligns the Best-N
    # reference's frames to the best one (centroid, then the SSD polish, as
    # the shift pass below does for every frame).
    tracker = None
    align_ref = None
    if cfg.track_mode == "planetary":
        tracker = PlanetaryTracker(
            smooth_sigma=float(getattr(cfg, "planet_smooth_sigma", 1.5)),
            simple_thresh=float(getattr(cfg, "planet_simple_thresh", 0.5)),
        )
        _best = {}

        def _align_ref(fr, f0):
            if _best.get("id") != id(f0):
                bcx, bcy, _bc = tracker.compute_center(f0)
                _best.update(id=id(f0), c=(bcx, bcy), m=_to_mono01(f0).astype(np.float32, copy=False))
            adx, ady, _acf = tracker.shift_to_ref(fr, _best["c"])
            rdx_, rdy_, _c = _refine_shift_ssd(
                _best["m"], _to_mono01(fr).astype(np.float32, copy=False), adx, ady,
                radius=5, crop=0.80, bruteforce=bool(getattr(cfg, "ssd_refine_bruteforce", False)))
            adx += rdx_
            ady += rdy_
            return _shift_image(fr, float(adx), float(ady))

        align_ref = _align_ref

    src_ref, owns_ref = _ensure_source(source_obj, cache_items=2, flat=flat)
    if progress_cb:
        progress_cb(0, n, f"Building reference ({ref_mode}, N={ref_count})…")
    try:
        if cfg.track_mode == "surface":
            ref_img = _get_frame(src_ref, 0, roi=roi_used, debayer=debayer,
                                 to_float01=True, force_rgb=bool(to_rgb),
                                 bayer_pattern=bpat).astype(np.float32, copy=False)
            ref_mode = "first_frame"
            ref_count = 1
        else:
            ref_img = _build_reference(src_ref, order=order, roi=roi_used,
                                       debayer=debayer, to_rgb=to_rgb,
                                       ref_mode=ref_mode, ref_count=ref_count,
                                       bayer_pattern=bpat, align=align_ref).astype(np.float32, copy=False)
    finally:
        if owns_ref:
            try:
                src_ref.close()
            except Exception:
                pass

    # Planetary: the planet's centre on the reference. With "Center the planet
    # in the output" every frame's planet goes to the image centre, so the
    # reference goes there too, BEFORE the alignment points are placed on it:
    # the SSD polish, field rotation, dispersion, the local AP warp and the
    # derotation disk all measure against it. (Until 2026-12-06 it stayed
    # where it was, and those pulled the centred frames back toward it.)
    ref_cx = ref_cy = 0.0
    if tracker is not None:
        ref_cx, ref_cy, ref_cc = tracker.compute_center(ref_img)
        if ref_cc <= 0.0:
            ref_cx = float(ref_img.shape[1] * 0.5)
            ref_cy = float(ref_img.shape[0] * 0.5)
        if bool(getattr(cfg, "center_on_planet", False)):
            mx_ = float(ref_img.shape[1] * 0.5) - float(ref_cx)
            my_ = float(ref_img.shape[0] * 0.5) - float(ref_cy)
            ref_img = _shift_image(ref_img, mx_, my_).astype(np.float32, copy=False)
            ref_cx = float(ref_img.shape[1] * 0.5)
            ref_cy = float(ref_img.shape[0] * 0.5)
            if log_cb is not None:
                log_cb(f"Reference centred: planet moved by ({mx_:+.1f}, {my_:+.1f}) px to the image centre.")

    # ---- Autoplace APs ----
    if progress_cb:
        progress_cb(0, n, "Placing alignment points…")

    ap_size = int(getattr(cfg, "ap_size", 64) or 64)
    ap_centers = _autoplace_aps(
        ref_img,
        ap_size=ap_size,
        ap_spacing=int(getattr(cfg, "ap_spacing", 48)),
        ap_min_mean=float(getattr(cfg, "ap_min_mean", 0.03)),
    )

    # ---- Pass 2: shifts ----
    dx = np.zeros((n,), dtype=np.float32)
    dy = np.zeros((n,), dtype=np.float32)
    conf = np.ones((n,), dtype=np.float32)
    coarse_conf: Optional[np.ndarray] = None
    ang = np.zeros((n,), dtype=np.float32)
    ang_conf = np.zeros((n,), dtype=np.float32)
    correct_disp = bool(getattr(cfg, "correct_atm_dispersion", False))
    disp_dx = np.zeros((n, 3), dtype=np.float32)   # per-frame R/G/B dx
    disp_dy = np.zeros((n, 3), dtype=np.float32)   # per-frame R/G/B dy

    if cfg.track_mode == "off" or cv2 is None:
        return AnalyzeResult(
            frames_total=n, roi_used=roi_used, track_mode=cfg.track_mode,
            quality=quality, dx=dx, dy=dy, conf=conf, order=order,
            ref_mode=ref_mode, ref_count=ref_count, ref_image=ref_img,
            ap_centers=ap_centers, ap_size=ap_size,
            ap_multiscale=bool(getattr(cfg, "ap_multiscale", False)),
            coarse_conf=None,
            flat=flat,
        )

    ref_m_full = _to_mono01(ref_img).astype(np.float32, copy=False)
    use_multiscale = bool(getattr(cfg, "ap_multiscale", False))
    correct_rot = bool(getattr(cfg, "correct_field_rotation", False))
    rot_max = float(getattr(cfg, "field_rotation_max_deg", 5.0))
    rot_step = float(getattr(cfg, "field_rotation_step_deg", 0.5))

    # ---- Surface coarse drift ----
    track_ok: Optional[np.ndarray] = None
    if cfg.track_mode == "surface":
        dx_chain, dy_chain, cc_chain, track_ok = _coarse_surface_anchor_track(
            source_obj, n=n, roi_track=roi_track, roi_used=roi_used,
            anchor=getattr(cfg, "surface_anchor", None),
            debayer=debayer, to_rgb=to_rgb, bayer_pattern=bpat,
            progress_cb=progress_cb, workers=min(workers, 16),
            flat=flat, log_cb=log_cb, pool=pool,
        )
        dx[:] = dx_chain
        dy[:] = dy_chain
        coarse_conf = cc_chain.astype(np.float32, copy=True)

    # ---- Surface rotation center ----
    surface_anchor_rot_cx: Optional[float] = None
    surface_anchor_rot_cy: Optional[float] = None
    if cfg.track_mode == "surface" and correct_rot:
        sa = getattr(cfg, "surface_anchor", None)
        if sa is not None:
            try:
                ax, ay, aw, ah = [int(v) for v in sa]
                surface_anchor_rot_cx = float(ax + aw * 0.5)
                surface_anchor_rot_cy = float(ay + ah * 0.5)
            except Exception:
                pass
        if surface_anchor_rot_cx is None:
            surface_anchor_rot_cx = float(ref_img.shape[1] * 0.5)
            surface_anchor_rot_cy = float(ref_img.shape[0] * 0.5)

    # ---- Chunked refine ----
    idxs2 = np.arange(n, dtype=np.int32)
    chunk_factor = int(getattr(cfg, "progress_chunk_factor", 5))
    n_chunks2 = max(5, int(workers) * chunk_factor)
    n_chunks2 = max(1, min(int(n), n_chunks2))
    chunks2 = np.array_split(idxs2, n_chunks2)

    if progress_cb:
        progress_cb(0, n, "SSD Refine")

    shift_ctx = {"source": source_obj, "flat": flat, "roi": roi_used, "debayer": debayer,
                 "to_rgb": bool(to_rgb), "bpat": bpat, "ref_shape": tuple(ref_img.shape),
                 "bruteforce": bool(getattr(cfg, "ssd_refine_bruteforce", False)),
                 "correct_rot": correct_rot, "rot_max": rot_max, "rot_step": rot_step,
                 "log": log_cb is not None}
    if cfg.track_mode == "surface":
        shift_job = _job_shift_surface
        shift_ctx.update(
            ref_m=ref_m_full, coarse_dx=dx.copy(), coarse_dy=dy.copy(), coarse_conf=coarse_conf,
            ap_centers=ap_centers, ap_size=ap_size, max_dim=max_dim, use_multiscale=use_multiscale,
            rot_cx=(float(surface_anchor_rot_cx) if surface_anchor_rot_cx is not None
                    else float(ref_m_full.shape[1] * 0.5)),
            rot_cy=(float(surface_anchor_rot_cy) if surface_anchor_rot_cy is not None
                    else float(ref_m_full.shape[0] * 0.5)),
        )
    else:
        # planetary tracking (tracker, ref_cx/ref_cy: set up with the
        # reference above; already at the image centre in centre mode)
        if tracker is None:
            tracker = PlanetaryTracker(
                smooth_sigma=float(getattr(cfg, "planet_smooth_sigma", 1.5)),
                simple_thresh=float(getattr(cfg, "planet_simple_thresh", 0.5)),
            )
            ref_cx, ref_cy, _rc = tracker.compute_center(ref_img)

        ref_m_full = _to_mono01(ref_img).astype(np.float32, copy=False)
        ref_center = (float(ref_cx), float(ref_cy))

        # The planet's own spin is undone at stack time on a sphere
        # (plan_derotation), never measured here as a flat image rotation.
        planet_derotate = False

        shift_job = _job_shift_planetary
        shift_ctx.update(
            ref_m=ref_m_full, ref_center=ref_center, correct_disp=correct_disp,
            smooth_sigma=tracker.smooth_sigma, simple_thresh=tracker.simple_thresh,
        )

    done_ct = 0

    def _shift_done(res):
        nonlocal done_ct
        if cfg.track_mode == "surface":
            ii, ddx, ddy, ccf, aang, acf, logs = res
        else:
            ii, ddx, ddy, ccf, aang, acf, ccdx, ccdy, logs = res
            if correct_disp:
                disp_dx[ii] = ccdx
                disp_dy[ii] = ccdy
        dx[ii]       = ddx
        dy[ii]       = ddy
        conf[ii]     = np.clip(ccf, 0.05, 1.0)
        ang[ii]      = aang
        ang_conf[ii] = acf
        if log_cb is not None:
            for line in logs:
                log_cb(line)
        done_ct += int(ii.size)
        if progress_cb:
            progress_cb(done_ct, n, "SSD Refine")

    pool.run(shift_job, shift_ctx, [c for c in chunks2 if c.size > 0], _shift_done)

    # ---- Penalize rotation-rejected frames ----
    # ang_cf == 0.0 means hysteresis failed (rejected) — NOT a genuine measurement.
    # The reference frame genuinely measures 0° but still gets ang_cf > 0.
    # Zero out quality for rejected frames so they sort to the end of keep% ordering.
    if correct_rot:
        rejected_mask = (np.abs(ang_conf) < 1e-9)  # ang_cf == 0.0
        rejected_mask[int(order[0])] = False        # never penalize the reference frame
        n_rejected = int(np.count_nonzero(rejected_mask))
        if n_rejected > 0:
            quality[rejected_mask] = 0.0
            order[:] = np.argsort(-quality).astype(np.int32, copy=False)
            if log_cb is not None:
                log_cb(f"Rotation: {n_rejected} frames rejected (flat curve) — moved to end of quality order.")

    # ---- Surface: frames where the anchor was not found ----
    # Their shift is a placeholder, so they must never reach the stack.
    align_failed: Optional[np.ndarray] = None
    if cfg.track_mode == "surface" and track_ok is not None:
        n_guard = _surface_guard_refine(dx, dy, dx_chain, dy_chain, valid=track_ok)
        if n_guard and log_cb is not None:
            log_cb(f"Surface tracking: AP/SSD polish undone on {n_guard} frames "
                   f"(it moved them an outlying distance from the anchor track)")
        align_failed = ~np.asarray(track_ok, dtype=bool)
        if np.any(align_failed):
            quality[align_failed] = 0.0
            conf[align_failed] = 0.05
            order[:] = np.argsort(-quality).astype(np.int32, copy=False)

    if cfg.track_mode == "surface":
        _print_surface_debug(dx=dx, dy=dy, conf=conf, coarse_conf=coarse_conf,
                             floor=0.05, prefix="[SER][Surface]")

    return AnalyzeResult(
        frames_total=n, roi_used=roi_used, track_mode=cfg.track_mode,
        quality=quality, dx=dx, dy=dy, conf=conf, order=order,
        ref_mode=ref_mode, ref_count=ref_count, ref_image=ref_img,
        ap_centers=ap_centers, ap_size=ap_size, ap_multiscale=use_multiscale,
        coarse_conf=coarse_conf, ang=ang, ang_conf=ang_conf,
        ref_cx=float(ref_cx) if cfg.track_mode == "planetary" else 0.0,
        ref_cy=float(ref_cy) if cfg.track_mode == "planetary" else 0.0,
        planet_derotate=planet_derotate if cfg.track_mode == "planetary" else False,
        surface_anchor_rot_cx=surface_anchor_rot_cx,
        surface_anchor_rot_cy=surface_anchor_rot_cy,
        disp_dx=disp_dx if correct_disp else None,
        disp_dy=disp_dy if correct_disp else None,
        flat=flat,
        align_failed=align_failed,
    )

@_restores_cv2_threads
def realign_ser(
    cfg: SERStackConfig,
    analysis: AnalyzeResult,
    *,
    debayer: bool = True,
    to_rgb: bool = False,
    max_dim: int = 512,
    progress_cb=None,
    bayer_pattern: Optional[str] = None,
    workers: Optional[int] = None,
    log_cb=None,
) -> AnalyzeResult:
    """
    Re-run the AP-level shift refinement after the user edits alignment points.

    What we KEEP from the existing analysis (unchanged by AP edits):
      - quality, order          — frame scoring is independent of APs
      - ref_image, ref_cx/cy   — reference frame doesn't change
      - ang, ang_conf           — field rotation search is independent of APs
      - disp_dx, disp_dy        — chromatic dispersion is independent of APs
      - coarse_conf             — surface coarse drift is independent of APs

    What we RECOMPUTE (the only thing AP edits actually affect):
      - dx, dy, conf            — SSD refine using the new AP layout as a
                                  starting point on top of the existing global
                                  centroid / coarse drift shifts

    For planetary: the existing dx/dy from the centroid tracker are already
    good starting points — we just re-run SSD refine on top of them with the
    updated ap_centers stored in analysis.

    For surface: the coarse NCC drift (dx/dy) is already stored in analysis
    from the original analyze_ser run — we re-run the AP-level SSD refine
    on top of those, exactly as before but without repeating the expensive
    coarse pass.
    """
    pools: list = []
    try:
        return _realign_ser_impl(
            cfg, analysis, debayer=debayer, to_rgb=to_rgb, max_dim=max_dim,
            progress_cb=progress_cb, bayer_pattern=bayer_pattern, workers=workers,
            log_cb=log_cb, _pools=pools)
    finally:
        _close_pools(pools)


def _realign_ser_impl(
    cfg: SERStackConfig,
    analysis: AnalyzeResult,
    *,
    debayer: bool,
    to_rgb: bool,
    max_dim: int,
    progress_cb,
    bayer_pattern: Optional[str],
    workers: Optional[int],
    log_cb,
    _pools: list,
) -> AnalyzeResult:
    bpat = bayer_pattern or _cfg_bayer_pattern(cfg)

    if analysis is None:
        raise ValueError("analysis is None")
    if analysis.ref_image is None:
        raise ValueError("analysis.ref_image is missing")

    source_obj = _cfg_get_source(cfg)
    if not source_obj:
        raise ValueError("SERStackConfig.source/ser_path is empty")

    flat = getattr(analysis, "flat", None)

    n          = int(analysis.frames_total)
    roi_used   = analysis.roi_used
    ref_img    = analysis.ref_image

    if cfg.track_mode == "off" or cv2 is None:
        # Nothing to refine — zero out shifts and return
        analysis.dx   = np.zeros((n,), dtype=np.float32)
        analysis.dy   = np.zeros((n,), dtype=np.float32)
        analysis.conf = np.ones((n,),  dtype=np.float32)
        return analysis

    # ── Update AP centers from cfg (the whole point of calling realign) ──────
    ap_size    = int(getattr(cfg, "ap_size",    64) or 64)
    ap_spacing = int(getattr(cfg, "ap_spacing", 48) or 48)
    ap_min_mean = float(getattr(cfg, "ap_min_mean", 0.03))

    ap_centers = getattr(analysis, "ap_centers", None)
    if ap_centers is None or np.asarray(ap_centers).size == 0:
        ap_centers = _autoplace_aps(ref_img, ap_size=ap_size,
                                    ap_spacing=ap_spacing,
                                    ap_min_mean=ap_min_mean)
    analysis.ap_centers = ap_centers
    analysis.ap_size    = ap_size

    if workers is None:
        cpu = os.cpu_count() or 4
        workers = max(1, min(cpu, 48))
    if cv2 is not None:
        try:
            cv2.setNumThreads(1)
        except Exception:
            pass

    # The per-frame pass runs on worker processes when the clip is big enough
    # to pay for starting them (see _FramePool).
    _rs = tuple(np.asarray(ref_img).shape)
    _px = int(_rs[0]) * int(_rs[1])
    pool = _FramePool(source_obj, threads=workers, frames=n, frame_px=_px,
                      per_worker_bytes=_px * (int(_rs[2]) if len(_rs) == 3 else 1) * 4 * 12,
                      log_cb=log_cb)
    _pools.append(pool)
    workers = pool.workers

    # ── Shared state read from existing analysis ──────────────────────────────
    ref_m        = _to_mono01(ref_img).astype(np.float32, copy=False)
    use_multiscale = bool(getattr(cfg, "ap_multiscale", False))
    correct_rot  = bool(getattr(cfg, "correct_field_rotation", False))
    rot_max      = float(getattr(cfg, "field_rotation_max_deg",  5.0))
    rot_step     = float(getattr(cfg, "field_rotation_step_deg", 0.5))
    correct_disp = bool(getattr(cfg, "correct_atm_dispersion", False))
    bruteforce   = bool(getattr(cfg, "ssd_refine_bruteforce", False))

    # Existing global shifts — used as warm starts for SSD refine
    prev_dx  = np.asarray(analysis.dx,  dtype=np.float32).copy()
    prev_dy  = np.asarray(analysis.dy,  dtype=np.float32).copy()

    # Output arrays (conf will be refreshed; dx/dy may be nudged by SSD)
    dx   = prev_dx.copy()
    dy   = prev_dy.copy()
    conf = np.ones((n,), dtype=np.float32)

    # ── Chunking ─────────────────────────────────────────────────────────────
    idxs          = np.arange(n, dtype=np.int32)
    chunk_factor  = int(getattr(cfg, "progress_chunk_factor", 5))
    n_chunks      = max(5, min(int(n), int(workers) * chunk_factor))
    chunks        = np.array_split(idxs, n_chunks)

    if progress_cb:
        progress_cb(0, n, "SSD Refine")

    # ── Surface branch ────────────────────────────────────────────────────────
    if cfg.track_mode == "surface":
        surface_anchor_rot_cx = getattr(analysis, "surface_anchor_rot_cx", None)
        surface_anchor_rot_cy = getattr(analysis, "surface_anchor_rot_cy", None)
        coarse_conf = getattr(analysis, "coarse_conf", None)

        surf_ctx = {"source": source_obj, "flat": flat, "roi": roi_used, "debayer": debayer,
                    "to_rgb": bool(to_rgb), "bpat": bpat, "ref_shape": tuple(ref_img.shape),
                    "bruteforce": bruteforce, "correct_rot": False, "rot_max": rot_max,
                    "rot_step": rot_step, "rot_cx": 0.0, "rot_cy": 0.0, "log": False,
                    "ref_m": ref_m, "coarse_dx": prev_dx, "coarse_dy": prev_dy,
                    "coarse_conf": coarse_conf, "ap_centers": ap_centers, "ap_size": ap_size,
                    "max_dim": max_dim, "use_multiscale": use_multiscale}
        done_ct = 0

        def _surf_done(res):
            nonlocal done_ct
            ii, ddx, ddy, ccf = res[:4]
            dx[ii]   = ddx
            dy[ii]   = ddy
            conf[ii] = np.clip(ccf, 0.05, 1.0).astype(np.float32)
            done_ct += int(ii.size)
            if progress_cb:
                progress_cb(done_ct, n, "SSD Refine")

        pool.run(_job_shift_surface, surf_ctx, [c for c in chunks if c.size > 0], _surf_done)

    # ── Planetary branch ──────────────────────────────────────────────────────
    else:
        ref_cx = float(getattr(analysis, "ref_cx", ref_img.shape[1] * 0.5))
        ref_cy = float(getattr(analysis, "ref_cy", ref_img.shape[0] * 0.5))
        ref_m_full = _to_mono01(ref_img).astype(np.float32, copy=False)

        pl_ctx = {"source": source_obj, "flat": flat, "roi": roi_used, "debayer": debayer,
                  "to_rgb": bool(to_rgb), "bpat": bpat, "ref_shape": tuple(ref_img.shape),
                  "bruteforce": bruteforce, "ref_m": ref_m_full,
                  "prev_dx": prev_dx, "prev_dy": prev_dy}
        done_ct = 0

        def _pl_done(res):
            nonlocal done_ct
            ii, ddx, ddy, ccf = res
            dx[ii]   = ddx
            dy[ii]   = ddy
            conf[ii] = np.clip(ccf, 0.05, 1.0).astype(np.float32)
            done_ct += int(ii.size)
            if progress_cb:
                progress_cb(done_ct, n, "SSD Refine")

        pool.run(_job_realign_planetary, pl_ctx, [c for c in chunks if c.size > 0], _pl_done)

    # ── Write back only what changed ─────────────────────────────────────────
    # ang, ang_conf, disp_dx, disp_dy, quality, order, ref_image, ref_cx/cy,
    # coarse_conf — all preserved from the original analyze_ser run.
    _failed = getattr(analysis, "align_failed", None)
    if cfg.track_mode == "surface":
        _surface_guard_refine(dx, dy, prev_dx, prev_dy,
                              valid=None if _failed is None else ~np.asarray(_failed, dtype=bool))
    if _failed is not None:
        _failed = np.asarray(_failed, dtype=bool)
        dx[_failed] = prev_dx[_failed]
        dy[_failed] = prev_dy[_failed]
        conf[_failed] = 0.05

    analysis.dx   = dx
    analysis.dy   = dy
    analysis.conf = conf

    if cfg.track_mode == "surface":
        _print_surface_debug(dx=dx, dy=dy, conf=conf,
                             coarse_conf=getattr(analysis, "coarse_conf", None),
                             floor=0.05, prefix="[SER][Surface][realign]")

    return analysis

def _autoplace_aps(ref_img01: np.ndarray, ap_size: int, ap_spacing: int, ap_min_mean: float) -> np.ndarray:
    """
    Return AP centers as int32 array of shape (M,2) with columns (cx, cy) in ROI coords.
    We grid-scan by spacing and keep patches whose mean brightness exceeds ap_min_mean.
    """
    m = _to_mono01(ref_img01).astype(np.float32, copy=False)
    H, W = m.shape[:2]
    s = int(max(16, ap_size))
    step = int(max(4, ap_spacing))

    half = s // 2
    xs = list(range(half, max(half + 1, W - half), step))
    ys = list(range(half, max(half + 1, H - half), step))

    pts = []
    for cy in ys:
        y0 = cy - half
        y1 = y0 + s
        if y0 < 0 or y1 > H:
            continue
        for cx in xs:
            x0 = cx - half
            x1 = x0 + s
            if x0 < 0 or x1 > W:
                continue
            patch = m[y0:y1, x0:x1]
            if float(patch.mean()) >= float(ap_min_mean):
                pts.append((cx, cy))

    if not pts:
        # absolute fallback: a single center point (behaves like single-point)
        pts = [(W // 2, H // 2)]

    return np.asarray(pts, dtype=np.int32)

def _scaled_ap_sizes(base: int) -> tuple[int, int, int]:
    b = int(base)
    s2 = int(round(b * 2.0))
    s1 = int(round(b * 1.0))
    s05 = int(round(b * 0.5))
    # clamp to sane limits
    s2 = max(16, min(256, s2))
    s1 = max(16, min(256, s1))
    s05 = max(16, min(256, s05))
    return s2, s1, s05

def _dense_field_from_ap_shifts(
    H: int, W: int,
    ap_centers: np.ndarray,        # (M,2)
    ap_dx: np.ndarray,             # (M,)
    ap_dy: np.ndarray,             # (M,)
    ap_cf: np.ndarray,             # (M,)
    *,
    grid: int = 32,                # coarse grid resolution (32 or 48 are good)
    power: float = 2.0,
    conf_floor: float = 0.15,
    radius: float | None = None,   # optional clamp in pixels (ROI coords)
) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns dense (dx_field, dy_field) as float32 arrays (H,W) in ROI pixels.
    Computed on coarse grid then upsampled.
    """
    # coarse grid points
    gh = max(4, int(grid))
    gw = max(4, int(round(grid * (W / max(1, H)))))

    ys = np.linspace(0, H - 1, gh, dtype=np.float32)
    xs = np.linspace(0, W - 1, gw, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys)  # (gh,gw)

    pts = ap_centers.astype(np.float32)
    px = pts[:, 0].reshape(-1, 1, 1)  # (M,1,1)
    py = pts[:, 1].reshape(-1, 1, 1)  # (M,1,1)

    cf = np.maximum(ap_cf.astype(np.float32), 0.0)
    good = cf >= float(conf_floor)

    if not np.any(good):
        dxg = np.zeros((gh, gw), np.float32)
        dyg = np.zeros((gh, gw), np.float32)
    else:
        px = px[good]
        py = py[good]
        dx = ap_dx[good].astype(np.float32).reshape(-1, 1, 1)
        dy = ap_dy[good].astype(np.float32).reshape(-1, 1, 1)
        cw = cf[good].astype(np.float32).reshape(-1, 1, 1)

        dxp = px - gx[None, :, :]   # (M,gh,gw)
        dyp = py - gy[None, :, :]   # (M,gh,gw)
        d2 = dxp * dxp + dyp * dyp  # (M,gh,gw)

        if radius is not None:
            r2 = float(radius) * float(radius)
            far = d2 > r2
        else:
            far = None

        w = 1.0 / np.maximum(d2, 1.0) ** (power * 0.5)
        w *= cw

        if far is not None:
            w = np.where(far, 0.0, w)

        wsum = np.sum(w, axis=0)  # (gh,gw)

        dxg = np.sum(w * dx, axis=0) / np.maximum(wsum, 1e-6)
        dyg = np.sum(w * dy, axis=0) / np.maximum(wsum, 1e-6)


    # upsample to full res
    dx_field = cv2.resize(dxg, (W, H), interpolation=cv2.INTER_CUBIC).astype(np.float32, copy=False)
    dy_field = cv2.resize(dyg, (W, H), interpolation=cv2.INTER_CUBIC).astype(np.float32, copy=False)
    return dx_field, dy_field

def _dense_field_maps(dx_field: np.ndarray, dy_field: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """remap's source coordinates for a dense field: output aligned to ref
    samples cur at (x - dx, y - dy)."""
    H, W = dx_field.shape
    xs, ys = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    return xs - dx_field, ys - dy_field


def _warp_by_dense_field(img01: np.ndarray, dx_field: np.ndarray, dy_field: np.ndarray,
                         maps: Optional[tuple[np.ndarray, np.ndarray]] = None) -> np.ndarray:
    """
    img01 (H,W) or (H,W,3)
    dx_field/dy_field are (H,W) in pixels: shifting cur by (dx,dy) aligns to ref.
    ``maps``: the fields' ``_dense_field_maps``, when the caller has them already.
    """
    map_x, map_y = maps if maps is not None else _dense_field_maps(dx_field, dy_field)

    if img01.ndim == 2:
        return cv2.remap(img01, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    else:
        return cv2.remap(img01, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

class _Coverage:
    """
    Where a frame still has its own data after the stack's warps, followed
    through the same steps as the frame: a mono mask, 1 = data, 0 = filled in.
    The frame's warps keep their replicate fill (the AP correlation sees the
    same patches as before); the mask decides what is stacked. A pixel that no
    kept frame covers comes out 0.0 (no data: black) instead of a smear of
    repeated edge pixels, and one that some frames cover is the mean of those.
    A pixel whose bilinear footprint touches fill counts as fill. Lazy: the
    mask is made only when a step uncovers something.
    """
    __slots__ = ("h", "w", "m")

    def __init__(self, h: int, w: int):
        self.h, self.w, self.m = int(h), int(w), None

    def _mask(self) -> np.ndarray:
        if self.m is None:
            self.m = np.ones((self.h, self.w), np.float32)
        return self.m

    def shift(self, dx: float, dy: float) -> None:
        if abs(dx) >= 1e-6 or abs(dy) >= 1e-6:
            self.m = _shift_image(self._mask(), float(dx), float(dy), fill=0.0)

    def rotate(self, cx: float, cy: float, ang_deg: float) -> None:
        if abs(float(ang_deg)) >= 1e-8:
            self.m = _rotate_about(self._mask(), cx, cy, ang_deg)   # constant 0 fill

    def derotate(self, plan, i: int, precomp) -> None:
        # Moves pixels within the disk only, with replicate at the frame edge:
        # an untouched mask stays all ones.
        if self.m is not None:
            self.m = plan.apply(self.m, int(i), precomp)

    def disperse(self, cdx, cdy) -> None:
        # R and B were moved by their own offsets: a pixel is data only where
        # every channel is.
        moved = [(float(cdx[c]), float(cdy[c])) for c in (0, 2)
                 if abs(cdx[c]) > 1e-6 or abs(cdy[c]) > 1e-6]
        if moved:
            base = self._mask()
            out = base
            for ddx, ddy in moved:
                out = np.minimum(out, _shift_image(base, ddx, ddy, fill=0.0))
            self.m = out

    def remap(self, map_x: np.ndarray, map_y: np.ndarray) -> None:
        self.m = cv2.remap(self._mask(), map_x, map_y, interpolation=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)

    def valid(self) -> Optional[np.ndarray]:
        """bool (H, W), or None when the frame covers everything."""
        if self.m is None:
            return None
        v = self.m >= 0.999
        return None if bool(v.all()) else v


def _nonzero_mask(img: np.ndarray) -> Optional[np.ndarray]:
    """Tracking Off: pixels that are exactly 0.0 in every channel are no data
    (the black edge of an exported aligned SER), not signal."""
    nz = (img != 0.0) if img.ndim == 2 else np.any(img != 0.0, axis=2)
    return None if bool(nz.all()) else nz


_AP_WINDOWS: dict = {}


def _ap_window(h: int, w: int) -> np.ndarray:
    """Hanning window for an h x w patch (cached; read-only)."""
    key = (int(h), int(w))
    win = _AP_WINDOWS.get(key)
    if win is None:
        win = cv2.createHanningWindow((int(w), int(h)), cv2.CV_32F)
        _AP_WINDOWS[key] = win
    return win


def _ap_patch_shift(ref_m: np.ndarray, cur_m: np.ndarray, cx: int, cy: int, s: int,
                    max_dim: int) -> Optional[tuple[float, float, float]]:
    """
    One alignment point: ``(dx, dy, response)`` in ROI pixels, where shifting
    cur by (dx, dy) aligns it to ref there (SASpro's convention, as
    _shift_image and _warp_by_dense_field take it), or None when the s x s
    patch around (cx, cy) leaves the image.

    cv2.phaseCorrelate reports how far cur's content MOVED, so the aligning
    shift is its negative; until 2026-12-06 it was used as is, which made the
    local AP warp push every patch further off instead of back.

    A plain correlation of the two same-place patches is biased toward zero
    (their cut edges and pedestal match at zero shift: about 2/3 of the true
    shift on a planet-like texture), so it only gives the first estimate and
    the response. The current patch is then cut again, sub-pixel, where the
    content now is, and the remainder is measured with each patch's mean
    removed under a Hanning window (synthetic check: slope 0.66 -> 1.00,
    RMS error 0.68 -> 0.05 px). The response is the first correlation's, so
    confidence weights and gates keep their scale.
    """
    H, W = ref_m.shape[:2]
    half = s // 2
    x0 = int(cx) - half
    y0 = int(cy) - half
    if x0 < 0 or y0 < 0 or x0 + s > W or y0 + s > H:
        return None
    rp = _downsample_mono01(ref_m[y0:y0 + s, x0:x0 + s], max_dim=max_dim)
    cp = _downsample_mono01(cur_m[y0:y0 + s, x0:x0 + s], max_dim=max_dim)
    if rp.shape != cp.shape:
        cp = cv2.resize(cp, (rp.shape[1], rp.shape[0]), interpolation=cv2.INTER_AREA)
    rp = rp.astype(np.float32, copy=False)
    (mx, my), resp = cv2.phaseCorrelate(rp, cp.astype(np.float32, copy=False))   # content move
    fx = float(s) / float(rp.shape[1])           # patch px -> ROI px (1 unless downsampled)
    fy = float(s) / float(rp.shape[0])
    if abs(mx) < 0.5 * rp.shape[1] and abs(my) < 0.5 * rp.shape[0]:
        cur32 = cur_m if cur_m.dtype == np.float32 else cur_m.astype(np.float32)
        # getRectSubPix centre of the original cut is (x0 + (s-1)/2, y0 + (s-1)/2)
        cp2 = cv2.getRectSubPix(cur32, (s, s), (x0 + (s - 1) * 0.5 + mx * fx,
                                                 y0 + (s - 1) * 0.5 + my * fy))
        cp2 = _downsample_mono01(cp2, max_dim=max_dim)
        if cp2.shape != rp.shape:
            cp2 = cv2.resize(cp2, (rp.shape[1], rp.shape[0]), interpolation=cv2.INTER_AREA)
        win = _ap_window(rp.shape[0], rp.shape[1])
        wsum = float(win.sum()) or 1.0
        a = rp - float((rp * win).sum() / wsum)
        b = cp2.astype(np.float32, copy=False)
        b = b - float((b * win).sum() / wsum)
        (ex, ey), _r2 = cv2.phaseCorrelate(a, b, win)
        if abs(ex) < 0.25 * rp.shape[1] and abs(ey) < 0.25 * rp.shape[0]:
            mx += ex
            my += ey
    return -float(mx) * fx, -float(my) * fy, float(resp)


def _ap_phase_shift(
    ref_m: np.ndarray,
    cur_m: np.ndarray,
    ap_centers: np.ndarray,
    ap_size: int,
    max_dim: int,
) -> tuple[float, float, float]:
    """
    Compute a robust global shift from multiple local AP shifts.
    Returns (dx, dy, conf) in ROI pixel units (shifting cur by it aligns it).
    conf is median of per-AP phase correlation responses.
    """
    s = int(max(16, ap_size))

    dxs = []
    dys = []
    resps = []

    for (cx, cy) in ap_centers.tolist():
        one = _ap_patch_shift(ref_m, cur_m, int(cx), int(cy), s, max_dim)
        if one is None:
            continue
        dxs.append(one[0])
        dys.append(one[1])
        resps.append(one[2])

    if not dxs:
        return 0.0, 0.0, 0.5

    dx_med = float(np.median(np.asarray(dxs, np.float32)))
    dy_med = float(np.median(np.asarray(dys, np.float32)))
    conf = float(np.median(np.asarray(resps, np.float32)))

    return dx_med, dy_med, conf

def _ap_phase_shifts_per_ap(
    ref_m: np.ndarray,
    cur_m: np.ndarray,
    ap_centers: np.ndarray,
    ap_size: int,
    max_dim: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Per-AP phase correlation shifts (NO SEARCH; see _ap_patch_shift).
    Returns arrays (ap_dx, ap_dy, ap_resp) in ROI pixels, where shifting cur by (dx,dy)
    aligns it to ref for each AP.
    """
    s = int(max(16, ap_size))
    M = int(ap_centers.shape[0])

    ap_dx = np.zeros((M,), np.float32)
    ap_dy = np.zeros((M,), np.float32)
    ap_resp = np.zeros((M,), np.float32)

    if cv2 is None or M == 0:
        ap_resp[:] = 0.5
        return ap_dx, ap_dy, ap_resp

    for j, (cx, cy) in enumerate(ap_centers.tolist()):
        one = _ap_patch_shift(ref_m, cur_m, int(cx), int(cy), s, max_dim)
        if one is None:
            ap_resp[j] = 0.0
            continue
        ap_dx[j], ap_dy[j], ap_resp[j] = one

    return ap_dx, ap_dy, ap_resp


def _ap_phase_shift_multiscale(
    ref_m: np.ndarray,
    cur_m: np.ndarray,
    ap_centers: np.ndarray,
    base_ap_size: int,
    max_dim: int,
) -> tuple[float, float, float]:
    """
    Multi-scale AP shift:
    - compute shifts at 2×, 1×, ½× AP sizes using same centers
    - combine using confidence weights (favoring coarser slightly)
    Returns (dx, dy, conf) in ROI pixels.
    """
    s2, s1, s05 = _scaled_ap_sizes(base_ap_size)

    dx2, dy2, cf2 = _ap_phase_shift(ref_m, cur_m, ap_centers, s2, max_dim)
    dx1, dy1, cf1 = _ap_phase_shift(ref_m, cur_m, ap_centers, s1, max_dim)
    dx0, dy0, cf0 = _ap_phase_shift(ref_m, cur_m, ap_centers, s05, max_dim)

    # weights: confidence * slight preference for larger scale (stability)
    w2 = max(1e-3, float(cf2)) * 1.25
    w1 = max(1e-3, float(cf1)) * 1.00
    w0 = max(1e-3, float(cf0)) * 0.85

    wsum = (w2 + w1 + w0)
    dx = (w2 * dx2 + w1 * dx1 + w0 * dx0) / wsum
    dy = (w2 * dy2 + w1 * dy1 + w0 * dy0) / wsum
    conf = float(np.clip((w2 * cf2 + w1 * cf1 + w0 * cf0) / wsum, 0.0, 1.0))

    return float(dx), float(dy), float(conf)

import struct as _struct

def _write_ser_header(f, *, width: int, height: int, frames: int, color_id: int = 0) -> None:
    """Write a minimal SER v3 header for a uint16 mono or RGB file."""
    sig = b"LUCAM-RECORDER\x00"[:14].ljust(14, b"\x00")
    # color_id: 0=MONO, 24=RGB
    # pixel_depth: 16
    # little_endian: 1
    hdr = bytearray(178)
    hdr[:14] = sig
    _struct.pack_into("<7I", hdr, 14,
        0,           # LuID
        color_id,    # ColorID
        1,           # LittleEndian
        int(width),
        int(height),
        16,          # PixelDepth
        int(frames),
    )
    f.write(bytes(hdr))


@_restores_cv2_threads
def export_aligned_ser(
    source: str | list[str] | PlanetaryFrameSource,
    out_path: str,
    analysis: AnalyzeResult,
    *,
    roi=None,
    debayer: bool = True,
    to_rgb: bool = False,
    bayer_pattern: Optional[str] = None,
    frame_indices=None,          # None = all frames, else list/array of frame indices
    apply_field_rotation: bool = True,
    apply_planet_derotation: bool = True,
    apply_local_warp: bool = True,
    planet_cx: float | None = None,
    planet_cy: float | None = None,
    center_planet: bool = False,
    derotate: bool = False,
    derotate_deg_per_min: float = 0.0,
    derotate_center=None,
    derotate_radius: float | None = None,
    derotate_axis_pa_deg: float | None = None,
    derotate_axis_tilt: float | None = None,
    derotate_fps: float = 0.0,
    derotate_planet: str = "",
    max_dim: int = 512,
    progress_cb=None,
    workers: int | None = None,
    log_cb=None,
) -> None:
    """
    Apply all analysis transforms (translation, field rotation, planet derotation,
    optional local AP warp) to every selected frame and write a uint16 SER file.

    The output SER can be loaded back into the planetary stacker and stacked
    with track_mode='off' for fast restacking without re-analysis. Planet
    rotation runs when ``derotate`` and ``apply_planet_derotation`` are both
    set (see plan_derotation); its log lines go to ``log_cb``.
    """
    source_obj = source

    if analysis is None or analysis.ref_image is None:
        raise ValueError("export_aligned_ser requires a completed AnalyzeResult.")

    flat = getattr(analysis, "flat", None)

    if getattr(analysis, "ang", None) is None:
        analysis.ang = np.zeros((int(analysis.frames_total),), dtype=np.float32)

    if workers is None:
        cpu = os.cpu_count() or 4
        workers = max(1, min(cpu, 16))

    if cv2 is not None:
        try:
            cv2.setNumThreads(1)
        except Exception:
            pass

    ref_img = analysis.ref_image.astype(np.float32, copy=False)
    track_mode = str(getattr(analysis, "track_mode", "planetary"))

    if planet_cx is None:
        planet_cx = float(getattr(analysis, "ref_cx", ref_img.shape[1] * 0.5))
    if planet_cy is None:
        planet_cy = float(getattr(analysis, "ref_cy", ref_img.shape[0] * 0.5))

    # Surface rotation center
    _surface_rot_cx: float | None = None
    _surface_rot_cy: float | None = None
    sa = getattr(analysis, "surface_anchor_rot_cx", None)
    if sa is not None:
        _surface_rot_cx = float(sa)
        _surface_rot_cy = float(getattr(analysis, "surface_anchor_rot_cy", ref_img.shape[0] * 0.5))

    # ---- Frame list ----
    n_total = int(analysis.frames_total)
    if frame_indices is None:
        indices = list(range(n_total))
    else:
        indices = [int(i) for i in frame_indices]
    _failed = getattr(analysis, "align_failed", None)
    if _failed is not None and np.asarray(_failed).shape == (n_total,):
        _failed = np.asarray(_failed, dtype=bool)
        indices = [i for i in indices if not _failed[i]]

    n_out = len(indices)
    if n_out == 0:
        raise ValueError("No frames to export.")

    # ---- Probe first frame for shape ----
    src0, owns0 = _ensure_source(source_obj, cache_items=2, flat=flat)
    try:
        first = _get_frame(
            src0, indices[0],
            roi=roi, debayer=debayer, to_float01=True,
            force_rgb=bool(to_rgb), bayer_pattern=bayer_pattern
        )
        frame_shape = first.shape
        derot_plan: Optional[DerotationPlan] = None
        if derotate and apply_planet_derotation:
            try:
                derot_plan, notes = plan_derotation(
                    src0, source_obj, analysis,
                    deg_per_min=derotate_deg_per_min,
                    center=derotate_center, radius=derotate_radius,
                    axis_pa_deg=derotate_axis_pa_deg, axis_tilt=derotate_axis_tilt,
                    center_planet=center_planet, fallback_fps=derotate_fps,
                    planet=derotate_planet,
                    roi=roi, debayer=debayer, to_rgb=bool(to_rgb), bayer_pattern=bayer_pattern,
                )
            except Exception as e:
                derot_plan, notes = None, [f"Derotation skipped: {e}"]
            if log_cb is not None:
                for line in notes:
                    log_cb(line)
    finally:
        if owns0:
            try:
                src0.close()
            except Exception:
                pass

    is_color = (len(frame_shape) == 3 and frame_shape[2] >= 3)
    color_id = 24 if is_color else 0  # RGB or MONO
    H, W = int(frame_shape[0]), int(frame_shape[1])

    # AP warp setup
    ref_m = _to_mono01(ref_img).astype(np.float32, copy=False)
    ap_centers_all = np.asarray(analysis.ap_centers, np.int32) if analysis.ap_centers is not None else None
    ap_size = int(getattr(analysis, "ap_size", 64) or 64)
    use_multiscale = bool(getattr(analysis, "ap_multiscale", False))

    # Planet derotation precompute (the grids depend only on the frame size)
    _derot_precomp = derot_plan.precompute(H, W) if derot_plan is not None else None
    if derot_plan is not None and apply_local_warp:
        try:
            ref_rot = derotated_reference_mono(
                source_obj, analysis, derot_plan, _derot_precomp, roi=roi, debayer=debayer,
                to_rgb=bool(to_rgb), bayer_pattern=bayer_pattern, planet_c=(planet_cx, planet_cy))
            if ref_rot is not None:
                ref_m = ref_rot
                if log_cb is not None:
                    log_cb(f"Reference: its {int(analysis.ref_count)} best frames averaged again, "
                           f"each turned to the reference instant first.")
        except Exception as e:
            if log_cb is not None:
                log_cb(f"Reference not re-averaged with derotation: {e}")

    # ---- Progress ----
    done_lock = threading.Lock()
    done_ct = 0

    def _bump(delta: int):
        nonlocal done_ct
        if progress_cb is None:
            return
        with done_lock:
            done_ct += int(delta)
            d = done_ct
        progress_cb(d, n_out, "Export aligned SER")

    if progress_cb:
        progress_cb(0, n_out, "Export aligned SER")

    # ---- Warp one frame ----
    def _warp_one(i: int, src) -> np.ndarray:
        img = _get_frame(
            src, int(i), roi=roi, debayer=debayer,
            to_float01=True, force_rgb=bool(to_rgb),
            bayer_pattern=bayer_pattern
        ).astype(np.float32, copy=False)

        cov = _Coverage(img.shape[0], img.shape[1])
        gdx = float(analysis.dx[int(i)]) if analysis.dx is not None else 0.0
        gdy = float(analysis.dy[int(i)]) if analysis.dy is not None else 0.0
        warped = _shift_image(img, gdx, gdy)
        cov.shift(gdx, gdy)

        # Field rotation
        if apply_field_rotation:
            ang_i = float(analysis.ang[int(i)]) if analysis.ang is not None else 0.0
            if abs(ang_i) > 1e-6:
                if track_mode == "planetary":
                    rot_cx, rot_cy = float(planet_cx), float(planet_cy)
                else:
                    if _surface_rot_cx is not None:
                        rot_cx, rot_cy = _surface_rot_cx, float(_surface_rot_cy)
                    else:
                        rot_cx, rot_cy = float(W * 0.5), float(H * 0.5)
                warped = _rotate_about(warped, rot_cx, rot_cy, ang_i)
                cov.rotate(rot_cx, rot_cy, ang_i)

        # Planet axial derotation (to the reference instant)
        if derot_plan is not None:
            warped = derot_plan.apply(warped, int(i), _derot_precomp)
            cov.derotate(derot_plan, int(i), _derot_precomp)

        # Local AP warp
        if apply_local_warp and cv2 is not None and ap_centers_all is not None and len(ap_centers_all) > 0:
            cur_m_g = _to_mono01(warped).astype(np.float32, copy=False)
            if use_multiscale:
                s2, s1, s05 = _scaled_ap_sizes(ap_size)
                def _one(s):
                    rdx, rdy, resp = _ap_phase_shifts_per_ap(ref_m, cur_m_g, ap_centers=ap_centers_all, ap_size=s, max_dim=max_dim)
                    cf = np.clip(resp.astype(np.float32, copy=False), 0.0, 1.0)
                    return rdx, rdy, cf
                rdx2, rdy2, cf2 = _one(s2)
                rdx1, rdy1, cf1 = _one(s1)
                rdx0, rdy0, cf0 = _one(s05)
                w2 = np.maximum(cf2, 1e-3) * 1.25
                w1 = np.maximum(cf1, 1e-3) * 1.00
                w0 = np.maximum(cf0, 1e-3) * 0.85
                wsum = w2 + w1 + w0
                ap_rdx = (w2*rdx2 + w1*rdx1 + w0*rdx0) / wsum
                ap_rdy = (w2*rdy2 + w1*rdy1 + w0*rdy0) / wsum
                ap_cf  = np.clip((w2*cf2 + w1*cf1 + w0*cf0) / wsum, 0.0, 1.0)
            else:
                ap_rdx, ap_rdy, ap_resp = _ap_phase_shifts_per_ap(ref_m, cur_m_g, ap_centers=ap_centers_all, ap_size=ap_size, max_dim=max_dim)
                ap_cf = np.clip(ap_resp.astype(np.float32, copy=False), 0.0, 1.0)

            keep = _reject_ap_outliers(ap_rdx, ap_rdy, ap_cf, z=3.5)
            if np.any(keep):
                dx_field, dy_field = _dense_field_from_ap_shifts(
                    warped.shape[0], warped.shape[1],
                    ap_centers_all[keep], ap_rdx[keep], ap_rdy[keep], ap_cf[keep],
                    grid=32, power=2.0, conf_floor=0.15,
                    radius=float(ap_size) * 3.0,
                )
                maps = _dense_field_maps(dx_field, dy_field)
                warped = _warp_by_dense_field(warped, dx_field, dy_field, maps=maps)
                cov.remap(*maps)

        # Edges the frame does not cover are written black (0 = no data; a
        # Tracking Off restack of this SER leaves them out) instead of a smear
        # of repeated edge pixels.
        valid = cov.valid()
        if valid is not None:
            warped = np.where(valid if warped.ndim == 2 else valid[..., None], warped, np.float32(0.0))
        return warped

    def _frame_to_uint16(warped: np.ndarray) -> bytes:
        """Convert float32 [0..1] frame to uint16 little-endian bytes, stored the
        way SER files are read: the reader turns every frame 180 degrees
        (serloader's global orientation fix), so it is turned here too. Until
        2026-12-06 it was not, and an exported SER opened upside down.
        """
        clipped = np.clip(warped[::-1, ::-1], 0.0, 1.0)
        u16 = (clipped * 65535.0).astype(np.uint16)
        if not u16.flags["C_CONTIGUOUS"]:
            u16 = np.ascontiguousarray(u16)
        return u16.tobytes()

    # ---- Write SER serially to avoid seek contention ----
    # Warp in parallel chunks, write serially in index order.
    chunk_size = max(4, int(np.ceil(n_out / float(max(1, workers) * 2))))
    idx_chunks = [indices[i:i+chunk_size] for i in range(0, n_out, chunk_size)]

    # Pre-warp chunks in parallel, collect ordered results, write serially
    chunk_results: dict[int, list[np.ndarray]] = {}

    def _warp_chunk(chunk_start: int, chunk: list[int]) -> tuple[int, list[np.ndarray]]:
        src, owns = _ensure_source(source_obj, cache_items=0, flat=flat)
        results = []
        try:
            for i in chunk:
                results.append(_warp_one(i, src))
        finally:
            if owns:
                try:
                    src.close()
                except Exception:
                    pass
        return chunk_start, results

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)

    with open(out_path, "wb") as f:
        _write_ser_header(f, width=W, height=H, frames=n_out, color_id=color_id)

        with ThreadPoolExecutor(max_workers=workers) as ex:
            # Map chunk_index -> future for ordered retrieval
            chunk_futs = [ex.submit(_warp_chunk, i * chunk_size, chunk)
                          for i, chunk in enumerate(idx_chunks)]

            # Retrieve in submission order so frames are written in sequence
            for fut in chunk_futs:
                _, warped_frames = fut.result()
                for warped in warped_frames:
                    f.write(_frame_to_uint16(warped))
                    _bump(1)

    if progress_cb:
        progress_cb(n_out, n_out, "Export aligned SER")