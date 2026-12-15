# src/setiastro/saspro/tool_cores/clahe.py
"""
CLAHE as a function: float image in, float image out.

The dialog (clahe.py), the command line, shortcuts and drops all end up here.
Needs no widget and no QApplication.
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from numba import njit

from setiastro.saspro.ops.tool_registry import Param, ToolContext, ToolSpec, register

from setiastro.saspro.tool_specs.clahe import DECL, PARAMS   # noqa: E402  (the declaration; no heavy imports)

# 16: the core below -- 8-bit CLAHE with continuous output, so 32-bit float
# data isn't posterised to 256 levels. 8: cv2's 8-bit CLAHE, which restores the
# pre-rev2 behaviour exactly.
DEFAULT_PRECISION = 16

# ----------------------- Core -----------------------
# The 16-bit plane runs our own CLAHE, not cv2's 16-bit one, which is broken.
# cv2 at 16 bits (65536 bins) hands each tile's clipped excess back as whole
# counts, one per bin at a stride of 65536 // excess starting from bin 0;
# once a tile holds more than ~32768 pixels the stride drops to 1, the excess
# piles into the lower half of the histogram and roughly doubles that tile's
# brightness, and the background breaks up into tile-sized grey blotches (a
# 4129x3000 frame: fine at a 20x20 grid, haywire at 19x19, i.e. from about
# 161 px tiles). Its clip limit is dead as well: the cap is
# max(int(clip * area / 65536), 1), the same count for every clip from 0.1
# to ~5.5 at 128 px tiles.
# So the 16-bit plane is cv2's 8-bit CLAHE without the 8-bit steps: the same
# 256-bin histograms of round(255 v), clip limit, excess redistribution,
# tiles, padding and bilinear tile blend, but the LUTs stay float and each
# pixel's own value is read off them by linear interpolation between levels.
# At the 256 levels it equals cv2 at 8 bits before cv2 rounds, so it looks
# and responds to the clip limit like 8-bit mode, minus the posterisation.
_LEVELS = 256


@njit(nogil=True, cache=True)
def _clahe16_luts(src, t0, t1, nx, th, tw, cap, luts):
    """LUTs of tiles t0..t1-1 (row-major) of the padded uint8 plane, built as
    cv2's 8-bit CLAHE builds them -- clip at a whole-count cap, give every bin
    excess // 256 and the remainder one count per bin at cv2's stride from
    bin 0 -- with the CDF scaled to 0..255 but not rounded."""
    hist = np.empty(256, np.int64)
    scale = 255.0 / (th * tw)
    for t in range(t0, t1):
        ty = t // nx
        tx = t - ty * nx
        hist[:] = 0
        for y in range(ty * th, (ty + 1) * th):
            for x in range(tx * tw, (tx + 1) * tw):
                hist[src[y, x]] += 1
        if cap > 0:
            clipped = 0
            for i in range(256):
                if hist[i] > cap:
                    clipped += hist[i] - cap
                    hist[i] = cap
            batch = clipped // 256
            residual = clipped - batch * 256
            for i in range(256):
                hist[i] += batch
            if residual > 0:
                step = max(256 // residual, 1)
                i = 0
                while i < 256 and residual > 0:
                    hist[i] += 1
                    residual -= 1
                    i += step
        cum = 0
        for i in range(256):
            cum += hist[i]
            luts[ty, tx, i] = cum * scale


@njit(nogil=True, cache=True)
def _clahe16_rows(p, out, y0, y1, luts, r1, r2, ya, ax, bx, xa):
    """Output rows y0..y1-1: each pixel's value 255 p read off the four nearest
    tile LUTs, linearly between levels, then blended bilinearly as cv2 does."""
    W = p.shape[1]
    for y in range(y0, y1):
        up = luts[r1[y]]
        dn = luts[r2[y]]
        wy = ya[y]
        for x in range(W):
            v = p[y, x] * 255.0
            k = int(v)
            if k > 254:
                k = 254
            f = v - k
            a = ax[x]
            b = bx[x]
            wx = xa[x]
            ua = up[a, k] + (up[a, k + 1] - up[a, k]) * f
            ub = up[b, k] + (up[b, k + 1] - up[b, k]) * f
            da = dn[a, k] + (dn[a, k + 1] - dn[a, k]) * f
            db = dn[b, k] + (dn[b, k + 1] - dn[b, k]) * f
            out[y, x] = ((ua * (1.0 - wx) + ub * wx) * (1.0 - wy)
                         + (da * (1.0 - wx) + db * wx) * wy) / 255.0


def _clahe16_cap(clip_limit: float, area: int) -> int:
    """Per-bin clip limit in counts, as cv2 sets it (0 = no clipping)."""
    if clip_limit <= 0:
        return 0
    return max(int(float(clip_limit) * area / _LEVELS), 1)


def _split(n: int, parts: int) -> list[tuple[int, int]]:
    parts = max(1, min(int(parts), int(n)))
    edges = np.linspace(0, n, parts + 1).astype(int)
    return [(int(a), int(b)) for a, b in zip(edges[:-1], edges[1:]) if b > a]


def _clahe16(plane01: np.ndarray, clip_limit: float, tile_grid_size: tuple) -> np.ndarray:
    """CLAHE of a 0..1 float plane: 8-bit CLAHE without the 8-bit steps;
    float32 0..1 out."""
    p = np.nan_to_num(np.asarray(plane01, dtype=np.float32),
                      nan=0.0, posinf=1.0, neginf=0.0)
    np.clip(p, 0.0, 1.0, out=p)
    q = (p * 255.0 + 0.5).astype(np.uint8)
    H, W = q.shape
    nx, ny = int(tile_grid_size[0]), int(tile_grid_size[1])
    # cv2's tiling: a plane that doesn't divide into the grid is extended by
    # reflection on both axes (by a whole tile on an axis that does divide).
    if W % nx or H % ny:
        src = cv2.copyMakeBorder(q, 0, ny - H % ny, 0, nx - W % nx,
                                 cv2.BORDER_REFLECT_101)
    else:
        src = q
    th, tw = src.shape[0] // ny, src.shape[1] // nx
    cap = _clahe16_cap(clip_limit, th * tw)

    # interpolation weights, as cv2 computes them (float32)
    txf = np.arange(W, dtype=np.float32) * np.float32(1.0 / tw) - np.float32(0.5)
    kx = np.floor(txf).astype(np.int64)
    xa = (txf - kx).astype(np.float64)
    ax = np.maximum(kx, 0)
    bx = np.minimum(kx + 1, nx - 1)
    tyf = np.arange(H, dtype=np.float32) * np.float32(1.0 / th) - np.float32(0.5)
    t1 = np.floor(tyf).astype(np.int64)
    ya = (tyf - t1).astype(np.float64)
    r1 = np.maximum(t1, 0)
    r2 = np.minimum(t1 + 1, ny - 1)

    # Serial nogil kernels on a thread pool: numba's parallel layer must not
    # be entered from several threads.
    out = np.empty((H, W), np.float32)
    luts = np.empty((ny, nx, _LEVELS), np.float32)
    workers = max(1, os.cpu_count() or 1)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(lambda c: _clahe16_luts(src, c[0], c[1], nx, th, tw, cap, luts),
                      _split(nx * ny, workers)))
        list(pool.map(lambda c: _clahe16_rows(p, out, c[0], c[1], luts, r1, r2,
                                              ya, ax, bx, xa),
                      _split(H, workers)))
    return out


def _clahe_plane(plane01: np.ndarray, clip_limit: float, tile_grid_size: tuple,
                 precision: int) -> np.ndarray:
    """CLAHE on a single 0..1 float plane at 8- or 16-bit precision."""
    if int(precision) >= 16:
        return _clahe16(plane01, clip_limit, tile_grid_size)
    c = cv2.createCLAHE(clipLimit=float(clip_limit),
                        tileGridSize=(int(tile_grid_size[0]), int(tile_grid_size[1])))
    p = np.clip(np.asarray(plane01, dtype=np.float32), 0.0, 1.0)
    q = (p * 255.0 + 0.5).astype(np.uint8)
    return c.apply(q).astype(np.float32) / 255.0


def apply_clahe(image: np.ndarray, clip_limit: float = 2.0, tile_grid_size: tuple = (8, 8),
                precision: int | None = None) -> np.ndarray:
    if image is None:
        raise ValueError("image is None")
    prec = DEFAULT_PRECISION if precision is None else int(precision)
    prec = 16 if prec >= 16 else 8

    arr = np.asarray(image, dtype=np.float32)
    arr = np.clip(arr, 0.0, 1.0)
    was_hw1 = (arr.ndim == 3 and arr.shape[2] == 1)

    if arr.ndim == 3 and arr.shape[2] not in (1, 3):
        raise ValueError(f"CLAHE expects mono or 3-channel RGB, got shape {arr.shape}")

    if arr.ndim == 3 and arr.shape[2] == 3:
        if prec >= 16:
            # float32 LAB keeps a/b untouched and L at full precision
            lab = cv2.cvtColor(np.ascontiguousarray(arr), cv2.COLOR_RGB2LAB)
            L = lab[:, :, 0] * (1.0 / 100.0)
            lab[:, :, 0] = _clahe_plane(L, clip_limit, tile_grid_size, 16) * 100.0
            enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        else:
            lab = cv2.cvtColor((arr * 255.0).astype(np.uint8), cv2.COLOR_RGB2LAB)
            l, a, b = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=tuple(tile_grid_size))
            cl = clahe.apply(l)
            limg = cv2.merge((cl, a, b))
            enhanced = cv2.cvtColor(limg, cv2.COLOR_LAB2RGB).astype(np.float32) / 255.0
        return np.clip(enhanced, 0.0, 1.0)

    mono = arr if arr.ndim == 2 else arr[:, :, 0]
    cl = _clahe_plane(mono, clip_limit, tile_grid_size, prec)
    cl = np.clip(cl, 0.0, 1.0)
    if was_hw1:
        cl = cl[..., None]
    return cl


def tile_grid_from_px(tile_px: int, hw: tuple) -> tuple[int, int]:
    """
    Convert desired tile size (pixels) into OpenCV tileGridSize=(n,n) where n is
    the number of tiles across the *min dimension*.

    n is scale invariant: computing it from the full-resolution shape and reusing
    it on a downsampled proxy keeps the preview faithful to the applied result.
    """
    h, w = int(hw[0]), int(hw[1])
    s = float(min(h, w))
    tile_px = max(8, int(tile_px))
    n = int(round(s / float(tile_px)))
    n = max(2, min(n, 128))
    return (n, n)


def resolve_grid_from_preset(p: dict, hw: tuple) -> tuple[int, int]:
    """Preset -> tileGridSize, honouring legacy tile-count presets unchanged.
    No tile setting at all means the dialog's default, 128 px tiles."""
    p = p or {}
    if "tile_px" in p or "tile" not in p:
        return tile_grid_from_px(int(p.get("tile_px", 128)), hw)
    tile = int(p["tile"])
    tile = max(2, min(tile, 128))
    return (tile, tile)


def preset_precision(p: dict) -> int:
    try:
        v = int((p or {}).get("precision", DEFAULT_PRECISION))
    except Exception:
        v = DEFAULT_PRECISION
    return 16 if v >= 16 else 8


def preset_blend(p: dict) -> float:
    """0..1 blend, accepting 0..1 or percent-style presets."""
    try:
        blend = float((p or {}).get("blend", 1.0))
    except Exception:
        blend = 1.0
    if blend > 1.0:
        blend = blend / 100.0
    return float(np.clip(blend, 0.0, 1.0))




def resolve_params(preset: dict | None) -> dict:
    """
    The full parameter set a preset means, in the schema the tool has always
    recorded: old presets carry "tile" (tiles across), new ones "tile_px".
    No tile setting at all means the dialog's default, tile_px 128.
    """
    p = preset or {}
    out = {"clip_limit": float(p.get("clip_limit", 2.0))}
    if "tile_px" in p or "tile" not in p:
        out["tile_px"] = int(p.get("tile_px", 128))
    else:
        out["tile"] = int(p["tile"])
    out["blend"] = float(preset_blend(p))
    out["precision"] = int(preset_precision(p))
    return out


def clahe_array(image: np.ndarray, p: dict) -> np.ndarray:
    """CLAHE at full resolution with a preset (no blend, no mask), clipped to 0..1."""
    grid = resolve_grid_from_preset(p, image.shape[:2])
    out = apply_clahe(image, clip_limit=float(p.get("clip_limit", 2.0)), tile_grid_size=grid,
                      precision=preset_precision(p))
    return np.clip(out, 0.0, 1.0).astype(np.float32, copy=False)


def mix_with_base(base: np.ndarray, out: np.ndarray, blend: float) -> np.ndarray:
    """The global blend (always applied, even at 1.0, as before). `base` has out's layout."""
    return np.clip(base * (1.0 - blend) + out * blend, 0.0, 1.0)


def core(image: np.ndarray, preset: dict, tc: ToolContext) -> np.ndarray:
    p = resolve_params(preset)
    base = np.clip(np.asarray(image, dtype=np.float32), 0.0, 1.0)
    return mix_with_base(base, clahe_array(base, p), p["blend"]).astype(np.float32, copy=False)


core.resolve_params = resolve_params


def step_name(p: dict, masked: bool) -> str:
    return "CLAHE"


def describe(p: dict, tc: ToolContext, masked: bool) -> None:
    from setiastro.saspro.console_lines import _describe_clahe
    if "hw" not in tc.info:      # the caller that applied it fills these in; nothing to describe otherwise
        return
    q = resolve_params(p)
    hw = tc.info["hw"]
    _describe_clahe(hw, bool(tc.info["is_rgb"]), q["clip_limit"], resolve_grid_from_preset(q, hw),
                    q["precision"], q["blend"], tc.info.get("mask_name") if masked else None,
                    q.get("tile_px"))


def blend_active_mask(doc, base: np.ndarray, out: np.ndarray):
    """
    The tool's own mask rule (mean of RGB masks, normalised, nearest-resized, no
    opacity), then the clipped blend toward `base`. Returns (out, mask_or_None).
    """
    from setiastro.saspro.widgets.image_utils import extract_mask_resized
    H, W = out.shape[:2]
    m = extract_mask_resized(doc, H, W)
    if m is None:
        return out, None
    if out.ndim == 3:
        M = np.repeat(m[:, :, None], out.shape[2], axis=2).astype(np.float32)
        return np.clip(base * (1.0 - M) + out * M, 0.0, 1.0), m
    return np.clip(base * (1.0 - m) + out * m, 0.0, 1.0), m


def apply_to_document(doc, preset: dict | None) -> None:
    """Shortcuts, drops, replay and the command line."""
    from setiastro.saspro.ops.apply_result import apply_result
    if doc is None or getattr(doc, "image", None) is None:
        raise RuntimeError("Document has no image.")
    img = np.asarray(doc.image)
    p = resolve_params(preset)
    # Normalise into [0..1] first (integer documents by their dtype maximum).
    base = img.astype(np.float32, copy=False)
    if img.dtype.kind in "ui":
        base = base / max(1.0, float(np.iinfo(img.dtype).max))
    else:
        base = np.clip(base, 0.0, 1.0)
    tc = ToolContext()
    out = core(base, preset, tc)
    out, m = blend_active_mask(doc, base, out)
    tc.info.update(hw=out.shape[:2], is_rgb=out.ndim == 3 and out.shape[2] == 3,
                   mask_name=_mask_name(doc) if m is not None else None)
    apply_result(doc, out.astype(np.float32, copy=False), spec=SPEC, params=p, tc=tc,
                 masked=m is not None)


def _mask_name(doc):
    try:
        mid = getattr(doc, "active_mask_id", None)
        layer = (getattr(doc, "masks", {}) or {}).get(mid) if mid else None
        return (getattr(layer, "name", None) or "mask") if layer is not None else None
    except Exception:
        return None


def run(doc, preset: dict, ctx) -> None:
    p = dict(preset)
    if "precision" in p:
        p["precision"] = int(p["precision"])
    apply_to_document(doc, p)


SPEC = DECL.bind(core=core, step_name=step_name, describe=describe, run=run)
