# src/setiastro/saspro/tool_cores/background_neutral.py
"""
Background Neutralization as a function: float RGB image in, float image out.

The dialog, the command line, shortcuts and drops all end up here. Needs no
widget and no QApplication. (The sample-box search and the neutralization
live in this module; backgroundneutral.py re-exports them for other tools.)
"""
from __future__ import annotations

import numpy as np

from setiastro.saspro.ops.tool_registry import Param, ToolContext, ToolFailed, ToolSpec, register
from setiastro.saspro.widgets.image_utils import run_row_blocks, rgb_mean_f32

from setiastro.saspro.tool_specs.background_neutral import DECL, PARAMS   # noqa: E402  (the declaration; no heavy imports)


# ----------------------------
# Core neutralization function
# ----------------------------
def _remove_channel_pedestal(img_rgb01: np.ndarray, info: dict | None = None) -> np.ndarray:
    """
    Remove a per-channel pedestal using the whole image:
        out[...,c] = out[...,c] - min(out[...,c])
    Assumes float32-ish data; returns float32 clipped to [0,1].
    """
    out = img_rgb01.astype(np.float32, copy=True)

    # Per-channel nanmin (np.nanmin is np.fmin.reduce for float arrays); a
    # min of block minima is the same min. Then subtract + clip in place.
    # Row blocks on threads, identical to the whole-array expressions.
    parts = []

    def _block_min(r0, r1):
        parts.append(np.fmin.reduce(out[r0:r1].reshape(-1, 3), axis=0))

    run_row_blocks(out.shape[0], _block_min)
    mins = np.fmin.reduce(np.stack(parts), axis=0).astype(np.float32)  # (3,)
    # If a channel is all-NaN, nanmin returns NaN; guard it:
    mins = np.where(np.isfinite(mins), mins, 0.0).astype(np.float32)
    if info is not None:
        info["pedestal"] = mins.copy()
    m3 = mins.reshape(1, 1, 3)

    def _sub_clip(r0, r1):
        blk = out[r0:r1]
        blk -= m3
        np.clip(blk, 0.0, 1.0, out=blk)

    run_row_blocks(out.shape[0], _sub_clip)
    return out


def background_neutralize_rgb(
    img: np.ndarray,
    rect_xywh: tuple[int, int, int, int],
    mode: str = "pivot1",
    *,
    remove_pedestal: bool = True,
    info: dict | None = None,
) -> np.ndarray:
    """
    ...
    Step 0 (optional): whole-image pedestal removal (per-channel)

    info: optional dict the function fills with the numbers it used (rect,
    pedestal, box medians, target, gains), for the process console.
    """
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError("Background Neutralization requires a 3-channel RGB image.")

    # Step 0: pedestal removal on the WHOLE image (optional)
    out = _remove_channel_pedestal(img, info) if remove_pedestal else img.astype(np.float32, copy=True)

    # Resolve sample rect (use pedestal-free image for medians)
    h, w, _ = out.shape
    x, y, rw, rh = rect_xywh
    x = max(0, min(int(x), w - 1))
    y = max(0, min(int(y), h - 1))
    rw = max(1, min(int(rw), w - x))
    rh = max(1, min(int(rh), h - y))

    sample = out[y:y + rh, x:x + rw, :]
    m = np.median(sample, axis=(0, 1)).astype(np.float32)  # (3,)
    t = float(np.mean(m))

    eps = 1e-8

    if mode == "offset":
        delta = (t - m).reshape(1, 1, 3)

        # cap deltas so we cannot clip
        ch_min = out.reshape(-1, 3).min(axis=0)
        ch_max = out.reshape(-1, 3).max(axis=0)
        delta = np.clip(
            delta,
            (-ch_min + 0.0).reshape(1, 1, 3),
            (1.0 - ch_max).reshape(1, 1, 3)
        )

        return np.clip(out + delta, 0.0, 1.0).astype(np.float32, copy=False)

    # pivot around 1.0 scaling (highlight-protect)
    denom = np.maximum(1.0 - m, eps)         # (3,)
    g = (1.0 - t) / denom                    # (3,)
    g = np.clip(g, 0.0, 10.0)                # sanity cap
    if info is not None:
        info.update(rect=(x, y, rw, rh), box_median=m.copy(), target=t,
                    gain=np.asarray(g, dtype=np.float64).copy(),
                    pedestal_removed=bool(remove_pedestal))

    g3 = g.reshape(1, 1, 3)

    # out = clip(1 - (1 - out) * g, 0, 1): in place, row blocks on threads
    def _pivot(r0, r1):
        blk = out[r0:r1]
        np.subtract(1.0, blk, out=blk)
        blk *= g3
        np.subtract(1.0, blk, out=blk)
        np.clip(blk, 0.0, 1.0, out=blk)

    run_row_blocks(out.shape[0], _pivot)
    return out



# ------------------------------------
# Auto background finder (SASv2 logic)
# ------------------------------------
# Seed for the random downhill starts in _find_best_patch_center. The search
# used the global numpy RNG, so one image could get a different background box
# on every call (six calls on a 30 MP master gave six boxes whose medians
# differed by up to 16%), and a White Balance preview and its Apply disagreed.
# A private RandomState keeps the same multi-start search, makes it
# repeatable, and stops it consuming the process-wide RNG (and makes it safe
# to call from several threads at once).
_PATCH_SEARCH_SEED = 0


def _find_best_patch_center(lum: np.ndarray) -> tuple[int, int]:
    """Port of your downhill-walk tile search (works on a luminance plane)."""
    h, w = lum.shape
    th, tw = h // 10, w // 10

    # 10x10 tile medians. Tile (i, j) spans rows [i*th, (i+1)*th) and columns
    # [j*tw, (j+1)*tw); the last row and column of tiles run to the image edge.
    # One exact median per tile, on threads (np.median's partition releases
    # the GIL), instead of a transposed whole-image copy and a serial median.
    meds = np.zeros((10, 10), dtype=np.float32)

    def _tile_rows(i0, i1):
        for i in range(i0, i1):
            y0 = i * th
            y1 = (i + 1) * th if i < 9 else h
            for j in range(10):
                x0 = j * tw
                x1 = (j + 1) * tw if j < 9 else w
                meds[i, j] = np.median(lum[y0:y1, x0:x1])

    run_row_blocks(10, _tile_rows, block=1)

    idxs = np.argsort(meds.flatten())[:2]

    rng = np.random.RandomState(_PATCH_SEARCH_SEED)
    finals = []
    for idx in idxs:
        ti, tj = divmod(int(idx), 10)
        y0, x0 = ti * th, tj * tw
        y1 = (ti + 1) * th if ti < 9 else h
        x1 = (tj + 1) * tw if tj < 9 else w
        for _ in range(200):
            y = rng.randint(y0, y1)
            x = rng.randint(x0, x1)
            while True:
                mv, mpos = lum[y, x], (y, x)
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        if dy == 0 and dx == 0:
                            continue
                        ny, nx = y + dy, x + dx
                        if 0 <= ny < h and 0 <= nx < w and lum[ny, nx] < mv:
                            mv, mpos = lum[ny, nx], (ny, nx)
                if mpos == (y, x):
                    break
                y, x = mpos
            finals.append((y, x))

    best_val = np.inf
    best_pt = (h // 2, w // 2)
    for (y, x) in finals:
        y0 = max(0, y - 25); y1 = min(h, y + 25)
        x0 = max(0, x - 25); x1 = min(w, x + 25)
        m = np.median(lum[y0:y1, x0:x1])
        if m < best_val:
            best_val, best_pt = m, (y, x)
    return best_pt



def auto_rect_box(img_rgb: np.ndarray, box: int = 50, margin: int = 100) -> tuple[int, int, int, int]:
    """
    Find a robust box×box background rectangle (>= margin px margins) in image space.
    Returns (x, y, w, h).

    Notes:
      - img_rgb must be HxWx3 float/uint in any range (we only use relative luminance).
      - box is clamped so it always fits within the image + margins.
    """
    if img_rgb.ndim != 3 or img_rgb.shape[2] != 3:
        raise ValueError("Auto background finder expects a 3-channel RGB image.")

    H, W, _ = img_rgb.shape
    box = int(box)

    # Clamp box so it fits inside the image after margins.
    # Ensure at least 10px and at least 1px interior.
    max_box_w = max(10, W - 2 * margin - 2)
    max_box_h = max(10, H - 2 * margin - 2)
    max_box = max(10, min(max_box_w, max_box_h))
    box = int(np.clip(box, 10, max_box))

    half = box // 2

    # Luminance proxy
    lum = rgb_mean_f32(img_rgb)

    # Your existing routine (assumed to return (cy, cx) in image coords)
    cy, cx = _find_best_patch_center(lum)

    # Keep center far enough from edges so the full box fits
    min_cx, max_cx = margin + half, W - (margin + half)
    min_cy, max_cy = margin + half, H - (margin + half)
    cx = int(np.clip(cx, min_cx, max_cx))
    cy = int(np.clip(cy, min_cy, max_cy))

    # Refine around the center.
    # Step scales with box so the search is meaningful at different sizes.
    step = max(4, half // 2)  # e.g. 50->12, 80->20, 30->7
    best_val = np.inf
    ty, tx = cy, cx

    for dy in (-step, 0, +step):
        for dx in (-step, 0, +step):
            y = int(np.clip(cy + dy, min_cy, max_cy))
            x = int(np.clip(cx + dx, min_cx, max_cx))
            y0, y1 = y - half, y - half + box
            x0, x1 = x - half, x - half + box

            # Safety (should already be safe due to clamping, but keep it robust)
            if y0 < 0 or x0 < 0 or y1 > H or x1 > W:
                continue

            m = float(np.median(lum[y0:y1, x0:x1]))
            if m < best_val:
                best_val, ty, tx = m, y, x

    # Top-left anchored rect, exact box size
    x0 = int(tx - half)
    y0 = int(ty - half)

    # Final clamp (again, belt + suspenders)
    x0 = int(np.clip(x0, margin, W - margin - box))
    y0 = int(np.clip(y0, margin, H - margin - box))

    return (x0, y0, box, box)


def auto_rect_50x50(img_rgb: np.ndarray) -> tuple[int, int, int, int]:
    """Backward-compatible wrapper."""
    return auto_rect_box(img_rgb, box=50, margin=100)



# ----------------------------
# The tool
# ----------------------------
def resolve_params(preset: dict | None) -> dict:
    """The full parameter set a preset means (mode, and the normalised box for rect mode)."""
    p = dict(preset or {})
    mode = (p.get("mode") or "auto").lower()
    rn = p.get("rect_norm", None)
    return dict(mode=mode, rect_norm=(list(rn) if rn is not None and not isinstance(rn, str) else rn))


def core(image: np.ndarray, preset: dict, tc: ToolContext) -> np.ndarray:
    """
    `preset` may also carry `rect_px` = (x, y, w, h) in image pixels: the dialog's
    drawn box, used as is instead of converting a normalised rectangle.
    """
    preset = dict(preset or {})
    mode = (preset.get("mode") or "auto").lower()

    base = np.asarray(image).astype(np.float32, copy=False)
    if base.size == 0:
        raise ValueError("Empty image.")

    # Defensive normalization (should already be [0,1] in SASpro)
    maxv = float(np.nanmax(base))
    if maxv > 1.0 and np.isfinite(maxv):
        base = base / maxv

    if base.ndim != 3 or base.shape[2] != 3:
        raise ValueError("Background Neutralization currently supports RGB images.")

    if preset.get("rect_px") is not None:
        rect = tuple(int(v) for v in preset["rect_px"])
        how = "drawn box"
    elif mode == "rect":
        rn = preset.get("rect_norm", None)

        # IMPORTANT: don't do `if not rn` because rn may be a numpy array
        if rn is None:
            raise ValueError("rect mode requires rect_norm=[x,y,w,h] in normalized coords.")

        # Coerce array-like -> list
        try:
            rn = list(rn)
        except Exception:
            raise ValueError("rect_norm must be an iterable of 4 numbers.")

        if len(rn) != 4:
            raise ValueError("rect mode requires rect_norm=[x,y,w,h] (len==4).")

        H, W, _ = base.shape
        x = int(np.clip(float(rn[0]), 0.0, 1.0) * W)
        y = int(np.clip(float(rn[1]), 0.0, 1.0) * H)
        w = int(np.clip(float(rn[2]), 0.0, 1.0) * W)
        h = int(np.clip(float(rn[3]), 0.0, 1.0) * H)
        rect = (x, y, max(w, 1), max(h, 1))
        how = "preset box"
    else:
        rect = auto_rect_50x50(base)
        how = "automatic 50×50 darkest-sky search"

    bn_info: dict = {}
    out = background_neutralize_rgb(base, rect, info=bn_info)
    tc.info["bn_info"] = bn_info
    tc.info["how"] = how
    return out


core.resolve_params = resolve_params


def step_name(p: dict, masked: bool) -> str:
    return "Background Neutralization"


def describe(p: dict, tc: ToolContext, masked: bool) -> None:
    """Process-console lines for one Apply (the console lives with the dialog module)."""
    from setiastro.saspro.console_lines import _describe_bn
    _describe_bn(tc.info.get("bn_info", {}), tc.info.get("how", ""), masked)


def _check_cli(doc, p: dict) -> None:
    """The command line's up-front checks, with its own messages."""
    a = np.asarray(doc.image)
    if not (a.ndim == 3 and a.shape[2] >= 3):
        raise ToolFailed("Background Neutralization needs a colour image; this one is mono")
    if str(p.get("mode") or "auto").lower() == "rect" and p.get("rect_norm") is None:
        raise ToolFailed("Background Neutralization: --mode rect needs --rect [x, y, width, height]")
    r = p.get("rect_norm")
    if r is not None:
        if not (isinstance(r, (list, tuple)) and len(r) == 4
                and all(isinstance(c, (int, float)) and 0.0 <= c <= 1.0 for c in r)):
            raise ToolFailed("Background Neutralization: --rect must be [x, y, width, height], each 0..1")


def _run(doc, p, ctx) -> None:
    _check_cli(doc, p)
    from setiastro.saspro.ops.apply_result import run_core_on_document
    from setiastro.saspro.ops.tool_registry import context_from_legacy
    run_core_on_document(SPEC, doc, p, context_from_legacy(ctx), main=getattr(ctx, "main", None))


SPEC = DECL.bind(core=core, step_name=step_name, describe=describe, run=_run)
