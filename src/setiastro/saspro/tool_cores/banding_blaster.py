# src/setiastro/saspro/tool_cores/banding_blaster.py
"""
Banding Blaster as a function: float image in, float image out.

The pure math (banding_offsets and friends) lives here; banding_blaster.py
(the dialog) re-exports it. Needs no widget and no QApplication.
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from setiastro.saspro.ops.tool_registry import Param, ToolContext, ToolSpec, register
from setiastro.saspro.widgets.image_utils import (
    to_float01 as _to_float01, extract_mask_resized as _mask_resized, blend_with_mask as _blend_with_mask)

COMMAND_ID = "banding_blaster"
STEP_NAME = "Banding Blaster"

DEFAULTS = {
    "direction": "horizontal",      # rows (Canon DSLR); "vertical" = columns
    "amount": 1.0,                  # 0..4; 1 = each row's median to the global
    "protect_highlights": True,
    "sigma": 1.0,                   # 0.01..5, robust sigmas above the median
}
AMOUNT_RANGE = (0.0, 4.0)
SIGMA_RANGE = (0.01, 5.0)


# ─────────────────────────────────────────────────────────────────────────
# Presets
# ─────────────────────────────────────────────────────────────────────────
def _as_bool(v, default: bool) -> bool:
    if v is None:
        return default
    if isinstance(v, str):
        return v.strip().lower() in ("1", "true", "yes", "on")
    return bool(v)


def _clamped(v, default: float, lo: float, hi: float) -> float:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return default
    if not np.isfinite(f):
        return default
    return float(min(max(f, lo), hi))


def normalize_preset(p: dict | None) -> dict:
    """Any preset (shortcut, bundle, script, CLI) as the four canonical keys,
    with defaults filled in and values clamped to the dialog's ranges."""
    p = dict(p or {})
    d = str(p.get("direction", p.get("dir", DEFAULTS["direction"])) or "").strip().lower()
    return {
        "direction": "vertical" if d.startswith(("v", "col")) else "horizontal",
        "amount": _clamped(p.get("amount", DEFAULTS["amount"]), DEFAULTS["amount"], *AMOUNT_RANGE),
        "protect_highlights": _as_bool(p.get("protect_highlights", p.get("protect")),
                                       DEFAULTS["protect_highlights"]),
        "sigma": _clamped(p.get("sigma", DEFAULTS["sigma"]), DEFAULTS["sigma"], *SIGMA_RANGE),
    }


def describe_preset(p: dict) -> str:
    p = normalize_preset(p)
    prot = f"protect sigma={p['sigma']:.2f}" if p["protect_highlights"] else "no protection"
    return f"{p['direction']}, amount={p['amount']:.2f}, {prot}"


# ─────────────────────────────────────────────────────────────────────────
# Pure math (no Qt)
# ─────────────────────────────────────────────────────────────────────────
def _workers() -> int:
    return max(1, min(os.cpu_count() or 1, 16))


def _masked_row_medians(rows: np.ndarray, threshold: float, fallback: float) -> np.ndarray:
    """Median of each row over the pixels <= threshold; rows with none get
    fallback. The same expressions as the original port, so the same numbers:
    sort each row, survivors are its first n_below values."""
    H, W = rows.shape
    n_below = (rows <= threshold).sum(axis=1)
    srt = np.sort(rows, axis=1)
    half = n_below // 2
    r = np.arange(H)
    idx_hi = np.clip(half, 1, W - 1)
    idx_lo = idx_hi - 1
    med_odd = srt[r, np.clip(half, 0, W - 1)]
    med_even = 0.5 * (srt[r, idx_lo] + srt[r, idx_hi])
    odd = (n_below & 1).astype(bool)
    zero = n_below == 0
    med = np.where(zero, fallback, np.where(odd, med_odd, med_even))
    return med.astype(np.float32, copy=False)


def _row_medians(rows: np.ndarray, threshold: float | None, fallback: float,
                 pool: ThreadPoolExecutor | None) -> np.ndarray:
    """Per-row medians of a C-contiguous 2-D array, in blocks of rows on the
    pool (np.sort and np.median release the GIL)."""
    n = rows.shape[0]
    if threshold is None:
        def one(blk):
            return np.median(blk, axis=1).astype(np.float32, copy=False)
    else:
        def one(blk):
            return _masked_row_medians(blk, threshold, fallback)
    if pool is None or n < 64:
        return one(rows)
    step = max(16, -(-n // (_workers() * 4)))
    blocks = [rows[i:i + step] for i in range(0, n, step)]
    return np.concatenate(list(pool.map(one, blocks)))


def _channels(a: np.ndarray) -> int:
    return 1 if a.ndim == 2 else a.shape[2]


def banding_offsets(image: np.ndarray, *, protect_highlights: bool = True,
                    sigma: float = 1.0, direction: str = "horizontal",
                    channels=None) -> np.ndarray:
    """What Amount 1.0 adds to each row (column, for vertical) of each
    channel: global median minus that row's median. float32, shape (C, N).

    channels: the colour channels to correct (None = all); the others get
    zero offsets. A mono image is always corrected.
    The input is read as float32 clipped to [0, 1], as the correction is."""
    img = np.asarray(image, dtype=np.float32)
    if img.ndim not in (2, 3):
        raise ValueError(f"Unsupported image shape: {img.shape}")
    vertical = str(direction).lower().startswith("v")
    n_ch = _channels(img)
    todo = (list(range(n_ch)) if (channels is None or img.ndim == 2)
            else [c for c in channels if 0 <= c < n_ch])

    def measure(c):
        # The channel in its original orientation, so its sums run in the
        # same order as the original's and give the same float32 result.
        src = img if img.ndim == 2 else img[..., c]
        ch = np.ascontiguousarray(np.clip(src, 0.0, 1.0))
        gmed = float(np.median(ch))
        # Robust sigma as Georg's script has it: 1.4826 * MEAN |x - median|
        robust_sigma = float(1.4826 * np.mean(np.abs(ch - gmed)))
        thr = gmed + sigma * robust_sigma if (protect_highlights and robust_sigma > 0.0) else None
        rows = np.ascontiguousarray(ch.T) if vertical else ch
        return rows, thr, gmed

    out = np.zeros((n_ch, img.shape[1] if vertical else img.shape[0]), np.float32)
    with ThreadPoolExecutor(max_workers=_workers()) as pool:
        measured = list(pool.map(measure, todo))                    # channels at once
        for c, (rows, thr, gmed) in zip(todo, measured):
            out[c] = gmed - _row_medians(rows, thr, gmed, pool)     # float32, as the original has it
    return out


def apply_banding_offsets(image: np.ndarray, offsets: np.ndarray, amount: float,
                          direction: str = "horizontal") -> np.ndarray:
    """image clipped to [0, 1], plus offsets * amount along rows (or columns),
    clipped again. Same shape as image, float32."""
    out = np.clip(np.asarray(image, dtype=np.float32), 0.0, 1.0)
    vertical = str(direction).lower().startswith("v")
    for c in range(_channels(out)):
        fix = (offsets[c] * amount).astype(np.float32, copy=False)
        fix = fix[None, :] if vertical else fix[:, None]
        if out.ndim == 2:
            out += fix
        else:
            out[..., c] += fix
    np.clip(out, 0.0, 1.0, out=out)
    return out


def reduce_banding(image: np.ndarray, *, amount: float = 1.0,
                   protect_highlights: bool = True, sigma: float = 1.0,
                   direction: str = "horizontal", channels=None) -> np.ndarray:
    """The whole correction in one call (Blemish Blaster's Banding mode
    calls this too)."""
    off = banding_offsets(image, protect_highlights=protect_highlights,
                          sigma=sigma, direction=direction, channels=channels)
    return apply_banding_offsets(image, off, amount, direction)


def _offsets_for(src: np.ndarray, p: dict) -> np.ndarray:
    return banding_offsets(src, protect_highlights=p["protect_highlights"],
                           sigma=p["sigma"], direction=p["direction"])


from setiastro.saspro.tool_specs.banding_blaster import DECL, PARAMS   # noqa: E402  (the declaration; no heavy imports)


def core(image: np.ndarray, preset: dict, tc: ToolContext) -> np.ndarray | None:
    """The corrected image, or None when Amount is 0 (nothing to do, no undo step).
    tc.info["offsets"], when given, are banding_offsets() of this very image with
    these settings (the dialog's preview has them already)."""
    p = normalize_preset(preset)
    if p["amount"] <= 0.0:
        return None
    src = np.asarray(image, dtype=np.float32)
    if src.max() > 1.0 or src.min() < 0.0:
        src = np.clip(src, 0.0, 1.0)
    offsets = tc.info.get("offsets")
    if offsets is None:
        offsets = _offsets_for(src, p)
    tc.info["offsets"] = offsets
    tc.info["mono"] = src.ndim == 2
    return apply_banding_offsets(src, offsets, p["amount"], p["direction"])


core.resolve_params = normalize_preset


def step_name(p: dict, masked: bool) -> str:
    return STEP_NAME


def describe(p: dict, tc: ToolContext, masked: bool) -> None:
    """Process-console lines for one Apply (the console lives with the dialog module)."""
    offsets = tc.info.get("offsets")
    if offsets is None:
        return
    from setiastro.saspro.console_lines import _describe_banding
    _describe_banding(normalize_preset(p), offsets, bool(tc.info.get("mono")), masked)


def edit_metadata(p: dict, masked: bool, out: np.ndarray, tc=None) -> dict:
    return {
        "banding_blaster": dict(p),
        "bit_depth": "32-bit floating point",
        "is_mono": (out.ndim == 2),
        "masked": masked,
    }


# ─────────────────────────────────────────────────────────────────────────
# Headless apply
# ─────────────────────────────────────────────────────────────────────────
def banding_blaster_headless(doc, preset: dict | None = None, *,
                             offsets: np.ndarray | None = None) -> bool:
    """Correct doc's image with preset, blended through its active mask, as
    one undo step. offsets: banding_offsets() of this very image with these
    settings, when the caller already has them (the dialog's preview).
    Returns False when there was nothing to do."""
    if doc is None or getattr(doc, "image", None) is None:
        return False
    p = normalize_preset(preset)
    if p["amount"] <= 0.0:
        return False
    from setiastro.saspro.ops.apply_result import apply_result
    from setiastro.saspro.ops.tool_registry import ToolContext
    from setiastro.saspro.tool_cores.banding_blaster import SPEC
    src = _to_float01(np.asarray(doc.image))
    tc = ToolContext(info={} if offsets is None else {"offsets": offsets})
    out = SPEC.core(src, p, tc)
    if out is None:
        return False
    # This tool's own mask reading (the preview's too): mean of an RGB mask,
    # normalised, nearest resize, no opacity.
    mask = _mask_resized(doc, out.shape[0], out.shape[1])
    if mask is not None:
        out = _blend_with_mask(src, out, mask).astype(np.float32, copy=False)
    apply_result(doc, out, spec=SPEC, params=p, tc=tc, masked=mask is not None)
    return True

def apply_banding_blaster_preset_to_doc(main, doc, preset: dict | None = None) -> bool:
    """Preset drops, replay, Function Bundles, scripts and the CLI."""
    p = normalize_preset(preset)
    done = banding_blaster_headless(doc, p)
    if done and hasattr(main, "_log"):
        try:
            name = doc.display_name() if hasattr(doc, "display_name") else "image"
            main._log(f"Banding Blaster on '{name}': {describe_preset(p)}")
        except Exception:
            pass
    return done


def _run(doc, preset, ctx):
    """Preset drops, replay, scripts and the CLI: apply, then the one console line."""
    apply_banding_blaster_preset_to_doc(getattr(ctx, "main", None), doc, preset)


SPEC = DECL.bind(core=core, step_name=step_name, describe=describe, edit_metadata=edit_metadata, run=_run)
