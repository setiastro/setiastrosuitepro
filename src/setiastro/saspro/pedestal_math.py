"""Pure array math for Pedestal removal. No Qt."""
from __future__ import annotations

import numpy as np


def _prep_float01(img: np.ndarray) -> np.ndarray:
    """float32 image; gently compress absurd (>1) ranges so 'min-subtract'
    behaves. No-op for already-normalized data."""
    a = np.asarray(img)
    if a.dtype != np.float32:
        a = a.astype(np.float32, copy=False)
    if a.size:
        mx = float(a.max())
        if mx > 5.0:
            a = a / mx
    return a


# The fixed mode's value is entered in 16-bit ADU, the units the Stacking
# Suite's Pedestal uses, so the same number that was added takes it out.
ADU16 = 65535.0


def _pedestal_scalar(ch: np.ndarray, mode: str, pct: float, fixed: float = 0.0) -> float:
    """The value to subtract for a single channel (or the whole array in
    global mode). `fixed` is on the 0-1 scale and only used by mode "fixed"."""
    if ch.size == 0:
        return 0.0
    if mode == "fixed":
        return max(0.0, float(fixed))
    if mode == "percentile":
        return float(np.percentile(ch, float(pct)))
    if mode == "first_nonzero":
        pos = ch[ch > 0.0]
        return float(pos.min()) if pos.size else 0.0
    # "min" (default / fallback)
    return float(ch.min())


def compute_pedestal(a: np.ndarray, mode: str = "min", pct: float = 0.1,
                     per_channel: bool = True, fixed: float = 0.0) -> list[float]:
    """Return the per-channel (or single global) values that WOULD be
    subtracted — used for the readout without mutating the image."""
    a = _prep_float01(a)
    if a.ndim == 2 or not per_channel:
        return [_pedestal_scalar(a, mode, pct, fixed)]
    return [_pedestal_scalar(a[..., c], mode, pct, fixed) for c in range(a.shape[2])]


def remove_pedestal_array(a: np.ndarray, mode: str = "min", pct: float = 0.1,
                          per_channel: bool = True, fixed: float = 0.0):
    """
    Subtract the chosen pedestal. Preserves shape (2D or 3D), clips to [0,1].
    Returns (out_float32, subtracted_values, clipped_counts) where
    clipped_counts[c] is the number of pixels in channel c driven below zero
    (i.e. clamped to black) by the subtraction.
    """
    a = _prep_float01(a)

    if a.ndim == 2:
        v = _pedestal_scalar(a, mode, pct, fixed)
        out = a - v
        vals = [v]
        clipped = [int(np.count_nonzero(a < v))]
    elif per_channel:
        out = np.empty_like(a, dtype=np.float32)
        vals: list[float] = []
        clipped: list[int] = []
        for c in range(a.shape[2]):
            ch = a[..., c]
            v = _pedestal_scalar(ch, mode, pct, fixed)
            out[..., c] = ch - v
            vals.append(v)
            clipped.append(int(np.count_nonzero(ch < v)))
    else:
        v = _pedestal_scalar(a, mode, pct, fixed)   # one value across all channels
        out = a - v
        vals = [v] * a.shape[2]
        clipped = [int(np.count_nonzero(a[..., c] < v)) for c in range(a.shape[2])]

    return np.clip(out, 0.0, 1.0).astype(np.float32, copy=False), vals, clipped


def _describe_pedestal(mode: str, pct: float, per_channel: bool, vals, clipped,
                       total: int, mask_name: str | None = None) -> None:
    """Process-console lines for one Apply (never called from a preview)."""
    try:
        from setiastro.saspro.process_console import detail
        what = {"percentile": f"P{float(pct):g}",
                "first_nonzero": "smallest value > 0"}.get(mode, "minimum")
        if mode == "fixed":
            what = (f"the fixed value entered ({float(vals[0]) * ADU16:g} ADU, 16-bit)"
                    if vals else "the fixed value entered")
        elif len(vals) <= 1:
            what += " of the image"
        elif per_channel:
            what += " of each channel"
        else:
            what += " of the whole image (one p for every channel)"
        lines = [f"x' = clamp(x − p, 0, 1),   p = {what}"]
        names = ["R", "G", "B", "A"] if len(vals) > 1 else ["L"]
        for i, v in enumerate(vals[:len(names)]):
            s = f"{names[i]}: p = {float(v):.5f}"
            if clipped is not None and i < len(clipped) and total:
                n = int(clipped[i])
                s += f"   {n:,} px below p → 0 ({100.0 * n / total:.3f} %)"
            lines.append(s)
        if mask_name:
            lines.append(f"mask '{mask_name}': out = m·x' + (1 − m)·x")
        detail(*lines)
    except Exception:
        pass


# Back-compat alias for anything importing the old private name.
def _remove_pedestal_array(a: np.ndarray) -> np.ndarray:
    out, _vals, _clip = remove_pedestal_array(a, mode="min", per_channel=True)
    return out
