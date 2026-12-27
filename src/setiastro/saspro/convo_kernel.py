# src/setiastro/saspro/convo_kernel.py
"""
Custom kernels for the Convolution tab: a small grid of weights the user fills in.

The filter, the built-in ideas (blur, sharpen, edges, emboss, Sobel, ...) and the
preset keys live here, so the dialog, its preset editor, shortcuts, Replay and
History all run the same function. numpy and cv2 only: no widget, no QApplication.

The grid is laid over the pixels as it is drawn (correlation, the convention of
every photo editor's "custom filter"): the top-left weight multiplies the pixel
up and to the left of the one being computed.

    S  = K applied `passes` times, each time divided by the divisor
    I' = clip(S + offset, 0, 1)            (|S| when "absolute value" is on)

A preset carries: kernel (rows of weights), kernel_divisor (0 = automatic),
kernel_offset, kernel_abs, kernel_passes.
"""
from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

KERNEL_SIZES = (3, 5, 7, 9)          # odd only: an even grid has no centre pixel
KERNEL_MAX_PASSES = 50
KERNEL_OFFSET_RANGE = (-1.0, 1.0)

_G5 = np.outer([1, 4, 6, 4, 1], [1, 4, 6, 4, 1])            # binomial 5×5, sum 256
_UNSHARP5 = -_G5.copy()
_UNSHARP5[2, 2] = 512 - 36                                   # 2·identity − blur, ×256


def _row9():
    k = np.zeros((9, 9))
    k[4, :] = 1
    return k


# key, weights, offset, absolute value. The divisor is automatic in every one.
# The names shown to the user are in widgets/kernel_grid.py (translated there).
BUILTIN_KERNELS = (
    ("gauss3",   [[1, 2, 1], [2, 4, 2], [1, 2, 1]],                 0.0, False),
    ("gauss5",   _G5,                                               0.0, False),
    ("box3",     [[1, 1, 1], [1, 1, 1], [1, 1, 1]],                 0.0, False),
    ("motion_h", _row9(),                                           0.0, False),
    ("motion_d", np.eye(5),                                         0.0, False),
    ("sharpen",  [[0, -1, 0], [-1, 5, -1], [0, -1, 0]],             0.0, False),
    ("sharpen2", [[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]],         0.0, False),
    ("unsharp5", _UNSHARP5,                                         0.0, False),
    ("edges",    [[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]],         0.0, True),
    ("laplace",  [[0, -1, 0], [-1, 4, -1], [0, -1, 0]],             0.0, True),
    ("sobel_v",  [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],              0.0, True),
    ("sobel_h",  [[-1, -2, -1], [0, 0, 0], [1, 2, 1]],              0.0, True),
    ("emboss",   [[-2, -1, 0], [-1, 1, 1], [0, 1, 2]],              0.0, False),
    ("log5",     [[0, 0, -1, 0, 0], [0, -1, -2, -1, 0], [-1, -2, 16, -2, -1],
                  [0, -1, -2, -1, 0], [0, 0, -1, 0, 0]],            0.0, False),
    ("identity", [[0, 0, 0], [0, 1, 0], [0, 0, 0]],                 0.0, False),
)
DEFAULT_KERNEL_KEY = "gauss3"


def builtin_kernel(key: str) -> Optional[dict]:
    """The settings of a built-in kernel as preset keys, or None for an unknown key."""
    for k, weights, offset, absolute in BUILTIN_KERNELS:
        if k == key:
            return {"kernel": np.asarray(weights, dtype=np.float32).tolist(),
                    "kernel_divisor": 0.0, "kernel_offset": float(offset),
                    "kernel_abs": bool(absolute), "kernel_passes": 1}
    return None


def matching_builtin(kernel, divisor: float, offset: float, absolute: bool) -> str:
    """Key of the built-in these settings are equal to, or "" (passes do not count)."""
    k = np.asarray(kernel, dtype=np.float32)
    if float(divisor) != 0.0:
        return ""
    for key, weights, off, ab in BUILTIN_KERNELS:
        w = np.asarray(weights, dtype=np.float32)
        if (w.shape == k.shape and np.array_equal(w, k)
                and float(off) == float(offset) and bool(ab) == bool(absolute)):
            return key
    return ""


def _usable(k) -> bool:
    return (k is not None and k.ndim == 2 and k.shape[0] == k.shape[1]
            and k.shape[0] in KERNEL_SIZES and bool(np.all(np.isfinite(k))) and bool(np.any(k)))


def preset_kernel(p: dict) -> Optional[np.ndarray]:
    """The custom kernel a Convolution preset carries ("kernel"), float32, or
    None when the preset uses the PSF sliders. Raises ValueError for a grid that
    can't be one: a replay must not quietly run a different filter."""
    v = (p or {}).get("kernel")
    if v is None:
        return None
    try:
        k = np.asarray(v, dtype=np.float32)
    except (TypeError, ValueError):
        k = None
    if not _usable(k):
        raise ValueError("This preset's custom kernel is not a usable grid of weights: it must be "
                         "square, 3×3, 5×5, 7×7 or 9×9, with at least one weight that is not 0.")
    return k


def preset_kernel_settings(p: dict) -> dict:
    """divisor / offset / absolute / passes of a preset, typed and within range."""
    p = p or {}

    def _f(key, default):
        try:
            v = float(p.get(key, default))
        except (TypeError, ValueError):
            return float(default)
        return v if np.isfinite(v) else float(default)

    lo, hi = KERNEL_OFFSET_RANGE
    try:
        passes = int(round(float(p.get("kernel_passes", 1))))
    except (TypeError, ValueError):
        passes = 1
    return {"divisor": _f("kernel_divisor", 0.0),
            "offset": min(hi, max(lo, _f("kernel_offset", 0.0))),
            "absolute": bool(p.get("kernel_abs", False)),
            "passes": min(KERNEL_MAX_PASSES, max(1, passes))}


def sums_to_zero(kernel) -> bool:
    """True for a kernel whose weights cancel out (edge detectors)."""
    k = np.asarray(kernel, dtype=np.float64)
    return abs(float(k.sum())) <= 1e-6 * max(1.0, float(np.abs(k).sum()))


def resolve_divisor(kernel, divisor: float = 0.0) -> float:
    """The number the weighted sum is divided by. 0 = automatic: the sum of the
    weights, so a flat area keeps its brightness; 1 when they sum to zero (edge
    kernels), where there is nothing to normalize."""
    d = float(divisor or 0.0)
    if d != 0.0 and np.isfinite(d):
        return d
    return 1.0 if sums_to_zero(kernel) else float(np.asarray(kernel, dtype=np.float64).sum())


def apply_custom_kernel(image, kernel, divisor: float = 0.0, offset: float = 0.0,
                        absolute: bool = False, passes: int = 1, cancel=None):
    """Filter `image` (float, H×W or H×W×C, [0, 1]) with the grid `kernel`.

    Each channel on its own, mirrored edges (no dark border). `passes` repeats
    the kernel; the absolute value, the offset and the clip to [0, 1] come once,
    at the end. Returns float32 of the input's shape, or None when `cancel()`
    turned true between passes.
    """
    img = np.asarray(image)
    if img.dtype != np.float32:
        img = img.astype(np.float32)
    k = (np.asarray(kernel, dtype=np.float64) / resolve_divisor(kernel, divisor)).astype(np.float32)
    one_plane = img.ndim == 3 and img.shape[2] == 1
    out = img[..., 0] if one_plane else img
    for _ in range(max(1, int(passes))):
        if cancel is not None and cancel():
            return None
        out = cv2.filter2D(np.ascontiguousarray(out), cv2.CV_32F, k, borderType=cv2.BORDER_REFLECT_101)
    if absolute:
        np.abs(out, out=out)
    if offset:
        out += np.float32(offset)
    np.clip(out, 0.0, 1.0, out=out)
    return out[..., None] if one_plane else out


def _num(v: float) -> str:
    s = "%.6g" % float(v)
    return "0" if s in ("-0", "0") else s


def describe_custom_kernel(kernel, divisor: float = 0.0, offset: float = 0.0,
                           absolute: bool = False, passes: int = 1) -> list:
    """Process-console lines for one run of apply_custom_kernel."""
    k = np.asarray(kernel, dtype=np.float32)
    d = resolve_divisor(k, divisor)
    auto = float(divisor or 0.0) == 0.0
    s = "|S|" if absolute else "S"
    n = max(1, int(passes))
    rows = "; ".join(" ".join(_num(v) for v in row) for row in k)
    how = ("set by hand" if not auto
           else "automatic: the weights sum to 0" if sums_to_zero(k)
           else "automatic: the sum of the weights")
    return [
        f"I′ = clip({s} + o, 0, 1)   S = (K ⋆ I) / d" + (f", applied {n} times" if n > 1 else "")
        + "   (⋆ = the grid laid over the pixels as drawn; mirrored edges)",
        f"K ({k.shape[1]}×{k.shape[0]}) = [{rows}]",
        f"d = {_num(d)} ({how})   o = {_num(offset)}   passes = {n}",
    ]
