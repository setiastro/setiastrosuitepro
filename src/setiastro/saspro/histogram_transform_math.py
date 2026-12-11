"""Pure array math for the Histogram Transform (Levels) tool. No Qt."""
from __future__ import annotations

import numpy as np

# ---------------- math ----------------

def _ensure_rgb01(img: np.ndarray) -> np.ndarray:
    a = np.asarray(img).astype(np.float32, copy=False)
    if a.ndim == 2:
        a = np.repeat(a[..., None], 3, axis=2)
    elif a.ndim == 3 and a.shape[2] == 1:
        a = np.repeat(a, 3, axis=2)
    return np.clip(a, 0.0, 1.0)

def _luma01(rgb01: np.ndarray) -> np.ndarray:
    if rgb01.ndim == 2:
        return np.clip(rgb01, 0, 1).astype(np.float32)
    r, g, b = rgb01[..., 0], rgb01[..., 1], rgb01[..., 2]
    return (0.2126*r + 0.7152*g + 0.0722*b).astype(np.float32)

def _is_mono(img: np.ndarray) -> bool:
    a = np.asarray(img)
    return (a.ndim == 2) or (a.ndim == 3 and a.shape[2] == 1)

def _ensure_mono01(img: np.ndarray) -> np.ndarray:
    a = np.asarray(img).astype(np.float32, copy=False)
    if a.ndim == 3 and a.shape[2] == 1:
        a = a[..., 0]
    return np.clip(a, 0.0, 1.0)

def _ensure_rgb01_keep(img: np.ndarray) -> np.ndarray:
    """
    Like _ensure_rgb01 but DOES NOT expand mono -> 3ch.
    Returns either HxW (mono) or HxWx3 (RGB).
    """
    a = np.asarray(img).astype(np.float32, copy=False)
    if a.ndim == 3 and a.shape[2] == 1:
        a = a[..., 0]
    if a.ndim == 2:
        return np.clip(a, 0.0, 1.0)
    if a.ndim == 3 and a.shape[2] >= 3:
        return np.clip(a[..., :3], 0.0, 1.0)
    # fallback
    return np.clip(a, 0.0, 1.0)

def _mtf_vect(x: np.ndarray, m: float) -> np.ndarray:
    """
    Midtones transfer function M(x;m), vectorized.
    Special cases:
      M(0)=0, M(m)=0.5, M(1)=1
      otherwise: ((m-1)*x) / ((2m-1)*x - m)
    """
    x = np.asarray(x, dtype=np.float32)
    m = float(m)

    # clamp domain
    x = np.clip(x, 0.0, 1.0)

    # handle degenerate m
    if m <= 0.0:
        return np.zeros_like(x, dtype=np.float32)
    if m >= 1.0:
        return np.ones_like(x, dtype=np.float32)

    out = np.empty_like(x, dtype=np.float32)

    # endpoints
    out[x <= 0.0] = 0.0
    out[x >= 1.0] = 1.0

    # general formula
    mid = (x > 0.0) & (x < 1.0)
    xm = x[mid]
    denom = ((2.0*m - 1.0) * xm - m)

    # safe division
    num = (m - 1.0) * xm
    y = np.zeros_like(xm, dtype=np.float32)
    ok = np.abs(denom) > 1e-10
    y[ok] = num[ok] / denom[ok]
    y = np.clip(y, 0.0, 1.0)

    out[mid] = y

    # force exact at x==m (floating compare with tolerance)
    if np.isfinite(m):
        out[np.isclose(x, m, atol=1e-6)] = 0.5

    return out

def apply_histogram_transform(img01: np.ndarray, black: float, mid: float, white: float) -> np.ndarray:
    """
    Linked histogram transform:
      1) normalize by black/white: t = clamp((x - b)/(w - b), 0..1)
      2) apply PI MTF: y = M(t; mid)
    Applies same b/m/w to all channels.
    """
    a = _ensure_rgb01(img01)
    b = float(black)
    w = float(white)
    m = float(mid)

    # enforce sane
    if w <= b + 1e-8:
        w = b + 1e-8

    t = (a - b) / (w - b)
    t = np.clip(t, 0.0, 1.0)

    # apply per-channel
    out = np.empty_like(t, dtype=np.float32)
    out[..., 0] = _mtf_vect(t[..., 0], m)
    out[..., 1] = _mtf_vect(t[..., 1], m)
    out[..., 2] = _mtf_vect(t[..., 2], m)
    return np.clip(out, 0.0, 1.0)

def clipping_stats_channel(img01: np.ndarray, black: float, white: float, channel: str) -> tuple[int, int, int]:
    """
    Returns (n_low, n_high, n_total) for selected channel.
    Counts pixels that would be clipped by black/white.
    """
    a = _ensure_rgb01(img01)
    b = float(black)
    w = float(white)
    if w <= b + 1e-8:
        w = b + 1e-8

    ch = str(channel).upper().strip()

    if ch == "L":
        v = _rgb_to_luma(a)
    elif ch == "K":
        # linked RGB brightness mode: use luminance proxy for stats display
        v = _rgb_to_luma(a)
    else:
        idx = {"R": 0, "G": 1, "B": 2}.get(ch, 0)
        v = a[..., idx]

    v = np.asarray(v, dtype=np.float32)
    n_total = int(v.size)
    n_low  = int(np.count_nonzero(v <= b))
    n_high = int(np.count_nonzero(v >= w))
    return n_low, n_high, n_total

def apply_histogram_transform_channel(img01: np.ndarray, black: float, mid: float, white: float, channel: str) -> np.ndarray:
    """
    Shape-preserving histogram transform.
    - If input is mono (HxW or HxWx1): output stays mono (HxW).
    - If input is RGB (HxWx3): output stays RGB (HxWx3).

    channel: 'L','R','G','B'
      - mono input:
          * L/R/G/B all behave the same (operate on the mono plane)
      - RGB input:
          * L: apply to luma then recombine (preserve chroma)
          * R/G/B: apply only that channel
    """
    b = float(black); w = float(white); m = float(mid)
    if w <= b + 1e-8:
        w = b + 1e-8
    ch = str(channel).upper().strip()

    # --- MONO PATH (preserve mono) ---
    if _is_mono(img01):
        x = _ensure_mono01(img01)
        t = np.clip((x - b) / (w - b), 0.0, 1.0)
        y = _mtf_vect(t, m)
        return np.clip(y, 0.0, 1.0).astype(np.float32, copy=False)

    # --- RGB PATH ---
    a = _ensure_rgb01(img01)

    if ch == "L":
        Y = _rgb_to_luma(a)
        t = np.clip((Y - b) / (w - b), 0.0, 1.0)
        Y2 = _mtf_vect(t, m)
        return _recombine_luma_into_rgb(Y2, a)

    if ch == "K":
        # linked RGB brightness mode: apply same levels curve to each channel directly
        return apply_histogram_transform(a, b, m, w).astype(np.float32, copy=False)

    idx = {"R": 0, "G": 1, "B": 2}.get(ch, 0)
    out = a.copy()
    t = np.clip((out[..., idx] - b) / (w - b), 0.0, 1.0)
    out[..., idx] = _mtf_vect(t, m)
    return np.clip(out, 0.0, 1.0).astype(np.float32, copy=False)

def describe_levels(black: float, mid: float, white: float, channel: str, is_mono: bool,
                    clip: tuple | None = None, mask_name: str | None = None) -> None:
    """Process-console lines for one Levels Apply (never called from a preview).
    `mid` is the relative MTF parameter apply_histogram_transform_channel takes;
    `clip` = (n_low, n_high, n_total) when the caller already counted them.
    Public so the headless runner (levels_preset.py) can report the same."""
    try:
        from setiastro.saspro.process_console import detail
        b, m, w = float(black), float(mid), float(white)
        if w <= b + 1e-8:
            w = b + 1e-8
        ch = str(channel).upper().strip()
        if is_mono:
            where = "on the mono plane"
        elif ch == "L":
            where = "on Y = 0.2126 R + 0.7152 G + 0.0722 B,  RGB' = RGB × Y'/(Y + 1e-6)"
        elif ch == "K":
            where = "the same curve on R, G and B"
        else:
            where = f"on {ch} only"
        lines = ["x' = MTF(m, t),  t = clamp((x − b)/(w − b), 0, 1),  MTF(m, t) = (m − 1)·t / ((2m − 1)·t − m)",
                 f"b = {b:.5f}   m = {m:.5f}   w = {w:.5f}   ({where})"]
        slope = (1.0 - m) / (m * (w - b)) if 0.0 < m < 1.0 else float("nan")
        lines.append(f"x = {b + m * (w - b):.5f} → 0.5,   slope at black {slope:.4g}×,   x ≤ b → 0,  x ≥ w → 1")
        if clip is not None:
            lo, hi, tot = (int(v) for v in clip)
            if tot > 0:
                plane = "L" if is_mono else ("Y" if ch in ("K", "L") else ch)
                lines.append(f"clipped, {plane} on the {tot:,}-px preview: ≤ b {100.0 * lo / tot:.3f} %,"
                             f"  ≥ w {100.0 * hi / tot:.3f} %")
        if mask_name:
            lines.append(f"mask '{mask_name}': out = mask·x' + (1 − mask)·x")
        detail(*lines)
    except Exception:
        pass


def _rgb_to_luma(rgb01: np.ndarray) -> np.ndarray:
    a = _ensure_rgb01(rgb01)
    return (0.2126*a[...,0] + 0.7152*a[...,1] + 0.0722*a[...,2]).astype(np.float32)

def _recombine_luma_into_rgb(Y: np.ndarray, RGB: np.ndarray) -> np.ndarray:
    rgb = _ensure_rgb01(RGB)
    w = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    orig_Y = (rgb[...,0]*w[0] + rgb[...,1]*w[1] + rgb[...,2]*w[2]).astype(np.float32)
    chroma = rgb / (orig_Y[...,None] + 1e-6)
    return np.clip(chroma * Y[...,None], 0.0, 1.0)
