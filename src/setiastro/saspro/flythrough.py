# src/setiastro/saspro/flythrough.py — SASpro Nebula Flythrough Tool
# =============================================================================
#
#  Composites a stars-only image over a starless image using Screen blend,
#  with an optional mid layer blended between them.
#
#  Compositing order:
#      base      = composite(starless, mid, blend_mode, opacity)   ← mid over starless
#      final     = screen(stars, base)                              ← stars screened on top
#
#  Optional per-layer effects:
#    • Nebula depth warp  — luminance-driven per-pixel zoom (no banding)
#    • Radial edge stretch
#    • Zoom blur (warp-speed star streaks)
#    • Chromatic aberration (R/G/B channel split)
#    • Stars stabilize — soft cores + supersampled remap to reduce flicker
#    • Star depth — every star at its own distance, from Gaia or drawn (star_depth.py)
#
#  Written by Franklin Marek  |  www.setiastro.com
#
# =============================================================================
from __future__ import annotations

import os
import numpy as np

from PyQt6.QtCore import (
    Qt, QThread, pyqtSignal, QSettings, QSize, QTimer, QCoreApplication,
)
from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QFormLayout, QLabel,
    QPushButton, QComboBox, QDoubleSpinBox, QSpinBox,
    QGroupBox, QSlider, QFileDialog, QMessageBox, QProgressBar,
    QWidget, QSizePolicy,
)
from PyQt6.QtGui import QColor, QImage, QPixmap
from setiastro.saspro.help_support import make_help_button
from setiastro.saspro.widgets.theme_colors import keep_themed, mix, soft_text, theme_colors
from setiastro.saspro.widgets.factory_reset import (
    make_reset_button, snapshot_controls, restore_controls)
from setiastro.saspro.widgets.action_prompt import Action, ask_action
from setiastro.saspro.widgets.settings_scroll import SettingsScroll
from setiastro.saspro.widgets.wrap_checkbox import WrapCheckBox
from setiastro.saspro.view_drop import install_combo_view_drop
try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False


def _tr(text: str) -> str:
    return QCoreApplication.translate("Flythrough", text)


# ── SetiAstro copyright header ────────────────────────────────────────────────
#
#   _____      __  _ ___         __
#  / ___/___  / /_(_)   |  _____/ /__________
#  \__ \/ _ \/ __/ / /| | / ___/ __/ ___/ __ \
# ___/ /  __/ /_/ / ___ |(__  ) /_/ /  / /_/ /
#/____/\___/\__/_/_/  |_/____/\__/_/   \____/
#
# =============================================================================


# ---------------------------------------------------------------------------
# Easing functions  (t in [0,1] -> eased t in [0,1])
# ---------------------------------------------------------------------------

def _ease_linear(t: float) -> float:
    return float(t)

def _ease_in(t: float) -> float:
    return float(t * t * t)

def _ease_out(t: float) -> float:
    t = 1.0 - t
    return float(1.0 - t * t * t)

def _ease_in_out(t: float) -> float:
    if t < 0.5:
        return float(4.0 * t * t * t)
    return float(1.0 - (-2.0 * t + 2.0) ** 3 / 2.0)

EASE_FUNCTIONS = {
    "Linear":      _ease_linear,
    "Ease In":     _ease_in,
    "Ease Out":    _ease_out,
    "Ease In-Out": _ease_in_out,
}


# Working-resolution presets
WORKING_RES_PRESETS = {
    "Full (original)": None,
    "4K  (3840x2160)": (3840, 2160),
    "2K  (2560x1440)": (2560, 1440),
    "HD  (1920x1080)": (1920, 1080),
    "HD  (1280x720)":  (1280,  720),
    "SD  (854x480)":   ( 854,  480),
    "SD  (640x360)":   ( 640,  360),
}

# ---------------------------------------------------------------------------
# Mid-layer blend modes
# ---------------------------------------------------------------------------

# Names shown in the UI dropdown — shared by mid and stars layers
LAYER_BLEND_MODES = [
    "Screen",
    "Add",
    "Average",
    "Max",
    "Multiply",
    "Overlay",
    "Soft Light",
    "Hard Light",
    "Difference",
    "Color Dodge",
    "Lighten",
    "Darken",
    "Threshold Mask",   # pixels above threshold sit on top of base; below are transparent
]

# Back-compat alias
MID_BLEND_MODES = LAYER_BLEND_MODES


def _blend_mid_cpu(base: np.ndarray, mid: np.ndarray,
                   mode: str, opacity: float, **kwargs) -> np.ndarray:
    """
    Blend `mid` over `base` using `mode` at `opacity`.
    All arrays are float32 HxWx3 in [0,1].
    Returns float32 HxWx3.
    """
    b = np.clip(base.astype(np.float32, copy=False), 0.0, 1.0)
    m = np.clip(mid.astype(np.float32,  copy=False), 0.0, 1.0)

    if mode == "Screen":
        blended = 1.0 - (1.0 - b) * (1.0 - m)
    elif mode == "Add":
        blended = np.clip(b + m, 0.0, 1.0)
    elif mode == "Average":
        blended = (b + m) * 0.5
    elif mode == "Multiply":
        blended = b * m
    elif mode == "Overlay":
        blended = np.where(
            b < 0.5,
            2.0 * b * m,
            1.0 - 2.0 * (1.0 - b) * (1.0 - m),
        )
    elif mode == "Soft Light":
        # Pegtop formula
        blended = (1.0 - 2.0 * m) * b * b + 2.0 * m * b
    elif mode == "Hard Light":
        blended = np.where(
            m < 0.5,
            2.0 * b * m,
            1.0 - 2.0 * (1.0 - b) * (1.0 - m),
        )
    elif mode == "Difference":
        blended = np.abs(b - m)
    elif mode == "Color Dodge":
        blended = np.where(m >= 1.0, 1.0, np.clip(b / np.maximum(1.0 - m, 1e-7), 0.0, 1.0))
    elif mode == "Max":
        blended = np.maximum(b, m)
    elif mode == "Lighten":
        blended = np.maximum(b, m)
    elif mode == "Darken":
        blended = np.minimum(b, m)
    elif mode == "Threshold Mask":
        # Alpha compositing: pixels above threshold sit fully on top of base.
        # alpha=1 → show layer pixel; alpha=0 → show base pixel.
        thr     = float(kwargs.get("threshold", 0.2))
        feather = max(float(kwargs.get("feather", 0.1)), 1e-4)
        lum     = (0.2126 * m[..., 0] + 0.7152 * m[..., 1] + 0.0722 * m[..., 2])[..., None]
        alpha   = np.clip((lum - thr) / feather, 0.0, 1.0)
        blended = b * (1.0 - alpha) + m * alpha   # straight over composite
    else:
        blended = (b + m) * 0.5   # fallback: Average

    blended = np.clip(blended, 0.0, 1.0).astype(np.float32)
    # Apply opacity: lerp between base and blended result
    if opacity < 1.0:
        blended = b + opacity * (blended - b)
    return np.clip(blended, 0.0, 1.0).astype(np.float32)


def _blend_mid_gpu(base_t, mid_t, mode: str, opacity: float, **kwargs):
    """GPU equivalent of _blend_mid_cpu. Inputs are NCHW tensors."""
    import torch
    b = torch.clamp(base_t, 0.0, 1.0)
    m = torch.clamp(mid_t,  0.0, 1.0)

    if mode == "Screen":
        blended = 1.0 - (1.0 - b) * (1.0 - m)
    elif mode == "Add":
        blended = torch.clamp(b + m, 0.0, 1.0)
    elif mode == "Average":
        blended = (b + m) * 0.5
    elif mode == "Multiply":
        blended = b * m
    elif mode == "Overlay":
        blended = torch.where(b < 0.5,
                              2.0 * b * m,
                              1.0 - 2.0 * (1.0 - b) * (1.0 - m))
    elif mode == "Soft Light":
        blended = (1.0 - 2.0 * m) * b * b + 2.0 * m * b
    elif mode == "Hard Light":
        blended = torch.where(m < 0.5,
                              2.0 * b * m,
                              1.0 - 2.0 * (1.0 - b) * (1.0 - m))
    elif mode == "Difference":
        blended = torch.abs(b - m)
    elif mode == "Color Dodge":
        blended = torch.clamp(
            torch.where(m >= 1.0,
                        torch.ones_like(b),
                        b / torch.clamp(1.0 - m, min=1e-7)),
            0.0, 1.0)
    elif mode == "Max":
        blended = torch.maximum(b, m)
    elif mode == "Lighten":
        blended = torch.maximum(b, m)
    elif mode == "Darken":
        blended = torch.minimum(b, m)
    elif mode == "Threshold Mask":
        # Alpha compositing: pixels above threshold sit fully on top of base.
        thr     = float(kwargs.get("threshold", 0.2))
        feather = max(float(kwargs.get("feather", 0.1)), 1e-4)
        lum     = (0.2126 * m[:, 0:1] + 0.7152 * m[:, 1:2] + 0.0722 * m[:, 2:3])
        alpha   = torch.clamp((lum - thr) / feather, 0.0, 1.0)
        blended = b * (1.0 - alpha) + m * alpha   # straight over composite
    else:
        blended = (b + m) * 0.5

    blended = torch.clamp(blended, 0.0, 1.0)
    if opacity < 1.0:
        blended = b + opacity * (blended - b)
    return torch.clamp(blended, 0.0, 1.0)


# ---------------------------------------------------------------------------
# Array helpers
# ---------------------------------------------------------------------------

def _to_f32(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float32)
    mx = float(np.nanmax(a)) if a.size else 1.0
    if mx > 2.0:
        a = a / mx
    return np.clip(a, 0.0, 1.0)


def _ensure_rgb(arr: np.ndarray) -> np.ndarray:
    a = _to_f32(arr)
    if a.ndim == 2:
        return np.stack([a, a, a], axis=2)
    if a.ndim == 3 and a.shape[2] == 1:
        return np.repeat(a, 3, axis=2)
    if a.ndim == 3 and a.shape[2] >= 3:
        return a[:, :, :3]
    raise ValueError(f"Unsupported image shape: {a.shape}")


def _same_image(a, b) -> bool:
    """The same pixels in memory (a document can hand out a new view of them at every read)."""
    if a is None or b is None or a is b:
        return a is b
    return a.shape == b.shape and a.strides == b.strides and a.ctypes.data == b.ctypes.data


def _downsize_to_fit(arr: np.ndarray, max_w: int, max_h: int) -> np.ndarray:
    h, w = arr.shape[:2]
    if w <= max_w and h <= max_h:
        return arr.astype(np.float32, copy=False)
    scale  = min(max_w / w, max_h / h)
    new_w  = max(1, int(round(w * scale)))
    new_h  = max(1, int(round(h * scale)))
    if HAS_CV2:
        return cv2.resize(arr, (new_w, new_h),
                          interpolation=cv2.INTER_AREA).astype(np.float32)
    ys = np.linspace(0, h - 1, new_h).astype(np.int32)
    xs = np.linspace(0, w - 1, new_w).astype(np.int32)
    return (arr[ys][:, xs] if arr.ndim == 2
            else arr[np.ix_(ys, xs)]).astype(np.float32)


def _screen_blend(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return 1.0 - (1.0 - a) * (1.0 - b)


# ---------------------------------------------------------------------------
# Depth map builder
# ---------------------------------------------------------------------------

def _build_depth_map(img: np.ndarray,
                     blur_sigma: float = 8.0,
                     depth_gamma: float = 1.0,
                     invert: bool = False) -> np.ndarray:
    img = _ensure_rgb(img)
    lum = (0.299 * img[:, :, 0] +
           0.587 * img[:, :, 1] +
           0.114 * img[:, :, 2]).astype(np.float32)

    if HAS_CV2 and blur_sigma > 0:
        lum = cv2.GaussianBlur(lum, (0, 0), float(blur_sigma))

    if invert:
        lum = 1.0 - lum

    lo, hi = float(lum.min()), float(lum.max())
    if hi > lo:
        lum = (lum - lo) / (hi - lo)

    return lum.astype(np.float32)


# ---------------------------------------------------------------------------
# CPU zoom-crop  (flat)
# ---------------------------------------------------------------------------

def _zoom_crop(img: np.ndarray,
               zoom: float,
               cx_frac: float, cy_frac: float,
               out_h: int, out_w: int,
               interpolation: int | None = None) -> np.ndarray:
    """
    Zoom crop with torus (wrap-around) boundary — no edge streaks or reflections.
    When the crop window extends beyond the image edge it wraps to the opposite side,
    like a seamless tileable texture.

    Crop extents stay continuous in float space (no integer round) so the sampling
    lattice does not stair-step as zoom changes — important for point-like stars.
    """
    H, W = img.shape[:2]
    z = max(float(zoom), 1e-4)
    # Continuous float window — matches GPU / depth paths. Do NOT int(round(...)).
    crop_w = max(1e-3, W / z)
    crop_h = max(1e-3, H / z)
    cx_px  = cx_frac * W
    cy_px  = cy_frac * H

    if HAS_CV2:
        interp = cv2.INTER_LINEAR if interpolation is None else interpolation
        # Half-pixel centered sample grid (stable under continuous zoom/pan).
        cols = (np.arange(out_w, dtype=np.float32) + 0.5) / out_w - 0.5
        rows = (np.arange(out_h, dtype=np.float32) + 0.5) / out_h - 0.5
        u, v = np.meshgrid(cols, rows)
        out_xs = ((cx_px + u * crop_w) % W).astype(np.float32)
        out_ys = ((cy_px + v * crop_h) % H).astype(np.float32)
        return cv2.remap(img, out_xs, out_ys,
                         interpolation=interp,
                         borderMode=cv2.BORDER_WRAP).astype(np.float32)

    # Fallback (no cv2): nearest-neighbour with integer wrap
    ys = (np.linspace(cy_px - crop_h / 2.0, cy_px + crop_h / 2.0,
                      out_h).astype(np.int32)) % H
    xs = (np.linspace(cx_px - crop_w / 2.0, cx_px + crop_w / 2.0,
                      out_w).astype(np.int32)) % W
    return (img[ys][:, xs] if img.ndim == 2
            else img[np.ix_(ys, xs)]).astype(np.float32)


def _soften_stars(img: np.ndarray, sigma: float = 0.55) -> np.ndarray:
    """Slight Gaussian soften so star cores span >1 px before resampling."""
    if sigma <= 1e-4 or not HAS_CV2:
        return img.astype(np.float32, copy=False)
    return cv2.GaussianBlur(img, (0, 0), float(sigma)).astype(np.float32)


def _zoom_crop_stars(img: np.ndarray,
                     zoom: float,
                     cx_frac: float, cy_frac: float,
                     out_h: int, out_w: int,
                     supersample: int = 2,
                     depth_map: np.ndarray | None = None,
                     depth_strength: float = 0.0) -> np.ndarray:
    """
    Star-aware zoom crop: supersample with linear remap, then area-downsample.
    Area averaging of a 2× (or more) render reduces temporal peak scintillation
    from bilinear phase walking on sub-pixel stars.
    """
    ss = max(1, int(supersample))
    hi_h, hi_w = out_h * ss, out_w * ss
    if depth_map is not None and depth_strength > 1e-4:
        hi = _zoom_crop_depth(img, depth_map, zoom, depth_strength,
                              cx_frac, cy_frac, hi_h, hi_w)
    else:
        # CUBIC at 1×; LINEAR is enough when we supersample (AREA finishes it).
        interp = None
        if HAS_CV2 and ss == 1:
            interp = cv2.INTER_CUBIC
        hi = _zoom_crop(img, zoom, cx_frac, cy_frac, hi_h, hi_w,
                        interpolation=interp)
    if ss == 1:
        return hi
    if HAS_CV2:
        return cv2.resize(hi, (out_w, out_h),
                          interpolation=cv2.INTER_AREA).astype(np.float32)
    # crude box downsample fallback
    return hi.reshape(out_h, ss, out_w, ss, -1).mean(axis=(1, 3)).astype(np.float32)


# ---------------------------------------------------------------------------
# CPU depth-aware zoom crop
# ---------------------------------------------------------------------------

def _zoom_crop_depth(img, depth_map, zoom_base, depth_strength,
                     cx_frac, cy_frac, out_h, out_w):
    if not HAS_CV2 or depth_strength < 1e-4:
        return _zoom_crop(img, zoom_base, cx_frac, cy_frac, out_h, out_w)

    H, W = img.shape[:2]
    cx_px = cx_frac * W
    cy_px = cy_frac * H

    cols = (np.arange(out_w, dtype=np.float32) + 0.5) / out_w - 0.5
    rows = (np.arange(out_h, dtype=np.float32) + 0.5) / out_h - 0.5
    u, v = np.meshgrid(cols, rows)

    crop_w = W / zoom_base
    crop_h = H / zoom_base
    base_src_x = cx_px + u * crop_w
    base_src_y = cy_px + v * crop_h

    # Torus wrap for depth sampling
    sx = (base_src_x % W).astype(np.float32)
    sy = (base_src_y % H).astype(np.float32)
    dm_sampled = cv2.remap(depth_map, sx, sy,
                           interpolation=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_WRAP)

    dx = u * crop_w
    dy = v * crop_h
    dist = np.sqrt(dx * dx + dy * dy)
    safe_dist = np.maximum(dist, 1e-6)
    nx = dx / safe_dist
    ny = dy / safe_dist

    dm_centerd = dm_sampled - 0.5
    parallax_px = dm_centerd * depth_strength * (zoom_base - 1.0) * 2.0

    # Torus wrap for final sample
    final_src_x = ((base_src_x - nx * parallax_px) % W).astype(np.float32)
    final_src_y = ((base_src_y - ny * parallax_px) % H).astype(np.float32)

    return cv2.remap(img, final_src_x, final_src_y,
                     interpolation=cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_WRAP).astype(np.float32)


# ---------------------------------------------------------------------------
# CPU optical effects
# ---------------------------------------------------------------------------

def apply_radial_stretch(img: np.ndarray,
                          strength: float,
                          cx_frac: float = 0.5,
                          cy_frac: float = 0.5) -> np.ndarray:
    if abs(strength) < 1e-4 or not HAS_CV2:
        return img
    h, w = img.shape[:2]
    cx_px, cy_px = cx_frac * w, cy_frac * h
    xs = np.arange(w, dtype=np.float32)
    ys = np.arange(h, dtype=np.float32)
    xg, yg = np.meshgrid(xs, ys)
    dx, dy = xg - cx_px, yg - cy_px
    half_diag = max(1.0, (w * w + h * h) ** 0.5 / 2.0)
    r = np.sqrt(dx * dx + dy * dy) / half_diag
    factor = strength * r * r
    src_x = (xg - dx * factor).astype(np.float32)
    src_y = (yg - dy * factor).astype(np.float32)
    return cv2.remap(img, src_x, src_y,
                     interpolation=cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_WRAP).astype(np.float32)


def apply_zoom_blur(img: np.ndarray,
                    strength: float,
                    cx_frac: float = 0.5,
                    cy_frac: float = 0.5,
                    samples: int = 12) -> np.ndarray:
    if strength < 1e-4 or not HAS_CV2:
        return img
    h, w = img.shape[:2]
    max_zoom_spread = 1.0 + strength * 0.25
    acc = np.zeros_like(img, dtype=np.float32)
    for i in range(samples):
        frac  = i / max(1, samples - 1)
        zoom  = 1.0 + (max_zoom_spread - 1.0) * frac
        cw = max(1, int(round(w / zoom)))
        ch = max(1, int(round(h / zoom)))
        cx_px, cy_px = cx_frac * w, cy_frac * h
        x0 = max(0, min(int(round(cx_px - cw / 2)), w - cw))
        y0 = max(0, min(int(round(cy_px - ch / 2)), h - ch))
        crop = img[y0:y0 + ch, x0:x0 + cw]
        resized = cv2.resize(crop, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        acc += resized * (1.0 - frac * 0.6)
    total_w = sum(1.0 - (i / max(1, samples - 1)) * 0.6 for i in range(samples))
    acc /= max(1e-8, total_w)
    blend = strength * 0.7
    return np.clip((1.0 - blend) * img + blend * acc, 0.0, 1.0).astype(np.float32)


def apply_chromatic_aberration(img: np.ndarray,
                                strength: float,
                                cx_frac: float = 0.5,
                                cy_frac: float = 0.5) -> np.ndarray:
    if abs(strength) < 1e-4 or not HAS_CV2:
        return img
    h, w = img.shape[:2]
    max_shift = strength * 0.03

    def _shift_channel(ch: int, zoom_factor: float) -> np.ndarray:
        cw = max(1, int(round(w / zoom_factor)))
        ch_h = max(1, int(round(h / zoom_factor)))
        cx_px, cy_px = cx_frac * w, cy_frac * h
        x0 = max(0, min(int(round(cx_px - cw / 2)), w - cw))
        y0 = max(0, min(int(round(cy_px - ch_h / 2)), h - ch_h))
        return cv2.resize(img[y0:y0 + ch_h, x0:x0 + cw, ch],
                          (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)

    out = img.copy()
    r_zoom = 1.0 - max_shift
    b_zoom = 1.0 + max_shift
    if r_zoom > 0.01:
        out[:, :, 0] = _shift_channel(0, r_zoom)
    out[:, :, 2] = _shift_channel(2, b_zoom)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def _apply_layer_effects(frame: np.ndarray,
                          t: float,
                          cx_frac: float, cy_frac: float,
                          fx: dict) -> np.ndarray:
    if not fx:
        return frame

    animate = bool(fx.get("animate_effects", True))
    if animate:
        zoom_vel = float(fx.get("zoom_velocity", 1.0))
        ramp = float(np.clip(zoom_vel, 0.0, 1.0))
    else:
        ramp = 1.0

    out = _ensure_rgb(frame)

    rs = float(fx.get("radial_stretch", 0.0)) * ramp
    if abs(rs) > 1e-4:
        out = apply_radial_stretch(out, rs, cx_frac, cy_frac)

    zb = float(fx.get("zoom_blur", 0.0)) * ramp
    if zb > 1e-4:
        out = apply_zoom_blur(out, zb, cx_frac, cy_frac,
                               int(fx.get("zoom_blur_samples", 12)))

    ca = float(fx.get("chroma", 0.0)) * ramp
    if abs(ca) > 1e-4:
        out = apply_chromatic_aberration(out, ca, cx_frac, cy_frac)

    return out


# ---------------------------------------------------------------------------
# GPU helpers
# ---------------------------------------------------------------------------

def _stars_with_depth(scene, depth, flat, zoom, zoom_wide, cx, cy, supersample):
    """`flat` (the part of the stars layer that belongs to no star, already cropped, H x W x 3) with
    every star of the StarScene added at its own depth. depth: (strength, subject's distance)."""
    return scene.draw(np.ascontiguousarray(flat, dtype=np.float32), zoom, zoom_wide, cx, cy,
                      depth[0], depth[1], supersample)


def _get_torch_device():
    try:
        import torch
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    except ImportError:
        return None


def _np_to_tensor(arr: np.ndarray, device):
    import torch
    t = torch.from_numpy(np.ascontiguousarray(arr)).to(device)
    return t.permute(2, 0, 1).unsqueeze(0)


def _tensor_to_np(t) -> np.ndarray:
    return t.squeeze(0).permute(1, 2, 0).cpu().numpy().astype(np.float32)


def _np_depth_to_tensor(dm: np.ndarray, device):
    import torch
    return torch.from_numpy(np.ascontiguousarray(dm)).to(device).unsqueeze(0).unsqueeze(0)


# ---------------------------------------------------------------------------
# GPU flat zoom crop
# ---------------------------------------------------------------------------

def _wrap_norm_coords(coords):
    """
    Fold normalised grid_sample coords (range [-1,1]) into torus wrap.
    Maps any value outside [-1,1] back using modulo so the image tiles seamlessly.
    """
    # Shift to [0,2], modulo 2, shift back to [-1,1]
    return ((coords + 1.0) % 2.0) - 1.0


def _zoom_crop_gpu(t, zoom: float, cx_frac: float, cy_frac: float,
                   out_h: int, out_w: int):
    """Zoom crop with torus wrap — no edge streaks or reflections."""
    import torch
    import torch.nn.functional as F

    _, C, H, W = t.shape

    # Centre in normalised coords (no clamping — wrap handles out-of-bounds)
    cx_n = float(cx_frac * 2.0 - 1.0)
    cy_n = float(cy_frac * 2.0 - 1.0)
    hx = 1.0 / max(zoom, 1e-4)
    hy = 1.0 / max(zoom, 1e-4)

    # Half-pixel centered linspace equivalent: endpoints inset by 0.5/out_*
    # of the half-extent, matching the CPU half-pixel grid.
    if out_w > 1:
        step_x = (2.0 * hx) / out_w
        gx = torch.linspace(cx_n - hx + 0.5 * step_x,
                            cx_n + hx - 0.5 * step_x,
                            out_w, device=t.device, dtype=torch.float32)
    else:
        gx = torch.tensor([cx_n], device=t.device, dtype=torch.float32)
    if out_h > 1:
        step_y = (2.0 * hy) / out_h
        gy = torch.linspace(cy_n - hy + 0.5 * step_y,
                            cy_n + hy - 0.5 * step_y,
                            out_h, device=t.device, dtype=torch.float32)
    else:
        gy = torch.tensor([cy_n], device=t.device, dtype=torch.float32)
    grid_y, grid_x = torch.meshgrid(gy, gx, indexing="ij")

    # Torus wrap: fold any out-of-range normalised coords back into [-1, 1]
    grid_x = _wrap_norm_coords(grid_x)
    grid_y = _wrap_norm_coords(grid_y)

    grid = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0)
    # zeros padding_mode is fine here because _wrap_norm_coords already keeps
    # all coords inside [-1, 1], so the padding zone is never reached.
    return F.grid_sample(t, grid, mode="bilinear", padding_mode="zeros", align_corners=True)


def _zoom_crop_stars_gpu(t, zoom, cx_frac, cy_frac, out_h, out_w,
                         supersample: int = 2,
                         depth_t=None, depth_strength: float = 0.0):
    """GPU star-aware crop: supersample then average-pool (≈ INTER_AREA)."""
    import torch.nn.functional as F
    ss = max(1, int(supersample))
    hi_h, hi_w = out_h * ss, out_w * ss
    if depth_t is not None and depth_strength > 1e-4:
        hi = _zoom_crop_depth_gpu(t, depth_t, zoom, depth_strength,
                                   cx_frac, cy_frac, hi_h, hi_w)
    else:
        hi = _zoom_crop_gpu(t, zoom, cx_frac, cy_frac, hi_h, hi_w)
    if ss == 1:
        return hi
    return F.avg_pool2d(hi, kernel_size=ss, stride=ss)


# ---------------------------------------------------------------------------
# GPU depth-aware zoom crop
# ---------------------------------------------------------------------------

def _zoom_crop_depth_gpu(t, depth_t, zoom_base, depth_strength,
                          cx_frac, cy_frac, out_h, out_w):
    import torch
    import torch.nn.functional as F

    if depth_strength < 1e-4:
        return _zoom_crop_gpu(t, zoom_base, cx_frac, cy_frac, out_h, out_w)

    _, C, H, W = t.shape
    dev = t.device

    cx_px = cx_frac * W
    cy_px = cy_frac * H
    crop_w = W / zoom_base
    crop_h = H / zoom_base

    cols = (torch.arange(out_w, device=dev, dtype=torch.float32) + 0.5) / out_w - 0.5
    rows = (torch.arange(out_h, device=dev, dtype=torch.float32) + 0.5) / out_h - 0.5
    v_g, u_g = torch.meshgrid(rows, cols, indexing="ij")

    base_src_x = cx_px + u_g * crop_w
    base_src_y = cy_px + v_g * crop_h

    # Torus wrap for depth map sampling
    norm_bx = _wrap_norm_coords((base_src_x % W) / (W - 1) * 2.0 - 1.0)
    norm_by = _wrap_norm_coords((base_src_y % H) / (H - 1) * 2.0 - 1.0)
    depth_grid = torch.stack([norm_bx, norm_by], dim=-1).unsqueeze(0)
    dm_sampled = F.grid_sample(depth_t, depth_grid,
                                mode="bilinear", padding_mode="zeros",
                                align_corners=True).squeeze(0).squeeze(0)

    dx = u_g * crop_w
    dy = v_g * crop_h
    dist = torch.sqrt(dx * dx + dy * dy).clamp(min=1e-6)
    nx = dx / dist
    ny = dy / dist

    dm_centerd = dm_sampled - 0.5
    parallax_px = dm_centerd * depth_strength * (zoom_base - 1.0) * 2.0

    # Torus wrap for final image sample
    final_src_x = (base_src_x - nx * parallax_px) % W
    final_src_y = (base_src_y - ny * parallax_px) % H

    norm_fx = _wrap_norm_coords(final_src_x / (W - 1) * 2.0 - 1.0)
    norm_fy = _wrap_norm_coords(final_src_y / (H - 1) * 2.0 - 1.0)
    grid = torch.stack([norm_fx, norm_fy], dim=-1).unsqueeze(0)

    return F.grid_sample(t, grid, mode="bilinear",
                          padding_mode="zeros", align_corners=True)


# ---------------------------------------------------------------------------
# GPU optical effects
# ---------------------------------------------------------------------------

def _radial_stretch_gpu(t, strength: float, cx_frac: float, cy_frac: float):
    import torch
    import torch.nn.functional as F
    if abs(strength) < 1e-4:
        return t
    _, C, H, W = t.shape
    dev = t.device
    xs = torch.linspace(-1, 1, W, device=dev, dtype=torch.float32)
    ys = torch.linspace(-1, 1, H, device=dev, dtype=torch.float32)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    cx_n = cx_frac * 2.0 - 1.0
    cy_n = cy_frac * 2.0 - 1.0
    dx, dy = grid_x - cx_n, grid_y - cy_n
    half_diag = (2.0 ** 2 + 2.0 ** 2) ** 0.5 / 2.0
    r = torch.sqrt(dx * dx + dy * dy) / half_diag
    factor = strength * r * r
    src_x = grid_x - dx * factor
    src_y = grid_y - dy * factor
    grid = torch.stack([_wrap_norm_coords(src_x), _wrap_norm_coords(src_y)], dim=-1).unsqueeze(0)
    return F.grid_sample(t, grid, mode="bilinear", padding_mode="zeros", align_corners=True)


def _zoom_blur_gpu(t, strength: float, cx_frac: float, cy_frac: float, samples: int = 12):
    import torch
    if strength < 1e-4:
        return t
    _, C, H, W = t.shape
    max_spread = 1.0 + strength * 0.25
    acc = torch.zeros_like(t)
    total_w = 0.0
    for i in range(samples):
        frac   = i / max(1, samples - 1)
        zoom   = 1.0 + (max_spread - 1.0) * frac
        weight = 1.0 - frac * 0.6
        acc    += _zoom_crop_gpu(t, zoom, cx_frac, cy_frac, H, W) * weight
        total_w += weight
    acc /= max(1e-8, total_w)
    blend = strength * 0.7
    return torch.clamp((1.0 - blend) * t + blend * acc, 0.0, 1.0)


def _chroma_gpu(t, strength: float, cx_frac: float, cy_frac: float):
    import torch
    import torch.nn.functional as F
    if abs(strength) < 1e-4:
        return t
    _, C, H, W = t.shape
    dev = t.device
    max_shift = strength * 0.03
    r_zoom = 1.0 - max_shift
    b_zoom = 1.0 + max_shift

    def _channel_grid(zoom_factor: float):
        cw = W / zoom_factor
        ch = H / zoom_factor
        cx_px = cx_frac * W
        cy_px = cy_frac * H
        x0 = float(np.clip(cx_px - cw / 2.0, 0.0, W - cw))
        y0 = float(np.clip(cy_px - ch / 2.0, 0.0, H - ch))
        out_xs = torch.arange(W, device=dev, dtype=torch.float32)
        src_xs = x0 + out_xs * (cw / W)
        norm_xs = (src_xs / (W - 1)) * 2.0 - 1.0
        out_ys = torch.arange(H, device=dev, dtype=torch.float32)
        src_ys = y0 + out_ys * (ch / H)
        norm_ys = (src_ys / (H - 1)) * 2.0 - 1.0
        grid_x = norm_xs.unsqueeze(0).expand(H, W)
        grid_y = norm_ys.unsqueeze(1).expand(H, W)
        return torch.stack([_wrap_norm_coords(grid_x), _wrap_norm_coords(grid_y)], dim=-1).unsqueeze(0)

    out = t.clone()
    if r_zoom > 0.01:
        out[:, 0:1] = F.grid_sample(t[:, 0:1], _channel_grid(r_zoom),
                                     mode="bilinear", padding_mode="zeros", align_corners=True)
    out[:, 2:3] = F.grid_sample(t[:, 2:3], _channel_grid(b_zoom),
                                 mode="bilinear", padding_mode="zeros", align_corners=True)
    return torch.clamp(out, 0.0, 1.0)


def _screen_blend_gpu(a, b):
    return 1.0 - (1.0 - a) * (1.0 - b)


# ---------------------------------------------------------------------------
# CPU render_frame  (now with optional mid layer)
# ---------------------------------------------------------------------------

def render_frame(
    starless: np.ndarray,
    stars:    np.ndarray | None,
    t: float,
    sl_zoom_start: float, sl_zoom_end: float,
    sl_cx_start: float,   sl_cy_start: float,
    sl_cx_end: float,     sl_cy_end: float,
    sl_ease_fn,
    sl_fx: dict,
    st_zoom_start: float, st_zoom_end: float,
    st_cx_start: float,   st_cy_start: float,
    st_cx_end: float,     st_cy_end: float,
    st_ease_fn,
    st_fx: dict,
    out_h: int, out_w: int,
    sl_depth_map: np.ndarray | None = None,
    st_depth_map: np.ndarray | None = None,
    # ── stars blend mode (default Screen for back-compat) ─────────────
    st_blend_mode: str = "Screen",
    st_opacity: float = 1.0,
    # ── mid layer (all optional) ──────────────────────────────────────
    mid: np.ndarray | None = None,
    mid_zoom_start: float = 1.0, mid_zoom_end: float = 1.0,
    mid_cx_start: float = 0.5,   mid_cy_start: float = 0.5,
    mid_cx_end: float = 0.5,     mid_cy_end: float = 0.5,
    mid_ease_fn = None,
    mid_fx: dict | None = None,
    mid_blend_mode: str = "Screen",
    mid_opacity: float = 1.0,
    mid_depth_map: np.ndarray | None = None,
    # ── star depth: a StarScene made from `stars`, and (strength, subject's distance)
    st_scene=None,
    st_depth: tuple = (1.0, 1.0),
) -> np.ndarray:
    """
    Render one composited frame at normalised time t ∈ [0,1].

    Compositing order:
        base  = composite(starless, mid, blend_mode, opacity)   [if mid enabled]
        frame = screen(stars, base)
    """
    te_sl = sl_ease_fn(t)
    te_st = st_ease_fn(t)

    sl_zoom = sl_zoom_start + (sl_zoom_end - sl_zoom_start) * te_sl
    sl_cx   = sl_cx_start   + (sl_cx_end   - sl_cx_start)   * te_sl
    sl_cy   = sl_cy_start   + (sl_cy_end   - sl_cy_start)   * te_sl
    st_zoom = st_zoom_start + (st_zoom_end - st_zoom_start) * te_st
    st_cx   = st_cx_start   + (st_cx_end   - st_cx_start)   * te_st
    st_cy   = st_cy_start   + (st_cy_end   - st_cy_start)   * te_st

    eps = 0.005
    t_lo = max(0.0, t - eps)
    t_hi = min(1.0, t + eps)

    sl_vel_raw = (sl_ease_fn(t_hi) - sl_ease_fn(t_lo)) / max(t_hi - t_lo, 1e-9)
    st_vel_raw = (st_ease_fn(t_hi) - st_ease_fn(t_lo)) / max(t_hi - t_lo, 1e-9)
    sl_zoom_vel = float(np.clip(sl_vel_raw / 3.0, 0.0, 1.0))
    st_zoom_vel = float(np.clip(st_vel_raw / 3.0, 0.0, 1.0))

    dw_sl = float(sl_fx.get("depth_warp", 0.0))
    dw_st = float(st_fx.get("depth_warp", 0.0)) if st_scene is None else 0.0

    if sl_depth_map is not None and dw_sl > 1e-4:
        sl_frame = _zoom_crop_depth(starless, sl_depth_map, sl_zoom, dw_sl,
                                     sl_cx, sl_cy, out_h, out_w)
    else:
        sl_frame = _zoom_crop(starless, sl_zoom, sl_cx, sl_cy, out_h, out_w)

    sl_fx_post = {k: v for k, v in sl_fx.items() if k != "depth_warp"}
    sl_fx_post["zoom_velocity"] = sl_zoom_vel
    sl_rgb = _apply_layer_effects(_ensure_rgb(sl_frame), t, sl_cx, sl_cy, sl_fx_post)

    if stars is not None:
        # Stars: optional soft + supersample path to curb sub-pixel scintillation.
        stabilize = bool((st_fx or {}).get("stabilize_stars", True))
        ss = int((st_fx or {}).get("stars_supersample", 2 if stabilize else 1))
        stars_src = stars if st_scene is None else st_scene.rest
        if st_scene is None and stabilize and float((st_fx or {}).get("stabilize_sigma", 0.55)) > 1e-4:
            # Softening is expected to be pre-applied by the worker/preview for
            # full-res export; re-check via a cheap marker to avoid double-blur.
            if not bool((st_fx or {}).get("_stars_pre_softened", False)):
                stars_src = _soften_stars(
                    stars, float((st_fx or {}).get("stabilize_sigma", 0.55)))
        if stabilize or ss > 1:
            st_frame = _zoom_crop_stars(
                stars_src, st_zoom, st_cx, st_cy, out_h, out_w,
                supersample=ss,
                depth_map=st_depth_map if dw_st > 1e-4 else None,
                depth_strength=dw_st if dw_st > 1e-4 else 0.0,
            )
        elif st_depth_map is not None and dw_st > 1e-4:
            st_frame = _zoom_crop_depth(stars_src, st_depth_map, st_zoom, dw_st,
                                         st_cx, st_cy, out_h, out_w)
        else:
            st_frame = _zoom_crop(stars_src, st_zoom, st_cx, st_cy, out_h, out_w)
        if st_scene is not None:
            st_frame = _stars_with_depth(st_scene, st_depth, st_frame, st_zoom,
                                         min(st_zoom_start, st_zoom_end), st_cx, st_cy, ss)
        st_fx_post = {k: v for k, v in st_fx.items() if k != "depth_warp"}
        st_fx_post["zoom_velocity"] = st_zoom_vel
        st_rgb = _apply_layer_effects(_ensure_rgb(st_frame), t, st_cx, st_cy, st_fx_post)
    else:
        st_rgb = None

    # ── mid layer ────────────────────────────────────────────────────
    if mid is not None and mid_ease_fn is not None:
        te_mid = mid_ease_fn(t)
        m_zoom = mid_zoom_start + (mid_zoom_end - mid_zoom_start) * te_mid
        m_cx   = mid_cx_start   + (mid_cx_end   - mid_cx_start)   * te_mid
        m_cy   = mid_cy_start   + (mid_cy_end   - mid_cy_start)   * te_mid

        mid_vel_raw = (mid_ease_fn(t_hi) - mid_ease_fn(t_lo)) / max(t_hi - t_lo, 1e-9)
        mid_zoom_vel = float(np.clip(mid_vel_raw / 3.0, 0.0, 1.0))

        fx_m = dict(mid_fx or {})
        dw_m = float(fx_m.get("depth_warp", 0.0))
        if mid_depth_map is not None and dw_m > 1e-4:
            mid_frame = _zoom_crop_depth(mid, mid_depth_map, m_zoom, dw_m,
                                          m_cx, m_cy, out_h, out_w)
        else:
            mid_frame = _zoom_crop(mid, m_zoom, m_cx, m_cy, out_h, out_w)

        fx_m_post = {k: v for k, v in fx_m.items() if k != "depth_warp"}
        fx_m_post["zoom_velocity"] = mid_zoom_vel
        mid_rgb = _apply_layer_effects(_ensure_rgb(mid_frame), t, m_cx, m_cy, fx_m_post)

        # Composite: mid blended over starless
        base_rgb = _blend_mid_cpu(sl_rgb, mid_rgb, mid_blend_mode, mid_opacity,
                                  threshold=fx_m.get("threshold", 0.2),
                                  feather=fx_m.get("feather", 0.1))
    else:
        base_rgb = sl_rgb

    # Stars blended on top of the base using the selected blend mode (optional)
    if st_rgb is not None:
        st_fx_blend = {
            "threshold": (st_fx or {}).get("threshold", 0.2),
            "feather":   (st_fx or {}).get("feather",   0.1),
        }
        result = _blend_mid_cpu(base_rgb, st_rgb, st_blend_mode, st_opacity, **st_fx_blend)
    else:
        result = base_rgb
    return np.clip(result, 0.0, 1.0).astype(np.float32)


# ---------------------------------------------------------------------------
# GPU render_frame  (now with optional mid layer)
# ---------------------------------------------------------------------------

def render_frame_gpu(
    starless_t, stars_t,   # stars_t may be None
    t: float,
    sl_zoom_start, sl_zoom_end,
    sl_cx_start, sl_cy_start,
    sl_cx_end,   sl_cy_end,
    sl_ease_fn,  sl_fx: dict,
    st_zoom_start, st_zoom_end,
    st_cx_start, st_cy_start,
    st_cx_end,   st_cy_end,
    st_ease_fn,  st_fx: dict,
    out_h: int,  out_w: int,
    sl_depth_t=None,
    st_depth_t=None,
    # ── stars blend mode (default Screen for back-compat) ─────────────
    st_blend_mode: str = "Screen",
    st_opacity: float = 1.0,
    # ── mid layer ────────────────────────────────────────────────────
    mid_t=None,
    mid_zoom_start: float = 1.0, mid_zoom_end: float = 1.0,
    mid_cx_start: float = 0.5,   mid_cy_start: float = 0.5,
    mid_cx_end: float = 0.5,     mid_cy_end: float = 0.5,
    mid_ease_fn = None,
    mid_fx: dict | None = None,
    mid_blend_mode: str = "Screen",
    mid_opacity: float = 1.0,
    mid_depth_t=None,
    # ── star depth: the StarScene whose `rest` is stars_t, and (strength, subject's distance)
    st_scene=None,
    st_depth: tuple = (1.0, 1.0),
) -> np.ndarray:
    import torch

    te_sl = sl_ease_fn(t);  te_st = st_ease_fn(t)

    sl_zoom = sl_zoom_start + (sl_zoom_end - sl_zoom_start) * te_sl
    sl_cx   = sl_cx_start   + (sl_cx_end   - sl_cx_start)   * te_sl
    sl_cy   = sl_cy_start   + (sl_cy_end   - sl_cy_start)   * te_sl
    st_zoom = st_zoom_start + (st_zoom_end - st_zoom_start) * te_st
    st_cx   = st_cx_start   + (st_cx_end   - st_cx_start)   * te_st
    st_cy   = st_cy_start   + (st_cy_end   - st_cy_start)   * te_st

    dw_sl = float(sl_fx.get("depth_warp", 0.0))
    dw_st = float(st_fx.get("depth_warp", 0.0)) if st_scene is None else 0.0

    if sl_depth_t is not None and dw_sl > 1e-4:
        sl_frame = _zoom_crop_depth_gpu(starless_t, sl_depth_t, sl_zoom, dw_sl,
                                         sl_cx, sl_cy, out_h, out_w)
    else:
        sl_frame = _zoom_crop_gpu(starless_t, sl_zoom, sl_cx, sl_cy, out_h, out_w)

    eps = 0.005
    t_lo, t_hi = max(0.0, t - eps), min(1.0, t + eps)
    sl_vel_raw = (sl_ease_fn(t_hi) - sl_ease_fn(t_lo)) / max(t_hi - t_lo, 1e-9)

    animate_sl = bool(sl_fx.get("animate_effects", True))
    ramp_sl = float(np.clip(sl_vel_raw / 3.0, 0.0, 1.0)) if animate_sl else 1.0

    # Starless effects
    rs = float(sl_fx.get("radial_stretch", 0.0)) * ramp_sl
    if abs(rs) > 1e-4:
        sl_frame = _radial_stretch_gpu(sl_frame, rs, sl_cx, sl_cy)
    zb = float(sl_fx.get("zoom_blur", 0.0)) * ramp_sl
    if zb > 1e-4:
        sl_frame = _zoom_blur_gpu(sl_frame, zb, sl_cx, sl_cy,
                                   int(sl_fx.get("zoom_blur_samples", 12)))
    ca = float(sl_fx.get("chroma", 0.0)) * ramp_sl
    if abs(ca) > 1e-4:
        sl_frame = _chroma_gpu(sl_frame, ca, sl_cx, sl_cy)

    # Stars effects (optional)
    st_frame = None
    if stars_t is not None:
        stabilize = bool((st_fx or {}).get("stabilize_stars", True))
        ss = int((st_fx or {}).get("stars_supersample", 2 if stabilize else 1))
        if stabilize or ss > 1:
            st_frame = _zoom_crop_stars_gpu(
                stars_t, st_zoom, st_cx, st_cy, out_h, out_w,
                supersample=ss,
                depth_t=st_depth_t if dw_st > 1e-4 else None,
                depth_strength=dw_st if dw_st > 1e-4 else 0.0,
            )
        elif st_depth_t is not None and dw_st > 1e-4:
            st_frame = _zoom_crop_depth_gpu(stars_t, st_depth_t, st_zoom, dw_st,
                                             st_cx, st_cy, out_h, out_w)
        else:
            st_frame = _zoom_crop_gpu(stars_t, st_zoom, st_cx, st_cy, out_h, out_w)
        if st_scene is not None:
            own = _stars_with_depth(st_scene, st_depth, np.zeros((out_h, out_w, 3), np.float32), st_zoom,
                                    min(st_zoom_start, st_zoom_end), st_cx, st_cy, ss)
            st_frame = torch.clamp(st_frame + _np_to_tensor(own, st_frame.device), 0.0, 1.0)
        st_vel_raw = (st_ease_fn(t_hi) - st_ease_fn(t_lo)) / max(t_hi - t_lo, 1e-9)
        animate_st = bool(st_fx.get("animate_effects", True))
        ramp_st = float(np.clip(st_vel_raw / 3.0, 0.0, 1.0)) if animate_st else 1.0
        rs = float(st_fx.get("radial_stretch", 0.0)) * ramp_st
        if abs(rs) > 1e-4:
            st_frame = _radial_stretch_gpu(st_frame, rs, st_cx, st_cy)
        zb = float(st_fx.get("zoom_blur", 0.0)) * ramp_st
        if zb > 1e-4:
            st_frame = _zoom_blur_gpu(st_frame, zb, st_cx, st_cy,
                                       int(st_fx.get("zoom_blur_samples", 12)))
        ca = float(st_fx.get("chroma", 0.0)) * ramp_st
        if abs(ca) > 1e-4:
            st_frame = _chroma_gpu(st_frame, ca, st_cx, st_cy)

    # ── mid layer ────────────────────────────────────────────────────
    if mid_t is not None and mid_ease_fn is not None:
        te_mid = mid_ease_fn(t)
        m_zoom = mid_zoom_start + (mid_zoom_end - mid_zoom_start) * te_mid
        m_cx   = mid_cx_start   + (mid_cx_end   - mid_cx_start)   * te_mid
        m_cy   = mid_cy_start   + (mid_cy_end   - mid_cy_start)   * te_mid

        mid_vel_raw = (mid_ease_fn(t_hi) - mid_ease_fn(t_lo)) / max(t_hi - t_lo, 1e-9)
        fx_m = dict(mid_fx or {})
        animate_m = bool(fx_m.get("animate_effects", True))
        ramp_m = float(np.clip(mid_vel_raw / 3.0, 0.0, 1.0)) if animate_m else 1.0

        dw_m = float(fx_m.get("depth_warp", 0.0))
        if mid_depth_t is not None and dw_m > 1e-4:
            mid_frame = _zoom_crop_depth_gpu(mid_t, mid_depth_t, m_zoom, dw_m,
                                              m_cx, m_cy, out_h, out_w)
        else:
            mid_frame = _zoom_crop_gpu(mid_t, m_zoom, m_cx, m_cy, out_h, out_w)

        rs = float(fx_m.get("radial_stretch", 0.0)) * ramp_m
        if abs(rs) > 1e-4:
            mid_frame = _radial_stretch_gpu(mid_frame, rs, m_cx, m_cy)
        zb = float(fx_m.get("zoom_blur", 0.0)) * ramp_m
        if zb > 1e-4:
            mid_frame = _zoom_blur_gpu(mid_frame, zb, m_cx, m_cy,
                                        int(fx_m.get("zoom_blur_samples", 12)))
        ca = float(fx_m.get("chroma", 0.0)) * ramp_m
        if abs(ca) > 1e-4:
            mid_frame = _chroma_gpu(mid_frame, ca, m_cx, m_cy)

        base_frame = _blend_mid_gpu(sl_frame, mid_frame, mid_blend_mode, mid_opacity,
                                    threshold=float(fx_m.get("threshold", 0.2)),
                                    feather=float(fx_m.get("feather", 0.1)))
    else:
        base_frame = sl_frame

    # Stars blended on top of base (optional)
    if st_frame is not None:
        composited = torch.clamp(
            _blend_mid_gpu(base_frame, st_frame, st_blend_mode, st_opacity,
                           threshold=float(st_fx.get("threshold", 0.2) if st_fx else 0.2),
                           feather=float(st_fx.get("feather", 0.1) if st_fx else 0.1)),
            0.0, 1.0
        )
    else:
        composited = torch.clamp(base_frame, 0.0, 1.0)
    return _tensor_to_np(composited)


# ---------------------------------------------------------------------------
# Portable video writer  (OpenCV codecs → imageio-ffmpeg fallback)
# ---------------------------------------------------------------------------

def _open_video_writer_portable(requested_path: str, size: tuple[int, int], fps: float):
    """
    Try several (container, fourcc) combos. Prefer H.264 when available —
    mp4v alone tends to mosquito-noise bright star cores.
    Returns (writer, out_path, backend_name) or (None, None, None).
    """
    if not HAS_CV2:
        return None, None, None

    tw, th = size
    candidates = [
        (".mp4", "avc1", "OpenCV-avc1"),
        (".mp4", "H264", "OpenCV-H264"),
        (".mp4", "mp4v", "OpenCV-mp4v"),
        (".avi", "MJPG", "OpenCV-MJPG"),
    ]
    base, _ = os.path.splitext(requested_path)

    for ext, fourcc_tag, label in candidates:
        out_path = base + ext
        fourcc = cv2.VideoWriter_fourcc(*fourcc_tag)
        vw = cv2.VideoWriter(out_path, fourcc, float(fps), (tw, th))
        ok = vw.isOpened()
        try:
            vw.release()
        except Exception:
            pass
        try:
            if os.path.exists(out_path) and os.path.getsize(out_path) < 1024:
                os.remove(out_path)
        except Exception:
            pass
        if ok:
            vw2 = cv2.VideoWriter(out_path, fourcc, float(fps), (tw, th))
            if vw2.isOpened():
                return vw2, out_path, label

    try:
        import imageio
        out_path = base + ".mp4"
        writer = imageio.get_writer(out_path, fps=float(fps), macro_block_size=None)
        return writer, out_path, "imageio-ffmpeg"
    except Exception:
        return None, None, None


def _frame_to_u8(frame_f32: np.ndarray) -> np.ndarray:
    """Round-to-nearest uint8 (truncation chatters on oscillating star peaks)."""
    return np.rint(np.clip(frame_f32, 0.0, 1.0) * 255.0).astype(np.uint8)


# ---------------------------------------------------------------------------
# Star depth thread
# ---------------------------------------------------------------------------

_LIVE_DEPTH_WORKERS: set = set()    # one still measuring outlives its closed window until it finishes


class _StarDepthWorker(QThread):
    """Finds the stars of the full-size stars image and their distances (or takes `fld` if they are
    known), then takes the working-size image apart for the preview."""
    done = pyqtSignal(object, object, object, str)      # this worker, StarField, StarScene, error

    def __init__(self, full, work, want, fld=None, wcs=None, year=None, use_gaia=True, soften=0.0):
        super().__init__(None)
        self.full, self.work, self.want = full, work, want
        self._fld, self._wcs, self._year = fld, wcs, year
        self._use_gaia, self._soften = use_gaia, soften
        for w in list(_LIVE_DEPTH_WORKERS):
            if w.isFinished():
                _LIVE_DEPTH_WORKERS.discard(w)
        _LIVE_DEPTH_WORKERS.add(self)

    def run(self):
        fld = scene = None
        err = ""
        try:
            from setiastro.saspro import star_depth
            fld = self._fld or star_depth.build_field(self.full, self._wcs, self._year, self._use_gaia)
            if fld.x.size:
                scene = star_depth.StarScene(_soften_stars(self.work, self._soften), fld)
                # compiles the drawing code here, not in the preview
                scene.draw(np.zeros((8, 8, 3), np.float32), 1.0, 1.0, 0.5, 0.5, 1.0)
        except Exception as e:
            print(f"[Flythrough] star depth failed: {e}")
            err = str(e) or type(e).__name__
        self.done.emit(self, fld, scene, err)


# ---------------------------------------------------------------------------
# Render worker thread
# ---------------------------------------------------------------------------

class _FlythroughWorker(QThread):
    progress = pyqtSignal(int, int, str)
    finished = pyqtSignal(bool, str)

    def __init__(self, params: dict, parent=None):
        super().__init__(parent)
        self._p      = params
        self._cancel = False

    def cancel(self):
        self._cancel = True

    def run(self):
        p = self._p
        try:
            starless_np = _ensure_rgb(p["starless"])
            stars_np    = _ensure_rgb(p["stars"]) if p.get("stars") is not None else None
            mid_np      = _ensure_rgb(p["mid"]) if p.get("mid") is not None else None

            fps      = int(p["fps"])
            duration = float(p["duration"])
            n_frames = max(1, int(round(fps * duration)))
            out_w    = int(p["out_w"])
            out_h    = int(p["out_h"])
            out_path = str(p["out_path"])

            sl_ease_fn  = EASE_FUNCTIONS.get(p.get("sl_ease",  "Ease In-Out"), _ease_in_out)
            st_ease_fn  = EASE_FUNCTIONS.get(p.get("st_ease",  "Ease In-Out"), _ease_in_out)
            mid_ease_fn = EASE_FUNCTIONS.get(p.get("mid_ease", "Ease In-Out"), _ease_in_out)
            sl_fx  = dict(p.get("sl_fx",  {}) or {})
            st_fx  = dict(p.get("st_fx",  {}) or {})
            mid_fx = dict(p.get("mid_fx", {}) or {})

            mid_blend_mode = str(p.get("mid_blend_mode", "Screen"))
            mid_opacity    = float(p.get("mid_opacity", 1.0))
            st_blend_mode  = str(p.get("st_blend_mode", "Screen"))
            st_opacity     = float(p.get("st_opacity", 1.0))

            if not HAS_CV2:
                self.finished.emit(False, self.tr("OpenCV (cv2) is required for video export."))
                return

            # Soften stars once up-front so cores span >1 px before motion resample.
            if (stars_np is not None
                    and bool(st_fx.get("stabilize_stars", True))
                    and float(st_fx.get("stabilize_sigma", 0.55)) > 1e-4):
                stars_np = _soften_stars(stars_np, float(st_fx.get("stabilize_sigma", 0.55)))
                st_fx["_stars_pre_softened"] = True
            st_fx.setdefault("stabilize_stars", True)
            if st_fx.get("stabilize_stars", True):
                st_fx.setdefault("stars_supersample", 2)

            # Every star at its own depth: the stars layer becomes a scene
            st_scene, st_depth = None, (1.0, 1.0)
            sd = p.get("star_depth")
            if stars_np is not None and sd:
                try:
                    from setiastro.saspro import star_depth
                    self.progress.emit(0, n_frames, self.tr("Placing the stars in depth…"))
                    fld = sd.get("field") or star_depth.build_field(
                        _ensure_rgb(p["stars"]), sd.get("wcs"), sd.get("year"), sd.get("use_gaia", True))
                    if fld.x.size:
                        st_scene = star_depth.StarScene(stars_np, fld)
                        stars_np = st_scene.rest
                        st_depth = (float(sd.get("strength", 1.0)), fld.subject_rel(sd.get("subject_ly", 0)))
                        st_fx.pop("depth_warp", None)
                except Exception as e:
                    print(f"[Flythrough] star depth failed, the stars stay in one layer: {e}")
                    st_scene = None

            # Pre-compute depth maps
            sl_depth_map = None
            if sl_fx.get("depth_warp", 0.0) > 1e-4:
                sl_depth_map = _build_depth_map(
                    starless_np,
                    blur_sigma=float(sl_fx.get("depth_blur_sigma", 8.0)),
                    invert=bool(sl_fx.get("depth_invert", False)))

            st_depth_map = None
            if stars_np is not None and st_fx.get("depth_warp", 0.0) > 1e-4:
                st_depth_map = _build_depth_map(
                    stars_np,
                    blur_sigma=float(st_fx.get("depth_blur_sigma", 8.0)),
                    invert=bool(st_fx.get("depth_invert", False)))

            mid_depth_map = None
            if mid_np is not None and mid_fx.get("depth_warp", 0.0) > 1e-4:
                mid_depth_map = _build_depth_map(
                    mid_np,
                    blur_sigma=float(mid_fx.get("depth_blur_sigma", 8.0)),
                    invert=bool(mid_fx.get("depth_invert", False)))

            # GPU setup
            device  = _get_torch_device()
            use_gpu = device is not None and str(device) != "cpu"
            starless_t = stars_t = mid_t_gpu = None
            sl_depth_t = st_depth_t = mid_depth_t = None

            if use_gpu:
                try:
                    import torch
                    starless_t = _np_to_tensor(starless_np, device)
                    stars_t    = _np_to_tensor(stars_np, device) if stars_np is not None else None
                    if mid_np is not None:
                        mid_t_gpu = _np_to_tensor(mid_np, device)
                    if sl_depth_map is not None:
                        sl_depth_t = _np_depth_to_tensor(sl_depth_map, device)
                    if st_depth_map is not None:
                        st_depth_t = _np_depth_to_tensor(st_depth_map, device)
                    if mid_depth_map is not None:
                        mid_depth_t = _np_depth_to_tensor(mid_depth_map, device)
                    self.progress.emit(0, n_frames,
                                       self.tr("GPU render on {0} — {1} frames").format(device, n_frames))
                except Exception as e:
                    print(f"[Flythrough] GPU init failed, falling back to CPU: {e}")
                    use_gpu = False

            writer, out_path, backend = _open_video_writer_portable(
                out_path, (out_w, out_h), float(fps))
            if writer is None:
                self.finished.emit(False,
                    self.tr("Could not open video file for writing:\n{0}\n\n"
                            "Tip: install FFmpeg or `pip install imageio[ffmpeg]`.").format(
                                p.get("out_path", "")))
                return
            using_imageio = (backend == "imageio-ffmpeg")
            self.progress.emit(0, n_frames,
                               self.tr("Writing with {0}").format(backend))

            for i in range(n_frames):
                if self._cancel:
                    try:
                        writer.close() if using_imageio else writer.release()
                    except Exception:
                        pass
                    try:
                        os.unlink(out_path)
                    except Exception:
                        pass
                    self.finished.emit(False, "Cancelled.")
                    return

                t = i / max(1, n_frames - 1)

                if use_gpu:
                    try:
                        frame_f32 = render_frame_gpu(
                            starless_t, stars_t, t,
                            p["sl_zoom_start"], p["sl_zoom_end"],
                            p["sl_cx_start"],   p["sl_cy_start"],
                            p["sl_cx_end"],     p["sl_cy_end"],
                            sl_ease_fn, sl_fx,
                            p["st_zoom_start"], p["st_zoom_end"],
                            p["st_cx_start"],   p["st_cy_start"],
                            p["st_cx_end"],     p["st_cy_end"],
                            st_ease_fn, st_fx,
                            out_h, out_w,
                            sl_depth_t=sl_depth_t,
                            st_depth_t=st_depth_t,
                            st_blend_mode=st_blend_mode,
                            st_opacity=st_opacity,
                            mid_t=mid_t_gpu,
                            mid_zoom_start=p.get("mid_zoom_start", 1.0),
                            mid_zoom_end=p.get("mid_zoom_end", 1.0),
                            mid_cx_start=p.get("mid_cx_start", 0.5),
                            mid_cy_start=p.get("mid_cy_start", 0.5),
                            mid_cx_end=p.get("mid_cx_end", 0.5),
                            mid_cy_end=p.get("mid_cy_end", 0.5),
                            mid_ease_fn=mid_ease_fn,
                            mid_fx=mid_fx,
                            mid_blend_mode=mid_blend_mode,
                            mid_opacity=mid_opacity,
                            mid_depth_t=mid_depth_t,
                            st_scene=st_scene, st_depth=st_depth,
                        )
                    except Exception as e:
                        print(f"[Flythrough] GPU frame {i} failed, switching to CPU: {e}")
                        use_gpu = False

                if not use_gpu:
                    frame_f32 = render_frame(
                        starless_np, stars_np, t,
                        p["sl_zoom_start"], p["sl_zoom_end"],
                        p["sl_cx_start"],   p["sl_cy_start"],
                        p["sl_cx_end"],     p["sl_cy_end"],
                        sl_ease_fn, sl_fx,
                        p["st_zoom_start"], p["st_zoom_end"],
                        p["st_cx_start"],   p["st_cy_start"],
                        p["st_cx_end"],     p["st_cy_end"],
                        st_ease_fn, st_fx,
                        out_h, out_w,
                        sl_depth_map=sl_depth_map,
                        st_depth_map=st_depth_map,
                        st_blend_mode=st_blend_mode,
                        st_opacity=st_opacity,
                        mid=mid_np,
                        mid_zoom_start=p.get("mid_zoom_start", 1.0),
                        mid_zoom_end=p.get("mid_zoom_end", 1.0),
                        mid_cx_start=p.get("mid_cx_start", 0.5),
                        mid_cy_start=p.get("mid_cy_start", 0.5),
                        mid_cx_end=p.get("mid_cx_end", 0.5),
                        mid_cy_end=p.get("mid_cy_end", 0.5),
                        mid_ease_fn=mid_ease_fn,
                        mid_fx=mid_fx,
                        mid_blend_mode=mid_blend_mode,
                        mid_opacity=mid_opacity,
                        mid_depth_map=mid_depth_map,
                        st_scene=st_scene, st_depth=st_depth,
                    )

                frame_u8 = _frame_to_u8(frame_f32)
                if using_imageio:
                    writer.append_data(frame_u8)  # RGB
                else:
                    writer.write(cv2.cvtColor(frame_u8, cv2.COLOR_RGB2BGR))
                render_backend = "GPU" if use_gpu else "CPU"
                self.progress.emit(i + 1, n_frames,
                                   self.tr("[{0}] Frame {1}/{2}").format(render_backend, i + 1, n_frames))

            try:
                writer.close() if using_imageio else writer.release()
            except Exception:
                pass
            self.finished.emit(True, out_path)

        except Exception as e:
            self.finished.emit(False, str(e))


# ---------------------------------------------------------------------------
# Center-picker label
# ---------------------------------------------------------------------------

class _centerPickerLabel(QLabel):
    pointPicked = pyqtSignal(float, float)
    pickCancelled = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(240, 160)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self._markers: list = []
        self._qimg: QImage | None = None

    def set_image(self, arr: np.ndarray):
        rgb  = _ensure_rgb(arr)
        buf8 = np.ascontiguousarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8))
        h, w, _ = buf8.shape
        self._qimg = QImage(buf8.tobytes(), w, h, w * 3, QImage.Format.Format_RGB888)
        self._repaint_scaled()

    def set_markers(self, markers: list):
        self._markers = list(markers)
        self._repaint_scaled()

    def _repaint_scaled(self):
        if self._qimg is None:
            return
        pm = QPixmap.fromImage(self._qimg).scaled(
            self.width(), self.height(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        from PyQt6.QtGui import QPainter, QPen, QColor, QFont
        painter = QPainter(pm)
        font = QFont(); font.setPixelSize(11); font.setBold(True)
        painter.setFont(font)
        for fx, fy, colour, label_text in self._markers:
            px = int(fx * pm.width())
            py = int(fy * pm.height())
            pen = QPen(QColor(colour), 2)
            painter.setPen(pen)
            r = 6
            painter.drawEllipse(px - r, py - r, 2 * r, 2 * r)
            painter.drawLine(px - r - 3, py, px + r + 3, py)
            painter.drawLine(px, py - r - 3, px, py + r + 3)
            painter.setPen(QPen(QColor("white"), 1))
            painter.drawText(px + r + 3, py - 3, label_text)
        painter.end()
        full = QPixmap(self.width(), self.height())
        full.fill(Qt.GlobalColor.black)
        p2 = QPainter(full)
        off_x = max(0, (self.width()  - pm.width())  // 2)
        off_y = max(0, (self.height() - pm.height()) // 2)
        p2.drawPixmap(off_x, off_y, pm)
        p2.end()
        self.setPixmap(full)

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        self._repaint_scaled()

    def mousePressEvent(self, ev):
        if ev.button() == Qt.MouseButton.RightButton:
            self.pickCancelled.emit()
            return
        if ev.button() != Qt.MouseButton.LeftButton or self._qimg is None:
            return
        pm_w, pm_h   = self._qimg.width(), self._qimg.height()
        lbl_w, lbl_h = self.width(), self.height()
        scale  = min(lbl_w / pm_w, lbl_h / pm_h)
        disp_w = int(pm_w * scale); disp_h = int(pm_h * scale)
        off_x  = (lbl_w - disp_w) // 2; off_y = (lbl_h - disp_h) // 2
        px = ev.position().x() - off_x
        py = ev.position().y() - off_y
        if px < 0 or py < 0 or px > disp_w or py > disp_h:
            return
        self.pointPicked.emit(
            float(np.clip(px / max(1, disp_w), 0.0, 1.0)),
            float(np.clip(py / max(1, disp_h), 0.0, 1.0)))


# ---------------------------------------------------------------------------
# Slider row helper
# ---------------------------------------------------------------------------

def _slider_row(label: str, lo: float, hi: float, default: float,
                decimals: int = 2, scale: int = 100):
    row = QWidget()
    h   = QHBoxLayout(row)
    h.setContentsMargins(0, 0, 0, 0); h.setSpacing(6)
    h.addWidget(QLabel(label))
    sld = QSlider(Qt.Orientation.Horizontal)
    sld.setRange(int(lo * scale), int(hi * scale))
    sld.setValue(int(default * scale))
    h.addWidget(sld, 1)
    lbl = QLabel(f"{default:.{decimals}f}")
    lbl.setFixedWidth(42)
    h.addWidget(lbl)
    sld.valueChanged.connect(lambda v, l=lbl, d=decimals, s=scale:
                             l.setText(f"{v/s:.{d}f}"))
    return row, sld, lbl


# ---------------------------------------------------------------------------
# Per-layer panel  (unchanged except minor naming)
# ---------------------------------------------------------------------------

def _luminance(q: QColor) -> float:
    """WCAG relative luminance of `q`."""
    def ch(v):
        v /= 255.0
        return v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4
    return 0.2126 * ch(q.red()) + 0.7152 * ch(q.green()) + 0.0722 * ch(q.blue())


def _accent_text(accent: str) -> str:
    """`accent` for a panel title. On a dark theme it is used as is; on a
    light one the pale accents (light blue, yellow, green) are darkened,
    keeping their hue, until they read against the window at 4.5:1."""
    c = theme_colors()
    col = QColor(accent)
    if c.dark:
        return col.name()
    bg = _luminance(c.window)
    out, t = col, 0.0
    while t < 0.95 and (bg + 0.05) / (_luminance(out) + 0.05) < 4.5:
        t += 0.05
        out = mix(col, QColor(0, 0, 0), t)
    return out.name()


def _panel_sheet(accent: str) -> str:
    """A layer panel's frame in its accent, the title readable in any theme."""
    t = _accent_text(accent)
    return f"""
        QGroupBox {{
            border: 2px solid {accent};
            border-radius: 5px;
            margin-top: 10px;
            padding-top: 6px;
            font-weight: bold;
            color: {t};
        }}
        QGroupBox::title {{
            subcontrol-origin: margin;
            subcontrol-position: top left;
            padding: 0 6px;
            color: {t};
        }}
    """


def _inner_box_sheet(accent: str) -> str:
    # the accent at alpha 0x88 as rgba(): Qt reads "#rrggbb" + "88" as
    # #AARRGGBB, which drew this border in some other colour
    ac = QColor(accent)
    return f"""
            QGroupBox {{
                border: 1px solid rgba({ac.red()},{ac.green()},{ac.blue()},136);
                border-radius: 4px;
                margin-top: 8px;
                padding-top: 4px;
                font-weight: normal;
                color: {_accent_text(accent)};
            }}
            QGroupBox::title {{
                subcontrol-origin: margin; subcontrol-position: top left; padding: 0 4px;
            }}
        """


class _StarDepthBox(QGroupBox):
    """Stars layer only: where each star's distance comes from, and how strongly it shows."""
    modeChanged = pyqtSignal()      # the distances have to be measured again
    lookChanged = pyqtSignal()      # only the picture changes

    def __init__(self, accent: str, parent=None):
        super().__init__(parent)
        self.setTitle(self.tr("Star Depth"))
        keep_themed(self, lambda: _inner_box_sheet(accent))
        v = QVBoxLayout(self)
        v.setSpacing(4)
        row = QHBoxLayout()
        row.addWidget(QLabel(self.tr("Distances:")))
        self.cmb_mode = QComboBox()
        self.cmb_mode.addItem(self.tr("Gaia (real)"), "gaia")
        self.cmb_mode.addItem(self.tr("Random"), "random")
        self.cmb_mode.addItem(self.tr("Off (one flat layer)"), "flat")
        self.cmb_mode.setToolTip(self.tr(
            "Gaia: each star moves by its real distance, from its Gaia parallax. The image needs a plate "
            "solution; without one the depths are random. Random: made-up distances, bright stars nearer on "
            "average. Off: all stars move together."))
        row.addWidget(self.cmb_mode, 1)
        v.addLayout(row)
        self.row_strength, self.sld_strength, _ = _slider_row(self.tr("Strength:"), 0.0, 1.5, 1.0)
        self.row_strength.setToolTip(self.tr(
            "How much the distances show. 1 = as they are, 0 = one flat layer. Lower it if too many bright "
            "stars fly past, raise it for a deeper field."))
        v.addWidget(self.row_strength)
        self.row_subject = QWidget()
        h = QHBoxLayout(self.row_subject)
        h.setContentsMargins(0, 0, 0, 0)
        h.addWidget(QLabel(self.tr("Subject distance:")))
        self.sp_subject = QSpinBox()
        self.sp_subject.setRange(0, 200000)
        self.sp_subject.setSingleStep(50)
        self.sp_subject.setSuffix(self.tr(" ly"))
        self.sp_subject.setSpecialValueText(self.tr("Auto"))
        self.row_subject.setToolTip(self.tr(
            "The distance of your nebula, cluster or galaxy: the point the camera flies toward. Stars at this "
            "distance follow the Zoom above, nearer ones rush past and farther ones hang back. Auto takes the "
            "distance of the image's brightest stars. Type the real one if you know it, for example 1344 for "
            "the Orion Nebula."))
        h.addWidget(self.sp_subject, 1)
        v.addWidget(self.row_subject)
        self.lbl_state = QLabel("")
        self.lbl_state.setWordWrap(True)
        soft_text(self.lbl_state, "font-size: 11px;")
        v.addWidget(self.lbl_state)
        self.cmb_mode.currentIndexChanged.connect(self._on_mode)
        self.sld_strength.valueChanged.connect(lambda _v: self.lookChanged.emit())
        self.sp_subject.valueChanged.connect(lambda _v: self.lookChanged.emit())
        self.show_field(None)

    def _on_mode(self):
        self.show_field(None)
        self.modeChanged.emit()

    def mode(self) -> str:
        return self.cmb_mode.currentData()

    def strength(self) -> float:
        return self.sld_strength.value() / 100.0

    def subject_ly(self) -> int:
        """0 = automatic."""
        return self.sp_subject.value()

    def show_measuring(self):
        self.lbl_state.setText(self.tr("Measuring star depths…"))
        self.lbl_state.setVisible(True)

    def show_field(self, fld, error: str = ""):
        """What the stars got: a StarField, or None while there is nothing to tell."""
        flat = self.mode() == "flat"
        self.row_strength.setVisible(not flat)
        self.row_subject.setVisible(self.mode() == "gaia")
        gaia = fld is not None and fld.source == "gaia"
        self.sp_subject.setEnabled(fld is None or gaia)
        self.sp_subject.setSpecialValueText(
            self.tr("Auto ({0} ly)").format(f"{fld.subject_ly:,.0f}") if gaia else self.tr("Auto"))
        if error:
            text = self.tr("The star depths could not be measured, so all stars move together: {0}").format(error)
        elif flat or fld is None:
            text = ""
        elif not fld.x.size:
            text = self.tr("No stars found in this image.")
        elif gaia:
            text = self.tr("Real distances for {0} of {1} stars, {2} to {3} ly. The others get a likely one.").format(
                f"{fld.n_gaia:,}", f"{fld.x.size:,}", f"{fld.near_ly:,.0f}", f"{fld.far_ly:,.0f}")
        elif fld.problem == "no_wcs":
            text = self.tr("Random depths: this image has no plate solution. Plate solve it for real distances.")
        elif fld.problem == "no_catalogue":
            text = self.tr("Random depths: no Gaia data for this field right now. Install the Gaia library, or try again later.")
        elif fld.problem == "no_match":
            text = self.tr("Random depths: the plate solution does not fit this image. Plate solve it again.")
        else:
            text = self.tr("Random depths for {0} stars.").format(f"{fld.x.size:,}")
        self.lbl_state.setText(text)
        self.lbl_state.setVisible(bool(text))


class _LayerPanel(QGroupBox):
    def __init__(self, title: str, accent_colour: str, parent=None,
                 has_source: bool = False, has_blend: bool = True,
                 star_stabilize: bool = False):
        super().__init__(title, parent)
        self._accent    = accent_colour
        self._pick_mode = "start"
        self._star_stabilize = bool(star_stabilize)

        # set_plain() turns the frame off (the Mid layer's inner panel)
        self._plain = False
        keep_themed(self, lambda: "" if self._plain else _panel_sheet(self._accent))
        self._on_pick_activated = None

        form = QFormLayout(self)

        # Source image combo (shown when has_source=True)
        self.cmb_source = QComboBox()
        self.cmb_source.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.cmb_source.setMinimumContentsLength(12)
        self._src_label = QLabel(self.tr("Source image:"))
        src_tip = self.tr("The image this layer animates, from the images open in SASpro. The list "
                          "updates when you come back to this window.")
        self.cmb_source.setToolTip(src_tip)
        self._src_label.setToolTip(src_tip)
        if has_source:
            form.addRow(self._src_label, self.cmb_source)
        else:
            self._src_label.setVisible(False)
            self.cmb_source.setVisible(False)

        # Zoom
        self.sp_zoom_start = QDoubleSpinBox()
        self.sp_zoom_start.setRange(1.0, 50.0); self.sp_zoom_start.setSingleStep(0.5)
        self.sp_zoom_start.setValue(1.0);        self.sp_zoom_start.setDecimals(2)
        self.sp_zoom_end = QDoubleSpinBox()
        self.sp_zoom_end.setRange(1.0, 50.0); self.sp_zoom_end.setSingleStep(0.5)
        self.sp_zoom_end.setValue(6.0);        self.sp_zoom_end.setDecimals(2)
        self.sp_zoom_start.setToolTip(self.tr(
            "Zoom at the first frame: 1 shows the whole image, 2 shows half its width. Range 1 to 50."))
        self.sp_zoom_end.setToolTip(self.tr(
            "Zoom at the last frame. Give the stars layer less zoom than the starless layer "
            "(for example 3.5 against 6) and the stars appear to drift behind the nebula. With Star Depth "
            "on, use the same zoom for both: stars at your subject's distance then stay on it."))
        zoom_row = QHBoxLayout()
        zoom_row.addWidget(QLabel(self.tr("Start:"))); zoom_row.addWidget(self.sp_zoom_start)
        zoom_row.addSpacing(12)
        zoom_row.addWidget(QLabel(self.tr("End:")));   zoom_row.addWidget(self.sp_zoom_end)
        form.addRow(self.tr("Zoom x:"), zoom_row)

        def _dsb(v=0.5):
            s = QDoubleSpinBox()
            s.setRange(0.0, 1.0); s.setSingleStep(0.01); s.setDecimals(4); s.setValue(v)
            return s

        cx_s = QHBoxLayout()
        self.sp_cx_start = _dsb(); self.sp_cy_start = _dsb()
        start_tip = self.tr("Zoom center at the first frame, as fractions of the image: X 0 = left edge, "
                            "1 = right; Y 0 = top, 1 = bottom. Pick Start center sets both by clicking the image.")
        self.sp_cx_start.setToolTip(start_tip); self.sp_cy_start.setToolTip(start_tip)
        cx_s.addWidget(QLabel("X:")); cx_s.addWidget(self.sp_cx_start)
        cx_s.addWidget(QLabel("Y:")); cx_s.addWidget(self.sp_cy_start)
        form.addRow(self.tr("center start:"), cx_s)

        cx_e = QHBoxLayout()
        self.sp_cx_end = _dsb(); self.sp_cy_end = _dsb()
        end_tip = self.tr("Zoom center at the last frame. If it differs from the start center the camera "
                          "pans as it zooms. Pick End center sets both by clicking the image.")
        self.sp_cx_end.setToolTip(end_tip); self.sp_cy_end.setToolTip(end_tip)
        cx_e.addWidget(QLabel("X:")); cx_e.addWidget(self.sp_cx_end)
        cx_e.addWidget(QLabel("Y:")); cx_e.addWidget(self.sp_cy_end)
        form.addRow(self.tr("center end:"), cx_e)

        self.cmb_ease = QComboBox()
        self.cmb_ease.addItems(list(EASE_FUNCTIONS.keys()))
        self.cmb_ease.setCurrentText("Ease In-Out")
        self.cmb_ease.setToolTip(self.tr(
            "How the move speeds up and slows down. Linear: constant speed. Ease In: starts slow. "
            "Ease Out: ends slow. Ease In-Out: slow at both ends, the most cinematic."))
        form.addRow(self.tr("Easing:"), self.cmb_ease)

        pick_row = QHBoxLayout()
        self.btn_pick_start = QPushButton(self.tr("Pick Start center"))
        self.btn_pick_end   = QPushButton(self.tr("Pick End center"))
        self.btn_pick_start.setToolTip(self.tr(
            "Click this, then left-click the image below where the zoom should be centered at the "
            "first frame. Right-click the image to cancel."))
        self.btn_pick_end.setToolTip(self.tr(
            "Click this, then left-click the image below where the zoom should be centered at the "
            "last frame. Right-click the image to cancel."))
        self.btn_pick_start.setCheckable(True); self.btn_pick_end.setCheckable(True)
        pick_row.addWidget(self.btn_pick_start); pick_row.addWidget(self.btn_pick_end)
        form.addRow(pick_row)       # the whole width: two long labels in most languages
        self.btn_pick_start.clicked.connect(self._on_pick_start)
        self.btn_pick_end.clicked.connect(self._on_pick_end)

        # Stars only: every star at its own distance
        self.depth = None
        if self._star_stabilize and HAS_CV2:
            self.depth = _StarDepthBox(accent_colour)
            self.depth.cmb_mode.currentIndexChanged.connect(self._sync_star_depth)
            form.addRow(self.depth)

        # Effects group
        fx_box = QGroupBox(self.tr("Lens Effects"))
        keep_themed(fx_box, lambda: _inner_box_sheet(accent_colour))
        fx_v = QVBoxLayout(fx_box); fx_v.setSpacing(4)

        self.chk_animate_fx = WrapCheckBox(self.tr("Ramp effects with zoom speed (full when fastest)"))
        self.chk_animate_fx.setChecked(True)
        self.chk_animate_fx.setToolTip(self.tr(
            "Scales radial stretch, zoom blur and chromatic aberration by this layer's speed along its "
            "easing curve: full where it is fastest, none where it is still (Linear gives one third). "
            "Untick for full strength in every frame."))
        fx_v.addWidget(self.chk_animate_fx)

        # Stars-only: soft cores + supersampled remap to reduce temporal scintillation.
        self.chk_stabilize = WrapCheckBox(self.tr("Stabilize star cores (reduce flicker)"))
        self.chk_stabilize.setChecked(True)
        self.chk_stabilize.setToolTip(self.tr(
            "Softens star cores slightly and renders them at 2× then area-downsamples. "
            "Cuts the frame-to-frame scintillation from bilinear resampling of sub-pixel stars. "
            "Slightly softer stars; untick for sharper stars that flicker more."))
        if self._star_stabilize:
            fx_v.addWidget(self.chk_stabilize)
        else:
            self.chk_stabilize.setVisible(False)

        self.chk_depth_warp = WrapCheckBox(self.tr("Nebula depth warp  (bright = closer)"))
        self.chk_depth_warp.setToolTip(self.tr(
            "Treats brightness as height, so bright structures come toward you as the camera zooms in. "
            "It needs zoom to show: nothing happens at 1×."))
        fx_v.addWidget(self.chk_depth_warp)
        dw_row, self.sld_depth_warp, self.lbl_depth_warp = _slider_row(
            self.tr("  Strength:"), 0.0, 2.0, 0.3, decimals=2, scale=100)
        dw_row.setToolTip(self.tr(
            "How far bright areas move toward you. Higher = stronger 3D effect; it also grows with "
            "the zoom. Try 0.2 to 0.5."))
        dw_row.setEnabled(False)
        self.chk_depth_warp.toggled.connect(dw_row.setEnabled)
        fx_v.addWidget(dw_row)
        self._dw_row = dw_row

        dblur_row, self.sld_depth_blur, self.lbl_depth_blur = _slider_row(
            self.tr("  Depth blur:"), 1.0, 40.0, 8.0, decimals=1, scale=10)
        dblur_row.setToolTip(self.tr(
            "Smooths the brightness map that sets the depth (blur radius in pixels of the full-size "
            "image). Higher = broad, smooth shapes; lower follows fine detail but can look noisy. "
            "Default 8."))
        dblur_row.setEnabled(False)
        self.chk_depth_warp.toggled.connect(dblur_row.setEnabled)
        fx_v.addWidget(dblur_row)
        self._dblur_row = dblur_row

        self.chk_depth_invert = WrapCheckBox(self.tr("  Invert depth  (dark = closer)"))
        self.chk_depth_invert.setEnabled(False)
        self.chk_depth_warp.toggled.connect(self.chk_depth_invert.setEnabled)
        fx_v.addWidget(self.chk_depth_invert)
        self._sync_star_depth()

        self.chk_barrel = WrapCheckBox(self.tr("Radial edge stretch"))
        self.chk_barrel.setToolTip(self.tr(
            "Bends the frame like a wide-angle lens around the zoom center, for a tunnel feel."))
        fx_v.addWidget(self.chk_barrel)
        barrel_row, self.sld_barrel, self.lbl_barrel = _slider_row(
            self.tr("  Strength:"), -0.5, 0.5, 0.25, decimals=3, scale=1000)
        barrel_row.setToolTip(self.tr(
            "Positive stretches the edges outward, negative pulls them in. Further from 0 = stronger."))
        barrel_row.setEnabled(False)
        self.chk_barrel.toggled.connect(barrel_row.setEnabled)
        fx_v.addWidget(barrel_row)
        self._barrel_row = barrel_row

        self.chk_zoom_blur = WrapCheckBox(self.tr("Zoom blur  (warp-speed streaks)"))
        fx_v.addWidget(self.chk_zoom_blur)
        zb_row, self.sld_zoom_blur, self.lbl_zoom_blur = _slider_row(
            self.tr("  Strength:"), 0.0, 1.0, 0.4, decimals=2, scale=100)
        zb_row.setToolTip(self.tr(
            "Length and strength of the streaks pointing away from the zoom center. Higher = longer "
            "streaks; around 0.6 gives a warp-speed look."))
        zb_row.setEnabled(False)
        self.chk_zoom_blur.toggled.connect(zb_row.setEnabled)
        fx_v.addWidget(zb_row)
        self._zb_row = zb_row

        self.chk_chroma = WrapCheckBox(self.tr("Chromatic aberration"))
        self.chk_chroma.setToolTip(self.tr(
            "Splits red and blue apart around the zoom center, like color fringing in a simple lens."))
        fx_v.addWidget(self.chk_chroma)
        ca_row, self.sld_chroma, self.lbl_chroma = _slider_row(
            self.tr("  Strength:"), 0.0, 1.0, 0.5, decimals=2, scale=100)
        ca_row.setToolTip(self.tr(
            "How far the colors split. Subtle values, 0.1 to 0.3, look like a real lens; higher looks "
            "stylized."))
        ca_row.setEnabled(False)
        self.chk_chroma.toggled.connect(ca_row.setEnabled)
        fx_v.addWidget(ca_row)
        self._ca_row = ca_row

        form.addRow(fx_box)

        # ── Blend mode / opacity (applies this layer onto the composite below it) ──
        # Starless is the base layer — nothing is below it, so no blend controls needed.
        self._has_blend = bool(has_blend)

        # Always create the widgets (so blend_mode()/opacity()/get_fx() are always safe),
        # but only add them to the form and make them visible when has_blend=True.
        self.cmb_blend = QComboBox()
        self.cmb_blend.addItems(LAYER_BLEND_MODES)
        self.cmb_blend.setCurrentText("Screen")
        self.cmb_blend.setToolTip(self.tr(
            "How this layer combines with the layers below it. Screen suits stars; Overlay or Soft "
            "Light suit a mid layer. Opacity below fades the result back toward the layers underneath."))

        self.sld_opacity = QSlider(Qt.Orientation.Horizontal)
        self.sld_opacity.setRange(0, 100); self.sld_opacity.setValue(100)
        self.lbl_opacity = QLabel("1.00"); self.lbl_opacity.setFixedWidth(36)
        self.sld_opacity.valueChanged.connect(
            lambda v: self.lbl_opacity.setText(f"{v/100:.2f}"))

        self.lbl_threshold = QLabel(self.tr("Threshold:"))
        self.sld_threshold = QSlider(Qt.Orientation.Horizontal)
        self.sld_threshold.setRange(0, 100); self.sld_threshold.setValue(20)
        self.lbl_thr_val = QLabel("0.20"); self.lbl_thr_val.setFixedWidth(36)
        self.sld_threshold.valueChanged.connect(
            lambda v: self.lbl_thr_val.setText(f"{v/100:.2f}"))

        self.lbl_feather = QLabel(self.tr("Feather:"))
        self.sld_feather = QSlider(Qt.Orientation.Horizontal)
        self.sld_feather.setRange(1, 50); self.sld_feather.setValue(10)
        self.lbl_fth_val = QLabel("0.10"); self.lbl_fth_val.setFixedWidth(36)
        self.sld_feather.valueChanged.connect(
            lambda v: self.lbl_fth_val.setText(f"{v/100:.2f}"))

        if has_blend:
            blend_sep = QLabel(self.tr("─── Layer Blend ───"))
            blend_sep.setStyleSheet("color:#888; font-size:10px;")
            form.addRow(blend_sep)
            form.addRow(self.tr("Blend mode:"), self.cmb_blend)
            op_row = QHBoxLayout()
            op_row.addWidget(self.sld_opacity, 1); op_row.addWidget(self.lbl_opacity)
            form.addRow(self.tr("Opacity:"), op_row)
            thr_row = QHBoxLayout()
            thr_row.addWidget(self.sld_threshold, 1); thr_row.addWidget(self.lbl_thr_val)
            fth_row = QHBoxLayout()
            fth_row.addWidget(self.sld_feather, 1); fth_row.addWidget(self.lbl_fth_val)
            form.addRow(self.lbl_threshold, thr_row)
            form.addRow(self.lbl_feather,   fth_row)

            def _on_blend_changed(txt):
                is_mask = (txt == "Threshold Mask")
                self.lbl_threshold.setVisible(is_mask)
                self.sld_threshold.setVisible(is_mask)
                self.lbl_thr_val.setVisible(is_mask)
                self.lbl_feather.setVisible(is_mask)
                self.sld_feather.setVisible(is_mask)
                self.lbl_fth_val.setVisible(is_mask)
            self.cmb_blend.currentTextChanged.connect(_on_blend_changed)
            _on_blend_changed(self.cmb_blend.currentText())

    def star_depth_on(self) -> bool:
        return self.depth is not None and self.depth.mode() != "flat"

    def _sync_star_depth(self):
        """Real depths replace the depth warp, which guesses them from brightness."""
        for w in (self.chk_depth_warp, self._dw_row, self._dblur_row, self.chk_depth_invert):
            w.setVisible(not self.star_depth_on())

    def set_plain(self):
        """No frame or coloured title: the panel sits inside another one
        (the Mid layer). Stays plain across a theme switch."""
        self._plain = True
        self.setStyleSheet("")

    def _on_pick_start(self, checked):
        self._pick_mode = "start" if checked else None
        self.btn_pick_end.setChecked(False)
        if checked and self._on_pick_activated:
            self._on_pick_activated(self)

    def _on_pick_end(self, checked):
        self._pick_mode = "end" if checked else None
        self.btn_pick_start.setChecked(False)
        if checked and self._on_pick_activated:
            self._on_pick_activated(self)

    def receive_picked_point(self, fx: float, fy: float):
        if self._pick_mode == "start":
            self.sp_cx_start.setValue(fx)
            self.sp_cy_start.setValue(fy)
        elif self._pick_mode == "end":
            self.sp_cx_end.setValue(fx)
            self.sp_cy_end.setValue(fy)

    def deactivate_picking(self):
        self._pick_mode = None
        self.btn_pick_start.setChecked(False)
        self.btn_pick_end.setChecked(False)

    @property
    def picking(self) -> bool:
        return self._pick_mode in ("start", "end")

    def get_params(self) -> dict:
        return {
            "zoom_start": float(self.sp_zoom_start.value()),
            "zoom_end":   float(self.sp_zoom_end.value()),
            "cx_start":   float(self.sp_cx_start.value()),
            "cy_start":   float(self.sp_cy_start.value()),
            "cx_end":     float(self.sp_cx_end.value()),
            "cy_end":     float(self.sp_cy_end.value()),
            "ease":       str(self.cmb_ease.currentText()),
        }

    def blend_mode(self) -> str:
        return self.cmb_blend.currentText()

    def opacity(self) -> float:
        return self.sld_opacity.value() / 100.0

    def get_fx(self) -> dict:
        fx: dict = {"animate_effects": self.chk_animate_fx.isChecked()}
        if self._star_stabilize:
            stabilize = self.chk_stabilize.isChecked()
            fx["stabilize_stars"] = stabilize
            fx["stabilize_sigma"] = 0.55 if stabilize else 0.0
            fx["stars_supersample"] = 2 if stabilize else 1
        if self.chk_depth_warp.isChecked() and not self.star_depth_on():
            fx["depth_warp"]       = (self.sld_depth_warp.value() / 100.0) * 10.0
            fx["depth_blur_sigma"] = self.sld_depth_blur.value() / 10.0
            fx["depth_invert"]     = self.chk_depth_invert.isChecked()
        if self.chk_barrel.isChecked():
            fx["radial_stretch"]   = self.sld_barrel.value() / 1000.0
        if self.chk_zoom_blur.isChecked():
            fx["zoom_blur"]        = self.sld_zoom_blur.value() / 100.0
            fx["zoom_blur_samples"] = 12
        if self.chk_chroma.isChecked():
            fx["chroma"]           = self.sld_chroma.value() / 100.0
        # Threshold mask params — always included so render_frame can read them
        fx["threshold"] = self.sld_threshold.value() / 100.0
        fx["feather"]   = self.sld_feather.value()   / 100.0
        return fx

    def markers(self) -> list:
        return [
            (self.sp_cx_start.value(), self.sp_cy_start.value(), self._accent, "S"),
            (self.sp_cx_end.value(),   self.sp_cy_end.value(),   self._accent, "E"),
        ]

    def save_settings(self, s: QSettings, key: str):
        p = self.get_params()
        for k, v in p.items():
            s.setValue(f"flythrough/{key}_{k}", v)
        s.setValue(f"flythrough/{key}_animate_fx", self.chk_animate_fx.isChecked())
        if self._star_stabilize:
            s.setValue(f"flythrough/{key}_stabilize", self.chk_stabilize.isChecked())
        if self.depth is not None:      # not the subject distance: it belongs to one image
            s.setValue(f"flythrough/{key}_depth_mode", self.depth.mode())
            s.setValue(f"flythrough/{key}_depth_strength", self.depth.sld_strength.value())
        s.setValue(f"flythrough/{key}_dw_on",      self.chk_depth_warp.isChecked())
        s.setValue(f"flythrough/{key}_dw",         self.sld_depth_warp.value())
        s.setValue(f"flythrough/{key}_dblur",      self.sld_depth_blur.value())
        s.setValue(f"flythrough/{key}_dinvert",    self.chk_depth_invert.isChecked())
        s.setValue(f"flythrough/{key}_barrel_on",  self.chk_barrel.isChecked())
        s.setValue(f"flythrough/{key}_barrel_k",   self.sld_barrel.value())
        s.setValue(f"flythrough/{key}_zblur_on",   self.chk_zoom_blur.isChecked())
        s.setValue(f"flythrough/{key}_zblur",      self.sld_zoom_blur.value())
        s.setValue(f"flythrough/{key}_chroma_on",  self.chk_chroma.isChecked())
        s.setValue(f"flythrough/{key}_chroma",     self.sld_chroma.value())
        s.setValue(f"flythrough/{key}_blend_mode", self.cmb_blend.currentText())
        s.setValue(f"flythrough/{key}_opacity",    self.sld_opacity.value())
        s.setValue(f"flythrough/{key}_threshold",  self.sld_threshold.value())
        s.setValue(f"flythrough/{key}_feather",    self.sld_feather.value())

    def load_settings(self, s: QSettings, key: str):
        self.sp_zoom_start.setValue(float(s.value(f"flythrough/{key}_zoom_start", 1.0)))
        self.sp_zoom_end.setValue(  float(s.value(f"flythrough/{key}_zoom_end",   6.0)))
        self.sp_cx_start.setValue(  float(s.value(f"flythrough/{key}_cx_start",   0.5)))
        self.sp_cy_start.setValue(  float(s.value(f"flythrough/{key}_cy_start",   0.5)))
        self.sp_cx_end.setValue(    float(s.value(f"flythrough/{key}_cx_end",     0.5)))
        self.sp_cy_end.setValue(    float(s.value(f"flythrough/{key}_cy_end",     0.5)))
        self.cmb_ease.setCurrentText(str(s.value(f"flythrough/{key}_ease", "Ease In-Out")))
        self.chk_animate_fx.setChecked(bool(s.value(f"flythrough/{key}_animate_fx", True,  type=bool)))
        if self._star_stabilize:
            self.chk_stabilize.setChecked(
                bool(s.value(f"flythrough/{key}_stabilize", True, type=bool)))
        if self.depth is not None:
            i = self.depth.cmb_mode.findData(str(s.value(f"flythrough/{key}_depth_mode", "gaia")))
            self.depth.cmb_mode.setCurrentIndex(max(0, i))
            self.depth.sld_strength.setValue(int(s.value(f"flythrough/{key}_depth_strength", 100)))
        self.chk_depth_warp.setChecked(bool(s.value(f"flythrough/{key}_dw_on",    False, type=bool)))
        self.sld_depth_warp.setValue(   int( s.value(f"flythrough/{key}_dw",      30)))
        self.sld_depth_blur.setValue(   int( s.value(f"flythrough/{key}_dblur",   80)))
        self.chk_depth_invert.setChecked(bool(s.value(f"flythrough/{key}_dinvert", False, type=bool)))
        self.chk_barrel.setChecked(    bool(s.value(f"flythrough/{key}_barrel_on", False, type=bool)))
        self.sld_barrel.setValue(      int( s.value(f"flythrough/{key}_barrel_k",  250)))
        self.chk_zoom_blur.setChecked( bool(s.value(f"flythrough/{key}_zblur_on",  False, type=bool)))
        self.sld_zoom_blur.setValue(   int( s.value(f"flythrough/{key}_zblur",     40)))
        self.chk_chroma.setChecked(    bool(s.value(f"flythrough/{key}_chroma_on", False, type=bool)))
        self.sld_chroma.setValue(      int( s.value(f"flythrough/{key}_chroma",    50)))
        self.cmb_blend.setCurrentText( str( s.value(f"flythrough/{key}_blend_mode", "Screen")))
        self.sld_opacity.setValue(     int( s.value(f"flythrough/{key}_opacity",    100)))
        self.sld_threshold.setValue(   int( s.value(f"flythrough/{key}_threshold",  20)))
        self.sld_feather.setValue(     int( s.value(f"flythrough/{key}_feather",    10)))
        self._dw_row.setEnabled(self.chk_depth_warp.isChecked())
        self._dblur_row.setEnabled(self.chk_depth_warp.isChecked())
        self.chk_depth_invert.setEnabled(self.chk_depth_warp.isChecked())
        self._barrel_row.setEnabled(self.chk_barrel.isChecked())
        self._zb_row.setEnabled(self.chk_zoom_blur.isChecked())
        self._ca_row.setEnabled(self.chk_chroma.isChecked())
        # Trigger visibility update for threshold controls
        self.cmb_blend.currentTextChanged.emit(self.cmb_blend.currentText())


# ---------------------------------------------------------------------------
# Mid-layer panel  (wraps _LayerPanel + adds source combo, blend mode, opacity)
# ---------------------------------------------------------------------------

class _MidLayerPanel(QGroupBox):
    """
    The middle layer panel.  Contains:
      • Enable/disable checkbox
      • Source image dropdown
      • Blend mode dropdown
      • Opacity slider
      • All the same zoom/center/ease/effects controls as the other layers
    """
    def __init__(self, accent_colour: str = "#88cc88", parent=None):
        super().__init__(_tr("Mid Layer"), parent)
        self._accent = accent_colour
        keep_themed(self, lambda: _panel_sheet(self._accent))

        root = QVBoxLayout(self)
        root.setSpacing(4)
        root.setContentsMargins(6, 6, 6, 6)

        # _LayerPanel with source combo embedded (has_source=True)
        self._layer = _LayerPanel("", accent_colour, has_source=True)
        self._layer.set_plain()
        self._layer.setTitle("")
        self._layer.setFlat(True)
        root.addWidget(self._layer)

        # Expose source combo at wrapper level for external wiring
        self.cmb_source = self._layer.cmb_source

    # ── delegate picking API to inner layer ───────────────────────────
    @property
    def _on_pick_activated(self):
        return self._layer._on_pick_activated

    @_on_pick_activated.setter
    def _on_pick_activated(self, fn):
        if fn is None:
            self._layer._on_pick_activated = None
            return
        # The inner _LayerPanel will call fn(self._layer) but the dialog's
        # deactivator compares by identity against self.panel_mid (the outer
        # _MidLayerPanel).  Wrap fn so we pass the outer wrapper instead.
        outer_self = self
        def _wrapped(inner_panel):
            fn(outer_self)
        self._layer._on_pick_activated = _wrapped

    @property
    def picking(self) -> bool:
        return self._layer.picking

    def deactivate_picking(self):
        self._layer.deactivate_picking()

    def receive_picked_point(self, fx: float, fy: float):
        self._layer.receive_picked_point(fx, fy)

    def markers(self) -> list:
        return self._layer.markers()

    # ── delegate button refs for signal wiring ────────────────────────
    @property
    def btn_pick_start(self):
        return self._layer.btn_pick_start

    @property
    def btn_pick_end(self):
        return self._layer.btn_pick_end

    # ── spinboxes / sliders for signal wiring ─────────────────────────
    @property
    def sp_cx_start(self): return self._layer.sp_cx_start
    @property
    def sp_cy_start(self): return self._layer.sp_cy_start
    @property
    def sp_cx_end(self):   return self._layer.sp_cx_end
    @property
    def sp_cy_end(self):   return self._layer.sp_cy_end

    # ── data accessors ────────────────────────────────────────────────
    def blend_mode(self) -> str:
        return self._layer.blend_mode()

    def opacity(self) -> float:
        return self._layer.opacity()

    def get_params(self) -> dict:
        return self._layer.get_params()

    def get_fx(self) -> dict:
        return self._layer.get_fx()

    # ── settings ──────────────────────────────────────────────────────
    def save_settings(self, s: QSettings, key: str = "mid"):
        self._layer.save_settings(s, key)  # _layer saves blend_mode, opacity, threshold, feather

    def load_settings(self, s: QSettings, key: str = "mid"):
        self._layer.load_settings(s, key)


# ---------------------------------------------------------------------------
# Main dialog
# ---------------------------------------------------------------------------

class _LayersScroll(SettingsScroll):
    """The three layer panels. In a panel too narrow for a label beside its control,
    the control goes under the label. Below _MIN_W the panels scroll sideways: the
    longest translations need more width than a small laptop screen has."""

    _MIN_W = 790

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)

    def setWidget(self, w):
        for form in w.findChildren(QFormLayout):
            form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        super().setWidget(w)

    def minimumSizeHint(self):
        # with room for the scroll bar, so it never covers the last panel
        s = super().minimumSizeHint()
        return QSize(min(s.width() + self.verticalScrollBar().sizeHint().width(), self._MIN_W), s.height())


class FlythroughDialog(QDialog):
    def __init__(self, parent, list_open_docs_fn=None, doc_manager=None):
        super().__init__(parent)
        self.setWindowTitle(self.tr("Nebula Flythrough"))
        self.setWindowFlag(Qt.WindowType.Window, True)
        import platform
        if platform.system() == "Darwin":
            self.setWindowFlag(Qt.WindowType.Tool, True)
        self.setWindowModality(Qt.WindowModality.NonModal)
        self.setModal(False)
        room = self.screen().availableGeometry()
        self.resize(min(1560, room.width() - 60), min(1020, room.height() - 60))

        self._list_open_docs  = list_open_docs_fn or (lambda: [])
        self._docman          = doc_manager
        self._worker: _FlythroughWorker | None = None

        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(150)
        self._preview_timer.timeout.connect(self._refresh_preview)
        self._play_timer = QTimer(self)
        self._play_timer.setInterval(200)
        self._play_timer.timeout.connect(self._on_play_tick)
        self._playing = False

        self._starless_arr:  np.ndarray | None = None
        self._stars_arr:     np.ndarray | None = None
        self._mid_arr:       np.ndarray | None = None
        self._starless_full: np.ndarray | None = None
        self._stars_full:    np.ndarray | None = None
        self._mid_full:      np.ndarray | None = None

        self._depth_worker: _StarDepthWorker | None = None
        self._depth_field = None        # StarField of _depth_for = (the document's image, mode, solution)
        self._depth_for = (None, "", "")
        self._stars_doc_image = None
        self._depth_scene = None        # StarScene of the working-size stars image

        self._build_ui()
        self._populate_combos()
        # Dropping an image's ⧉ tab on a source list picks that image there.
        for cmb in (self.cmb_starless, self.panel_mid.cmb_source, self.cmb_stars):
            install_combo_view_drop(cmb, repopulate=self._refresh_source_lists)
        # Factory defaults for Reset, before the saved settings load. Left
        # alone: the source pickers, the preview scrub / play / working res,
        # and the click-to-pick toggles.
        panels = (self.panel_sl, self.panel_mid, self.panel_st)
        self._factory = snapshot_controls(self, exclude=(
            self.cmb_starless, self.cmb_stars, self.panel_mid.cmb_source,
            self.sld_scrub, self.btn_play, self.cmb_working_res,
            *[p.btn_pick_start for p in panels], *[p.btn_pick_end for p in panels]))
        self._load_settings()

    def _reset_to_factory(self):
        if self._worker is not None:
            return                      # an export is rendering
        restore_controls(self._factory)
        # Export size follows the loaded starless image, as when it was picked
        if self._starless_arr is not None:
            h, w = self._starless_arr.shape[:2]
            self.sp_out_w.setValue(w); self.sp_out_h.setValue(h)

    def _build_ui(self):
        root = QVBoxLayout(self)

        # Working resolution label (updated when source changes; used in output box)
        self.lbl_working_size = QLabel("")
        self.lbl_working_size.setStyleSheet("color:#888; font-size:11px;")

        # ── body ───────────────────────────────────────────────────────
        body = QHBoxLayout()
        root.addLayout(body, 1)

        left = QVBoxLayout()

        # Three layer panels side by side — each has its own source combo
        layers = QWidget()
        layers_row = QHBoxLayout(layers)
        layers_row.setContentsMargins(0, 0, 0, 0)
        self.panel_sl  = _LayerPanel(self.tr("Starless Layer"), "#88aaff", has_source=True, has_blend=False)
        self.panel_mid = _MidLayerPanel("#88cc88")   # mid already embeds has_source=True
        self.panel_st  = _LayerPanel(self.tr("Stars Layer"),    "#ffcc66",
                                     has_source=True, has_blend=True, star_stabilize=True)
        # Expose top-level source combos for _populate_combos / _on_source_changed
        self.cmb_starless = self.panel_sl.cmb_source
        self.cmb_stars    = self.panel_st.cmb_source
        # Threshold / Feather reach the Threshold Mask blend of the stars and mid layers
        thr_tip = self.tr("Threshold Mask: stars brighter than this sit on top; dimmer pixels are "
                          "transparent. Lower = more of the layer shows. Try 0.15 to 0.2.")
        fth_tip = self.tr("Threshold Mask: how gradually pixels fade in above the threshold. "
                          "Higher = softer edges.")
        for w in (self.panel_st.lbl_threshold, self.panel_st.sld_threshold):
            w.setToolTip(thr_tip)
        for w in (self.panel_st.lbl_feather, self.panel_st.sld_feather):
            w.setToolTip(fth_tip)
        mid_thr_tip = self.tr("Threshold Mask: parts of this layer brighter than this sit on top; "
                              "dimmer pixels are transparent. Lower = more of the layer shows.")
        for w in (self.panel_mid._layer.lbl_threshold, self.panel_mid._layer.sld_threshold):
            w.setToolTip(mid_thr_tip)
        for w in (self.panel_mid._layer.lbl_feather, self.panel_mid._layer.sld_feather):
            w.setToolTip(fth_tip)
        layers_row.addWidget(self.panel_sl,  1)
        layers_row.addWidget(self.panel_mid, 1)
        layers_row.addWidget(self.panel_st,  1)
        self.layers_scroll = _LayersScroll()        # scrolls when the window is too short for the panels
        self.layers_scroll.setWidget(layers)
        left.addWidget(self.layers_scroll)

        # Mutual pick deactivation across all three panels
        all_panels = [self.panel_sl, self.panel_mid, self.panel_st]

        def _on_any_pick_activated(active_panel):
            """Deactivate picking on every panel except the one that just activated."""
            for p in all_panels:
                if p is not active_panel:
                    p.deactivate_picking()
            if self._starless_arr is None:
                # the image to click on is the starless one: nothing to click yet
                if self.cmb_starless.count() <= 1:      # only "-- select --"
                    self._offer_open_sources()
                    return
                from setiastro.saspro.widgets.guide_hint import point_at
                point_at(self.cmb_starless, self.tr(
                    "Choose your starless image here first. It appears below, ready to click."))

        for panel in all_panels:
            panel._on_pick_activated = _on_any_pick_activated

        # Picker
        picker_box = QGroupBox(self.tr("Click image to set zoom center points"))
        picker_v   = QVBoxLayout(picker_box)
        self.picker = _centerPickerLabel()
        self.picker.setMinimumHeight(180)
        self.picker.setToolTip(self.tr(
            "Left-click to place the start or end center of the layer whose Pick button is on. "
            "Right-click cancels picking. S and E mark each layer's centers."))
        self.picker.pointPicked.connect(self._on_point_picked)
        picker_v.addWidget(self.picker)
        pick_hint = QLabel(self.tr(
            "Click Pick Start center or Pick End center in a layer above, then left-click this image "
            "where the zoom should be centered. Right-click the image to cancel."))
        pick_hint.setWordWrap(True)
        soft_text(pick_hint)
        picker_v.addWidget(pick_hint)
        left.addWidget(picker_box, 1)
        body.addLayout(left, 5)

        # ── right column ───────────────────────────────────────────────
        right = QVBoxLayout()

        prev_box = QGroupBox(self.tr("Frame Preview"))
        prev_v   = QVBoxLayout(prev_box)
        self.preview_lbl = QLabel()
        self.preview_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview_lbl.setMinimumSize(320, 220)
        self.preview_lbl.setStyleSheet("background:#111; color:#aaa;")
        self.preview_lbl.setWordWrap(True)      # the hint shown before there is a picture
        prev_v.addWidget(self.preview_lbl, 1)

        scrub_row = QHBoxLayout()
        scrub_row.addWidget(QLabel("t:"))
        self.sld_scrub = QSlider(Qt.Orientation.Horizontal)
        self.sld_scrub.setRange(0, 100); self.sld_scrub.setValue(0)
        self.sld_scrub.setToolTip(self.tr(
            "Moves the preview through the video: far left is the first frame, far right the last."))
        self.sld_scrub.valueChanged.connect(self._schedule_preview)
        scrub_row.addWidget(self.sld_scrub, 1)
        self.lbl_scrub_t = QLabel("0.00")
        self.lbl_scrub_t.setFixedWidth(32)
        scrub_row.addWidget(self.lbl_scrub_t)
        prev_v.addLayout(scrub_row)

        self.btn_play = QPushButton(self.tr("▶  Play Preview"))
        self.btn_play.setCheckable(True)
        self.btn_play.setToolTip(self.tr(
            "Steps the preview through the whole move at preview resolution (not real time). "
            "Click again to pause."))
        self.btn_play.clicked.connect(self._toggle_play)
        prev_v.addWidget(self.btn_play)
        right.addWidget(prev_box, 1)

        out_box  = QGroupBox(self.tr("Output"))
        out_form = QFormLayout(out_box)
        out_form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapAllRows)

        # Working resolution (moved here from the old source box)
        self.cmb_working_res = QComboBox()
        self.cmb_working_res.addItems(list(WORKING_RES_PRESETS.keys()))
        self.cmb_working_res.setCurrentText("HD  (1920x1080)")
        self.cmb_working_res.setToolTip(self.tr(
            "Image size used for the live preview only. Smaller = faster preview. Export always "
            "renders from the full-size images."))
        self.cmb_working_res.currentIndexChanged.connect(self._on_source_changed)
        out_form.addRow(self.tr("Working res:"), self.cmb_working_res)
        out_form.addRow("", self.lbl_working_size)

        res_out = QHBoxLayout()
        self.sp_out_w = QSpinBox(); self.sp_out_w.setRange(64, 7680)
        self.sp_out_w.setValue(1920); self.sp_out_w.setSuffix(" px")
        self.sp_out_h = QSpinBox(); self.sp_out_h.setRange(64, 4320)
        self.sp_out_h.setValue(1080); self.sp_out_h.setSuffix(" px")
        out_tip = self.tr("Width and height of the exported video. Picking a starless image fills in its "
                          "size at the working resolution; 1920 × 1080 is standard HD.")
        self.sp_out_w.setToolTip(out_tip); self.sp_out_h.setToolTip(out_tip)
        res_out.addWidget(self.sp_out_w); res_out.addWidget(QLabel("x")); res_out.addWidget(self.sp_out_h)
        out_form.addRow(self.tr("Export res:"), res_out)

        fps_row = QHBoxLayout()
        self.sp_fps = QSpinBox(); self.sp_fps.setRange(1, 120); self.sp_fps.setValue(30); self.sp_fps.setSuffix(" fps")
        self.sp_fps.setToolTip(self.tr(
            "Frames per second. 30 is standard; 60 is smoother but takes twice as long to render."))
        self.sp_duration = QDoubleSpinBox(); self.sp_duration.setRange(0.5, 300.0)
        self.sp_duration.setValue(10.0); self.sp_duration.setSuffix(" s"); self.sp_duration.setSingleStep(0.5)
        self.sp_duration.setToolTip(self.tr("Length of the video in seconds. Frames = FPS × duration."))
        fps_row.addWidget(self.sp_fps); fps_row.addWidget(QLabel(self.tr("Dur:"))); fps_row.addWidget(self.sp_duration)
        out_form.addRow("FPS:", fps_row)

        self.lbl_frame_count = QLabel(self.tr("{0} frames").format(300))
        self.lbl_frame_count.setStyleSheet("color:#888; font-size:11px;")
        out_form.addRow("", self.lbl_frame_count)
        self.sp_fps.valueChanged.connect(self._update_frame_count)
        self.sp_duration.valueChanged.connect(self._update_frame_count)
        right.addWidget(out_box)

        self.pbar = QProgressBar()
        self.pbar.setRange(0, 100); self.pbar.setValue(0); self.pbar.setVisible(False)
        right.addWidget(self.pbar)

        self.lbl_status = QLabel(self.tr("Ready"))
        self.lbl_status.setStyleSheet("color:#aaa; font-size:11px;")
        self.lbl_status.setWordWrap(True)
        right.addWidget(self.lbl_status)

        self.btn_export = QPushButton(self.tr("Export Video..."))
        self.btn_export.setStyleSheet("font-weight:bold; padding:6px 18px;")
        self.btn_export.setToolTip(self.tr(
            "Renders every frame from the full-size images and saves an MP4 video. "
            "Needs a starless image."))
        self.btn_export.clicked.connect(self._export)
        right.addWidget(self.btn_export)

        self.btn_cancel_export = QPushButton(self.tr("Cancel Export"))
        self.btn_cancel_export.setVisible(False)
        self.btn_cancel_export.clicked.connect(self._cancel_export)
        right.addWidget(self.btn_cancel_export)

        close_row = QHBoxLayout()
        btn_close = QPushButton(self.tr("Close"))
        btn_close.clicked.connect(self.close)
        self.btn_reset = make_reset_button(self)
        self.btn_reset.clicked.connect(self._reset_to_factory)
        close_row.addWidget(self.btn_reset)
        close_row.addWidget(btn_close)
        close_row.addStretch(1)
        right.addLayout(close_row)
        right.addStretch(1)
        body.addLayout(right, 2)

        # Grip + help: their own row along the bottom (above the footer)
        from setiastro.saspro.shortcuts import ShortcutGrip
        grip_row = QHBoxLayout()
        grip_row.setContentsMargins(0, 0, 0, 0)
        grip_row.addWidget(ShortcutGrip("flythrough", self))
        grip_row.addStretch(1)
        grip_row.addWidget(make_help_button("flythrough", self))
        root.addLayout(grip_row)

        foot = QLabel("Franklin Marek  |  www.setiastro.com")
        foot.setAlignment(Qt.AlignmentFlag.AlignCenter)
        foot.setStyleSheet("color:#444; font-size:10px;")
        root.addWidget(foot)

        # ── signal wiring ──────────────────────────────────────────────
        self.picker.pickCancelled.connect(self._cancel_all_picking)

        for panel in (self.panel_sl, self.panel_st):
            for sp in (panel.sp_zoom_start, panel.sp_zoom_end,
                       panel.sp_cx_start, panel.sp_cy_start,
                       panel.sp_cx_end, panel.sp_cy_end):
                sp.valueChanged.connect(self._schedule_preview)
            panel.cmb_ease.currentIndexChanged.connect(self._schedule_preview)
            for btn in (panel.btn_pick_start, panel.btn_pick_end):
                btn.clicked.connect(self._update_markers)
            for sp in (panel.sp_cx_start, panel.sp_cy_start,
                       panel.sp_cx_end, panel.sp_cy_end):
                sp.valueChanged.connect(self._update_markers)
            for sld in (panel.sld_barrel, panel.sld_zoom_blur, panel.sld_chroma,
                        panel.sld_depth_warp, panel.sld_depth_blur,
                        panel.sld_opacity, panel.sld_threshold, panel.sld_feather):
                sld.valueChanged.connect(self._schedule_preview)
            for chk in (panel.chk_barrel, panel.chk_zoom_blur, panel.chk_chroma,
                        panel.chk_animate_fx, panel.chk_depth_warp,
                        panel.chk_depth_invert, panel.chk_stabilize):
                chk.toggled.connect(self._schedule_preview)
            panel.cmb_blend.currentTextChanged.connect(self._schedule_preview)

        if self.panel_st.depth is not None:
            self.panel_st.depth.lookChanged.connect(self._schedule_preview)
            self.panel_st.depth.modeChanged.connect(self._update_star_depth)
            self.panel_st.chk_stabilize.toggled.connect(self._update_star_depth)

        # Mid panel wiring — all controls now live on panel_mid._layer
        ml = self.panel_mid._layer   # shorthand
        for sp in (ml.sp_cx_start, ml.sp_cy_start, ml.sp_cx_end, ml.sp_cy_end,
                   ml.sp_zoom_start, ml.sp_zoom_end):
            sp.valueChanged.connect(self._schedule_preview)
            sp.valueChanged.connect(self._update_markers)
        ml.cmb_ease.currentIndexChanged.connect(self._schedule_preview)
        for btn in (ml.btn_pick_start, ml.btn_pick_end):
            btn.clicked.connect(self._update_markers)
        for sld in (ml.sld_barrel, ml.sld_zoom_blur, ml.sld_chroma,
                    ml.sld_depth_warp, ml.sld_depth_blur,
                    ml.sld_opacity, ml.sld_threshold, ml.sld_feather):
            sld.valueChanged.connect(self._schedule_preview)
        for chk in (ml.chk_barrel, ml.chk_zoom_blur, ml.chk_chroma,
                    ml.chk_animate_fx, ml.chk_depth_warp, ml.chk_depth_invert):
            chk.toggled.connect(self._schedule_preview)
        ml.cmb_blend.currentTextChanged.connect(self._schedule_preview)
        self.panel_mid.cmb_source.currentIndexChanged.connect(self._on_mid_source_changed)

    # ------------------------------------------------------------------

    def _on_mid_source_changed(self):
        doc = self.panel_mid.cmb_source.currentData()
        if doc is None or getattr(doc, "image", None) is None:
            self._mid_arr  = None
            self._mid_full = None
        else:
            raw = _ensure_rgb(doc.image)
            self._mid_full = raw
            preset = WORKING_RES_PRESETS.get(self.cmb_working_res.currentText())
            if preset and self._starless_arr is not None:
                th, tw = self._starless_arr.shape[:2]
                self._mid_arr = _downsize_to_fit(raw, tw, th)
            elif preset:
                self._mid_arr = _downsize_to_fit(raw, preset[0], preset[1])
            else:
                self._mid_arr = raw
        self._schedule_preview()

    def _cancel_all_picking(self):
        self.panel_sl.deactivate_picking()
        self.panel_mid.deactivate_picking()
        self.panel_st.deactivate_picking()

    def _toggle_play(self, checked: bool):
        self._playing = checked
        if checked:
            self.btn_play.setText(self.tr("⏸  Pause"))
            if self.sld_scrub.value() >= self.sld_scrub.maximum():
                self.sld_scrub.setValue(0)
            self._play_timer.start()
        else:
            self.btn_play.setText(self.tr("▶  Play Preview"))
            self._play_timer.stop()

    def _on_play_tick(self):
        val = self.sld_scrub.value() + 1
        if val > self.sld_scrub.maximum():
            self._play_timer.stop()
            self._playing = False
            self.btn_play.setChecked(False)
            self.btn_play.setText(self.tr("▶  Play Preview"))
            self.sld_scrub.setValue(0)
        else:
            self.sld_scrub.blockSignals(True)
            self.sld_scrub.setValue(val)
            self.sld_scrub.blockSignals(False)
            self.lbl_scrub_t.setText(f"t={val/100.0:.2f}")
            self._refresh_preview()

    def _populate_combos(self):
        docs = self._list_open_docs()
        for cmb in (self.cmb_starless, self.cmb_stars):
            cmb.blockSignals(True); cmb.clear()
            cmb.addItem(self.tr("-- select --"), None)
            for title, doc in docs:
                cmb.addItem(title, doc)
            cmb.blockSignals(False)
            cmb.currentIndexChanged.connect(self._on_source_changed)

        # Mid source combo gets the same list plus a "-- none --" entry
        self.panel_mid.cmb_source.blockSignals(True)
        self.panel_mid.cmb_source.clear()
        self.panel_mid.cmb_source.addItem(self.tr("-- none --"), None)
        for title, doc in docs:
            self.panel_mid.cmb_source.addItem(title, doc)
        self.panel_mid.cmb_source.blockSignals(False)

    def _refresh_source_lists(self):
        """Refill the source lists with the images open now (images opened or
        closed since this window opened), keeping each list's choice; a chosen
        image stays listed even if its window was closed."""
        if getattr(self, "panel_mid", None) is None:
            return                              # still building the UI
        try:
            docs = list(self._list_open_docs())
        except Exception:
            return
        for cmb, none_txt in ((self.cmb_starless, self.tr("-- select --")),
                              (self.cmb_stars, self.tr("-- select --")),
                              (self.panel_mid.cmb_source, self.tr("-- none --"))):
            cur = cmb.currentData()
            items = list(docs)
            if cur is not None and not any(d is cur for _, d in items):
                items.append((cmb.currentText(), cur))
            old = [(cmb.itemText(i), cmb.itemData(i)) for i in range(1, cmb.count())]
            if len(old) == len(items) and all(
                    ot == t and od is d for (ot, od), (t, d) in zip(old, items)):
                continue                        # unchanged: leave it alone
            cmb.blockSignals(True)
            cmb.clear()
            cmb.addItem(none_txt, None)
            sel = 0
            for i, (title, doc) in enumerate(items, start=1):
                cmb.addItem(title, doc)
                if cur is not None and doc is cur:
                    sel = i
            cmb.setCurrentIndex(sel)            # same image: no reload
            cmb.blockSignals(False)

    def showEvent(self, ev):
        super().showEvent(ev)
        self._refresh_source_lists()

    def event(self, ev):
        if ev.type() == ev.Type.WindowActivate:
            self._refresh_source_lists()
            self._look_for_new_solution()
        return super().event(ev)

    def _offer_open_sources(self):
        """No image was open when this window opened: offer File > Open, then
        refill the source lists and point at the starless one."""
        choice = ask_action(self, self.tr("Flythrough"), self.tr(
            "No images were open when Nebula Flythrough opened, so the source lists are empty."), [
            Action("open", self.tr("Open Images…"), "recommended", self.tr(
                "Opens File > Open (pick your starless and stars images), then fills the source lists."))],
            icon="info")
        if choice != "open":
            return
        act = getattr(self.parent(), "act_open", None)
        if act is None:
            return
        act.trigger()
        for cmb in (self.cmb_starless, self.cmb_stars):
            try:
                cmb.currentIndexChanged.disconnect(self._on_source_changed)
            except TypeError:
                pass                    # _populate_combos connects it again
        self._populate_combos()
        if self.cmb_starless.count() > 1:
            from setiastro.saspro.widgets.guide_hint import point_at
            point_at(self.cmb_starless, self.tr("Choose your starless image in this list."))

    def _on_source_changed(self):
        doc_sl = self.cmb_starless.currentData()
        doc_st = self.cmb_stars.currentData()
        preset = WORKING_RES_PRESETS.get(self.cmb_working_res.currentText())

        sl_raw = (_ensure_rgb(doc_sl.image)
                  if doc_sl and getattr(doc_sl, "image", None) is not None else None)
        st_raw = (_ensure_rgb(doc_st.image)
                  if doc_st and getattr(doc_st, "image", None) is not None else None)

        self._starless_full = sl_raw
        self._stars_full    = st_raw
        self._stars_doc_image = doc_st.image if st_raw is not None else None

        if sl_raw is not None:
            self._starless_arr = (_downsize_to_fit(sl_raw, preset[0], preset[1])
                                  if preset else sl_raw)
            h, w = self._starless_arr.shape[:2]
            self.lbl_working_size.setText(
                self.tr("{0}x{1} px  ({2:.1f} MP)  --  export uses full res").format(w, h, w*h/1e6))
            self.picker.set_image(self._starless_arr)
            self.sp_out_w.setValue(w); self.sp_out_h.setValue(h)
        else:
            self._starless_arr = None
            self.lbl_working_size.setText("")

        self._stars_arr = None
        if st_raw is not None:
            if preset and self._starless_arr is not None:
                th, tw = self._starless_arr.shape[:2]
                self._stars_arr = _downsize_to_fit(st_raw, tw, th)
            elif preset:
                self._stars_arr = _downsize_to_fit(st_raw, preset[0], preset[1])
            else:
                self._stars_arr = st_raw

        # Refresh mid if it had data
        self._on_mid_source_changed()
        self._update_star_depth()
        self._update_markers(); self._schedule_preview()

    # ── star depth ────────────────────────────────────────

    def _star_solution(self):
        """(WCS or None, year of the photo or None) of the stars image, or of the starless one when
        only that is plate solved and it is the same size."""
        from setiastro.saspro.finder_chart import _best_header_from_meta, get_doc_wcs_from_metadata
        year = None
        for cmb in (self.cmb_stars, self.cmb_starless):
            doc = cmb.currentData()
            img = getattr(doc, "image", None)
            if img is None or self._stars_full is None or img.shape[:2] != self._stars_full.shape[:2]:
                continue
            meta = getattr(doc, "metadata", None) or {}
            if year is None:
                try:
                    d = str(_best_header_from_meta(meta).get("DATE-OBS", ""))
                    year = int(d[:4]) + (int(d[5:7]) - 0.5) / 12.0
                except Exception:
                    year = None
            try:
                w = get_doc_wcs_from_metadata(meta)
                if w is not None and w.has_celestial:
                    return w, year
            except Exception:
                pass
        return None, year

    @staticmethod
    def _solution_text(wcs) -> str:
        try:
            return wcs.to_header_string() if wcs is not None else ""
        except Exception:
            return repr(wcs)

    def _depth_known(self, want) -> bool:
        return (self._depth_field is not None and self._depth_for[1:] == want[1:]
                and _same_image(self._depth_for[0], want[0]))

    def _look_for_new_solution(self):
        """The depths are random for want of a plate solution: use one made since."""
        fld = self._depth_field
        if fld is None or self._depth_worker is not None or fld.problem not in ("no_wcs", "no_match"):
            return
        text = self._solution_text(self._star_solution()[0])
        if text and text != self._depth_for[2]:
            self._update_star_depth()

    def _update_star_depth(self):
        """Measure the star distances in the background, if they are wanted and not known yet. The
        preview shows one flat layer until they are."""
        box = self.panel_st.depth
        if box is None:
            return
        mode, full, work = box.mode(), self._stars_full, self._stars_arr
        self._depth_scene, self._depth_worker = None, None      # a worker still running is ignored
        if full is None or mode == "flat":
            box.show_field(None)
            self._schedule_preview()
            return
        if not _same_image(self._depth_for[0], self._stars_doc_image):
            box.sp_subject.setValue(0)      # another image, another subject
        wcs, year = self._star_solution() if mode == "gaia" else (None, None)
        want = (self._stars_doc_image, mode, self._solution_text(wcs))
        if not self._depth_known(want):
            self._depth_field = None
            box.show_field(None)
        box.show_measuring()
        soften = 0.55 if self.panel_st.chk_stabilize.isChecked() else 0.0
        w = _StarDepthWorker(full, work, want, self._depth_field, wcs, year, mode == "gaia", soften)
        w.done.connect(self._on_star_depth)
        self._depth_worker = w
        w.start()

    def _on_star_depth(self, worker, fld, scene, error):
        if worker is not self._depth_worker:
            return                          # the image or the choice has changed since
        self._depth_worker = None
        self._depth_field, self._depth_for = fld, worker.want
        self._depth_scene = scene
        self.panel_st.depth.show_field(fld, error)
        self._schedule_preview()

    def _update_frame_count(self):
        n = max(1, int(round(self.sp_fps.value() * self.sp_duration.value())))
        self.lbl_frame_count.setText(self.tr("{0} frames").format(n))

    def _update_markers(self):
        markers = self.panel_sl.markers() + self.panel_mid.markers() + self.panel_st.markers()
        self.picker.set_markers(markers)

    def _on_point_picked(self, fx: float, fy: float):
        for panel in (self.panel_sl, self.panel_mid, self.panel_st):
            if panel.picking:
                panel.receive_picked_point(fx, fy)
                self._update_markers()
                self._schedule_preview()
                return
        # A click with no Pick button on: show where picking starts
        from setiastro.saspro.widgets.guide_hint import point_at
        point_at(self.panel_sl.btn_pick_start, self.tr(
            "Click Pick Start center or Pick End center in the layer you want to move first, "
            "then click the image."))

    def _schedule_preview(self):
        self._preview_timer.start()

    @staticmethod
    def _preview_depth_fx(fx: dict, work, full) -> dict:
        """Depth blur and depth warp are in source pixels and Export renders from
        the full-size image: scale them down for the working-res preview so it
        shows what the export will."""
        if work is None or full is None or "depth_warp" not in fx:
            return fx
        fw = float(full.shape[1])
        k = float(work.shape[1]) / fw if fw > 0 else 1.0
        if abs(k - 1.0) < 1e-6:
            return fx
        fx = dict(fx)
        fx["depth_warp"] = float(fx["depth_warp"]) * k
        if "depth_blur_sigma" in fx:
            fx["depth_blur_sigma"] = float(fx["depth_blur_sigma"]) * k
        return fx

    def _star_depth_look(self) -> tuple:
        """(strength, the subject's distance relative to the one the field was measured with)."""
        box, fld = self.panel_st.depth, self._depth_field
        if box is None or fld is None:
            return 1.0, 1.0
        return box.strength(), fld.subject_rel(box.subject_ly())

    def _refresh_preview(self):
        if self._starless_arr is None:
            self.preview_lbl.setText(self.tr(
                "Choose a starless image in the Starless Layer's Source image list to see a preview."))
            return

        t_raw = self.sld_scrub.value() / 100.0
        self.lbl_scrub_t.setText(f"t={t_raw:.2f}")

        sl_p  = self.panel_sl.get_params()
        st_p  = self.panel_st.get_params()
        mid_p = self.panel_mid.get_params()
        sl_fx  = self._preview_depth_fx(self.panel_sl.get_fx(), self._starless_arr, self._starless_full)
        st_fx  = self._preview_depth_fx(self.panel_st.get_fx(), self._stars_arr, self._stars_full)
        mid_fx = self._preview_depth_fx(self.panel_mid.get_fx(), self._mid_arr, self._mid_full)

        # Build depth maps at working res
        sl_dm = None
        if sl_fx.get("depth_warp", 0.0) > 1e-4:
            sl_dm = _build_depth_map(self._starless_arr,
                                      blur_sigma=float(sl_fx.get("depth_blur_sigma", 8.0)),
                                      invert=bool(sl_fx.get("depth_invert", False)))
        st_dm = None
        # The stars layer is optional: with depth warp ticked and no stars
        # image, _build_depth_map(None) raised outside the try below.
        if self._stars_arr is not None and st_fx.get("depth_warp", 0.0) > 1e-4:
            st_dm = _build_depth_map(self._stars_arr,
                                      blur_sigma=float(st_fx.get("depth_blur_sigma", 8.0)),
                                      invert=bool(st_fx.get("depth_invert", False)))
        mid_dm = None
        if self._mid_arr is not None and mid_fx.get("depth_warp", 0.0) > 1e-4:
            mid_dm = _build_depth_map(self._mid_arr,
                                       blur_sigma=float(mid_fx.get("depth_blur_sigma", 8.0)),
                                       invert=bool(mid_fx.get("depth_invert", False)))

        src_h, src_w = self._starless_arr.shape[:2]
        if src_w > 0 and src_h > 0:
            aspect = src_w / src_h
            if aspect >= 1.0:
                out_w = min(src_w, 640); out_h = max(1, int(round(out_w / aspect)))
            else:
                out_h = min(src_h, 360); out_w = max(1, int(round(out_h * aspect)))
        else:
            out_w, out_h = 640, 360

        try:
            frame = render_frame(
                self._starless_arr,
                self._stars_arr,   # may be None — stars layer is optional
                t_raw,
                sl_p["zoom_start"], sl_p["zoom_end"],
                sl_p["cx_start"],   sl_p["cy_start"],
                sl_p["cx_end"],     sl_p["cy_end"],
                EASE_FUNCTIONS[sl_p["ease"]], sl_fx,
                st_p["zoom_start"], st_p["zoom_end"],
                st_p["cx_start"],   st_p["cy_start"],
                st_p["cx_end"],     st_p["cy_end"],
                EASE_FUNCTIONS[st_p["ease"]], st_fx,
                out_h, out_w,
                sl_depth_map=sl_dm, st_depth_map=st_dm,
                st_blend_mode=self.panel_st.blend_mode(),
                st_opacity=self.panel_st.opacity(),
                mid=self._mid_arr,   # None when no mid image selected

                mid_zoom_start=mid_p["zoom_start"], mid_zoom_end=mid_p["zoom_end"],
                mid_cx_start=mid_p["cx_start"],     mid_cy_start=mid_p["cy_start"],
                mid_cx_end=mid_p["cx_end"],         mid_cy_end=mid_p["cy_end"],
                mid_ease_fn=EASE_FUNCTIONS[mid_p["ease"]],
                mid_fx=mid_fx,
                mid_blend_mode=self.panel_mid.blend_mode(),
                mid_opacity=self.panel_mid.opacity(),
                mid_depth_map=mid_dm,
                st_scene=self._depth_scene if self._stars_arr is not None else None,
                st_depth=self._star_depth_look(),
            )
            buf8 = np.ascontiguousarray(_frame_to_u8(frame))
            h, w, _ = buf8.shape
            qimg = QImage(buf8.tobytes(), w, h, w * 3, QImage.Format.Format_RGB888)
            pm = QPixmap.fromImage(qimg).scaled(
                self.preview_lbl.width(), self.preview_lbl.height(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation)
            self.preview_lbl.setPixmap(pm)
        except Exception as e:
            self.preview_lbl.setText(self.tr("Preview error: {0}").format(e))

    def _load_settings(self):
        s = QSettings()
        self.sp_fps.setValue(     int(  s.value("flythrough/fps",      30)))
        self.sp_duration.setValue(float(s.value("flythrough/duration", 10.0)))
        self.sp_out_w.setValue(   int(  s.value("flythrough/out_w",    1920)))
        self.sp_out_h.setValue(   int(  s.value("flythrough/out_h",    1080)))
        self.cmb_working_res.setCurrentText(
            str(s.value("flythrough/working_res", "HD  (1920x1080)")))
        self.panel_sl.load_settings(s, "sl")
        self.panel_st.load_settings(s, "st")
        self.panel_mid.load_settings(s, "mid")
        self._update_frame_count()

    def _save_settings(self):
        s = QSettings()
        s.setValue("flythrough/fps",         self.sp_fps.value())
        s.setValue("flythrough/duration",    self.sp_duration.value())
        s.setValue("flythrough/out_w",       self.sp_out_w.value())
        s.setValue("flythrough/out_h",       self.sp_out_h.value())
        s.setValue("flythrough/working_res", self.cmb_working_res.currentText())
        self.panel_sl.save_settings(s, "sl")
        self.panel_st.save_settings(s, "st")
        self.panel_mid.save_settings(s, "mid")

    def _export(self):
        if self._starless_full is None:
            if self.cmb_starless.count() <= 1:      # only "-- select --": no image was open
                self._offer_open_sources()
                return
            from setiastro.saspro.widgets.guide_hint import point_at
            point_at(self.cmb_starless, self.tr(
                "Choose your starless image in this list first, then click Export Video... again."))
            return
        if not HAS_CV2:
            QMessageBox.critical(self, self.tr("Flythrough"), self.tr("OpenCV (cv2) is required for video export."))
            return

        s        = QSettings()
        last_dir = str(s.value("flythrough/last_export_dir", ""))
        default  = (os.path.join(last_dir, "nebula_flythrough.mp4")
                    if last_dir else "nebula_flythrough.mp4")

        out_path, _ = QFileDialog.getSaveFileName(
            self, self.tr("Save Flythrough Video"), default,
            "MP4 Video (*.mp4);;All Files (*)")
        if not out_path:
            return

        s.setValue("flythrough/last_export_dir",
                   os.path.dirname(os.path.abspath(out_path)))
        self._save_settings()

        sl_p  = self.panel_sl.get_params()
        st_p  = self.panel_st.get_params()
        mid_p = self.panel_mid.get_params()
        sl_fx  = self.panel_sl.get_fx()
        st_fx  = self.panel_st.get_fx()
        mid_fx = self.panel_mid.get_fx()

        params = {
            "starless":      self._starless_full,
            "stars":         self._stars_full,   # may be None
            "mid":           self._mid_full,   # None when no mid image selected
            "mid_blend_mode": self.panel_mid.blend_mode(),
            "mid_opacity":   self.panel_mid.opacity(),
            "st_blend_mode": self.panel_st.blend_mode(),
            "st_opacity":    self.panel_st.opacity(),
            "fps":           self.sp_fps.value(),
            "duration":      self.sp_duration.value(),
            "out_w":         self.sp_out_w.value(),
            "out_h":         self.sp_out_h.value(),
            "out_path":      out_path,
            "sl_zoom_start": sl_p["zoom_start"], "sl_zoom_end": sl_p["zoom_end"],
            "sl_cx_start":   sl_p["cx_start"],   "sl_cy_start": sl_p["cy_start"],
            "sl_cx_end":     sl_p["cx_end"],      "sl_cy_end":   sl_p["cy_end"],
            "sl_ease":       sl_p["ease"],         "sl_fx":       sl_fx,
            "st_zoom_start": st_p["zoom_start"], "st_zoom_end": st_p["zoom_end"],
            "st_cx_start":   st_p["cx_start"],   "st_cy_start": st_p["cy_start"],
            "st_cx_end":     st_p["cx_end"],      "st_cy_end":   st_p["cy_end"],
            "st_ease":       st_p["ease"],         "st_fx":       st_fx,
            "mid_zoom_start": mid_p["zoom_start"], "mid_zoom_end": mid_p["zoom_end"],
            "mid_cx_start":  mid_p["cx_start"],   "mid_cy_start": mid_p["cy_start"],
            "mid_cx_end":    mid_p["cx_end"],      "mid_cy_end":   mid_p["cy_end"],
            "mid_ease":      mid_p["ease"],         "mid_fx":      mid_fx,
        }

        box = self.panel_st.depth
        if self._stars_full is not None and self.panel_st.star_depth_on():
            wcs, year = self._star_solution() if box.mode() == "gaia" else (None, None)
            known = self._depth_known((self._stars_doc_image, box.mode(), self._solution_text(wcs)))
            params["star_depth"] = {        # without a field (still being measured) the export finds it
                "field": self._depth_field if known else None, "wcs": wcs, "year": year,
                "use_gaia": box.mode() == "gaia",
                "strength": box.strength(), "subject_ly": box.subject_ly()}

        n_frames = max(1, int(round(params["fps"] * params["duration"])))
        self.pbar.setRange(0, n_frames); self.pbar.setValue(0); self.pbar.setVisible(True)
        self.btn_export.setEnabled(False); self.btn_cancel_export.setVisible(True)

        full_h, full_w = self._starless_full.shape[:2]
        mid_note = self.tr(" + mid ({0})").format(self.panel_mid.blend_mode()) if self._mid_full is not None else ""
        self.lbl_status.setText(
            self.tr("Rendering {0}x{1}{2} -- "
                    "cropping from {3}x{4} originals...").format(
                params['out_w'], params['out_h'], mid_note, full_w, full_h))

        self._worker = _FlythroughWorker(params, parent=None)
        self._worker.progress.connect(self._on_progress)
        self._worker.finished.connect(self._on_finished)
        self._worker.start()

    def _cancel_export(self):
        if self._worker: self._worker.cancel()

    def _on_progress(self, done: int, total: int, msg: str):
        self.pbar.setValue(done); self.lbl_status.setText(msg)

    def _on_finished(self, ok: bool, msg: str):
        if self._worker: self._worker.wait()
        self._worker = None
        self.pbar.setVisible(False)
        self.btn_export.setEnabled(True); self.btn_cancel_export.setVisible(False)
        if ok:
            self.lbl_status.setText(self.tr("Done -> {0}").format(os.path.basename(msg)))
            QMessageBox.information(self, self.tr("Flythrough"), self.tr("Video exported successfully:\n{0}").format(msg))
        else:
            self.lbl_status.setText(self.tr("Failed: {0}").format(
                self.tr("Cancelled.") if msg == "Cancelled." else msg))
            if msg != "Cancelled.":
                QMessageBox.critical(self, self.tr("Flythrough"), self.tr("Export failed:\n{0}").format(msg))

    def _stop_worker(self):
        self._depth_worker = None           # finishes by itself (_LIVE_DEPTH_WORKERS)
        if self._worker and self._worker.isRunning():
            self._worker.cancel()
            self._worker.wait(2000)

    def closeEvent(self, ev):
        self._play_timer.stop()
        self._stop_worker()
        self._save_settings()
        super().closeEvent(ev)

    def reject(self):
        # Esc deletes this WA_DeleteOnClose dialog without a closeEvent; cancel
        # an export the same way the close button does instead of leaving it
        # rendering in the background for a window that is gone.
        self._play_timer.stop()
        self._stop_worker()
        super().reject()


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def open_flythrough_dialog(parent, list_open_docs_fn=None, doc_manager=None):
    dlg = FlythroughDialog(parent,
                            list_open_docs_fn=list_open_docs_fn,
                            doc_manager=doc_manager)
    dlg.show(); dlg.raise_()
    return dlg