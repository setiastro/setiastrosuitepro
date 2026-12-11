# src/setiastro/saspro/tool_cores/satchroma.py
"""
Saturation / Chroma as a function: float image in, float image out.

Hue-selective saturation (HSV) or chroma (Lab) adjustment through a PCHIP hue
curve. The dialog (satchroma_tool.py), the command line, shortcuts and drops all
end up here. Needs no widget and no QApplication.
"""
from __future__ import annotations

import math
from typing import List, Tuple

import numpy as np

from setiastro.saspro.ops.tool_registry import Param, ToolContext, ToolFailed, ToolSpec, register

Y_MIN = 0.0
Y_MAX = 3.0
Y_NEUT = 1.0
N_CURVE = 4096

_DEFAULT_POINTS: List[Tuple[float, float]] = [
    (0.0,  1.0),   # red  (linked to tail)
    (1/6,  1.0),   # yellow
    (2/6,  1.0),   # green
    (3/6,  1.0),   # cyan
    (4/6,  1.0),   # blue
    (5/6,  1.0),   # magenta
    (1.0,  1.0),   # red again (linked to head)
]

from setiastro.saspro.tool_specs.satchroma import DECL, PARAMS   # noqa: E402  (the declaration; no heavy imports)

_MODES = {"0": 0, "saturation": 0, "hsv": 0, "1": 1, "chroma": 1, "lab": 1}


# ─────────────────────────────────────────────────────────────
# PCHIP spline and the two adjustments (moved here unchanged)
# ─────────────────────────────────────────────────────────────

def _pchip_lut(points: List[Tuple[float, float]], n: int = N_CURVE) -> np.ndarray:
    xs = np.array([p[0] for p in points], dtype=np.float64)
    ys = np.array([p[1] for p in points], dtype=np.float64)

    # Ensure strictly increasing X — nudge duplicates forward
    for i in range(1, len(xs)):
        if xs[i] <= xs[i - 1]:
            xs[i] = xs[i - 1] + 1e-9

    xi = np.linspace(0.0, 1.0, n, dtype=np.float64)
    try:
        from scipy.interpolate import PchipInterpolator
        lut = PchipInterpolator(xs, ys, extrapolate=True)(xi)
    except Exception:
        lut = np.interp(xi, xs, ys)
    return np.clip(lut, Y_MIN, Y_MAX).astype(np.float32)


# ─────────────────────────────────────────────────────────────
#sasprocessing
# ─────────────────────────────────────────────────────────────

def _apply_saturation_hsv(img: np.ndarray, lut: np.ndarray) -> np.ndarray:
    try:
        import cv2
        hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float32)
        hue_norm = hsv[:, :, 0] / 360.0
        idx  = np.clip((hue_norm * (len(lut) - 1)).astype(np.int32), 0, len(lut) - 1)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * lut[idx], 0.0, 1.0)
        out  = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    except ImportError:
        import colorsys
        flat = img.reshape(-1, 3)
        out_flat = np.empty_like(flat)
        for i, (r, g, b) in enumerate(flat):
            h_f, s, v = colorsys.rgb_to_hsv(float(r), float(g), float(b))
            idx = int(h_f * (len(lut) - 1))
            s2  = min(1.0, s * float(lut[idx]))
            out_flat[i] = colorsys.hsv_to_rgb(h_f, s2, v)
        out = out_flat.reshape(img.shape)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def _apply_chroma_lab(img: np.ndarray, lut: np.ndarray) -> np.ndarray:
    def _rgb2lab(rgb):
        lin = np.where(rgb <= 0.04045, rgb / 12.92,
                       ((rgb + 0.055) / 1.055) ** 2.4)
        M = np.array([[0.4124564, 0.3575761, 0.1804375],
                      [0.2126729, 0.7151522, 0.0721750],
                      [0.0193339, 0.1191920, 0.9503041]], dtype=np.float32)
        xyz = lin @ M.T
        xyz /= np.array([0.95047, 1.00000, 1.08883], dtype=np.float32)
        f = np.where(xyz > 0.008856, xyz ** (1/3), 7.787 * xyz + 16/116)
        L = 116 * f[..., 1] - 16
        a = 500 * (f[..., 0] - f[..., 1])
        b = 200 * (f[..., 1] - f[..., 2])
        return np.stack([L, a, b], axis=-1)

    def _lab2rgb(lab):
        L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
        fy = (L + 16) / 116; fx = a / 500 + fy; fz = fy - b / 200
        x = np.where(fx**3 > 0.008856, fx**3, (fx - 16/116) / 7.787) * 0.95047
        y = np.where(fy**3 > 0.008856, fy**3, (fy - 16/116) / 7.787) * 1.00000
        z = np.where(fz**3 > 0.008856, fz**3, (fz - 16/116) / 7.787) * 1.08883
        xyz = np.stack([x, y, z], axis=-1)
        M_inv = np.array([[ 3.2404542,-1.5371385,-0.4985314],
                           [-0.9692660, 1.8760108, 0.0415560],
                           [ 0.0556434,-0.2040259, 1.0572252]], dtype=np.float32)
        lin  = xyz @ M_inv.T
        rgb  = np.where(lin <= 0.0031308,
                        12.92 * lin,
                        1.055 * np.clip(lin, 0, None) ** (1/2.4) - 0.055)
        return np.clip(rgb, 0.0, 1.0).astype(np.float32)

    try:
        from skimage import color as sk
        lab = sk.rgb2lab(img.astype(np.float32))
    except ImportError:
        lab = _rgb2lab(img.astype(np.float32))

    a_ch = lab[..., 1]; b_ch = lab[..., 2]
    hue_norm = (np.arctan2(b_ch, a_ch) / (2 * math.pi)) % 1.0
    idx  = np.clip((hue_norm * (len(lut) - 1)).astype(np.int32), 0, len(lut) - 1)
    mult = lut[idx]
    lab[..., 1] = a_ch * mult
    lab[..., 2] = b_ch * mult

    try:
        from skimage import color as sk
        out = sk.lab2rgb(lab).astype(np.float32)
    except ImportError:
        out = _lab2rgb(lab)

    return np.clip(out, 0.0, 1.0).astype(np.float32)


def resolve_params(preset: dict | None) -> dict:
    """The full parameter set a preset means (mode as 0/1, points as [[h, m], ...])."""
    p = dict(preset or {})
    m = p.get("mode", 0)
    if isinstance(m, str):
        key = m.strip().lower()
        if key not in _MODES:
            raise ToolFailed(f"Saturation / Chroma: --mode must be saturation or chroma, got {m!r}")
        m = _MODES[key]
    pts = p.get("points", _DEFAULT_POINTS)
    if isinstance(pts, str) or pts is None:
        pts = _DEFAULT_POINTS
    pts = [(float(x), float(y)) for x, y in pts]
    if not pts:
        pts = list(_DEFAULT_POINTS)
    return dict(mode=int(m), strength=float(p.get("strength", 1.0)),
                points=[list(q) for q in pts], use_mask=bool(p.get("use_mask", True)))


def build_lut(points, strength: float) -> np.ndarray:
    lut = _pchip_lut([(float(x), float(y)) for x, y in points])
    return np.clip(lut * float(strength), Y_MIN, Y_MAX).astype(np.float32)


def process_rgb(img3: np.ndarray, mode: int, lut: np.ndarray) -> np.ndarray:
    """Adjust an HxWx3 image (the dialog's preview runs this at preview size)."""
    if int(mode) == 0:
        return _apply_saturation_hsv(img3.copy(), lut)
    return _apply_chroma_lab(img3.copy(), lut)


def core(image: np.ndarray, preset: dict, tc: ToolContext) -> np.ndarray:
    p = resolve_params(preset)
    img = np.asarray(image, dtype=np.float32)
    if img.ndim == 2:
        img = np.stack([img, img, img], axis=-1)
    elif img.ndim == 3 and img.shape[2] == 1:
        img = np.repeat(img, 3, axis=2)
    lut = build_lut(p["points"], p["strength"])
    out = np.clip(process_rgb(img[:, :, :3], p["mode"], lut), 0.0, 1.0).astype(np.float32)
    if img.shape[2] == 4:
        out = np.concatenate([out, img[:, :, 3:4]], axis=2)     # re-attach alpha
    return out


core.resolve_params = resolve_params


def step_name(p: dict, masked: bool) -> str:
    names = {0: "Saturation (HSV)", 1: "Chroma (Lab)"}
    return f"SatChroma — {names.get(resolve_params(p)['mode'], 'Saturation')}"


def describe(p: dict, tc: ToolContext, masked: bool) -> None:
    from setiastro.saspro.console_lines import _describe_satchroma
    q = resolve_params(p)
    _describe_satchroma(q["mode"], q["strength"], q["points"],
                        build_lut(q["points"], q["strength"]), tc.info.get("mask_name"))


def _mask_name(doc, mid):
    try:
        layer = (getattr(doc, "masks", {}) or {}).get(mid) if mid else None
        return (getattr(layer, "name", None) or "mask") if layer is not None else None
    except Exception:
        return None


def _doc_mask(doc, use_mask: bool, shape):
    """The active mask the way this tool has always read it: raw data (no opacity), nearest-resized."""
    if not use_mask or not getattr(doc, "active_mask_id", None):
        return None
    layer = (getattr(doc, "masks", {}) or {}).get(doc.active_mask_id)
    m = np.asarray(getattr(layer, "data", None)) if layer else None
    if m is None or m.size == 0:
        return None
    m = np.clip(m.astype(np.float32), 0.0, 1.0)
    if m.ndim == 2:
        m = m[:, :, None]
    if m.shape[:2] != tuple(shape[:2]):
        yi = np.linspace(0, m.shape[0] - 1, shape[0]).astype(np.int32)
        xi = np.linspace(0, m.shape[1] - 1, shape[1]).astype(np.int32)
        m = m[yi][:, xi]
        if m.ndim == 2:
            m = m[:, :, None]
    return m


def apply_to_document(doc, preset: dict, main_window=None) -> None:
    """Shortcuts, drops, replay and the command line: core, this tool's mask rule, one undo step."""
    from setiastro.saspro.ops.apply_result import apply_result
    p = resolve_params(preset)
    img = np.asarray(doc.image, dtype=np.float32)
    if img.ndim == 2:
        img = np.stack([img, img, img], axis=-1)
    elif img.ndim == 3 and img.shape[2] == 1:
        img = np.repeat(img, 3, axis=2)
    tc = ToolContext()
    out = core(img, p, tc)
    mid = getattr(doc, "active_mask_id", None) if p["use_mask"] else None
    m = _doc_mask(doc, p["use_mask"], img.shape)
    if m is not None:
        out3 = np.clip((m * out[:, :, :3] + (1.0 - m) * img[:, :, :3]).astype(np.float32), 0.0, 1.0)
        out = np.concatenate([out3, img[:, :, 3:4]], axis=2) if img.shape[2] == 4 else out3
    tc.info["mask_name"] = _mask_name(doc, mid)
    # the keys this path has always recorded, and the preset exactly as it was given
    tc.info["edit_metadata"] = {"mode": p["mode"], "strength": p["strength"],
                                "points": [(float(x), float(y)) for x, y in p["points"]],
                                "masked": bool(mid), "mask_id": mid, "preset": dict(preset)}
    if main_window is not None and hasattr(main_window, "_last_headless_command"):
        main_window._last_headless_command = {"command_id": "satchroma", "preset": preset}
    apply_result(doc, out, spec=SPEC, params=p, tc=tc, masked=bool(mid))


def run(doc, preset: dict, ctx) -> None:
    """The command line: refuse mono, check the options, then the same path as the app."""
    from setiastro.saspro.process_cli import _check_points, _need_colour
    _need_colour(doc, "Saturation / Chroma")
    p = dict(preset)
    p.update(mode=resolve_params(p)["mode"])
    _check_points(p.get("points"), "Saturation / Chroma --points", hi=(1.0, 3.0))
    try:
        apply_to_document(doc, p)
    except ToolFailed:
        raise
    except Exception:
        import traceback
        traceback.print_exc()
        raise ToolFailed("Saturation / Chroma failed (its error is printed above)")


SPEC = DECL.bind(core=core, step_name=step_name, describe=describe, run=run)
