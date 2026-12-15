#saspro/pixelmath.py
from __future__ import annotations
from setiastro.saspro.widgets.preview_zoom import PreviewZoomBar
from setiastro.saspro.widgets.preview_gestures import is_image_zoom_wheel
import os
import re
import json
import numpy as np

from PyQt6.QtCore import Qt, QTimer, QPointF
from PyQt6.QtGui import QIcon, QCursor, QImage, QPixmap, QTransform, QActionGroup
from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QGroupBox, QGridLayout, QLabel,
    QPushButton, QPlainTextEdit, QComboBox, QDialogButtonBox, QRadioButton, QApplication, QSplitter,
    QTabWidget, QWidget, QMessageBox, QMenu, QScrollArea, QButtonGroup, QListWidget, QListWidgetItem, QGraphicsView, QGraphicsScene, QGraphicsPixmapItem, QToolButton
)

from setiastro.saspro.autostretch import autostretch

# Import shared utilities
from setiastro.saspro.widgets.image_utils import nearest_resize_2d as _nearest_resize_2d
from setiastro.saspro.widgets.image_utils import float_to_qimage_rgb8 as _float_to_qimage_rgb8
from setiastro.saspro.help_support import make_help_button
from setiastro.saspro.widgets.factory_reset import (
    make_reset_button, snapshot_controls, restore_controls)
from setiastro.saspro.widgets.guide_hint import point_at
# ---- Optional accelerators from setiastro.saspro.legacy.numba_utils -------------------------
try:
    from setiastro.saspro.legacy.numba_utils import fast_mad as _fast_mad
except Exception:
    _fast_mad = None

_pixel_math_warnings: list[str] = []
# _float_to_qimage_rgb8 imported from setiastro.saspro.widgets.image_utils


# =============================================================================
# PixelImage wrapper (vector ops, indexing, ^ as exponent, ~ as invert)
# =============================================================================
class PixelImage:
    """
    Lightweight wrapper to enable intuitive pixel math:
      • Supports per-channel indexing: img[0], img[1], img[2] → (H,W) planes
      • Broadcasts (H,W) ⇄ (H,W,3) for +,-,*,/, power, and comparisons
      • ~img means (1 - img)
    """
    __array_priority__ = 10_000  # ensure numpy uses our dunder ops

    def __init__(self, array: np.ndarray):
        self.array = np.asarray(array, dtype=np.float32)

    # ---- channel indexing ----
    def __getitem__(self, ch):
        a = self.array
        if a.ndim < 3:
            # Mono image: any channel index returns the mono plane itself.
            # Matches natural LRGB semantics ("mono is the same on all channels")
            # so expressions like normalize01(L[2]) or iff(mask, rgb[0], L[0])
            # work regardless of whether L is mono or RGB.
            return PixelImage(a)
        if a.shape[2] == 1:
            # Single-channel-3D (H, W, 1): same story, treat as mono.
            return PixelImage(a[..., 0])
        if not (0 <= ch < a.shape[2]):
            raise IndexError(f"Channel index {ch} out of range for shape {a.shape}")
        return PixelImage(a[..., ch])

    # ---- shape coercion (H,W) ⇄ (H,W,3) ----
    @staticmethod
    def _coerce(a, b):
        a = np.asarray(a, dtype=np.float32)
        b = np.asarray(b, dtype=np.float32)

        # Handle spatial dimension mismatch (e.g. downsample/upsample rounding by 1px)
        if a.ndim >= 2 and b.ndim >= 2:
            ah, aw = a.shape[:2]
            bh, bw = b.shape[:2]
            if (ah, aw) != (bh, bw):
                diff_h = abs(ah - bh)
                diff_w = abs(aw - bw)
                # Only auto-crop for small mismatches (≤4px) — larger mismatches
                # are probably genuinely different images and should still error
                if diff_h <= 4 and diff_w <= 4:
                    msg = (
                        f"Image dimensions mismatched by {diff_h}px (height) and "
                        f"{diff_w}px (width) — cropped to common size "
                        f"({min(ah,bh)}×{min(aw,bw)}) and proceeding."
                    )
                    _pixel_math_warnings.append(msg)
                    th, tw = min(ah, bh), min(aw, bw)
                    if a.ndim == 2:
                        a = a[:th, :tw]
                    else:
                        a = a[:th, :tw, :]
                    if b.ndim == 2:
                        b = b[:th, :tw]
                    else:
                        b = b[:th, :tw, :]
                # If mismatch > 4px, let numpy raise naturally with a clear shape error

        if a.ndim == 3 and b.ndim == 2:
            b = b[..., None]
        elif a.ndim == 2 and b.ndim == 3:
            a = a[..., None]
        return a, b

    # ---- binary arithmetic helpers ----
    def _bin(self, other, op):
        a = self.array
        b = other.array if isinstance(other, PixelImage) else other
        a, b = self._coerce(a, b)
        return PixelImage(op(a, b))

    # ---- comparisons with coercion (return ndarray masks) ----
    def _cmp(self, other, op):
        a = self.array
        b = other.array if isinstance(other, PixelImage) else other
        a, b = self._coerce(a, b)
        return op(a, b)

    # ---- arithmetic ----
    __add__      = lambda self, o: self._bin(o, np.add)
    __radd__     = __add__
    __sub__      = lambda self, o: self._bin(o, np.subtract)
    __mul__      = lambda self, o: self._bin(o, np.multiply)
    __rmul__     = __mul__
    __truediv__  = lambda self, o: self._bin(o, np.divide)

    def __rsub__(self, o):
        a, b = self._coerce(o.array if isinstance(o, PixelImage) else o, self.array)
        return PixelImage(np.subtract(a, b))

    def __rtruediv__(self, o):
        a, b = self._coerce(o.array if isinstance(o, PixelImage) else o, self.array)
        return PixelImage(np.divide(a, b))

    # power ** and ^
    def __pow__(self, o):
        a = self.array; b = o.array if isinstance(o, PixelImage) else o
        a, b = self._coerce(a, b)
        return PixelImage(np.power(a, b))

    def __rpow__(self, o):
        a = o.array if isinstance(o, PixelImage) else o; b = self.array
        a, b = self._coerce(a, b)
        return PixelImage(np.power(a, b))

    # keep ^ as alias for power for convenience
    def __xor__(self, o):
        return self.__pow__(o)

    def __rxor__(self, o):
        return self.__rpow__(o)

    # invert (~img) → 1 - img
    def __invert__(self):
        return PixelImage(1.0 - self.array)

    # ---- comparisons (return boolean ndarray) ----
    __lt__ = lambda self, o: self._cmp(o, np.less)
    __le__ = lambda self, o: self._cmp(o, np.less_equal)
    __eq__ = lambda self, o: self._cmp(o, np.equal)
    __ne__ = lambda self, o: self._cmp(o, np.not_equal)
    __gt__ = lambda self, o: self._cmp(o, np.greater)
    __ge__ = lambda self, o: self._cmp(o, np.greater_equal)

    def __repr__(self):
        return f"PixelImage(shape={self.array.shape}, dtype={self.array.dtype})"



# =============================================================================
# Helpers
# =============================================================================
_ID_RX = re.compile(r'[^0-9a-zA-Z_]+')
def _sanitize_ident(name: str) -> str:
    s = _ID_RX.sub('_', str(name)).strip('_')
    if not s: s = "view"
    if s[0].isdigit(): s = "_" + s
    return s

def _as_rgb(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float32)
    a = np.clip(a, 0.0, 1.0)
    if a.ndim == 2:
        a = np.repeat(a[..., None], 3, axis=2)
    elif a.ndim == 3 and a.shape[2] == 1:
        a = np.repeat(a, 3, axis=2)
    return a

# _nearest_resize_2d imported from setiastro.saspro.widgets.image_utils

def _get_doc_active_mask_2d(doc, H: int, W: int) -> np.ndarray | None:
    """
    Returns the active mask as a 2-D float32 array in [0..1], resized to (H,W).
    """
    if doc is None:
        return None
    mid = getattr(doc, "active_mask_id", None)
    if not mid:
        return None
    masks = getattr(doc, "masks", {}) or {}
    layer = masks.get(mid)
    if layer is None:
        return None

    # Extract data robustly without using `or` on arrays
    data = None
    # object-style
    for attr in ("data", "mask", "image", "array"):
        if hasattr(layer, attr):
            val = getattr(layer, attr)
            if val is not None:
                data = val
                break
    # dict-style
    if data is None and isinstance(layer, dict):
        for key in ("data", "mask", "image", "array"):
            if key in layer and layer[key] is not None:
                data = layer[key]
                break
    # ndarray
    if data is None and isinstance(layer, np.ndarray):
        data = layer
    if data is None:
        return None

    m = np.asarray(data)
    if m.ndim == 3:           # collapse RGB(A) → gray
        m = m.mean(axis=2)
    m = m.astype(np.float32, copy=False)

    # normalize to [0..1]
    if m.max(initial=0.0) > 1.0:
        m /= float(m.max())

    m = np.clip(m, 0.0, 1.0)
    return _nearest_resize_2d(m, H, W)

def _mask_for_ref(doc, ref_like: np.ndarray) -> np.ndarray | None:
    """
    Returns a mask shaped for `ref_like`:
      - 2-D for mono ref
      - H×W×C (broadcast) for color ref
    """
    ref = np.asarray(ref_like)
    H, W = ref.shape[:2]
    m2d = _get_doc_active_mask_2d(doc, H, W)
    if m2d is None:
        return None
    if ref.ndim == 3:
        return np.repeat(m2d[:, :, None], ref.shape[2], axis=2)
    return m2d

def _blend_masked(base: np.ndarray, out: np.ndarray, m: np.ndarray) -> np.ndarray:
    base = _as_rgb(base)  # (H,W,3)
    out  = _as_rgb(out)   # (H,W,3)
    m    = np.asarray(m, dtype=np.float32)
    m    = np.clip(m, 0.0, 1.0)

    # Allow 2-D or 3-D masks
    if m.ndim == 2:
        m = m[..., None]              # (H,W,1)
    elif m.ndim == 3 and m.shape[2] not in (1, 3):
        raise ValueError("Mask must be 2-D or have 1 or 3 channels.")

    return np.clip(base * (1.0 - m) + out * m, 0.0, 1.0)


def _range_per_channel(a: np.ndarray):
    """(mins, maxs) per channel of a 2-D or (H, W, C) float32 array: one
    contiguous cv2.reduce pass per bound (row-wise, ~15 ms on 24 MP RGB), then
    the short per-column vector. None when the array doesn't allow it."""
    try:
        import cv2
        a = np.asarray(a)
        if a.dtype != np.float32 or not a.flags.c_contiguous or a.ndim not in (2, 3):
            return None
        C = 1 if a.ndim == 2 else a.shape[2]
        flat = a.reshape(a.shape[0], -1)
        lo = cv2.reduce(flat, 0, cv2.REDUCE_MIN).reshape(-1, C).min(axis=0)
        hi = cv2.reduce(flat, 0, cv2.REDUCE_MAX).reshape(-1, C).max(axis=0)
        return lo, hi
    except Exception:
        return None


def _describe_pixel_math(ev, mode: str, expr: str, er: str, eg: str, eb: str,
                         out: np.ndarray, doc=None) -> None:
    """Write the committed Pixel Math to the process console: the
    expression(s) as evaluated (open-view titles rewritten to their variable
    names) and the output range before the final [0,1] clip. `out` is the
    evaluated result before that clip. Never raises."""
    try:
        from setiastro.saspro.process_console import detail
        rw = getattr(ev, "_rewrite_names", lambda s: s)

        def one(e):
            e = rw(e or "")
            parts = [ln.strip() for ln in e.splitlines() if ln.strip()]
            return " ; ".join(parts) if parts else "(empty)"

        lines = []
        if mode == "single":
            lines.append(f"x' = {one(expr)}")
        else:
            lines.append(f"R' = {one(er)}")
            lines.append(f"G' = {one(eg)}")
            lines.append(f"B' = {one(eb)}")
        a = np.asarray(out)
        mid = getattr(doc, "active_mask_id", None) if doc is not None else None
        if mid and (getattr(doc, "masks", None) or {}).get(mid) is not None:
            lines.append("then x' → x'·m + x·(1 − m) with the active mask")
        rng = _range_per_channel(a)
        if rng is not None:
            lo, hi = rng
            names = ["L"] if a.ndim == 2 else list("RGB")[:a.shape[2]]
            s = "   ".join(f"{nm} {float(lo[i]):.5f} … {float(hi[i]):.5f}"
                           for i, nm in enumerate(names))
            out_of = (not np.all(np.isfinite(lo)) or not np.all(np.isfinite(hi))
                      or float(np.min(lo)) < 0.0 or float(np.max(hi)) > 1.0)
            tail = "  → clipped to [0,1]" if out_of else ""
            if (not out_of and mode == "single" and not getattr(ev, "_src_is_mono", False)
                    and (float(np.min(lo)) <= 0.0 or float(np.max(hi)) >= 1.0)):
                # eval_single clips an RGB result to [0,1] before we see it
                tail = "  (an RGB result is clipped to [0,1] as it is evaluated)"
            lines.append(f"output range: {s}{tail}")
        if _pixel_math_warnings:
            lines.extend(str(w) for w in _pixel_math_warnings)
        detail(*lines)
    except Exception:
        pass


# =============================================================================
# Headless apply
# =============================================================================
def apply_pixel_math_to_doc(parent, doc, preset: dict | None):
    if doc is None or getattr(doc, "image", None) is None:
        raise RuntimeError("Document has no image.")
    expr = (preset or {}).get("expr", "").strip()
    ev = _Evaluator(parent, doc)
    r = g = b = ""
    if expr:
        out = ev.eval_single(expr)
    else:
        r = (preset or {}).get("expr_r", "").strip()
        g = (preset or {}).get("expr_g", "").strip()
        b = (preset or {}).get("expr_b", "").strip()
        if not (r or g or b):
            raise RuntimeError("Pixel Math preset empty.")
        out = ev.eval_rgb(r, g, b, default_channels=(0, 1, 2))

    out_eval = out
    out = np.clip(out, 0.0, 1.0).astype(np.float32, copy=False)
    if hasattr(doc, "set_image"):
        doc.set_image(out, step_name="Pixel Math")
    else:
        doc.image = out
    _describe_pixel_math(ev, "single" if expr else "rgb", expr, r, g, b, out_eval, doc)

# =============================================================================
# Evaluator
# =============================================================================
class _Evaluator:
    def __init__(self, parent, doc):
        self.parent = parent
        self.doc = doc
        self._build_namespace()

    def _build_namespace(self):
        self.ns = {
            "np": np,
            # existing:
            "med": self._med, "mean": self._mean, "min": self._min, "max": self._max,
            "std": self._std, "mad": self._mad, "log": self._log, "iff": self._iff, "mtf": self._mtf,
            "avg": self._avg,
            "iif": self._iff,  # alias — nobody remembers which spelling
            # # === SASpro PixelMath cleanup v1 ===: element-wise min/max explicit names
            "minimum": self._minimum, "maximum": self._maximum,
            # # === SASpro PixelMath cleanup v1 ===: more log & hyperbolic
            "log10": self._log10, "log2": self._log2, "ln": self._log,
            "asinh": self._asinh, "sinh": self._sinh, "cosh": self._cosh, "tanh": self._tanh,
            # new math helpers:
            "clamp": self._clamp,
            "rescale": self._rescale,
            "gamma": self._gamma,
            "pow_safe": self._pow_safe,
            "absf": self._absf,
            "expf": self._expf,
            "sqrtf": self._sqrtf,
            # # === SASpro PixelMath cleanup v1 ===: natural-name aliases for the *f variants
            "abs": self._absf, "exp": self._expf, "sqrt": self._sqrtf,
            "arcsin": self._arcsin,
            "sigmoid": self._sigmoid,
            "smoothstep": self._smoothstep,
            "lerp": self._lerp, "mix": self._lerp,
            # stats / normalization:
            "percentile": self._percentile,
            "normalize01": self._normalize01,
            "zscore": self._zscore,
            # channels & color:
            "ch": self._ch,
            "luma": self._luma,
            "compose": self._compose,
            "lumarecom": self._lumarecom,  # === SASpro PixelMath lumarecom v1 ===
            # mask helpers:
            "mask": self._mask_fn,
            "apply_mask": self._apply_mask_fn,
            # optional filters (cv2-backed):
            "boxblur": self._boxblur,
            "gauss": self._gauss,
            "median": self._median,
            "unsharp": self._unsharp,
            # constants:
            "pi": float(np.pi), "e": float(np.e), "EPS": 1e-8,
        }

        cur = np.asarray(self.doc.image, dtype=np.float32)
        self._img_shape = cur.shape
        self._src_is_mono = (cur.ndim == 2) or (cur.ndim == 3 and cur.shape[2] == 1)
        # Keep native shape in namespace — mono stays 2D, RGB stays 3D
        self.ns["img"] = PixelImage(cur.squeeze() if (cur.ndim == 3 and cur.shape[2] == 1) else cur)

        H, W = cur.shape[:2]
        C = 1 if cur.ndim == 2 else cur.shape[2]
        self.ns["H"], self.ns["W"], self.ns["C"] = int(H), int(W), int(C)
        self.ns["shape"] = (int(H), int(W), int(C))

        # Normalized coordinate grids (2-D, float32)
        xx = np.linspace(0.0, 1.0, W, dtype=np.float32)
        yy = np.linspace(0.0, 1.0, H, dtype=np.float32)
        X, Y = np.meshgrid(xx, yy)
        self.ns["X"] = X
        self.ns["Y"] = Y

        self.title_map = []
        self._map_open_views()

    def refresh_open_views(self):
        """Images were opened or closed: rebuild the one-variable-per-view entries."""
        for _raw, ident in self.title_map:
            self.ns.pop(ident, None)
        self.title_map = []
        self._map_open_views()

    def _map_open_views(self):
        # map: raw title → ident (existing)
        open_docs = []
        if hasattr(self.parent, "_subwindow_docs"):
            open_docs = list(self.parent._subwindow_docs())
        else:
            open_docs = [(getattr(self.doc, "display_name", lambda: "view")(), self.doc)]

        used = set(self.ns.keys())
        for raw_title, d in open_docs:
            ident = _sanitize_ident(raw_title or "view")
            base, i = ident, 2
            while ident in used:
                ident = f"{base}_{i}"; i += 1
            used.add(ident)
            arr = getattr(d, "image", None)
            if arr is None:
                continue
            self.ns[ident] = PixelImage(np.asarray(arr, dtype=np.float32))  # keep native 2D/3D
            self.title_map.append((str(raw_title), ident))

    # -------- expression rewriting: allow raw window titles in user code
    def _rewrite_names(self, expr: str) -> str:
        if not expr: return expr
        out = expr
        for raw, ident in self.title_map:
            # raw title
            pat = re.compile(rf'(?<![\w]){re.escape(raw)}(?![\w])')
            out = pat.sub(ident, out)
            # basename without extension
            base = os.path.splitext(raw)[0]
            if base and base != raw:
                pat2 = re.compile(rf'(?<![\w]){re.escape(base)}(?![\w])')
                out = pat2.sub(ident, out)
        return out

    # -------- functions
    # # === SASpro PixelMath cleanup v1 ===
    # Reducers return the smallest broadcastable representation:
    #   mono (H,W)  -> scalar float
    #   RGB (H,W,C) -> shape (1,1,C) ndarray
    # Downstream arithmetic broadcasts identically to the old
    # full-size tiled output, but a 4000x6000 RGB reducer result
    # drops from ~288 MB to 12 bytes.
    @staticmethod
    def _reduce_result(x, is_pix, v):
        # v is a Python float or a 1-D per-channel ndarray of shape (C,)
        if np.ndim(v) == 0:
            out = float(v)
        else:
            out = np.asarray(v, dtype=np.float32).reshape(1, 1, -1)
        # Wrapping a scalar in PixelImage would produce a 0-d PixelImage;
        # arithmetic works but callers that call .array expect an ndarray.
        # For mono results, return a plain float (broadcasts fine with
        # PixelImage via _coerce anyway).
        if is_pix and not np.isscalar(out):
            return PixelImage(out)
        return out

    def _med(self, x):
        a = x.array if isinstance(x, PixelImage) else np.asarray(x)
        if a.ndim == 2:
            v = np.median(a)
        else:
            # Per channel on a private contiguous copy: the same values as
            # np.median(a, axis=(0, 1)), which builds a transposed copy of the
            # frame first (2.0 s against 0.65 s on 22 MP RGB). Always a copy,
            # so the partition can never reorder the image itself.
            v = np.array([np.median(np.array(a[..., c], order="C", copy=True), overwrite_input=True)
                          for c in range(a.shape[2])])
        return self._reduce_result(x, isinstance(x, PixelImage), v)

    def _mean(self, x):
        a = x.array if isinstance(x, PixelImage) else np.asarray(x)
        v = np.mean(a) if a.ndim == 2 else np.mean(a, axis=(0, 1))
        return self._reduce_result(x, isinstance(x, PixelImage), v)

    def _min(self, x, y=None):
        """min(x) reduces; min(a, b) is element-wise (new)."""
        if y is not None:
            av = x.array if isinstance(x, PixelImage) else np.asarray(x, dtype=np.float32)
            bv = y.array if isinstance(y, PixelImage) else np.asarray(y, dtype=np.float32)
            av, bv = PixelImage._coerce(av, bv)
            out = np.minimum(av, bv)
            return PixelImage(out) if (isinstance(x, PixelImage) or isinstance(y, PixelImage)) else out
        a = x.array if isinstance(x, PixelImage) else np.asarray(x)
        v = np.min(a) if a.ndim == 2 else np.min(a, axis=(0, 1))
        return self._reduce_result(x, isinstance(x, PixelImage), v)

    def _max(self, x, y=None):
        """max(x) reduces; max(a, b) is element-wise (new)."""
        if y is not None:
            av = x.array if isinstance(x, PixelImage) else np.asarray(x, dtype=np.float32)
            bv = y.array if isinstance(y, PixelImage) else np.asarray(y, dtype=np.float32)
            av, bv = PixelImage._coerce(av, bv)
            out = np.maximum(av, bv)
            return PixelImage(out) if (isinstance(x, PixelImage) or isinstance(y, PixelImage)) else out
        a = x.array if isinstance(x, PixelImage) else np.asarray(x)
        v = np.max(a) if a.ndim == 2 else np.max(a, axis=(0, 1))
        return self._reduce_result(x, isinstance(x, PixelImage), v)

    def _minimum(self, a, b):
        """Explicit element-wise minimum."""
        return self._min(a, b)

    def _maximum(self, a, b):
        """Explicit element-wise maximum."""
        return self._max(a, b)

    def _std(self, x):
        a = x.array if isinstance(x, PixelImage) else np.asarray(x)
        v = np.std(a) if a.ndim == 2 else np.std(a, axis=(0, 1))
        return self._reduce_result(x, isinstance(x, PixelImage), v)

    def _mad(self, x):
        a = x.array if isinstance(x, PixelImage) else np.asarray(x)
        if a.ndim == 2:
            if _fast_mad is not None:
                v = float(_fast_mad(a))
            else:
                m = np.median(a); v = float(np.median(np.abs(a - m)))
        else:
            v = np.empty(a.shape[2], dtype=np.float32)
            for c in range(a.shape[2]):
                ch = a[..., c]
                if _fast_mad is not None:
                    v[c] = float(_fast_mad(ch))
                else:
                    m = np.median(ch); v[c] = float(np.median(np.abs(ch - m)))
        return self._reduce_result(x, isinstance(x, PixelImage), v)

    def _avg(self, *args):
        """avg(a, b, ...) — element-wise mean of any number of images or scalars."""
        if not args:
            raise ValueError("avg() requires at least one argument")
        arrays = []
        is_pix = any(isinstance(a, PixelImage) for a in args)
        for a in args:
            arr = a.array if isinstance(a, PixelImage) else np.asarray(a, dtype=np.float32)
            arrays.append(arr.astype(np.float32, copy=False))
        # Use numpy mean across a new leading axis for proper broadcasting
        try:
            stacked = np.stack(arrays, axis=0)
            result = stacked.mean(axis=0)
        except ValueError:
            # # === SASpro PixelMath cleanup v1 ===: coerce (H,W) to (H,W,1) when mixing mono and RGB
            max_ndim = max(a.ndim for a in arrays)
            if max_ndim == 3:
                arrays = [(a[..., None] if a.ndim == 2 else a) for a in arrays]
            result = arrays[0].astype(np.float32, copy=True)
            for a in arrays[1:]:
                result = result + a
            result = result / len(arrays)
        return PixelImage(result) if is_pix else result

    def _log(self, x):
        a = x.array if isinstance(x, PixelImage) else np.asarray(x)
        with np.errstate(divide='ignore', invalid='ignore'):
            y = np.log(np.clip(a, 1e-12, None))
        return PixelImage(y) if isinstance(x, PixelImage) else y

    # # === SASpro PixelMath cleanup v1 ===: additional log/hyperbolic helpers
    def _log10(self, x):
        a = x.array if isinstance(x, PixelImage) else np.asarray(x)
        with np.errstate(divide='ignore', invalid='ignore'):
            y = np.log10(np.clip(a, 1e-12, None))
        return PixelImage(y) if isinstance(x, PixelImage) else y

    def _log2(self, x):
        a = x.array if isinstance(x, PixelImage) else np.asarray(x)
        with np.errstate(divide='ignore', invalid='ignore'):
            y = np.log2(np.clip(a, 1e-12, None))
        return PixelImage(y) if isinstance(x, PixelImage) else y

    def _asinh(self, x):
        a = x.array if isinstance(x, PixelImage) else np.asarray(x, dtype=np.float32)
        y = np.arcsinh(a)
        return PixelImage(y) if isinstance(x, PixelImage) else y

    def _sinh(self, x):
        a = x.array if isinstance(x, PixelImage) else np.asarray(x, dtype=np.float32)
        y = np.sinh(a)
        return PixelImage(y) if isinstance(x, PixelImage) else y

    def _cosh(self, x):
        a = x.array if isinstance(x, PixelImage) else np.asarray(x, dtype=np.float32)
        y = np.cosh(a)
        return PixelImage(y) if isinstance(x, PixelImage) else y

    def _tanh(self, x):
        a = x.array if isinstance(x, PixelImage) else np.asarray(x, dtype=np.float32)
        y = np.tanh(a)
        return PixelImage(y) if isinstance(x, PixelImage) else y

    def _iff(self, cond, a, b):
        # # === SASpro PixelMath cleanup v1 ===: broadcast (H,W) condition/branches against (H,W,3)
        c = cond.array if isinstance(cond, PixelImage) else np.asarray(cond)
        av = a.array if isinstance(a, PixelImage) else np.asarray(a, dtype=np.float32)
        bv = b.array if isinstance(b, PixelImage) else np.asarray(b, dtype=np.float32)
        # If any of the three is 3-D, promote the others' trailing axis
        max_ndim = max(getattr(c, "ndim", 0), getattr(av, "ndim", 0), getattr(bv, "ndim", 0))
        if max_ndim == 3:
            if c.ndim == 2:  c = c[..., None]
            if av.ndim == 2: av = av[..., None]
            if bv.ndim == 2: bv = bv[..., None]
        r = np.where(c, av, bv)
        return PixelImage(r) if any(isinstance(z, PixelImage) for z in (cond, a, b)) else r

    def _mtf(self, x, m):
        a = x.array if isinstance(x, PixelImage) else np.asarray(x)
        with np.errstate(divide='ignore', invalid='ignore'):
            y = ((m - 1.0) * a) / (((2.0 * m - 1.0) * a) - m)
        y = np.nan_to_num(y, nan=0.0, posinf=1.0, neginf=0.0)
        return PixelImage(y) if isinstance(x, PixelImage) else y

    # ---- math helpers ----
    def _clamp(self, x, lo=0.0, hi=1.0):
        a = x.array if isinstance(x, PixelImage) else np.asarray(x, dtype=np.float32)
        y = np.clip(a, float(lo), float(hi))
        return PixelImage(y) if isinstance(x, PixelImage) else y

    def _rescale(self, x, a, b, lo=0.0, hi=1.0):
        # # === SASpro PixelMath cleanup v1 ===: fixed parameter shadowing bug.
        # Maps values in the source range [a..b] to the output range
        # [lo..hi]. Values outside [a..b] are extrapolated (no clip);
        # wrap in clamp() if you want hard limits.
        arr = np.asarray(x.array if isinstance(x, PixelImage) else x, dtype=np.float32)
        src_lo, src_hi = float(a), float(b)
        denom = max(src_hi - src_lo, 1e-12)
        y = (arr - src_lo) / denom
        y = y * (float(hi) - float(lo)) + float(lo)
        return PixelImage(y) if isinstance(x, PixelImage) else y

    def _gamma(self, x, g):
        a = x.array if isinstance(x, PixelImage) else np.asarray(x, dtype=np.float32)
        y = np.power(np.clip(a, 0.0, 1.0), float(g))
        return PixelImage(y) if isinstance(x, PixelImage) else y

    def _pow_safe(self, x, p):
        a = x.array if isinstance(x, PixelImage) else np.asarray(x, dtype=np.float32)
        y = np.power(np.clip(a, 1e-8, None), float(p))
        return PixelImage(y) if isinstance(x, PixelImage) else y

    def _absf(self, x):
        a = x.array if isinstance(x, PixelImage) else np.asarray(x, dtype=np.float32)
        y = np.abs(a)
        return PixelImage(y) if isinstance(x, PixelImage) else y

    def _expf(self, x):
        a = x.array if isinstance(x, PixelImage) else np.asarray(x, dtype=np.float32)
        y = np.exp(a)
        return PixelImage(y) if isinstance(x, PixelImage) else y

    def _sqrtf(self, x):
        a = x.array if isinstance(x, PixelImage) else np.asarray(x, dtype=np.float32)
        y = np.sqrt(np.clip(a, 0.0, None))
        return PixelImage(y) if isinstance(x, PixelImage) else y

    def _arcsin(self, x):
        a = x.array if isinstance(x, PixelImage) else np.asarray(x, dtype=np.float32)
        y = np.arcsin(np.clip(a, -1.0, 1.0))
        return PixelImage(y) if isinstance(x, PixelImage) else y


    def _sigmoid(self, x, k=10.0, mid=0.5):
        a = x.array if isinstance(x, PixelImage) else np.asarray(x, dtype=np.float32)
        y = 1.0 / (1.0 + np.exp(-float(k) * (a - float(mid))))
        return PixelImage(y) if isinstance(x, PixelImage) else y

    def _smoothstep(self, e0, e1, x):
        e0, e1 = float(e0), float(e1)
        a = x.array if isinstance(x, PixelImage) else np.asarray(x, dtype=np.float32)
        t = np.clip((a - e0) / max(e1 - e0, 1e-12), 0.0, 1.0)
        y = t * t * (3 - 2 * t)
        return PixelImage(y) if isinstance(x, PixelImage) else y

    def _lerp(self, a, b, t):
        av = a.array if isinstance(a, PixelImage) else np.asarray(a, dtype=np.float32)
        bv = b.array if isinstance(b, PixelImage) else np.asarray(b, dtype=np.float32)
        tv = t.array if isinstance(t, PixelImage) else np.asarray(t, dtype=np.float32)
        y = av * (1.0 - tv) + bv * tv
        return PixelImage(y) if any(isinstance(z, PixelImage) for z in (a, b, t)) else y

    # ---- stats/normalization ----
    def _percentile(self, x, p):
        a = x.array if isinstance(x, PixelImage) else np.asarray(x, dtype=np.float32)
        if a.ndim == 2:
            v = np.percentile(a, float(p))
            out = np.full_like(a, v)
        else:
            out = np.empty_like(a)
            for c in range(a.shape[2]):
                v = np.percentile(a[..., c], float(p))
                out[..., c] = v
        return PixelImage(out) if isinstance(x, PixelImage) else out

    def _normalize01(self, x):
        a = x.array if isinstance(x, PixelImage) else np.asarray(x, dtype=np.float32)
        if a.ndim == 2:
            lo, hi = float(a.min()), float(a.max())
            out = (a - lo) / max(hi - lo, 1e-12)
        else:
            out = np.empty_like(a)
            for c in range(a.shape[2]):
                ch = a[..., c]
                lo, hi = float(ch.min()), float(ch.max())
                out[..., c] = (ch - lo) / max(hi - lo, 1e-12)
        return PixelImage(np.clip(out, 0.0, 1.0)) if isinstance(x, PixelImage) else np.clip(out, 0.0, 1.0)

    def _zscore(self, x):
        a = x.array if isinstance(x, PixelImage) else np.asarray(x, dtype=np.float32)
        if a.ndim == 2:
            m, s = float(a.mean()), float(a.std())
            out = (a - m) / max(s, 1e-12)
        else:
            out = np.empty_like(a)
            for c in range(a.shape[2]):
                ch = a[..., c]
                m, s = float(ch.mean()), float(ch.std())
                out[..., c] = (ch - m) / max(s, 1e-12)
        return PixelImage(out) if isinstance(x, PixelImage) else out

    # ---- channels & color ----
    def _ch(self, x, i):
        # # === SASpro PixelMath cleanup v1 ===: preserve PixelImage wrapping
        a = x.array if isinstance(x, PixelImage) else np.asarray(x, dtype=np.float32)
        if a.ndim != 3: raise ValueError("ch(x,i) expects RGB image")
        y = a[..., int(i)]
        return PixelImage(y) if isinstance(x, PixelImage) else y

    def _luma(self, x):
        # # === SASpro PixelMath cleanup v1 ===: preserve PixelImage wrapping
        a = x.array if isinstance(x, PixelImage) else np.asarray(x, dtype=np.float32)
        if a.ndim == 2:
            y = a
        else:
            y = 0.2126*a[...,0] + 0.7152*a[...,1] + 0.0722*a[...,2]
        return PixelImage(y) if isinstance(x, PixelImage) else y

    def _compose(self, r, g, b):
        R = r.array if isinstance(r, PixelImage) else np.asarray(r, dtype=np.float32)
        G = g.array if isinstance(g, PixelImage) else np.asarray(g, dtype=np.float32)
        B = b.array if isinstance(b, PixelImage) else np.asarray(b, dtype=np.float32)
        if R.ndim != 2 or G.ndim != 2 or B.ndim != 2:
            raise ValueError("compose(r,g,b) expects three 2-D planes")
        return np.stack([R, G, B], axis=2)

    # === SASpro PixelMath lumarecom v1 ===
    def _lumarecom(self, rgb, L, clip=True):
        """Rec.709 luminance recombination.

        Rescale each RGB channel so the output's Rec.709 luminance
        equals L, preserving R/G and B/G ratios (hue).  Equivalent
        to `rgb * (L / (luma(rgb) + EPS))` per-channel, but with
        input-shape handling and optional highlight clipping baked
        in.

        Parameters
        ----------
        rgb : image
            RGB (or RGBA) image whose colours to preserve.  Mono
            input is accepted and broadcast to 3 channels.
        L : image
            New luminance to graft in.  Mono (2-D) is expected;
            RGB (3-D) is folded to luma via Rec.709 weights first.
        clip : bool, default True
            If True, clip the output to [0, 1].  Multiplicative
            LRGB can push bright pixels above 1; disable if you
            want to keep the excess for further processing.

        Returns
        -------
        ndarray, float32, shape (H, W, 3) or (H, W, 4) if alpha
            was present.
        """
        A = rgb.array if isinstance(rgb, PixelImage) else np.asarray(rgb, dtype=np.float32)
        Ln = L.array if isinstance(L, PixelImage) else np.asarray(L, dtype=np.float32)
        A = A.astype(np.float32, copy=False)
        Ln = Ln.astype(np.float32, copy=False)

        # Broadcast mono rgb up to 3 channels
        if A.ndim == 2:
            A = np.stack([A, A, A], axis=-1)
        elif A.ndim == 3 and A.shape[2] == 1:
            A = np.repeat(A, 3, axis=2)
        elif A.ndim != 3 or A.shape[2] not in (3, 4):
            raise ValueError(
                "lumarecom: first arg must be a mono or RGB(A) image, "
                f"got shape {A.shape}"
            )

        # If someone hands us RGB as the luminance, fold to Rec.709 luma
        if Ln.ndim == 3 and Ln.shape[2] >= 3:
            Ln = 0.2126 * Ln[..., 0] + 0.7152 * Ln[..., 1] + 0.0722 * Ln[..., 2]
        elif Ln.ndim == 3 and Ln.shape[2] == 1:
            Ln = Ln[..., 0]
        elif Ln.ndim != 2:
            raise ValueError(
                "lumarecom: second arg (L) must be mono or RGB, "
                f"got shape {Ln.shape}"
            )

        # Split alpha out so it rides through untouched
        has_alpha = (A.shape[2] == 4)
        RGB = A[..., :3]
        alpha = A[..., 3:4] if has_alpha else None

        if RGB.shape[:2] != Ln.shape[:2]:
            raise ValueError(
                "lumarecom: rgb and L must be the same H x W, got "
                f"{RGB.shape[:2]} vs {Ln.shape[:2]}"
            )

        # Rec.709 luma of the current RGB, with EPS floor so pixels
        # near black don't produce NaN/Inf in the ratio.
        Y = 0.2126 * RGB[..., 0] + 0.7152 * RGB[..., 1] + 0.0722 * RGB[..., 2]
        scale = Ln / (Y + 1e-6)

        out = RGB * scale[..., None]
        if bool(clip):
            np.clip(out, 0.0, 1.0, out=out)

        if has_alpha:
            out = np.concatenate([out, alpha], axis=2)
        return out.astype(np.float32, copy=False)

    # ---- mask helpers exposed to the user ----
    def _mask_fn(self):
        ref = _as_rgb(np.asarray(self.doc.image, dtype=np.float32))
        m = _mask_for_ref(self.doc, ref)
        if m is None:
            m = np.zeros(ref.shape[:2], dtype=np.float32)
        if m.ndim == 3:
            m = m[...,0]
        return m

    def _apply_mask_fn(self, base, out, m):
        basev = base.array if isinstance(base, PixelImage) else np.asarray(base, dtype=np.float32)
        outv  = out.array  if isinstance(out,  PixelImage)  else np.asarray(out,  dtype=np.float32)
        mv    = m.array    if isinstance(m,    PixelImage)  else np.asarray(m,    dtype=np.float32)
        return _blend_masked(basev, outv, mv)  # _blend_masked now handles 2-D or 3-D


    # ---- tiny filters (cv2 optional) ----
    def _apply_per_channel(self, a, fn):
        if a.ndim == 2:
            return fn(a)
        out = np.empty_like(a)
        for c in range(a.shape[2]):
            out[..., c] = fn(a[..., c])
        return out

    def _boxblur(self, x, k=3):
        a = x.array if isinstance(x, PixelImage) else np.asarray(x, dtype=np.float32)
        try:
            import cv2
            k = int(max(1, k))
            y = self._apply_per_channel(a, lambda ch: cv2.blur(ch, (k, k)))
        except Exception:
            # naive fallback
            from math import floor
            k = int(max(1, k))
            r = k//2
            y = a.copy()
            # very simple and slow fallback; okay as last resort
            for i in range(a.shape[0]):
                i0, i1 = max(0, i-r), min(a.shape[0], i+r+1)
                for j in range(a.shape[1]):
                    j0, j1 = max(0, j-r), min(a.shape[1], j+r+1)
                    y[i, j] = a[i0:i1, j0:j1].mean(axis=(0,1))
        return PixelImage(y) if isinstance(x, PixelImage) else y

    def _gauss(self, x, sigma=1.0):
        a = x.array if isinstance(x, PixelImage) else np.asarray(x, dtype=np.float32)
        try:
            import cv2
            s = float(sigma)
            k = int(max(1, 2*int(3*s)+1))
            y = self._apply_per_channel(a, lambda ch: cv2.GaussianBlur(ch, (k, k), s))
        except Exception:
            # approximate with box blur passes
            y = self._boxblur(a, k=max(1, int(2*sigma)+1))
            y = y.array if isinstance(y, PixelImage) else y
            y = self._boxblur(PixelImage(y), k=max(1, int(2*sigma)+1))
            y = y.array if isinstance(y, PixelImage) else y
        return PixelImage(y) if isinstance(x, PixelImage) else y

    def _median(self, x, k=3):
        a = x.array if isinstance(x, PixelImage) else np.asarray(x, dtype=np.float32)
        try:
            import cv2
            k = int(max(1, k)) | 1  # must be odd
            y = self._apply_per_channel(a, lambda ch: cv2.medianBlur(ch, k))
        except Exception:
            # crude fallback: percentile in local box
            y = self._boxblur(a, k=k)  # not truly median, but better than nothing
            y = y.array if isinstance(y, PixelImage) else y
        return PixelImage(y) if isinstance(x, PixelImage) else y

    def _unsharp(self, x, sigma=1.5, amount=1.0):
        a = x.array if isinstance(x, PixelImage) else np.asarray(x, dtype=np.float32)
        blur = self._gauss(PixelImage(a), sigma)
        blur = blur.array if isinstance(blur, PixelImage) else blur
        y = np.clip(a + float(amount) * (a - blur), 0.0, 1.0)
        return PixelImage(y) if isinstance(x, PixelImage) else y


    # -------- core eval
    def _eval_multiline(self, expr: str):
        lines = [ln for ln in (expr or "").splitlines() if ln.strip()]
        if not lines:
            return 0
        scope = dict(self.ns)
        for ln in lines[:-1]:
            exec(ln, {"__builtins__": None}, scope)
        return eval(lines[-1], {"__builtins__": None}, scope)

    def eval_single(self, expr: str) -> np.ndarray:
        global _pixel_math_warnings
        _pixel_math_warnings.clear()
        expr = self._rewrite_names(expr)
        r = self._eval_multiline(expr)
        if isinstance(r, PixelImage):
            r = r.array

        src = np.asarray(self.doc.image, dtype=np.float32)
        is_mono = getattr(self, '_src_is_mono', False)
        H, W = src.shape[:2]

        if np.isscalar(r):
            if is_mono:
                r = np.full((H, W), float(r), dtype=np.float32)
            else:
                r = np.full((H, W, 3), float(r), dtype=np.float32)
        else:
            r = np.asarray(r, dtype=np.float32)

        if is_mono:
            # Collapse to 2D if result came back as 3ch with identical channels
            if r.ndim == 3 and r.shape[2] == 3:
                # Check if all channels are identical (mono result in RGB clothing)
                if np.allclose(r[..., 0], r[..., 1], atol=1e-6) and \
                np.allclose(r[..., 0], r[..., 2], atol=1e-6):
                    r = r[..., 0]
                # else: user explicitly composed RGB from mono — respect that, return RGB
            elif r.ndim == 3 and r.shape[2] == 1:
                r = r[..., 0]
            # r is now 2D for pure mono result

            # Apply mask if present
            m = _get_doc_active_mask_2d(self.doc, H, W)
            if m is not None:
                src2d = src.squeeze() if src.ndim == 3 else src
                if r.ndim == 2:
                    r = src2d * (1.0 - m) + r * m
                else:
                    # User returned RGB from mono source — blend per channel
                    src_rgb = _as_rgb(src)
                    r_rgb = _as_rgb(r)
                    r = _blend_masked(src_rgb, r_rgb, m[..., None])
            return r.astype(np.float32, copy=False)

        else:
            # RGB source — original behavior
            # # === SASpro PixelMath cleanup v1 ===: broadcast under-shaped results (e.g. from
            # top-level `min(img)`) up to full image size so the output
            # image isn't silently truncated to (1,1,C).
            ref = _as_rgb(src)
            r = _as_rgb(r.astype(np.float32, copy=False))
            if r.shape != ref.shape:
                try:
                    r = np.broadcast_to(r, ref.shape).astype(np.float32, copy=True)
                except ValueError:
                    pass  # let downstream give a clearer error if truly incompatible
            m = _mask_for_ref(self.doc, ref)
            if m is not None:
                r = _blend_masked(ref, r, m)
            return r

    def eval_rgb(self, er, eg, eb, default_channels=(0,1,2)) -> np.ndarray:
        global _pixel_math_warnings
        _pixel_math_warnings.clear()
        er, eg, eb = self._rewrite_names(er), self._rewrite_names(eg), self._rewrite_names(eb)
        ref = _as_rgb(np.asarray(self.doc.image, dtype=np.float32))
        H, W, _ = ref.shape

        def one(e, ci: int):
            if not e:
                return 0
            v = self._eval_multiline(e)
            if isinstance(v, PixelImage):
                v = v.array

            # Scalars become (H,W) plane later, so handle that below
            if np.isscalar(v):
                return np.full((H, W), float(v), dtype=np.float32)

            v = np.asarray(v, dtype=np.float32)

            # NEW: if user returned a color (HxWx3) in per-channel slot, assume the tab's channel
            if v.ndim == 3:
                if v.shape[2] == 1:
                    v = v[..., 0]
                else:
                    # auto-pick requested channel
                    v = v[..., int(ci)]

            # At this point expect 2-D plane
            if v.ndim != 2:
                raise ValueError("Per-channel mode expects a 2-D result (or an RGB where the tab's channel can be taken).")
            # # === SASpro PixelMath cleanup v1 ===: broadcast under-shaped 2-D results
            # (e.g. from a top-level reducer) to (H, W).
            if v.shape != (H, W):
                try:
                    v = np.broadcast_to(v, (H, W)).astype(np.float32, copy=True)
                except ValueError:
                    raise ValueError(
                        f"Per-channel result shape {v.shape} is not broadcast-compatible "
                        f"with the target image size ({H}, {W})."
                    )
            return v

        R = one(er, default_channels[0])
        G = one(eg, default_channels[1])
        B = one(eb, default_channels[2])
        out = np.stack([R, G, B], axis=2)

        m = _mask_for_ref(self.doc, ref)
        if m is not None:
            out = _blend_masked(ref, out, m)
        return out

class _PreviewView(QGraphicsView):
    """QGraphicsView with left-drag panning and mouse wheel zoom."""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)  # click & drag to pan
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self._zoom = 1.0
        self._min_zoom = 0.05
        self._max_zoom = 20.0

    def wheelEvent(self, ev):
        # Use the view’s existing zoom step for bare wheel and Primary-wheel.
        if is_image_zoom_wheel(ev):
            angle = ev.angleDelta().y()
            step = 1.25 if angle > 0 else 1/1.25
            self._zoom = abs(self.transform().m11())
            new_zoom = max(
                min(self._min_zoom, self._zoom / 1.25),
                min(self._zoom * step, max(self._zoom, self._max_zoom)))
            step = new_zoom / self._zoom  # clamp-aware step
            self._zoom = new_zoom
            self.scale(step, step)
            ev.accept()
        else:
            super().wheelEvent(ev)

    # helpers to keep external controls in sync
    def zoom_reset(self):
        self.resetTransform()
        self._zoom = 1.0

    def zoom_by(self, factor: float):
        self._zoom = abs(self.transform().m11())
        new_zoom = max(
            min(self._min_zoom, self._zoom / 1.25),
            min(self._zoom * float(factor), max(self._zoom, self._max_zoom)))
        factor = new_zoom / self._zoom
        self._zoom = new_zoom
        self.scale(factor, factor)


# =============================================================================
# Dialog
# =============================================================================
class PixelMathDialogPro(QDialog):
    """
    Pixel Math with view-name variables.
      • img → active view
      • one variable per OPEN VIEW using the window title (sanitized).
      • Output: Overwrite active OR Create new view
    """
    def __init__(self, parent, doc, icon: QIcon | None = None):
        super().__init__(parent)
        self.setWindowTitle(self.tr("Pixel Math"))
        self.setWindowFlag(Qt.WindowType.Window, True)
        import platform
        if platform.system() == "Darwin":
            self.setWindowFlag(Qt.WindowType.Tool, True)  
        self.setWindowModality(Qt.WindowModality.NonModal)
        self.setModal(False)
        if icon:
            try:
                self.setWindowIcon(icon)
            except Exception:
                pass

        self.doc = doc
        self.ev = _Evaluator(parent, doc)

        self._load_autostretch_prefs()

        # ──────────────────────────────────────────────────────────────────────────
        # Root split layout: controls (left, scrollable) | preview (right, flexible)
        # ──────────────────────────────────────────────────────────────────────────
        root = QHBoxLayout(self)

        # Left column (controls)
        left_scroll = QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_panel = QWidget()
        left_col = QVBoxLayout(left_panel)
        left_col.setContentsMargins(0, 0, 0, 0)
        left_col.setSpacing(8)
        left_scroll.setWidget(left_panel)

        # Right column (preview)
        right_panel = QWidget()
        right_col = QVBoxLayout(right_panel)
        right_col.setContentsMargins(0, 0, 0, 0)
        right_col.setSpacing(8)

        # Put them into a splitter so user can drag the boundary
        splitter = QSplitter(Qt.Orientation.Horizontal, self)
        splitter.setChildrenCollapsible(False)
        splitter.addWidget(left_scroll)
        splitter.addWidget(right_panel)
        splitter.setStretchFactor(0, 0)   # left: fixed-ish
        splitter.setStretchFactor(1, 1)   # right: grows

        # Give the left side a reasonable minimum so it doesn't disappear
        left_scroll.setMinimumWidth(260)

        root.addWidget(splitter)
        self._splitter = splitter  # optional, if you ever want to tweak later


        # ──────────────────────────────────────────────────────────────────────────
        # Variables mapping (raw title → identifier)
        # ──────────────────────────────────────────────────────────────────────────
        vars_grp = QGroupBox(self.tr("Variables"))
        vars_layout = QVBoxLayout(vars_grp)

        self.vars_list = QListWidget()
        self.vars_list.setSelectionMode(QListWidget.SelectionMode.SingleSelection)
        self.vars_list.setAlternatingRowColors(True)
        self.vars_list.setTextElideMode(Qt.TextElideMode.ElideRight)

        def _shorten_title(raw_title: str, ident: str, max_chars: int = 48) -> tuple[str, str]:
            """
            Return (display_text, full_text).
            display_text is shortened so the left panel doesn't explode.
            full_text is put into the tooltip.
            """
            base = str(raw_title)
            if len(base) > max_chars:
                head = max_chars // 2 - 1
                tail = max_chars - head - 1
                base = base[:head] + "…" + base[-tail:]
            disp = f"{base} → {ident}"
            full = f"{raw_title} → {ident}"
            return disp, full


        # First item = active view
        active_item = QListWidgetItem(self.tr("img (active)"))
        active_item.setData(Qt.ItemDataRole.UserRole, "img")   # ← stash the real name
        active_item.setToolTip(self.tr("img (active)"))
        self.vars_list.addItem(active_item)

        # Other open views
        self._shorten_title = _shorten_title
        self._add_view_var_items()

        # Comfortable height; scroll appears as needed
        self.vars_list.setMinimumHeight(120)
        self.vars_list.setMaximumHeight(180)
        self.vars_list.setToolTip(self.tr(
            "Open images you can use in an expression. img is the image that was active when Pixel Math "
            "opened; another image is the name after the arrow. Double-click a row to insert it."))

        hint = QLabel(self.tr(
            "In an expression, type img for the active image, or the name after → for another open "
            "image. Double-click a row to insert it at the cursor."))
        hint.setWordWrap(True)
        hint.setStyleSheet("color: gray; font-size: 11px;")

        vars_layout.addWidget(self.vars_list)
        vars_layout.addWidget(hint)

        def _insert_ident_into_current_editor(item: QListWidgetItem):
            ident = item.data(Qt.ItemDataRole.UserRole) or item.text().split("→", 1)[-1].strip()
            ed = self.ed_single if self.rb_single.isChecked() else (
                self.ed_r if self.tabs.currentIndex()==0 else self.ed_g if self.tabs.currentIndex()==1 else self.ed_b
            )
            ed.setFocus()
            ed.insertPlainText(str(ident))

        self._on_var_dblclick = _insert_ident_into_current_editor
        try:
            self.vars_list.itemDoubleClicked.connect(self._on_var_dblclick, Qt.ConnectionType.UniqueConnection)
        except TypeError:
            # Already connected; ignore
            pass

        # Images opened or closed while this window is up join or leave the
        # list (on the next tick, once the main window has its subwindow).
        # Disconnected in _drop_doc_hooks when the dialog ends.
        self._vars_timer = QTimer(self)
        self._vars_timer.setSingleShot(True)
        self._vars_timer.setInterval(0)
        self._vars_timer.timeout.connect(self._refresh_view_vars)
        self._doc_hooks = None
        dm = getattr(parent, "docman", None) or getattr(parent, "doc_manager", None)
        if dm is not None and hasattr(dm, "documentAdded") and hasattr(dm, "documentRemoved"):
            try:
                dm.documentAdded.connect(self._schedule_vars_refresh)
                dm.documentRemoved.connect(self._schedule_vars_refresh)
                self._doc_hooks = dm
                self.finished.connect(self._drop_doc_hooks)
            except Exception:
                self._doc_hooks = None

        left_col.addWidget(vars_grp)

        # ──────────────────────────────────────────────────────────────────────────
        # Output group
        # ──────────────────────────────────────────────────────────────────────────
        out_grp = QGroupBox(self.tr("Output"))
        out_row = QHBoxLayout(out_grp)
        self.rb_out_overwrite = QRadioButton(self.tr("Overwrite active")); self.rb_out_overwrite.setChecked(True)
        self.rb_out_new       = QRadioButton(self.tr("Create new view"))
        self.rb_out_overwrite.setToolTip(self.tr(
            "Write the result into img, the image that was active when Pixel Math opened."))
        self.rb_out_new.setToolTip(self.tr(
            "Open the result as a new image window; img is left unchanged."))
        out_row.addWidget(self.rb_out_overwrite)
        out_row.addWidget(self.rb_out_new)
        out_row.addStretch(1)
        left_col.addWidget(out_grp)

        # ──────────────────────────────────────────────────────────────────────────
        # Mode (single expression vs per-channel)
        # ──────────────────────────────────────────────────────────────────────────
        mode_row = QHBoxLayout()
        self.rb_single = QRadioButton(self.tr("Single Expression")); self.rb_single.setChecked(True)
        self.rb_sep    = QRadioButton(self.tr("Separate (R / G / B)"))
        self.rb_single.setToolTip(self.tr("One expression for the whole image, all channels at once."))
        self.rb_sep.setToolTip(self.tr(
            "A separate expression for each of the red, green and blue channels, in the tabs below."))
        mode_row.addWidget(self.rb_single)
        mode_row.addWidget(self.rb_sep)
        mode_row.addStretch(1)
        left_col.addLayout(mode_row)

        self.mode_group = QButtonGroup(self)
        self.mode_group.setExclusive(True)
        self.mode_group.addButton(self.rb_single)
        self.mode_group.addButton(self.rb_sep)

        # Editors
        self.ed_single = QPlainTextEdit()
        self.ed_single.setPlaceholderText(self.tr("e.g. (img + otherView) / 2"))
        expr_tip = self.tr(
            "Type an expression: img and the names in Variables, numbers, + - * / ^ and the functions in "
            "Glossary. Over several lines, assign variables (A = med(img)); the last line is the result.")
        self.ed_single.setToolTip(expr_tip)
        left_col.addWidget(self.ed_single)

        self.tabs = QTabWidget(); self.tabs.setVisible(False)
        self.ed_r, self.ed_g, self.ed_b = QPlainTextEdit(), QPlainTextEdit(), QPlainTextEdit()
        for ed, name in ((self.ed_r, self.tr("Red")), (self.ed_g, self.tr("Green")), (self.ed_b, self.tr("Blue"))):
            ed.setToolTip(expr_tip)
            w = QWidget(); lay = QVBoxLayout(w); lay.addWidget(ed); self.tabs.addTab(w, name)
        left_col.addWidget(self.tabs)

        self.rb_single.toggled.connect(lambda on: self._mode(on))

        glossary_btn = QPushButton(self.tr("Glossary…"))
        glossary_btn.setToolTip(self.tr(
            "List the functions with a short description. Double-click one to insert it at the cursor."))
        glossary_btn.clicked.connect(self._open_glossary)
        left_col.addWidget(glossary_btn)

        # ──────────────────────────────────────────────────────────────────────────
        # Preview (right side)
        # ──────────────────────────────────────────────────────────────────────────
        preview_grp = QGroupBox(self.tr("Preview"))
        pv_lay = QVBoxLayout(preview_grp)

        # Toolbar
        tb = QHBoxLayout()
        self.btn_preview  = QPushButton(self.tr("Preview"))
        self.btn_preview.setToolTip(self.tr("Compute Pixel Math and show the result here without committing."))

        # NEW: Auto-stretch toggle with a dropdown menu
        self.btn_autostretch = QToolButton()
        self.btn_autostretch.setText(self.tr("Auto-stretch"))
        self.btn_autostretch.setCheckable(True)
        self.btn_autostretch.setChecked(self._as_enabled)
        self.btn_autostretch.setPopupMode(QToolButton.ToolButtonPopupMode.MenuButtonPopup)
        self.btn_autostretch.setToolTip(self.tr(
            "Stretch the preview only, so a linear result is visible; OK still writes the unstretched "
            "result. Click the arrow for target median and black-point options."))

        as_menu = QMenu(self)
        act_toggle = as_menu.addAction(self.tr("Enable Auto-stretch"))
        act_toggle.setCheckable(True); act_toggle.setChecked(self._as_enabled)
        as_menu.addSeparator()

        # Target presets
        tgt_menu = as_menu.addMenu(self.tr("Target median"))
        self._tgt_group = QActionGroup(self); self._tgt_group.setExclusive(True)
        for label, val in ((self.tr("0.18 (soft)"), 0.18), (self.tr("0.25 (default)"), 0.25), (self.tr("0.35 (brighter)"), 0.35)):
            a = tgt_menu.addAction(label)
            a.setData(val)   # the label is translated; _refresh_target_checks reads this
            a.setCheckable(True)
            a.setChecked(abs(self._as_target - val) < 1e-6)
            self._tgt_group.addAction(a)
            a.triggered.connect(lambda _=False, v=val: self._set_as_target(v))

        # Sigma presets
        sig_menu = as_menu.addMenu(self.tr("Black-point sigma"))
        self._sig_group = QActionGroup(self); self._sig_group.setExclusive(True)
        for label, val in ((self.tr("σ=2.5"), 2.5), (self.tr("σ=3 (default)"), 3.0), (self.tr("σ=4 (deeper black)"), 4.0)):
            a = sig_menu.addAction(label)
            a.setData(val)   # the label is translated; _refresh_sigma_checks reads this
            a.setCheckable(True)
            a.setChecked(abs(self._as_sigma - val) < 1e-6)
            self._sig_group.addAction(a)
            a.triggered.connect(lambda _=False, v=val: self._set_as_sigma(v))

        # Linked channels
        act_linked = as_menu.addAction(self.tr("Linked channels (use luminance)"))
        act_linked.setCheckable(True); act_linked.setChecked(self._as_linked)
        as_menu.addSeparator()

        # Output precision
        act_16 = as_menu.addAction(self.tr("Use 16-bit stats"))
        act_16.setCheckable(True); act_16.setChecked(self._as_16bit)

        self.btn_autostretch.setMenu(as_menu)

        # Keep toggle and menu in sync
        def _apply_menu_state():
            self._as_enabled = self.btn_autostretch.isChecked()
            act_toggle.setChecked(self._as_enabled)
            self._save_autostretch_prefs()
            self._rerun_preview_if_any()

        self.btn_autostretch.toggled.connect(_apply_menu_state)

        act_toggle.toggled.connect(lambda on: (self.btn_autostretch.setChecked(on),
                                            self._save_autostretch_prefs(),
                                            self._rerun_preview_if_any()))

        act_linked.toggled.connect(lambda on: (setattr(self, "_as_linked", on),
                                            self._save_autostretch_prefs(),
                                            self._rerun_preview_if_any()))

        act_16.toggled.connect(   lambda on: (setattr(self, "_as_16bit",  on),
                                            self._save_autostretch_prefs(),
                                            self._rerun_preview_if_any()))

        # tiny helpers for radio menus
        def _refresh_target_checks():
            for a in self._tgt_group.actions():
                v = float(a.data())  # 0.18 / 0.25 / 0.35 (set at creation; the text is translated)
                a.setChecked(abs(self._as_target - v) < 1e-6)

        def _refresh_sigma_checks():
            for a in self._sig_group.actions():
                v = float(a.data())  # 2.5 / 3.0 / 4.0 (set at creation; the text is translated)
                a.setChecked(abs(self._as_sigma - v) < 1e-6)

        # API used by the actions above
        def _set_target(v: float):
            self._as_target = float(v)
            self._save_autostretch_prefs()
            _refresh_target_checks()
            self._rerun_preview_if_any()

        def _set_sigma(v: float):
            self._as_sigma = float(v)
            self._save_autostretch_prefs()
            _refresh_sigma_checks()
            self._rerun_preview_if_any()

        self._set_as_target = _set_target
        self._set_as_sigma  = _set_sigma

        # existing zoom buttons

        tb.addWidget(self.btn_preview)
        tb.addWidget(self.btn_autostretch)          # ← NEW
        tb.addSpacing(12)
        zoom_position = tb, tb.count()
        tb.addStretch(1)
        pv_lay.addLayout(tb)

        # Graphics view
        self.preview_view = _PreviewView()  # <-- was QGraphicsView()
        self.preview_view.setRenderHints(self.preview_view.renderHints())
        self.preview_view.setToolTip(self.tr("Left-drag to pan; Ctrl + mouse wheel zooms."))
        self.preview_scene = QGraphicsScene(self.preview_view)
        self.preview_view.setScene(self.preview_scene)
        self._preview_item: QGraphicsPixmapItem | None = None
        self._preview_zoom = 1.0  # keep if you like; the view tracks its own zoom too
        pv_lay.addWidget(self.preview_view, 1)

        right_col.addWidget(preview_grp, 1)

        # Wire up preview actions
        self.btn_preview.clicked.connect(self._do_preview)

        # ──────────────────────────────────────────────────────────────────────────
        # Examples (insertable templates)
        # ──────────────────────────────────────────────────────────────────────────
        ex_row = QHBoxLayout()
        ex_tip = self.tr("Pick an example to load it into the expression box. It replaces what is there.")
        lbl_examples = QLabel(self.tr("Examples:"))
        lbl_examples.setToolTip(ex_tip)
        ex_row.addWidget(lbl_examples)
        self.cb_examples = QComboBox()
        self.cb_examples.setToolTip(ex_tip)
        self.cb_examples.addItem(self.tr("Insert example…"))
        for title, kind, payload in self._examples_list():
            self.cb_examples.addItem(title, (kind, payload))
        self.cb_examples.currentIndexChanged.connect(self._apply_example_from_combo)
        ex_row.addWidget(self.cb_examples, 1)
        left_col.addLayout(ex_row)

        # ──────────────────────────────────────────────────────────────────────────
        # Favorites
        # ──────────────────────────────────────────────────────────────────────────
        fav_row = QHBoxLayout()
        self.cb_fav = QComboBox(); self.cb_fav.addItem(self.tr("Select a favorite expression"))
        self._load_favorites()
        self.cb_fav.currentTextChanged.connect(self._pick_favorite)

        b_save = QPushButton(self.tr("Save as Favorite"))
        b_del  = QPushButton(self.tr("Delete Favorite"))
        self.cb_fav.setToolTip(self.tr(
            "Your saved expressions. Pick one to load it into the editor; right-click to delete it."))
        b_save.setToolTip(self.tr("Add the current expression to the favorites list."))
        b_del.setToolTip(self.tr("Remove the favorite selected at left from the list."))

        b_save.clicked.connect(self._save_favorite)
        b_del.clicked.connect(self._delete_favorite)

        fav_row.addWidget(self.cb_fav, 1)
        fav_row.addWidget(b_save)
        fav_row.addWidget(b_del)
        left_col.addLayout(fav_row)

        def _fav_context_menu(point):
            if self.cb_fav.currentIndex() <= 0:
                return
            menu = QMenu(self)
            act_del = menu.addAction(self.tr("Delete this favorite"))
            act = menu.exec(self.cb_fav.mapToGlobal(point))
            if act == act_del:
                self._delete_favorite()

        self.cb_fav.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.cb_fav.customContextMenuRequested.connect(_fav_context_menu)

        # ──────────────────────────────────────────────────────────────────────────
        # Buttons + Help (left)
        # ──────────────────────────────────────────────────────────────────────────
        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, parent=self)
        btns.accepted.connect(self._apply)
        btns.rejected.connect(self.reject)
        self.btn_reset = make_reset_button(self)
        btns.addButton(self.btn_reset, QDialogButtonBox.ButtonRole.ActionRole)   # OK | Reset | Cancel
        self.btn_reset.clicked.connect(self._reset_to_factory)
        b_help = btns.addButton(self.tr("Help"), QDialogButtonBox.ButtonRole.HelpRole)
        b_help.setToolTip(self.tr("Quick reference: operators, variables and functions."))
        b_help.clicked.connect(self._help)
        
        btn_row = QHBoxLayout()
        btn_row.setContentsMargins(0, 0, 0, 0)
        btn_row.addWidget(btns, 1)
        left_col.addLayout(btn_row)

        # Grip + help: their own row at the bottom of the controls column
        from setiastro.saspro.shortcuts import ShortcutGrip
        self.btn_doc_help = make_help_button("pixel_math", self)
        grip_row = QHBoxLayout()
        grip_row.setContentsMargins(0, 0, 0, 0)
        grip_row.addWidget(ShortcutGrip("pixel_math", self))
        grip_row.addStretch(1)
        grip_row.addWidget(self.btn_doc_help)
        left_col.addLayout(grip_row)

        # Output group selection model
        self.out_group = QButtonGroup(self)
        self.out_group.setExclusive(True)
        self.out_group.addButton(self.rb_out_overwrite)
        self.out_group.addButton(self.rb_out_new)

        # Initialize editor visibility
        QTimer.singleShot(0, lambda: self._mode(self.rb_single.isChecked()))

        # A little wider to favor the preview
        self.resize(940, 700)
        QTimer.singleShot(0, lambda: self._splitter.setSizes([320, max(620, self.width() - 320)]))

        self.zoom_bar = PreviewZoomBar.insert(
            self,
            self.preview_view.viewport(),
            position=zoom_position,
            actual=self._zoom_reset_1_1,
            zoom_out=lambda: self._zoom_by(1 / 1.25),
            zoom_in=lambda: self._zoom_by(1.25),
            fit=self._fit_to_view,
            scale=lambda: abs(self.preview_view.transform().m11()),
        )
        # Reset covers Output and expression Mode. Left alone: the typed
        # expressions (user input), favourites, the example picker and the
        # preview auto-stretch.
        self._factory = snapshot_controls(
            self, exclude=(self.btn_autostretch, self.cb_examples, self.cb_fav))

    def _reset_to_factory(self):
        restore_controls(self._factory)

    # ─────────────── View variables follow open images ───────────────
    def _add_view_var_items(self):
        """One row per other open view, after the img (active) row."""
        for raw, ident in self.ev.title_map:
            disp, full = self._shorten_title(raw, ident)
            it = QListWidgetItem(disp)
            it.setData(Qt.ItemDataRole.UserRole, ident)   # ← stash the ident
            it.setToolTip(full)
            self.vars_list.addItem(it)

    def _schedule_vars_refresh(self, *_):
        self._vars_timer.start()

    def _refresh_view_vars(self):
        if getattr(self.doc, "image", None) is None:
            return          # img itself was closed: Pixel Math has nothing to run on
        self.ev.refresh_open_views()
        while self.vars_list.count() > 1:          # row 0 is img (active)
            self.vars_list.takeItem(1)
        self._add_view_var_items()

    def _drop_doc_hooks(self, *_):
        dm, self._doc_hooks = self._doc_hooks, None
        if dm is None:
            return
        self._vars_timer.stop()
        for sig in (dm.documentAdded, dm.documentRemoved):
            try:
                sig.disconnect(self._schedule_vars_refresh)
            except Exception:
                pass

    # ─────────────── Auto-stretch prefs ───────────────
    def _as_settings(self):
        p = self.parent()
        return getattr(p, "settings", None)

    def _load_autostretch_prefs(self):
        s = self._as_settings()
        self._as_enabled = False
        self._as_linked  = True
        self._as_target  = 0.25
        self._as_sigma   = 3.0
        self._as_16bit   = True
        if s:
            self._as_enabled = s.value("pixelmath/preview_autostretch", False, type=bool)
            self._as_linked  = s.value("pixelmath/preview_as_linked",  True,  type=bool)
            self._as_target  = s.value("pixelmath/preview_as_target",  0.25,  type=float)
            self._as_sigma   = s.value("pixelmath/preview_as_sigma",   3.0,   type=float)
            self._as_16bit   = s.value("pixelmath/preview_as_16bit",   True,  type=bool)

    def _save_autostretch_prefs(self):
        s = self._as_settings()
        if not s: return
        s.setValue("pixelmath/preview_autostretch", self._as_enabled)
        s.setValue("pixelmath/preview_as_linked",   self._as_linked)
        s.setValue("pixelmath/preview_as_target",   float(self._as_target))
        s.setValue("pixelmath/preview_as_sigma",    float(self._as_sigma))
        s.setValue("pixelmath/preview_as_16bit",    self._as_16bit)

    def _rerun_preview_if_any(self):
        # If we already showed something, recompute so user sees the change immediately
        if self._preview_item is not None:
            QTimer.singleShot(0, self._do_preview)


    # ---------- Preview helpers ------------------------------------------------
    def _expression_missing(self) -> bool:
        """No expression typed yet: point at the editor and return True. (An
        empty expression evaluates to 0, a black image.)"""
        if self.rb_single.isChecked():
            if self.ed_single.toPlainText().strip():
                return False
            ed = self.ed_single
        else:
            eds = (self.ed_r, self.ed_g, self.ed_b)
            if any(e.toPlainText().strip() for e in eds):
                return False
            ed = self.ed_r
        point_at(ed, self.tr(
            "Type an expression here first, for example img * 1.2. Use img for the active image, or "
            "double-click a row in Variables to insert another open image."))
        return True

    def _do_preview(self):
        if self._expression_missing():
            return
        QApplication.setOverrideCursor(QCursor(Qt.CursorShape.WaitCursor))
        try:
            if self.rb_single.isChecked():
                out = self.ev.eval_single(self.ed_single.toPlainText().strip())
            else:
                out = self.ev.eval_rgb(
                    self.ed_r.toPlainText().strip(),
                    self.ed_g.toPlainText().strip(),
                    self.ed_b.toPlainText().strip(),
                    default_channels=(0, 1, 2)
                )
            out = np.clip(out, 0.0, 1.0).astype(np.float32, copy=False)

            if getattr(self, "_as_enabled", False):
                out = autostretch(
                    out,
                    target_median=float(getattr(self, "_as_target", 0.25)),
                    linked=bool(getattr(self, "_as_linked", True)),
                    sigma=float(getattr(self, "_as_sigma", 3.0)),
                    use_24bit=bool(getattr(self, "_as_24bit", True)),
                )

            self._set_preview_image(out)
            if self._preview_item is not None and abs(self._preview_zoom - 1.0) < 1e-6:
                self._fit_to_view()

            if _pixel_math_warnings:
                QMessageBox.warning(
                    self,
                    self.tr("Pixel Math — Notice"),
                    "\n".join(_pixel_math_warnings)
                )

        except Exception as e:
            msg = str(e)
            if "name '" in msg and "' is not defined" in msg:
                msg += self.tr("\n\nTip: use the identifier listed in Variables.")
            QMessageBox.critical(self, self.tr("Pixel Math Preview"), self.tr("Failed:\n{0}").format(msg))
        finally:
            QApplication.restoreOverrideCursor()

    def _set_preview_image(self, img: np.ndarray):
        """Render numpy float image into the preview scene, preserving zoom/pan."""
        qim = _float_to_qimage_rgb8(img)
        pm  = QPixmap.fromImage(qim)

        # --- capture current view state (before we clear/replace) ---
        view = self.preview_view
        old_transform = QTransform(view.transform())
        old_zoom = getattr(view, "_zoom", 1.0)

        old_center_norm = None
        if self._preview_item is not None:
            # current center in scene coords → normalize to old image size
            center_scene = view.mapToScene(view.viewport().rect().center())
            old_pix = self._preview_item.pixmap()
            ow, oh = float(old_pix.width()), float(old_pix.height())
            if ow > 0 and oh > 0:
                old_center_norm = QPointF(center_scene.x() / ow, center_scene.y() / oh)

        # --- replace scene content ---
        self.preview_scene.clear()
        self._preview_item = self.preview_scene.addPixmap(pm)
        self.preview_scene.setSceneRect(self._preview_item.boundingRect())

        # --- restore transform and center ---
        # (don’t call zoom_reset / fit here—respect user’s current view)
        view.setTransform(old_transform)
        view._zoom = float(old_zoom)
        self._preview_zoom = float(old_zoom)

        if old_center_norm is not None:
            nw, nh = float(pm.width()), float(pm.height())
            new_center = QPointF(old_center_norm.x() * nw, old_center_norm.y() * nh)
            view.centerOn(new_center)

        self.preview_view.viewport().update()    

    def _zoom_by(self, factor: float):
        if self._preview_item is None:
            return
        self.preview_view.zoom_by(float(factor))
        # mirror into our logical tracker (optional)
        self._preview_zoom = self.preview_view._zoom

    def _zoom_reset_1_1(self):
        if self._preview_item is None:
            return
        self.preview_view.zoom_reset()
        self._preview_zoom = 1.0

    def _fit_to_view(self):
        if self._preview_item is None:
            return
        # Fit the item, then record logical zoom as 1.0 (we treat "fit" as baseline)
        self.preview_view.fitInView(self._preview_item, Qt.AspectRatioMode.KeepAspectRatio)
        self.preview_view._zoom = 1.0
        self._preview_zoom = 1.0

    # ---------- examples -------------------------------------------------------
    def _examples_list(self):
        a = "img"
        others = [ident for (_, ident) in self.ev.title_map if ident != a]
        b = others[0] if others else a
        c = others[1] if len(others) > 1 else a

        return [
            # --- existing basics ---
            (self.tr("Average two views"), "single", f"({a} + {b}) / 2"),
            (self.tr("Difference (A - B)"), "single", f"{a} - {b}"),
            (self.tr("Invert active"), "single", f"~{a}"),
            (self.tr("Subtract median (bias remove)"), "single", f"{a} - med({a})"),
            (self.tr("Zero-center by mean"), "single", f"{a} - mean({a})"),
            (self.tr("Min + Max combine"), "single", f"min({a}) + max({a})"),
            (self.tr("Log transform"), "single", f"log({a} + 1e-6)"),
            (self.tr("Midtones transform m=0.25"), "single", f"mtf({a}, 0.25)"),
            (self.tr("If darker than median → 0 else 1"), "single", f"iff({a} < med({a}), 0, 1)"),

            (self.tr("Per-channel: swap R↔B"), "rgb", (f"{a}[2]", f"{a}[1]", f"{a}[0]")),
            (self.tr("Per-channel: avg A & B"), "rgb", (f"({a}[0]+{b}[0])/2", f"({a}[1]+{b}[1])/2", f"({a}[2]+{b}[2])/2")),
            (self.tr("Per-channel: build RGB from A,B,C"), "rgb", (f"{a}[0]", f"{b}[1]", f"{c}[2]")),

            # --- new, single-expression tone/normalization ---
            (self.tr("Normalize to 0–1 (per-channel)"), "single", f"normalize01({a})"),
            (self.tr("Sigmoid contrast (k=12, mid=0.4)"), "single", f"sigmoid({a}, k=12, mid=0.4)"),
            (self.tr("Gamma 0.6 (brighten midtones)"), "single", f"gamma({a}, 0.6)"),
            (self.tr("Percentile stretch 0.5–99.5%"), "single",
            f"lo = percentile({a}, 0.5)\nhi = percentile({a}, 99.5)\nclamp(({a} - lo) / (hi - lo), 0, 1)"),

            # --- blending & masking ---
            (self.tr("Blend A→B by horizontal gradient X"), "single", f"t = X\nlerp({a}, {b}, t)"),
            (self.tr("Apply active mask to blend A→B"), "single", f"m = mask()\napply_mask({a}, {b}, m)"),

            # --- sharpening with mask (multiline) ---
            (self.tr("Masked unsharp (luma-based)"), "single",
            f"base = {a}\nsh = unsharp({a}, sigma=1.2, amount=0.8)\n"
            f"m = smoothstep(0.10, 0.60, luma({a}))\napply_mask(base, sh, m)"),

            # --- view matching / calibration ---
            (self.tr("Match medians of A to B"), "single", f"{a} * (med({b}) / med({a}))"),
            # # === SASpro PixelMath cleanup v1 ===
            (self.tr("Safe divide (guard against zero)"), "single", f"{a} / maximum({b}, 1e-6)"),

            # --- small filters ---
            (self.tr("Gaussian blur σ=2"), "single", f"gauss({a}, sigma=2.0)"),
            (self.tr("Median filter k=3"), "single", f"median({a}, k=3)"),

            # --- per-channel examples using new helpers ---
            (self.tr("Per-channel: luma to all channels"), "rgb", (f"luma({a})", f"luma({a})", f"luma({a})")),
            (self.tr("Per-channel: A’s R, B’s G, C’s B (normed)"), "rgb",
            (f"normalize01({a}[0])", f"normalize01({b}[1])", f"normalize01({c}[2])")),

            # # === SASpro PixelMath lumarecom v1 ===
            (self.tr("LRGB recombine (Rec.709): rgb + L → coloured L"), "single",
                f"lumarecom({a}, {b})"),
        ]

    def _function_glossary(self):
        # name -> (signature / template, short description)
        return {
            "clamp": ("clamp(x, lo=0, hi=1)", self.tr("Limit values to [lo..hi].")),
            "rescale": ("rescale(x, a, b, lo=0, hi=1)", self.tr("Map range [a..b] to [lo..hi] (extrapolates outside).")),
            "gamma": ("gamma(x, g)", self.tr("Apply gamma curve.")),
            "pow_safe": ("pow_safe(x, p)", self.tr("Power with EPS floor.")),
            "abs / absf": ("abs(x)", self.tr("Absolute value.")),
            "exp / expf": ("exp(x)", self.tr("Exponential.")),
            "sqrt / sqrtf": ("sqrt(x)", self.tr("Square root (clamped to ≥0).")),
            "min": ("min(x)  or  min(a, b)", self.tr("1-arg: reduce to scalar/per-channel. 2-arg: element-wise minimum.")),
            "max": ("max(x)  or  max(a, b)", self.tr("1-arg: reduce to scalar/per-channel. 2-arg: element-wise maximum.")),
            "minimum": ("minimum(a, b)", self.tr("Element-wise minimum (explicit name).")),
            "maximum": ("maximum(a, b)", self.tr("Element-wise maximum (explicit name).")),
            "log10": ("log10(x)", self.tr("Base-10 log with EPS floor.")),
            "log / ln": ("log(x)", self.tr("Natural log (base e), with EPS floor. Use log10 or log2 for other bases.")),
            "log2": ("log2(x)", self.tr("Base-2 log with EPS floor.")),
            "asinh": ("asinh(x)", self.tr("Inverse hyperbolic sine. Useful for astro stretches.")),
            "sinh / cosh / tanh": ("tanh(x)", self.tr("Hyperbolic functions.")),
            "arcsin": ("arcsin(x)", self.tr("Inverse sine (radians), input clipped to [-1,1].")),
            "sigmoid": ("sigmoid(x, k=10, mid=0.5)", self.tr("S-shaped tone curve.")),
            "smoothstep": ("smoothstep(e0, e1, x)", self.tr("Cubic smooth ramp.")),
            "lerp/mix": ("lerp(a, b, t)", self.tr("Linear blend.")),
            "percentile": ("percentile(x, p)", self.tr("Per-channel percentile image.")),
            "normalize01": ("normalize01(x)", self.tr("Per-channel [0..1] normalization.")),
            "zscore": ("zscore(x)", self.tr("Per-channel (x-mean)/std.")),
            "ch": ("ch(x, i)", self.tr("Extract channel i (0/1/2) as 2-D.")),
            "luma": ("luma(x)", self.tr("Rec.709 luminance as 2-D.")),
            "compose": ("compose(R, G, B)", self.tr("Stack three planes to RGB.")),
            "lumarecom": ("lumarecom(rgb, L, clip=True)",
                self.tr("Rec.709 LRGB recombination: rescale rgb so its luma equals L. Preserves hue.")),
            "mask": ("m = mask()", self.tr("Active mask (2-D, [0..1]).")),
            "apply_mask": ("apply_mask(base, out, m)", self.tr("Blend by mask.")),
            "boxblur": ("boxblur(x, k=3)", self.tr("Box blur (cv2 if available).")),
            "gauss": ("gauss(x, sigma=1.0)", self.tr("Gaussian blur.")),
            "median": ("median(x, k=3)", self.tr("Median filter (cv2 if avail).")),
            "unsharp": ("unsharp(x, sigma=1.5, amount=1.0)", self.tr("Unsharp mask.")),
            "mtf": ("mtf(x, m)", self.tr("Midtones transfer (existing).")),
            "iff": ("iff(cond, a, b)  /  iif(cond, a, b)", self.tr("Conditional (either spelling works).")),
            "variables": ("A = expr", self.tr("Assign intermediate variables across lines; the final line is returned and must be an expression (e.g. B / A), not an assignment.")),
            "X / Y": ("X, Y", self.tr("Normalized coordinates in [0..1].")),
            "H/W/C": ("H, W, C, shape", self.tr("Image dimensions.")),
        }

    def _open_glossary(self):
        dlg = QDialog(self)
        dlg.setWindowTitle(self.tr("Pixel Math Glossary"))
        lay = QVBoxLayout(dlg)

        info = QLabel(self.tr("Double-click to insert a template at the cursor."))
        info.setStyleSheet("color: gray;")
        lay.addWidget(info)

        from PyQt6.QtWidgets import QLineEdit, QListWidget, QListWidgetItem, QHBoxLayout, QPushButton
        search = QLineEdit()
        search.setPlaceholderText(self.tr("Search…"))
        lay.addWidget(search)

        lst = QListWidget()
        lst.setMinimumHeight(220)
        lay.addWidget(lst, 1)

        # fill
        gl = self._function_glossary()
        def _refill():
            q = search.text().strip().lower()
            lst.clear()
            for name, (sig, desc) in gl.items():
                if not q or q in name.lower() or q in sig.lower() or q in desc.lower():
                    item = QListWidgetItem(f"{sig} — {desc}")
                    item.setData(Qt.ItemDataRole.UserRole, sig)
                    lst.addItem(item)
        _refill()

        def _insert_current():
            item = lst.currentItem()
            if not item: return
            sig = item.data(Qt.ItemDataRole.UserRole) or ""
            ed = self.ed_single if self.rb_single.isChecked() else (self.ed_r if self.tabs.currentIndex()==0 else self.ed_g if self.tabs.currentIndex()==1 else self.ed_b)
            ed.insertPlainText(sig)

        lst.itemDoubleClicked.connect(lambda *_: (_insert_current(), None))
        search.textChanged.connect(lambda *_: _refill())

        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        insert_btn = QPushButton(self.tr("Insert"))
        btns.addButton(insert_btn, QDialogButtonBox.ButtonRole.ApplyRole)
        insert_btn.clicked.connect(_insert_current)
        btns.rejected.connect(dlg.reject)
        lay.addWidget(btns)

        dlg.resize(620, 400)
        dlg.exec()


    def _delete_favorite(self):
        text = self.cb_fav.currentText()
        if text == self.tr("Select a favorite expression"):
            return
        # Remove from in-memory list
        try:
            idx_in_list = self._favs.index(text)
        except ValueError:
            return

        self._favs.pop(idx_in_list)

        # Rebuild combo to keep indices clean
        self.cb_fav.blockSignals(True)
        self.cb_fav.clear()
        self.cb_fav.addItem(self.tr("Select a favorite expression"))
        for f in self._favs:
            self.cb_fav.addItem(f)
        self.cb_fav.setCurrentIndex(0)
        self.cb_fav.blockSignals(False)

        # Persist
        s = self._settings()
        if s:
            s.setValue("pixelmath_favorites", json.dumps(self._favs))


    def _apply_example_from_combo(self, idx: int):
        if idx <= 0:  # "Insert example…"
            return
        kind, payload = self.cb_examples.currentData()
        # Switch mode first, then inject text on the next event loop tick to avoid any race with toggled()
        if kind == "single":
            self.rb_single.setChecked(True)
            def set_text():
                self._mode(True)
                self.ed_single.setPlainText(str(payload))
            QTimer.singleShot(0, set_text)
        else:
            self.rb_sep.setChecked(True)
            def set_text_rgb():
                self._mode(False)
                r, g, b = payload
                self.ed_r.setPlainText(r)
                self.ed_g.setPlainText(g)
                self.ed_b.setPlainText(b)
            QTimer.singleShot(0, set_text_rgb)
        # reset the combo back to the prompt so it can be used repeatedly
        QTimer.singleShot(0, lambda: self.cb_examples.setCurrentIndex(0))

    # ---------- favorites ------------------------------------------------------
    def _settings(self):
        p = self.parent(); return getattr(p, "settings", None)

    def _load_favorites(self):
        self._favs = []
        s = self._settings()
        if s:
            raw = s.value("pixelmath_favorites", "", type=str) or ""
            try: self._favs = json.loads(raw) if raw else []
            except Exception: self._favs = []
        for f in self._favs: self.cb_fav.addItem(f)

    def _save_favorite(self):
        if self.rb_single.isChecked():
            expr = self.ed_single.toPlainText().strip()
        else:
            expr = f"[R]{self.ed_r.toPlainText().strip()} | [G]{self.ed_g.toPlainText().strip()} | [B]{self.ed_b.toPlainText().strip()}"
        if not expr or expr in self._favs: return
        self._favs.append(expr); self.cb_fav.addItem(expr)
        s = self._settings()
        if s: s.setValue("pixelmath_favorites", json.dumps(self._favs))

    def _pick_favorite(self, text):
        if text == self.tr("Select a favorite expression"): return
        if "[R]" in text or "[G]" in text or "[B]" in text:
            self.rb_sep.setChecked(True); self._mode(False)
            parts = {}
            for p in [t.strip() for t in text.split("|") if t.strip()]:
                parts[p[:3]] = p[3:].strip()
            self.ed_r.setPlainText(parts.get("[R]", "")); self.ed_g.setPlainText(parts.get("[G]", "")); self.ed_b.setPlainText(parts.get("[B]", ""))
        else:
            self.rb_single.setChecked(True); self._mode(True)
            self.ed_single.setPlainText(text)

    # =============================================================================
    # New-view delivery helper (used by PixelMathDialogPro)
    # =============================================================================

    @staticmethod
    def _deliver_new_view(parent, src_doc, img: np.ndarray, step_name: str = "Pixel Math"):
        dm = getattr(parent, "doc_manager", None)
        if dm is None:
            if hasattr(src_doc, "set_image"):
                src_doc.set_image(img, step_name=step_name)
            else:
                src_doc.image = img
            return src_doc

        base = src_doc.display_name() if callable(getattr(src_doc, "display_name", None)) else getattr(src_doc, "display_name", "Untitled")
        base = base if isinstance(base, str) and base else "Untitled"
        new_title = f"{base} — {step_name}"

        meta = dict(getattr(src_doc, "metadata", {}) or {})
        meta["step_name"] = step_name

        new_doc = dm.open_array(np.asarray(img, dtype=np.float32), metadata=meta, title=new_title)
        if hasattr(parent, "_spawn_subwindow_for"):
            parent._spawn_subwindow_for(new_doc)
        return new_doc


    # ---------- UI helpers -----------------------------------------------------
    def _mode(self, single_on: bool):
        self.ed_single.setVisible(single_on)
        self.tabs.setVisible(not single_on)

    def _help(self):
        gl = self._function_glossary()
        lines = [
            self.tr("Operators: +  -  *  /   ^(power)   ~(invert)"),
            self.tr("Comparisons: <, ==   (use inside iff)"),
            "",
            self.tr("Variables:"),
            self.tr("  • img (active) and one per open view (by window title, auto-mapped)."),
            self.tr("  • Coordinates: X, Y in [0..1]."),
            self.tr("  • Sizes: H, W, C, shape."),
            "",
            self.tr("Per-channel indexing: view[0], view[1], view[2]."),
            self.tr("Multiline & variables:"),
            self.tr("  • Assign intermediate variables across lines, e.g.:"),
            "      A = med(img)",
            "      B = avg(img, other)",
            "      B / A",
            self.tr("  • The last line is the returned result and must be an\n"
                    "    expression (e.g. B / A), not an assignment (C = B / A)."),
            self.tr("Output: Overwrite active or Create new view."),
            "",
            self.tr("Functions:")
        ]
        # Pretty column-ish dump
        for name, (sig, desc) in gl.items():
            lines.append(f"  {sig}\n    {desc}")
        QMessageBox.information(self, self.tr("Pixel Math Help"), "\n".join(lines))

    # ---------- Apply ----------------------------------------------------------
    # ---------- Apply ----------------------------------------------------------
    def _apply(self):
        if self._expression_missing():
            return
        try:
            # Capture expressions first so we can store them for replay
            if self.rb_single.isChecked():
                mode   = "single"
                expr   = self.ed_single.toPlainText().strip()
                expr_r = ""
                expr_g = ""
                expr_b = ""
                out = self.ev.eval_single(expr)
            else:
                mode   = "rgb"
                expr   = ""
                expr_r = self.ed_r.toPlainText().strip()
                expr_g = self.ed_g.toPlainText().strip()
                expr_b = self.ed_b.toPlainText().strip()
                out = self.ev.eval_rgb(
                    expr_r,
                    expr_g,
                    expr_b,
                    default_channels=(0, 1, 2)
                )

            out_eval = out
            out = np.clip(out, 0.0, 1.0).astype(np.float32, copy=False)

            if _pixel_math_warnings:
                QMessageBox.warning(
                    self,
                    self.tr("Pixel Math — Notice"),
                    "\n".join(_pixel_math_warnings)
                )
            # Output route
            if self.rb_out_new.isChecked():
                self._deliver_new_view(self.parent(), self.doc, out, "Pixel Math")
            else:
                if hasattr(self.doc, "set_image"):
                    self.doc.set_image(out, step_name="Pixel Math")
                else:
                    self.doc.image = out
            _describe_pixel_math(self.ev, mode, expr, expr_r, expr_g, expr_b, out_eval, self.doc)

            # ── Register as last_headless_command for replay ──────────
            try:
                main = self.parent()
                if main is not None:
                    preset = {
                        "mode": mode,
                        "expr": expr,
                        "expr_r": expr_r,
                        "expr_g": expr_g,
                        "expr_b": expr_b,
                    }
                    payload = {
                        "command_id": "pixel_math",
                        "preset": dict(preset),
                    }
                    setattr(main, "_last_headless_command", payload)

                    # optional log
                    try:
                        if hasattr(main, "_log"):
                            if mode == "single" and expr:
                                desc = expr
                            else:
                                desc = f"R:{expr_r} G:{expr_g} B:{expr_b}"
                            main._log(f"[Replay] Registered Pixel Math as last action → {desc}")
                    except Exception:
                        pass
            except Exception:
                # don't break apply if replay wiring fails
                pass
            # ───────────────────────────────────────────────────────────

            self.accept()
        except Exception as e:
            msg = str(e)
            if "name '" in msg and "' is not defined" in msg:
                msg += self.tr("\n\nTip: use the identifier shown beside Variables (e.g. 'andromeda_png'), "
                               "or just type the raw title; it will be auto-mapped.")
            QMessageBox.critical(self, self.tr("Pixel Math"), self.tr("Failed:\n{0}").format(msg))
