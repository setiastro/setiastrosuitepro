#saspro/texture_clarity.py
from __future__ import annotations
import numpy as np

from PyQt6.QtCore import Qt, QThread, pyqtSignal, QTimer, QPointF, QEvent, QSettings, QCoreApplication
from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QLabel, QSlider, QHBoxLayout,
    QPushButton, QMessageBox, QCheckBox, QScrollArea, QWidget, QGroupBox
)
from PyQt6.QtGui import QPixmap, QImage

try:
    import cv2
except Exception:
    cv2 = None

from setiastro.saspro.widgets.image_utils import (
    to_float01 as _to_float01,
    extract_mask_from_document as _active_mask_array_from_doc,
    run_row_blocks as _run_row_blocks,
)

from setiastro.saspro.help_support import make_help_button
from setiastro.saspro.thread_keeper import start_owned_thread, thread_running


def _tr(text: str) -> str:
    return QCoreApplication.translate("TextureClarity", text)

# ─── image helpers ────────────────────────────────────────────────────────────

def _as_qimage_rgb8(float01: np.ndarray) -> QImage:
    f = np.asarray(float01, dtype=np.float32)
    if f.ndim == 2:
        f = np.stack([f] * 3, axis=-1)
    elif f.ndim == 3 and f.shape[2] == 1:
        f = np.repeat(f, 3, axis=2)
    buf8 = np.ascontiguousarray(np.clip(f, 0.0, 1.0) * 255.0, dtype=np.uint8)
    h, w, _ = buf8.shape
    return QImage(buf8.tobytes(), w, h, w * 3, QImage.Format.Format_RGB888).copy()


# ─── processing core ──────────────────────────────────────────────────────────

def _midtone_mask(image: np.ndarray, strength: float = 1.0) -> np.ndarray:
    """
    strength=1.0  → classic midtone-only mask (peaks at 0.5, zero at 0 and 1)
    strength=0.0  → flat mask of ones (apply everywhere equally)
    """
    full = np.clip(1.0 - 4.0 * (image - 0.5) ** 2, 0.0, 1.0)
    return float(strength) * full + (1.0 - float(strength)) * np.ones_like(full)


def _apply_texture(image: np.ndarray, amount: float, radius: float) -> np.ndarray:
    """Difference-of-Gaussians band-pass sharpening."""
    if abs(amount) < 0.001 or cv2 is None:
        return image
    img = np.ascontiguousarray(np.nan_to_num(image), dtype=np.float32)
    s1, s2 = radius, radius * 2.0
    k1 = int(2 * round(3 * s1) + 1) | 1
    k2 = int(2 * round(3 * s2) + 1) | 1
    try:
        b1 = cv2.GaussianBlur(img, (k1, k1), s1)
        b2 = cv2.GaussianBlur(img, (k2, k2), s2)
    except Exception:
        return image
    return np.clip(img + (b1 - b2) * 2.0 * amount, 0.0, 1.0)


def _apply_unsharp(image: np.ndarray, amount: float, radius: float,
                   threshold: float = 0.0) -> np.ndarray:
    """Classic unsharp mask: img + amount * (img - gaussian(img)).

    threshold (in 0–1 units) suppresses sharpening of low-amplitude
    differences (noise) with a soft linear ramp from t to 2t.
    """
    if abs(amount) < 0.001 or cv2 is None:
        return image
    img = np.ascontiguousarray(np.nan_to_num(image), dtype=np.float32)
    try:
        blur = cv2.GaussianBlur(img, (0, 0), radius)
    except Exception:
        return image
    diff = img - blur
    if threshold > 0.0:
        w = np.clip((np.abs(diff) - threshold) / max(threshold, 1e-6), 0.0, 1.0)
        diff = diff * w
    return np.clip(img + amount * diff, 0.0, 1.0)


def _apply_clarity(image: np.ndarray, amount: float, radius: float,
                   mask_strength: float = 1.0) -> np.ndarray:
    """Bilateral-based local contrast with midtone mask."""
    if abs(amount) < 0.001 or cv2 is None:
        return image
    img = np.ascontiguousarray(np.nan_to_num(image), dtype=np.float32)
    sigma_space = radius * 10.0
    sigma_color = 0.1
    try:
        if sigma_space > 10.0:
            scale = max(0.1, min(5.0 / sigma_space, 1.0))
            h, w = img.shape[:2]
            small = cv2.resize(img, (int(w * scale), int(h * scale)),
                               interpolation=cv2.INTER_AREA)
            small_filt = cv2.bilateralFilter(small, d=9,
                                             sigmaColor=sigma_color,
                                             sigmaSpace=sigma_space * scale)
            base = cv2.resize(small_filt, (w, h), interpolation=cv2.INTER_LINEAR)
        else:
            base = cv2.bilateralFilter(img, d=9,
                                       sigmaColor=sigma_color,
                                       sigmaSpace=sigma_space)
    except Exception:
        try:
            base = cv2.GaussianBlur(img, (0, 0), sigma_space)
        except Exception:
            return image

    mask = _midtone_mask(img, mask_strength)
    return np.clip(img + amount * (img - base) * mask, 0.0, 1.0)


# Extra colour at full dehaze, as a fraction of each pixel's chroma.
_DEHAZE_SATURATION = 0.30


def _haze_floor(lum: np.ndarray) -> float:
    """The haze pedestal of a luminance (or mono) plane.

    Its 10th percentile, from about a million samples, with 0.0 (no data)
    left out. On a frame with sky that is the sky level; on one filled with
    nebula it is the faintest nebula, the veil a dehaze lowers.
    """
    h, w = lum.shape[:2]
    step = max(1, int(np.sqrt(h * w / 1_000_000)))
    s = lum[::step, ::step]
    s = s[np.isfinite(s) & (s > 0)]
    return float(np.percentile(s, 10)) if s.size else 0.0


def _dehaze_luminance(lum: np.ndarray, amount: float, info: dict | None = None) -> np.ndarray:
    """The dehaze tone curve on a luminance (or mono) plane.

    Haze is an additive veil, so the curve subtracts a pedestal
    ``h = amount * _haze_floor(lum)`` and stretches the rest back to 1: the
    background darkens and contrast above it rises. Instead of clipping at
    h it has a softplus toe a quarter of h wide, so pixels at or below the
    pedestal are compressed toward 0, never cut to it. 0 stays 0 and 1
    stays 1. Returns ``lum`` itself when there is nothing to do.
    info: optional dict; receives the haze floor and pedestal (Apply reports them).
    """
    amount = float(amount)
    if amount < 0.001:
        return lum
    floor = _haze_floor(lum)
    h = min(1.0, amount) * floor
    if info is not None:
        info["haze_floor"], info["pedestal"] = floor, h
    if not h > 1e-6:
        return lum
    w = 0.25 * h
    s0 = w * float(np.logaddexp(0.0, -h / w))           # curve value at 0
    s1 = w * float(np.logaddexp(0.0, (1.0 - h) / w))    # and at 1
    if info is not None:
        info["toe"] = (w, s0, s1)
    gain = np.float32(w / (s1 - s0))
    offset = np.float32(s0 / (s1 - s0))
    inv_w = np.float32(1.0 / w)
    pedestal = np.float32(h)
    src = np.ascontiguousarray(lum, dtype=np.float32)
    out = np.empty_like(src)

    def _rows(r0: int, r1: int):
        x = np.clip(src[r0:r1], 0.0, 1.0)
        u = (x - pedestal) * inv_w
        t = np.exp(-np.abs(u))
        np.log1p(t, out=t)
        t += np.maximum(u, 0.0)          # softplus(u), stable for any u
        t *= gain
        t -= offset
        np.clip(t, 0.0, 1.0, out=t)
        np.copyto(t, 0.0, where=x <= 0.0)
        out[r0:r1] = t

    _run_row_blocks(src.shape[0], _rows, block=max(1, (1 << 18) // max(1, src.shape[1])))
    return out


def _recolour_dehazed(src: np.ndarray, lum: np.ndarray, lum_out: np.ndarray,
                      amount: float) -> np.ndarray:
    """RGB for a dehazed luminance.

    The same luminance ratio as the rest of the tool, so hue is kept, plus
    ``_DEHAZE_SATURATION * amount`` more chroma around ``lum_out`` (haze
    greys colour too). The added chroma sums to zero in luminance, so the
    result's luminance is still ``lum_out`` until clipping. Row blocks on
    threads: this is three full-frame passes on a large colour image.
    """
    k = np.float32(_DEHAZE_SATURATION * min(1.0, float(amount)))
    one_k = np.float32(1.0) + k
    out = np.empty(src.shape[:2] + (3,), dtype=np.float32)

    def _rows(r0: int, r1: int):
        lo = lum_out[r0:r1]
        ratio = lo / (lum[r0:r1] + 1e-7)
        o = src[r0:r1, :, :3] * ratio[..., None]
        o *= one_k
        o -= k * lo[..., None]
        np.clip(o, 0.0, 1.0, out=o)
        out[r0:r1] = o

    _run_row_blocks(src.shape[0], _rows, block=max(1, (1 << 18) // max(1, 3 * src.shape[1])))
    return out


def _compute(image: np.ndarray, t_amt: float, t_rad: float,
             u_amt: float, u_rad: float, u_thr: float,
             c_amt: float, c_rad: float, mask_strength: float) -> np.ndarray:
    out = _apply_texture(image, t_amt, t_rad)
    out = _apply_unsharp(out, u_amt, u_rad, u_thr)
    out = _apply_clarity(out, c_amt, c_rad, mask_strength)
    return out


def _process(src_float: np.ndarray, params: dict, info: dict | None = None) -> np.ndarray:
    """Apply texture+clarity, handling mono and RGB correctly.
    info: optional dict for the dehaze numbers (see _dehaze_luminance)."""
    t_amt        = float(params.get("t_amt", 0.0))
    t_rad        = float(params.get("t_rad", 1.0))
    u_amt        = float(params.get("u_amt", 0.0))
    u_rad        = float(params.get("u_rad", 2.0))
    u_thr        = float(params.get("u_thr", 0.0))
    c_amt        = float(params.get("c_amt", 0.0))
    c_rad        = float(params.get("c_rad", 1.0))
    mask_str     = float(params.get("mask_str", 1.0))
    dh_amt       = float(params.get("dh_amt", 0.0))

    if src_float.ndim == 3 and src_float.shape[2] >= 3:
        R, G, B = src_float[..., 0], src_float[..., 1], src_float[..., 2]
        L = 0.2126 * R + 0.7152 * G + 0.0722 * B
        L_new = _compute(L, t_amt, t_rad, u_amt, u_rad, u_thr,
                         c_amt, c_rad, mask_str)
        # Dehaze last, on the whole image. Carried to RGB by the same
        # luminance ratio as everything else here, so hue is kept and no
        # weak channel is crushed into the toe on its own.
        L_out = _dehaze_luminance(L_new, dh_amt, info)
        if L_out is L_new:
            ratio = L_new / (L + 1e-7)
            out = np.clip(src_float[..., :3] * ratio[..., None], 0.0, 1.0)
        else:
            out = _recolour_dehazed(src_float, L, L_out, dh_amt)
    else:
        s = src_float.squeeze() if src_float.ndim == 3 else src_float
        out = _compute(s, t_amt, t_rad, u_amt, u_rad, u_thr,
                       c_amt, c_rad, mask_str)
        out = _dehaze_luminance(out, dh_amt, info)
        if src_float.ndim == 3:
            out = out[..., None]

    return out.astype(np.float32, copy=False)


def _blend_mask(out: np.ndarray, src: np.ndarray,
                mask01: np.ndarray | None) -> np.ndarray:
    if mask01 is None:
        return out
    h, w = out.shape[:2]
    m = mask01
    if m.shape != (h, w):
        if cv2 is not None:
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
        else:
            yi = np.linspace(0, m.shape[0] - 1, h).astype(np.int32)
            xi = np.linspace(0, m.shape[1] - 1, w).astype(np.int32)
            m = m[yi][:, xi]
    if out.ndim == 3 and m.ndim == 2:
        m = m[:, :, None]
    src_f = src
    if out.ndim != src_f.ndim:
        if out.ndim == 2 and src_f.ndim == 3:
            src_f = src_f.squeeze()
        elif out.ndim == 3 and src_f.ndim == 2:
            src_f = np.repeat(src_f[:, :, None], out.shape[2], axis=2)
    return np.clip(src_f * (1.0 - m) + out * m, 0.0, 1.0).astype(np.float32)


def _describe_texture_clarity(params: dict, is_rgb: bool, info: dict | None,
                              mask_name: str | None = None) -> None:
    """Process-console lines for one Apply (never called from a preview)."""
    try:
        from setiastro.saspro.process_console import detail
        p = {k: float(v) for k, v in params.items()}
        lines = [("on L = 0.2126 R + 0.7152 G + 0.0722 B, back to colour as RGB' = RGB × L'/L"
                  if is_rgb else "on the mono plane") + ";  stages in this order:"]
        if abs(p["t_amt"]) >= 0.001:
            r = p["t_rad"]
            k1 = int(2 * round(3 * r) + 1) | 1
            k2 = int(2 * round(3 * 2 * r) + 1) | 1
            lines.append(f"texture (DoG): x' = x + 2·{p['t_amt']:.2f}·(G_σ1(x) − G_σ2(x)),"
                         f"   σ1 = {r:.1f}, σ2 = {2 * r:.1f} px (kernels {k1}, {k2})")
        if abs(p["u_amt"]) >= 0.001:
            s = (f"unsharp: x' = x + {p['u_amt']:.2f}·w·(x − G_σ(x)),   σ = {p['u_rad']:.1f} px")
            if p["u_thr"] > 0.0:
                s += f",   w = clamp((|x − G_σ(x)| − {p['u_thr']:.3f}) / {p['u_thr']:.3f}, 0, 1)"
            else:
                s += ",   w = 1"
            lines.append(s)
        if abs(p["c_amt"]) >= 0.001:
            ss = p["c_rad"] * 10.0
            run = ""
            if ss > 10.0:
                sc = max(0.1, min(5.0 / ss, 1.0))
                run = f"; computed at {sc:.3f}× size"
            ms = p["mask_str"]
            lines.append(f"clarity: x' = x + {p['c_amt']:.2f}·(x − B(x))·M(x),   B = bilateral "
                         f"(d 9, σ_color 0.1, σ_space {ss:.1f} px{run})")
            lines.append(f"   M(x) = {ms:.2f}·clamp(1 − 4(x − 0.5)², 0, 1) + {1.0 - ms:.2f}   (midtone weight)")
        dh = p["dh_amt"]
        if dh >= 0.001:
            inf = info or {}
            floor, ped = inf.get("haze_floor"), inf.get("pedestal")
            if floor is not None and ped is not None and ped > 1e-6:
                w = inf.get("toe", (0.25 * ped,))[0]
                lines.append(f"dehaze: h = {min(1.0, dh):.2f} × P10(x > 0) = {min(1.0, dh):.2f} × {floor:.5f}"
                             f" = {ped:.5f};   x' = (w·softplus((x − h)/w) − s0) / (s1 − s0),  w = h/4 = {w:.5f}")
                if is_rgb:
                    k = 0.30 * min(1.0, dh)
                    lines.append(f"   colour: RGB' = {1.0 + k:.2f}·RGB·L'/L − {k:.2f}·L'   (+{100 * k:.0f} % chroma)")
            elif floor is not None:
                lines.append(f"dehaze: haze floor P10(x > 0) = {floor:.5f} → pedestal {ped:.2e}: nothing to remove")
        if len(lines) == 1:
            lines.append("all amounts are 0: the image is unchanged")
        if mask_name:
            lines.append(f"mask '{mask_name}': out = m·out + (1 − m)·x")
        detail(*lines)
    except Exception:
        pass


# ─── headless entry point ─────────────────────────────────────────────────────

def texture_clarity_headless(doc, texture_amount=0.0, texture_radius=1.0,
                             unsharp_amount=0.0, unsharp_radius=2.0,
                             unsharp_threshold=0.0,
                             clarity_amount=0.0, clarity_radius=1.0,
                             mask_strength=1.0, dehaze_amount=0.0):
    if doc is None or getattr(doc, "image", None) is None:
        return
    src = _to_float01(np.asarray(doc.image))
    if src is None:
        return
    params = dict(t_amt=texture_amount, t_rad=texture_radius,
                  u_amt=unsharp_amount, u_rad=unsharp_radius,
                  u_thr=unsharp_threshold,
                  c_amt=clarity_amount, c_rad=clarity_radius,
                  mask_str=mask_strength, dh_amt=dehaze_amount)
    info: dict = {}
    out = _process(src, params, info)
    mask01 = _active_mask_array_from_doc(doc)
    out = _blend_mask(out, src, mask01)
    doc.apply_edit(out, metadata={
        "step_name": "Texture and Clarity",
        "command_id": "texture_clarity",
        "preset": params,
        "texture_clarity": params,
    }, step_name="Texture and Clarity")
    try:
        mname = None
        if mask01 is not None:
            layer = (getattr(doc, "masks", {}) or {}).get(getattr(doc, "active_mask_id", None))
            mname = getattr(layer, "name", None) or "mask"
        _describe_texture_clarity(params, src.ndim == 3 and src.shape[2] >= 3, info, mname)
    except Exception:
        pass


# ─── worker ───────────────────────────────────────────────────────────────────

class TextureClarityWorker(QThread):
    # QImage of the result. Built here, not on the GUI thread, where the
    # full-frame 8-bit conversion took 0.3-0.6 s per preview.
    preview_ready = pyqtSignal(object)

    def __init__(self, image: np.ndarray, params: dict,
                 mask01: np.ndarray | None = None):
        super().__init__()
        self.image   = image
        self.params  = params
        self.mask01  = mask01
        self._cancel = False

    def cancel(self):
        self._cancel = True

    def run(self):
        src = _to_float01(self.image)
        if src is None or self._cancel:
            return
        out = _process(src, self.params)
        if self._cancel:
            return
        out = _blend_mask(out, src, self.mask01)
        if self._cancel:
            return
        qimg = _as_qimage_rgb8(out)
        if not self._cancel:
            self.preview_ready.emit(qimg)


# ─── dialog ───────────────────────────────────────────────────────────────────

class TextureClarityDialog(QDialog):
    def __init__(self, main, doc, parent=None, preset: dict | None = None):
        super().__init__(parent)
        self.main = main
        self.doc  = doc
        self.setWindowTitle(self.tr("Texture and Clarity"))
        self.setWindowFlag(Qt.WindowType.Window, True)
        import platform
        if platform.system() == "Darwin":
            self.setWindowFlag(Qt.WindowType.Tool, True)  
        self.setWindowModality(Qt.WindowModality.NonModal)
        self.setModal(False)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)

        # preview state
        self._pix_processed: QPixmap | None = None   # latest processed result
        self._pix_original:  QPixmap | None = None   # cached original
        self._showing_original = False
        self._zoom = 0.25
        self._panning = False
        self._pan_start = QPointF()
        self._did_initial_fit = False
        self._worker: TextureClarityWorker | None = None

        # active-document tracking
        self._connected_doc_change = False
        if hasattr(self.main, "currentDocumentChanged"):
            try:
                self.main.currentDocumentChanged.connect(self._on_active_doc_changed)
                self._connected_doc_change = True
            except Exception:
                pass

        # debounce timer
        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(150)
        self._preview_timer.timeout.connect(self._trigger_preview)

        self._build_ui()
        if preset:
            self._apply_preset_to_sliders(preset)
        self._cache_original()
        self._trigger_preview()

    # ── cache original ────────────────────────────────────────────────────────

    def _cache_original(self):
        if self.doc is None or getattr(self.doc, "image", None) is None:
            self._pix_original = None
            return
        src = _to_float01(np.asarray(self.doc.image))
        if src is not None:
            self._pix_original = QPixmap.fromImage(_as_qimage_rgb8(src))

    # ── UI ────────────────────────────────────────────────────────────────────

    def _build_ui(self):
        root = QHBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(8)

        # ── left: controls ────────────────────────────────────────────────────
        left_w = QWidget()
        left_w.setMinimumWidth(300)
        left_w.setMaximumWidth(340)
        left = QVBoxLayout(left_w)
        left.setSpacing(6)

        def _slider_row(label_text, lo, hi, init, scale, fmt):
            grp = QGroupBox(label_text)
            gl  = QVBoxLayout(grp)
            gl.setSpacing(2)
            lbl = QLabel(fmt(init / scale))
            sld = QSlider(Qt.Orientation.Horizontal)
            sld.setRange(lo, hi)
            sld.setValue(init)
            gl.addWidget(lbl)
            gl.addWidget(sld)
            return grp, sld, lbl, scale, fmt

        # Texture
        tex_grp = QGroupBox(self.tr("Texture"))
        tg = QVBoxLayout(tex_grp)
        self.lbl_t_amt = QLabel(self.tr("Amount: {0:.2f}").format(0.0))
        self.sl_t_amt  = QSlider(Qt.Orientation.Horizontal)
        self.sl_t_amt.setRange(-100, 100); self.sl_t_amt.setValue(0)
        self.lbl_t_rad = QLabel(self.tr("Radius: {0:.1f}").format(1.0))
        self.sl_t_rad  = QSlider(Qt.Orientation.Horizontal)
        # extended range: 0.1 → 10.0 (slider 1–100)
        self.sl_t_rad.setRange(1, 100); self.sl_t_rad.setValue(10)
        self.sl_t_amt.setToolTip(self.tr(
            "Boosts fine texture (right) or softens it (left): detail from about Radius to twice Radius "
            "in size. 0 = off; 0.3-0.6 is the usual range for enhancing."))
        self.sl_t_rad.setToolTip(self.tr(
            "Size of the texture Amount works on, in pixels (0.1-10). Small = single-pixel grain and "
            "fine filaments; large = broader features."))
        for w in (self.lbl_t_amt, self.sl_t_amt,
                  self.lbl_t_rad, self.sl_t_rad):
            tg.addWidget(w)
        left.addWidget(tex_grp)

        # Unsharp Mask
        usm_grp = QGroupBox(self.tr("Unsharp Mask"))
        ug = QVBoxLayout(usm_grp)
        self.lbl_u_amt = QLabel(self.tr("Amount: {0:.2f}").format(0.0))
        self.sl_u_amt  = QSlider(Qt.Orientation.Horizontal)
        self.sl_u_amt.setRange(0, 200); self.sl_u_amt.setValue(0)
        self.sl_u_amt.setToolTip(self.tr(
            "Sharpening strength (0-2). 0 = off; 0.5-1.0 is safe; above 1.5 rings around stars "
            "and bright edges."))
        self.lbl_u_rad = QLabel(self.tr("Radius: {0:.1f}").format(2.0))
        self.sl_u_rad  = QSlider(Qt.Orientation.Horizontal)
        self.sl_u_rad.setRange(1, 100); self.sl_u_rad.setValue(20)
        self.sl_u_rad.setToolTip(self.tr(
            "Blur radius of the mask (Gaussian sigma, 0.1-10 px). Small sharpens pixel-scale detail "
            "and noise; 2-4 px suits dust and filaments."))
        self.lbl_u_thr = QLabel(self.tr("Threshold: {0:.3f}").format(0.0))
        self.sl_u_thr  = QSlider(Qt.Orientation.Horizontal)
        self.sl_u_thr.setRange(0, 100); self.sl_u_thr.setValue(0)
        self.sl_u_thr.setToolTip(self.tr(
            "Differences smaller than this (on the 0-1 scale) are not sharpened, which protects "
            "background noise; sharpening fades in up to twice the value. Set it just above the "
            "noise, often 0.003-0.010."))
        for w in (self.lbl_u_amt, self.sl_u_amt,
                  self.lbl_u_rad, self.sl_u_rad,
                  self.lbl_u_thr, self.sl_u_thr):
            ug.addWidget(w)
        left.addWidget(usm_grp)

        # Clarity
        clar_grp = QGroupBox(self.tr("Clarity"))
        cg = QVBoxLayout(clar_grp)
        self.lbl_c_amt = QLabel(self.tr("Amount: {0:.2f}").format(0.0))
        self.sl_c_amt  = QSlider(Qt.Orientation.Horizontal)
        self.sl_c_amt.setRange(-100, 100); self.sl_c_amt.setValue(0)
        self.lbl_c_rad = QLabel(self.tr("Radius: {0:.1f}").format(3.0))
        self.sl_c_rad  = QSlider(Qt.Orientation.Horizontal)
        self.sl_c_rad.setRange(1, 100); self.sl_c_rad.setValue(30)
        self.sl_c_amt.setToolTip(self.tr(
            "Local contrast in the midtones. Right adds contrast and definition; left softens it. "
            "0 = off; 0.3-0.5 is a good start."))
        self.sl_c_rad.setToolTip(self.tr(
            "Size of the areas whose contrast changes: it reaches about 10 × Radius pixels. "
            "Larger works on whole nebula regions; 2-4 is a usual start."))
        for w in (self.lbl_c_amt, self.sl_c_amt,
                  self.lbl_c_rad, self.sl_c_rad):
            cg.addWidget(w)
        left.addWidget(clar_grp)

        # Midtone mask strength
        mask_grp = QGroupBox(self.tr("Clarity Mask"))
        mg = QVBoxLayout(mask_grp)
        self.lbl_mask = QLabel(self.tr("Midtone strength: {0:.2f}  (1=midtones only, 0=everywhere)").format(1.0))
        self.lbl_mask.setWordWrap(True)
        self.sl_mask  = QSlider(Qt.Orientation.Horizontal)
        self.sl_mask.setRange(0, 100); self.sl_mask.setValue(100)
        self.sl_mask.setToolTip(self.tr(
            "Where Clarity acts. 1.0 = midtones only (standard clarity); 0 = evenly across "
            "shadows and highlights too."))
        mg.addWidget(self.lbl_mask)
        mg.addWidget(self.sl_mask)
        left.addWidget(mask_grp)

        # Dehaze (whole image)
        dh_grp = QGroupBox(self.tr("Dehaze"))
        dg = QVBoxLayout(dh_grp)
        self.lbl_dh_amt = QLabel(self.tr("Amount: {0:.2f}").format(0.0))
        self.sl_dh_amt  = QSlider(Qt.Orientation.Horizontal)
        self.sl_dh_amt.setRange(0, 100); self.sl_dh_amt.setValue(0)
        self.sl_dh_amt.setToolTip(
            self.tr("0.00 – 1.00  — lifts the haze veil from the whole image:\n"
            "darkens the sky background and deepens colour.\n"
            "Nothing is clipped; white stays white.")
        )
        dg.addWidget(self.lbl_dh_amt)
        dg.addWidget(self.sl_dh_amt)
        left.addWidget(dh_grp)

        # each value label names the slider under it: give it the slider's tooltip
        for _lbl, _sld in ((self.lbl_t_amt, self.sl_t_amt), (self.lbl_t_rad, self.sl_t_rad),
                           (self.lbl_u_amt, self.sl_u_amt), (self.lbl_u_rad, self.sl_u_rad),
                           (self.lbl_u_thr, self.sl_u_thr), (self.lbl_c_amt, self.sl_c_amt),
                           (self.lbl_c_rad, self.sl_c_rad), (self.lbl_mask, self.sl_mask),
                           (self.lbl_dh_amt, self.sl_dh_amt)):
            _lbl.setToolTip(_sld.toolTip())

        left.addSpacing(4)

        # ── before/after toggle ───────────────────────────────────────────────
        self.btn_toggle = QPushButton(self.tr("⇄  Toggle Before / After"))
        self.btn_toggle.setCheckable(True)
        self.btn_toggle.setToolTip(
            self.tr("Instantly switch between original and processed preview.\n"
            "No recalculation — uses cached images.")
        )
        self.btn_toggle.toggled.connect(self._on_toggle)
        left.addWidget(self.btn_toggle)

        left.addStretch(1)

        # action buttons
        btn_row = QHBoxLayout()
        self.btn_apply  = QPushButton(self.tr("Apply"))
        self.btn_apply.setToolTip(self.tr(
            "Apply these settings to the full image as one undoable step, then close."))
        self.btn_reset  = QPushButton(self.tr("Reset"))
        self.btn_cancel = QPushButton(self.tr("Cancel"))
        self.btn_apply.clicked.connect(self._apply)
        self.btn_reset.clicked.connect(self._reset)
        self.btn_cancel.clicked.connect(self.close)
        for b in (self.btn_apply, self.btn_reset, self.btn_cancel):
            btn_row.addWidget(b)
        left.addLayout(btn_row)

        # --- preset drag handle (grip), pinned lower-left ---
        try:
            from PyQt6.QtGui import QIcon
            from setiastro.saspro.shortcuts import PresetDragHandle
            try:
                from setiastro.saspro.resources import texture_clarity_path
                _grip_icon = QIcon(texture_clarity_path)
            except Exception:
                _grip_icon = QIcon()
            drag_row = QHBoxLayout()
            drag_row.setContentsMargins(0, 0, 0, 0)
            self.preset_drag_handle = PresetDragHandle(
                "texture_clarity", self.get_preset, icon=_grip_icon,
                tooltip=self.tr(
                    "Drag to the canvas to create a Texture and Clarity shortcut "
                    "with these exact settings.\n"
                    "Drop directly on an image to apply them headlessly."
                ),
                parent=self,
            )
            drag_row.addWidget(self.preset_drag_handle)
            drag_row.addStretch(1)
            self.btn_help = make_help_button("texture_clarity", self)
            drag_row.addWidget(self.btn_help)            
            left.addLayout(drag_row)
        except Exception:
            pass

        root.addWidget(left_w, 0)

        # ── right: preview ────────────────────────────────────────────────────
        right = QVBoxLayout()

        zoom_row = QHBoxLayout()
        for label, slot, tip in (
                ("–", self._zoom_out, self.tr("Zoom out (or Ctrl+wheel over the preview)")),
                ("+", self._zoom_in, self.tr("Zoom in (or Ctrl+wheel over the preview)")),
                ("Fit", self._fit, self.tr("Fit the whole image in the preview"))):
            b = QPushButton(label)
            b.setFixedWidth(44)
            b.setToolTip(tip)
            b.clicked.connect(slot)
            zoom_row.addWidget(b)
        zoom_row.addStretch(1)
        right.addLayout(zoom_row)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.scroll.viewport().installEventFilter(self)
        _pv_tip = self.tr("Drag to pan; Ctrl+wheel to zoom at the cursor.")
        self.scroll.viewport().setToolTip(_pv_tip)
        self.preview_lbl = QLabel(alignment=Qt.AlignmentFlag.AlignCenter)
        self.preview_lbl.setToolTip(_pv_tip)
        self.scroll.setWidget(self.preview_lbl)
        right.addWidget(self.scroll, 1)

        root.addLayout(right, 1)
        self.resize(1050, 620)

        # wire signals
        self.sl_t_amt.valueChanged.connect(
            lambda v: self._param_changed(self.lbl_t_amt, self.tr("Amount: {0:.2f}").format(v/100)))
        self.sl_t_rad.valueChanged.connect(
            lambda v: self._param_changed(self.lbl_t_rad, self.tr("Radius: {0:.1f}").format(v/10)))
        self.sl_u_amt.valueChanged.connect(
            lambda v: self._param_changed(self.lbl_u_amt, self.tr("Amount: {0:.2f}").format(v/100)))
        self.sl_u_rad.valueChanged.connect(
            lambda v: self._param_changed(self.lbl_u_rad, self.tr("Radius: {0:.1f}").format(v/10)))
        self.sl_u_thr.valueChanged.connect(
            lambda v: self._param_changed(self.lbl_u_thr, self.tr("Threshold: {0:.3f}").format(v/1000)))
        self.sl_c_amt.valueChanged.connect(
            lambda v: self._param_changed(self.lbl_c_amt, self.tr("Amount: {0:.2f}").format(v/100)))
        self.sl_c_rad.valueChanged.connect(
            lambda v: self._param_changed(self.lbl_c_rad, self.tr("Radius: {0:.1f}").format(v/10)))
        self.sl_mask.valueChanged.connect(
            lambda v: self._param_changed(self.lbl_mask,
                self.tr("Midtone strength: {0:.2f}  (1=midtones only, 0=everywhere)").format(v/100)))
        self.sl_dh_amt.valueChanged.connect(
            lambda v: self._param_changed(self.lbl_dh_amt, self.tr("Amount: {0:.2f}").format(v/100)))

    # ── param change ──────────────────────────────────────────────────────────

    def _param_changed(self, lbl: QLabel, text: str):
        lbl.setText(text)
        # if showing original via toggle, switch back to processed view
        if self.btn_toggle.isChecked():
            self.btn_toggle.blockSignals(True)
            self.btn_toggle.setChecked(False)
            self.btn_toggle.blockSignals(False)
            self._showing_original = False
        self._preview_timer.start()

    # ── before/after toggle ───────────────────────────────────────────────────

    def _on_toggle(self, showing_before: bool):
        self._showing_original = showing_before
        if showing_before:
            # show cached original instantly — no recalculation
            if self._pix_original is not None:
                self._show_pixmap(self._pix_original)
        else:
            # show cached processed result instantly
            if self._pix_processed is not None:
                self._show_pixmap(self._pix_processed)
            else:
                self._trigger_preview()

    # ── preview ───────────────────────────────────────────────────────────────

    def _trigger_preview(self):
        if self.doc is None or getattr(self.doc, "image", None) is None:
            return
        # A running preview is cancelled and left to finish on its own:
        # thread_keeper holds it until then. Waiting 300 ms and dropping the
        # last reference destroyed a QThread that could still be running
        # (qFatal), and blocked the GUI on every slider change.
        if thread_running(self._worker):
            self._worker.cancel()

        params = {
            "t_amt":    self.sl_t_amt.value() / 100.0,
            "t_rad":    self.sl_t_rad.value() / 10.0,
            "u_amt":    self.sl_u_amt.value() / 100.0,
            "u_rad":    self.sl_u_rad.value() / 10.0,
            "u_thr":    self.sl_u_thr.value() / 1000.0,
            "c_amt":    self.sl_c_amt.value() / 100.0,
            "c_rad":    self.sl_c_rad.value() / 10.0,
            "mask_str": self.sl_mask.value()  / 100.0,
            "dh_amt":   self.sl_dh_amt.value() / 100.0,
        }
        mask01 = _active_mask_array_from_doc(self.doc)
        w = TextureClarityWorker(self.doc.image, params, mask01)
        w.preview_ready.connect(self._on_preview_ready)
        self._worker = w
        start_owned_thread(w)

    def _on_preview_ready(self, qimg):
        if self.sender() is not self._worker:
            return               # a superseded preview finishing late
        self._pix_processed = QPixmap.fromImage(qimg)
        if not self._showing_original:
            self._show_pixmap(self._pix_processed)
        if not self._did_initial_fit:
            self._did_initial_fit = True
            QTimer.singleShot(0, self._fit)

    def _show_pixmap(self, pix: QPixmap):
        """Display pix at current zoom without adjusting scrollbars."""
        scaled = pix.scaled(
            pix.size() * self._zoom,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.preview_lbl.setPixmap(scaled)
        self.preview_lbl.resize(scaled.size())

    # ── reset ─────────────────────────────────────────────────────────────────

    def _reset(self):
        for sld in (self.sl_t_amt, self.sl_t_rad,
                    self.sl_u_amt, self.sl_u_rad, self.sl_u_thr,
                    self.sl_c_amt, self.sl_c_rad, self.sl_mask, self.sl_dh_amt):
            sld.blockSignals(True)
        self.sl_t_amt.setValue(0)
        self.sl_t_rad.setValue(10)
        self.sl_u_amt.setValue(0)
        self.sl_u_rad.setValue(20)
        self.sl_u_thr.setValue(0)
        self.sl_c_amt.setValue(0)
        self.sl_c_rad.setValue(30)
        self.sl_mask.setValue(100)
        self.sl_dh_amt.setValue(0)
        for sld in (self.sl_t_amt, self.sl_t_rad,
                    self.sl_u_amt, self.sl_u_rad, self.sl_u_thr,
                    self.sl_c_amt, self.sl_c_rad, self.sl_mask, self.sl_dh_amt):
            sld.blockSignals(False)
        self.lbl_t_amt.setText(self.tr("Amount: {0:.2f}").format(0.0))
        self.lbl_t_rad.setText(self.tr("Radius: {0:.1f}").format(1.0))
        self.lbl_u_amt.setText(self.tr("Amount: {0:.2f}").format(0.0))
        self.lbl_u_rad.setText(self.tr("Radius: {0:.1f}").format(2.0))
        self.lbl_u_thr.setText(self.tr("Threshold: {0:.3f}").format(0.0))
        self.lbl_c_amt.setText(self.tr("Amount: {0:.2f}").format(0.0))
        self.lbl_c_rad.setText(self.tr("Radius: {0:.1f}").format(3.0))
        self.lbl_mask.setText(self.tr("Midtone strength: {0:.2f}  (1=midtones only, 0=everywhere)").format(1.0))
        self.lbl_dh_amt.setText(self.tr("Amount: {0:.2f}").format(0.0))
        self._preview_timer.start()

    # ── apply ─────────────────────────────────────────────────────────────────

    def get_preset(self) -> dict:
        """Emit current slider state as the Texture/Clarity preset schema.
        Inverse of _apply_preset_to_sliders; identical to what _apply records."""
        return dict(
            t_amt    = self.sl_t_amt.value() / 100.0,
            t_rad    = self.sl_t_rad.value() / 10.0,
            u_amt    = self.sl_u_amt.value() / 100.0,
            u_rad    = self.sl_u_rad.value() / 10.0,
            u_thr    = self.sl_u_thr.value() / 1000.0,
            c_amt    = self.sl_c_amt.value() / 100.0,
            c_rad    = self.sl_c_rad.value() / 10.0,
            mask_str = self.sl_mask.value()  / 100.0,
            dh_amt   = self.sl_dh_amt.value() / 100.0,
        )

    def _apply_preset_to_sliders(self, p: dict):
        """Seed sliders from a preset dict. Silent-clamp anything out of range."""
        def _seed(sld, val, scale, lbl, fmt):
            try:
                v = int(round(float(val) * scale))
            except (TypeError, ValueError):
                return
            v = max(sld.minimum(), min(sld.maximum(), v))
            sld.blockSignals(True)
            sld.setValue(v)
            sld.blockSignals(False)
            lbl.setText(fmt(v))

        # Same tr() sources as the slider handlers, so a seeded label is
        # translated like one the user moved.
        amount = lambda v: self.tr("Amount: {0:.2f}").format(v / 100)
        radius = lambda v: self.tr("Radius: {0:.1f}").format(v / 10)
        if "t_amt" in p:
            _seed(self.sl_t_amt, p["t_amt"], 100, self.lbl_t_amt, amount)
        if "t_rad" in p:
            _seed(self.sl_t_rad, p["t_rad"], 10, self.lbl_t_rad, radius)
        if "u_amt" in p:
            _seed(self.sl_u_amt, p["u_amt"], 100, self.lbl_u_amt, amount)
        if "u_rad" in p:
            _seed(self.sl_u_rad, p["u_rad"], 10, self.lbl_u_rad, radius)
        if "u_thr" in p:
            _seed(self.sl_u_thr, p["u_thr"], 1000, self.lbl_u_thr,
                lambda v: self.tr("Threshold: {0:.3f}").format(v / 1000))
        if "c_amt" in p:
            _seed(self.sl_c_amt, p["c_amt"], 100, self.lbl_c_amt, amount)
        if "c_rad" in p:
            _seed(self.sl_c_rad, p["c_rad"], 10, self.lbl_c_rad, radius)
        if "mask_str" in p:
            _seed(self.sl_mask, p["mask_str"], 100, self.lbl_mask,
                lambda v: self.tr("Midtone strength: {0:.2f}  (1=midtones only, 0=everywhere)").format(v / 100))
        if "dh_amt" in p:
            _seed(self.sl_dh_amt, p["dh_amt"], 100, self.lbl_dh_amt, amount)

    def _apply(self):
        if self.doc is None:
            return

        params = dict(
            t_amt    = self.sl_t_amt.value() / 100.0,
            t_rad    = self.sl_t_rad.value() / 10.0,
            u_amt    = self.sl_u_amt.value() / 100.0,
            u_rad    = self.sl_u_rad.value() / 10.0,
            u_thr    = self.sl_u_thr.value() / 1000.0,
            c_amt    = self.sl_c_amt.value() / 100.0,
            c_rad    = self.sl_c_rad.value() / 10.0,
            mask_str = self.sl_mask.value()  / 100.0,
            dh_amt   = self.sl_dh_amt.value() / 100.0,
        )

        texture_clarity_headless(
            self.doc,
            texture_amount = params["t_amt"],
            texture_radius = params["t_rad"],
            unsharp_amount = params["u_amt"],
            unsharp_radius = params["u_rad"],
            unsharp_threshold = params["u_thr"],
            clarity_amount = params["c_amt"],
            clarity_radius = params["c_rad"],
            mask_strength  = params["mask_str"],
            dehaze_amount  = params["dh_amt"],
        )

        # Register as replayable headless command — same pattern as Curves
        try:
            mw = self.main
            if hasattr(mw, "_remember_last_headless_command"):
                mw._remember_last_headless_command(
                    "texture_clarity",
                    params,
                    description="Texture and Clarity",
                )
        except Exception:
            pass

        self._save_geometry()
        self.close()

    # ── active doc change ─────────────────────────────────────────────────────

    def _on_active_doc_changed(self, doc):
        if doc is None or getattr(doc, "image", None) is None:
            return
        if doc is self.doc:
            return
        self.doc = doc
        title = doc.display_name() if hasattr(doc, "display_name") else self.tr("Image")
        self.setWindowTitle(self.tr("Texture and Clarity — {0}").format(title))
        self._pix_processed = None
        self._showing_original = False
        self.btn_toggle.blockSignals(True)
        self.btn_toggle.setChecked(False)
        self.btn_toggle.blockSignals(False)
        self._cache_original()
        self._trigger_preview()

    # ── zoom / pan ────────────────────────────────────────────────────────────
    def _zoom_in(self):
        vp = self.scroll.viewport()
        self._set_zoom(self._zoom * 1.25,
                       anchor=QPointF(vp.width() / 2.0, vp.height() / 2.0))

    def _zoom_out(self):
        vp = self.scroll.viewport()
        self._set_zoom(self._zoom / 1.25,
                       anchor=QPointF(vp.width() / 2.0, vp.height() / 2.0))

    def _set_zoom(self, z: float, anchor: QPointF | None = None):
        """
        Zoom to z, keeping the content point under `anchor` (viewport coords)
        stationary. If anchor is None, uses viewport centre.
        """
        old_zoom = self._zoom
        self._zoom = max(0.05, min(z, 5.0))

        pix = (self._pix_original if self._showing_original
               else self._pix_processed)
        if pix is None:
            return

        scaled = pix.scaled(
            pix.size() * self._zoom,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.preview_lbl.setPixmap(scaled)
        self.preview_lbl.resize(scaled.size())

        # ── anchor-preserving scroll adjustment ──────────────────────────────
        hbar = self.scroll.horizontalScrollBar()
        vbar = self.scroll.verticalScrollBar()

        if anchor is None:
            vp = self.scroll.viewport()
            anchor = QPointF(vp.width() / 2.0, vp.height() / 2.0)

        # content coords of anchor point before zoom
        cx = hbar.value() + anchor.x()
        cy = vbar.value() + anchor.y()

        # scale factor between old and new zoom
        factor = self._zoom / max(old_zoom, 1e-9)

        # restore so the same content point stays under the anchor
        hbar.setValue(int(cx * factor - anchor.x()))
        vbar.setValue(int(cy * factor - anchor.y()))

    def _fit(self):
        pix = (self._pix_original if self._showing_original
               else self._pix_processed)
        if pix is None:
            return
        vp = self.scroll.viewport().size()
        s  = min(vp.width() / pix.width(), vp.height() / pix.height())
        # fit uses centre anchor — _set_zoom defaults to centre when anchor=None
        self._set_zoom(max(0.05, s))

    def eventFilter(self, obj, ev):
        if obj is self.scroll.viewport():
            t = ev.type()
            if (t == QEvent.Type.Wheel
                    and ev.modifiers() & Qt.KeyboardModifier.ControlModifier):
                factor = 1.25 if ev.angleDelta().y() > 0 else 0.8
                self._set_zoom(self._zoom * factor,
                               anchor=ev.position())   # mouse pos in viewport coords
                ev.accept(); return True
            if t == QEvent.Type.MouseButtonPress and ev.button() == Qt.MouseButton.LeftButton:
                self._panning = True
                self._pan_start = ev.position()
                self.scroll.viewport().setCursor(Qt.CursorShape.ClosedHandCursor)
                ev.accept(); return True
            if t == QEvent.Type.MouseMove and self._panning:
                d = ev.position() - self._pan_start
                self.scroll.horizontalScrollBar().setValue(
                    self.scroll.horizontalScrollBar().value() - int(d.x()))
                self.scroll.verticalScrollBar().setValue(
                    self.scroll.verticalScrollBar().value() - int(d.y()))
                self._pan_start = ev.position()
                ev.accept(); return True
            if (t == QEvent.Type.MouseButtonRelease
                    and ev.button() == Qt.MouseButton.LeftButton
                    and self._panning):
                self._panning = False
                self.scroll.viewport().setCursor(Qt.CursorShape.ArrowCursor)
                ev.accept(); return True
        return super().eventFilter(obj, ev)

    # ── geometry persistence ──────────────────────────────────────────────────

    def _save_geometry(self):
        try:
            QSettings().setValue("texture_clarity/window_geometry",
                                 self.saveGeometry())
        except Exception:
            pass

    def _restore_geometry(self):
        try:
            g = QSettings().value("texture_clarity/window_geometry")
            if g is not None:
                self.restoreGeometry(g)
        except Exception:
            pass

    def showEvent(self, ev):
        super().showEvent(ev)
        if not getattr(self, "_geom_restored", False):
            self._geom_restored = True
            QTimer.singleShot(0, lambda: (self._restore_geometry(),
                                          self._fit() if self._pix_processed else None))

    def closeEvent(self, ev):
        if thread_running(self._worker):
            self._worker.cancel()        # thread_keeper holds it until it finishes
        if self._connected_doc_change and hasattr(self.main, "currentDocumentChanged"):
            try:
                self.main.currentDocumentChanged.disconnect(self._on_active_doc_changed)
            except Exception:
                pass
        self._save_geometry()
        try:
            self._release_memory()
        except Exception:
            pass
        super().closeEvent(ev)

    def _release_memory(self):
        """Drop preview pixmaps and doc refs so RAM can be reclaimed on close."""
        if getattr(self, "_memory_released", False):
            return
        self._memory_released = True

        self._pix_processed = None
        self._pix_original = None
        self._worker = None
        self.doc = None
        self.main = None
        try:
            self.preview_lbl.clear()
        except Exception:
            pass

        try:
            from setiastro.saspro.free_torch_memory import trim_process_memory
            trim_process_memory()
        except Exception:
            pass


# ─── public entry points ───────────────────────────────────────────────────────

def open_texture_clarity_dialog(main, doc=None, preset: dict | None = None):
    if doc is None:
        doc = getattr(main, "_active_doc", None)
        if callable(doc):
            doc = doc()
    if doc is None or getattr(doc, "image", None) is None:
        from setiastro.saspro.widgets.action_prompt import offer_open_image
        offer_open_image(main, _tr("Texture & Clarity"))
        return
    dlg = TextureClarityDialog(main, doc, parent=main, preset=preset)
    dlg.show()


def open_texture_clarity_with_preset(main, preset: dict | None = None):
    """Preset-aware live opener for the shortcut / bundle system."""
    open_texture_clarity_dialog(main, doc=None, preset=preset)