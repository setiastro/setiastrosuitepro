#src/setiastro/saspro/selective_luma.py
from __future__ import annotations
from setiastro.saspro.widgets.preview_zoom import PreviewZoomBar, preview_ratio
import numpy as np

try:
    import cv2
except Exception:
    cv2 = None

from PyQt6.QtCore import Qt, QTimer, QSettings, QByteArray
from PyQt6.QtGui import QImage, QPixmap, QIcon, QGuiApplication, QPainter, QPen, QBrush, QColor, QLinearGradient, QRadialGradient, QConicalGradient
from PyQt6.QtWidgets import (
    QDialog, QWidget, QLabel, QPushButton, QComboBox, QCheckBox, QSlider, QGroupBox,
    QVBoxLayout, QHBoxLayout, QGridLayout, QMessageBox, QSpinBox, QDoubleSpinBox,
    QFileDialog, QScrollArea, QFrame, QTabWidget, QSplitter
)
from PyQt6.QtWidgets import QSizePolicy
from setiastro.saspro.widgets.hold_preview import HoldPreview, compare_hint
from setiastro.saspro.help_support import make_help_button
from setiastro.saspro.widgets.factory_reset import snapshot_controls, restore_controls
from setiastro.saspro.widgets.theme_colors import soft_text
from setiastro.saspro.widgets.guide_hint import point_at
from setiastro.saspro.view_drop import install_view_drop

# ---------------------------------------------------------------------
# Small helpers  (identical to SelectiveColor)
# ---------------------------------------------------------------------

def _to_uint8_rgb(img01: np.ndarray) -> np.ndarray:
    a = np.clip(img01, 0.0, 1.0)
    if a.ndim == 2:
        a = np.repeat(a[..., None], 3, axis=2)
    return (a * 255.0 + 0.5).astype(np.uint8)

def _to_pixmap(img01: np.ndarray) -> QPixmap:
    a = _to_uint8_rgb(img01)
    h, w, _ = a.shape
    qimg = QImage(a.data, w, h, a.strides[0], QImage.Format.Format_RGB888)
    return QPixmap.fromImage(qimg)

def _luminance01(img01: np.ndarray) -> np.ndarray:
    if img01.ndim == 2:
        return np.clip(img01, 0.0, 1.0).astype(np.float32)
    r, g, b = img01[..., 0], img01[..., 1], img01[..., 2]
    return (0.2989 * r + 0.5870 * g + 0.1140 * b).astype(np.float32)

def _softstep(x, edge0, edge1):
    t = np.clip((x - edge0) / max(edge1 - edge0, 1e-6), 0.0, 1.0)
    return t * t * (3 - 2 * t)

def _ensure_rgb01(img: np.ndarray) -> np.ndarray:
    a = np.clip(img.astype(np.float32), 0.0, 1.0)
    if a.ndim == 2:
        a = np.repeat(a[..., None], 3, axis=2)
    return a

# ---------------------------------------------------------------------
# Luminance-band mask  (replaces hue-band mask)
# ---------------------------------------------------------------------

# Named luminance presets (0..1 range, lo/hi)
_LUM_PRESETS = {
    "Shadows":     (0.00, 0.25),
    "Dark Mids":   (0.20, 0.45),
    "Midtones":    (0.35, 0.65),
    "Bright Mids": (0.55, 0.80),
    "Highlights":  (0.75, 1.00),
}

def _lum_band_mask(L: np.ndarray, lo: float, hi: float,
                   smooth: float, invert: bool = False,
                   soft: bool = False) -> np.ndarray:
    """
    Soft luminance band mask on L in [0..1].
    `smooth` is feather width expressed as a fraction of the 0..1 range (e.g. 0.05).
    """
    lo = float(np.clip(lo, 0.0, 1.0))
    hi = float(np.clip(hi, 0.0, 1.0))
    if lo > hi:
        lo, hi = hi, lo

    s = float(max(smooth, 0.0))

    if soft:
        #sasproportional selection: a smooth bump with soft shoulders straddling
        # the band edges, so mask strength tracks how close a pixel's luminance
        # is to the selected range instead of a hard in/out boxcar. Narrow bands
        # become a smooth bell; wide bands keep a soft-shouldered plateau. This
        # removes hard iso-luminance contours (blobbiness).
        sw = s if s > 1e-6 else 0.05          # guarantee a real transition width
        # Keep an edge that sits at pure black/white fully in (no taper past the
        # ends), so a Shadows/Highlights band still includes 0.0 / 1.0 at full.
        rise = _softstep(L, lo - sw, lo + sw) if lo > 1e-6 else np.ones_like(L)
        fall = (1.0 - _softstep(L, hi - sw, hi + sw)) if hi < 1.0 - 1e-6 else np.ones_like(L)
        mask = (rise * fall).astype(np.float32)
    else:
        # Hard band
        mask = ((L >= lo) & (L <= hi)).astype(np.float32)

        if s > 1e-6:
            # Lower feather: fade in just above lo
            lower = (L >= lo - s) & (L < lo)
            mask[lower] = np.maximum(mask[lower], (L[lower] - (lo - s)) / s)

            # Upper feather: fade out just above hi
            upper = (L > hi) & (L <= hi + s)
            mask[upper] = np.maximum(mask[upper], 1.0 - (L[upper] - hi) / s)

    if invert:
        mask = 1.0 - mask

    return np.clip(mask, 0.0, 1.0).astype(np.float32)


def _build_lum_mask(img01: np.ndarray,
                    lo: float, hi: float,
                    smooth: float,
                    invert: bool,
                    blur_px: float,
                    soft: bool = False) -> np.ndarray:
    L = _luminance01(img01)
    mask = _lum_band_mask(L, lo, hi, smooth, invert, soft=soft)

    if blur_px > 0 and cv2 is not None:
        mask = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), float(blur_px))

    return np.clip(mask, 0.0, 1.0).astype(np.float32)


# ---------------------------------------------------------------------
# Color / luminance adjustments  (same as SelectiveColor, unchanged)
# ---------------------------------------------------------------------
def _band_contrast(out: np.ndarray, m: np.ndarray,
                   con: float, band_lo: float, band_hi: float) -> np.ndarray:
    """
    Anchored sigmoid S-curve contrast within [band_lo, band_hi].

      - con = 0  → perfect identity (returns out unchanged).
      - con > 0  → expanding S-curve (more contrast).
      - con < 0  → compressing curve (less contrast, bows toward midpoint).
      - band_lo and band_hi are the sigmoid anchors (always map to themselves).
      - Spatial blending is handled entirely by the luminance mask m —
        no hard in_band boolean gate, which would create a seam at the edges.

    The sigmoid is computed for every pixel relative to the band, but pixels
    outside the band have m≈0 so the blend leaves them untouched. Pixels
    near the band edges are already feathered by m from _build_lum_mask.
    """
    import math

    span = float(band_hi) - float(band_lo)
    if span < 1e-6 or abs(con) < 1e-4:
        return out

    k = abs(float(con)) * 6.0   # steepness, always positive

    # Sigmoid normalisation anchors so expand(0,k)=0 and expand(1,k)=1
    s_neg = 1.0 / (1.0 + math.exp( k))   # sig(-k)
    s_pos = 1.0 / (1.0 + math.exp(-k))   # sig(+k)
    s_rng = s_pos - s_neg                  # always > 0

    out_f = out.astype(np.float32)

    # Compute t for ALL pixels relative to the band.
    # Out-of-band pixels will have t outside [0,1] but they are masked out
    # by m≈0 so they contribute nothing to the blend.
    t = (out_f - band_lo) / span          # HxWx3 (or HxW), may be outside [0,1]
    u = 2.0 * t - 1.0                     # centred on [-1, 1]

    raw = 1.0 / (1.0 + np.exp(-k * u))   # sigmoid(k*u), shape matches out_f
    e   = (raw - s_neg) / s_rng           # expand(t,k), anchored to [0,1] within band

    if con > 0:
        anchored = e                       # bow above diagonal
    else:
        anchored = 2.0 * t - e            # flip deviation: bow below diagonal

    # Remap back to pixel values — no clamp here so OOB pixels remap cleanly
    # (they'll be zeroed out by m anyway)
    result = anchored * span + band_lo

    # Blend using the luminance mask which already carries all the feathering
    m3      = m[..., None] if out_f.ndim == 3 else m
    blended = out_f * (1.0 - m3) + result * m3

    return np.clip(blended, 0.0, 1.0).astype(np.float32)

def _apply_selective_adjustments(img01: np.ndarray,
                                  mask01: np.ndarray,
                                  cyan: float, magenta: float, yellow: float,
                                  r: float, g: float, b: float,
                                  lum: float, chroma: float, sat: float, con: float,
                                  intensity: float,
                                  use_chroma_mode: bool,
                                  band_lo: float = 0.0,
                                  band_hi: float = 1.0) -> np.ndarray:
    a = img01.astype(np.float32, copy=True)
    m = np.clip(mask01.astype(np.float32) * float(intensity), 0.0, 1.0)

    if a.ndim == 2:
        a = np.repeat(a[..., None], 3, axis=2)

    R = a[..., 0]; G = a[..., 1]; B = a[..., 2]

    R = np.clip(R + (-cyan)    * m, 0.0, 1.0)
    G = np.clip(G + (-magenta) * m, 0.0, 1.0)
    B = np.clip(B + (-yellow)  * m, 0.0, 1.0)

    R = np.clip(R + r * m, 0.0, 1.0)
    G = np.clip(G + g * m, 0.0, 1.0)
    B = np.clip(B + b * m, 0.0, 1.0)

    out = np.stack([R, G, B], axis=-1)

    if any(abs(x) > 1e-6 for x in (lum, chroma, sat, con)):
        if abs(lum) > 0:
            out = np.clip(out + lum * m[..., None], 0.0, 1.0)

        if abs(con) > 0:
            out = _band_contrast(out, m, con, band_lo, band_hi)

        if use_chroma_mode:
            if abs(chroma) > 0:
                out = _apply_chroma_boost(out, m, chroma)
        else:
            if abs(sat) > 0:
                out = _apply_hsv_saturation(out, m, sat)

    return np.clip(out, 0.0, 1.0)


def _apply_hsv_saturation(rgb01: np.ndarray, m01: np.ndarray, sat: float) -> np.ndarray:
    """
    HSV saturation change S' = clip(S * (1 + sat * m), 0, 1) with H and V
    held, in float32. With H and V fixed each channel is V - (V - c) * S'/S,
    so no HSV round trip is needed (the cv2 one it replaces sent the whole
    frame through 8 bits, masked or not). Pixels with m = 0 come back bit
    for bit. Same as selective_color._apply_hsv_saturation.
    """
    rgb = np.asarray(rgb01, dtype=np.float32)
    r, g_, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    # channel-wise max/min: 8x faster than max(axis=-1) on HWC
    V = np.maximum(np.maximum(r, g_), b)
    d = np.minimum(np.minimum(r, g_), b)
    np.subtract(V, d, out=d)                                  # S * V
    k = np.float32(sat) * np.asarray(m01, dtype=np.float32)
    k += np.float32(1.0)
    np.maximum(k, np.float32(0.0), out=k)
    # S' tops out at 1 (lowest channel at 0): there the factor is V / d
    np.maximum(d, np.float32(1e-30), out=d)
    np.divide(V, d, out=d)
    np.minimum(k, d, out=k)
    k -= np.float32(1.0)
    out = rgb - V[..., None]                                  # c' = c + (c - V)(k - 1)
    out *= k[..., None]
    out += rgb
    return np.clip(out, 0.0, 1.0, out=out)


def _apply_chroma_boost(rgb01: np.ndarray, m01: np.ndarray, chroma: float) -> np.ndarray:
    rgb = _ensure_rgb01(rgb01).astype(np.float32)
    m   = np.clip(m01.astype(np.float32), 0.0, 1.0)[..., None]
    Y   = _luminance01(rgb)[..., None]
    d   = rgb - Y
    k   = 1.0 + float(chroma) * m
    return np.clip(Y + d * k, 0.0, 1.0)


# ---------------------------------------------------------------------
# Luminance Wheel widget
# ---------------------------------------------------------------------

class LuminanceWheel(QWidget):
    """
    A circular grayscale gradient ring with two draggable handles
    for selecting a luminance band (0.0 .. 1.0).

    Convention (as drawn on screen): 0 (black) and 1 (white) meet at the top;
    luminance rises counterclockwise through the left side to mid-gray (0.5)
    at the bottom, then up the right side to white. Angles are Qt's y-down
    atan2 angles (270° = top, 90° = bottom), mapped linearly:
    angle → lum = (270 - angle) % 360 / 360.
    """
    from PyQt6.QtCore import pyqtSignal
    rangeChanged = pyqtSignal(float, float)   # lo, hi  both in [0..1]

    def __init__(self, lo=0.0, hi=0.35, parent=None):
        super().__init__(parent)
        self.setMinimumSize(160, 160)
        self._lo = float(np.clip(lo, 0.0, 1.0))
        self._hi = float(np.clip(hi, 0.0, 1.0))
        self._dragging = None   # "lo" | "hi" | None
        self._ring_img = None
        self._picked = None    # luminance value or None (for marker)

    # --- public ---
    def setRange(self, lo: float, hi: float, notify=True):
        lo = float(np.clip(lo, 0.0, 1.0))
        hi = float(np.clip(hi, 0.0, 1.0))
        if abs(lo - self._lo) < 1e-6 and abs(hi - self._hi) < 1e-6:
            return
        self._lo, self._hi = lo, hi
        self.update()
        if notify:
            self.rangeChanged.emit(self._lo, self._hi)

    def range(self):
        return self._lo, self._hi

    def setPickedLum(self, lum: float | None):
        self._picked = None if lum is None else float(np.clip(lum, 0.0, 1.0))
        self.update()

    # --- angle <-> lum conversion (lum 0 and 1 = 270° = top, 0.5 = 90° = bottom) ---
    @staticmethod
    def _lum_to_angle(lum: float) -> float:
        """lum 0..1  →  angle 0..360  (0→270°, 0.5→90°, 1→270°; CCW on screen)"""
        return (270.0 - lum * 360.0) % 360.0

    @staticmethod
    def _angle_to_lum(angle: float) -> float:
        """angle 0..360  →  lum 0..1"""
        return float(np.clip((270.0 - angle) % 360.0 / 360.0, 0.0, 1.0))

    @staticmethod
    def _pos_to_angle(cx, cy, x, y) -> float:
        import math
        a = math.degrees(math.atan2(y - cy, x - cx))
        return (a + 360.0) % 360.0

    # --- ring image cache ---
    def _ensure_ring(self, side: int):
        if (self._ring_img is not None
                and self._ring_img.width() == side
                and self._ring_img.height() == side):
            return
        side    = int(side)
        cx = cy = side // 2
        r_outer = int(side * 0.48)
        r_inner = int(side * 0.33)   # ring thickness = 15% of side

        img = np.zeros((side, side, 3), np.uint8)

        # Vectorised — no Python loops, correct radius math
        ys, xs = np.mgrid[0:side, 0:side]
        dx = (xs - cx).astype(np.float32)
        dy = (ys - cy).astype(np.float32)
        d  = np.sqrt(dx * dx + dy * dy)

        in_ring = (d >= r_inner) & (d <= r_outer)

        # angle → luminance:  270° (top) = black/white seam, 90° (bottom) = mid-gray
        ang = (np.degrees(np.arctan2(dy, dx)) + 360.0) % 360.0
        lum = np.clip((270.0 - ang) % 360.0 / 360.0, 0.0, 1.0)
        v   = (lum * 255.0 + 0.5).astype(np.uint8)

        img[in_ring, 0] = v[in_ring]
        img[in_ring, 1] = v[in_ring]
        img[in_ring, 2] = v[in_ring]

        h, w, _ = img.shape
        self._ring_img = QImage(img.data, w, h, img.strides[0],
                                QImage.Format.Format_RGB888).copy()

    # --- paint ---
    def paintEvent(self, ev):
        import math
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)

        side = min(self.width(), self.height())
        self._ensure_ring(side)
        x0 = (self.width()  - side) // 2
        y0 = (self.height() - side) // 2
        p.drawImage(x0, y0, self._ring_img)

        cx = x0 + side // 2
        cy = y0 + side // 2
        r  = int(side * 0.48)

        def pt(lum_val):
            ang = math.radians(self._lum_to_angle(lum_val))
            return int(cx + r * math.cos(ang)), int(cy + r * math.sin(ang))

        # --- draw arc between lo and hi (always short arc) ---
        lo_ang = self._lum_to_angle(self._lo)
        hi_ang = self._lum_to_angle(self._hi)

        # Walk from lo_ang to hi_ang in the direction that matches increasing lum
        # i.e. decreasing angle (CCW on standard math axes)
        # arc length in "angle decreasing" sense
        arc_len = (lo_ang - hi_ang) % 360.0
        steps = 60
        if arc_len > 0.1:
            p.setPen(QPen(QColor(255, 200, 0, 200), 4))
            px, py = pt(self._lo)
            for k in range(1, steps + 1):
                lv = self._lo + (self._hi - self._lo) * k / steps
                qx, qy = pt(float(np.clip(lv, 0.0, 1.0)))
                p.drawLine(px, py, qx, qy)
                px, py = qx, qy

        # handles
        p.setBrush(QBrush(QColor(255, 255, 255)))
        p.setPen(QPen(QColor(0, 0, 0), 1))
        for lv in (self._lo, self._hi):
            xh, yh = pt(lv)
            p.drawEllipse(xh - 5, yh - 5, 10, 10)

        # picked-lum marker
        if self._picked is not None:
            ang = math.radians(self._lum_to_angle(self._picked))
            px2 = int(cx + r * math.cos(ang))
            py2 = int(cy + r * math.sin(ang))
            p.setBrush(QBrush(QColor(255, 100, 0)))
            p.setPen(QPen(QColor(255, 255, 255), 2))
            p.drawEllipse(px2 - 6, py2 - 6, 12, 12)

        # center label
        p.setPen(QPen(QColor(180, 180, 180)))
        p.drawText(x0, y0, side, side, Qt.AlignmentFlag.AlignCenter, "L")

    # --- mouse ---
    def mousePressEvent(self, ev):
        x, y = ev.position().x(), ev.position().y()
        side = min(self.width(), self.height())
        x0 = (self.width()  - side) // 2
        y0 = (self.height() - side) // 2
        cx = x0 + side // 2; cy = y0 + side // 2
        ang = self._pos_to_angle(cx, cy, x, y)
        lum = self._angle_to_lum(ang)

        def ang_dist(a1, a2):
            return abs((a1 - a2 + 180) % 360 - 180)

        d_lo = ang_dist(ang, self._lum_to_angle(self._lo))
        d_hi = ang_dist(ang, self._lum_to_angle(self._hi))

        if d_lo <= d_hi:
            self._dragging = "lo"
            self._lo = float(np.clip(lum, 0.0, 1.0))
        else:
            self._dragging = "hi"
            self._hi = float(np.clip(lum, 0.0, 1.0))

        self.update()
        self.rangeChanged.emit(self._lo, self._hi)

    def mouseMoveEvent(self, ev):
        if not self._dragging:
            return
        x, y = ev.position().x(), ev.position().y()
        side = min(self.width(), self.height())
        x0 = (self.width()  - side) // 2
        y0 = (self.height() - side) // 2
        cx = x0 + side // 2; cy = y0 + side // 2
        ang = self._pos_to_angle(cx, cy, x, y)
        lum = float(np.clip(self._angle_to_lum(ang), 0.0, 1.0))

        if self._dragging == "lo":
            self._lo = lum
        else:
            self._hi = lum
        self.update()
        self.rangeChanged.emit(self._lo, self._hi)

    def mouseReleaseEvent(self, ev):
        self._dragging = None


# ---------------------------------------------------------------------
# Main Dialog
# ---------------------------------------------------------------------

class SelectiveLuminanceCorrection(QDialog):
    """
    Selective Luminance Correction v1.0
    Target pixels by luminance band (instead of hue) and apply
    CMY / RGB / Luminance / Chroma / Saturation / Contrast adjustments
    only to that band.  Ideal for taming galaxy cores, lifting faint nebulosity,
    desaturating noise in dark regions, etc.
    """
    _CONTRAST_MONOTONIC_LIMIT = -2.0 / 3.0   # ≈ −0.6667

    def __init__(self, doc_manager=None, document=None, parent=None,
                 window_icon: QIcon | None = None):
        super().__init__(parent)
        self.setWindowTitle(self.tr("Selective Luminance Correction"))
        if window_icon:
            self.setWindowIcon(window_icon)
        try:
            self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        except Exception:
            pass
        self.docman   = doc_manager
        self.document = document
        if self.document is None or getattr(self.document, "image", None) is None:
            from setiastro.saspro.widgets.action_prompt import offer_open_image
            offer_open_image(self, self.tr("No image"))
            self.close(); return

        self.img = np.clip(self.document.image.astype(np.float32), 0.0, 1.0)

        self._imported_mask_full = None
        self._imported_mask_name = None
        self._use_imported_mask  = False
        self._mask_delay_ms = 200
        self._adj_delay_ms  = 200
        self._syncing_lum   = False
        self._region_mask_full = None
        self._lasso_points     = []
        self._lasso_drawing    = False
        # ── Must be set BEFORE _build_ui() because _build_ui ends with
        #    _update_preview_pixmap(), which reads _zoom, _panning, etc. ──
        self._zoom              = 1.0
        self._fit_mode          = True      # the preview opens fitted and follows the window
        self._panning           = False
        self._pan_start_pos_vp  = None
        self._pan_start_scroll  = (0, 0)
        self._pan_deadzone      = 1

        self._build_ui()

        # Timers live after _build_ui so the slots they connect to exist,
        # but they're created here rather than inside _build_ui to keep
        # _build_ui purely about layout.
        self._mask_timer = QTimer(self)
        self._mask_timer.setSingleShot(True)
        self._mask_timer.timeout.connect(self._recompute_mask_and_preview)

        self._adj_timer = QTimer(self)
        self._adj_timer.setSingleShot(True)
        self._adj_timer.timeout.connect(self._update_preview_pixmap)

        self.dd_preset.setCurrentText("Shadows")
        # Factory defaults for Reset: before showEvent restores the saved UX
        # state. Preview toggles and the imported mask (a picked view) stay.
        self._factory = snapshot_controls(self, exclude=(
            self.cb_small_preview, self.cb_live, self.cb_use_imported))
        self._recompute_mask_and_preview()

    # =================================================================
    # UI BUILD
    # =================================================================
    def _build_ui(self):
        root = QHBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(10)

        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        self.splitter.setChildrenCollapsible(False)
        self.splitter.setHandleWidth(6)
        root.addWidget(self.splitter)

        # ------------------------------------------------------------------
        # LEFT PANE
        # ------------------------------------------------------------------
        left_widget = QWidget()
        left_widget.setMinimumWidth(360)        # raised to the controls' width by _fit_left_pane
        self._left_widget = left_widget
        left_widget.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)
        self.splitter.addWidget(left_widget)

        left_outer = QVBoxLayout(left_widget)
        left_outer.setContentsMargins(0, 0, 0, 0)
        left_outer.setSpacing(8)

        # Target label
        try:
            disp = getattr(self.document, "display_name", lambda: "Image")()
        except Exception:
            disp = "Image"
        self.lbl_target = QLabel(self.tr("Target View:  <b>{0}</b>").format(disp))
        # a long view name never widens the control column
        self.lbl_target.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        left_outer.addWidget(self.lbl_target)

        # Small preview toggle (placed with the preview's view toggles)
        self.cb_small_preview = QCheckBox(self.tr("Small-sized Preview (fast)"))
        self.cb_small_preview.setChecked(True)
        self.cb_small_preview.setToolTip(self.tr(
            "Work on a copy reduced to 1200 px on the long side so the preview "
            "updates quickly. Apply always uses the full-resolution image."))
        self.cb_small_preview.toggled.connect(self._recompute_mask_and_preview)

        # ---------- scrollable controls container ----------
        controls_container = QWidget()
        left = QVBoxLayout(controls_container)
        left.setContentsMargins(0, 0, 0, 0)
        left.setSpacing(8)

        def _hline():
            ln = QFrame()
            ln.setFrameShape(QFrame.Shape.HLine)
            ln.setFrameShadow(QFrame.Shadow.Plain)
            ln.setStyleSheet("color: palette(mid);")   # a quiet divider in any theme
            return ln

        # ===== MASK group, top to bottom: preset, the band beside the wheel,
        # how the mask is shaped, how soft it is, or an imported mask.
        gb_mask = QGroupBox(self.tr("Luminance Mask"))
        gm = QVBoxLayout(gb_mask)
        gm.setContentsMargins(8, 8, 8, 8)
        gm.setSpacing(8)

        # Preset
        row_preset = QHBoxLayout()
        tip_preset = self.tr(
            "Brightness band to select, from Shadows (0-0.25) to Highlights "
            "(0.75-1). A preset sets the wheel and Low/High for you; changing those "
            "switches to Custom.")
        lbl_preset = QLabel(self.tr("Preset:"))
        lbl_preset.setToolTip(tip_preset)
        row_preset.addWidget(lbl_preset)
        self.dd_preset = QComboBox()
        self.dd_preset.addItems(["Custom"] + list(_LUM_PRESETS.keys()))
        self.dd_preset.setToolTip(tip_preset)
        self.dd_preset.currentTextChanged.connect(self._on_preset_change)
        row_preset.addWidget(self.dd_preset, 1)
        gm.addLayout(row_preset)

        # Luminance wheel beside the band
        gband = QGridLayout()
        gband.setHorizontalSpacing(8)
        gband.setVerticalSpacing(6)
        self.lum_wheel = LuminanceWheel(lo=0.0, hi=0.35)
        self.lum_wheel.setMinimumSize(130, 130)
        self.lum_wheel.setSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Minimum)
        self.lum_wheel.setToolTip(self.tr(
            "Click or drag on the ring to move the nearer handle. Brightness runs "
            "counter-clockwise from black at the top, through gray at the bottom, "
            "to white back at the top; the yellow arc is the selected band."))
        gband.addWidget(self.lum_wheel, 0, 0, 4, 1, Qt.AlignmentFlag.AlignTop)

        # Wheel → sliders/spins
        def _wheel_to_controls(lo: float, hi: float):
            if not self._syncing_lum and self.dd_preset.currentText() != "Custom":
                self.dd_preset.blockSignals(True)
                self.dd_preset.setCurrentText("Custom")
                self.dd_preset.blockSignals(False)
            self._syncing_lum = True
            try:
                for w, val in (
                    (self.ds_lo, lo), (self.sl_lo, int(round(lo * 255))),
                    (self.ds_hi, hi), (self.sl_hi, int(round(hi * 255))),
                ):
                    w.blockSignals(True)
                    w.setValue(val)
                    w.blockSignals(False)
            finally:
                self._syncing_lum = False
            self._schedule_mask()

        self.lum_wheel.rangeChanged.connect(_wheel_to_controls)

        # Helper: 0-255 integer slider + 0.0-1.0 double spin (linked)
        def _lum_pair(grid, label, row, tip=""):
            lab = QLabel(label)
            lab.setToolTip(tip)
            grid.addWidget(lab, row, 1)
            sld = QSlider(Qt.Orientation.Horizontal)
            sld.setRange(0, 255); sld.setSingleStep(1); sld.setPageStep(10)
            spn = QDoubleSpinBox()
            spn.setRange(0.0, 1.0); spn.setSingleStep(0.01); spn.setDecimals(3)
            sld.setToolTip(tip); spn.setToolTip(tip)

            def _s2d(v):
                spn.blockSignals(True)
                spn.setValue(v / 255.0)
                spn.blockSignals(False)

            def _d2s(v):
                sld.blockSignals(True)
                sld.setValue(int(round(v * 255)))
                sld.blockSignals(False)

            sld.valueChanged.connect(_s2d)
            spn.valueChanged.connect(_d2s)
            grid.addWidget(sld, row, 2)
            grid.addWidget(spn, row, 3)
            return sld, spn

        # Low / High (the box shows the band as 0-1, like the readout)
        self.sl_lo, self.ds_lo = _lum_pair(gband, self.tr("Low:"),  0, self.tr(
            "Bottom of the selected brightness band, 0 (black) to 1 (white); the "
            "slider shows the same in 0-255 steps. Darker pixels are left out, "
            "apart from the Smoothness edge."))
        self.sl_hi, self.ds_hi = _lum_pair(gband, self.tr("High:"), 1, self.tr(
            "Top of the selected brightness band, 0 (black) to 1 (white); the "
            "slider shows the same in 0-255 steps. Brighter pixels are left out, "
            "apart from the Smoothness edge."))
        self.sl_lo.setValue(0);   self.ds_lo.setValue(0.0)
        self.sl_hi.setValue(89);  self.ds_hi.setValue(89/255)

        tip_smooth = self.tr(
            "Width of the soft edge at both ends of the band, in brightness units "
            "(0-0.5). Higher = gentler transition; 0 = hard cut (Soft mode still "
            "uses 0.05). Default 0.05.")
        lbl_smooth = QLabel(self.tr("Smoothness:"))
        lbl_smooth.setToolTip(tip_smooth)
        gband.addWidget(lbl_smooth, 2, 1)
        self.ds_smooth = QDoubleSpinBox()
        self.ds_smooth.setRange(0.0, 0.5); self.ds_smooth.setSingleStep(0.01)
        self.ds_smooth.setDecimals(3); self.ds_smooth.setValue(0.05)
        self.ds_smooth.setToolTip(tip_smooth)
        self.ds_smooth.valueChanged.connect(self._schedule_mask)
        gband.addWidget(self.ds_smooth, 2, 2, 1, 2, Qt.AlignmentFlag.AlignLeft)

        self.cb_invert = QCheckBox(self.tr("Invert range"))
        self.cb_invert.setChecked(False)
        self.cb_invert.setToolTip(self.tr(
            "Select every brightness outside the band instead of inside it, for "
            "example to adjust everything except the midtones."))
        self.cb_invert.toggled.connect(self._schedule_mask)
        gband.addWidget(self.cb_invert, 3, 1, 1, 3)

        lbl_wheel_help = QLabel(self.tr(
            "Drag the white handles round the ring to set the brightness band, or "
            "Shift+click a spot on the preview to select its brightness."))
        lbl_wheel_help.setWordWrap(True)
        soft_text(lbl_wheel_help, "font-size: 11px;")
        gband.addWidget(lbl_wheel_help, 4, 0, 1, 4)
        gband.setColumnStretch(2, 1)
        gm.addLayout(gband)
        gm.addWidget(_hline())

        # Intensity + edge blur
        self.ds_int = QDoubleSpinBox()
        self.ds_int.setRange(0.0, 2.0); self.ds_int.setSingleStep(0.05)
        self.ds_int.setValue(1.0)
        self.ds_int.valueChanged.connect(self._schedule_adjustments)

        self.sb_blur = QSpinBox()
        self.sb_blur.setRange(0, 150); self.sb_blur.setValue(5)
        self.sb_blur.valueChanged.connect(self._schedule_mask)

        tip_int = self.tr(
            "Overall strength: multiplies the mask before the adjustments. 1 = as set "
            "(default), 0 = no effect; above 1 pushes partly selected pixels toward "
            "full strength.")
        tip_blur = self.tr(
            "Softens the mask's edges with a Gaussian blur of this size in pixels, so "
            "the correction blends in. Default 5; 0 = no blur.")
        lbl_int = QLabel(self.tr("Intensity:"))
        lbl_blur = QLabel(self.tr("Edge blur (px):"))
        for w in (lbl_int, self.ds_int):
            w.setToolTip(tip_int)
        for w in (lbl_blur, self.sb_blur):
            w.setToolTip(tip_blur)

        gs = QGridLayout()
        gs.setHorizontalSpacing(8)
        gs.setVerticalSpacing(6)
        gs.addWidget(lbl_int, 0, 0)
        gs.addWidget(self.ds_int, 0, 1)
        gs.addWidget(lbl_blur, 0, 2)
        gs.addWidget(self.sb_blur, 0, 3)
        gs.setColumnStretch(1, 1)
        gs.setColumnStretch(3, 1)
        gm.addLayout(gs)

        # Soft (proportional) mask, on by default: weight by how close each
        # pixel's luminance is to the selected range instead of a hard in/out
        # selection -> fewer blobs.
        self.cb_soft_mask = QCheckBox(self.tr("Soft (proportional)"))
        self.cb_soft_mask.setChecked(True)
        self.cb_soft_mask.setToolTip(self.tr(
            "Weight the mask by how close a pixel's luminance is to the selected "
            "range, with smooth shoulders, instead of a hard in/out selection. "
            "Softens blobby, hard-edged (iso-luminance) corrections."
        ))
        self.cb_soft_mask.toggled.connect(self._schedule_mask)
        gm.addWidget(self.cb_soft_mask)
        gm.addWidget(_hline())

        # Imported mask (picking one turns "Use imported mask" on)
        self.btn_import_mask = QPushButton(self.tr("Pick mask from view…"))
        self.btn_import_mask.setToolTip(self.tr(
            "Choose another open image to use as the mask (white = full correction, "
            "black = none; a color image uses its red channel). It is resized to fit "
            "and Use imported mask turns on."))
        self.btn_import_mask.clicked.connect(self._import_mask_from_view)

        self.cb_use_imported = QCheckBox(self.tr("Use imported mask"))
        self.cb_use_imported.setChecked(False)
        self.cb_use_imported.setToolTip(self.tr(
            "Use the imported mask in place of the brightness band; the band, "
            "smoothness, soft and blur settings are then ignored. Intensity still "
            "applies."))
        self.cb_use_imported.toggled.connect(self._on_use_imported_mask_toggled)

        row_imp = QHBoxLayout()
        row_imp.setSpacing(8)
        row_imp.addWidget(self.btn_import_mask)
        row_imp.addWidget(self.cb_use_imported)
        row_imp.addStretch(1)
        gm.addLayout(row_imp)

        self.lbl_imported_mask = QLabel(self.tr("No imported mask"))
        self.lbl_imported_mask.setStyleSheet("color: #888; font-size: 11px;")
        self.lbl_imported_mask.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        gm.addWidget(self.lbl_imported_mask)
        # A view dragged by its ⧉ tab onto the picker or its label is imported
        for w in (self.btn_import_mask, self.lbl_imported_mask):
            install_view_drop(w, self._on_mask_view_dropped)

        # Overlay toggle (placed with the preview's view toggles)
        self.cb_show_mask = QCheckBox(self.tr("Show mask overlay"))
        self.cb_show_mask.setChecked(False)
        self.cb_show_mask.setToolTip(self.tr(
            "Tint the selected pixels red on the preview (stronger red = more "
            "strongly selected) to check the mask. Display only; it does not change "
            "the result."))
        self.cb_show_mask.toggled.connect(self._update_preview_pixmap)

        left.addWidget(gb_mask)

        # ===== CMY =====
        gb_cmy = QGroupBox(self.tr("Complementary Colors (CMY)"))
        glc = QGridLayout(gb_cmy)
        self.sl_c, self.ds_c = self._slider_pair(glc, self.tr("Cyan:"),    0, tip=self.tr(
            "Positive removes red from the selected pixels (shifting them toward "
            "cyan); negative adds red. 0.02 = 2% of full brightness."))
        self.sl_m, self.ds_m = self._slider_pair(glc, self.tr("Magenta:"), 1, tip=self.tr(
            "Positive removes green from the selected pixels (toward magenta); "
            "negative adds green. 0.02 = 2% of full brightness."))
        self.sl_y, self.ds_y = self._slider_pair(glc, self.tr("Yellow:"),  2, tip=self.tr(
            "Positive removes blue from the selected pixels (toward yellow); "
            "negative adds blue. 0.02 = 2% of full brightness."))
        left.addWidget(gb_cmy)

        # ===== RGB =====
        gb_rgb = QGroupBox(self.tr("RGB Colors"))
        glr = QGridLayout(gb_rgb)
        self.sl_r, self.ds_r = self._slider_pair(glr, self.tr("Red:"),   0, tip=self.tr(
            "Adds red to the selected pixels; negative removes it. 0.02 = 2% of "
            "full brightness."))
        self.sl_g, self.ds_g = self._slider_pair(glr, self.tr("Green:"), 1, tip=self.tr(
            "Adds green to the selected pixels; negative removes it. 0.02 = 2% of "
            "full brightness."))
        self.sl_b, self.ds_b = self._slider_pair(glr, self.tr("Blue:"),  2, tip=self.tr(
            "Adds blue to the selected pixels; negative removes it. 0.02 = 2% of "
            "full brightness."))
        left.addWidget(gb_rgb)

        # ===== L / Chroma / Sat / Contrast =====
        gb_lsc = QGroupBox(self.tr("Luminance, Chroma/Saturation, Contrast"))
        gll = QGridLayout(gb_lsc)
        self.sl_l,      self.ds_l      = self._slider_pair(gll, self.tr("Luminance:"),             0, tip=self.tr(
            "Brightens the selected pixels (negative darkens them) by adding the same "
            "amount to R, G and B. 0.02 = 2% of full brightness."))
        self.sl_chroma, self.ds_chroma = self._slider_pair(gll, self.tr("Chroma (L-preserving):"), 1, tip=self.tr(
            "Makes the selected colors more vivid (positive) or grayer (negative) "
            "without changing their brightness. Used when Color boost mode is Chroma."))
        self.sl_s,      self.ds_s      = self._slider_pair(gll, self.tr("Saturation (HSV S):"),    2, tip=self.tr(
            "Raises (positive) or lowers (negative) the HSV saturation of the selected "
            "pixels; strong moves can change brightness. Used when Color boost mode "
            "is Saturation."))
        self.sl_c2,     self.ds_c2     = self._slider_pair(gll, self.tr("Contrast:"),               3, tip=self.tr(
            "Adds (positive) or reduces (negative) contrast inside the selected band "
            "with an S-curve; the band's Low and High values stay where they are."))
        tip_boost = self.tr(
            "Picks which color slider is active: Chroma changes color strength and "
            "keeps brightness; Saturation (HSV) scales saturation directly and can "
            "shift brightness.")
        lbl_boost = QLabel(self.tr("Color boost mode:"))
        lbl_boost.setToolTip(tip_boost)
        gll.addWidget(lbl_boost, 4, 0)
        self.dd_color_mode = QComboBox()
        self.dd_color_mode.addItems([self.tr("Chroma (L-preserving)"), self.tr("Saturation (HSV S)")])
        self.dd_color_mode.setToolTip(tip_boost)
        self.dd_color_mode.setCurrentIndex(0)
        self.dd_color_mode.currentIndexChanged.connect(self._update_color_mode_enabled)
        gll.addWidget(self.dd_color_mode, 4, 1, 1, 2)
        left.addWidget(gb_lsc)

        # One label column width in the three adjustment groups, so their
        # sliders start at the same place.
        _grids = (glc, glr, gll)
        _lab_w = max(g.itemAtPosition(r, 0).widget().sizeHint().width()
                     for g in _grids for r in range(g.rowCount())
                     if g.itemAtPosition(r, 0) is not None and g.itemAtPosition(r, 0).widget() is not None)
        for g in _grids:
            g.setColumnMinimumWidth(0, _lab_w)
            g.setColumnStretch(1, 1)
 
        self.lbl_contrast_warning = QLabel(self.tr(
            "⚠️  Contrast below −0.67: curve is no longer monotonically increasing"
        ))
        self.lbl_contrast_warning.setStyleSheet(
            "color: #e07020; font-size: 10px; padding: 2px 4px;"
        )
        self.lbl_contrast_warning.setWordWrap(True)
        self.lbl_contrast_warning.setVisible(False)
        left.addWidget(self.lbl_contrast_warning)
        left.addStretch(1)
 
        # wrap in scroll area
        left_scroll = QScrollArea()
        left_scroll.setWidget(controls_container)
        left_scroll.setWidgetResizable(True)
        left_scroll.setFrameShape(QFrame.Shape.NoFrame)
        # vertical only: _fit_left_pane keeps the column as wide as its controls
        left_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._left_scroll = left_scroll
        self._controls_container = controls_container
        left_scroll.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)
        left_outer.addWidget(left_scroll, 1)

        # Live toggle (placed with the preview's view toggles)
        self.cb_live = QCheckBox(self.tr("Preview changed image"))
        self.cb_live.setChecked(True)
        self.cb_live.setToolTip(self.tr(
            "Show the preview with the adjustments applied. Turn off to see the "
            "original for a before/after comparison."))
        self.cb_live.toggled.connect(self._update_preview_pixmap)

        # Buttons
        btn_row = QHBoxLayout()
        self.btn_apply        = QPushButton(self.tr("Apply"))
        self.btn_push         = QPushButton(self.tr("Apply as New Document"))
        self.btn_export_mask  = QPushButton(self.tr("Export Mask"))
        self.btn_reset        = QPushButton(self.tr("↺ Reset"))
        self.btn_apply.setToolTip(self.tr(
            "Apply the correction to the full-resolution image (adds an undo step). "
            "The adjustment sliders and Intensity then reset; the band settings stay "
            "for another pass."))
        self.btn_push.setToolTip(self.tr(
            "Open the corrected image as a new document and keep working on that "
            "one; the original stays unchanged."))
        self.btn_export_mask.setToolTip(self.tr(
            "Open the current mask as a new grayscale image, to reuse with Pick mask "
            "from view (here or in Selective Color Correction) or in other tools."))
        self.btn_reset.setToolTip(self.tr(
            "Set the mask and adjustment controls back to their defaults (Shadows "
            "band). A drawn region and an imported mask are kept."))
        self.btn_apply.clicked.connect(self._apply_to_document)
        self.btn_push.clicked.connect(self._apply_as_new_doc)
        self.btn_export_mask.clicked.connect(self._export_mask_doc)
        self.btn_reset.clicked.connect(self._reset_controls)
        # Reset and Export Mask on the left, the two Applies on the right.
        # Clear Region Mask sits under the preview, by the region readout.
        btn_row.addWidget(self.btn_reset)
        btn_row.addWidget(self.btn_export_mask)
        btn_row.addStretch(1)
        btn_row.addWidget(self.btn_push)
        btn_row.addWidget(self.btn_apply)

        self.btn_clear_region = QPushButton(self.tr("✕ Clear Region Mask"))
        self.btn_clear_region.setToolTip(self.tr(
            "Remove the region drawn with Alt+drag, so the mask is no longer "
            "limited to it."))
        self.btn_clear_region.clicked.connect(self._clear_region_mask)
        self.btn_clear_region.setEnabled(False)

        left_outer.addLayout(btn_row)
        self._left_buttons = btn_row

        # Grip + help: their own row at the bottom of the left column (above the footer)
        from setiastro.saspro.shortcuts import ShortcutGrip
        self.btn_doc_help = make_help_button("selective_luma", self)
        grip_row = QHBoxLayout()
        grip_row.setContentsMargins(0, 0, 0, 0)
        grip_row.addWidget(ShortcutGrip("selective_lum", self))
        grip_row.addStretch(1)
        grip_row.addWidget(self.btn_doc_help)
        left_outer.addLayout(grip_row)

        # Footer
        footer_label = QLabel(self.tr("""
            Written by Franklin Marek<br>
            <a href='http://www.setiastro.com'>www.setiastro.com</a>
        """))
        footer_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        footer_label.setOpenExternalLinks(True)
        footer_label.setStyleSheet("font-size: 10px;")
        left_outer.addWidget(footer_label)

        # ------------------------------------------------------------------
        # RIGHT PANE
        # ------------------------------------------------------------------
        right_widget = QWidget()
        right_widget.setMinimumWidth(420)
        right_widget.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.splitter.addWidget(right_widget)

        right = QVBoxLayout(right_widget)
        right.setContentsMargins(0, 0, 0, 0)
        right.setSpacing(8)

        # What the preview shows, next to the preview
        view_row = QHBoxLayout()
        view_row.setSpacing(16)
        view_row.addWidget(self.cb_show_mask)
        view_row.addWidget(self.cb_live)
        view_row.addWidget(self.cb_small_preview)
        view_row.addStretch(1)
        right.addLayout(view_row)

        self.lbl_help = QLabel(self.tr(
            "🖱️ On the preview: <b>Click</b>: read the brightness &nbsp;•&nbsp; "
            "<b>Shift+Click</b>: select that brightness (±0.05) &nbsp;•&nbsp; "
            "<b>Alt+Drag</b>: draw a region that limits the mask &nbsp;•&nbsp; "
            "<b>Ctrl+Drag</b>: pan &nbsp;•&nbsp; "
            "<b>Wheel</b>: zoom &nbsp;(Ctrl/Alt are Cmd/Option on a Mac)"
        ))
        self.lbl_help.setWordWrap(True)
        self.lbl_help.setTextFormat(Qt.TextFormat.RichText)
        soft_text(self.lbl_help, "font-size: 11px;")
        right.addWidget(self.lbl_help)

        # Preview scroller
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(False)
        self.lbl_preview = QLabel()
        self.lbl_preview.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self.lbl_preview.setMinimumSize(10, 10)
        self.scroll.setWidget(self.lbl_preview)
        self._comparison = HoldPreview(
            self, self.scroll, lambda _before: self._update_preview_pixmap(),
            lambda: getattr(self, "_last_base", None) is not None
                    and self.cb_live.isChecked(),
            surfaces=(self.lbl_preview,))
        right.addWidget(self.scroll, 1)

        vp = self.scroll.viewport()
        vp.setMouseTracking(True)
        vp.installEventFilter(self)

        self.lbl_preview.setMouseTracking(True)
        self.lbl_preview.installEventFilter(self)
        self.lbl_preview.setToolTip(compare_hint(self.tr(
            "Click to read the brightness under the cursor; Shift+click selects that "
            "brightness ±0.05. Alt+drag draws a region that limits the mask. "
            "Ctrl+drag pans; the wheel zooms (bigger steps with Ctrl). Ctrl/Alt are "
            "Cmd/Option on a Mac.")))

        # Luminance readout
        self.lbl_lum_readout = QLabel(self.tr("Picked luminance: —"))
        right.addWidget(self.lbl_lum_readout)
        self.lbl_region_readout = QLabel(self.tr("Region mask: none  (Alt+Drag to draw)"))
        self.lbl_region_readout.setStyleSheet("color: #888; font-size: 11px;")
        region_row = QHBoxLayout()
        region_row.addWidget(self.lbl_region_readout, 1)
        region_row.addWidget(self.btn_clear_region)
        right.addLayout(region_row)
        # Splitter stretch
        self.splitter.setStretchFactor(0, 0)
        self.splitter.setStretchFactor(1, 1)
        self.splitter.setSizes([480, 800])

        self.setSizeGripEnabled(True)
        try:
            g = QGuiApplication.primaryScreen().availableGeometry()
            max_h = int(g.height() * 0.9)
            self.resize(min(1280, int(g.width() * 0.9)), min(780, max_h))
            # No setMaximumHeight: Windows greys out Maximize on any window
            # with a maximum size. max_h only sets how tall it opens.
        except Exception:
            self.resize(1280, 780)
        self._fit_left_pane()

        # --- wiring ---
        self._update_color_mode_enabled()

        for w in (self.ds_c, self.ds_m, self.ds_y,
                  self.ds_r, self.ds_g, self.ds_b,
                  self.ds_l, self.ds_s, self.ds_c2,
                  self.ds_chroma, self.ds_int):
            w.valueChanged.connect(self._schedule_adjustments)

        def _controls_to_wheel(_=None):
            if self._syncing_lum:
                return
            if self.dd_preset.currentText() != "Custom":
                self.dd_preset.blockSignals(True)
                self.dd_preset.setCurrentText("Custom")
                self.dd_preset.blockSignals(False)
            lo = self.ds_lo.value()
            hi = self.ds_hi.value()
            self.lum_wheel.setRange(lo, hi, notify=False)
            self._schedule_mask()

        self.ds_lo.valueChanged.connect(_controls_to_wheel)
        self.ds_hi.valueChanged.connect(_controls_to_wheel)
        self.sl_lo.valueChanged.connect(_controls_to_wheel)
        self.sl_hi.valueChanged.connect(_controls_to_wheel)
        self.ds_c2.valueChanged.connect(self._update_contrast_warning)
        self.sl_c2.valueChanged.connect(
            lambda v: self._update_contrast_warning(v / 1000.0)   # slider is in thousandths
        )
        # Zoom buttons

        try:
            self.splitter.splitterMoved.connect(lambda *_: self._save_window_state())
        except Exception:
            pass

        self._update_preview_pixmap()

        def ratio():
            return preview_ratio(getattr(self, '_last_base', None), self.img)

        self.zoom_bar = PreviewZoomBar.under(
            self,
            self.scroll.viewport(),
            actual=lambda: self._apply_zoom(1.0 / ratio()),
            zoom_out=lambda: self._apply_zoom(self._zoom / 1.25, None),
            zoom_in=lambda: self._apply_zoom(self._zoom * 1.25, None),
            fit=self._fit_to_preview,
            scale=lambda: self._zoom * ratio(),
            reduced=lambda: ratio() < 0.999,
        )

    # =================================================================
    # Helpers
    # =================================================================

    def _fit_left_pane(self):
        """The control column is never narrower than its controls, so nothing
        is clipped or needs sideways scrolling, in any language."""
        try:
            sbw = self._left_scroll.verticalScrollBar().sizeHint().width()
            need = max(self._controls_container.minimumSizeHint().width() + sbw + 6,
                       self._left_buttons.minimumSize().width())
            self._left_widget.setMinimumWidth(need)
        except Exception:
            pass

    def _clear_region_mask(self):
        self._region_mask_full = None
        self._lasso_points = []
        self.lbl_region_readout.setText(self.tr("Region mask: none  (Alt+Drag to draw)"))
        self.btn_clear_region.setEnabled(False)
        self._recompute_mask_and_preview()

    def _lasso_to_region_mask(self, points_label: list, base_shape: tuple):
        if len(points_label) < 3:
            return None
        bh, bw = base_shape[:2]
        z = max(self._zoom, 1e-6)
        pts_img = [(x / z, y / z) for x, y in points_label]
        if cv2 is not None:
            pts_arr = np.array(pts_img, dtype=np.int32)
            mask = np.zeros((bh, bw), dtype=np.uint8)
            cv2.fillPoly(mask, [pts_arr], 255)
            return mask.astype(np.float32) / 255.0
        else:
            from matplotlib.path import Path
            path = Path(pts_img)
            yy, xx = np.mgrid[0:bh, 0:bw]
            coords = np.column_stack([xx.ravel(), yy.ravel()])
            inside = path.contains_points(coords)
            return inside.reshape(bh, bw).astype(np.float32)

    def _draw_lasso_overlay(self):
        """Redraw the preview with the in-progress lasso on top."""
        base = getattr(self, "_last_base", None)
        if base is None:
            return

        mask = getattr(self, "_mask", np.zeros(base.shape[:2], np.float32))
        if self.cb_live.isChecked():
            out = _apply_selective_adjustments(
                base, mask,
                cyan=float(self.ds_c.value()),
                magenta=float(self.ds_m.value()),
                yellow=float(self.ds_y.value()),
                r=float(self.ds_r.value()),
                g=float(self.ds_g.value()),
                b=float(self.ds_b.value()),
                lum=float(self.ds_l.value()),
                chroma=float(self.ds_chroma.value()),
                sat=float(self.ds_s.value()),
                con=float(self.ds_c2.value()),
                intensity=float(self.ds_int.value()),
                use_chroma_mode=(self.dd_color_mode.currentIndex() == 0),
                band_lo=float(self.ds_lo.value()),
                band_hi=float(self.ds_hi.value()),
            )
            out = _ensure_rgb01(out)
        else:
            out = _ensure_rgb01(base)

        if self.cb_show_mask.isChecked():
            out = self._overlay_mask(out, mask * float(self.ds_int.value()))

        pm = _to_pixmap(out)
        h, w = out.shape[:2]
        zw = max(1, int(round(w * self._zoom)))
        zh = max(1, int(round(h * self._zoom)))
        pm_scaled = pm.scaled(zw, zh, Qt.AspectRatioMode.IgnoreAspectRatio,
                              Qt.TransformationMode.SmoothTransformation)

        # Paint lasso on top
        from PyQt6.QtGui import QPainterPath
        overlay = pm_scaled.copy()
        painter = QPainter(overlay)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        if len(self._lasso_points) > 2:
            path = QPainterPath()
            path.moveTo(*self._lasso_points[0])
            for px, py in self._lasso_points[1:]:
                path.lineTo(px, py)
            path.closeSubpath()
            painter.fillPath(path, QColor(255, 165, 0, 35))

        pen = QPen(QColor(255, 165, 0), 1)
        pen.setStyle(Qt.PenStyle.DashLine)
        painter.setPen(pen)
        for i in range(1, len(self._lasso_points)):
            x0, y0 = self._lasso_points[i-1]
            x1, y1 = self._lasso_points[i]
            painter.drawLine(int(x0), int(y0), int(x1), int(y1))
        if len(self._lasso_points) > 2:
            x0, y0 = self._lasso_points[-1]
            x1, y1 = self._lasso_points[0]
            painter.setPen(QPen(QColor(255, 165, 0, 120), 1, Qt.PenStyle.DotLine))
            painter.drawLine(int(x0), int(y0), int(x1), int(y1))

        painter.end()
        self.lbl_preview.setPixmap(overlay)
        self.lbl_preview.resize(zw, zh)

    def _draw_region_outline_on_pixmap(self, pm: QPixmap) -> QPixmap:
        """Draw the persistent dashed orange outline of the active region mask."""
        if self._region_mask_full is None or cv2 is None:
            return pm
        pw, ph = pm.width(), pm.height()
        try:
            rm_preview = cv2.resize(
                self._region_mask_full, (pw, ph),
                interpolation=cv2.INTER_NEAREST)
            rm_u8 = (rm_preview * 255).astype(np.uint8)
            contours, _ = cv2.findContours(
                rm_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        except Exception:
            return pm

        from PyQt6.QtGui import QPainterPath
        result = pm.copy()
        painter = QPainter(result)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        # Outer glow
        pen_glow = QPen(QColor(255, 165, 0, 80), 4)
        pen_glow.setStyle(Qt.PenStyle.SolidLine)
        painter.setPen(pen_glow)
        for contour in contours:
            pts = contour.reshape(-1, 2)
            for i in range(len(pts)):
                x0, y0 = int(pts[i][0]), int(pts[i][1])
                x1, y1 = int(pts[(i+1) % len(pts)][0]), int(pts[(i+1) % len(pts)][1])
                painter.drawLine(x0, y0, x1, y1)

        # Dashed outline
        pen_dash = QPen(QColor(255, 165, 0), 2)
        pen_dash.setStyle(Qt.PenStyle.DashLine)
        pen_dash.setDashPattern([6, 4])
        painter.setPen(pen_dash)
        for contour in contours:
            pts = contour.reshape(-1, 2)
            for i in range(len(pts)):
                x0, y0 = int(pts[i][0]), int(pts[i][1])
                x1, y1 = int(pts[(i+1) % len(pts)][0]), int(pts[(i+1) % len(pts)][1])
                painter.drawLine(x0, y0, x1, y1)

        painter.end()
        return result

    def _update_contrast_warning(self, value: float):
        """Show warning and recolour slider when contrast is non-monotonic."""
        non_mono = value < self._CONTRAST_MONOTONIC_LIMIT
        self.lbl_contrast_warning.setVisible(non_mono)
 
        if non_mono:
            self.sl_c2.setStyleSheet("""
                QSlider::groove:horizontal {
                    height: 4px;
                    background: #5a1a1a;
                    border-radius: 2px;
                }
                QSlider::sub-page:horizontal {
                    background: #c0392b;
                    border-radius: 2px;
                }
                QSlider::handle:horizontal {
                    background: #e74c3c;
                    border: 1px solid #922b21;
                    width: 12px; height: 12px;
                    margin: -4px 0;
                    border-radius: 6px;
                }
            """)
        else:
            self.sl_c2.setStyleSheet("")   # restore default theme styling

    def _slider_pair(self, grid, name, row, minv=-0.2, maxv=0.2, step=0.005, tip=""):
        import math

        def _to_slider(v):
            s = abs(v) * 1000.0
            s = math.floor(s + 0.5)
            return int(-s if v < 0 else s)

        lab = QLabel(name)
        lab.setToolTip(tip)
        grid.addWidget(lab, row, 0)
        sld = QSlider(Qt.Orientation.Horizontal)
        sld.setRange(int(minv * 1000), int(maxv * 1000))
        sld.setSingleStep(int(step * 1000))
        sld.setPageStep(int(5 * step * 1000))
        sld.setValue(0)
        sld.setToolTip(tip)

        box = QDoubleSpinBox()
        box.setRange(minv, maxv); box.setSingleStep(step)
        box.setDecimals(3); box.setValue(0.0)
        box.setKeyboardTracking(False)
        box.setToolTip(tip)

        def _s2b(v_int):
            box.blockSignals(True); box.setValue(v_int / 1000.0); box.blockSignals(False)

        def _b2s(v_float):
            sld.blockSignals(True); sld.setValue(_to_slider(v_float)); sld.blockSignals(False)

        sld.valueChanged.connect(_s2b)
        box.valueChanged.connect(_b2s)
        sld.valueChanged.connect(self._schedule_adjustments)
        box.valueChanged.connect(self._schedule_adjustments)
        sld.sliderReleased.connect(self._update_preview_pixmap)
        box.editingFinished.connect(self._update_preview_pixmap)

        grid.addWidget(sld, row, 1)
        grid.addWidget(box, row, 2)
        return sld, box

    def _set_pair(self, sld, box, value):
        sld.blockSignals(True); box.blockSignals(True)
        sld.setValue(int(round(value * 1000)))
        box.setValue(float(value))
        sld.blockSignals(False); box.blockSignals(False)

    def _update_color_mode_enabled(self):
        use_chroma = (self.dd_color_mode.currentIndex() == 0)
        self.ds_chroma.setEnabled(use_chroma); self.sl_chroma.setEnabled(use_chroma)
        self.ds_s.setEnabled(not use_chroma);  self.sl_s.setEnabled(not use_chroma)
        self._schedule_adjustments()

    def _schedule_mask(self, *_, delay_ms=None):
        if not hasattr(self, "_mask_timer"): return
        ms = max(1, int(delay_ms or self._mask_delay_ms))
        self._mask_timer.stop(); self._mask_timer.start(ms)

    def _schedule_adjustments(self, *_, delay_ms=None):
        if not hasattr(self, "_adj_timer"): return
        ms = max(1, int(delay_ms or self._adj_delay_ms))
        self._adj_timer.stop(); self._adj_timer.start(ms)

    # =================================================================
    # Zoom / Pan
    # =================================================================
    def _current_scroll(self):
        hbar = self.scroll.horizontalScrollBar()
        vbar = self.scroll.verticalScrollBar()
        return hbar.value(), vbar.value(), hbar.maximum(), vbar.maximum()

    def _set_scroll(self, x, y):
        hbar = self.scroll.horizontalScrollBar()
        vbar = self.scroll.verticalScrollBar()
        hbar.setValue(int(max(0, min(x, hbar.maximum()))))
        vbar.setValue(int(max(0, min(y, vbar.maximum()))))

    def _apply_zoom(self, new_zoom, anchor_label_pos=None):
        self._fit_mode = False          # any zoom but Fit stops following the window
        old_zoom = getattr(self, "_zoom", 1.0)
        ratio = preview_ratio(getattr(self, "_last_base", None), self.img)
        new_zoom = max(1e-6, min(16.0 / ratio, float(new_zoom)))
        if abs(new_zoom - old_zoom) < 1e-6: return

        if anchor_label_pos is None:
            sx, sy, _, _ = self._current_scroll()
            vp = self.scroll.viewport().rect()
            cx = (sx + vp.width()  / 2.0) / max(old_zoom, 1e-9)
            cy = (sy + vp.height() / 2.0) / max(old_zoom, 1e-9)
        else:
            cx = float(anchor_label_pos.x())
            cy = float(anchor_label_pos.y())

        sx, sy, _, _ = self._current_scroll()
        vp = self.scroll.viewport().rect()
        pvx = cx * old_zoom - sx
        pvy = cy * old_zoom - sy

        self._zoom = new_zoom
        self._update_preview_pixmap()

        nx = cx * new_zoom - pvx
        ny = cy * new_zoom - pvy
        self._set_scroll(nx, ny)

    def _fit_to_preview(self):
        base = getattr(self, "_last_base", None)
        if base is None: return
        h, w = base.shape[:2]
        # The viewport once the fitted image needs no scroll bars (the current
        # one is short by the bars whenever the image is zoomed in).
        vp = self.scroll.maximumViewportSize()
        if w <= 0 or h <= 0: return
        k = min(vp.width() / w, vp.height() / h)
        self._apply_zoom(k)
        self._fit_mode = True           # keep fitting as the window changes
        self._fit_shape = (h, w)

    # =================================================================
    # Event filter (zoom + pan + luminance pick)
    # =================================================================
    def eventFilter(self, obj, ev):
        from PyQt6.QtCore import QEvent

        # Fit follows the preview's size until the user zooms
        if obj is self.scroll.viewport() and ev.type() == QEvent.Type.Resize:
            if getattr(self, "_fit_mode", False):
                QTimer.singleShot(0, self._fit_to_preview)
            return False

        def _vp_pos(o, e):
            if o is self.scroll.viewport():
                return e.position()
            return self.lbl_preview.mapTo(self.scroll.viewport(), e.position().toPoint())

        # Wheel zoom
        if obj in (self.scroll.viewport(), self.lbl_preview) and ev.type() == QEvent.Type.Wheel:
            anchor = (ev.position() if obj is self.lbl_preview
                      else self.lbl_preview.mapFrom(self.scroll.viewport(), ev.position().toPoint()))

            dy = ev.pixelDelta().y()
            if dy != 0:
                abs_dy = abs(dy)
                ctrl = bool(ev.modifiers() & Qt.KeyboardModifier.ControlModifier)
                base_f = (1.040 if ctrl else 1.030) if abs_dy > 10 else (1.025 if ctrl else 1.020) if abs_dy > 3 else (1.012 if ctrl else 1.010)
                factor = base_f if dy > 0 else 1.0 / base_f
            else:
                dy = ev.angleDelta().y()
                if dy == 0: ev.accept(); return True
                ctrl = bool(ev.modifiers() & Qt.KeyboardModifier.ControlModifier)
                step = 1.25 if ctrl else 1.15
                factor = step if dy > 0 else 1.0 / step

            self._apply_zoom(self._zoom * factor, anchor_label_pos=anchor)
            ev.accept(); return True
        # --- LASSO REGION MASK (Alt + LMB) ---
        if obj in (self.scroll.viewport(), self.lbl_preview):
            if ev.type() == QEvent.Type.MouseButtonPress:
                if (ev.button() == Qt.MouseButton.LeftButton and
                        ev.modifiers() & Qt.KeyboardModifier.AltModifier and
                        not ev.modifiers() & Qt.KeyboardModifier.ControlModifier):
                    lpos = (ev.position() if obj is self.lbl_preview
                            else self.lbl_preview.mapFrom(
                                self.scroll.viewport(), ev.position().toPoint()))
                    self._lasso_drawing = True
                    self._lasso_points = [(float(lpos.x()), float(lpos.y()))]
                    self.scroll.viewport().setCursor(Qt.CursorShape.CrossCursor)
                    return True

            elif ev.type() == QEvent.Type.MouseMove and self._lasso_drawing:
                lpos = (ev.position() if obj is self.lbl_preview
                        else self.lbl_preview.mapFrom(
                            self.scroll.viewport(), ev.position().toPoint()))
                self._lasso_points.append((float(lpos.x()), float(lpos.y())))
                if len(self._lasso_points) % 8 == 0:
                    self._draw_lasso_overlay()
                return True

            elif ev.type() == QEvent.Type.MouseButtonRelease and self._lasso_drawing:
                self._lasso_drawing = False
                self.scroll.viewport().setCursor(Qt.CursorShape.ArrowCursor)

                if len(self._lasso_points) >= 3 and hasattr(self, "_last_base"):
                    region = self._lasso_to_region_mask(
                        self._lasso_points, self._last_base.shape)
                    if region is not None:
                        fh, fw = self.img.shape[:2]
                        bh, bw = self._last_base.shape[:2]
                        if (bh, bw) != (fh, fw) and cv2 is not None:
                            region_full = cv2.resize(
                                region, (fw, fh), interpolation=cv2.INTER_LINEAR)
                        else:
                            region_full = region
                        self._region_mask_full = np.clip(
                            region_full.astype(np.float32), 0.0, 1.0)
                        n_pts = len(self._lasso_points)
                        self.lbl_region_readout.setText(self.tr(
                            "Region mask: active ({0} points) "
                            "— click '✕ Clear Region Mask' to remove").format(n_pts))
                        self.btn_clear_region.setEnabled(True)

                self._lasso_points = []
                self._recompute_mask_and_preview()
                return True
        # Pan (Ctrl + LMB)
        if obj in (self.scroll.viewport(), self.lbl_preview):
            if ev.type() == QEvent.Type.MouseButtonPress:
                if (ev.button() == Qt.MouseButton.LeftButton and
                        ev.modifiers() & Qt.KeyboardModifier.ControlModifier):
                    self._panning = True
                    self._pan_start_pos_vp = _vp_pos(obj, ev)
                    hbar = self.scroll.horizontalScrollBar()
                    vbar = self.scroll.verticalScrollBar()
                    self._pan_start_scroll = (hbar.value(), vbar.value())
                    self.scroll.viewport().setCursor(Qt.CursorShape.ClosedHandCursor)
                    return True

            elif ev.type() == QEvent.Type.MouseMove and self._panning:
                cur = _vp_pos(obj, ev)
                dx = cur.x() - self._pan_start_pos_vp.x()
                dy = cur.y() - self._pan_start_pos_vp.y()
                if abs(dx) > self._pan_deadzone or abs(dy) > self._pan_deadzone:
                    hbar = self.scroll.horizontalScrollBar()
                    vbar = self.scroll.verticalScrollBar()
                    hbar.setValue(int(self._pan_start_scroll[0] - dx))
                    vbar.setValue(int(self._pan_start_scroll[1] - dy))
                return True

            elif ev.type() in (QEvent.Type.MouseButtonRelease, QEvent.Type.Leave):
                if self._panning:
                    self._panning = False
                    self.scroll.viewport().setCursor(Qt.CursorShape.ArrowCursor)
                    return True

        # Luminance pick (plain / shift click on label)
        if obj is self.lbl_preview and ev.type() == QEvent.Type.MouseButtonPress:
            if ev.modifiers() & Qt.KeyboardModifier.ControlModifier:
                return True   # let pan handle it
            pt = self._map_label_point_to_image_xy(ev.position())
            if pt is not None:
                x, y = pt
                lum = self._sample_lum_from_base(x, y)
                if lum is not None:
                    self.lum_wheel.setPickedLum(lum)
                    self.lbl_lum_readout.setText(
                        self.tr("Picked luminance: {0:.3f}  ({1})").format(lum, int(round(lum * 255)))
                    )
                    if ev.modifiers() & Qt.KeyboardModifier.ShiftModifier:
                        half = 0.05
                        lo = float(np.clip(lum - half, 0.0, 1.0))
                        hi = float(np.clip(lum + half, 0.0, 1.0))
                        self.lum_wheel.setRange(lo, hi)
            return True

        return super().eventFilter(obj, ev)

    def _map_label_point_to_image_xy(self, ev_pos):
        base = getattr(self, "_last_base", None)
        if base is None: return None
        bh, bw = base.shape[:2]
        x = int(round(ev_pos.x() / max(self._zoom, 1e-6)))
        y = int(round(ev_pos.y() / max(self._zoom, 1e-6)))
        if x < 0 or y < 0 or x >= bw or y >= bh: return None
        return (x, y)

    def _sample_lum_from_base(self, x, y):
        base = getattr(self, "_last_base", None)
        if base is None: return None
        h, w = base.shape[:2]
        if not (0 <= x < w and 0 <= y < h): return None
        pix = base[y:y+1, x:x+1]
        return float(_luminance01(pix)[0, 0])

    # =================================================================
    # Preset
    # =================================================================
    def _on_preset_change(self, txt):
        if txt == "Custom":
            return
        lo, hi = _LUM_PRESETS[txt]
        self._syncing_lum = True
        try:
            self.lum_wheel.setRange(lo, hi, notify=False)
            for w, val in (
                (self.sl_lo, int(round(lo * 255))), (self.ds_lo, lo),
                (self.sl_hi, int(round(hi * 255))), (self.ds_hi, hi),
            ):
                w.blockSignals(True); w.setValue(val); w.blockSignals(False)
            self.lum_wheel.update()
        finally:
            self._syncing_lum = False
        self._recompute_mask_and_preview()

    # =================================================================
    # Mask & Preview
    # =================================================================
    def _downsample(self, img, max_dim=1200):
        h, w = img.shape[:2]
        s = max(h, w)
        if s <= max_dim: return img
        k = max_dim / float(s)
        if cv2 is not None:
            return cv2.resize(img, (int(w * k), int(h * k)), interpolation=cv2.INTER_AREA)
        return img[::int(1/k), ::int(1/k)]

    def _recompute_mask_and_preview(self):
        if self.img is None: return

        base = self._downsample(self.img, 1200) if self.cb_small_preview.isChecked() else self.img
        self._last_base = base

        if self._use_imported_mask and self._imported_mask_full is not None:
            imp = self._imported_mask_full
            bh, bw = base.shape[:2]
            mh, mw = imp.shape[:2]
            if (mh, mw) != (bh, bw):
                mask = cv2.resize(imp, (bw, bh), interpolation=cv2.INTER_LINEAR) if cv2 is not None else imp
            else:
                mask = imp
        else:
            lo = self.ds_lo.value()
            hi = self.ds_hi.value()
            if lo > hi:
                lo, hi = hi, lo
            # Edge blur is in full-image pixels: shrink it with the preview
            # so the small preview isn't blurrier than the Apply result.
            ratio = max(base.shape[:2]) / float(max(self.img.shape[:2]))
            mask = _build_lum_mask(
                base,
                lo=lo, hi=hi,
                smooth=float(self.ds_smooth.value()),
                invert=self.cb_invert.isChecked(),
                blur_px=int(self.sb_blur.value()) * ratio,
                soft=self.cb_soft_mask.isChecked(),
            )

        self._mask = np.clip(mask, 0.0, 1.0)

        # AND with region mask if one is active
        if self._region_mask_full is not None:
            bh, bw = base.shape[:2]
            rm = self._region_mask_full
            mh, mw = rm.shape[:2]
            if (mh, mw) != (bh, bw):
                rm = cv2.resize(rm, (bw, bh), interpolation=cv2.INTER_LINEAR) if cv2 is not None else rm
            self._mask = self._mask * np.clip(rm.astype(np.float32), 0.0, 1.0)
        self._mask = np.clip(self._mask, 0.0, 1.0)

        self._update_preview_pixmap()

    def _update_preview_pixmap(self):
        if not hasattr(self, "_last_base"):
            self._recompute_mask_and_preview(); return

        base = self._last_base
        mask = getattr(self, "_mask", np.zeros(base.shape[:2], np.float32))
        before = self._comparison.held

        if before:
            # Hold-Space comparison: the untouched preview base, no overlays.
            out = _ensure_rgb01(base)
        elif self.cb_live.isChecked():
            out = _apply_selective_adjustments(
                base, mask,
                cyan=float(self.ds_c.value()),
                magenta=float(self.ds_m.value()),
                yellow=float(self.ds_y.value()),
                r=float(self.ds_r.value()),
                g=float(self.ds_g.value()),
                b=float(self.ds_b.value()),
                lum=float(self.ds_l.value()),
                chroma=float(self.ds_chroma.value()),
                sat=float(self.ds_s.value()),
                con=float(self.ds_c2.value()),
                intensity=float(self.ds_int.value()),
                use_chroma_mode=(self.dd_color_mode.currentIndex() == 0),
                band_lo=float(self.ds_lo.value()), 
                band_hi=float(self.ds_hi.value()),           
            )
            out = _ensure_rgb01(out)
        else:
            out = _ensure_rgb01(base)

        if self.cb_show_mask.isChecked() and not before:
            show = self._overlay_mask(out, mask * float(self.ds_int.value()))
        else:
            show = out

        pm = _to_pixmap(show)
        h, w = show.shape[:2]
        # a new preview size (small preview toggled, image applied) refits
        if getattr(self, "_fit_mode", False) and getattr(self, "_fit_shape", None) != (h, w):
            QTimer.singleShot(0, self._fit_to_preview)
        zw = max(1, int(round(w * self._zoom)))
        zh = max(1, int(round(h * self._zoom)))
        pm_scaled = pm.scaled(zw, zh,
                              Qt.AspectRatioMode.IgnoreAspectRatio,
                              Qt.TransformationMode.SmoothTransformation)
        if not before:
            pm_scaled = self._draw_region_outline_on_pixmap(pm_scaled)
        self.lbl_preview.setPixmap(pm_scaled)
        self.lbl_preview.resize(zw, zh)

    def _overlay_mask(self, base, mask):
        base = _ensure_rgb01(base)
        alpha = np.clip(mask.astype(np.float32), 0.0, 1.0)[..., None] * 0.6
        overlay = base.copy()
        overlay[..., 0] = np.clip(base[..., 0] * (1 - alpha[..., 0]) + 1.0 * alpha[..., 0], 0.0, 1.0)
        overlay[..., 1] = np.clip(base[..., 1] * (1 - alpha[..., 0]) + 0.0 * alpha[..., 0], 0.0, 1.0)
        overlay[..., 2] = np.clip(base[..., 2] * (1 - alpha[..., 0]) + 0.0 * alpha[..., 0], 0.0, 1.0)
        return overlay

    # =================================================================
    # Build full-res mask
    # =================================================================
    def _build_mask(self, base):
        # The imported mask is ANDed with the Alt+drag region below, as the
        # preview does (it used to return early and ignore the region).
        if self._use_imported_mask and self._imported_mask_full is not None:
            imp = self._imported_mask_full
            bh, bw = base.shape[:2]
            mh, mw = imp.shape[:2]
            if (mh, mw) != (bh, bw):
                mask = cv2.resize(imp, (bw, bh), interpolation=cv2.INTER_LINEAR) if cv2 is not None else imp
            else:
                mask = np.clip(imp.astype(np.float32), 0.0, 1.0)
        else:
            lo = self.ds_lo.value()
            hi = self.ds_hi.value()
            if lo > hi:
                lo, hi = hi, lo
            mask = _build_lum_mask(
                base, lo=lo, hi=hi,
                smooth=float(self.ds_smooth.value()),
                invert=self.cb_invert.isChecked(),
                blur_px=int(self.sb_blur.value()),
                soft=self.cb_soft_mask.isChecked(),
            )

        # AND with region mask
        if self._region_mask_full is not None:
            bh, bw = base.shape[:2]
            rm = self._region_mask_full
            mh, mw = rm.shape[:2]
            if (mh, mw) != (bh, bw):
                rm = cv2.resize(rm, (bw, bh), interpolation=cv2.INTER_LINEAR) if cv2 is not None else rm
            mask = mask * np.clip(rm.astype(np.float32), 0.0, 1.0)

        return np.clip(mask, 0.0, 1.0).astype(np.float32)

    def _apply_fullres(self):
        base = self.img
        mask = self._build_mask(base)
        return _apply_selective_adjustments(
            base, mask,
            cyan=float(self.ds_c.value()),
            magenta=float(self.ds_m.value()),
            yellow=float(self.ds_y.value()),
            r=float(self.ds_r.value()),
            g=float(self.ds_g.value()),
            b=float(self.ds_b.value()),
            lum=float(self.ds_l.value()),
            chroma=float(self.ds_chroma.value()),
            sat=float(self.ds_s.value()),
            con=float(self.ds_c2.value()),
            intensity=float(self.ds_int.value()),
            use_chroma_mode=(self.dd_color_mode.currentIndex() == 0),
            band_lo=float(self.ds_lo.value()),
            band_hi=float(self.ds_hi.value()),       
        )

    # =================================================================
    # Apply / Export / Import mask
    # =================================================================
    def _apply_to_document(self):
        try:
            result = self._apply_fullres()
        except Exception as e:
            QMessageBox.warning(self, self.tr("Error"), str(e)); return
        try: self._save_window_state()
        except Exception: pass
        try:
            if hasattr(self.document, "set_image"):
                self.document.set_image(result)
        except Exception:
            name = getattr(self.document, "display_name", lambda: "Image")()
            if hasattr(self.docman, "open_array"):
                self.docman.open_array(result, title=f"{name} [SelLum]")
        self.img = np.clip(result.astype(np.float32), 0.0, 1.0)
        self._last_base = None
        self._reset_adjustments_only()

    def _apply_as_new_doc(self):
        try:
            result = self._apply_fullres()
        except Exception as e:
            QMessageBox.warning(self, self.tr("Error"), str(e)); return
        try: self._save_window_state()
        except Exception: pass
        name = getattr(self.document, "display_name", lambda: "Image")()
        new_doc = None
        if hasattr(self.docman, "open_array"):
            new_doc = self.docman.open_array(result, title=f"{name} [SelLum]")
            # The new view carries the source's history plus this step.
            from setiastro.saspro.doc_manager import inherit_history
            inherit_history(new_doc, self.document, step_name="Selective Luma")
        if new_doc is not None:
            self.document = new_doc
            try:
                disp = getattr(self.document, "display_name", lambda: "Image")()
            except Exception:
                disp = "Image"
            self.lbl_target.setText(self.tr("Target View:  <b>{0}</b>").format(disp))
        self.img = np.clip(result.astype(np.float32), 0.0, 1.0)
        self._last_base = None
        self._reset_adjustments_only()

    def _export_mask_doc(self):
        if self.docman is None:
            QMessageBox.information(self, self.tr("No document manager"), self.tr("Cannot export mask without a document manager.")); return
        base = self.img
        if base is None:
            from setiastro.saspro.widgets.action_prompt import offer_open_image
            offer_open_image(self, self.tr("No image")); return
        mask = self._build_mask(base)
        mask_rgb = np.repeat(mask[..., None], 3, axis=2).astype(np.float32)
        name = getattr(self.document, "display_name", lambda: "Image")()
        try:
            self.docman.open_array(mask_rgb, title=f"{name} [SelLum MASK]")
        except Exception as e:
            QMessageBox.warning(self, self.tr("Export failed"), str(e))

    def _import_mask_from_view(self):
        if self.docman is None:
            QMessageBox.information(self, self.tr("No document manager"), self.tr("Cannot import without a document manager.")); return
        docs = self.docman.all_documents() or []
        img_docs = [d for d in docs if hasattr(d, "image") and d.image is not None]
        if not img_docs:
            QMessageBox.information(self, self.tr("No views"), self.tr(
                "There are no open images to use as a mask. Open the mask image first "
                "(File > Open, or drag a file onto SASpro), then click Pick mask "
                "from view… again.")); return
        items = []
        for d in img_docs:
            try:
                nm = d.display_name()
            except Exception:
                nm = "Untitled"
            items.append(nm)
        from PyQt6.QtWidgets import QInputDialog
        choice, ok = QInputDialog.getItem(self, self.tr("Pick mask view"), self.tr("Open image views:"), items, 0, False)
        if not ok: return
        sel_doc = next((d for d, nm in zip(img_docs, items) if nm == choice), None)
        self._import_mask_from_doc(sel_doc, choice)

    def _on_mask_view_dropped(self, dv):
        """A view dragged by its ⧉ tab onto Pick mask from view…: import it as
        that picker does. The picker lists full images, so a Preview tab gives
        its full image."""
        doc = dv.base
        try:
            nm = doc.display_name()
        except Exception:
            nm = "Untitled"
        self._import_mask_from_doc(doc, nm)

    def _import_mask_from_doc(self, sel_doc, choice):
        """Use an open document's image (`choice` is its name) as the imported
        mask and turn Use imported mask on."""
        if sel_doc is None or getattr(sel_doc, "image", None) is None:
            QMessageBox.warning(self, self.tr("Import failed"), self.tr("Selected view has no image.")); return
        mask_img = np.clip(sel_doc.image.astype(np.float32), 0.0, 1.0)
        if mask_img.ndim == 3:
            mask_img = mask_img[..., 0]
        dst_h, dst_w = self.img.shape[:2]
        src_h, src_w = mask_img.shape[:2]
        if (src_h, src_w) != (dst_h, dst_w):
            mask_full = cv2.resize(mask_img, (dst_w, dst_h), interpolation=cv2.INTER_LINEAR) if cv2 is not None else mask_img
        else:
            mask_full = mask_img
        self._imported_mask_full = np.clip(mask_full.astype(np.float32), 0.0, 1.0)
        self._imported_mask_name = choice
        self.lbl_imported_mask.setText(self.tr("Imported: {0}").format(choice))
        self.cb_use_imported.setChecked(True)
        self._use_imported_mask = True
        self._recompute_mask_and_preview()

    def _on_use_imported_mask_toggled(self, on):
        self._use_imported_mask = bool(on)
        if self._use_imported_mask and self._imported_mask_full is None:
            self._use_imported_mask = False
            self.cb_use_imported.setChecked(False)
            point_at(self.btn_import_mask, self.tr(
                "Click Pick mask from view… and choose the open image to use as "
                "the mask."))
            return
        self._recompute_mask_and_preview()

    # =================================================================
    # Reset
    # =================================================================

    def _reset_adjustments_only(self):
        """
        Called after Apply / Apply as New Document.
        Zeroes only the CMY/RGB/L/Chroma/Sat/Contrast/Intensity sliders.
        Leaves the luminance range, preset, smoothness, blur, and invert
        exactly as the user left them so they can keep tweaking the same band.
        """
        self._mask_timer.stop()
        self._adj_timer.stop()

        for sld, box in (
            (self.sl_c,      self.ds_c),
            (self.sl_m,      self.ds_m),
            (self.sl_y,      self.ds_y),
            (self.sl_r,      self.ds_r),
            (self.sl_g,      self.ds_g),
            (self.sl_b,      self.ds_b),
            (self.sl_l,      self.ds_l),
            (self.sl_s,      self.ds_s),
            (self.sl_c2,     self.ds_c2),
            (self.sl_chroma, self.ds_chroma),
        ):
            self._set_pair(sld, box, 0.0)

        self.ds_int.blockSignals(True)
        self.ds_int.setValue(1.0)
        self.ds_int.blockSignals(False)

        self.dd_color_mode.blockSignals(True)
        self.dd_color_mode.setCurrentIndex(0)
        self.dd_color_mode.blockSignals(False)
        self._update_color_mode_enabled()

        # Rebuild preview with the freshly-applied image but same mask range
        self._last_base = None
        self._recompute_mask_and_preview()

    def _reset_controls(self):
        """
        Full reset — called by the ↺ Reset button.
        Every setting back to what the dialog opened with (luminance range
        back to Shadows); the snapshot is taken in __init__.
        """
        restore_controls(self._factory)
        # one refresh instead of the debounced ones the restore queued
        self._mask_timer.stop()
        self._adj_timer.stop()
        self._update_color_mode_enabled()
        self.lum_wheel.setPickedLum(None)
        self._recompute_mask_and_preview()

    # =================================================================
    # Window state persistence
    # =================================================================
    def _save_window_state(self):
        try:
            s = QSettings()
            s.setValue("sellum/window_geometry", self.saveGeometry())
            if hasattr(self, "splitter"):
                s.setValue("sellum/splitter_state", self.splitter.saveState())
            s.setValue("sellum/small_preview", bool(self.cb_small_preview.isChecked()))
            s.setValue("sellum/live_preview",  bool(self.cb_live.isChecked()))
            s.setValue("sellum/show_mask",     bool(self.cb_show_mask.isChecked()))
            try: s.sync()
            except Exception: pass
        except Exception: pass

    def _restore_window_state(self):
        try:
            s = QSettings()
            g = s.value("sellum/window_geometry", None)
            if g is not None: self.restoreGeometry(g)
            sp = s.value("sellum/splitter_state", None)
            if sp is not None and hasattr(self, "splitter"):
                self.splitter.restoreState(sp)
            self.cb_small_preview.setChecked(bool(s.value("sellum/small_preview", True, type=bool)))
            self.cb_live.setChecked(bool(s.value("sellum/live_preview", True, type=bool)))
            self.cb_show_mask.setChecked(bool(s.value("sellum/show_mask", False, type=bool)))
            # no saved zoom: the preview opens fitted
        except Exception: pass

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        QTimer.singleShot(0, self._update_preview_pixmap)

    def showEvent(self, ev):
        super().showEvent(ev)
        if getattr(self, "_geom_restored", False): return
        self._geom_restored = True
        def _after():
            self._restore_window_state()
            self._fit_left_pane()            # fonts and style are final now
            self._last_base = None
            self._recompute_mask_and_preview()   # fitted: _fit_mode is on
        QTimer.singleShot(0, _after)

    def closeEvent(self, ev):
        try:
            self._save_window_state()
        except Exception:
            pass
        try:
            self._release_memory()
        except Exception:
            pass
        super().closeEvent(ev)

    def _release_memory(self):
        """Drop image/preview/mask buffers so RAM can be reclaimed on close."""
        if getattr(self, "_memory_released", False):
            return
        self._memory_released = True

        try:
            if hasattr(self, "_mask_timer"):
                self._mask_timer.stop()
            if hasattr(self, "_adj_timer"):
                self._adj_timer.stop()
        except Exception:
            pass

        self.img = None
        self._last_base = None
        self._imported_mask_full = None
        self._region_mask_full = None
        self._lasso_overlay = None
        self.document = None
        self.docman = None
        try:
            self.lbl_preview.clear()
        except Exception:
            pass

        try:
            from setiastro.saspro.free_torch_memory import trim_process_memory
            trim_process_memory()
        except Exception:
            pass